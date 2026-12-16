"""
Data Readers Module

Provides utilities for reading climatology and topography data used in the
T2M anomaly product calculation.

See docs/T2M_ANOMALY.md for complete documentation.
"""

import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from scipy import ndimage
from typing import Tuple, Optional, Union

from earthnow import paths
from earthnow.wxmaps_utils import parse_date_string
from earthnow.data_readers import DATA_READERS
import netCDF4

# Constants
GRAVITY = 9.80665  # m/s^2
LAPSE_RATE = 6.0  # °C/km (standard atmospheric lapse rate)


def return_24hr_times(end_dt: datetime, interval_minutes: int) -> list[datetime]:
    start_dt = end_dt - timedelta(hours=23, minutes=interval_minutes)
    step = timedelta(minutes=interval_minutes)

    timestamps = []
    current = start_dt

    while current <= end_dt:
        timestamps.append(current)
        current += step

    return timestamps


def read_or_create_model_phis():
    try:
        ds = netCDF4.Dataset(paths.MODEL_PHIS, "r")
        model_phis = ds.variables["PHIS"][:]
        print(
            f"Read model PHIS from {paths.MODEL_PHIS}: shape {model_phis.shape}, min {model_phis.min()}, max {model_phis.max()}"
        )
        ds.close()
        return model_phis
    except FileNotFoundError:
        print(
            f"Model PHIS file not found at {paths.MODEL_PHIS}. Reading from static file instead."
        )
        phis_reader = DATA_READERS["conus2kmrp"]()
        model_phis, _, _, _ = phis_reader.read_variable(
            "20261101_00z",
            "20261101_0130z",  # Read custom datetime for PHIS since its only in the tavg times
            variables=["PHIS"],
        )
    return model_phis


def compute_model_trailing_mean(
    reader,
    fdate: str,
    pdate: str,
    variables: str | list,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read 24-hour trailing mean of model variable (e.g., T2M) from the data reader.

    Parameters
    ----------
    reader : Reader
        Data reader instance for model data
    fdate : str
        Forecast date string (YYYYMMDD_HHz)
    pdate : str
        Product date string (YYYYMMDD_HHz)
    variable_name : str, optional
        Variable name to read (default: "TMP_2M")

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray]
        Tuple containing:
        - data : np.ndarray
            24-hour running mean data array, shape (nlats, nlons)
        - lats : np.ndarray
            Latitude array corresponding to data
        - lons : np.ndarray
            Longitude array corresponding to data

    """
    original_reader = reader  # Keep a reference to the original reader
    original_fdate = fdate
    original_pdate = pdate

    # Calculate times in last 24 hours of data at 30 min intervals
    pdate_dt = parse_date_string(pdate)
    fdate_dt = parse_date_string(fdate)
    times = return_24hr_times(pdate_dt, 30)
    print(f"fdate: {fdate}, pdate: {pdate_dt}")
    print(
        f"Computing trailing mean from {times[0]} to {times[-1]} with {len(times)} time steps."
    )
    # Read in each time and stack into an array:
    data_list = []
    if reader.stream.type == "analysis":
        # If analysis, 24 hour trailing is just the last 24 hours of analysis data
        # However, as we approach the NRT, the analysis is not finished,but if we change the data reader config that should account for it
        for time in times:

            pdate = time.strftime("%Y%m%d_%H%Mz")
            try:
                data, lats, lons, meta = reader.read_variable(
                    fdate, pdate, variables=variables
                )
                data_list.append(data)
                print("  Read analysis data for time:", time)

            except Exception as e:
                print(e)
                print(
                    f"Unable to read analysis data for {time}, skipping this time step."
                )

    elif reader.stream.type == "forecast":
        # forecast begins at 21:30 the day before, where the "missing" analysis data is from the day before
        forecast_start_dt = fdate_dt - timedelta(hours=2, minutes=30)
        for time in times:
            # Check if before or after forecast date
            if time < forecast_start_dt:
                if reader.__class__.__name__ == "conus2kmfc":
                    reader = DATA_READERS["conus2kmrp"]()
                if reader.__class__.__name__ == "conus2kmfc_lcc":
                    reader = DATA_READERS["conus2kmrp_lcc"]()
                fdate = time.strftime("%Y%m%d_00z")
                pdate = time.strftime("%Y%m%d_%H%Mz")
            else:
                reader = original_reader
                fdate = original_fdate
                pdate = time.strftime("%Y%m%d_%H%Mz")
            try:
                data, lats, lons, meta = reader.read_variable(
                    fdate, pdate, variables=variables
                )
                data_list.append(data)
                print(
                    f"  Read {reader.__class__.__name__} {reader.stream.type} data for",
                    time,
                )
            except Exception as e:
                print(
                    f"  Warning: Unable to read {reader.__class__.__name__} {reader.stream.type} data for {time}, skipping this time step."
                )
                print(f"  {e}")

    # Calculate 24-hour running mean along the time axis (axis=0)
    running_mean_data = np.mean(data_list, axis=0)

    return running_mean_data, lats, lons


def read_climatology_3day_smooth(
    date: Union[str, datetime],
    target_shape: Tuple[int, int],
    climatology_file: Optional[str] = None,
) -> np.ndarray:
    """
    Read climatology data with 3-day running mean smoothing.

    Reads climatology for the previous day, current day, and next day, then
    applies a 3-day running mean filter. Also performs linear interpolation
    within the current day based on hour/minute.

    Parameters
    ----------
    date : str or datetime
        Target date/time for climatology. String format: YYYYMMDD_HHz or YYYYMMDD_HHMMz
    target_shape: Tuple[int, int]
        Target shape (nlats, nlons) for regridding the climatology data
    climatology_file : str, optional
        Path to climatology NetCDF file

    Returns
    -------
    np.ndarray
        Climatology field interpolated to target time and resolution,
        shape (target_lats, target_lons) in Celsius

    Raises
    ------
    FileNotFoundError
        If climatology file does not exist
    RuntimeError
        If error occurs reading climatology data
    """
    # Convert string to datetime if needed
    if isinstance(date, str):
        date = parse_date_string(date)

    if climatology_file is None:
        climatology_file = str(paths.CLIMATOLOGY_FILE)

    if not Path(climatology_file).exists():
        raise FileNotFoundError(f"Climatology file not found: {climatology_file}")

    try:
        ds = netCDF4.Dataset(climatology_file, "r")

        # Get day of year (1-365, no leap years in climatology)
        doy = date.timetuple().tm_yday
        doy = min(doy, 365)  # Cap at 365 for edge cases

        # Get previous and next days (with bounds checking)
        doy_prev = max(1, doy - 1)
        doy_next = min(365, doy + 1)

        # Read 3 days of climatology
        # Note: doy is 1-indexed, but array indices are 0-indexed
        clim_prev = ds.variables["t2mmeanclim"][doy_prev - 1, :, :]
        clim_curr = ds.variables["t2mmeanclim"][doy - 1, :, :]
        clim_next = ds.variables["t2mmeanclim"][doy_next - 1, :, :]

        ds.close()

        # Transpose from (lon, lat) to (lat, lon) if needed
        if clim_prev.shape[0] > clim_prev.shape[1]:
            # Assuming lon > lat, so it's (lon, lat)
            clim_prev = clim_prev.T
            clim_curr = clim_curr.T
            clim_next = clim_next.T

        # Time interpolation within current day
        hour_frac = (date.hour + date.minute / 60.0) / 24.0
        clim_inst = clim_curr * hour_frac + clim_prev * (1.0 - hour_frac)

        # 3-day running mean for smoothing
        clim_smooth = (clim_prev + clim_inst + clim_next) / 3.0

        # Regrid to target resolution if needed
        if clim_smooth.shape != target_shape:
            print(f"Regridding climatology from {clim_smooth.shape} to {target_shape}")
            clim_smooth = regrid_data(clim_smooth, target_shape[1], target_shape[0])

        return clim_smooth

    except Exception as e:
        raise RuntimeError(f"Error reading climatology: {e}")


def read_merra2_reference_topography(target_lons: int, target_lats: int) -> np.ndarray:
    """
    Read MERRA-2 reference topography (surface geopotential height) from the constant collection const_2d_asm_Nx.

    Parameters
    ----------
    target_lons : int
        Number of longitude points for target grid
    target_lats : int
        Number of latitude points for target grid

    Returns
    -------
    np.ndarray
        Reference topography in meters, shape (target_lats, target_lons)
    """
    try:
        ds = netCDF4.Dataset(paths.MERRA2_PHIS_2KM, "r")
        merra2_phis = ds.variables["PHIS"][:]
        ds.close()
        print(
            f"Read MERRA2 regridded PHIS from {paths.MERRA2_PHIS_2KM}: shape {merra2_phis.shape}, min {merra2_phis.min()}, max {merra2_phis.max()}"
        )
    except FileNotFoundError:
        # Use MERRA-2 reader
        merra2_reader = DATA_READERS["merra2_constant"]()
        merra2_phis, _, _, meta = merra2_reader.read_constant_variable(
            variables=["PHIS"]
        )  # Load PHIS variable

        # Regrid to target resolution if needed
        if merra2_phis.shape != (target_lats, target_lons):
            print(
                f"Regridding MERRA-2 reference topography  from {merra2_phis.shape} to ({target_lats}, {target_lons})"
            )
            merra2_phis = regrid_data(merra2_phis, target_lons, target_lats)
            meta.update({"notes": "regridded from MERRA2 grid to target latlons"})

    return merra2_phis


def regrid_data(
    data: np.ndarray,
    target_lons: int,
    target_lats: int,
    order: int = 1,
) -> np.ndarray:
    """
    Regrid data to target resolution using interpolation. Uses scipy's ndimage.zoom with configurable interpolation order.

    Parameters
    ----------
    data : np.ndarray
        Input data, shape (nlats, nlons)
    target_lons : int
        Target number of longitude points
    target_lats : int
        Target number of latitude points
    order : int, optional
        Interpolation order (0=nearest, 1=linear, 3=cubic). Default: 1 (linear)

    Returns
    -------
    np.ndarray
        Regridded data, shape (target_lats, target_lons)

    Raises
    ------
    ValueError
        If input data dimensions are invalid
    """
    if len(data.shape) != 2:
        raise ValueError(f"Expected 2D data, got shape {data.shape}")

    current_lats, current_lons = data.shape
    if current_lats == 0 or current_lons == 0:
        raise ValueError("Input data has zero dimension")

    zoom_factors = (target_lats / current_lats, target_lons / current_lons)
    regridded = ndimage.zoom(data, zoom_factors, order=order)
    return regridded


def calculate_temperature_anomaly(
    t2m: np.ndarray,
    climatology: np.ndarray,
    model_elevation: np.ndarray,
    reference_elevation: Optional[np.ndarray] = None,
    lapse_rate: float = LAPSE_RATE,
) -> np.ndarray:
    """
    Calculate temperature anomaly with lapse rate correction.

    Computes anomaly accounting for elevation differences between model and
    reference topography using a specified lapse rate (typically 6°C/km).

    Parameters
    ----------
    t2m : np.ndarray
        2-meter temperature in Kelvin, shape (nlats, nlons)
    climatology: np.ndarray
        Climatology in Kelvin, shape (nlats, nlons)
    model_elevation : np.ndarray
        Model topography in meters, shape (nlats, nlons)
    reference_elevation : np.ndarray, optional
        Reference topography in meters, shape (nlats, nlons).
        If None, uses model_elevation (no lapse correction applied).
    lapse_rate : float, optional
        Atmospheric lapse rate in °C/km. Default: 6.0

    Returns
    -------
    np.ndarray
        Temperature anomaly in Kelvin/Celsius, shape (nlats, nlons)

    Notes
    -----
    The anomaly formula is:
        anomaly = T2M - (Climatology - lapse_rate * (model_elev - ref_elev) / 1000)

    The lapse rate correction accounts for elevation differences between the
    model and reference topography. This prevents spurious anomalies in
    mountainous regions where model topography differs from the reference
    (typically MERRA-2 at ~0.5° resolution).

    """

    # Convert geopotential to height in meters (PHIS / g)
    model_elevation_m = model_elevation / GRAVITY
    try:
        reference_elevation = read_merra2_reference_topography(
            t2m.shape[1], t2m.shape[0]
        )
        reference_elevation_m = reference_elevation / GRAVITY
        # Calculate lapse rate correction (°C/km * km = °C)
        elev_diff = model_elevation_m - reference_elevation_m  # meters
        lapse_correction = lapse_rate * (elev_diff / 1000.0)  # °C
    except:
        print(
            "Unable to read MERRA-2 reference topography, skipping lapse rate correction."
        )
        lapse_correction = np.zeros_like(t2m)

    # Compute anomaly
    anomaly = t2m - (climatology - lapse_correction)

    return anomaly
