"""
2-Meter Temperature Anomaly Product

Generates temperature anomaly plots (°C deviation from climatology) with lapse rate
correction for elevation differences between model and reference topography.

Based on IDL script: ploteic_tanom2.pro
See docs/T2M_ANOMALY.md for full documentation.
"""

import numpy as np
import cartopy.crs as ccrs
from matplotlib.colors import LinearSegmentedColormap, Normalize
from earthnow.products.registry import register
from earthnow.wxmaps_climatology_utils import (
    read_climatology_3day_smooth,
    calculate_temperature_anomaly,
)
from earthnow.data_readers.conus2kmrp import conus2kmrp
import logging

logger = logging.getLogger(__name__)

variable = "t2anom"
# ------------------------------------------------------------------
# Temperature Anomaly Colormap + Levels (°C)
# ------------------------------------------------------------------
# -21°C to +21°C anomaly range with 256 smooth color interpolation

ANOMALY_COLORS = (
    np.array(
        [
            [95, 27, 136],  # -21°C (byte 0)
            [159, 31, 130],  # -19°C (byte 12)
            [204, 97, 175],  # -17°C (byte 24)
            [214, 195, 229],  # -15°C (byte 36)
            [68, 103, 238],  # -13°C (byte 48)
            [8, 19, 81],  # -11°C (byte 60)
            [16, 18, 104],  #  -9°C (byte 72)
            [78, 86, 158],  #  -7°C (byte 85)
            [111, 138, 203],  #  -5°C (byte 97)
            [155, 199, 240],  #  -3°C (byte 109)
            [249, 250, 253],  #  -1°C (byte 121)
            [251, 254, 254],  #   0°C (byte 127)
            [253, 245, 142],  #   1°C (byte 133)
            [253, 146, 73],  #   3°C (byte 145)
            [249, 55, 21],  #   5°C (byte 157)
            [172, 9, 10],  #   7°C (byte 170)
            [101, 0, 5],  #   9°C (byte 182)
            [74, 29, 26],  #  11°C (byte 194)
            [104, 71, 64],  #  13°C (byte 206)
            [171, 127, 116],  #  15°C (byte 218)
            [251, 179, 189],  #  17°C (byte 230)
            [210, 79, 81],  #  19°C (byte 242)
            [162, 20, 35],  #  21°C (byte 255)
        ]
    )
    / 255.0
)

ANOMALY_LEVELS = [
    -21,
    -19,
    -17,
    -15,
    -13,
    -11,
    -9,
    -7,
    -5,
    -3,
    -1,
    0,
    1,
    3,
    5,
    7,
    9,
    11,
    13,
    15,
    17,
    19,
    21,
]

# ------------------------------------------------------------------
# Main product function
# ------------------------------------------------------------------


@register("temperature_2m_anomaly_EarthNow")
def plot_temperature_2m_anomaly(fig, ax, plotter, reader, args):
    """
    Plot 2-meter Temperature Anomaly (°C) with lapse rate correction.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure object
    ax : matplotlib.axes.Axes
        Axes object
    plotter : wxvis.Plotter
        Plotter instance with map configuration
    reader : DataReader
        Data reader instance
    args : argparse.Namespace
        Command-line arguments with fdate, pdate, colorbar, etc.

    Notes
    -----
    Anomaly calculation includes:
    - 3-day running mean climatology (previous, current, next day)
    - Lapse rate correction for elevation differences (6°C/km)

    Data sources:
    - T2M: From model forecast data (GEOS)
    - Climatology: 1991-2020 baseline (3-day smoothing)
    - Topography: Static model elevation grid + MERRA-2 reference
    """

    # Read T2M data from model
    data, lats, lons, _ = reader.read_variable(
        args.fdate, args.pdate, variables=["TMP_2M", "T2M"]
    )
    # print(meta)
    logger.debug(
        f"\nModel T2M data shape: {data.shape}, min {data.min()}, max {data.max()}"
    )
    # Read in model elevation special (not time dependent)
    # Note lcc will not work with this product, but it is only in the config for latlon
    phis_reader = conus2kmrp()
    model_elevation, _, _, _ = phis_reader.read_variable(
        "20261101_00z",
        "20261101_0130z",  # Read custom datetime for PHIS since its only in the tavg times
        variables=["PHIS"],
    )

    # These should be the same resolution
    if model_elevation.shape != data.shape:
        raise ValueError(
            f"Model elevation shape {model_elevation.shape} does not match T2M shape {data.shape}"
        )

    # Convert geopotential to height in meters
    model_elevation = model_elevation / 9.80665
    logger.debug(
        f"Model elevation (PHIS) shape: {model_elevation.shape}, min {model_elevation.min()}, max {model_elevation.max()}"
    )

    # Read climatology with 3-day smoothing, return matching data.shape
    climatology = read_climatology_3day_smooth(args.pdate, data.shape)
    logger.debug(
        f"Climatology shape: {climatology.shape}, min {climatology.min()}, max {climatology.max()}"
    )

    # Calculate anomaly
    anomaly = calculate_temperature_anomaly(
        data,
        climatology,
        model_elevation,
    )
    logger.debug(
        f"Temperature anomaly calculated: shape {anomaly.shape}, min {anomaly.min()}, max {anomaly.max()}"
    )

    vmin, vmax = min(ANOMALY_LEVELS), max(ANOMALY_LEVELS)

    # ------------------------------------------------------------------
    # Colormap + normalization
    # ------------------------------------------------------------------
    norm = Normalize(vmin=vmin, vmax=vmax)

    # Create colormap with normalized positions for each level
    # Normalize levels to [0, 1] range
    normalized_positions = (np.array(ANOMALY_LEVELS) - vmin) / (vmax - vmin)
    cmap = LinearSegmentedColormap.from_list(
        "EarthNow_temperature_2m_anomaly",
        list(zip(normalized_positions, ANOMALY_COLORS)),
        N=256,
    )

    # ------------------------------------------------------------------
    # Plot field
    # ------------------------------------------------------------------
    # Crop data to view
    lats, lons, anomaly = plotter.crop_data_to_view(lats, lons, anomaly)
    plot = ax.pcolormesh(
        lons,
        lats,
        anomaly,
        cmap=cmap,
        norm=norm,
        transform=ccrs.PlateCarree(),
        shading="nearest",
        zorder=4,
    )

    # Generate colorbar if requested
    if args.colorbar:
        from earthnow.wxmaps_utils import build_and_save_colorbars

        ticks = np.arange(-20, 22, 2)  # Tick every 2°C

        build_and_save_colorbars(
            plot,
            ticks,
            variable,
            "2-Meter Temperature Anomaly (°C)",
            tick_labelsize=42,
        )

    return plot
