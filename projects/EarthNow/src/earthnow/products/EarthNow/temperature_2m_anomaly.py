"""
2-Meter Temperature Anomaly Product

Generates temperature anomaly plots (°C deviation from climatology) with lapse rate
correction for elevation differences between model and reference topography.

Based on IDL script: ploteic_tanom2.pro
See docs/T2M_ANOMALY.md for full documentation.
"""

import numpy as np
import cartopy.crs as ccrs
from matplotlib.colors import (
    LinearSegmentedColormap,
    Normalize,
)
from earthnow.products.registry import register
from earthnow.wxmaps_climatology_utils import (
    read_climatology_3day_smooth,
    calculate_temperature_anomaly,
)
from earthnow.data_readers.conus2kmrp import conus2kmrp
import logging

logger = logging.getLogger(__name__)

variable = "tanom"
# ------------------------------------------------------------------
# Temperature Anomaly Colormap + Levels (°C)
# ------------------------------------------------------------------
# -21°C to +21°C anomaly range with 256 smooth color interpolation

ANOMALY_COLORS = (
    np.array(
        [
            [95, 27, 136],  # dark purple | -21°C (byte 0)
            [159, 31, 130],  # magenta-purple | -19°C (byte 12)
            [204, 97, 175],  # light magenta | -17°C (byte 24)
            [214, 195, 229],  # pale lavender | -15°C (byte 36)
            [68, 103, 238],  # bright blue | -13°C (byte 48)
            [8, 19, 81],  # very dark navy | -11°C (byte 60)
            [16, 18, 104],  # dark navy | -9°C (byte 72)
            [49, 56, 123],  # slate blue | -7°C (byte 78)
            [78, 86, 158],  # muted blue | -5°C (byte 85)
            [111, 138, 203],  # cornflower blue | -3°C (byte 97)
            [155, 199, 240],  # light blue | -1°C (byte 109)
            [193, 224, 254],  # pale blue | -0.5°C (byte 115)
            [255, 255, 255],  # white | 0°C (byte 127)
            [252, 220, 125],  # light yellow | +0.5°C (byte 139)
            [253, 146, 73],  # orange | +1 °C (byte 145)
            [249, 55, 21],  # red-orange | +3°C (byte 157)
            [172, 9, 10],  # dark red | +5°C (byte 170)
            [101, 0, 5],  # dark maroon | +7°C (byte 182)
            [74, 29, 26],  # dark brown | +9°C (byte 194)
            [104, 71, 64],  # brown-grey | +11°C (byte 206)
            [171, 127, 116],  # taupe | +13°C (byte 218)
            [207, 165, 157],  # light taupe | +15°C (byte 224)
            [231, 122, 128],  # salmon pink | +17°C (byte 236)
            [210, 79, 81],  # light red | +19°C (byte 242)
            [162, 20, 35],  # deep red | +21°C (byte 255)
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
    -0.5,
    0.5,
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
# print(f"COLORS: {len(ANOMALY_COLORS)}, LEVELS: {len(ANOMALY_LEVELS)}")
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
    print(
        f"Temperature anomaly calculated: shape {anomaly.shape}, min {anomaly.min()}, max {anomaly.max()}"
    )

    # ------------------------------------------------------------------
    # Colormap + normalization
    # ------------------------------------------------------------------
    cmap = LinearSegmentedColormap.from_list(
        "EarthNow_temperature_2m_anomaly",
        ANOMALY_COLORS,
        N=256,
    )
    norm = Normalize(min(ANOMALY_LEVELS), max(ANOMALY_LEVELS))
    # ------------------------------------------------------------------
    # Plot field
    # ------------------------------------------------------------------
    # Crop data to view
    lats, lons, anomaly = plotter.crop_data_to_view(lats, lons, anomaly)
    # alpha = np.where(np.abs(anomaly) < 1.0, 0.5, 1.0)  # Mask out |anomalies| < 0.5°C
    # I decided to turn off the alpha and have no basemap. This will show consistently on the the map that white = close to climatology over ocean and land
    plot = ax.pcolormesh(
        lons,
        lats,
        anomaly,
        cmap=cmap,
        norm=norm,
        # alpha=alpha,
        transform=ccrs.PlateCarree(),
        shading="gouraud",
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
            tick_labelsize=50,
        )

    return plot
