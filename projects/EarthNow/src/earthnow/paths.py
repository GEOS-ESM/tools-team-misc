"""
Central path configuration for EarthNow / WxMaps.

All hardcoded filesystem paths live here. Override the base roots via
environment variables to adapt to a different HPC cluster or local install:

    EARTHNOW_G6DEV_PUB   — shared g6dev published data root
    EARTHNOW_OSSE2_ROOT  — OSSE2 project data root
    EARTHNOW_GMAO_OPS    — GMAO ops published data root
    EARTHNOW_CITIES_DIR  — city data files directory
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:

    def load_dotenv(*args, **kwargs):
        return False


CONFIG_DIR = Path(__file__).resolve().parent
load_dotenv(CONFIG_DIR / ".env")


def env_check(name: str, default: str | Path) -> str:
    return str(os.environ.get(name, default))


def env_path(name: str, default: str | Path) -> Path:
    return Path(env_check(name, default))


# ---------------------------------------------------------------------------
# DATA URIS
# ---------------------------------------------------------------------------

# Note: uris are currently hardcoded into the data readers?
MERRA2_URI = env_check(
    "EARTHNOW_MERRA2_URI",
    "/discover/nobackup/projects/gmao/merra2/data/pub/products/MERRA2_all/Y%Y/M%m/MERRA2.$collection.%Y%m%d.nc4",
)

CONUS2KMRP_URI = env_check(
    "EARTHNOW_CONUS2KMRP_URI",
    "/discover/nobackup/projects/gmao/osse2/HWT/CONUS02KM/Feature-c2160_L137/holding/$collection/%Y%m/Feature-c2160_L137.$collection.%Y%m%d_%H%Mz.nc4",
)

CONUS2KMFC_URI = env_check(
    "EARTHNOW_CONUS2KMFC_URI",
    "/discover/nobackup/projects/gmao/osse2/HWT/CONUS02KM/Feature-c2160_L137/forecasts/CYCLED_REPLAY_P10800_C21600_T21600_%%Y%%m%%d_%%Hz/GEOS.$collection.%Y%m%d_%H%Mz.nc4",
)

GEOS_FP_URI = env_check(
    "EARTHNOW_GEOS_FP_URI", "/discover/nobackup/projects/gmao/gmao_ops/pub"
)


# ---------------------------------------------------------------------------
# Base roots
# ---------------------------------------------------------------------------

_G6DEV_PUB = env_path(
    "EARTHNOW_G6DEV_PUB", "/discover/nobackup/projects/gmao/g6dev/pub"
)
_OSSE2_ROOT = env_path("EARTHNOW_OSSE2_ROOT", "/discover/nobackup/projects/gmao/osse2")
_GMAO_OPS = env_path(
    "EARTHNOW_GMAO_OPS", "/discover/nobackup/projects/gmao/gmao_ops/pub"
)
_GMAO_SHARE_OPS = env_path(
    "EARTHNOW_GMAO_SHARE_OPS", "/discover/nobackup/projects/gmao/share/gmao_ops"
)

_CARTOPY_CONFIG = env_path("CARTOPY_CONFIG", "/discover/swdev/gmao-tools/Visualization")
# Set cartopy.config['data_dir'] = CARTOPY_CONFIG to use existing natural earth


# ---------------------------------------------------------------------------
# Derived constants
# ---------------------------------------------------------------------------
COLORTABLE_DIR = env_path("EARTHNOW_COLORTABLE_DIR", _G6DEV_PUB / "ColorTables")
BASE_IMAGE_DIR = env_path("EARTHNOW_BASE_IMAGE_DIR", _G6DEV_PUB / "BMNG")
GSHHS_DIR = env_path("EARTHNOW_GSHHS_DIR", _OSSE2_ROOT / "GSHHG" / "v2.3.7")
NWS_SHAPEFILE_DIR = env_path(
    "EARTHNOW_NWS_SHAPEFILE_DIR", _OSSE2_ROOT / "TSE_staging" / "SHAPE_FILES" / "ALL"
)
SEA_ICE_DIR = env_path(
    "EARTHNOW_SEA_ICE_DIR",
    _GMAO_SHARE_OPS
    / "fvInput"
    / "g5gcm"
    / "bcs"
    / "realtime"
    / "OSTIA_REYNOLDS"
    / "2880x1440",
)
LCC_GRID_FILE = env_path(
    "EARTHNOW_LCC_GRID_FILE", _OSSE2_ROOT / "stage" / "BCS_FILES" / "lambert_grid.nc4"
)

# Experiment / data reader defaults
DEFAULT_HWT_EXP_PATH = env_path("EARTHNOW_DEFAULT_HWT_EXP_PATH", _OSSE2_ROOT / "HWT")
DEFAULT_GENCAST_EXP_PATH = env_path(
    "EARTHNOW_DEFAULT_GENCAST_EXP_PATH", _OSSE2_ROOT / "GenCast_FP"
)
DEFAULT_GEOS_FP_BASE = env_path("EARTHNOW_DEFAULT_GEOS_FP_BASE", _GMAO_OPS)

# Mapping objects
CITIES_DIR = env_path("EARTHNOW_CITIES_DIR", _CARTOPY_CONFIG / "cities")

# Climatology data
CLIMATOLOGY_FILE = env_path(
    "EARTHNOW_CLIMATOLOGY_FILE",
    "/discover/nobackup/npthomas/MERRA2/dailyavgs/daily_climatology/temperature_climatology_19912020.nc",
)

# Static model phis data (written from model output, not time dependent)
MODEL_PHIS = env_path(
    "MODEL_PHIS", "/discover/nobackup/hzafar/EarthNow/static/model_phis_2km.nc4"
)
# Static merra2 phis data (regridded to match model phis)
MERRA2_PHIS_2KM = env_path(
    "MERRA2_PHIS_KM", "/discover/nobackup/hzafar/EarthNow/static/merra2_phis_2km.nc4"
)

SHAPEFILES_PATH = env_path("SHAPEFILES_PATH", _CARTOPY_CONFIG / "shapefiles")

COUNTRY_BORDERS = env_path(
    "COUNTRY_BORDERS",
    SHAPEFILES_PATH / "state_dep_files" / "data" / "DoS_LSIB_v11_4_24Feb2025.shp",
)

STATE_BORDERS_5M = env_path(
    "COUNTRY_BORDERS",
    SHAPEFILES_PATH / "US_census_files" / "cb_2018_us_state_5m.shp",
)

COUNTY_BORDERS_5M = env_path(
    "COUNTRY_BORDERS",
    SHAPEFILES_PATH / "US_census_files" / "cb_2018_us_county_5m.shp",
)

ROADS_10M = env_path(
    "ROADS_10M",
    SHAPEFILES_PATH / "natural_earth" / "cultural" / "ne_10m_roads.shp",
)

ROADS_MAJOR_10M = env_path(
    "ROADS_MAJOR_10M",
    SHAPEFILES_PATH / "natural_earth" / "cultural" / "ne_10m_roads_major.shp",
)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def colortable(filename: str) -> Path:
    return COLORTABLE_DIR / filename


def city_file(filename: str) -> Path:
    return CITIES_DIR / filename
