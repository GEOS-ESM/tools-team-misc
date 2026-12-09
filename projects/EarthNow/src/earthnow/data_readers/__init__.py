"""
Data reader package for WxMaps
"""

from .registry import DATA_READERS

# Import modules so they self-register (import the modules, not functions from them)
from . import geos_cycled_replays
from . import geos_forward_processing
from . import gencast_geos_fp
from . import conus2kmfc
from . import conus2kmrp
from . import conus2kmfc_lcc
from . import conus2kmrp_lcc
from . import merra2
from . import merra2_constant

__all__ = ["DATA_READERS"]
