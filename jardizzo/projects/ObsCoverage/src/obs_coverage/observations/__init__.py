"""
Observation Data Readers
"""

from .registry import OBS_TYPES

# Import modules so they self-register (import the modules, not functions from them)
from . import aerdb_l2_viirs_snpp, aqua_myd04_l2, terra_myd04_l2, omi_aura_l2_omaero, aerdb_l2_viirs_noaa20, aerdb_l2_viirs_noaa21, tempo_o3tot_l2

__all__ = ["OBS_TYPES"]
