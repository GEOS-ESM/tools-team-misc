import netCDF4 as nc
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from .observation import Observation
from .registry import register


@register("AERDB_L2_VIIRS_NOAA20")
class AERDB_L2_VIIRS_NOAA20(Observation):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.obs_category = "Polar Orbiting"
        self.legend_category = "NOAA-20 VIIRS"
        self.isis = "none"

        self.set_grid_method("h3", 3)

    def read(self, filename):

        base_epoch = np.datetime64("1993-01-01T00:00:00")

        ds = nc.Dataset(filename, mode="r")
        lats = np.ma.filled(ds.variables["Latitude"][:], np.nan)
        lons = np.ma.filled(ds.variables["Longitude"][:], np.nan)
        
        # Scan_Start_Time is stored in seconds since 1993-01-01 00:00:00 (TAI93)
        times = np.ma.filled(ds.variables["Scan_Start_Time"][:], np.nan)

        # Read AOT (550 nm) and QA Flags
        aot_land = np.ma.filled(ds.variables["Aerosol_Optical_Thickness_550_Land"][:], np.nan)
        qa_land = np.ma.filled(ds.variables["Aerosol_Optical_Thickness_QA_Flag_Land"][:], 0)

        aot_ocean = np.ma.filled(ds.variables["Aerosol_Optical_Thickness_550_Ocean"][:], np.nan)
        qa_ocean = np.ma.filled(ds.variables["Aerosol_Optical_Thickness_QA_Flag_Ocean"][:], 0)

        #  Apply Quality Control (QA >= 2)
        valid_land = (qa_land >= 2) & np.isfinite(aot_land)
        valid_ocean = (qa_ocean >= 2) & np.isfinite(aot_ocean)

        aot_combined = np.where(valid_land, aot_land, np.where(valid_ocean, aot_ocean, np.nan))
        qa_combined = np.where(valid_land, qa_land, np.where(valid_ocean, qa_ocean, 0))

        #  Filter valid pixels
        valid_mask = np.isfinite(aot_combined) & np.isfinite(lats) & np.isfinite(lons)

        self.lats = lats[valid_mask].flatten()
        self.lons = lons[valid_mask].flatten()
        self.times = times[valid_mask].flatten()
        self.times = base_epoch + self.times.astype("timedelta64[s]")
