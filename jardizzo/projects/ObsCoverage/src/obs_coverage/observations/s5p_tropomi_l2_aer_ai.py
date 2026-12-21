import netCDF4 as nc
import numpy as np


from xarray.core.indexes import assert_no_index_corrupted
from .observation import Observation
from .registry import register

# data = "/discover/nobackup/jardizzo/aerosols/TropOMI/"
data = "/discover/nobackup/projects/gmao/aero-obs/TropOMI/"


@register("S5P_L2_AER_AI")
class S5P_L2_AER_AI(Observation):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.obs_category = "Polar Orbiting"
        self.legend_category = "Sentinel-5P TROPOMI"
        self.isis = "none"

        self.set_grid_method("h3", 3)

    def read(self, filename):

        ds = nc.Dataset(filename, mode="r").groups["PRODUCT"]
        # The dimension of this data include a scanline coord and a ground_pixel coord, which are used to index the data variables. Read in the data variables but drop time and then broadcast later.
        lats = np.ma.filled(ds.variables["latitude"][0, :, :], np.nan)
        lons = np.ma.filled(ds.variables["longitude"][0, :, :], np.nan)
        # The time data is stored as time (seconds since 2010-01-01 00:00:00 UTC) and delta_time (milliseconds since the start of the file) but there is also a time_utc variable that could greatly simplify that I am using
        # Read in raw utc and convert to datetime64[ms] format
        raw_utc = ds.variables["time_utc"][0, :].astype(str)
        dt_1d = np.array([str(t).rstrip("Z") for t in raw_utc], dtype="datetime64[ms]")
        # Broadcast the time data to match the shape of the lat/lon arrays
        dt_2d = np.broadcast_to(dt_1d[:, None], lats.shape)

        # Read aerosol_index_354_388 and qa values, dropping time again
        qa = np.ma.filled(ds.variables["qa_value"][0, :, :], np.nan)
        uv_aer = np.ma.filled(ds.variables["aerosol_index_354_388"][0, :, :], np.nan)
        # Recommend to exclude pixels with qa < 0.5, as per the S5P TROPOMI product user manual
        valid_mask = (qa >= 0.5) & np.isfinite(uv_aer) & np.isfinite(lats) & np.isfinite(lons)


        #  Filter valid pixels
        self.lats = lats[valid_mask].flatten()
        self.lons = lons[valid_mask].flatten()
        self.times = dt_2d[valid_mask].flatten()
