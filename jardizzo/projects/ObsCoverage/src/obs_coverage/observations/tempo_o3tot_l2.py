import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime

from .observation import Observation
from .registry import register


@register("TEMPO_O3TOT_L2")
class TEMPO_O3TOT_L2(Observation):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.obs_category = "Polar Orbiting"
        self.legend_category = "TEMPO"
        self.isis = "none"

        self.set_grid_method("h3", 3)

    def read(self, filename):

        # Open the 'product' and 'geolocation' groups separately
        prod = xr.open_dataset(filename, group="product")
        geo = xr.open_dataset(filename, group="geolocation", decode_times=False)

        # Extract arrays
        uvai = prod["uv_aerosol_index"].values
        qf = prod["quality_flag"].values
        lat = geo["latitude"].values
        lon = geo["longitude"].values

        # 'time' is 1D along mirror_step; broadcast it to match the 2D (mirror_step, xtrack) grid
        raw_time = geo["time"].values.astype("float64")
        raw_time[(raw_time < 1.35e9) | (raw_time > 1.80e9)] = np.nan
        epoch = np.datetime64("1980-01-06T00:00:00", "ns")
        clean_time = np.full(raw_time.shape, np.datetime64("NaT", "ns"))
        valid = ~np.isnan(raw_time)
        clean_time[valid] = epoch + (raw_time[valid] * 1e9).astype("timedelta64[ns]")
        time_2d = np.broadcast_to(clean_time[:, np.newaxis], uvai.shape)

        # Filter for pixels that pass quality control (quality_flag == 0)
        # and ensure coordinates/data are not NaN
        valid_mask = (
            (qf == 0) & (~np.isnan(uvai)) & (~np.isnan(lat)) & (~np.isnan(lon))
        )

        self.lats = lat[valid_mask].flatten()
        self.lons = lon[valid_mask].flatten()
        self.times = time_2d[valid_mask].flatten()

        prod.close()
        geo.close()
