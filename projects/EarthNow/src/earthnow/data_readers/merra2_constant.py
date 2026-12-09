from types import SimpleNamespace
from .dataservice import DataService
from .registry import register

MERRA2_URI = "/discover/nobackup/projects/gmao/merra2/data/pub/products/MERRA2_all/MERRA2.$collection.00000000.nc4"

MERRA2_VARS = dict(
    PHIS="PHIS.const_2d_asm_Nx",  # Surface geopotential height (static)
)

MERRA2_CONSTANT = SimpleNamespace(
    uri=MERRA2_URI,
    description="MERRA2 Analysis Constant Collection",
    type="analysis",
    title="MERRA2 Analysis Constant Collection",
    grid="latlon",
    vars=MERRA2_VARS,
)


@register("merra2_constant")
class merra2_constant(DataService):
    def __init__(self, **kwargs):
        super().__init__(MERRA2_CONSTANT)
