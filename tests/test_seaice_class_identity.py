"""Which threshold and water category a sea-ice melt crossing takes: the classifying land surface's own.

The class change at a crossing (woof.ocean.seaice.convert_melt_crossings, WRF v4.6.1
phys/module_surface_driver.F:1761-1781) must use the threshold the land surface classifies XICE by, or a column
the ice model takes below it still classifies glacier (GlacierBalanceError code 4 on a global 30 km forecast).
The real-column checks are in tests/test_seaice_class_crossing.py.
"""
from types import SimpleNamespace


def test_class_identity_follows_the_land_surface_that_classifies():
    from woof.ocean.seaice import class_identity
    cfg = SimpleNamespace(fractional_seaice=0)
    nmp = SimpleNamespace(xice_threshold=0.02, land_use=SimpleNamespace(iswater=17))
    assert class_identity(SimpleNamespace(noahmp_params=nmp), cfg) == (0.02, 17)
    ruc = SimpleNamespace(xice_threshold=0.5, iswater=None, vegetation=SimpleNamespace(name="USGS-RUC"))
    assert class_identity(SimpleNamespace(noahmp_params=None, ruc_params=ruc), cfg) == (0.5, 16)
    noah = SimpleNamespace(lutype="MODIFIED_IGBP_MODIS_NOAH")
    assert class_identity(SimpleNamespace(noah_params=noah), SimpleNamespace(fractional_seaice=1)) == (0.02, 17)
    # A land surface with no land-ice branch: no class to change.
    assert class_identity(SimpleNamespace(), cfg) is None
