"""The WOOF-ArWen route starts from the init's land fields and MPAS's landuse_init_forMPAS, not from woof's fill values.

THE BREAKAGE THIS PREVENTS: rrfs_v2_dev and rrfs_v2_tempo_candidate ran open water at albedo 0.20 for the whole forecast
(MPAS: 0.08) and RUC land at background albedo 0.20, snow albedo 0.65 and green range 10 to 90 per cent on every cell."""
from dataclasses import make_dataclass
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("woof.core.mpas_column_suite")

from woof.hex import cuda_suite_physics_v841 as suite
from woof.hex.physics_suites import resolve_physics
from test_physics_suite_row import NCOL, _frozen_values

f32 = np.float32
FILL = dict(albedo=0.20, albbck=0.20, emiss=0.95, embck=0.95, snoalb=0.65, shdmin=10.0, shdmax=90.0, lai=5.09)


def _values():
    """Forest, desert, snow on grass, open water, a half-frozen sea cell, forest south of the equator."""
    v = _frozen_values()
    v.update(microphysics_scheme="tempo", cumulus_scheme=None, cumulus_seconds=None, gf_ishallow=0,
             latitude_deg=np.array([45, 25, 60, 30, 70, -40], f32),
             ivgtyp=np.array([4, 16, 10, 17, 15, 4], np.int32), xland=np.array([1, 1, 1, 2, 1, 1], f32),
             landmask=np.array([1, 1, 1, 0, 0, 1], f32), xice=np.array([0, 0, 0, 0, 0.5, 0], f32),
             shdmin=np.array([20, 0, 5, 0, 0, 30], f32), shdmax=np.array([85, 3, 60, 0, 0, 90], f32),
             sfc_albbck=np.array([0.12, 0.38, 0.19, 0.08, 0.08, 0.13], f32),
             snoalb=np.array([0.35, 0.5, 0.72, 0.08, 0.08, 0.35], f32), snowc=np.array([0, 0, 1, 0, 0, 0], f32))
    v["lai"] = np.array([3.0, 0.1, 0.4, 0.0, 0.0, 2.5], f32)
    return v


@pytest.mark.parametrize("name", ("rrfs_v2_dev", "rrfs_v2_tempo_candidate"))
def test_the_stand_ins_start_from_the_land_the_init_carries(name):
    from woof.core.mpas_column_suite import orographic_statistic_names
    row = resolve_physics(name, mesh="conus12km")
    oro = {k: np.ones(NCOL, f32) for k in orographic_statistic_names("gsl")}
    values = _values()
    sealed = suite.seal_constructor(suite.constructor_values_for(
        values, row_name=row.backend_row, orographic_statistics=oro, cell_area_m2=np.full(NCOL, 9e6)))
    fields = {k: np.full((1, NCOL), v, f32) for k, v in FILL.items()}
    ruc = SimpleNamespace(rdlai2d=False)
    seam = SimpleNamespace(_driver=SimpleNamespace(fields=fields, ruc_params=ruc),
                           _cfg=make_dataclass("Cfg", ["rdlai2d"])(False), **{k: None for k in (
        "run_phase1", "run_phase2", "export_state", "restore_state", "accumulated_precipitation",
        "surface_classification")}, selection=sealed.selection)
    backend = object.__new__(suite.PersistentSuiteCudaPhysicsBackendV841)
    backend._constructor, backend._factory = sealed, lambda **k: seam
    backend._validate_surface_classification = lambda s: None
    engine = backend._engine_kwargs()
    assert not {"shdmin", "sfc_albbck", "snoalb", "snowc", "lai"} & (set(engine) | set(engine.get("surface", {})))
    try:
        backend._new_seam()
    except (AttributeError, TypeError):   # what follows the bind needs a real engine seam
        pass
    winter = values["start_time"].timetuple().tm_yday not in range(105, 288)
    np.testing.assert_allclose(fields["albedo"][0, [0, 1, 2, 3, 5]], [0.12, 0.38, 0.72, 0.08, 0.13], rtol=1e-6)
    np.testing.assert_allclose(fields["albbck"][0, [0, 1, 2, 3, 5]], [0.12, 0.38, 0.19, 0.08, 0.13], rtol=1e-6)
    # Emissivity and the ice row are the land-use table's own numbers for the season of each hemisphere.
    from woof.core.landuse import load_landuse_table
    table = load_landuse_table("MODIFIED_IGBP_MODIS_NOAH").values
    s = 1 if winter else 0
    for i, category in enumerate((4, 16, 10, 17)):
        assert fields["emiss"][0, i] == f32(table[s, category - 1, 2])
    assert fields["emiss"][0, 5] == f32(table[1 - s, 3, 2])      # the other season south of the equator
    ice = table[s, 14]
    assert fields["albedo"][0, 4] == pytest.approx(0.5 * ice[0] / 100 + 0.5 * 0.08, rel=1e-6)
    np.testing.assert_array_equal(fields["shdmax"][0], values["shdmax"])
    np.testing.assert_array_equal(fields["shdmin"][0], values["shdmin"])
    np.testing.assert_array_equal(fields["snoalb"][0], values["snoalb"])
    # RUC keeps the start's leaf area, as NOAA's fork and the HRRR do; the table has 5.1 for a May field with 0.9.
    np.testing.assert_array_equal(fields["lai"][0], values["lai"])
    assert ruc.rdlai2d and seam._cfg.rdlai2d


def test_a_field_out_of_range_is_refused_by_name():
    from woof.core.mpas_column_suite import orographic_statistic_names
    row = resolve_physics("rrfs_v2_dev", mesh="conus12km")
    values = dict(_values(), sfc_albbck=np.full(NCOL, 18.0, f32))     # per cent, not a fraction
    with pytest.raises(ValueError, match="sfc_albbck"):
        suite.seal_constructor(suite.constructor_values_for(
            values, row_name=row.backend_row, cell_area_m2=np.full(NCOL, 9e6),
            orographic_statistics={k: np.ones(NCOL, f32) for k in orographic_statistic_names("gsl")}))
