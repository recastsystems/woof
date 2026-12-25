"""The WOOF-ArWen route's sun at the ground follows its height between radiation calls, as the MPAS suites' does.

THE BREAKAGE THIS PREVENTS: on rrfs_v2_dev and rrfs_v2_tempo_candidate it stood still for the 15 minutes between calls:
an hour into a 3 km Iowa morning the mean was 6 W/m2 low."""
import numpy as np
import pytest

pytest.importorskip("woof.core.mpas_column_suite")

from woof.hex import cuda_suite_physics_v841 as suite
from woof.hex.physics_suites import resolve_physics
from test_arwen_land_statics import _values
from test_physics_suite_row import NCOL


@pytest.mark.parametrize("name", ("rrfs_v2_dev", "rrfs_v2_tempo_candidate"))
@pytest.mark.parametrize("mode", ("correct", "exact"))
def test_the_stand_ins_ask_the_engine_for_the_every_step_sun(name, mode, monkeypatch):
    monkeypatch.setenv("WOOF_HEX_RUC_SNOW", "hrrr")     # the fast default's row, whatever numerics the tests run in
    from woof.core.mpas_column_suite import orographic_statistic_names
    row = resolve_physics(name, mesh="conus12km")
    values = dict(_values(), physics_mode=mode, physics_correct_skip=())
    oro = {k: np.ones(NCOL, np.float32) for k in orographic_statistic_names("gsl")}
    sealed = suite.seal_constructor(suite.constructor_values_for(
        values, row_name=row.backend_row, orographic_statistics=oro, cell_area_m2=np.full(NCOL, 9e6)))
    assert row.backend_row.startswith("engine_")
    assert int(sealed.physics.get("swint_opt", 0)) == (1 if mode == "correct" else 0)
