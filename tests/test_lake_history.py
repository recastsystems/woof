"""The lake columns' 2-D history (woof.core.lake.LAKE_HISTORY).

Breakage it prevents: with sf_lake_physics = 1, lakeini hands every lake
cell from SEAICE to the lake column, so a lake the model freezes reads as
open water in every history file, and the lake's water temperature and
depth cannot be mapped or checked against observations.
"""
import numpy as np
import pytest

from conftest import requires_gpu


def test_every_lake_history_field_has_a_history_schema_row():
    from woof.core.lake import LAKE_HISTORY
    from woof.io.wrf_output_schema import HISTORY_FIELDS_BY_NETCDF_NAME
    for name, (_, units) in LAKE_HISTORY.items():
        row = HISTORY_FIELDS_BY_NETCDF_NAME[name]
        assert row.netcdf_name == name and row.units == units


@pytest.mark.gpu
@requires_gpu
def test_reductions_read_the_right_words_and_zero_outside_lakes():
    import cupy as cp
    from woof.core.lake import lake_history_fields
    from woof.core.lake_schema import (LAKE_STATE_LAYOUT, LAKE_STATE_WORDS,
                                        LAKE_STATIC_LAYOUT, LAKE_STATIC_WORDS)

    def offset(layout, wanted):
        at = 0
        for name, size in layout:
            if name == wanted:
                return at
            at += size
        raise KeyError(wanted)

    ny, nx = 3, 4
    columns = np.zeros((LAKE_STATE_WORDS, ny, nx), np.float32)
    static = np.zeros((LAKE_STATIC_WORDS, ny, nx), np.float32)
    ice, t_lake = offset(LAKE_STATE_LAYOUT, "lake_icefrac3d"), offset(LAKE_STATE_LAYOUT, "t_lake3d")
    dz = offset(LAKE_STATIC_LAYOUT, "dz_lake3d")
    columns[ice + 0] = 1.0          # top layer frozen
    columns[ice + 1] = 0.5          # half the second layer
    static[dz + 0] = 0.1
    static[dz + 1] = 1.0
    columns[t_lake] = 272.5
    columns[offset(LAKE_STATE_LAYOUT, "t_grnd2d")] = 270.0
    columns[offset(LAKE_STATE_LAYOUT, "h2osno2d")] = 3.0
    columns[offset(LAKE_STATE_LAYOUT, "snowdp2d")] = 0.02
    static[offset(LAKE_STATIC_LAYOUT, "lakedepth2d")] = 9.5
    mask = np.zeros((ny, nx), np.float32)
    mask[1, 2] = 1
    out = {k: cp.asnumpy(v) for k, v in lake_history_fields(
        {"lake_columns": cp.asarray(columns), "lake_static": cp.asarray(static),
         "lakemask": cp.asarray(mask)}).items()}
    lake = mask == 1
    expected = {"LAKE_ICEFRAC": 1.0, "LAKE_ICE_THICKNESS": np.float32(0.1) + np.float32(0.5),
                "T_LAKE_SFC": 272.5, "T_GRND2D": 270.0, "LAKEDEPTH2D": 9.5,
                "H2OSNO2D": 3.0, "SNOWDP2D": 0.02}
    from woof.core.lake import LAKE_TEMPERATURES
    for name, value in expected.items():
        assert out[name].dtype == np.float32 and out[name].shape == (ny, nx)
        np.testing.assert_allclose(out[name][lake], value, rtol=1e-6, err_msg=name)
        if name in LAKE_TEMPERATURES:
            assert np.isnan(out[name][~lake]).all(), name   # missing, not 0 K
        else:
            assert not out[name][~lake].any(), name


@pytest.mark.gpu
@requires_gpu
def test_a_started_lake_reports_its_start_skin_and_depth():
    import cupy as cp
    from woof.core.lake import initialize_lake, lake_history_fields

    shape = (2, 3)
    fields = {
        "tsk": cp.full(shape, 273.4, cp.float32),
        "lakemask": cp.asarray([[0, 1, 0], [0, 0, 1]], cp.float32),
        "isltyp": cp.full(shape, 3, cp.float32),
        "snow": cp.zeros(shape, cp.float32),
        "xice": cp.zeros(shape, cp.float32),
        "xland": cp.full(shape, 2.0, cp.float32),
        "ivgtyp": cp.full(shape, 17, cp.float32),
    }
    depth = cp.asarray([[0, 9.0, 0], [0, 0, 120.0]], cp.float32)
    initialize_lake(fields, latitude=cp.full(shape, 46.2, cp.float32), lake_depth=depth)
    out = {k: cp.asnumpy(v) for k, v in lake_history_fields(fields).items()}
    lake = cp.asnumpy(fields["lakemask"]) == 1
    np.testing.assert_allclose(out["T_LAKE_SFC"][lake], 273.4, rtol=1e-6)
    np.testing.assert_allclose(out["LAKEDEPTH2D"][lake], [9.0, 120.0], rtol=1e-6)
    assert not out["LAKE_ICEFRAC"].any() and not out["LAKE_ICE_THICKNESS"].any()
