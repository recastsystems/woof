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
    from woof.core.lake import LAKE_MISSING
    for name, value in expected.items():
        assert out[name].dtype == np.float32 and out[name].shape == (ny, nx)
        np.testing.assert_allclose(out[name][lake], value, rtol=1e-6, err_msg=name)
        assert np.isfinite(out[name]).all(), name
        if name in LAKE_MISSING:      # declared missing, not 0 K and not NaN
            assert (out[name][~lake] == np.float32(LAKE_MISSING[name])).all(), name
        else:                         # WRF's own value there (T_GRND2D included)
            assert not out[name][~lake].any(), name


def _offset(layout, wanted):
    at = 0
    for name, size in layout:
        if name == wanted:
            return at, size
        at += size
    raise KeyError(wanted)


def _lake_words(ny, nx, seed=11):
    """Lake storage with ice in every layer, fractions and thicknesses chosen
    so that the order of the float32 additions shows in the sum's last bits."""
    from woof.core.lake_schema import (LAKE_STATE_LAYOUT, LAKE_STATE_WORDS,
                                        LAKE_STATIC_LAYOUT, LAKE_STATIC_WORDS)
    rng = np.random.default_rng(seed)
    columns = rng.uniform(0.0, 1.0, (LAKE_STATE_WORDS, ny, nx)).astype(np.float32)
    static = rng.uniform(0.0, 1.0, (LAKE_STATIC_WORDS, ny, nx)).astype(np.float32)
    ice, size = _offset(LAKE_STATE_LAYOUT, "lake_icefrac3d")
    dz, _ = _offset(LAKE_STATIC_LAYOUT, "dz_lake3d")
    columns[ice:ice + size] = rng.uniform(0.0, 1.0, (size, ny, nx)).astype(np.float32)
    static[dz:dz + size] = (10.0 ** rng.uniform(-2.0, 1.5, (size, ny, nx))).astype(np.float32)
    columns[_offset(LAKE_STATE_LAYOUT, "t_lake3d")[0]] = 275.0
    mask = (rng.uniform(0.0, 1.0, (ny, nx)) < 0.6).astype(np.float32)
    return {"lake_columns": columns, "lake_static": static, "lakemask": mask}


def test_a_split_frame_derives_the_lake_rows_on_the_host():
    """The [devices] and streamed frame (tilestream.output.StoreFrame) builds the
    seven lake rows from the lake carriers it already holds.

    Breakage it prevents: the rows are reductions built fresh at each frame, so
    no carrier identity matched them, the frame plan classed them unavailable,
    and every one-domain split with sf_lake_physics = 1 refused its first frame
    (ShortFrameRefused naming LAKE_ICEFRAC ... SNOWDP2D), the wheel's own HRRR
    recipe on 2, 4 and 8 cards included (gpuwm 3.0.14, 9 Dec 2026).
    """
    from woof.core.lake import LAKE_HISTORY, layer_sum
    from woof.core.lake_schema import LAKE_STATE_LAYOUT, LAKE_STATIC_LAYOUT
    from tilestream import output as tsout

    ny, nx = 5, 7
    words = _lake_words(ny, nx)
    store = {"fields/" + key: value for key, value in words.items()}
    store["state/thp"] = np.zeros((2, ny, nx), np.float32)
    names = tuple(LAKE_HISTORY)
    plan = tsout.FramePlan(
        order=("T",) + names,
        source={"T": tsout.SOURCE_DERIVED, **{n: tsout.SOURCE_DERIVED for n in names}},
        origin={"T": tsout._DERIVED_RULES["T"], **{n: tsout._DERIVED_RULES[n] for n in names}},
        shape={"T": (2, ny, nx), **{n: (ny, nx) for n in names}},
        dtype={n: np.dtype(np.float32) for n in ("T",) + names})

    class Setup:
        thb = np.zeros((2, 1, 1), np.float32)
        pb = np.zeros((2, 1, 1), np.float32)
        phb = np.zeros((3, 1, 1), np.float32)

        def output_statics(self, nz, ny, nx):
            return {}

    class Cfg:
        nz, ny, nx = 2, 5, 7

    frame = tsout.StoreFrame(plan, store, Setup(), Cfg())
    keys = frame.store_keys()
    assert {"fields/lake_columns", "fields/lake_static", "fields/lakemask"} <= set(keys)
    out = frame.fields()
    lake = words["lakemask"] == 1
    ice, size = _offset(LAKE_STATE_LAYOUT, "lake_icefrac3d")
    dz, _ = _offset(LAKE_STATIC_LAYOUT, "dz_lake3d")
    product = words["lake_columns"][ice:ice + size] * words["lake_static"][dz:dz + size]
    thickness = layer_sum(np, [product[k] for k in range(size)])
    assert out["LAKE_ICE_THICKNESS"].dtype == np.float32
    assert out["LAKE_ICE_THICKNESS"][lake].tobytes() == thickness[lake].tobytes()
    assert not out["LAKE_ICE_THICKNESS"][~lake].any()
    assert out["LAKE_ICEFRAC"][lake].tobytes() == words["lake_columns"][ice][lake].tobytes()
    from woof.core.lake import LAKE_MISSING_VALUE
    assert (out["T_LAKE_SFC"][~lake] == np.float32(LAKE_MISSING_VALUE)).all()
    assert (out["T_LAKE_SFC"][lake] == 275.0).all()
    assert all(np.isfinite(out[name]).all() for name in names)
    assert set(names) <= set(out)


@pytest.mark.gpu
@requires_gpu
def test_the_layer_order_is_the_resident_sum_to_the_bit():
    """layer_sum, on the card and on the host, equals the axis-0 cupy.sum that
    computed LAKE_ICE_THICKNESS up to 3.0.14, word for word: a resident run's
    history is unchanged, and a split run's host frame equals it."""
    import cupy as cp
    from woof.core.lake import layer_sum

    for seed, (ny, nx) in enumerate(((5, 7), (64, 96), (301, 401))):
        rng = np.random.default_rng(seed)
        ice = rng.uniform(0.0, 1.0, (10, ny, nx)).astype(np.float32)
        ice[:, rng.uniform(0.0, 1.0, (ny, nx)) < 0.2] = 0.0
        dz = (10.0 ** rng.uniform(-2.0, 1.5, (10, ny, nx))).astype(np.float32)
        product = cp.asarray(ice) * cp.asarray(dz)
        resident = cp.sum(product, axis=0, dtype=cp.float32).get()
        on_card = layer_sum(cp, [product[k] for k in range(10)]).get()
        host = ice * dz
        on_host = layer_sum(np, [host[k] for k in range(10)])
        sequential = host[0].copy()
        for k in range(1, 10):
            sequential = sequential + host[k]
        assert on_card.tobytes() == resident.tobytes()
        assert on_host.tobytes() == resident.tobytes()
    # The order is not arbitrary: a plain running sum differs somewhere.
    assert sequential.tobytes() != resident.tobytes()


@pytest.mark.gpu
@requires_gpu
def test_a_store_frame_publishes_the_resident_lake_rows_to_the_bit():
    """The frame plan of a real lake state (tilestream.output.frame_plan over
    wrfout._device_state_frame) leaves no lake row unavailable, and the frame
    built off the pinned store publishes the resident frame's lake words."""
    import cupy as cp
    from woof.core.lake import LAKE_HISTORY, initialize_lake
    from woof.io import wrfout
    from tilestream import checkpoint as tsck
    from tilestream import output as tsout
    from tilestream.test_io import build_state, make_store

    cfg, state = build_state("full+MYNN+Noah-MP")
    driver = state.physics
    f = driver.fields
    ny, nx = f["tsk"].shape
    words = _lake_words(ny, nx, seed=5)
    f["lakemask"] = cp.asarray(words["lakemask"])
    driver.lake = initialize_lake(
        f, latitude=cp.full((ny, nx), 46.0, cp.float32),
        lake_depth=cp.full((ny, nx), 20.0, cp.float32))
    f["lake_columns"][...] = cp.asarray(words["lake_columns"])
    f["lake_static"][...] = cp.asarray(words["lake_static"])
    plan = tsout.frame_plan(state)
    assert not set(LAKE_HISTORY) & set(plan.unavailable), plan.unavailable
    store = make_store(cfg, state)
    store.fill_from(state)
    frame = tsout.StoreFrame(plan, store, tsck.DomainSetup.capture(state, cfg), cfg,
                             require_complete=False)
    device = wrfout._device_state_frame(state)
    streamed = frame.fields()
    for name in LAKE_HISTORY:
        assert cp.asnumpy(device[name]).tobytes() == np.asarray(streamed[name]).tobytes(), name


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


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("engine", ["rust", "python"])
def test_every_float_field_of_a_lake_frame_is_finite_or_declared_missing(tmp_path, engine):
    """A history frame of a run with lake columns, written by either engine:
    every float value is finite, or is the ``missing_value`` its variable
    declares; T_GRND2D is WRF's 0 outside the lakes.

    Breakage it prevents: T_LAKE_SFC and T_GRND2D were NaN at every cell
    outside a lake in every frame (60,414 of 67,160 cells of the 292 x 230
    HRRR-route Ohio frame, 3.0.16 and 3.0.17), so the history differed from
    WRF's in T_GRND2D and tripped every finite-value check downstream.
    """
    import cupy as cp
    from woof.core.lake import LAKE_HISTORY, LAKE_MISSING, initialize_lake
    from woof.io import wrfout
    from woof.io.netcdf_serialization import netCDF4
    from tilestream.test_io import build_state

    cfg, state = build_state("full+MYNN+Noah-MP")
    f = state.physics.fields
    ny, nx = f["tsk"].shape
    mask = np.zeros((ny, nx), np.float32)
    mask[ny // 3:ny // 2, nx // 3:nx // 2] = 1
    f["lakemask"] = cp.asarray(mask)
    state.physics.lake = initialize_lake(
        f, latitude=cp.full((ny, nx), 41.5, cp.float32),
        lake_depth=cp.full((ny, nx), 20.0, cp.float32))
    frame = {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else v)
             for k, v in wrfout._device_state_frame(state).items()}
    assert set(LAKE_HISTORY) <= set(frame)
    path = tmp_path / "wrfout.nc"
    with wrfout.WrfoutWriter(path, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx,
                             dy=cfg.dy, field_schema=frame, engine=engine) as writer:
        writer.write_frame("2025-12-10_14:00:00", frame)
    lake = mask == 1
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        floats = [name for name, var in ds.variables.items() if var.dtype.kind == "f"]
        assert set(LAKE_HISTORY) <= set(floats)
        for name in floats:
            var = ds.variables[name]
            values = np.asarray(var[:])
            missing = getattr(var, "missing_value", None)
            if missing is not None:
                values = values[values != np.float32(missing)]
            assert np.isfinite(values).all(), name
        for name, value in LAKE_MISSING.items():
            var = ds.variables[name]
            assert np.float32(var.missing_value) == np.float32(value)
            assert (np.asarray(var[0])[~lake] == np.float32(value)).all(), name
            assert np.isfinite(np.asarray(var[0])[lake]).all(), name
        assert not np.asarray(ds.variables["T_GRND2D"][0])[~lake].any()
        assert (np.asarray(ds.variables["T_GRND2D"][0])[lake] == 277.0).all()
