"""Noah-MP's compacted device layout: the land columns only, built once.

BREAKAGE PREVENTED.  The device layout launched the land slab over every grid
column, ocean, sea ice and glacier included (those rows borrow a land column
and never scatter), classified the four identity fields again on every call,
and launched the glacier unit over the whole grid with no glacier column.  A
driver whose identity fields have no step-loop writer now steps the land
columns alone from a layout built once.  These tests hold that it writes
exactly the words the full-grid layout writes, that it is built once, that a
changed identity word refuses instead of stepping a stale list, and that a
tile buffer handed between footprints keeps the full grid.
"""
import numpy as np
import pytest

from conftest import requires_gpu


def _step(drivers, steps):
    from woof.core.physics import _prepare_atmosphere
    from woof.core.health_ledger import HealthLedger, deferring

    for step in range(1, steps + 1):
        ledger = HealthLedger()
        with deferring(ledger):
            for state, cfg, driver in drivers:
                driver._run_noahmp(_prepare_atmosphere(state), cfg, step)
        ledger.drain()


def _pair(**kwargs):
    from test_noahmp_runtime import _build

    dense = _build(**kwargs)
    compact = _build(**kwargs)
    assert compact[2].noahmp_params.static_surface_identity is True
    dense[2].noahmp_params.static_surface_identity = False
    return dense, compact


def _same_words(dense, compact):
    import cupy as cp

    for name, value in dense[2].fields.items():
        if isinstance(value, cp.ndarray):
            assert value.get().tobytes() == compact[2].fields[name].get().tobytes(), name


@requires_gpu
@pytest.mark.parametrize("water_columns", [0, 3, 7])
def test_compacted_layout_writes_the_full_grid_words(water_columns):
    from woof.core import noahmp_surface_device as device

    dense, compact = _pair(nx=8, ny=6, water_columns=water_columns,
                           opt_btr=2, opt_rsf=2)
    _step((dense, compact), 4)
    _same_words(dense, compact)
    held = compact[2].noahmp_params.__dict__[device._COMPACT_CACHE][2]
    assert int(held["land_j"].size) == 6 * (8 - water_columns)
    assert bool(held["active"].all())
    assert held["glacier_columns"] == 0
    assert device._COMPACT_CACHE not in dense[2].noahmp_params.__dict__


@requires_gpu
def test_varied_categories_with_interleaved_water_keep_each_columns_parameters():
    """Every land column its own (vegetation, soil) pair, water columns scattered through the
    grid (not only at its right edge): the compacted layout still writes the full grid's words.
    The breakage this prevents: a compacted parameter row taken by position (the first n rows)
    instead of by column, which steps a land column with another column's parameters; with one
    vegetation and one soil type everywhere every row is the same and nothing can see it."""
    import cupy as cp
    from woof.core import noahmp_surface_device as device

    ny, nx = 6, 8
    vegetation = np.array([1, 2, 4, 5, 7, 8, 10, 12, 14, 16])
    soil = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12])
    k = np.arange(ny * nx).reshape(ny, nx)
    dense, compact = _pair(nx=nx, ny=ny, water_columns=0, opt_btr=2, opt_rsf=2,
                           vegtyp=vegetation[k % vegetation.size],
                           soiltyp=soil[(3 * k) % soil.size])
    water = np.zeros((ny, nx), bool)
    water[[0, 2, 3, 5], [1, 6, 3, 0]] = True
    for _, _, driver in (dense, compact):
        f = driver.fields
        mask = cp.asarray(water)
        f["xland"][...] = cp.where(mask, cp.float32(2.0), f["xland"])
        f["ivgtyp"][...] = cp.where(mask, f["ivgtyp"].dtype.type(17), f["ivgtyp"])
        f["isltyp"][...] = cp.where(mask, f["isltyp"].dtype.type(14), f["isltyp"])
        if "landmask" in f:
            f["landmask"][...] = cp.where(mask, f["landmask"].dtype.type(0), f["landmask"])
    _step((dense, compact), 4)
    _same_words(dense, compact)
    held = compact[2].noahmp_params.__dict__[device._COMPACT_CACHE][2]
    assert int(held["land_j"].size) == ny * nx - int(water.sum())
    rows = cp.asnumpy(held["row"])
    assert np.unique(rows).size > 1, "every land column took one parameter row"


@requires_gpu
def test_a_rebound_identity_array_rebuilds_the_layout():
    """xland replaced by a NEW array holding another land mask: the layout is built again for
    it (the cache key holds the arrays' addresses), not refused as an in-place edit and not
    kept stale.  The breakage this prevents: a key without the pointers stepping the old land
    columns over a domain whose land changed."""
    import cupy as cp
    from woof.core import noahmp_surface_device as device

    _, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    _step((compact,), 1)
    before = int(compact[2].noahmp_params.__dict__[device._COMPACT_CACHE][2]["land_j"].size)
    f = compact[2].fields
    xland = f["xland"].copy()
    xland[:, 0] = np.float32(2.0)
    f["xland"] = xland
    f["ivgtyp"][:, 0] = f["ivgtyp"].dtype.type(17)
    f["isltyp"][:, 0] = f["isltyp"].dtype.type(14)
    _step((compact,), 1)
    after = int(compact[2].noahmp_params.__dict__[device._COMPACT_CACHE][2]["land_j"].size)
    assert after == before - 6, (before, after)


@requires_gpu
def test_the_tiles_road_marks_a_rotating_buffer_and_matches_the_monolithic_run(monkeypatch):
    """[tiles] with Noah-MP and more footprints than buffers (3 x 3 tiles on 2 buffers): every
    rotating buffer's parameters are marked (surface_footprints_rotate) and keep the full-grid
    layout, and the tiled run writes the monolithic run's words.  The breakage this prevents:
    without the mark set in tilestream/driver.py, a buffer compacted once for its first
    footprint and the static-identity check refused at the first rotation."""
    from woof.core import noahmp_surface_device as device
    from tilestream import test_gate as gate

    seen = []
    dense, compact = device._dense_layout, device._compact_layout

    def dense_recorded(params, fields, **kwargs):
        seen.append(("dense", bool(getattr(params, "static_surface_identity", False)),
                     bool(getattr(params, "surface_footprints_rotate", False))))
        return dense(params, fields, **kwargs)

    def compact_recorded(params, fields, **kwargs):
        seen.append(("compact", bool(getattr(params, "static_surface_identity", False)),
                     bool(getattr(params, "surface_footprints_rotate", False))))
        return compact(params, fields, **kwargs)

    monkeypatch.setattr(device, "_dense_layout", dense_recorded)
    monkeypatch.setattr(device, "_compact_layout", compact_recorded)
    record = gate.physics_case("full+MYNN+Noah-MP", tile_nx=40, tile_ny=30, nsteps=3,
                               nbuffers=2)
    assert record["tiles"] > 2
    assert record["bitexact"], record["differing"][:6]
    rotating = [kind for kind, static, rotate in seen if static and rotate]
    assert rotating and set(rotating) == {"dense"}, seen[:12]


@requires_gpu
def test_glacier_domain_compacts_to_the_glacier_unit_alone():
    from woof.core import noahmp_surface_device as device

    dense, compact = _pair(nx=6, ny=4, water_columns=2, opt_gla=2)
    _step((dense, compact), 3)
    _same_words(dense, compact)
    held = compact[2].noahmp_params.__dict__[device._COMPACT_CACHE][2]
    assert held["glacier_columns"] == 4 * 4
    assert int(held["land_j"].size) == 0


@requires_gpu
def test_no_glacier_column_skips_the_glacier_unit(monkeypatch):
    from woof.core import noahmp_glacier_slab

    dense, compact = _pair(nx=8, ny=6, water_columns=3, opt_btr=2, opt_rsf=2)
    original = noahmp_glacier_slab.run_glacier_slab
    calls = []

    def counted(*args, **kwargs):
        calls.append(kwargs["dt"])
        return original(*args, **kwargs)

    monkeypatch.setattr(noahmp_glacier_slab, "run_glacier_slab", counted)
    _step((compact,), 3)
    assert calls == []
    _step((dense,), 3)
    assert len(calls) == 3
    _same_words(dense, compact)


@requires_gpu
def test_compacted_layout_is_classified_once(monkeypatch):
    from woof.core import noahmp_surface_device as device

    dense, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    original = device._classify
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(device, "_classify", counted)
    _step((compact,), 4)
    assert len(calls) == 1
    _step((dense,), 4)
    assert len(calls) == 1 + 4


@requires_gpu
def test_an_identity_edit_after_the_build_refuses():
    _, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    _step((compact,), 1)
    compact[2].fields["xland"][0, 0] = np.float32(2.0)
    with pytest.raises(RuntimeError, match="static surface identity changed"):
        _step((compact,), 1)


@requires_gpu
def test_an_identity_edit_without_a_ledger_refuses_at_once():
    from woof.core.physics import _prepare_atmosphere

    _, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    state, cfg, driver = compact
    driver._run_noahmp(_prepare_atmosphere(state), cfg, 1)
    driver.fields["isltyp"][1, 1] = driver.fields["isltyp"][1, 1] + 1
    with pytest.raises(RuntimeError, match="static surface identity changed"):
        driver._run_noahmp(_prepare_atmosphere(state), cfg, 2)


@requires_gpu
def test_a_tile_buffer_handed_between_footprints_keeps_the_full_grid():
    from woof.core import noahmp_surface_device as device

    _, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    params = compact[2].noahmp_params
    params.surface_footprints_rotate = True
    assert not device.compacts(params)
    result = device.layout(params, compact[2].fields, nsoil=4)
    assert int(result["land_j"].size) == 8 * 6
    assert "glacier_columns" not in result
    assert device._COMPACT_CACHE not in params.__dict__


def _split_rank(with_ice):
    """One [devices] rank buffer of a Noah-MP domain, built by the factory the
    ranked and streamed roads use (woof.core.streaming.prepared_tile_state_factory)."""
    import cupy as cp
    from woof.core import streaming
    from woof.ocean import seaice
    from tilestream import harness
    from tilestream import test_gate as gate

    cfg = harness.make_config(24, 16, 12, **gate.PHYSICS_RUNGS["full+MYNN+Noah-MP"])
    geography = harness.make_geography(cfg, terrain=False, periodic_faces=False)
    state, driver = harness.make_physics_state(cfg, geography=geography)
    assert driver.noahmp_params.static_surface_identity is True
    if with_ice:
        # The carriers prognostic sea ice gives a domain holding ocean ice
        # (seaice.initialize); prime_like hands them to every rank buffer.
        for key in seaice.COLD_SEEDED:
            driver.fields[key] = cp.zeros_like(driver.fields["tsk"])
    factory = streaming.prepared_tile_state_factory(state, cfg)
    return factory(harness.tile_config(cfg, 24, 8))


@requires_gpu
def test_a_split_rank_of_an_ice_domain_keeps_the_full_grid():
    """A rank buffer that takes its domain's sea ice carriers has a step-loop
    writer of xice, so its Noah-MP layout is not compacted.

    Breakage it prevents: the buffer was judged static on its neutral, ice-free
    geography before the ice carriers arrived, compacted its land layout, the
    ice model then moved xice, and the identity check stopped every [devices]
    split of a Noah-MP domain holding ocean ice at step 2 ("Noah-MP static
    surface identity changed after its compacted layout was built"; the
    6 km CONUS 1130 x 800 case on 4 and 8 cards and 2 slabs on one card,
    gpuwm 3.0.14, 9 Dec 2026).
    """
    from woof.core import noahmp_surface_device as device

    tile = _split_rank(with_ice=True)
    assert "ice_volume" in tile.physics.fields
    params = tile.physics.noahmp_params
    assert params.static_surface_identity is False
    assert not device.compacts(params)


@requires_gpu
def test_a_split_rank_without_ice_still_compacts_and_still_refuses_an_edit():
    """The guard stays: a rank with no ice model keeps the compacted layout,
    and an in-place identity edit on it still refuses."""
    from woof.core import noahmp_surface_device as device

    tile = _split_rank(with_ice=False)
    assert "ice_volume" not in tile.physics.fields
    params = tile.physics.noahmp_params
    assert params.static_surface_identity is True and device.compacts(params)
    _, compact = _pair(nx=8, ny=6, water_columns=2, opt_btr=2, opt_rsf=2)
    _step((compact,), 1)
    compact[2].fields["xice"][0, -1] = np.float32(0.25)
    with pytest.raises(RuntimeError, match="static surface identity changed"):
        _step((compact,), 1)


@requires_gpu
def test_compacted_step_captures_without_host_reads(monkeypatch):
    import cupy as cp
    from test_noahmp_runtime import _build
    from woof.core.physics import _prepare_atmosphere
    from woof.core.health_ledger import HealthLedger, deferring

    state, cfg, driver = _build(nx=8, ny=6, water_columns=3, opt_btr=2, opt_rsf=2)
    assert driver.noahmp_params.static_surface_identity is True
    atmosphere = _prepare_atmosphere(state)
    ledger = HealthLedger()
    stream = cp.cuda.Stream(non_blocking=True)
    cp.cuda.get_current_stream().synchronize()
    with stream, deferring(ledger):
        driver._run_noahmp(atmosphere, cfg, 2)
        stream.synchronize()

        def refuse(*args, **kwargs):
            raise AssertionError("the compacted Noah-MP step read to the host")
        monkeypatch.setattr(cp, "asnumpy", refuse)
        stream.begin_capture()
        driver._run_noahmp(atmosphere, cfg, 2)
        graph = stream.end_capture()
        graph.launch(stream)
    stream.synchronize()
    monkeypatch.undo()
    ledger.drain()
