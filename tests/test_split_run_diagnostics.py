"""The report must describe the same domain and time as the history."""
import sys
from types import SimpleNamespace as NS

import numpy as np

from woof.core import streaming
from woof.core.radiation_carriers import CarrierContract
from woof import prepared_single_domain_forecast as runner


def test_fold_decodes_the_same_record_with_each_readers_clock(monkeypatch):
    fold = object.__new__(streaming.StreamedStability)
    fold.cfg = NS(dx=3000, dt=15)
    fold.boundary_width = 0
    fold.ntiles = fold.sweeps_begun = fold.blocks_per_tile = 1
    fold._seen = {0}
    fold._run = NS()
    fold._hosts = False
    fold._rank_partial = fold._partial = fold._report = None
    fold.folds = 0
    fold._result = np.array([20, 3, 2, 0, 0, 0.125, 0, 0], dtype=np.float32)
    monkeypatch.setitem(sys.modules, "cupy", NS(asnumpy=np.copy))
    monkeypatch.setitem(sys.modules, "woof.core.kernels", NS(
        get_kernel=lambda *args: lambda *args: None))
    monkeypatch.setitem(sys.modules, "woof.core.dycore", NS(
        decode_stability_record=lambda raw, cfg, **kw: {"cfl": cfg.dt * float(raw[5])}))
    assert fold(None, NS(dx=3000, dt=18))["cfl"] == 2.25
    assert fold()["cfl"] == 1.875
    assert fold.folds == 1


def test_report_takes_domain_counts_and_first_global_carrier_value():
    ledger = CarrierContract()
    ledger.declare("glw", source="radiation_scheme", model_time=900)
    fields = {"glw": np.array([[360., 312.]])}
    # A restarted adapter has only the calls since restore.
    driver = NS(carriers=ledger, fields=fields, microphysics_updates=19,
                call_counts={"radiation": 4}, radiation_callable=NS(update_count=2))
    resident = runner._domain_physics_activity(driver, None)
    assert resident["radiation_update_count"] == 4
    store = NS(store={"fields/glw": fields["glw"]}, scalars={
        "call_counts": driver.call_counts, "microphysics_updates": 19,
        "carriers": ledger.state(), "surface_radiation_policy": ledger.policy})
    unused = NS(carriers=CarrierContract(), fields={"glw": np.array([[300.]])},
                microphysics_updates=0, radiation_callable=NS(update_count=0))
    assert runner._domain_physics_activity(unused, store) == resident
    assert resident["surface_radiation_carriers"]["glw"]["value"] == 360.
    assert resident["microphysics_update_count"] == 19
    assert not unused.carriers.records


def test_lake_coverage_sums_every_partition_including_empty_tail(tmp_path, monkeypatch):
    from woof.ingest import prepared_store
    monkeypatch.setenv("WOOF_LAKE_RECEIPT_DIR", str(tmp_path))
    first = dict(status="outside_source_coverage", target_cells=7, requested="auto",
                 source="forcing", checked=[], receipt_path="slab")
    last = dict(status="no_lake_cells", requested="auto")
    row = prepared_store._domain_lake_receipt([first, dict(first, target_cells=2), last])
    assert row["target_cells"] == 9
    assert row["receipt_path"] != "slab"
    assert row["status"] == "outside_source_coverage"
    assert first["target_cells"] == 7


def test_ring_restart_preserves_weighted_intervals_and_replaces_overlap(monkeypatch):
    import json
    from woof.ingest import lateral_bc as bc
    from woof.boundary_fields import BOUNDARY_HYDROMETEOR_MASSES

    mass = next(iter(BOUNDARY_HYDROMETEOR_MASSES))
    first, second = (0., 90.), (90., 360.)
    ledger = {first: {mass: (1.125, 4.)}, second: {mass: (2., 3.)}}
    token = bc._RING_LEDGER.set(ledger)
    try:
        cfg = NS(dx=3000)
        expected = bc.hydrometeor_ring_receipt(cfg)
        checkpoint = bc.hydrometeor_ring_checkpoint()
        ledger[first][mass] = (0., 0.)
        bc.reset_hydrometeor_ring_ledger(json.loads(json.dumps(checkpoint)))
        # a restart in mid-interval reads it again
        bc._RING_LEDGER.get()[second] = {mass: (2., 3.)}
        assert bc.hydrometeor_ring_receipt(cfg) == expected
        bc.reset_hydrometeor_ring_ledger(None)  # older archive or new forecast
        assert bc.hydrometeor_ring_receipt(cfg) is None
    finally:
        bc._RING_LEDGER.reset(token)


def test_ring_restart_carries_the_per_edge_rows_the_forecast_ledger_holds():
    # The forecast ledger's rows are what hold_ring_tables(include_sides=True)
    # returns: each mass, and each mass on each edge keyed (mass, side).  The
    # restart writer sorted those mixed keys and stopped every checkpointing
    # forecast with boundary hydrometeors at its first restart ("'<' not
    # supported between instances of 'str' and 'tuple'").
    import json
    import pytest
    from woof.ingest import lateral_bc as bc

    sides = ("west", "east", "south", "north")
    names = ["qc", "qr"]
    rng = np.random.default_rng(7)
    tables = {(name, side, item): rng.random((3, 6, 2)).astype(np.float32)
              for name in names for side in sides for item in ("value", "tendency")}
    first = bc.hold_ring_tables(tables, names, 3600., 1, include_sides=True)
    second = bc.hold_ring_tables(tables, names, 3600., 0, include_sides=True)
    assert {key for key in first if not isinstance(key, str)} == {
        (name, side) for name in names for side in sides}
    ledger = {(0., 3600.): first, (3600., 7200.): second}
    token = bc._RING_LEDGER.set(ledger)
    try:
        cfg = NS(dx=3000)
        whole = bc.hydrometeor_ring_receipt(cfg)
        header = json.loads(json.dumps(bc.hydrometeor_ring_checkpoint()))
        assert sorted(header[0][2]) == sorted(
            [*names, *(f"{n}/{s}" for n in names for s in sides)])
        # The resume restores the first interval and serves the second itself.
        bc.reset_hydrometeor_ring_ledger([header[0]])
        bc._RING_LEDGER.get()[3600., 7200.] = second
        resumed = bc.hydrometeor_ring_receipt(cfg)
        assert resumed == whole
        assert resumed["intervals_served"] == 2
        assert resumed["served_fraction_of_source_by_side"]["qc"]["west"] is not None
        for invalid in ([[0, 1, {"qc/up": [1., 1.]}]], [[0, 1, {"vapour/west": [1., 1.]}]]):
            with pytest.raises(ValueError):
                bc.reset_hydrometeor_ring_ledger(invalid)
    finally:
        bc._RING_LEDGER.reset(token)


def test_invalid_ring_checkpoint_cannot_partially_replace_ledger(monkeypatch):
    import pytest
    from woof.ingest import lateral_bc as bc

    ledger = {(0., 1.): {}}
    token = bc._RING_LEDGER.set(ledger)
    try:
        for invalid in ([[0, 1, {}], [0, 1, {}]], [[0, 2, {"qc": [0, float("nan")]}]],
                        [[2, 1, {}]], [[0, 1, {"qc": [1]}]]):
            with pytest.raises(ValueError):
                bc.reset_hydrometeor_ring_ledger(invalid)
            assert bc._RING_LEDGER.get() is ledger and ledger == {(0., 1.): {}}
    finally:
        bc._RING_LEDGER.reset(token)


def test_rank_print_reduces_owned_planes_once_in_domain_order(monkeypatch):
    from woof.core import misc_diag_print as md
    from tilestream.spec import plan_tiles
    cfg = NS(nx=150, ny=150, dt=12., diag_print=2, grid_id=2)
    tiles = []
    fields = np.arange(9 * cfg.nx * cfg.ny, dtype=np.float32).reshape(9, cfg.ny, cfg.nx)
    for spec in plan_tiles(cfg.nx, cfg.ny, 75, 75, 18, periodic=False):
        tile = NS()
        md.begin_rank(tile, spec)
        y, x = spec.interior_in_tile("mass")
        data = np.full((9, y.stop + 2, x.stop + 2), np.nan, np.float32)
        data[:, y, x] = fields[:, spec.j0:spec.j1, spec.i0:spec.i1]
        tile._misc_print_records.capture(75., cfg.dt, data, np.copy)
        data[:] = np.nan
        tiles.append(tile)
    seen = []
    monkeypatch.setattr(md, "_reduce", lambda *args: seen.append(args))
    monkeypatch.setitem(sys.modules, "cupy", NS(asarray=np.asarray))
    md.finish_ranks(tiles[::-1], cfg)
    assert len(seen) == 1
    _, actual_cfg, elapsed, args, window, origin = seen[0]
    assert actual_cfg is cfg and elapsed == 75.
    np.testing.assert_array_equal(np.stack(args), fields)
    assert window == (0, cfg.nx, 0, cfg.ny) and origin == (0, 0, cfg.nx)


def test_rank_print_rejects_partial_and_mixed_clocks():
    import pytest
    from woof.core import misc_diag_print as md
    from tilestream.spec import plan_tiles
    cfg = NS(nx=150, ny=150, dt=12., diag_print=2)
    tiles = []
    for i, spec in enumerate(plan_tiles(150, 150, 75, 75, 18, periodic=False)):
        tile = NS()
        md.begin_rank(tile, spec)
        if i:
            tile._misc_print_records.capture(60., cfg.dt, np.zeros((9, 150, 150)), np.copy)
        tiles.append(tile)
    with pytest.raises(ValueError, match="incomplete"):
        md.finish_ranks(tiles, cfg)
    tiles[0]._misc_print_records.capture(61., cfg.dt, np.zeros((9, 150, 150)), np.copy)
    with pytest.raises(ValueError, match="clock"):
        md.finish_ranks(tiles, cfg)


def test_downscale_requests_the_domain_boundary_on_both_observers(monkeypatch):
    from woof import offline_child_run

    # The resident reduction only calculates the two maxima on request.
    # A streamed reduction classifies its cells during the earlier sweep.
    cfg = NS(spec_bdy_width=5)

    def resident(state, config, *, boundary_width=None):
        assert config is cfg
        if boundary_width == 5:
            return {"boundary_w_max": 1.5, "interior_w_max": 2.0}
        return {}

    def ranked(state, config, *, boundary_width=None):
        assert boundary_width in (None, config.spec_bdy_width)
        return {"boundary_w_max": 1.5, "interior_w_max": 2.0}

    monkeypatch.setitem(sys.modules, "woof.core.dycore", NS(stability_report=resident))
    observe = streaming.stability_observer
    read = offline_child_run._read_child_health
    expected = {"boundary_w_max": 1.5, "interior_w_max": 2.0}
    assert read(observe(NS(stability=ranked)), None, cfg) == expected
    assert read(observe(NS()), None, cfg) == expected
    cfg.spec_bdy_width = 0
    assert read(observe(NS()), None, cfg) == {}


def test_downscale_checkpoint_refresh_includes_retained_ozone():
    from woof.io.restart import radiation_o33d_carrier
    from woof.offline_child_run import _refresh_child_checkpoint

    ozone = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    driver = NS(radiation_callable=NS(_o33d_grid=None))
    child = NS(physics=driver)
    events = []

    class ChildStream(streaming.StreamedDomain):
        def __init__(self):
            self._run = NS(restart_only_members=self.members)

        def refresh_state(self, state):
            assert state is child
            events.append("state")
            return 3

        def members(self):
            events.append("members")
            return {"radiation/o33d_grid": ozone.copy()}

    assert _refresh_child_checkpoint(ChildStream(), child) == 3
    np.testing.assert_array_equal(radiation_o33d_carrier(driver), ozone)
    assert events == ["state", "members"]
    # The next snapshot must replace the retained grid, including a zero.
    ozone.fill(0)
    _refresh_child_checkpoint(ChildStream(), child)
    np.testing.assert_array_equal(radiation_o33d_carrier(driver), ozone)
    assert _refresh_child_checkpoint(None, child) == 0
    np.testing.assert_array_equal(radiation_o33d_carrier(driver), ozone)
