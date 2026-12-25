"""WOOF_ENSEMBLE_MAPS=none: an ensemble process writes its aggregate frames and draws none of its own maps.

Without a card: the session hands the switch to its collector, and the collector's hour goes through the isolated
product worker into the spool's replay with the Rust reduction and the Rust map renderer replaced by recorders.
"""
from contextlib import nullcontext
from datetime import datetime
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.ensemble.admission import EnsembleMemoryModel, MemoryComponent
from woof.ensemble.batch_products import FieldProducts
from woof.ensemble.packing import CardBudget

MAP_KINDS = ("mean", "spread", "min", "max", "prob", "paintball", "postage", "pmm", "spaghetti")


@pytest.fixture(autouse=True)
def _members_share_a_packed_launch(monkeypatch):
    """The stand-in experiments here carry none of the physics that check reads."""
    from woof.ensemble.production import PreparedEnsembleSession
    monkeypatch.setattr(PreparedEnsembleSession, "_packed_step_may_run", lambda self, inputs: True)


class _Collector:
    """Stands in for HeadlineDiagnosticCollector and keeps the options the session built it with."""
    seen = []

    def __init__(self, *args, **kwargs):
        type(self).seen.append(kwargs)

    def submit(self, **row):
        pass

    def finish_run(self):
        return {}

    def require_complete(self):
        return {}


def _session_collector_options(tmp_path, monkeypatch):
    from woof.ensemble import batch_product_output
    from woof.ensemble.production import PreparedEnsembleSession
    _Collector.seen = []
    monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", _Collector)
    run_seconds = 60
    exp = SimpleNamespace(run_seconds=run_seconds, start_time=datetime(2026, 12, 1),
        root=SimpleNamespace(run=SimpleNamespace(dt=3, use_adaptive_time_step=True, mp_physics=16)))
    prepared = SimpleNamespace(experiment=exp, boundary_interval_seconds=3600)
    session = PreparedEnsembleSession({"members": 2}, output_directory=tmp_path, renderer=tmp_path / "renderer",
        identical_members="switch test: both members run the one prepared input on purpose",
        cards=(CardBudget(0, 1000),), device_scope=lambda _: nullcontext(),
        memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)))
    assert session.run_prepared(lambda *a, **k: {"status": "PASS"}, prepared)["status"] == "PASS"
    assert len(_Collector.seen) == 1
    return _Collector.seen[0]


@pytest.mark.parametrize("value", ["none", "None", " NONE "])
def test_maps_none_gives_the_collector_no_render_products(tmp_path, monkeypatch, value):
    monkeypatch.setenv("WOOF_ENSEMBLE_MAPS", value)
    assert _session_collector_options(tmp_path, monkeypatch)["render_products"] == ()


@pytest.mark.parametrize("value", [None, "", "all"])
def test_without_the_switch_the_collector_keeps_its_map_kinds(tmp_path, monkeypatch, value):
    from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector
    if value is None:
        monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    else:
        monkeypatch.setenv("WOOF_ENSEMBLE_MAPS", value)
    assert "render_products" not in _session_collector_options(tmp_path, monkeypatch)
    default = inspect.signature(HeadlineDiagnosticCollector).parameters["render_products"].default
    assert tuple(default) == MAP_KINDS


@pytest.mark.parametrize("maps,percentiles", [("none", "10,50,90"), ("none", None), (None, None), (None, "10,50,90")])
def test_no_switch_takes_the_members_gust_away(tmp_path, monkeypatch, maps, percentiles):
    """A pooled roster's process (WOOF_ENSEMBLE_MAPS=none) keeps its members' gust for the pooled maps, and a run that
    draws its own maps has it too: no option turns the collector's default off."""
    for name, value in (("WOOF_ENSEMBLE_MAPS", maps), ("WOOF_ENSEMBLE_PERCENTILES", percentiles)):
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    options = _session_collector_options(tmp_path, monkeypatch)
    assert "gust" not in options and ("percentile" in options) is (maps is None and percentiles == "10,50,90")


class _Consumer:
    """The collector's product consumer, running the isolated worker in this process."""

    def __init__(self):
        self.rows = []

    def submit(self, key, *, device, replay):
        self.rows.append(replay())

    def run_owned(self, command, *, environment, log_path):
        from woof.ensemble import product_worker
        request_path, result_path = Path(command[-3]), Path(command[-1])
        assert command[-2] == "--result"
        result = product_worker.execute_request(json.loads(request_path.read_text(encoding="utf-8")))
        result_path.write_text(json.dumps(result), encoding="utf-8")


@pytest.mark.parametrize("maps", [True, False], ids=["maps-default", "maps-none"])
def test_an_hour_without_render_products_writes_its_frame_and_never_calls_the_renderer(tmp_path, monkeypatch, maps):
    from woof import rustwx
    from woof.ensemble import batch_product_output as bpo
    reduced, drawn, neighbourhood = [], [], []

    def reduce(renderer, *, packs, member_order, shape, valid_time, requests, inventory, scratch_directory, **kw):
        reduced.append([r.field for r in requests])
        return {row["name"]: np.zeros(row["shape"], row["dtype"]) for row in inventory}, []

    def render(renderer, frame, *, out_dir, fields, domain, products, source_label=None):
        drawn.append(tuple(products))
        out_dir.mkdir(parents=True, exist_ok=True)
        picture = out_dir / "refl_paintball.png"
        picture.write_bytes(b"png")
        return [picture], "drawn"

    monkeypatch.setattr(rustwx, "reduce_ensemble_diagnostics", reduce)
    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", render)
    monkeypatch.setattr(bpo.NativeDiagnosticSpool, "_neighbourhood_replay",
        lambda self, frame, requests, outputs, **kw: neighbourhood.append([r.field for r in requests]))
    renderer = tmp_path / "rw_wrfbatch"
    renderer.write_bytes(b"native renderer stand-in")
    request = FieldProducts("refl", "dBZ", (35.0,), paintball=True, postage_stamp=True, nmep_km=(25.0,), lpmm_km=60.0,
                            grid_spacing_m=3000.0)
    collector = bpo.HeadlineDiagnosticCollector(tmp_path, members=2, renderer=renderer,
        start_time=datetime(2026, 12, 1), requests=(request,), array_module=np,
        **({} if maps else {"render_products": ()}))
    collector.product_consumer = _Consumer()
    coords = np.zeros((3, 5), np.float32)
    spool = bpo.NativeDiagnosticSpool(tmp_path, members=2, requests=(request,), latitude=coords,
        longitude=coords, renderer=renderer)
    valid = "2026-12-01_03:00:00"
    for member in range(2):
        spool.submit({"refl": np.full((1, 3, 5), 30.0 + 10 * member, np.float32)}, member_ids=(member,),
                     valid_time=valid, array_module=np)
    collector._schedule_product(spool, valid)
    row, = collector.product_consumer.rows
    assert reduced == [["refl"]] and neighbourhood == [["refl"]]
    assert row["status"] == "complete" and spool.frames[valid]["status"] == "complete"
    frame, = row["products"]
    assert frame.endswith(".nc") and (tmp_path / frame).is_file()
    if maps:
        assert len(drawn) == 1
        assert set(MAP_KINDS) <= set(drawn[0]) and "nmep" in drawn[0]
        assert row["maps"]
    else:
        assert drawn == [] and row["maps"] == [] and row["renderer_transcript"] == ""
        assert not (tmp_path / "maps").exists()


def test_the_switch_does_not_reach_the_separate_pooled_map_command(tmp_path, monkeypatch):
    """`woof ensemble-products --members` (pool.collect) draws its pooled maps with WOOF_ENSEMBLE_MAPS=none set."""
    from datetime import timezone
    from woof import rustwx
    from woof.ensemble import pool
    drawn = []

    def reduce(renderer, *, packs, member_order, shape, valid_time, requests, inventory, scratch_directory, **kw):
        return {row["name"]: np.zeros(row["shape"], row["dtype"]) for row in inventory}, []

    def render(renderer, frame, *, out_dir, fields, domain, products, source_label=None):
        drawn.append(tuple(products))
        out_dir.mkdir(parents=True, exist_ok=True)
        picture = out_dir / "refl_paintball.png"
        picture.write_bytes(b"png")
        return [picture], "drawn"

    monkeypatch.setattr(rustwx, "reduce_ensemble_diagnostics", reduce)
    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", render)
    monkeypatch.setenv("WOOF_ENSEMBLE_MAPS", "none")
    valid = datetime(2026, 12, 1, 3, tzinfo=timezone.utc)
    coords = np.mgrid[40:40.09:0.03, -98:-97.8:0.04][:, :3, :5].astype(np.float32)      # latitude and longitude, 3 km apart

    class Member:
        def __init__(self, index):
            self.identity, self.engine, self.lag_hours, self.record = f"m{index}", "arwen", 0, {}
            self.words, self.label = self.identity, None
            self.lattice = "a" * 64
            self.path = tmp_path / f"pool-{index}"
            self.path.mkdir()
            (self.path / "pool.json").write_text("{}", encoding="utf-8")
            self.frames = {valid: {"fields": ["refl"]}}
            self.value = 30.0 + 10 * index

        def coordinates(self):
            return coords[0], coords[1]

        def run_start(self, origin):
            return origin        # as a member without a stated start and without a lag

        def read(self, moment, names):
            return {name: np.full((3, 5), self.value, np.float32) for name in names}

    renderer = tmp_path / "rw_wrfbatch"
    renderer.write_bytes(b"native renderer stand-in")
    receipt = pool.collect([Member(0), Member(1)], tmp_path / "pooled", renderer=renderer, log=lambda *a: None)
    assert len(drawn) == 1 and set(MAP_KINDS) <= set(drawn[0])
    assert receipt["frames"][0]["maps"] == 1 and receipt["frames"][0]["products"] == 1


def _session_with_products(tmp_path, monkeypatch, render_products):
    """The session the door opens (door.production_run_scope) with the door's --products; its collector options."""
    from woof.ensemble import batch_product_output
    from woof.ensemble import production
    from woof.ensemble.door import production_run_scope
    _Collector.seen = []
    monkeypatch.setattr(batch_product_output, "HeadlineDiagnosticCollector", _Collector)
    exp = SimpleNamespace(run_seconds=60, start_time=datetime(2026, 12, 1),
        root=SimpleNamespace(run=SimpleNamespace(dt=3, use_adaptive_time_step=True, mp_physics=16)))
    prepared = SimpleNamespace(experiment=exp, boundary_interval_seconds=3600)

    def factory(request, **kwargs):
        return production.PreparedEnsembleSession(request, renderer=tmp_path / "renderer",
            identical_members="switch test: both members run the one prepared input on purpose",
            cards=(CardBudget(0, 1000),), device_scope=lambda _: nullcontext(),
            memory_model=EnsembleMemoryModel((MemoryComponent("ordinary", "ordinary", fixed_bytes=100),)), **kwargs)

    with production_run_scope({"members": 2}, output_directory=tmp_path, session_factory=factory,
                              render_products=render_products) as session:
        assert session.run_prepared(lambda *a, **k: {"status": "PASS"}, prepared)["status"] == "PASS"
    assert len(_Collector.seen) == 1
    return _Collector.seen[0]


@pytest.mark.parametrize("value", ["none", " None "])
def test_products_none_at_the_door_gives_the_collector_no_render_products(tmp_path, monkeypatch, value):
    """The door's --products none (run, met_em, go, recipe doors) says what WOOF_ENSEMBLE_MAPS=none says."""
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    assert _session_with_products(tmp_path, monkeypatch, value)["render_products"] == ()


@pytest.mark.parametrize("value", [None, "refl,t2", "default"])
def test_products_other_than_none_keep_the_collector_map_kinds(tmp_path, monkeypatch, value):
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    assert "render_products" not in _session_with_products(tmp_path, monkeypatch, value)


def test_products_none_reaches_a_session_an_outer_door_already_opened(tmp_path, monkeypatch):
    from woof.ensemble.door import production_run_scope
    from woof.ensemble.request import EnsembleRequest
    from woof.ensemble.runtime_context import ensemble_scope
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    outer = SimpleNamespace(request=EnsembleRequest.from_mapping({"members": 2}), restart_roster=None,
                            input_provider=None, member_roster=None, source_execution=None, render_products=None)
    with ensemble_scope(outer):
        with production_run_scope({"members": 2}, output_directory=tmp_path, render_products="none") as session:
            assert session is outer and outer.render_products == "none"


def _pool_hour(tmp_path, monkeypatch, *, maps):
    """One complete two-member hour of a collector that keeps a member pool, through _schedule_product.

    Returns what ran (consumer submits, product worker starts, Rust reductions, renderer calls), the frame, the
    pool's files by relative path, and the output root."""
    from woof import rustwx
    from woof.ensemble import batch_product_output as bpo
    calls = {"submitted": 0, "worker": 0, "reduced": 0, "drawn": 0}

    class Consumer(_Consumer):
        def submit(self, key, *, device, replay):
            calls["submitted"] += 1
            super().submit(key, device=device, replay=replay)

        def run_owned(self, command, *, environment, log_path):
            calls["worker"] += 1
            super().run_owned(command, environment=environment, log_path=log_path)

    def reduce(renderer, *, packs, member_order, shape, valid_time, requests, inventory, scratch_directory, **kw):
        calls["reduced"] += 1
        return {row["name"]: np.zeros(row["shape"], row["dtype"]) for row in inventory}, []

    def render(renderer, frame, *, out_dir, fields, domain, products, source_label=None):
        calls["drawn"] += 1
        out_dir.mkdir(parents=True, exist_ok=True)
        picture = out_dir / "refl_paintball.png"
        picture.write_bytes(b"png")
        return [picture], "drawn"

    monkeypatch.setattr(rustwx, "reduce_ensemble_diagnostics", reduce)
    monkeypatch.setattr(rustwx, "run_ensemble_product_renderer", render)
    root = tmp_path / ("maps" if maps else "none")
    root.mkdir()
    renderer = root / "rw_wrfbatch"
    renderer.write_bytes(b"native renderer stand-in")
    request = FieldProducts("refl", "dBZ", (35.0,), paintball=True, postage_stamp=True)
    pool = root / "member-pool"
    collector = bpo.HeadlineDiagnosticCollector(root, members=2, renderer=renderer,
        start_time=datetime(2026, 12, 1), requests=(request,), array_module=np, member_pool=pool,
        **({} if maps else {"render_products": ()}))
    collector.product_consumer = Consumer()
    latitude = np.repeat(np.linspace(30, 31, 3, dtype=np.float32)[:, None], 5, axis=1)
    longitude = np.repeat(np.linspace(-80, -79, 5, dtype=np.float32)[None, :], 3, axis=0)
    spool = bpo.NativeDiagnosticSpool(root, members=2, requests=(request,), latitude=latitude,
        longitude=longitude, renderer=renderer, member_pool=pool / "d01")
    valid = "2026-12-01_03:00:00"
    for member in range(2):
        spool.submit({"refl": np.full((1, 3, 5), 30.0 + 10 * member, np.float32)}, member_ids=(member,),
                     valid_time=valid, array_module=np)
    collector._schedule_product(spool, valid)
    files = {p.relative_to(pool).as_posix(): p.read_bytes() for p in sorted(pool.rglob("*")) if p.is_file()}
    return calls, spool.frames[valid], files, root


def test_a_member_pool_hour_without_maps_starts_no_product_worker_and_keeps_the_pool_byte_identical(tmp_path,
                                                                                                   monkeypatch):
    """--member-pool with --products none (or WOOF_ENSEMBLE_MAPS=none): no product worker, no Rust reduction, no
    renderer, no picture; the member pool is the same bytes as with maps on. THE BREAKAGE THIS PREVENTS (12 Dec
    2026): every hour of every such member started a product worker that drew 500 or more maps of its one member,
    which its runner then deleted."""
    drawn_calls, drawn_frame, drawn_pool, _ = _pool_hour(tmp_path, monkeypatch, maps=True)
    assert drawn_calls == {"submitted": 1, "worker": 1, "reduced": 1, "drawn": 1} and drawn_frame["maps"]
    calls, frame, pool, root = _pool_hour(tmp_path, monkeypatch, maps=False)
    assert calls == {"submitted": 0, "worker": 0, "reduced": 0, "drawn": 0}
    assert frame["status"] == "complete" and frame["products"] == [] and frame["maps"] == []
    assert not (root / "maps").exists() and not list(root.rglob("*.png"))
    assert all(not pack["path"].exists() for pack in frame["packs"])
    assert any(name.endswith("pool.json") for name in pool) and any("/frame_" in name for name in pool)
    assert pool == drawn_pool


@pytest.mark.parametrize("products, maps_off", [("none", True), (" None ", True), (None, False), ("refl,t2", False)])
def test_run_plan_products_none_reaches_the_ensemble_session_on_the_experiment_route(tmp_path, monkeypatch,
                                                                                     products, maps_off):
    """`woof run-plan` (route experiment) with run_options {ensemble, render_products: none} draws no ensemble map.

    The experiment route opens no session of its own (woof.runplan._execute_experiment_route calls
    runtime.run_experiment), so the plan door's production_run_scope is the only place its `none` can reach the
    in-forecast collector. Before 12 Dec 2026 it was not passed, and the collector kept its nine map kinds."""
    pytest.importorskip("cupy")  # the plan harness below (test_runplan's) runs where cupy imports
    from woof import runtime
    from woof.ensemble import production
    from woof.ensemble.runtime_context import current_session
    from woof.runplan import EVENTS_FILENAME, EventStream, execute_plan, load_plan
    from test_case_data import make_case_toml
    from test_runplan import _StubSummary, _write_plan
    monkeypatch.delenv("WOOF_ENSEMBLE_MAPS", raising=False)
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    seen = []

    class Session:
        def __init__(self, request, *, output_directory, render_products=None, **kwargs):
            self.request, self.restart_roster, self.input_provider = request, None, None
            self.render_products = render_products

    monkeypatch.setattr(production, "PreparedEnsembleSession", Session)

    def run_experiment(exp, data, outdir, *, restart=None, progress_callback=None, health_debug=False, source=None):
        session = current_session()
        seen.append(None if session is None else production.ensemble_maps_off(session.render_products))
        Path(outdir).mkdir(parents=True, exist_ok=True)
        return _StubSummary(())

    monkeypatch.setattr(runtime, "run_experiment", run_experiment)
    config = make_case_toml(tmp_path)
    run_dir = tmp_path / "run"
    options = {"ensemble": {"members": 1}, **({} if products is None else {"render_products": products})}
    plan = load_plan(_write_plan(tmp_path, config, run_dir, run_options=options))
    with EventStream(run_dir / EVENTS_FILENAME, mirror=None) as events:
        execute_plan(plan, events=events)
    assert seen == [maps_off]
