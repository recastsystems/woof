"""A hex roster member's hours in woof's own member pool (woof.hex.member_pool), CPU only.

The converter and the card are stand-ins; the pool is written by woof's own writer and read back by woof's own reader,
the two the pooled ensemble runs.  In 0.7.8 a hex member's pool was another format on another grid, which that reader
refuses: every test of the pool fails there."""
from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import member_pool as mp

pytest.importorskip("woof.ensemble.pool", reason="a member pool needs woof 3.0.15 or later")

CYCLE = "2026-05-06T18"


def roster(**changes):
    doc = {"schema": "gpuwm.roster.v1", "roster": "quick-hex-8", "cycle": CYCLE, "hours": 3,
           "place": {"lat": 36.0, "lon": -97.0},
           "hex": {"coreRadiusKm": 60, "fineDxM": 3000, "backgroundKm": 96, "physics": "hrrrv5", "mesh": "region"},
           "regional": {"domain": {"lat": 36.0, "lon": -97.0, "widthKm": 150, "heightKm": 120}, "dxKm": 3},
           "rows": [{"id": "m1", "engine": "regional", "start": "centre"},
                    {"id": "m5", "engine": "hex", "label": "HRRR start", "start": "centre"},
                    {"id": "m6", "engine": "hex", "label": "RRFS start", "start": "centre"}]}
    doc.update(changes)
    return doc


# ------------------------------------------------------------------------------------------------------------ the grid
def test_the_lattice_is_gpuwms_own_grid_for_an_experiment_and_for_the_roster_box(monkeypatch, tmp_path):
    from woof.static.projection import projection_class

    grid = projection_class("lambert")(36.0, -97.0, 26.0, 46.0, -97.0, 3000.0, 3000.0, 51, 41)
    lattice = mp.lattice_from_grid(grid, "x")
    assert lattice.window == "lambert:36.0,-97.0,3000.0,50,40,26.0,46.0,-97.0" and lattice.shape == (40, 50)
    latitude, longitude = grid.latlon_mass()
    assert lattice.latitude.tobytes() == np.asarray(latitude, np.float32).tobytes()
    assert lattice.longitude.tobytes() == np.asarray(longitude, np.float32).tobytes()
    # A roster's own box, with no experiment named, is the same cone: woof domain's rule for a point.
    own = mp.lattice_from_roster(roster())
    assert own.window == lattice.window and np.array_equal(own.latitude, lattice.latitude)
    assert mp.lattice_from_roster(roster(regional={})) is None
    # --lattice: the first domain of the experiment the regional members run.
    monkeypatch.setattr("woof.experiment.load_experiment", lambda path: "experiment")
    monkeypatch.setattr("woof.static.projection.grids_from_projection_config", lambda exp: [grid, "a nest"])
    assert mp.lattice_for(roster(), tmp_path / "experiment.toml").window == lattice.window


def test_a_grid_the_converter_cannot_land_on_is_refused_by_name():
    from woof.static.projection import projection_class

    mercator = projection_class("mercator")(10.0, -97.0, 10.0, 10.0, -97.0, 3000.0, 3000.0, 51, 41)
    with pytest.raises(mp.MemberPoolError, match="Lambert grid only"):
        mp.lattice_from_grid(mercator, "--lattice x.toml")


def test_no_products_needs_a_pool():
    with pytest.raises(mp.MemberPoolError, match="names no regional.domain"):
        mp.lattice_for(roster(regional={}))
    assert mp.lattice_for(roster(regional={}), needed=False) is None


def test_the_core_mask_is_the_great_circle_round_the_place():
    lattice = mp.lattice_from_roster(roster())
    inside = mp.core_mask(lattice.latitude, lattice.longitude, (36.0, -97.0), 60.0)
    assert inside[20, 25] and not inside[0, 0]
    assert inside.sum() * 9.0 == pytest.approx(np.pi * 60.0 ** 2, rel=0.04)     # the cone shortens the grid here


# ---------------------------------------------------------------------------------------------------------- the writer
class Collector:
    """woof's member diagnostics as this door drives them, answered by woof's own pool writer."""

    fail: set = set()
    made: list = []

    def __init__(self, root, *, members, renderer, start_time, member_order, render_products, gpu_replay, member_pool,
                 array_module, masked_rain_counters=False, gust=None):
        assert members == 1 and render_products == () and masked_rain_counters and gust
        self.start, self.pool, self.times = start_time, Path(member_pool), []
        Collector.made.append(self)

    def submit(self, *, state, streamed, metadata, refl_field, valid_time, grid_id, episode, member_id):
        from woof.ensemble.pool import write_member_frames

        if (member_id, valid_time.hour) in Collector.fail:
            raise RuntimeError("diagnostics stopped")
        assert not self.times or valid_time > self.times[-1]        # its rain windows need the earlier hours first
        self.times.append(valid_time)
        fields = {"rain_total": np.asarray(streamed.history_fields()["RAINNC"])[None]}
        write_member_frames(self.pool / "d01", fields, member_ids=[member_id],
                            valid_time=valid_time.strftime(mp.TIME_FORMAT), requests=[SimpleNamespace(
                                field="rain_total", units="mm")], latitude=metadata["XLAT"],
                            longitude=metadata["XLONG"])

    def finish_run(self):
        return {}


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A run folder with a two-member plan, a converter that puts a constant on the lattice, and no real store."""
    from woof.hex import column_store, ensemble_products, render_door

    doc, lattice = roster(), mp.lattice_from_roster(roster())
    Collector.fail, Collector.made = set(), []
    converted, broken = [], set()

    def convert(exe, *, histories, scratch, window, simulation_start, **words):
        assert window == lattice.window and words["remap"] == "product" and words["field_set"] == "surface"
        stamp = Path(histories[0]).name.split(".", 1)[1][:-3].replace(".", "_")
        converted.append(str(histories[0]))
        if str(histories[0]) in broken:
            broken.discard(str(histories[0]))
            raise RuntimeError("killed")
        frames = Path(scratch) / "frames"
        frames.mkdir(parents=True)
        (frames / f"wrfout_d01_{stamp}").write_text(Path(histories[0]).read_text())

    def read(path, extra=(), skip=()):
        value = float(Path(path).read_text())
        return {"RAINNC": np.full(lattice.shape, value, np.float32),
                "T": np.full((2, *lattice.shape), value, np.float32)}, lattice.latitude, lattice.longitude

    def columns(frames, out, **words):
        stamp = Path(frames[0]).name[len("wrfout_d01_"):].replace("-", "").replace("_", "")
        target = Path(out) / "d01" / f"{stamp[:8]}T{stamp[8:]}Z.wcol"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("columns")
        return {"files": 1}
    monkeypatch.setattr(render_door, "convert_frames", convert)
    monkeypatch.setattr(render_door, "resolve_convert_exe", lambda exe: Path("converter"))
    monkeypatch.setattr(ensemble_products, "read_frame", read)
    monkeypatch.setattr(ensemble_products, "frame_field_set", lambda exe: "surface")     # a converter of 0.8
    monkeypatch.setattr(column_store, "write", columns)
    members = [{"key": key, "member_index": index, "init": tmp_path / "init.nc", "start_time": "2026-05-06_18:00:00"}
               for key, index in (("m5", 1), ("m6", 2))]
    beside = mp.PoolBeside(tmp_path, doc, members, grid=tmp_path / "grid.nc", lattice=lattice,
                           popen=lambda *a, **k: SimpleNamespace(wait=lambda timeout=None: 0, poll=lambda: 0))
    beside.start()

    def frame(key, hour, value, group="g01"):
        folder = tmp_path / "ensemble" / group / key
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"history.2026-05-06_{hour:02d}.00.00.nc"
        path.write_text(str(value))
        with (folder / "history-ready.jsonl").open("a") as ready:
            ready.write(json.dumps({"path": str(path)}) + "\n")
        return path
    return SimpleNamespace(run=tmp_path, doc=doc, lattice=lattice, beside=beside, frame=frame, converted=converted,
                           broken=broken)


def write_all(bench, **words):
    return mp.run_writer(bench.beside.plan_path, collector_class=Collector, array_module=SimpleNamespace(), **words)


def test_gpuwms_own_reader_takes_a_hex_members_pool_beside_a_regional_members(bench):
    from woof.ensemble.pool import MemberPool, write_member_frames

    for key in ("m5", "m6"):
        for hour in (18, 19, 20):
            bench.frame(key, hour, hour)
    bench.beside.closed_path.write_text("{}")
    write_all(bench)
    pools = bench.beside.finish()
    for index, (key, pool) in enumerate(pools.items(), 1):
        mp.write_record(bench.doc, {"key": key, "roster_row": bench.doc["rows"][index], "member_index": index,
                                    "outcome": "ran", "pool": pool, "start_time": "2026-05-06_18:00:00"},
                        bench.run / "members" / key)
    member = MemberPool(bench.run / "members" / "m5")
    assert (member.identity, member.engine) == ("m5", "hex")
    assert getattr(member, "label", "HRRR start") == "HRRR start"      # gpuwm 3.0.16 reads the label as well
    assert [when.hour for when in sorted(member.frames)] == [18, 19, 20]
    # A regional member on the experiment's grid: one lattice, or woof refuses the set.
    write_member_frames(bench.run / "regional", {"rain_total": np.zeros((1, *bench.lattice.shape), np.float32)},
                        member_ids=[0], valid_time="2026-05-06_18:00:00",
                        requests=[SimpleNamespace(field="rain_total", units="mm")], latitude=bench.lattice.latitude,
                        longitude=bench.lattice.longitude)
    assert MemberPool(bench.run / "regional" / "000").lattice == member.lattice
    plane = member.read(sorted(member.frames)[2], ["rain_total"])["rain_total"]
    assert plane[20, 25] == 20.0 and np.isnan(plane[0, 0])      # inside the 3 km core, and outside it
    # The pool counts from the roster's cycle, so the collector takes no earlier total off it.
    assert member.run_start(dt.datetime(2026, 5, 6, 18, tzinfo=dt.timezone.utc)).hour == 18
    assert sorted(p.name for p in (bench.run / "members" / "m6" / "columns" / "d01").iterdir()) == [
        "20260506T180000Z.wcol", "20260506T190000Z.wcol", "20260506T200000Z.wcol"]
    assert pools["m5"]["frames"] == 3 and pools["m5"]["columns"] == 3 and "error" not in pools["m5"]
    assert not (bench.run / "pool-spool").exists()


def test_an_hour_is_in_the_pool_while_the_members_still_run(bench):
    bench.frame("m5", 18, 1.0)
    seen, go_on = [], threading.Event()

    def sleep(seconds):
        index = bench.run / "members" / "m5" / "pool" / "pool.json"
        if not seen:
            seen.append(len(json.loads(index.read_text())["frames"]))
            # The breakage: the pool was written only after a member's last hour, so no chance map could be drawn early.
            assert seen == [1] and not bench.beside.closed_path.exists()
            bench.frame("m5", 19, 2.0)
            bench.frame("m6", 18, 3.0)
        elif len(json.loads(index.read_text())["frames"]) == 2:
            bench.beside.closed_path.write_text("{}")
            go_on.set()
    document = write_all(bench, sleep=sleep)
    assert go_on.is_set()
    assert {row["id"]: [hour["valid_time"][11:13] for hour in row["hours"]] for row in document["members"]} == {
        "m5": ["18", "19"], "m6": ["18"]}


def test_a_member_run_again_writes_its_hours_again_from_the_new_forecast(bench):
    from woof.ensemble.pool import MemberPool

    bench.frame("m5", 18, 1.0)
    calls = []

    def sleep(seconds):
        calls.append(1)
        if len(calls) == 1:
            bench.frame("m5", 18, 7.0, group="r1-g01")
            bench.frame("m5", 19, 8.0, group="r1-g01")
        else:
            bench.beside.closed_path.write_text("{}")
    write_all(bench, sleep=sleep)
    member = MemberPool(bench.run / "members" / "m5" / "pool")
    assert [float(member.read(when, ["rain_total"])["rain_total"][20, 25]) for when in sorted(member.frames)] == [7.0, 8.0]


def test_a_converter_that_was_killed_is_tried_again_and_the_hours_keep_their_order(bench):
    bench.frame("m5", 18, 1.0)
    second = bench.frame("m5", 19, 2.0)
    bench.frame("m5", 20, 3.0)
    bench.broken.add(str(second))
    bench.beside.closed_path.write_text("{}")
    document = write_all(bench)
    row = document["members"][0]
    assert row["error"] is None and [hour["valid_time"][11:13] for hour in row["hours"]] == ["18", "19", "20"]


def test_a_member_whose_pool_fails_is_named_and_the_others_go_on(bench):
    for key in ("m5", "m6"):
        for hour in (18, 19):
            bench.frame(key, hour, 1.0)
    Collector.fail = {(1, 19)}
    bench.beside.closed_path.write_text("{}")
    document = write_all(bench)
    rows = {row["id"]: row for row in document["members"]}
    assert "diagnostics stopped" in rows["m5"]["error"] and rows["m6"]["error"] is None
    assert len(rows["m6"]["hours"]) == 2
    pools = bench.beside.finish()
    record = mp.member_record(bench.doc, {"key": "m5", "outcome": "ran", "pool": pools["m5"]})
    assert record["outcome"] == "no pool" and "diagnostics stopped" in record["pool"]["error"]


def test_a_lost_member_waits_for_nothing_and_keeps_the_hours_it_has(bench):
    bench.frame("m5", 18, 1.0)
    bench.beside.finish(lost=["m6"])
    document = write_all(bench)
    assert [len(row["hours"]) for row in document["members"]] == [1, 0]
    assert "error" not in bench.beside.finish(lost=["m6"])["m6"]


# ---------------------------------------------------------------------------------------------------------- the record
def test_a_members_record_is_the_regional_engines_and_says_nothing_of_its_outcome_while_it_runs():
    row = {"id": "m5", "label": "HRRR start", "engine": "hex", "start": "centre"}
    running = mp.member_record(roster(), {"key": "m5", "roster_row": row, "member_index": 1})
    assert running["schema"] == "gpuwm.roster-member.v1" and running["row"] == "m5" and running["engine"] == "hex"
    # The breakage: the record said "ran", which the pooled run's reader takes for a failure and runs the member again.
    assert "outcome" not in running
    assert mp.member_record(roster(), {"key": "m5", "roster_row": row, "outcome": "ran"})["outcome"] == "succeeded"
    assert mp.member_record(roster(), {"key": "m5", "roster_row": row, "outcome": "missing"})["outcome"] == "failed"
    refused = mp.member_record(roster(), {"key": "m5", "roster_row": row, "refused": "no such source"})
    assert refused["outcome"] == "refused" and refused["refusal"] == "no such source"
