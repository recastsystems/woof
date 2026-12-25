"""Checkpoint barriers preserve asynchronous product and retirement identities."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from threading import Event, RLock, Thread

import numpy as np
import pytest

from woof.ensemble.batch_product_output import HeadlineDiagnosticCollector, NativeDiagnosticSpool
from woof.ensemble.batch_products import FieldProducts
from woof.ensemble.product_consumer import DiagnosticProductConsumer
from woof.ensemble.restart_roster import CheckpointProgress
from woof.output_identity import completed_file_record


def test_idle_barrier_is_bounded_and_does_not_close_later_hour_admission():
    consumer = DiagnosticProductConsumer()
    entered, release = Event(), Event()
    consumer.submit(("d01", "hour1"), device=0,
        replay=lambda: (entered.set(), release.wait(5)))
    assert entered.wait(5)
    try:
        with pytest.raises(TimeoutError, match="bounded hold"):
            consumer.wait_idle(timeout=.01)
        assert not consumer.receipt()["closed"]
        release.set()
        consumer.wait_idle(timeout=5)
        completed = []
        consumer.submit(("d01", "hour2"), device=0, replay=lambda: completed.append(2))
        consumer.wait_idle(timeout=5)
        assert completed == [2]
    finally:
        release.set()
        consumer.close()


def test_timeout_keeps_old_roster_without_binding_new_checkpoint_or_step_retry(tmp_path, monkeypatch):
    from woof.ensemble import restart_roster
    roster = tmp_path / restart_roster.ROSTER
    roster.write_bytes(b"previous coherent member checkpoint")
    calls, bound, sealed, events = [], [], [], []
    class Collector:
        def save_resume(self):
            calls.append(1)
            raise TimeoutError("busy product owner")
    def bind(root, checkpoint):
        # The owner binding is written first; a deferred snapshot removes it.
        bound.append(checkpoint)
        checkpoint.with_suffix(".member.json").write_text("{}")
    def seal(root, *, collector=None):
        # seal saves the collector snapshot under its checkpoint hold before
        # it writes a roster; a timeout there publishes nothing.
        collector.save_resume()
        sealed.append(root)
    monkeypatch.setattr(restart_roster, "bind_checkpoint_member", bind)
    monkeypatch.setattr(restart_roster, "seal", seal)
    progress = CheckpointProgress(lambda **event: events.append(event), collector=Collector(),
        root=tmp_path, manifest_lock=RLock())
    progress(last_checkpoint=tmp_path / "new.npz", outer_step=10)
    progress(last_checkpoint=tmp_path / "new.npz", outer_step=11)
    assert calls == [1] and bound == [tmp_path / "new.npz"] and not sealed
    assert len(events) == 2 and "ensemble_checkpoint_deferred" in events[0]
    assert roster.read_bytes() == b"previous coherent member checkpoint"
    assert not (tmp_path / "new.member.json").exists()


def test_checkpoint_barrier_propagates_consumer_failure():
    consumer = DiagnosticProductConsumer()
    consumer.submit(("d01", "hour1"), device=0,
        replay=lambda: (_ for _ in ()).throw(ValueError("wrong diagnostic identity")))
    with pytest.raises(RuntimeError, match="wrong diagnostic identity"):
        consumer.wait_idle(timeout=5)
    consumer.close(cancel=True)


def collector(root, **options):
    return HeadlineDiagnosticCollector(root, members=2, renderer="rw_wrfbatch",
        start_time=datetime(2024, 1, 1), requests=(FieldProducts("wind10", "m s-1", (25.,)),),
        array_module=np, available_bytes=0, keep_member_files=True, **options)


def spool(owner):
    coords = np.zeros((2, 2), np.float32)
    geometry = hashlib.sha256(coords.tobytes() * 2).hexdigest()
    result = NativeDiagnosticSpool(owner.root, members=owner.members, requests=owner.requests,
        latitude=coords, longitude=coords, renderer="rw_wrfbatch", keep_member_files=True)
    owner.spools[("d01", geometry)] = result
    return result


def pack_record(path, member=0):
    return {"path": path, "member_ids": (member,), "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def frame(valid, packs, members, *, status="pending", products=()):
    return {"valid_time": valid, "domain": "d01", "status": status,
        "members_received": list(members), "members_expected": 2, "packs": packs,
        "products": list(products), "maps": [], "available_fields": ["wind10"], "unavailable_fields": []}


def test_snapshot_saves_an_inflight_frame_pending_with_its_packs(tmp_path):
    # The checkpoint hold does not wait for a frame being drawn (THE BREAKAGE in
    # NativeDiagnosticSpool.save_resume: members stood still at every checkpoint
    # while one consumer drew): the frame is saved still pending, its packs named,
    # and a resumed run draws it again.
    original = collector(tmp_path)
    output = spool(original)
    diagnostic = tmp_path / "diagnostic.nc"
    diagnostic.write_bytes(b"immutable diagnostic")
    valid = "2024-01-01_00:00:00"
    output.frames[valid] = frame(valid, [pack_record(diagnostic)], (0, 1))
    output._manifest()
    entered, release, saved = Event(), Event(), []
    product = tmp_path / "product.nc"
    def replay():
        entered.set()
        assert release.wait(5)
        with output._lock:
            product.write_bytes(b"verified aggregate product")
            output.frames[valid].update(status="complete", products=["product.nc"])
            diagnostic.unlink()
            output._manifest()
    original.product_consumer.submit(("d01", valid), device=0, replay=replay)
    assert entered.wait(5)
    writer = Thread(target=lambda: saved.append(original.save_resume(timeout=5)))
    writer.start()
    writer.join(5)
    try:
        assert not writer.is_alive() and len(saved) == 1
        assert "diagnostic.nc" in saved[0]["files"] and "product.nc" not in saved[0]["files"]
    finally:
        release.set()
    assert not original.product_consumer.receipt()["closed"]
    original.product_consumer.close()
    assert product.read_bytes() == b"verified aggregate product" and not diagnostic.exists()


def test_fresh_process_snapshot_keeps_retired_history_identity_and_pending_pack(tmp_path):
    source, fresh = tmp_path / "source", tmp_path / "fresh"
    original = collector(source)
    output = spool(original)
    raw = source / "members/member-0000/wrfout_d01_2024-01-01_00-00-00"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"completed history")
    identity = original.history_ledger.register(completed_file_record(raw), member_id=0,
        grid_id=1, episode=0, valid_time=datetime(2024, 1, 1))
    original.member_files = [{"member_id": 0, "domain": "d01", "path": identity["path"], "bytes": identity["bytes"]}]
    output.member_files = list(original.member_files)
    receipt_dir = original.history_ledger.retirements
    receipt_dir.mkdir()
    receipt = receipt_dir / (hashlib.sha256(identity["path"].encode()).hexdigest() + ".json")
    receipt.write_text(json.dumps({"schema": original.history_ledger.RETIREMENT,
        **{name: identity[name] for name in ("path", "bytes", "sha256")},
        "retired_at": "2024-01-01T00:00:30Z", "product_manifest_sha256": "b" * 64,
        "products": [{"path": "viewer/hour-0.pack", "bytes": 15, "sha256": "c" * 64}]}))
    raw.unlink()
    diagnostic = source / "diagnostic.nc"
    diagnostic.write_bytes(b"pending member one words")
    product = source / "product.nc"
    product.write_bytes(b"published complete hour")
    coordinate = source / "coordinate.nc"
    coordinate.write_bytes(b"sealed coordinate words")
    output.coordinate_file = {"path": "coordinate.nc", "bytes": coordinate.stat().st_size,
        "sha256": hashlib.sha256(coordinate.read_bytes()).hexdigest()}
    output.frames["2024-01-01_00:00:00"] = frame("2024-01-01_00:00:00", [], (0, 1),
        status="complete", products=("product.nc",))
    output.frames["2024-01-01_01:00:00"] = frame("2024-01-01_01:00:00", [pack_record(diagnostic, 1)], (1,))
    output._manifest()
    document = original.save_resume()
    original.product_consumer.close()
    assert identity["path"] not in document["files"]
    for name in [*document["files"], ".ensemble-resume/collector.json"]:
        destination = fresh / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, destination)
    resumed = collector(fresh, resume=True)
    resumed.restore_resume()
    restored = next(iter(resumed.spools.values()))
    assert resumed.history_ledger.inventory()[0]["retirement_state"] == "retired"
    assert resumed.member_files[0]["path"] == identity["path"]
    assert not (fresh / identity["path"]).exists()
    assert restored.coordinate_file == output.coordinate_file and not restored._publish_coordinates
    assert restored.frames["2024-01-01_01:00:00"]["packs"][0]["path"] == fresh / "diagnostic.nc"
    with pytest.raises(ValueError, match="already scheduled"):
        resumed.product_consumer.submit(("d01", "2024-01-01_00:00:00"), device=0, replay=lambda: None)
    resumed.product_consumer.close()
    (fresh / "diagnostic.nc").write_bytes(b"changed pending words")
    refused = collector(fresh, resume=True)
    with pytest.raises(ValueError, match="committed hash"):
        refused.restore_resume()


def test_complete_pending_hour_is_readmitted_once_on_cpu_after_restore(tmp_path, monkeypatch):
    original = collector(tmp_path)
    output = spool(original)
    paths = [tmp_path / f"member-{member}.nc" for member in (0, 1)]
    for member, path in enumerate(paths):
        path.write_bytes(f"sealed member {member} diagnostic".encode())
    valid = "2024-01-01_01:00:00"
    output.frames[valid] = frame(valid, [pack_record(path, member) for member, path in enumerate(paths)], (0, 1))
    output._manifest()
    original.save_resume()
    original.product_consumer.close(cancel=True)
    calls = []
    def finish(restored, clock, *, available_bytes, consumer, render_products):
        calls.append((clock, available_bytes, consumer.gpu_replay))
        restored.frames[clock].update(status="complete")
        restored._manifest()
    monkeypatch.setattr(NativeDiagnosticSpool, "finish_in_subprocess", finish)
    resumed = collector(tmp_path, resume=True)
    resumed.restore_resume()
    resumed.product_consumer.wait_idle(timeout=5)
    assert calls == [(valid, 0, False)]
    with pytest.raises(ValueError, match="already scheduled"):
        resumed.product_consumer.submit(("d01", valid), device=0, replay=lambda: None)
    resumed.product_consumer.close()


def test_ice_resume_preserves_missing_history_and_sampling_clock(tmp_path):
    from woof.ensemble.ice_accretion import FIELDS
    original = collector(tmp_path)
    key = (1,0,1,"fixed-grid")
    original.ice.history[key] = {"tick": 7200000000, "rain": np.full((2,2), 5., np.float32),
        **{name: np.array([[1.,np.nan],[3.,4.]],np.float32) for name in FIELDS}}
    original.ice.intervals = {1., 2.}
    original.save_resume()
    restored = collector(tmp_path)
    restored.restore_resume()
    assert restored.ice.intervals == {1., 2.}
    assert restored.ice.history[key]["tick"] == 7200000000
    for name in ("rain", *FIELDS):
        np.testing.assert_array_equal(restored.ice.history[key][name], original.ice.history[key][name])
    original.product_consumer.close()
    restored.product_consumer.close()



def test_save_retires_superseded_arrays_snapshots(tmp_path):
    from woof.ensemble.ice_accretion import FIELDS
    original = collector(tmp_path)
    key = (1, 0, 1, "fixed-grid")
    directory = tmp_path / ".ensemble-resume"
    sealed = directory / ("a" * 64 + ".nc")
    directory.mkdir(parents=True, exist_ok=True)
    sealed.write_bytes(b"sealed")
    (tmp_path / "ensemble-restart.json").write_text(json.dumps({"files": [
        {"path": ".ensemble-resume/" + sealed.name}]}))
    names = []
    for tick in (3600000000, 7200000000, 10800000000):
        original.ice.history[key] = {"tick": tick, "rain": np.full((2, 2), tick / 1e9, np.float32),
            **{name: np.full((2, 2), tick / 1e9, np.float32) for name in FIELDS}}
        names.append(Path(original.save_resume()["arrays"]).name)
    assert len(set(names)) == 3
    left = sorted(p.name for p in directory.glob("*.nc"))
    assert left == sorted([names[-1], sealed.name])
    restored = collector(tmp_path)
    restored.restore_resume()
    assert restored.ice.history[key]["tick"] == 10800000000
    original.product_consumer.close()
    restored.product_consumer.close()


class _Plane(np.ndarray):
    device = property(lambda self: type("Device", (), {"id": 0})())

    def set(self, value):
        self[...] = np.asarray(value)

    def get(self):
        return np.array(self)


def _headline(grid, block, a):
    (*_, rnc, rc, rsh, initial, _wind, cumulative, rain, _dew, _hum, _cells, _w, _h, has_c, has_s, sub) = a
    total = np.asarray(rnc) + (np.asarray(rc) if has_c else 0) + (np.asarray(rsh) if has_s else 0)
    cumulative[...] = total
    rain[...] = np.fmax(0, total - np.asarray(initial)) if sub else total


def _difference(grid, block, a):
    current, earlier, result, _cells = a
    result[...] = np.fmax(0, np.asarray(current) - np.asarray(earlier))


class _Arrays:
    """numpy standing in for the card's array library: the collector's three small kernels are these sums."""
    ndarray, float32, inf = _Plane, np.float32, np.inf

    class cuda:
        class runtime:
            getDevice = staticmethod(lambda: 0)
            memGetInfo = staticmethod(lambda: (10 ** 12, 10 ** 12))

    def __getattr__(self, name):
        return getattr(np, name)

    def zeros(self, shape, dtype=np.float32):
        return np.zeros(shape, dtype).view(_Plane)

    def asarray(self, x, dtype=None):
        return np.asarray(x, dtype=dtype).view(_Plane)

    def ascontiguousarray(self, x):
        return np.ascontiguousarray(x).view(_Plane)

    def asnumpy(self, x):
        return np.array(np.asarray(x))

    def get_default_memory_pool(self):
        return type("Pool", (), {"free_all_blocks": staticmethod(lambda: None)})()

    def RawModule(self, code, options=()):
        kernels = {"ensemble_headline_diagnostics": _headline, "ensemble_headline_rain_difference": _difference,
                   "ensemble_headline_composite": None}
        return type("Module", (), {"get_function": staticmethod(kernels.__getitem__)})()


class _Frame:
    def __init__(self, fields):
        self.fields = fields

    def history_fields(self):
        return self.fields


def _ensemble(root, monkeypatch, *, resume=False, **options):
    """A run's own collector on numpy: two members, frames replayed on the card, nothing drawn."""
    from woof.ensemble import batch_product_output, ice_accretion, precip_type
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    monkeypatch.setattr(batch_product_output, "record_module", lambda *a, **k: None)
    monkeypatch.setattr(ice_accretion.SavedFrameIce, "submit", lambda self, *a, **k: {})

    def typed(self, key, tick, fields, rain, *, ratio=None):
        # Only the precipitation-type kernel is left out: the running snowfall and the depth are given.
        planes = {"snow_10to1_total": self.xp.asarray(fields["SNOW10"]), "snow_depth": self.xp.asarray(fields["DEPTH"])}
        self.history[key] = {"tick": tick, "rain": self.xp.asnumpy(rain)}
        self._day_windows(key, tick, planes)
        return planes

    monkeypatch.setattr(precip_type.SavedFramePrecipType, "submit", typed)
    owner = HeadlineDiagnosticCollector(root, members=2, renderer="none", start_time=datetime(2026, 12, 22, 21),
        array_module=_Arrays(), gpu_replay=True, defer_replay=True, gust=False, severe=False, available_bytes=10 ** 12,
        render_products=(), resume=resume, **options)
    if resume:
        owner.restore_resume()
    return owner


def _hours(owner, hours, spacing=0.03):
    from datetime import timedelta
    y, x = np.mgrid[0:4, 0:6].astype(np.float32)
    latitude = 35 + y * np.float32(spacing)
    longitude = -97 + x * np.float32(spacing / np.cos(np.radians(35 + 1.5 * spacing)))
    for hour in hours:
        for member in range(2):
            rain = (hour + x + 6 * y) * np.float32(0.25) * hour * (member + 1)
            owner.submit(state=None, streamed=_Frame({"RAINNC": rain, "SNOWNC": rain, "SNOW10": rain * 10,
                    "DEPTH": rain * 5 + 7, "UP_HELI_MAX": rain + 1}),
                metadata={"XLAT": latitude, "XLONG": longitude}, refl_field=None,
                valid_time=datetime(2026, 12, 22, 21) + timedelta(hours=hour), grid_id=1, episode=0, member_id=member)


def _maps(owner):
    """({hour: the fields it draws}, {(hour, field, member): plane}, the products each domain makes of them)."""
    from woof.netcdf_bridge import Dataset
    drawn, planes, products = {}, {}, []
    for made in owner.spools.values():
        products.append([request.describe() for request in made.requests])
        for valid, row in made.frames.items():
            drawn[valid] = sorted(row["available_fields"])
            for pack in row["packs"]:
                with Dataset(owner.root / pack["path"]) as source:
                    for name in source.variables:
                        for position, member in enumerate(pack["member_ids"] if name != "member_ids" else ()):
                            planes[valid, name, int(member)] = np.array(source.variables[name][position])
    return drawn, planes, products


def _same(one, other):
    assert one[0] == other[0] and one[2] == other[2] and one[1].keys() == other[1].keys()
    assert all(np.array_equal(one[1][key], other[1][key], equal_nan=True) for key in one[1])


def test_an_ensemble_with_its_usual_maps_goes_on_after_a_stop_on_a_grid_finer_than_20_km(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): no product list named, so each domain's list holds the chances within
    40 km of a point; the restart rebuilt the store without them and stopped: "retained ensemble spool belongs to
    another member or product roster". The other restart tests name their list, so they passed."""
    whole = _ensemble(tmp_path / "whole", monkeypatch)
    _hours(whole, range(5))
    stopped = _ensemble(tmp_path / "stopped", monkeypatch)
    _hours(stopped, range(3))
    assert [r.field for made in stopped.spools.values() for r in made.requests if r.nmep_km], "the chances are not on"
    stopped.save_resume()
    resumed = _ensemble(tmp_path / "stopped", monkeypatch, resume=True)
    _hours(resumed, range(2, 5))
    _same(_maps(whole), _maps(resumed))


def test_the_24_h_snowfall_and_the_snow_depth_change_go_on_after_a_stop(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): what those two fields are taken from was in memory only, so a run
    stopped at hour 18 drew neither again. A state saved without it still loads, as the 3.0.19 ones are."""
    fields = ("snow_10to1_total", "snow_10to1_24h", "snow_depth", "snow_depth_change", "rain_total", "qpf_24h")
    requests = tuple(FieldProducts(name, "mm", (1.0,)) for name in fields)
    whole = _ensemble(tmp_path / "whole", monkeypatch, requests=requests)
    _hours(whole, range(0, 37, 6))
    stopped = _ensemble(tmp_path / "stopped", monkeypatch, requests=requests)
    _hours(stopped, range(0, 19, 6))
    stopped.save_resume()
    shutil.copytree(tmp_path / "stopped", tmp_path / "older")
    resumed = _ensemble(tmp_path / "stopped", monkeypatch, resume=True, requests=requests)
    _hours(resumed, range(18, 37, 6))
    made = _maps(resumed)
    assert "snow_10to1_24h" in made[0]["2026-12-23_21:00:00"] and "snow_depth_change" in made[0]["2026-12-23_21:00:00"]
    _same(_maps(whole), made)

    state = tmp_path / "older" / ".ensemble-resume" / "collector.json"
    document = json.loads(state.read_text(encoding="utf-8"))
    assert document.pop("ptype_days")
    state.write_text(json.dumps(document), encoding="utf-8")
    older = _ensemble(tmp_path / "older", monkeypatch, resume=True, requests=requests)
    _hours(older, range(24, 37, 6))
    drawn = _maps(older)[0]
    assert {"rain_total", "qpf_24h", "snow_10to1_total"} <= set(drawn["2026-12-23_21:00:00"])
    assert not {"snow_10to1_24h", "snow_depth_change"} & set(drawn["2026-12-23_21:00:00"])


def _follow(owner, frames, members=(0, 1)):
    """A nest that moves at frames 2, 3 and 5 (back over its first place), a frame every 15 minutes."""
    from datetime import timedelta
    y, x = np.mgrid[0:4, 0:6].astype(np.float32)
    places = [0, 0, 1, 2, 2, 1, 1, 0, 0]
    for frame in frames:
        for member in members:
            rain = (x + places[frame] + 6 * y + 1) * np.float32(0.25) * frame * (member + 1)
            owner.submit(state=None, streamed=_Frame({"RAINNC": rain, "SNOWNC": rain, "SNOW10": rain * 10, "DEPTH": rain * 5 + 7}),
                metadata={"XLAT": 35 + y * np.float32(.03), "XLONG": -97 + (x + places[frame]) * np.float32(.03)},
                refl_field=None, valid_time=datetime(2026, 12, 22, 21) + timedelta(minutes=15 * frame), grid_id=2,
                episode=0, member_id=member)


def test_a_restarted_member_goes_through_its_nests_moves_again(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): the saved state is written at one member's checkpoint and holds what
    every member had done by then; a member that restarts from an earlier hour repeats its moves, each was counted as a
    new one, and the ensemble ended with "diagnostic member/time was already submitted"."""
    from datetime import timedelta
    requests = tuple(FieldProducts(name, "mm", (1.0,)) for name in ("rain_total", "qpf_1h"))
    whole = _ensemble(tmp_path / "whole", monkeypatch, requests=requests)
    _follow(whole, range(9))
    stopped = _ensemble(tmp_path / "stopped", monkeypatch, requests=requests)
    _follow(stopped, range(6), members=(0,))
    _follow(stopped, range(4), members=(1,))
    stopped.save_resume()
    resumed = _ensemble(tmp_path / "stopped", monkeypatch, resume=True, requests=requests)
    y, x = np.mgrid[0:4, 0:6].astype(np.float32)

    def taken(member, frame, place):
        return resumed.has_rain_counter(datetime(2026, 12, 22, 21) + timedelta(minutes=15 * frame), 2, 0, member,
                                        35 + y * np.float32(.03), -97 + (x + place) * np.float32(.03))

    assert taken(0, 1, 0) and taken(0, 2, 1) and taken(0, 5, 1) and taken(1, 3, 2)
    assert not taken(1, 5, 1) and not taken(1, 7, 0) and not taken(0, 3, 0)
    # Both go back to the hour before (frame 4), and member 1 has further to go than it had.
    _follow(resumed, range(1, 9), members=(0,))
    _follow(resumed, range(1, 9), members=(1,))
    _same(_maps(whole), _maps(resumed))
    moves = [row["placement_sequence"] for row in resumed.rain_relocations if row["member_id"] == 1]
    assert moves == [1, 2, 3, 4], "a move that is really new still counts as one"


def test_a_nest_that_reached_a_new_place_after_the_checkpoint_goes_there_again(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (24 Dec 2026): two members at 3 km with a nest that follows a storm, stopped between two
    checkpoints, ended at the first repeated move with "ensemble manifest already exists; use a new run output directory"."""
    import json
    from woof.ensemble import restart_roster
    requests = tuple(FieldProducts(name, "mm", (1.0,)) for name in ("rain_total", "qpf_1h"))
    whole = _ensemble(tmp_path / "whole", monkeypatch, requests=requests)
    _follow(whole, range(9))
    root = tmp_path / "stopped"
    stopped = _ensemble(root, monkeypatch, requests=requests)
    _follow(stopped, range(2))
    (root / restart_roster.IDENTITIES).write_text(json.dumps({"members": [], "member_order": []}), encoding="utf-8")
    (root / "ensemble-run.json").write_text("{}", encoding="utf-8")
    record = restart_roster.seal(root, collector=stopped)
    _follow(stopped, range(2, 5))
    before = {path.parent.name for path in root.glob("*/ensemble-manifest.json")}
    removed = restart_roster.restore_roster(record, root=root)["removed_after_seal"]
    left = {path.parent.name for path in root.glob("*/ensemble-manifest.json")}
    assert len(before) == 3 and len(left) == 1 and {f"{name}/ensemble-manifest.json" for name in before - left} <= set(removed)
    resumed = _ensemble(root, monkeypatch, resume=True, requests=requests)
    _follow(resumed, range(2, 9))
    _same(_maps(whole), _maps(resumed))


def _quarters(owner, sizes, frames, *, shift=lambda frame: 0):
    from datetime import timedelta
    y, x = np.mgrid[0:sizes.shape[2], 0:sizes.shape[3]].astype(np.float32)
    for frame in frames:
        for member in range(2):
            owner.submit(state=None, streamed=_Frame({"RAINNC": x * 0, "SNOWNC": x * 0, "SNOW10": x * 0, "DEPTH": x * 0,
                    "UP_HELI_MAX": x + 1, "HAILCAST_DIAM_MAX": sizes[member, frame]}),
                metadata={"XLAT": 35 + y * np.float32(.03), "XLONG": -97 + (x + shift(frame)) * np.float32(.03)},
                refl_field=None, valid_time=datetime(2026, 12, 22, 21) + timedelta(minutes=15 * frame), grid_id=2,
                episode=0, member_id=member)


@pytest.mark.parametrize("stop", (None, 6))
def test_an_hours_largest_hail_is_the_hours_whatever_the_output_interval(tmp_path, monkeypatch, stop):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): the model's largest hail starts again at every frame, and the hourly map
    took the full hour's frame alone: with 15 min frames, the hour's last quarter."""
    requests = (FieldProducts("hail", "mm", (25.4,)), FieldProducts("uh", "m2 s-2", (75.0,)))
    sizes = np.random.default_rng(3).uniform(0, 60, (2, 9, 4, 6)).astype(np.float32)
    owner = _ensemble(tmp_path, monkeypatch, requests=requests)
    _quarters(owner, sizes, range(9 if stop is None else stop + 1))
    if stop is not None:
        owner.save_resume()
        owner = _ensemble(tmp_path, monkeypatch, resume=True, requests=requests)
        _quarters(owner, sizes, range(4, 9))
    drawn, planes, _ = _maps(owner)
    assert [valid[11:16] for valid in sorted(drawn) if "hail" in drawn[valid]] == ["22:00", "23:00"]
    for hour, frames in ((22, slice(1, 5)), (23, slice(5, 9))):
        for member in range(2):
            np.testing.assert_array_equal(planes[f"2026-12-22_{hour}:00:00", "hail", member], sizes[member, frames].max(0))
    # Nothing has turned at the start either: an earlier-begun member of a pooled set filed its last hour's there.
    assert "uh" not in drawn["2026-12-22_21:00:00"] and "uh" in drawn["2026-12-22_21:15:00"]


def test_an_hours_hail_follows_a_nest_that_moved(tmp_path, monkeypatch):
    sizes = np.zeros((2, 5, 4, 6), np.float32)
    sizes[:, 1, 2, 3] = 40   # a stone at column 3 of the nest's first place, which is column 1 after it moved by two
    sizes[:, 4, 0, 0] = 10
    owner = _ensemble(tmp_path, monkeypatch, requests=(FieldProducts("hail", "mm", (25.4,)),))
    _quarters(owner, sizes, range(5), shift=lambda frame: 2 * (frame > 2))
    _, planes, _ = _maps(owner)
    wanted = np.zeros((4, 6), np.float32)
    wanted[2, 1], wanted[0, 0] = 40, 10
    np.testing.assert_array_equal(planes["2026-12-22_22:00:00", "hail", 0], wanted)


def _ten(root, monkeypatch, **options):
    from woof.rustwx import find_ensemble_product_renderer
    from woof.ensemble import batch_product_output, ice_accretion
    renderer = find_ensemble_product_renderer()
    if renderer is None or not Path(renderer).is_file():
        pytest.skip("needs the rw_ensbatch program")
    monkeypatch.setenv("WOOF_COLUMNS", "off")
    monkeypatch.setattr(batch_product_output, "record_module", lambda *a, **k: None)
    monkeypatch.setattr(ice_accretion.SavedFrameIce, "submit", lambda self, *a, **k: {})
    return HeadlineDiagnosticCollector(root, members=10, renderer=renderer, start_time=datetime(2026, 12, 22, 21),
        array_module=_Arrays(), gust=False, severe=False, available_bytes=10 ** 12, render_products=(),
        requests=(FieldProducts("rain_total", "mm", (5.0, 20.0)),), **options)


def _rain(member, hour):
    return np.random.default_rng(100 * member + 7).uniform(0, 15, (24, 30)).astype(np.float32) * hour


def _give(owner, member, hours):
    from datetime import timedelta
    y, x = np.mgrid[0:24, 0:30].astype(np.float32)
    for hour in hours:
        owner.submit(state=None, streamed=_Frame({"RAINNC": _rain(member, hour)}), refl_field=None, grid_id=1, episode=0,
            metadata={"XLAT": 35 + y * np.float32(.03), "XLONG": -97 + x * np.float32(.036)},
            valid_time=datetime(2026, 12, 22, 21) + timedelta(hours=hour), member_id=member)


def test_the_members_left_count_the_same_when_every_weighted_one_is_lost(tmp_path, monkeypatch):
    """--family-weights ai=1,physics=0 and the AI member lost: the nine physics members' hours are drawn, one share each."""
    from woof.netcdf_bridge import Dataset
    owner = _ten(tmp_path, monkeypatch, member_metadata=tuple(
        {"member_id": member, "weight": 1.0 if member == 3 else 0.0} for member in range(10)))
    finished = tuple(member for member in range(10) if member != 3)
    for member in range(10):
        _give(owner, member, range(2) if member == 3 else range(3))
    owner.go_on_with(finished)
    owner.finish_run()
    owner.require_complete()
    frames = json.loads((tmp_path / "d01" / "ensemble-manifest.json").read_text())["frames"]
    for hour, those in ((1, (3,)), (2, finished)):
        with Dataset(tmp_path / frames[hour]["products"][0]) as made:
            np.testing.assert_allclose(np.asarray(made.variables["rain_total_mean"][:]),
                                       np.mean([_rain(member, hour) for member in those], axis=0), rtol=1e-5)
            assert json.loads(made.ensemble_weighting)["weighting"] == ("equal members" if hour == 2 else "declared roster masses")


def test_the_hours_a_lost_member_did_not_reach_are_drawn_from_the_nine_that_finished(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): one failed member of ten left no combined file for any hour after its
    last, and the nine good members' run ended as failed."""
    from woof.netcdf_bridge import Dataset
    owner = _ten(tmp_path, monkeypatch)
    lost, finished = 3, tuple(member for member in range(10) if member != 3)
    for member in range(10):
        _give(owner, member, range(2) if member == lost else range(4))
    owner.go_on_with(finished)
    owner.finish_run()
    owner.require_complete()
    frames = json.loads((tmp_path / "d01" / "ensemble-manifest.json").read_text())["frames"]
    assert [row["status"] for row in frames] == ["complete"] * 4
    assert [len(row["members_received"]) for row in frames] == [10, 10, 9, 9]
    assert [row.get("members_left_out") for row in frames] == [None, None, [lost], [lost]]
    for hour, row in enumerate(frames):
        if not row["products"]:
            continue  # the start: no member has rain
        those = range(10) if hour < 2 else finished
        with Dataset(tmp_path / row["products"][0]) as made:
            assert made.ensemble_members == len(those)
            assert getattr(made, "ensemble_members_planned", None) == (None if hour < 2 else 10)
            # The stamps and the paintball key read "Member 5" for the fifth member, whoever is missing before it.
            named = json.loads(getattr(made, "ensemble_member_metadata", "[]"))
            assert [row["member_label"] for row in named] == ([] if hour < 2 else [f"Member {member + 1}" for member in finished])
            chance = np.asarray(made.variables["rain_total_probability"][:])
        for place, amount in enumerate((5.0, 20.0)):
            counted = sum((_rain(member, hour) >= amount).astype(int) for member in those) / len(those)
            np.testing.assert_allclose(chance[place], counted, atol=1e-6)
    assert not list((tmp_path / ".ensemble-diagnostics").rglob("pack-*.nc")), "the lost member's planes stay behind"


def test_a_set_that_lost_members_before_its_maps_says_how_many_it_had(tmp_path, monkeypatch):
    """woof hex draws its maps once every forecast has ended: ten members of a set of twelve read "10 of 12 members"."""
    from woof.netcdf_bridge import Dataset
    said = {}
    for asked in (12, 10, None):
        owner = _ten(tmp_path / str(asked), monkeypatch, members_planned=asked)
        for member in range(10):
            _give(owner, member, range(2 + (member != 3)))
        if asked == 12:                      # and one more stops while they are drawn: the count stays the whole set's
            owner.go_on_with(tuple(member for member in range(10) if member != 3))
        owner.finish_run()
        for path in sorted((tmp_path / str(asked)).rglob("ensemble_*.nc")):
            with Dataset(path) as made:
                said[asked, int(made.ensemble_members)] = getattr(made, "ensemble_members_planned", None)
    assert said == {(12, 10): 12, (12, 9): 12, (10, 10): None, (None, 10): None}


def test_a_run_without_its_lost_member_can_still_run_it_again(tmp_path, monkeypatch):
    """The state saved before those hours are drawn holds them open, so the member started again completes them."""
    owner = _ten(tmp_path, monkeypatch)
    for member in range(10):
        _give(owner, member, range(2) if member == 3 else range(4))
    owner.product_consumer.wait_idle(timeout=None)
    owner.save_resume()
    shutil.copytree(tmp_path, tmp_path.with_name("kept"))
    owner.product_consumer.close()
    monkeypatch.chdir(tmp_path)
    resumed = _ten(tmp_path.with_name("kept"), monkeypatch, resume=True)
    resumed.restore_resume()
    _give(resumed, 3, range(1, 4))
    resumed.finish_run()
    assert [len(frame["members_received"]) for spool in resumed.spools.values() for frame in spool.frames.values()] == [10] * 4
    assert all(frame["status"] == "complete" for spool in resumed.spools.values() for frame in spool.frames.values())


def test_a_nest_only_one_member_has_does_not_fail_the_finished_ensemble(tmp_path, monkeypatch):
    """THE BREAKAGE THIS PREVENTS (23 Dec 2026): each member's storm-following nest is born and ends with its own storm; an
    hour at which one member of two had one was "ensemble output roster incomplete", and the finished run ended as failed."""
    from datetime import timedelta
    owner = _ensemble(tmp_path, monkeypatch, requests=(FieldProducts("rain_total", "mm", (1.0,)),))
    owner.defer_replay = False
    y, x = np.mgrid[0:4, 0:6].astype(np.float32)
    for member, grid in ((0, 2),):
        owner.submit(state=None, streamed=_Frame({"RAINNC": x, "SNOWNC": x * 0, "SNOW10": x * 0, "DEPTH": x * 0}),
            metadata={"XLAT": 35 + y * np.float32(.01), "XLONG": -97 + x * np.float32(.01)}, refl_field=None,
            valid_time=datetime(2026, 12, 22, 21) + timedelta(hours=1), grid_id=grid, episode=1, member_id=member)
    owner.finish_run()
    receipt = owner.require_complete()
    assert [(row["domain"], row["members_received"]) for row in receipt["unavailable_products"]] == [("d02-episode-001", [0])]
    assert "1 of 2 members" in receipt["unavailable_products"][0]["reason"]
