"""The GFS-format stream on several ranks (woof hex 0.7.4): each rank folds its owned cells, the coordinator gathers.

THE BREAKAGE THIS PREVENTS (gfs_v17, two ranks at 60 km and two cards at 30 km, 1 Dec 2026): a run on several ranks
wrote every model history frame and no gfs-sfcf file.  These tests hold the gather to the one-card stream's words.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from woof.hex import gfs_history  # noqa: E402

N = 37
FIELD_NAMES = ("t2", "q2", "u10", "v10", "hfx", "lh", "qfx", "tsk", "pblh", "swdown", "glw", "xland", "xice",
               "swupb", "swdnb", "lwupb", "lwdnb", "rainc", "rainnc")


def _fields(rng, step):
    out = {name: rng.standard_normal(N).astype(np.float32) * 10 + 280 for name in FIELD_NAMES}
    out["xland"] = np.where(np.arange(N) % 3 == 0, 2.0, 1.0).astype(np.float32)
    out["xice"] = (np.arange(N) % 5 == 0).astype(np.float32) * 0.5
    out["rainc"] = np.full(N, 0.1 * step, dtype=np.float32) + np.arange(N, dtype=np.float32) * 1e-3
    out["rainnc"] = np.full(N, 0.2 * step, dtype=np.float32)
    out["precip_total"] = out["rainc"].astype(np.float64) + out["rainnc"]
    out["wind10m"] = np.sqrt(out["u10"] * out["u10"] + out["v10"] * out["v10"])
    return out


def _run(streams_and_ids, steps=4, dt=90.0):
    rng = np.random.default_rng(7)
    history = [_fields(rng, step) for step in range(steps + 1)]
    for stream, ids in streams_and_ids:
        stream.seed({k: v[ids] for k, v in history[0].items()}, t_seconds=0.0)
    for step in range(1, steps + 1):
        for stream, ids in streams_and_ids:
            stream.update({k: v[ids] for k, v in history[step].items()}, t_seconds=step * dt, dt_seconds=dt)


def test_rank_rows_gathered_equal_the_one_card_rows_value_for_value():
    one = gfs_history.GfsHistory(np, n_cells=N)
    # two ranks: owned cells first in each rank's local order, then halo cells owned by the other rank
    owned = [np.arange(0, 20), np.arange(20, N)]
    halos = [np.arange(20, 24), np.arange(16, 20)]
    local = [np.concatenate([owned[r], halos[r]]) for r in range(2)]
    ranks = [gfs_history.GfsHistory(np, n_cells=len(owned[r])) for r in range(2)]
    _run([(one, np.arange(N))] + [(ranks[r], local[r]) for r in range(2)])
    t = 4 * 90.0
    want, _ = one.take(t)
    per_rank = [gfs_history.rank_take({"gfs_history": ranks[r]}, t) for r in range(2)]
    assert all(item["error"] is None for item in per_rank)

    def assemble(layouts, mappings, *, kinds, native_pads):
        out = {}
        for name in mappings[0]:
            whole = np.zeros(N, dtype=mappings[0][name].dtype)
            for r, mapping in enumerate(mappings):
                whole[owned[r]] = np.asarray(mapping[name])[: len(owned[r])]
            out[name] = whole
        return out

    stream = gfs_history.RanksStream()
    job = gfs_history.ranks_frame_job(stream, [None, None], per_rank, assemble, Path("/tmp"), "2026-12-03_06.00.00",
                                      4, 90.0, {"qv": np.zeros((3, N), np.float32), "other": np.zeros(N)})
    assert job is not None and stream.error is None
    assert set(job["rows"]) == set(want)
    for name, value in want.items():
        assert job["rows"][name].tobytes() == np.asarray(value, dtype=np.float32).tobytes(), name
    assert job["found"] == {k: v for k, v in one.found.items() if k in job["found"]}
    assert set(job["arrays"]) == {"qv"}                 # only the frame sources the file reads
    assert job["path"].endswith("gfs-sfcf.2026-12-03_06.00.00.nc")
    assert job["steps"] == one.steps == 4


def test_a_failed_rank_stream_stops_the_gathered_stream_and_says_which_rank():
    stream = gfs_history.RanksStream()
    job = gfs_history.ranks_frame_job(stream, [None, None], [{"error": None, "rows": {}, "found": {}, "settings": {},
                                                               "steps": 0}, {"error": "step fields: boom"}],
                                      lambda *a, **k: {}, Path("/tmp"), "2026-12-03_06.00.00", 1, 90.0, {})
    assert job is None
    assert "rank 1" in stream.error and "boom" in stream.error


def test_rank_take_is_none_when_the_stream_is_off():
    assert gfs_history.rank_take({}, 0.0) is None
    assert gfs_history.rank_take({"gfs_history": None}, 0.0) is None


def _gather(owned, per_rank):
    whole = {}
    for name in per_rank[0]["rows"]:
        out = np.zeros(N, dtype=np.float32)
        for r, item in enumerate(per_rank):
            out[owned[r]] = np.asarray(item["rows"][name], dtype=np.float32)[: len(owned[r])]
        whole[name] = out
    return whole


def test_a_resumed_run_on_ranks_continues_the_buckets_its_rank_checkpoints_carry(monkeypatch):
    """THE BREAKAGE THIS PREVENTS (4 Dec 2026): the rank checkpoints did not carry the stream, so a resumed run on
    several ranks started its averages, extremes and buckets again and its later gfs-sfcf files differed from the
    one-card files.  A run through hourly frames past the 6 h reset, checkpointed at hour 3 on two ranks and resumed
    on two fresh ranks, must give the straight-through one-card rows byte for byte at every frame."""
    dt, steps, resume = 3600.0, 9, 3
    rng = np.random.default_rng(11)
    history = [_fields(rng, step) for step in range(steps + 1)]
    owned = [np.arange(0, 20), np.arange(20, N)]
    halos = [np.arange(20, 24), np.arange(16, 20)]
    local = [np.concatenate([owned[r], halos[r]]) for r in range(2)]

    one = gfs_history.GfsHistory(np, n_cells=N)
    one.seed(history[0], t_seconds=0.0)
    want = {}
    for step in range(1, steps + 1):
        one.update(history[step], t_seconds=step * dt, dt_seconds=dt)
        want[step] = {k: np.asarray(v, np.float32).copy() for k, v in one.take(step * dt)[0].items()}

    # first leg: two ranks to the checkpoint at hour 3 (taken after that frame's take and its resets)
    ranks = [gfs_history.GfsHistory(np, n_cells=len(owned[r])) for r in range(2)]
    for r in range(2):
        ranks[r].seed({k: v[local[r]] for k, v in history[0].items()}, t_seconds=0.0)
    for step in range(1, resume + 1):
        for r in range(2):
            ranks[r].update({k: v[local[r]] for k, v in history[step].items()}, t_seconds=step * dt, dt_seconds=dt)
        per_rank = [gfs_history.rank_take({"gfs_history": ranks[r]}, step * dt) for r in range(2)]
        got = _gather(owned, per_rank)
        for name, value in want[step].items():
            assert got[name].tobytes() == value.tobytes(), (step, name)
    entries = [{gfs_history.CHECKPOINT_KEY: gfs_history.rank_checkpoint({"gfs_history": ranks[r]})} for r in range(2)]
    assert all(entry[gfs_history.CHECKPOINT_KEY] is not None for entry in entries)

    # second leg: fresh ranks armed through attach_rank with their checkpoint entries (the card parts stubbed)
    which = {}

    def for_arwen(cp, *, n_cells, suite_enabled=None):
        return gfs_history.GfsHistory(np, n_cells=n_cells)

    def update_from_backend(stream, backend, *, t_seconds, dt_seconds, seed=False):
        fields = {k: v[local[backend]] for k, v in history[int(round(t_seconds / dt))].items()}
        if seed:
            stream.seed(fields, t_seconds=t_seconds)
        else:
            stream.update(fields, t_seconds=t_seconds, dt_seconds=dt_seconds)

    monkeypatch.setattr(gfs_history, "for_arwen", for_arwen)
    monkeypatch.setattr(gfs_history, "update_from_backend", update_from_backend)
    monkeypatch.setattr(gfs_history, "arwen_geometry",
                        lambda mesh, driver, cp: {"lat": np.zeros(N), "lon": np.zeros(N), "zgrid": None})
    stacks = [{"driver": None, "backend": r} for r in range(2)]
    for r in range(2):
        which[r] = gfs_history.attach_rank(stacks[r], None, mesh=None, n_owned=len(owned[r]), suite_enabled=True,
                                           initial=False, t_seconds=resume * dt, dt_seconds=dt, restart=entries[r])
        assert which[r]["armed"], which[r]
    for step in range(resume + 1, steps + 1):
        for r in range(2):
            gfs_history.rank_update(stacks[r], t_seconds=step * dt, dt_seconds=dt)
        per_rank = [gfs_history.rank_take(stacks[r], step * dt) for r in range(2)]
        assert all(item["error"] is None for item in per_rank)
        got = _gather(owned, per_rank)
        assert set(got) == set(want[step])
        for name, value in want[step].items():
            assert got[name].tobytes() == value.tobytes(), (step, name)


def test_a_rank_checkpoint_entry_carries_the_stream(monkeypatch):
    """download_rank puts this rank's stream state in its checkpoint entry (None with the stream off)."""
    import types
    from woof.hex.drivers import samehost_restart_v841 as restart
    fake = types.ModuleType("woof.hex.drivers.fullstep_lts_restart_v841")
    fake.download_class_state = lambda driver, layout: {"time_seconds": 0.0}
    monkeypatch.setitem(sys.modules, "woof.hex.drivers.fullstep_lts_restart_v841", fake)

    class _Stream:
        def synchronize(self):
            return None

    class _Cp:
        class cuda:
            @staticmethod
            def get_current_stream():
                return _Stream()

    class _Driver:
        cp = _Cp

    class _Backend:
        def restart_state(self):
            return {}

    layout = types.SimpleNamespace(cell_l2g=np.arange(5), edge_l2g=np.arange(7), n_owned_cells=5, n_owned_edges=7)
    stream = gfs_history.GfsHistory(np, n_cells=5)
    stream.seed({name: np.ones(5, np.float32) for name in FIELD_NAMES} | {"precip_total": np.ones(5),
                                                                           "wind10m": np.ones(5, np.float32)},
                t_seconds=0.0)
    entry = restart.download_rank({"driver": _Driver(), "backend": _Backend(), "gfs_history": stream}, layout, None)
    assert entry[gfs_history.CHECKPOINT_KEY]["n"] == 5
    entry = restart.download_rank({"driver": _Driver(), "backend": _Backend()}, layout, None)
    assert entry[gfs_history.CHECKPOINT_KEY] is None
