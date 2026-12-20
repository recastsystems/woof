"""woof les-batch: plan door, refusals by name, and (on a card) member identity."""
import datetime as dt
import threading

import numpy as np
import pytest

from conftest import requires_gpu
from woof.ensemble import les_batch as lb


def _plan(tmp_path, text):
    path = tmp_path / "plan.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_plan_rows_and_defaults(tmp_path):
    plan = lb.load_plan(_plan(tmp_path, """
[les]
nx = 117
nz = 118
minutes = 1.2
[member_defaults]
lat = 40.0
start = 2012-06-02T18:00:00
[[member]]
seed = 3
[[member]]
seed = 4
tsk = 305.0
start = 2012-06-03T12:00:00
"""))
    assert plan.shape.ny == 117 and plan.shape.total_steps() == 120
    assert [m.member_id for m in plan.members] == [0, 1]
    assert plan.members[0].lat == 40.0 and plan.members[1].tsk == 305.0
    assert plan.members[1].start == dt.datetime(2012, 6, 3, 12)


def test_plan_repeats_defaults_with_seeds(tmp_path):
    plan = lb.load_plan(_plan(tmp_path, "[les]\nminutes = 0.6\n[les_batch]\nmembers = 5\n"))
    assert [m.seed for m in plan.members] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("text, words", [
    ("[les]\nkm_opt = 4\n[les_batch]\nmembers = 2\n", "km_opt 2"),
    ("[les]\nphysics = 'ysu'\n[les_batch]\nmembers = 2\n", "physics"),
    ("[les]\nlateral = 'open'\n[les_batch]\nmembers = 2\n", "lateral"),
    ("[les]\nbogus = 1\n[les_batch]\nmembers = 2\n", "unknown keys"),
    ("[les]\nminutes = 0.505\n[les_batch]\nmembers = 2\n", "whole number"),
    ("[les]\n[[member]]\nterrain_m = 50.0\n", "flat"),
    ("[les]\n[[member]]\nid = 1\n[[member]]\nid = 1\n", "repeat"),
    ("[les]\n", "no [[member]] rows"),
])
def test_refused_by_name(tmp_path, text, words):
    with pytest.raises(lb.LesBatchRefused, match=words.replace("[", r"\[").replace("]", r"\]")):
        lb.load_plan(_plan(tmp_path, text))


def test_cli_refusal_exits_2(tmp_path, capsys):
    path = _plan(tmp_path, "[les]\nkm_opt = 1\n[les_batch]\nmembers = 2\n")
    assert lb.main(["run", str(path), "--out", str(tmp_path / "out")]) == 2
    assert "les-batch refused" in capsys.readouterr().err


def test_member_config_keeps_les_closure():
    shape = lb.LesShape(nx=32, nz=40, minutes=0.6, km_opt=3, lateral="specified", physics="thompson")
    cfg = lb.member_config(shape, lb.LesMember(0, heat_flux=0.1))
    assert (cfg.km_opt, cfg.diff_opt, cfg.bl_pbl_physics, cfg.mp_physics) == (3, 2, 0, 8)
    assert cfg.specified and cfg.tke_heat_flux == 0.1


def test_start_gate_opens_when_every_member_arrives():
    gate = lb.StartGate(3)
    released = []

    def member():
        gate.arrive()
        gate.wait()
        released.append(1)

    threads = [threading.Thread(target=member) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=0.2)
    assert not released  # the third member (a failed build also arrives) has not arrived
    gate.arrive()
    for thread in threads:
        thread.join(timeout=5)
    assert len(released) == 2 and gate.opened_at is not None


def test_compare_names_the_differing_array(tmp_path):
    for name, value in (("a", 1.0), ("b", 1.0), ("c", 2.0)):
        member = tmp_path / name / "member0000"
        member.mkdir(parents=True)
        np.savez(member / "gpuwmrst_final.npz", u=np.full(3, value, np.float32), w=np.zeros(2, np.float32))
    assert lb.compare_member_dirs(tmp_path / "a" / "member0000", tmp_path / "b" / "member0000")["identical"]
    row = lb.compare_member_dirs(tmp_path / "a" / "member0000", tmp_path / "c" / "member0000")
    assert not row["identical"] and row["files"]["gpuwmrst_final.npz"]["differing"] == ["u"]


def _card():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
@pytest.mark.parametrize("scheduler", lb.SCHEDULERS)
def test_batch_members_match_alone_and_a_dead_member_is_written_off_alone(tmp_path, scheduler):
    """Three members in one process: member 2 is poisoned at step 8 and written
    off; members 0 and 1 complete and equal their runs alone, word for word."""
    path = _plan(tmp_path, """
[les]
nx = 24
nz = 24
minutes = 0.12
physics = "thompson"
history_interval_s = 3.6
warm_steps = 2
check_interval_steps = 4
[[member]]
seed = 1
[[member]]
seed = 2
heat_flux = 0.1
[[member]]
seed = 3
""")
    plan = lb.load_plan(path)
    manifest = lb.run_batch(plan, tmp_path / "batch", fail_member=2, fail_at_step=8, log=lambda _: None,
                            scheduler=scheduler)
    assert manifest["scheduler"] == scheduler
    status = {m["member_id"]: m["status"] for m in manifest["members"]}
    assert status == {0: "completed", 1: "completed", 2: "written_off"}
    for member_id in (0, 1):
        lb.run_alone(plan, member_id, tmp_path / "alone", log=lambda _: None)
        name = f"member{member_id:04d}"
        row = lb.compare_member_dirs(tmp_path / "batch" / name, tmp_path / "alone" / name)
        assert row["identical"], row


@requires_gpu
def test_first_frame_carries_start_surface_and_radiation(tmp_path):
    """A full-physics member's first frame: T2, TH2, Q2 and PSFC diagnosed from the
    start state, OLR from the first radiation call (equal to the next frame's, the
    call being held until the next one), every other variable the start state's
    words, and the same file from the batch and from the member alone."""
    import netCDF4
    path = _plan(tmp_path, """
[les]
nx = 24
nz = 40
minutes = 0.1
physics = "full"
radt_minutes = 1.0
history_interval_s = 3.0
warm_steps = 2
check_interval_steps = 5
[[member]]
seed = 1
start = 2026-12-04T18:00:00
""")
    plan = lb.load_plan(path)
    manifest = lb.run_batch(plan, tmp_path / "batch", log=lambda _: None)
    assert manifest["members"][0]["status"] == "completed"
    lb.run_alone(plan, 0, tmp_path / "alone", log=lambda _: None)
    member = tmp_path / "batch" / "member0000"
    frames = sorted(member.glob("wrfout_d01_*"))
    assert len(frames) == 3

    def read(path):
        with netCDF4.Dataset(path) as ds:
            ds.set_auto_maskandscale(False)
            return {name: np.array(ds.variables[name][...]) for name in ds.variables}

    first, second = read(frames[0]), read(frames[1])
    for name, low, high in (("T2", 250.0, 350.0), ("TH2", 250.0, 350.0), ("Q2", 1e-4, 0.05),
                            ("OLR", 100.0, 450.0), ("PSFC", 9.0e4, 1.1e5)):
        values = first[name]
        assert np.isfinite(values).all() and low < float(values.min()) <= float(values.max()) < high, (name, values)
    assert np.array_equal(first["OLR"], second["OLR"])     # the first call's flux, held to the next frame
    assert np.array_equal(first["Q2"][0], first["QVAPOR"][0, 0])   # the lowest level's vapour
    # Every other variable is the start state's own words.
    cfg, state = lb.build_member(plan.shape, plan.members[0])
    # TH2 is WRF's three-level extrapolation of theta to the ground.
    theta = first["T"][0, :3].astype(np.float64) + 300.0
    ground = float(state.cf1) * theta[0] + float(state.cf2) * theta[1] + float(state.cf3) * theta[2]
    assert float(np.abs(first["TH2"][0] - ground).max()) < 2e-3
    start = lb._history_frame(state)
    changed = {"T2", "TH2", "Q2", "PSFC", "OLR"}
    for name, words in start.items():
        if name not in changed:
            assert np.array_equal(np.asarray(words).reshape(first[name].shape), first[name]), name
    row = lb.compare_member_dirs(member, tmp_path / "alone" / "member0000")
    assert row["identical"], row


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
def test_a_plan_larger_than_any_card_is_refused_before_it_is_built(tmp_path, capsys):
    """Priced on the real card: before, 500 members were all started and ran out of memory."""
    path = _plan(tmp_path, "[les]\nminutes = 0.6\n[les_batch]\nmembers = 500\n")
    out = tmp_path / "out"
    assert lb.main(["run", str(path), "--out", str(out)]) == 2
    assert "500 members of 117 x 117 x 118" in capsys.readouterr().err
    assert not out.exists()


#: Two full-physics members small enough for any card, with two radiation calls each.
_TWO_FULL_MEMBERS = """
[les]
nx = 64
nz = 60
dx = 120.0
ztop = 4000.0
dt = 0.6
minutes = 0.2
km_opt = 2
lateral = "periodic"
physics = "full"
radt_minutes = 0.05
history_interval_s = 6.0
warm_steps = 2
check_interval_steps = 10
write_history = true
write_restart = false
[les_batch]
members = 2
"""


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
@pytest.mark.parametrize("scheduler", lb.SCHEDULERS)
def test_a_member_holds_no_more_than_the_pool_share_its_price_counts(tmp_path, monkeypatch, scheduler):
    """Members side by side fit the room their price asks, whenever their calls
    fall, only if no member holds more than its share. A member alone also
    holds the shared tables, which the batch's room counts once.

    Before, a member ran radiation without the chunk workspace its price
    counts: every call allocated its own optical depths for the whole domain,
    the pool split them for small arrays once freed, and the next call
    allocated another. One member held 1,853 MiB at its second radiation call
    against a share of 1,331 MiB, and two completed in the room their price
    asks only when one's call ended before the other's began.
    """
    import threading
    import cupy as cp
    from cupy.cuda import memory

    plan = lb.load_plan(_plan(tmp_path, _TWO_FULL_MEMBERS))
    price = lb.admit_members(plan.shape, plan.members)
    pool_share = price["member_bytes"] - lb.MEMBER_OUTSIDE_POOL_BYTES["full"]
    tables = 384 * 2**20
    lock, held = threading.Lock(), {"now": 0, "peak": 0}

    class Counted(memory.BaseMemory):
        def __init__(self, size):
            self.size, self.device_id, self.ptr = size, cp.cuda.get_device_id(), 0
            self.ptr = cp.cuda.runtime.malloc(size)
            with lock:
                held["now"] += size
                held["peak"] = max(held["peak"], held["now"])

        def __del__(self):
            if self.ptr:
                cp.cuda.runtime.free(self.ptr)
                self.ptr = 0
                with lock:
                    held["now"] -= self.size

    pool = cp.cuda.MemoryPool
    monkeypatch.setattr(cp.cuda, "MemoryPool",
                        lambda *a, **k: pool(lambda size: memory.MemoryPointer(Counted(size), 0)))
    summary = lb.run_batch(plan, tmp_path / "out", member_ids=[0], log=lambda _text: None,
                           scheduler=scheduler)["summary"]
    assert summary["completed"] == 1, summary
    assert held["peak"] <= pool_share + tables, (round(held["peak"] / 2**20, 1),
                                                 round((pool_share + tables) / 2**20, 1))


@pytest.mark.skipif(not _card(), reason="needs a CUDA card")
@pytest.mark.parametrize("scheduler", lb.SCHEDULERS)
def test_members_complete_in_the_memory_their_price_asks(tmp_path, monkeypatch, scheduler):
    """The count a refusal names has to run in the room it was counted for.

    Both members' pools draw on one budget of two priced pools and the shared
    tables. Before, the pools kept their freed blocks from one another: one
    member found no room for its radiation and was written off. Later, the
    members ran radiation without the workspace their price counts and bound
    the budget every run, and whether both completed turned on whether their
    radiation calls overlapped (a loaded host's GPU lane wrote one off). They
    now hold no more than their price, so the budget is checked to be tight
    instead: three quarters of it are used at the least (the threads
    scheduler fills 96 %, lockstep, whose calls never overlap, 83 %), and a
    member holding more than its price is refused.
    """
    import threading
    import cupy as cp
    from cupy.cuda import memory

    plan = lb.load_plan(_plan(tmp_path, _TWO_FULL_MEMBERS))
    price = lb.admit_members(plan.shape, plan.members)
    pool_share = price["member_bytes"] - lb.MEMBER_OUTSIDE_POOL_BYTES["full"]
    tables = 384 * 2**20
    budget = 2 * pool_share + tables
    lock, held = threading.Lock(), {"now": 0, "peak": 0, "refused": 0}

    class Budgeted(memory.BaseMemory):
        def __init__(self, size):
            self.size, self.device_id, self.ptr = size, cp.cuda.get_device_id(), 0
            with lock:
                if held["now"] + size > budget:
                    held["refused"] += 1
                    raise cp.cuda.runtime.CUDARuntimeError(2)
                held["now"] += size
                held["peak"] = max(held["peak"], held["now"])
            self.ptr = cp.cuda.runtime.malloc(size)

        def __del__(self):
            if self.ptr:
                cp.cuda.runtime.free(self.ptr)
                self.ptr = 0
                with lock:
                    held["now"] -= self.size

    pool = cp.cuda.MemoryPool
    monkeypatch.setattr(cp.cuda, "MemoryPool",
                        lambda *a, **k: pool(lambda size: memory.MemoryPointer(Budgeted(size), 0)))
    summary = lb.run_batch(plan, tmp_path / "out", log=lambda _text: None, scheduler=scheduler)["summary"]
    assert held["peak"] > 0.75 * budget, ("the budget is loose, so nothing was tested",
                                         round(held["peak"] / 2**20, 1), round(budget / 2**20, 1))
    assert summary["completed"] == 2, (summary, held["refused"])
