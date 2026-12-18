"""One failed rank stops every rank of a multi-card run (WOOF-RDA 1.2.8).

THE BREAKAGE: the drivers joined their rank processes one after another. On the 15 km globe at --max-vram-gib 84
(8 x 96 GB cards, 17 Dec 2026) ranks 1, 4 and 6 ran out of card memory in the first adjoint; the other five waited for
them at the next halo exchange, holding their full cards at 0 %, and the driver waited on rank 0 until the run was
ended by hand. These tests run rank processes on the CPU: a rank that fails, and ranks that wait in ways no host-side
check reaches (sleeping, ignoring SIGTERM), in a ShmComm barrier, or whose driver is killed.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from woof_rda import ranks as R

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="rank processes are Linux-only")

#: Stop times used here; the bound below is what a run may take from the first failure to every rank gone.
GRACE_S, KILL_S = 2.0, 2.0
BOUND_S = GRACE_S + KILL_S + 15.0


def _waiting_rank(rank, report_dir, fail_rank, deaf_rank):
    R.die_with_parent()
    if rank == fail_rank:
        time.sleep(0.5)
        try:
            raise MemoryError(f"injected failure on rank {rank}")
        except MemoryError:
            R.report_rank_failure(report_dir, rank)
            raise
    if rank == deaf_rank:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # a rank that SIGTERM does not end
    time.sleep(3600)   # as a stream on the card waiting for a flag the failed rank will never write


def _ok_rank(rank):
    R.die_with_parent()
    time.sleep(0.2 * rank)


def test_one_failed_rank_stops_every_rank(tmp_path):
    ctx = mp.get_context("spawn")
    rd = str(tmp_path / "rank-failures")
    procs = [ctx.Process(target=_waiting_rank, args=(r, rd, 2, 3)) for r in range(4)]
    aborts = []
    t0 = time.monotonic()
    with pytest.raises(R.RankFailure) as got:
        R.run_ranks(procs, report_dir=rd, abort=lambda: aborts.append(time.monotonic()), label="test run",
                    grace_s=GRACE_S, kill_after_s=KILL_S)
    took = time.monotonic() - t0
    err = got.value
    assert took < BOUND_S, f"the run took {took:.1f} s to stop"
    assert all(not p.is_alive() for p in procs)
    assert [p.exitcode for p in procs] == [-signal.SIGTERM, -signal.SIGTERM, 1, -signal.SIGKILL]
    assert err.first_rank == 2
    assert sorted(err.stopped) == [0, 1, 3]
    assert len(aborts) == 1 and aborts[0] - t0 < BOUND_S
    text = str(err)
    assert "test run: rank 2 failed first: MemoryError: injected failure on rank 2" in text
    assert "test_rank_stop.py" in text and "ranks 0, 1, 3 were still running and were ended by the driver" in text


def test_a_killed_rank_stops_the_run(tmp_path):
    ctx = mp.get_context("spawn")
    rd = str(tmp_path / "rank-failures")
    procs = [ctx.Process(target=_waiting_rank, args=(r, rd, -1, -1)) for r in range(3)]
    import threading

    def _kill_rank_1():
        for _ in range(200):
            if procs[1].pid:
                break
            time.sleep(0.05)
        time.sleep(1.0)
        os.kill(procs[1].pid, signal.SIGKILL)   # as the kernel's out-of-memory killer would

    threading.Thread(target=_kill_rank_1, daemon=True).start()
    t0 = time.monotonic()
    with pytest.raises(R.RankFailure) as got:
        R.run_ranks(procs, report_dir=rd, grace_s=GRACE_S, kill_after_s=KILL_S)
    assert time.monotonic() - t0 < BOUND_S
    assert got.value.first_rank == 1
    assert "rank 1 failed first: ended by SIGKILL" in str(got.value)
    assert "ranks 0, 2 were still running and were ended by the driver" in str(got.value)
    assert sorted(got.value.stopped) == [0, 2]
    assert all(not p.is_alive() for p in procs)


def test_ranks_that_finish_are_not_stopped(tmp_path):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_ok_rank, args=(r,)) for r in range(3)]
    R.run_ranks(procs, report_dir=str(tmp_path / "rank-failures"), grace_s=GRACE_S, kill_after_s=KILL_S)
    assert [p.exitcode for p in procs] == [0, 0, 0]


def _barrier_rank(rank, spec, report_dir, fail_rank):
    R.die_with_parent()
    from woof_rda.engines.fourdvar.distributed_4dvar import ShmComm

    comm = ShmComm(spec, rank, register_cuda_pinned=False, timeout_s=600.0)
    failed = False
    try:
        for _ in range(3):
            comm.barrier()
        if rank == fail_rank:
            raise MemoryError(f"injected failure on rank {rank}")
        while True:
            comm.barrier()   # the peers of the failed rank wait here
    except Exception:
        failed = True
        R.report_rank_failure(report_dir, rank)
        comm.signal_abort()
        raise
    finally:
        comm.close(drain=not failed)


def test_ranks_in_a_shm_barrier_stop_at_the_abort_flag(tmp_path):
    pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar.distributed_4dvar import init_shm_comm_dir

    shm = Path("/dev/shm") / f"woof_rda_test_ranks_{os.getpid()}"
    spec = init_shm_comm_dir(shm, 3, [[], [], []], max_peer_bytes=1 << 20, max_coll_slot_bytes=1 << 16)
    try:
        ctx = mp.get_context("spawn")
        rd = str(tmp_path / "rank-failures")
        procs = [ctx.Process(target=_barrier_rank, args=(r, spec, rd, 1)) for r in range(3)]
        t0 = time.monotonic()
        with pytest.raises(R.RankFailure) as got:
            R.run_ranks(procs, report_dir=rd, grace_s=60.0, kill_after_s=KILL_S)
        took = time.monotonic() - t0
    finally:
        import shutil
        shutil.rmtree(shm, ignore_errors=True)
    # the peers stopped on their own at the flag, well inside the grace, not by the driver's signals
    assert took < 30.0
    assert got.value.first_rank == 1 and got.value.stopped == []
    assert [p.exitcode for p in procs] == [1, 1, 1]
    assert "rank 1 failed first: MemoryError: injected failure on rank 1" in str(got.value)
    assert "ranks 0, 2 stopped at the abort flag" in str(got.value)


def test_the_parent_abort_reaches_a_shm_barrier(tmp_path):
    """The driver raises the flag itself (a rank killed outright never raises it)."""
    pytest.importorskip("cupy")
    from woof_rda.engines.fourdvar.distributed_4dvar import abort_shm_comm_dir, init_shm_comm_dir

    shm = Path("/dev/shm") / f"woof_rda_test_ranks_p{os.getpid()}"
    spec = init_shm_comm_dir(shm, 3, [[], [], []], max_peer_bytes=1 << 20, max_coll_slot_bytes=1 << 16)
    try:
        ctx = mp.get_context("spawn")
        rd = str(tmp_path / "rank-failures")
        procs = [ctx.Process(target=_barrier_rank, args=(r, spec, rd, -1)) for r in range(3)]
        import threading

        def _kill_rank_2():
            for _ in range(200):
                if procs[2].pid:
                    break
                time.sleep(0.05)
            time.sleep(1.5)
            os.kill(procs[2].pid, signal.SIGKILL)

        threading.Thread(target=_kill_rank_2, daemon=True).start()
        with pytest.raises(R.RankFailure) as got:
            R.run_ranks(procs, report_dir=rd, abort=lambda: abort_shm_comm_dir(shm), grace_s=60.0,
                        kill_after_s=KILL_S)
    finally:
        import shutil
        shutil.rmtree(shm, ignore_errors=True)
    assert got.value.first_rank == 2 and got.value.stopped == []
    assert [p.exitcode for p in procs] == [1, 1, -signal.SIGKILL]
    assert "rank 2 failed first: ended by SIGKILL" in str(got.value)
    assert "ranks 0, 1 stopped at the abort flag" in str(got.value)


def _driver(rd, pid_file):
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_waiting_rank, args=(r, rd, -1, -1)) for r in range(2)]
    for p in procs:
        p.start()
    Path(pid_file).write_text(" ".join(str(p.pid) for p in procs))
    for p in procs:
        p.join()


def test_ranks_die_with_their_driver(tmp_path):
    ctx = mp.get_context("spawn")
    pid_file = tmp_path / "pids"
    drv = ctx.Process(target=_driver, args=(str(tmp_path / "rf"), str(pid_file)))
    drv.start()
    for _ in range(400):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        time.sleep(0.05)
    pids = [int(x) for x in pid_file.read_text().split()]
    time.sleep(1.0)   # the ranks have set their parent-death signal
    os.kill(drv.pid, signal.SIGKILL)   # as `timeout -s KILL` or a kill by hand would end the driver
    drv.join(10)
    t_end = time.monotonic() + 10.0
    left = pids
    while left and time.monotonic() < t_end:
        left = [p for p in pids if _alive(p)]
        time.sleep(0.1)
    assert left == [], f"ranks {left} outlived their driver"


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split()[2] != "Z"
    except OSError:
        return False


def test_the_report_names_the_error_by_its_first_line(tmp_path):
    """A refusal explains itself over many lines; the report keeps its type and first line (1.2.8 home check: the
    last line was a hint, "# set WOOF_HEX_RW_MPAS_GEOMETRY to the built binary")."""
    try:
        raise RuntimeError("rw_mpas_geometry not found, so a native-free init has no edge normals.\n"
                           "Looked at: ...\n  # set WOOF_HEX_RW_MPAS_GEOMETRY to the built binary")
    except RuntimeError:
        R.report_rank_failure(str(tmp_path), 5)
    rec = R.read_rank_reports(str(tmp_path))[5]
    assert rec["error"] == "RuntimeError: rw_mpas_geometry not found, so a native-free init has no edge normals."
    assert rec["where"].startswith("test_rank_stop.py:")
