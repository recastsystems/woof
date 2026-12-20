"""One netCDF4/HDF5 session at a time, across the WHOLE process.

THE BUG THIS PINS.  netCDF4 releases the GIL around HDF5 calls and the
shipped HDF5 library is not thread-safe, so two Python threads inside it
at once is a crash rather than a race that merely produces wrong numbers.
``woof.io.wrfout`` had known this since its async writer landed and held
a lock for it -- a lock private to that module, which therefore protected
the writer against itself and against nothing else.

MEASURED: a two-domain run with a relocating 1 km child died with SIGSEGV
or SIGBUS immediately after ``wrfout_d01_..._12_40_00`` was written, in 3
of 8 full runs, always at the 2400 s relocation, leaving nine frames of
fourteen on disk.  ``faulthandler`` on the SIGBUS put the main thread in
``woof/core/rrtmgp.py`` opening ``rfmip-clear-sky-inputs.nc`` for the
RRTMGP state being rebuilt for the moved child, while a
``gpuwm-wrfout-*`` writer thread sat in ``validate_wrfout_file``
reopening the tape it had just published.  It happened on the release
line and on the lane, so it is neither adaptive- nor relocation-specific:
any netCDF4 read that lands beside a publish can do it.
"""

from __future__ import annotations

import ast
import pathlib
import threading

import pytest


# ------------------------------------------------------------ one lock

def test_the_writer_and_the_table_reader_share_one_lock():
    """Two locks is the same as none: each guards a different door."""
    from woof.io import netcdf_serialization, wrfout

    assert wrfout._NETCDF4_IO_LOCK is netcdf_serialization.NETCDF4_IO_LOCK


def test_the_session_actually_serializes():
    """The positive control: it is a lock, not a decorative context."""
    from woof.io.netcdf_serialization import netcdf4_session

    entered = threading.Event()
    second_got_in = threading.Event()

    def other():
        with netcdf4_session():
            second_got_in.set()

    with netcdf4_session():
        thread = threading.Thread(target=other, daemon=True)
        thread.start()
        entered.set()
        assert not second_got_in.wait(0.3), (
            "a second session entered while the first was held")
    thread.join(timeout=5.0)
    assert second_got_in.is_set(), "the second session never ran"
    assert entered.is_set()


def test_a_holder_reaching_a_second_session_keeps_the_lock():
    """Re-entrant by construction, and still one thread at a time.

    The writers that hold the lock around a whole WrfoutWriter (the async
    domain writer, the member-column store, the level tapes) reach the
    writer's own publish check, which takes it too.  With a plain Lock the
    choice was a hang there or a check left unlocked, and the unlocked one
    is the 3.0.15 E4 crash (rc 139).  Nesting must not let another thread in.
    """
    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK, netcdf4_session

    assert isinstance(NETCDF4_IO_LOCK, type(threading.RLock()))
    other_got_in = threading.Event()

    def other():
        with netcdf4_session():
            other_got_in.set()

    with NETCDF4_IO_LOCK:
        with netcdf4_session():  # the writer's publish check inside its caller's hold
            thread = threading.Thread(target=other, daemon=True)
            thread.start()
            assert not other_got_in.wait(0.3), "another thread entered while the lock was held twice"
        assert not other_got_in.wait(0.3), "another thread entered while the lock was still held once"
    thread.join(timeout=5.0)
    assert other_got_in.is_set(), "the other session never ran"


# ------------------------------------ every table read is under the lock

def _dataset_opens(path):
    """(lineno, guarded) for every ``Dataset(...)`` opened in a with."""
    tree = ast.parse(pathlib.Path(path).read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.With, ast.AsyncWith)):
            continue
        names = []
        opens = []
        for item in node.items:
            call = item.context_expr
            if not isinstance(call, ast.Call):
                continue
            func = call.func
            name = (func.id if isinstance(func, ast.Name)
                    else func.attr if isinstance(func, ast.Attribute)
                    else "")
            names.append(name)
            if name == "Dataset":
                opens.append(call.lineno)
        for lineno in opens:
            found.append((lineno, "netcdf4_session" in names))
    return found


def test_every_rrtmgp_table_read_holds_the_session():
    """The reader that was measured crashing, pinned at the source.

    A grep rather than a run because the crash is intermittent -- 3 in 8
    -- so a test that tried to reproduce it would be green most of the
    time for the wrong reason.  What is checkable without luck is that no
    ``Dataset(...)`` in this module is opened outside the session, which
    is the property the crash violated.
    """
    import woof

    # The SOURCE, not the imported module: importing rrtmgp pulls the
    # packaged radiation tables in, and this audit is about what the file
    # says, so it must hold on a box that has no companion data.
    path = pathlib.Path(woof.__file__).parent / "core" / "rrtmgp.py"
    opens = _dataset_opens(path)
    # Since 2.8.8 the RRTMGP tables are read through rw_netcdf (no netCDF4,
    # so no HDF5 session to race), and the module may hold no Dataset open
    # at all; any open that comes back must still hold the session.
    # test_the_audit_catches_an_unguarded_open keeps the audit from passing vacuously.
    unguarded = [lineno for lineno, guarded in opens if not guarded]
    assert unguarded == [], (
        f"woof/core/rrtmgp.py opens netCDF4 outside netcdf4_session() at "
        f"lines {unguarded}; the writer thread can be inside HDF5 at the "
        f"same instant")


def test_the_audit_catches_an_unguarded_open(tmp_path):
    """Test the tester, in the direction that matters."""
    source = tmp_path / "sample.py"
    source.write_text(
        "with Dataset('a.nc', 'r') as nc:\n    pass\n"
        "with netcdf4_session(), Dataset('b.nc', 'r') as nc:\n    pass\n",
        encoding="utf-8")
    opens = _dataset_opens(source)
    assert [guarded for _lineno, guarded in opens] == [False, True]


def test_the_module_local_locks_are_the_process_lock():
    """The renderer's history reads and the Earth-2 member checks had locks
    of their own, which excluded each other and nobody else (3.0.15 E4: rc
    139, the member-column writer in validate_wrfout_file beside another
    netCDF4 session)."""
    from woof import earth2_run, render
    from woof.io.netcdf_serialization import NETCDF4_IO_LOCK

    assert render._NETCDF_LOCK is NETCDF4_IO_LOCK
    assert earth2_run._HDF5_LOCK is NETCDF4_IO_LOCK


@pytest.mark.parametrize("relative", ["ensemble/wrfout_inventory.py", "ensemble/pool.py",
                                      "ensemble/les_batch.py", "io/frame_check.py",
                                      "core/dfi_output.py", "ingest/regular_netcdf.py", "ingest/preflight.py",
                                      "ingest/lake_state.py", "spectral_nudging/surface_inputs.py",
                                      "source_authorities.py", "moving_downscale.py", "downscale.py",
                                      "wrf_direct.py", "ncep_suite/hiresw.py", "earth2_members.py",
                                      "obs/radar_grid.py", "core/chem_rrtmgp_aerosol.py", "setup_targets.py"])
def test_every_ensemble_netcdf4_read_holds_the_session(relative):
    """Readers that run on member, reader or pool threads, or on the main
    thread of a later member's preparation, beside the history writers and
    the member-column store, each of which holds the lock."""
    import woof

    opens = _dataset_opens(pathlib.Path(woof.__file__).parent / relative)
    assert opens, f"woof/{relative} no longer opens a Dataset: drop it from this list"
    assert [lineno for lineno, guarded in opens if not guarded] == [], relative


_RACE = r"""
import sys, threading
from pathlib import Path
import numpy as np
from woof.io.netcdf_serialization import NETCDF4_IO_LOCK
from woof.io.wrfout import WrfoutWriter
from woof.ensemble.wrfout_inventory import wrfout_valid_times

root, rounds, mode = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
failures = []
threading.excepthook = lambda args: failures.append(repr(args.exc_value))
frame = {"T": np.zeros((4, 32, 32), np.float32), "PSFC": np.ones((32, 32), np.float32)}

def tape(path):
    # The ordinary history writer: write one frame, publish it (which reopens it with netCDF4 to check it).
    with WrfoutWriter(path, nx=32, ny=32, nz=4, dx=1000.0, dy=1000.0, global_attrs={},
                      field_schema=frame) as writer:
        writer.write_frame("2026-12-11_00:00:00", frame)

read = root / "read" / "wrfout_d01_2026-12-11_00_00_00"
tape(read)

def member_columns():
    # woof.live_columns.MemberColumns._write: its frame, written and checked under the lock.
    for i in range(rounds):
        with NETCDF4_IO_LOCK:
            tape(root / "columns" / f"wrfout_d01_{i % 3}")

def history():
    # runtime.write_case_output on the run's main thread: the E4 crash's other thread.
    for i in range(rounds):
        tape(root / "history" / f"wrfout_d01_{i % 3}")

def inventory():
    # A member being inventoried on its own thread at the same time.
    for _ in range(3 * rounds):
        assert wrfout_valid_times(read) == ("2026-12-11_00:00:00",)

threads = [threading.Thread(target=member_columns),
           threading.Thread(target=history if mode == "history" else inventory)]
for t in threads: t.start()
for t in threads: t.join()
if failures:
    sys.exit("a thread failed: " + "; ".join(failures))
print("both threads finished")
"""


@pytest.mark.parametrize("mode", ["history", "inventory"])
def test_a_netcdf4_session_beside_the_member_column_writer_does_not_crash(tmp_path, mode):
    """Two threads in HDF5 at once.  ``history``: the ordinary history
    writer's publish check beside the member-column store's, the 3.0.15 E4
    crash (rc 139, no message); before the writer took the lock this race
    died with SIGSEGV or SIGBUS in 5 of 5 runs on a development machine, and so did
    ``inventory`` with the member inventory read unguarded.  Run in a
    child, so a crash fails this test rather than the session."""
    import subprocess
    import sys

    import woof

    pytest.importorskip("netCDF4")
    from woof.io import nc_writer_bridge

    if nc_writer_bridge.unavailable_reason() is not None:
        pytest.skip(nc_writer_bridge.unavailable_reason())
    child = subprocess.run([sys.executable, "-X", "faulthandler", "-c", _RACE, str(tmp_path), "200", mode],
                           capture_output=True, text=True, timeout=600,
                           cwd=pathlib.Path(woof.__file__).resolve().parents[1])
    assert child.returncode == 0, (child.returncode, child.stderr[-3000:])
    assert "both threads finished" in child.stdout


@pytest.mark.parametrize("module", ["woof.io.wrfout"])
def test_the_writer_still_serializes_its_own_session(module):
    """The lock moved modules; it must not have moved out of the writer."""
    import importlib

    mod = importlib.import_module(module)
    text = pathlib.Path(mod.__file__).read_text(encoding="utf-8")
    assert "with _NETCDF4_IO_LOCK:" in text
