# SPDX-License-Identifier: Apache-2.0
"""woof.hex.windows_host: the POSIX calls the forecast makes answer on Windows as on Linux, and Linux is left alone.

Without the layer, on Windows: ``import fcntl`` and ``import resource`` fail, ``os.wait4`` and ``os.pwrite`` do not
exist, ``os.kill(pid, 0)`` sends Ctrl-C, ``os.open`` writes a newline as two bytes and ``shutil.rmtree`` of a folder
whose file a reader still holds raises PermissionError."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

import pytest

import woof.hex  # noqa: F401  (installs the layer on Windows)

windows = pytest.mark.skipif(sys.platform != "win32", reason="the Windows layer")


@pytest.mark.skipif(sys.platform == "win32", reason="Linux and macOS keep their own os")
def test_other_systems_keep_their_own_os():
    import fcntl
    import resource

    assert not hasattr(os, "_hexcore_windows_host")
    assert fcntl.__name__ == "fcntl" and "windows_host" not in (fcntl.__doc__ or "")
    assert "windows_host" not in (resource.__doc__ or "")


@windows
def test_locks_exclude_a_second_holder_and_share_a_shared_one(tmp_path):
    import fcntl

    path = tmp_path / "door.lock"
    probe = ("import sys, hexcore, fcntl\n"
             "with open(sys.argv[1], 'a') as s:\n"
             "    try:\n        fcntl.flock(s, int(sys.argv[2]) | fcntl.LOCK_NB)\n"
             "    except BlockingIOError:\n        sys.exit(3)\n")
    with open(path, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        refused = subprocess.run([sys.executable, "-c", probe, str(path), str(fcntl.LOCK_SH)]).returncode
        fcntl.flock(stream, fcntl.LOCK_SH)
        shared = subprocess.run([sys.executable, "-c", probe, str(path), str(fcntl.LOCK_SH)]).returncode
        fcntl.flock(stream, fcntl.LOCK_UN)
    free = subprocess.run([sys.executable, "-c", probe, str(path), str(fcntl.LOCK_EX)]).returncode
    assert (refused, shared, free) == (3, 0, 0)
    assert path.read_text() == ""                   # the locked byte lies past the end: the file stays readable


@windows
def test_wait4_gives_the_exit_code_and_peak_memory_of_a_child():
    child = subprocess.Popen([sys.executable, "-c", "x = bytearray(200 << 20); x[::4096] = b'1' * len(x[::4096]); "
                              "raise SystemExit(3)"])
    pid, status, usage = os.wait4(child.pid, 0)
    assert (pid, os.waitstatus_to_exitcode(status)) == (child.pid, 3)
    assert usage.ru_maxrss > 150 << 10              # kB, as Linux gives it
    child.wait()


@windows
def test_kill_zero_asks_and_does_not_interrupt():
    os.kill(os.getpid(), 0)
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    child.wait()
    with pytest.raises(ProcessLookupError):
        os.kill(child.pid, 0)


@windows
def test_open_writes_bytes_and_positioned_io_works(tmp_path):
    path = tmp_path / "frame.bin"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    os.write(fd, b"1\n2\n")
    os.pwrite(fd, b"xyz\n", 10)
    os.close(fd)
    assert path.read_bytes() == b"1\n2\n" + bytes(6) + b"xyz\n"
    fd = os.open(path, os.O_RDONLY)
    try:
        assert os.pread(fd, 3, 10) == b"xyz"
    finally:
        os.close(fd)


@windows
def test_a_folder_whose_file_is_still_read_is_deleted_once_it_is_let_go(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    (folder / "f.bin").write_bytes(b"x" * 1000)
    reader = open(folder / "f.bin", "rb")
    shutil.rmtree(folder)                           # POSIX takes the name at once; Windows waits for the reader
    reader.close()
    end = time.monotonic() + 10
    while folder.exists() and time.monotonic() < end:
        time.sleep(0.05)
    assert not folder.exists()


@windows
def test_cores_memory_and_text_mode():
    from woof.hex.windows_host import host_memory

    total, available = host_memory()
    assert 0 < available <= total
    assert len(os.sched_getaffinity(0)) >= 1
    assert os.environ.get("PYTHONUTF8") == "1"
