# SPDX-License-Identifier: Apache-2.0
"""Windows answers for the POSIX calls the forecast makes (``woof/hex/__init__`` installs them, on Windows only).

THE BREAKAGE THIS PREVENTS (0.7.13, the reason there was no Windows build): the forecast's Python side is written to
Linux's ``os``: locks through ``fcntl``, a child's peak memory through ``os.wait4``, "is that process alive" as
``os.kill(pid, 0)`` (which on Windows sends Ctrl-C to the console instead), cores through ``os.sched_getaffinity``,
positioned writes, a rename that replaces, a file opened for bytes that Windows opens for text.  Each stand-in here does
with a Windows call what the POSIX one does, so one place serves every caller.  On other systems nothing is imported or
changed.  What has no Windows counterpart (a forked group of card processes, /dev/shm frames, O_DIRECT) stays absent, and
its callers take the routes they take on any host without it."""
from __future__ import annotations

import atexit
import collections
import ctypes
import errno
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

_STILL_ACTIVE, _WAIT_TIMEOUT = 259, 258
_QUERY, _SYNCHRONIZE, _TERMINATE = 0x1000, 0x00100000, 0x0001
#: Where a lock's one byte lies: past any file's end, so the locked file stays readable (Windows locks are mandatory).
_LOCK_AT = 0x7FFFFFFF00000000
#: How long a rename or a delete waits for a reader to let go of the file, in seconds.
SHARING_SECONDS = 3.0


class _Overlapped(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_size_t), ("InternalHigh", ctypes.c_size_t), ("Offset", ctypes.c_uint32),
                ("OffsetHigh", ctypes.c_uint32), ("hEvent", ctypes.c_void_p)]

    @classmethod
    def at(cls, offset: int) -> "_Overlapped":
        return cls(0, 0, offset & 0xFFFFFFFF, offset >> 32, None)


class _Memory(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_uint32), ("PageFaultCount", ctypes.c_uint32)] + [
        (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                             "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                                             "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]


class _HostMemory(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_uint32), ("dwMemoryLoad", ctypes.c_uint32)] + [
        (name, ctypes.c_uint64) for name in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]


class _Process(ctypes.Structure):
    _fields_ = [("dwSize", ctypes.c_uint32), ("cntUsage", ctypes.c_uint32), ("th32ProcessID", ctypes.c_uint32),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", ctypes.c_uint32),
                ("cntThreads", ctypes.c_uint32), ("th32ParentProcessID", ctypes.c_uint32),
                ("pcPriClassBase", ctypes.c_long), ("dwFlags", ctypes.c_uint32), ("szExeFile", ctypes.c_wchar * 260)]


def _kernel32():
    global _K32
    if _K32 is None:
        _K32 = ctypes.WinDLL("kernel32", use_last_error=True)
        for name in ("OpenProcess", "GetCurrentProcess", "GetCurrentThread", "CreateToolhelp32Snapshot", "CreateFileW"):
            getattr(_K32, name).restype = ctypes.c_void_p
        for name in ("CloseHandle", "GetCurrentProcess", "GetCurrentThread"):
            getattr(_K32, name).argtypes = [ctypes.c_void_p][:name == "CloseHandle"]
        handle, pointer, word = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32
        _K32.WaitForSingleObject.argtypes = [handle, word]
        _K32.GetExitCodeProcess.argtypes = [handle, pointer]
        _K32.TerminateProcess.argtypes = [handle, word]
        _K32.GetProcessTimes.argtypes = _K32.GetThreadTimes.argtypes = [handle] + [pointer] * 4
        _K32.K32GetProcessMemoryInfo.argtypes = [handle, pointer, word]
        _K32.GetProcessAffinityMask.argtypes = [handle, pointer, pointer]
        _K32.SetProcessAffinityMask.argtypes = [handle, ctypes.c_size_t]
        _K32.SetPriorityClass.argtypes = [handle, word]
        _K32.CreateFileW.argtypes = [ctypes.c_wchar_p, word, word, pointer, word, word, handle]
        _K32.LockFileEx.argtypes = [handle, word, word, word, word, pointer]
        _K32.UnlockFileEx.argtypes = [handle, word, word, word, pointer]
        _K32.ReadFile.argtypes = _K32.WriteFile.argtypes = [handle, pointer, word, pointer, pointer]
        _K32.Process32FirstW.argtypes = _K32.Process32NextW.argtypes = [handle, pointer]
    return _K32


_K32 = None


def _failed(what: str = ""):
    raise ctypes.WinError(ctypes.get_last_error(), what)


# --- processes ---------------------------------------------------------------------------------------------------------
def _open_process(pid: int, access: int):
    handle = _kernel32().OpenProcess(access, False, int(pid))
    if not handle:
        if ctypes.get_last_error() == 5:
            raise PermissionError(errno.EPERM, "that process belongs to another user", str(pid))
        raise ProcessLookupError(errno.ESRCH, "no such process", str(pid))
    return handle


def _alive(pid: int) -> None:
    """Return when ``pid`` runs; raise ProcessLookupError when it does not (``os.kill(pid, 0)``)."""
    handle = _open_process(pid, _QUERY)
    try:
        code = ctypes.c_uint32()
        if _kernel32().GetExitCodeProcess(handle, ctypes.byref(code)) and code.value != _STILL_ACTIVE:
            raise ProcessLookupError(errno.ESRCH, "no such process", str(pid))
    finally:
        _kernel32().CloseHandle(handle)


def kill(pid: int, number: int) -> None:
    """``os.kill``: 0 asks whether the process runs, Ctrl-C and Ctrl-Break are sent, anything else ends it."""
    if isinstance(number, signal.Signals) and number in (signal.CTRL_C_EVENT, signal.CTRL_BREAK_EVENT):
        return _os_kill(pid, number)
    if number == 0:
        return _alive(pid)
    if pid == os.getpid() and number != 9 and signal.getsignal(number) not in (signal.SIG_DFL, None):
        return signal.raise_signal(number)          # this process's own handler, as a signal to oneself runs it
    handle = _open_process(pid, _TERMINATE)
    try:
        if not _kernel32().TerminateProcess(handle, int(number)):
            _failed(f"process {pid}")
    finally:
        _kernel32().CloseHandle(handle)


def processes() -> dict[int, int]:
    """pid -> parent pid of every process."""
    k32 = _kernel32()
    snapshot, row, found = k32.CreateToolhelp32Snapshot(2, 0), _Process(), {}
    row.dwSize = ctypes.sizeof(row)
    try:
        more = k32.Process32FirstW(snapshot, ctypes.byref(row))
        while more:
            found[row.th32ProcessID] = row.th32ParentProcessID
            more = k32.Process32NextW(snapshot, ctypes.byref(row))
    finally:
        k32.CloseHandle(snapshot)
    return found


def killpg(pid: int, number: int) -> None:
    """``os.killpg`` of a child started in a session of its own: the child and everything below it."""
    if number == 0:
        return _alive(pid)
    for one in [int(pid), *_below(pid)]:
        try:
            kill(one, number)
        except (ProcessLookupError, PermissionError):
            if one == pid:
                raise


def _usage(handle, times="GetProcessTimes"):
    k32, clock = _kernel32(), [ctypes.c_uint64() for _ in range(4)]
    getattr(k32, times)(handle, *map(ctypes.byref, clock))
    memory = _Memory(cb=ctypes.sizeof(_Memory))
    if times == "GetProcessTimes":
        k32.K32GetProcessMemoryInfo(handle, ctypes.byref(memory), memory.cb)
    return types.SimpleNamespace(ru_utime=clock[3].value * 1e-7, ru_stime=clock[2].value * 1e-7,
                                 ru_maxrss=memory.PeakWorkingSetSize >> 10, ru_minflt=memory.PageFaultCount, ru_majflt=0,
                                 ru_inblock=0, ru_oublock=0, ru_nvcsw=0, ru_nivcsw=0)


def _wait(handle, options: int, seen=lambda: None) -> bool:
    seen()
    slice_ms = 10                                   # short at first: a starter's child appears in its first moments
    while _kernel32().WaitForSingleObject(handle, 0 if options & os.WNOHANG else slice_ms) == _WAIT_TIMEOUT:
        if options & os.WNOHANG:                    # in slices, so Ctrl-C is seen
            return False
        seen()
        slice_ms = min(200, slice_ms * 2)
    return True


def _below(pid: int) -> list[int]:
    """The processes under ``pid``.  A virtual environment's python.exe is a small starter with Python under it."""
    parents, found = processes(), [int(pid)]
    for one in found:
        found += [child for child, parent in parents.items() if parent == one and child not in found]
    return found[1:]


def wait4(pid: int, options: int = 0):
    """``os.wait4`` for a child this process holds a Popen of: (pid, wait status, its usage)."""
    handle, held = _open_process(pid, _QUERY | _SYNCHRONIZE), {}

    def look() -> None:                             # a held handle keeps an ended process's times and peak readable
        for child in _below(pid):
            if child not in held:
                try:
                    held[child] = _open_process(child, _QUERY)
                except OSError:
                    continue
    try:
        if not _wait(handle, options, look):
            return 0, 0, _usage(handle)
        look()
        below = {child: _usage(opened) for child, opened in held.items()}
        code, usage = ctypes.c_uint32(), _usage(handle)
        usage.ru_utime += sum(one.ru_utime for one in below.values())
        usage.ru_stime += sum(one.ru_stime for one in below.values())
        usage.ru_maxrss = max([usage.ru_maxrss, *(one.ru_maxrss for one in below.values())])
        _kernel32().GetExitCodeProcess(handle, ctypes.byref(code))
        for name in ("ru_utime", "ru_stime"):
            setattr(_CHILDREN, name, getattr(_CHILDREN, name) + getattr(usage, name))
        _CHILDREN.ru_maxrss = max(_CHILDREN.ru_maxrss, usage.ru_maxrss)
        return pid, code.value << 8, usage          # what os.waitstatus_to_exitcode reads on Windows
    finally:
        for opened in [handle, *held.values()]:
            _kernel32().CloseHandle(opened)


def waitid(kind: int, pid: int, options: int):
    """``os.waitid(P_PID, pid, WEXITED | WNOWAIT)``: wait for the end and leave the child to be collected."""
    handle = _open_process(pid, _QUERY | _SYNCHRONIZE)
    try:
        return types.SimpleNamespace(si_pid=pid) if _wait(handle, options) else None
    finally:
        _kernel32().CloseHandle(handle)


_CHILDREN = types.SimpleNamespace(ru_utime=0.0, ru_stime=0.0, ru_maxrss=0, ru_minflt=0, ru_majflt=0, ru_inblock=0,
                                  ru_oublock=0, ru_nvcsw=0, ru_nivcsw=0)


def getrusage(who: int = 0):
    if who == -1:
        return types.SimpleNamespace(**vars(_CHILDREN))
    k32 = _kernel32()
    if who == 1:
        return _usage(k32.GetCurrentThread(), "GetThreadTimes")
    return _usage(k32.GetCurrentProcess())


def nice(step: int) -> int:
    """Below-normal priority for a positive step; the priority class is what Windows has for niceness."""
    if step > 0:
        _kernel32().SetPriorityClass(_kernel32().GetCurrentProcess(), 0x4000 if step < 15 else 0x40)
    return max(0, step)


_Uname = collections.namedtuple("_Uname", "sysname nodename release version machine")


# --- cores and memory --------------------------------------------------------------------------------------------------
def sched_getaffinity(pid: int = 0) -> set[int]:
    k32, mine, system = _kernel32(), ctypes.c_size_t(), ctypes.c_size_t()
    if pid or not k32.GetProcessAffinityMask(k32.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(system)) \
            or not mine.value:                      # 0: the process spans more than one group of 64 processors
        return set(range(os.cpu_count() or 1))
    return {cpu for cpu in range(64) if mine.value >> cpu & 1}


def sched_setaffinity(pid: int, cpus) -> None:
    if not pid and max(cpus) < 64:
        k32 = _kernel32()
        k32.SetProcessAffinityMask(k32.GetCurrentProcess(), sum(1 << int(cpu) for cpu in set(cpus)))


def host_memory() -> tuple[int, int]:
    """(total, available) physical memory of the computer in bytes."""
    status = _HostMemory(dwLength=ctypes.sizeof(_HostMemory))
    if not _kernel32().GlobalMemoryStatusEx(ctypes.byref(status)):
        _failed("GlobalMemoryStatusEx")
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def sysconf(name: str) -> int:
    fixed = {"SC_CLK_TCK": 100, "SC_PAGE_SIZE": 4096, "SC_PAGESIZE": 4096}
    if name in fixed:
        return fixed[name]
    if name in ("SC_PHYS_PAGES", "SC_AVPHYS_PAGES"):
        return host_memory()[name == "SC_AVPHYS_PAGES"] // 4096
    if name in ("SC_NPROCESSORS_ONLN", "SC_NPROCESSORS_CONF"):
        return os.cpu_count() or 1
    raise ValueError(f"unrecognized configuration name {name}")


# --- files -------------------------------------------------------------------------------------------------------------
def _handle(file) -> int:
    import msvcrt
    return msvcrt.get_osfhandle(file if isinstance(file, int) else file.fileno())


def flock(file, operation: int) -> None:
    """``fcntl.flock`` on one byte past the end of the file; the lock goes when the file is closed or its process ends."""
    k32, handle, at = _kernel32(), _handle(file), _Overlapped.at(_LOCK_AT)
    k32.UnlockFileEx(handle, 0, 1, 0, ctypes.byref(at))     # a held lock is exchanged, as flock's is
    if operation & 8:
        return
    pause = 0.005
    while not k32.LockFileEx(handle, 1 | (2 if operation & 2 else 0), 0, 1, 0, ctypes.byref(at)):
        if ctypes.get_last_error() not in (33, 997):
            _failed("LockFileEx")
        if operation & 4:
            raise BlockingIOError(errno.EAGAIN, "the file is locked by another process")
        time.sleep(pause)
        pause = min(0.1, pause * 2)


def _positioned(call: str, fd: int, view, offset: int) -> int:
    import numpy as np
    data = np.frombuffer(view, dtype=np.uint8)
    if not data.size:
        return 0
    moved, at = ctypes.c_uint32(), _Overlapped.at(int(offset))
    if not getattr(_kernel32(), call)(_handle(fd), data.ctypes.data, min(data.size, 1 << 30), ctypes.byref(moved),
                                      ctypes.byref(at)) and ctypes.get_last_error() != 38:   # 38: the end of the file
        _failed(call)
    return moved.value


def pwrite(fd: int, data, offset: int) -> int:
    return _positioned("WriteFile", fd, data, offset)


def pread(fd: int, count: int, offset: int) -> bytes:
    buffer = bytearray(count)
    return bytes(buffer[:_positioned("ReadFile", fd, buffer, offset)])


def preadv(fd: int, buffers, offset: int, flags: int = 0) -> int:
    done = 0
    for buffer in buffers:
        got = _positioned("ReadFile", fd, buffer, offset + done)
        done += got
        if got < memoryview(buffer).nbytes:
            break
    return done


def open_(path, flags, mode=0o777, *, dir_fd=None):
    """``os.open`` for bytes: Windows opens a descriptor for text, and a written newline becomes two bytes.  A folder
    opens too (for the ``fsync`` that follows a rename), which Windows' own ``os.open`` refuses."""
    if not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT) and os.path.isdir(path):
        import msvcrt
        handle = _kernel32().CreateFileW(os.fspath(path), 0x80000000, 7, None, 3, 0x02000000, None)
        if handle in (None, ctypes.c_void_p(-1).value):
            _failed(os.fspath(path))
        return msvcrt.open_osfhandle(handle, os.O_RDONLY)
    return _os_open(path, flags if flags & os.O_TEXT else flags | os.O_BINARY, mode)


def fsync(fd: int) -> None:
    try:
        _os_fsync(fd)
    except OSError as error:                        # a descriptor opened for reading only has nothing to write out
        if error.errno not in (errno.EBADF, errno.EACCES):
            raise


def _patiently(call):
    """``call`` again while a reader still holds the file: POSIX renames and deletes an open file, Windows waits."""
    def run(*args, **named):
        end = time.monotonic() + SHARING_SECONDS
        while True:
            try:
                return call(*args, **named)
            except PermissionError as error:
                if getattr(error, "winerror", None) not in (5, 32) or time.monotonic() > end \
                        or getattr(_SWEEP, "on", False) or os.path.isdir(args[-1]):
                    raise
                time.sleep(0.02)
    run.__doc__ = call.__doc__
    return run


_SWEEP, _LATER, _LATER_LOCK = threading.local(), {}, threading.Lock()


def _sweep(path) -> bool:
    """Delete ``path`` and what is under it as far as Windows lets go of it; True when nothing is left."""
    def again(call, name, error):
        try:
            os.chmod(name, 0o700)                   # a file marked read-only
            call(name)
        except OSError:
            pass
    _SWEEP.on = True
    try:
        _rmtree(path, onexc=again)
    except OSError:
        pass
    finally:
        _SWEEP.on = False
    return not os.path.lexists(path)


def _sweep_later() -> None:
    pause = 0.1
    while True:
        time.sleep(pause)
        pause = min(2.0, pause * 1.5)
        with _LATER_LOCK:
            for path in [path for path in _LATER if _sweep(path)]:
                del _LATER[path]
            if not _LATER:
                return


def rmtree(path, ignore_errors=False, onerror=None, *, onexc=None, dir_fd=None) -> None:
    """``shutil.rmtree`` of a folder whose files are still mapped or read somewhere (a frame handed to its writer).

    POSIX takes the names away at once and the bytes when the last reader ends.  Windows refuses while a reader has the
    file, so what is refused is deleted in the background as soon as it is let go, and once more when Python ends."""
    if not os.path.lexists(path):
        return _rmtree(path, ignore_errors, onerror, onexc=onexc)     # the caller's own rule for a missing folder
    if _sweep(path):
        return
    with _LATER_LOCK:
        started = bool(_LATER)
        _LATER[os.path.abspath(path)] = None
    if not started:
        threading.Thread(target=_sweep_later, name="hex-late-delete", daemon=True).start()


def symlink(target, link, target_is_directory: bool = False, *, dir_fd=None) -> None:
    """``os.symlink``; without the privilege Windows asks for, a hard link, a junction for a folder, or a copy."""
    try:
        return _os_symlink(target, link, target_is_directory)
    except OSError as error:
        if getattr(error, "winerror", None) != 1314:
            raise
    source = Path(os.path.abspath(Path(link).parent / os.fspath(target)))
    if source.is_dir():
        import _winapi
        return _winapi.CreateJunction(str(source), str(os.path.abspath(link)))
    try:
        os.link(source, link)
    except OSError:                                 # another volume
        shutil.copy2(source, link)


def statvfs(path):
    usage = shutil.disk_usage(path)
    return types.SimpleNamespace(f_bsize=4096, f_frsize=4096, f_blocks=usage.total // 4096, f_bfree=usage.free // 4096,
                                 f_bavail=usage.free // 4096, f_files=0, f_ffree=1 << 40, f_favail=1 << 40, f_namemax=255)


def _own_session(start):
    """``subprocess.Popen`` with ``start_new_session``: the child is a group of its own, so Ctrl-C passes it by."""
    def begin(self, *args, **named):
        if named.get("start_new_session"):
            named["creationflags"] = named.get("creationflags", 0) | subprocess.CREATE_NEW_PROCESS_GROUP
        return start(self, *args, **named)
    return begin


# --- installing --------------------------------------------------------------------------------------------------------
def install() -> None:
    """Give ``os``, ``signal`` and the module list the names above, where this Python has none or has a narrower one."""
    global _os_open, _os_kill, _os_fsync, _os_symlink, _rmtree
    if sys.platform != "win32" or getattr(os, "_hexcore_windows_host", False):
        return
    os._hexcore_windows_host = True
    _os_open, _os_kill, _os_fsync, _os_symlink = os.open, os.kill, os.fsync, os.symlink
    os.open, os.kill, os.fsync, os.symlink = open_, kill, fsync, symlink
    os.replace, os.unlink, os.remove = map(_patiently, (os.replace, os.unlink, os.remove))
    os.rename = os.replace                          # POSIX rename replaces
    _rmtree, shutil.rmtree = shutil.rmtree, rmtree
    atexit.register(lambda: [_sweep(path) for path in list(_LATER)])
    subprocess.Popen.__init__ = _own_session(subprocess.Popen.__init__)
    absent = dict(killpg=killpg, wait4=wait4, waitid=waitid, nice=nice, sched_getaffinity=sched_getaffinity,
                  sched_setaffinity=sched_setaffinity, sysconf=sysconf, pwrite=pwrite, pread=pread, preadv=preadv,
                  statvfs=statvfs, posix_fadvise=lambda *_: None,
                  getuid=lambda: 0, geteuid=lambda: 0, getpgid=lambda pid: pid or os.getpid(),
                  getloadavg=lambda: (0.0, 0.0, 0.0), fchmod=lambda fd, mode: None,
                  uname=lambda: _Uname("Windows", os.environ.get("COMPUTERNAME", ""), "", "", "AMD64"),
                  WNOHANG=1, WEXITED=4, WNOWAIT=0x01000000, P_PID=1, O_CLOEXEC=os.O_NOINHERIT, O_DIRECTORY=0,
                  POSIX_FADV_NORMAL=0, POSIX_FADV_SEQUENTIAL=2, POSIX_FADV_WILLNEED=3, POSIX_FADV_DONTNEED=4)
    for name, value in absent.items():
        if not hasattr(os, name):
            setattr(os, name, value)
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = 9
    fcntl = types.ModuleType("fcntl", "fcntl.flock on Windows (woof.hex.windows_host)")
    fcntl.flock, fcntl.lockf = flock, flock
    fcntl.LOCK_SH, fcntl.LOCK_EX, fcntl.LOCK_NB, fcntl.LOCK_UN = 1, 2, 4, 8
    resource = types.ModuleType("resource", "resource.getrusage on Windows (woof.hex.windows_host)")
    resource.getrusage, resource.getpagesize = getrusage, lambda: 4096
    resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN, resource.RUSAGE_THREAD, resource.RLIM_INFINITY = 0, -1, 1, -1
    resource.RLIMIT_AS, resource.RLIMIT_NOFILE, resource.RLIMIT_MEMLOCK, resource.RLIMIT_CORE = 9, 7, 8, 4
    resource.getrlimit, resource.setrlimit = lambda _: (-1, -1), lambda *_: None
    sys.modules.setdefault("fcntl", fcntl)
    sys.modules.setdefault("resource", resource)
    os.environ.setdefault("PYTHONUTF8", "1")        # every child reads and writes UTF-8 text, as on Linux


def utf8_entry(argv: list[str]) -> int | None:
    """The command again in Python's UTF-8 mode, which only a start can turn on; ``None`` when this one has it.

    THE BREAKAGE THIS PREVENTS: without it Windows reads and writes text files in the computer's code page, and the
    first degree sign of a page, a receipt or a namelist stops a command with a UnicodeDecodeError."""
    if sys.platform != "win32" or sys.flags.utf8_mode:
        return None
    return subprocess.call([sys.executable, "-X", "utf8", "-m", "woof.hex.cli", *argv])
