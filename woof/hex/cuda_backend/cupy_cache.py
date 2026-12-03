"""Where CuPy keeps compiled kernel images on disk.

THE BREAKAGE (hex 0.5.0 sealing pass GPU suite, 2026-11-02, test_hex_aot_gpu): CuPy 14 reads ``CUPY_CACHE_DIR``
once, when ``cupy.cuda.compiler`` is imported, into a module-level ``DiskKernelCacheBackend``. Setting the
variable afterwards (a KernelCache's own ``cache_dir``, the per-architecture cache, the numeric-route probe's
temporary cache) no longer moved the cache: a KernelCache given a fresh directory loaded images another run had
left in the box's shared cache and never compiled. :func:`bind` sets the variable and, once CuPy's compiler is
loaded, points its disk backend at the same directory. A backend a service installed itself is left alone.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
import sys


def _compiler():
    # Before cupy.cuda.compiler is imported the variable alone decides; never import CuPy from here.
    compiler = sys.modules.get("cupy.cuda.compiler")
    return compiler if hasattr(compiler, "_set_kernel_cache_backend") else None


def bind(directory) -> None:
    """Make ``directory`` CuPy's kernel disk cache for this process."""
    directory = str(directory)
    os.environ["CUPY_CACHE_DIR"] = directory
    compiler = _compiler()
    if compiler is None:
        return
    install_nvrtc_compile_flock(compiler)
    from cupy.cuda._compiler_cache import DiskKernelCacheBackend
    backend = getattr(compiler, "_kernel_cache_backend", None)
    if type(backend) is not DiskKernelCacheBackend or getattr(backend, "_cache_dir", None) == directory:
        return
    compiler._set_kernel_cache_backend(DiskKernelCacheBackend(directory))


@contextmanager
def bound(directory):
    """:func:`bind` for the duration of a block, then restore the previous variable and backend."""
    previous = os.environ.get("CUPY_CACHE_DIR")
    compiler = _compiler()
    backend = getattr(compiler, "_kernel_cache_backend", None) if compiler is not None else None
    bind(directory)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUPY_CACHE_DIR", None)
        else:
            os.environ["CUPY_CACHE_DIR"] = previous
        if backend is not None:
            compiler._set_kernel_cache_backend(backend)


#: ``0`` keeps a forecast's kernel images in its own ``--scratch`` (the route through hex 0.6.1).
SHARED_ENV = "WOOF_HEX_SHARED_KERNEL_IMAGES"


def forecast_directory(scratch):
    """The kernel image cache the v8.4.1 forecast driver binds: the box's, unless switched off.

    THE COST THIS REMOVES (hex 0.6.1; fork jacobbieker/woof PR 488): the driver bound CuPy's disk
    cache to the run's own ``--scratch``, and every door run makes a fresh one, so each run compiled
    again whatever the box kernel store (woof.hex.kernel_warm) does not hold and rewrote every direct
    NVRTC image there (the fork measured step 1 of a 1 h 4,565-cell run at 45.7 s with a warm kernel
    root, 3.6 s with this). CuPy's disk key, the direct-image identity and the kernel plan's probe
    are each taken after the final compiler options are applied (numerics mode included), so fast,
    strict and exact images never share an entry. The one thing a shared image keeps from the run
    that compiled it is CuPy's temporary program path, which only an ``assert`` failure message
    prints. ``WOOF_HEX_SHARED_KERNEL_IMAGES=0`` restores the per-run cache, and a box root the run
    cannot create ``cupy`` in falls back to it as well.
    """
    if os.environ.get(SHARED_ENV, "1") == "0":
        return scratch
    from ..kernel_warm import cache_root
    shared = cache_root() / "cupy"
    try:
        shared.mkdir(parents=True, exist_ok=True)
    except OSError:
        # A read-only box root must not stop a forecast that can write its own scratch.
        return scratch
    return shared


# Per-module POSIX flock guard around CuPy's disk-cached NVRTC compilation.
# Prevents CUDA 13.2 multi-rank cold-compile SameHostCompileMismatch where concurrent
# ranks compile identical source/flags into slightly different cubin bytes: rank 0
# compiles once under flock and peer ranks immediately hit the identical disk entry.
_FLOCK_MARK = "_hexcore_nvrtc_flock_wrapped"
_FLOCK_ENV = "WOOF_HEX_NVRTC_FLOCK"
_FLOCK_THREAD_LOCKS_GUARD = None
_FLOCK_THREAD_LOCKS: dict[str, object] = {}
_FLOCK_LOCAL = None


def _held_locks() -> set[str]:
    import threading
    global _FLOCK_LOCAL
    if _FLOCK_LOCAL is None:
        _FLOCK_LOCAL = threading.local()
    held = getattr(_FLOCK_LOCAL, "held_locks", None)
    if held is None:
        held = set()
        _FLOCK_LOCAL.held_locks = held
    return held


def _get_thread_lock(lock_key: str):
    import threading
    global _FLOCK_THREAD_LOCKS_GUARD
    if _FLOCK_THREAD_LOCKS_GUARD is None:
        _FLOCK_THREAD_LOCKS_GUARD = threading.Lock()
    with _FLOCK_THREAD_LOCKS_GUARD:
        lk = _FLOCK_THREAD_LOCKS.get(lock_key)
        if lk is None:
            lk = threading.RLock()
            _FLOCK_THREAD_LOCKS[lock_key] = lk
        return lk


@contextmanager
def _nvrtc_module_flock(cache_dir: str | None, key_parts: tuple):
    """Acquire per-module thread RLock + POSIX fcntl.flock inside ``cache_dir/.nvrtc_locks``.

    Tracks currently-held lock paths in ``threading.local()`` so nested re-entry on the same
    thread (e.g. an outer CuPy compile wrapper calling an inner compile helper for the same
    module) NEVER opens a second file description and self-deadlocks POSIX ``flock()``.
    """
    if os.environ.get(_FLOCK_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        yield
        return
    if not cache_dir:
        yield
        return
    try:
        import fcntl
    except ImportError:
        yield
        return
    import hashlib
    h = hashlib.sha256()
    for part in key_parts:
        if isinstance(part, bytes):
            h.update(part)
        else:
            h.update(repr(part).encode("utf-8", errors="replace"))
        h.update(b"\0")
    digest = h.hexdigest()[:24]
    lock_dir = os.path.join(str(cache_dir), ".nvrtc_locks")
    lock_path = os.path.abspath(os.path.join(lock_dir, f"{digest}.lock"))
    held = _held_locks()
    if lock_path in held:
        # Same thread already holds this lockfile's POSIX flock: skip re-opening/re-locking!
        yield
        return
    tlock = _get_thread_lock(lock_path)
    with tlock:
        if lock_path in held:
            yield
            return
        fd = None
        try:
            os.makedirs(lock_dir, exist_ok=True)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                fd = None
            yield
            return
        held.add(lock_path)
        try:
            yield
        finally:
            held.discard(lock_path)
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(fd)
            except OSError:
                pass


def install_nvrtc_compile_flock(compiler=None) -> bool:
    """Idempotently wrap CuPy's disk-cached module compile entry with a per-module flock."""
    if os.environ.get(_FLOCK_ENV, "1").strip().lower() in {"0", "false", "no", "off"}:
        return False
    if compiler is None:
        compiler = _compiler()
    if compiler is None:
        return False
    installed_any = False
    for attr in ("_compile_with_cache_cuda", "_compile_module_with_cache"):
        orig = getattr(compiler, attr, None)
        if not callable(orig) or getattr(orig, _FLOCK_MARK, False):
            continue

        def _make_wrapper(fn, fn_name):
            def _wrapped(*args, **kwargs):
                cdir = kwargs.get("cache_dir") or os.environ.get("CUPY_CACHE_DIR")
                if not cdir:
                    backend = getattr(compiler, "_kernel_cache_backend", None)
                    cdir = getattr(backend, "_cache_dir", None)
                src = args[0] if args else kwargs.get("source", "")
                opts = args[1] if len(args) > 1 else kwargs.get("options", ())
                arch = args[2] if len(args) > 2 else kwargs.get("arch", "")
                with _nvrtc_module_flock(cdir, (src, tuple(opts) if isinstance(opts, (list, tuple)) else opts, arch)):
                    return fn(*args, **kwargs)
            setattr(_wrapped, _FLOCK_MARK, True)
            _wrapped.__wrapped__ = fn
            return _wrapped

        setattr(compiler, attr, _make_wrapper(orig, attr))
        installed_any = True
    return installed_any
