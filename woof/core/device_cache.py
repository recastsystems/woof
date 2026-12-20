"""Lazy cache ownership for context-bound handles and stream-owned scratch."""
from collections import OrderedDict
from functools import lru_cache, wraps
from threading import RLock


@lru_cache(maxsize=1)
def _install_prebuilt_images():
    """Core callers use the shipped images even without a forecast supervisor.

    Thompson's large unit still leaves a serial tail after parallel static
    compilation. The source/option/compiler/SM-bound pack avoids that compile
    entirely. Installing at the CUDA handle boundary also covers library
    callers; it starts no process pool and never re-imports their main script.
    """
    import cupy as cp
    # Host parity backends provide CUDA-shaped stand-ins, not a compiler.
    if not hasattr(cp.cuda, "compiler"):
        return
    from woof.kernel_aot import install
    install(cp)


def cuda_cache(*, maxsize=None, stream=False, ready=False):
    """Add the current device, and optionally stream, to a factory's key.

    Factories execute under a lock so first-use callers cannot publish two
    owners. The lock never covers kernel launches by consumers. CuPy is
    imported at use time, allowing CPU-only source and inventory checks.
    Use stream=True for writable scratch. Use ready=True for immutable
    uploaded tables: consumers wait for the upload event without duplicating
    tables or attempting another host upload during graph capture.
    """
    def decorate(factory):
        lock = RLock()
        ages = OrderedDict()
        devices = set()
        bounded_uploads = ready and maxsize is not None and maxsize > 0

        @lru_cache(maxsize=maxsize)
        def cached(owner, args, kwargs):
            value = factory(*args, **dict(kwargs))
            if ready:
                import cupy as cp
                event = cp.cuda.Event(disable_timing=True)
                event.record()
                return value, event, int(cp.cuda.get_current_stream().ptr)
            return value

        @wraps(factory)
        def call(*args, **kwargs):
            import cupy as cp
            _install_prebuilt_images()
            owner = (int(cp.cuda.Device().id),
                     int(cp.cuda.get_current_stream().ptr) if stream else None)
            keywords = tuple(kwargs.items())
            key = (owner, args, keywords)
            with lock:
                if bounded_uploads and key not in ages and len(ages) >= maxsize:
                    oldest = next(iter(ages))
                    # Upload ordering only protects first use. An evicted
                    # table can still be read on any stream of its owner.
                    with cp.cuda.Device(oldest[0][0]):
                        cp.cuda.Device().synchronize()
                value = cached(owner, args, keywords)
                if ready:
                    devices.add(owner[0])
                if bounded_uploads:
                    if key in ages:
                        ages.move_to_end(key)
                    else:
                        if len(ages) >= maxsize:
                            ages.popitem(last=False)
                        ages[key] = None
            if ready:
                value, event, source = value
                current = cp.cuda.get_current_stream()
                if int(current.ptr) != source and not event.done:
                    current.wait_event(event)
            return value

        def clear():
            with lock:
                if ready:
                    import cupy as cp
                    for device in sorted(devices):
                        with cp.cuda.Device(device):
                            cp.cuda.Device().synchronize()
                cached.cache_clear()
                ages.clear()
                devices.clear()

        call.cache_clear = clear
        call.cache_info = cached.cache_info
        # Read by code that rebuilds a factory in another namespace and must cache it the same way (woof hex's
        # same-host rank scope). Breakage it prevents: the scope recognised only functools' cache_parameters, so its
        # rank copies of every cuda_cache factory ran uncached; RRTMGP's McICA jump tables were rebuilt for every
        # radiation chunk (a warm radiation call at 120 km on two ranks of one card took 175-272 ms, 70-72 ms cached).
        call.cuda_cache_parameters = {"maxsize": maxsize, "stream": stream, "ready": ready}
        return call
    return decorate


_READY_LOCK = RLock()

#: Arrays allocated while a stream was capturing a CUDA graph.  A captured
#: kernel keeps the device address it saw; when the Python array is dropped
#: at the end of the capturing call, CuPy's pool hands that address to the
#: next allocation and every replay of the graph writes into it.  The
#: breakage this prevents (Track 6 audit R3, P1-5/P1-6): replays of captured
#: YSU, MYNN and diff6 calls overwrote 1,440/5,184, 1,952/1,952 and 925/925
#: floats of later arrays.  Kept for the life of the process (graphs hold the
#: addresses as long as they live); release_capture_owned() is for teardown
#: once no graph that used them will replay.
_CAPTURE_OWNED: list = []
_CAPTURE_LOCK = RLock()


def retain_if_capturing(array):
    """Return ``array``; when the current stream is capturing a CUDA graph, keep it alive for the process."""
    if not type(array).__module__.startswith("cupy"):
        return array  # host arrays (CPU fallback) are never captured
    import cupy as cp
    stream = cp.cuda.get_current_stream()
    if stream.ptr and stream.is_capturing():
        with _CAPTURE_LOCK:
            _CAPTURE_OWNED.append(array)
    return array


#: One retained array per (kind, device, capturing stream, shape, dtype): every call captured on
#: that stream gets the same array.  A capture of many model steps (the DFI passes capture each
#: pass whole, in their own pool) then holds one work space per shape instead of one per call;
#: before this, a call's scratch went back to the pool at its end and the next captured call took
#: the same block, so retention per call would have grown the capture by one work space a step.
#: Reuse is in stream order, as for the eager per-stream work spaces.
_CAPTURE_SCRATCH: dict = {}


def stream_capturing() -> bool:
    """True while the current CuPy stream is capturing a CUDA graph."""
    try:
        import cupy as cp
    except ImportError:
        return False
    stream = cp.cuda.get_current_stream()
    return bool(stream.ptr) and bool(stream.is_capturing())


def capture_scratch(kind: str, shape, dtype):
    """``(key, kept)`` inside a graph capture, ``(None, None)`` outside one.

    ``kept`` is the array retained for (kind, device, capturing stream, shape, dtype), or None the
    first time; the caller then allocates it where its allocation is recorded and hands it to
    :func:`keep_capture_scratch`."""
    import cupy as cp
    import numpy as np
    stream = cp.cuda.get_current_stream()
    if not (stream.ptr and stream.is_capturing()):
        return None, None
    dims = (int(shape),) if isinstance(shape, (int, np.integer)) else tuple(int(n) for n in shape)
    key = (kind, int(cp.cuda.runtime.getDevice()), int(stream.ptr), dims, np.dtype(dtype).str)
    with _CAPTURE_LOCK:
        return key, _CAPTURE_SCRATCH.get(key)


def keep_capture_scratch(key, array):
    """Retain ``array`` for the process under ``key`` (from :func:`capture_scratch`); returns the kept one."""
    with _CAPTURE_LOCK:
        return _CAPTURE_SCRATCH.setdefault(key, array)


def release_capture_owned() -> int:
    """Drop every array kept by :func:`retain_if_capturing` and :func:`keep_capture_scratch`;
    returns how many."""
    with _CAPTURE_LOCK:
        count = len(_CAPTURE_OWNED) + len(_CAPTURE_SCRATCH)
        _CAPTURE_OWNED.clear()
        _CAPTURE_SCRATCH.clear()
    return count


def cached_ready(cp, cache, key, factory):
    """Publish immutable values only after recording their upload event."""
    current = cp.cuda.get_current_stream()
    with _READY_LOCK:
        held = cache.get(key)
        if held is None:
            value = factory()
            event = cp.cuda.Event(disable_timing=True)
            event.record()
            held = (value, event, int(current.ptr))
            cache[key] = held
    value, event, source = held
    if int(current.ptr) != source and not event.done:
        current.wait_event(event)
    return value
