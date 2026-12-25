"""Compile the previous run's CUDA modules in the background during host preparation.

THE COST THIS REMOVES, MEASURED (2026-10-05, RTX 5090 and RTX PRO 6000
Blackwell boxes): on a card whose CuPy kernel cache is empty -- every freshly
rented box -- the first forecast step compiled about 200 NVRTC modules one
after another, 114-125 s on conus12km and 140 s on the published 30 km mesh,
while every CPU core but one sat idle.  The same modules had been compiled,
from the same sources with the same options, by the previous run of the
same port.

WHAT THIS DOES.  While a forecast runs, every call into CuPy's compile-and-
cache entry (``cupy.cuda.compiler._compile_with_cache_cuda``) is recorded --
source, options, architecture, backend, name expressions -- into a manifest
in the shared kernel cache, one manifest per
CuPy release, NVRTC version and CuPy cache key.  At the next forecast start
the door replays that manifest on a thread pool through the SAME entry point,
so each module is compiled and written to CuPy's own disk cache exactly as
the forecast would have compiled it, while the main thread is still reading
files and preparing host state.  When the forecast reaches a kernel, CuPy
takes the already loaded module on the same CUDA context, or finds the cubin
on disk when the context differs. A replayed module is the bytes the forecast would
have produced itself: same function, same arguments, same compiler.

THE TEXT THE ENGINE COMPILES IS PART OF THE RECORD (2026-12-22).  The request holds the text as it was asked for;
woof hands the compiler another one on a default run (:mod:`woof.fp32`: every kernel in binary32 but for the units
that say otherwise).  Each row therefore carries its ``form``: the SHA-256 of the text the compiler was given, its
width, and the numerics mode.  The form is part of the row's key, the replay compiles a row only while the engine
would still give it that form, and a manifest of 0.7.14 or older, which has none, is not read.
THE BREAKAGE THIS PREVENTS (gfs_v17 on the 120 km globe, before 0.7.15's cut): the engine held TEMPO's radii kernel in
binary64 by a flag that only its own thread saw.  The replay turned the same request into binary32, and the forecast
took that module: every run but the first of a command had 50 micron droplets and 12.6 W m-2 too much sun.

A manifest travels with the kernel cache, so a box that is handed
a prebuilt cache directory compiles its kernels in the background instead of
on the critical path.

EVERY ROUTE, EVERY CORE (2026-10-16).  The manifest above sees only CuPy's
cached route.  Route-B and RRFS physics, the engine's direct exact-image
cache and the in-memory carriers compile through NVRTC directly, and those
compiles stayed serial inside step 1 (a 7.4 MB MYNN-EDMF image held one core
for 8 minutes before the first step on an RTX PRO 6000 box; x1.40962 on an
RTX 4090 spent 111.5 s of its first step compiling at 1.1 cores).
:mod:`woof.hex.kernel_plan` now owns the one funnel every route ends in: it
records the run's whole kernel set per configuration under
``<kernel cache>/kernel-plans`` and, at the next start, compiles all of it on a
pool as wide as the usable cores, longest first, while the host prepares.
This module's manifest replay runs on that same pool. ``WOOF_HEX_KERNEL_PREWARM=off``
disables both recording and replay. Disabling host preparation alone does not
disable the kernel cache or serialise first-use compilation.

The kernel root is ``WOOF_HEX_KERNEL_CACHE_ROOT``, then
``WOOF_HEX_CACHE_ROOT``, then ``$XDG_CACHE_HOME/gpuwm-hex/prep`` (or
``~/.cache/gpuwm-hex/prep``). Member-local ``WOOF_HEX_PREP_CACHE`` and
``CUPY_CACHE_DIR`` do not relocate it. Services can bake this root into an
image or share it between their processes. Exact compiler/request keys
and per-artifact process locks permit one compilation per uncached request.

THE GUARDS.  A replay that raises is counted and dropped: the forecast then
compiles that module itself, as it always did.  Same-host multi-card runs
record and replay too (since 2026-10-13): CuPy binds its disk cache
directory when it is imported, so every rank reads the images the pool
writes, and a cubin is keyed by its architecture, not by the card that
compiled it.  The manifest is rewritten atomically and capped,
so a broken or oversized file cannot grow without bound or half-write.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import warnings
from typing import Any

from . import kernel_plan, kernel_warm, prep_cache

#: v2: each row carries the form the compiler was given (:func:`_form`); a v1 manifest has another name and is not read.
SCHEMA = "gpuwm-hex.kernel-prewarm/v2"
PACK_SCHEMA = "gpuwm.kernel-pack/v1"
ENVIRONMENT = "WOOF_HEX_KERNEL_PREWARM"
MAX_ENTRIES = 4000
_POOL_PREFIX = "hex-kernel-prewarm"
_FIELDS = ("source", "options", "arch", "extra_source", "backend",
           "enable_cooperative_groups", "name_expressions", "log_stream",
           "cache_in_memory", "jitify", "to_ltoir")

_lock = threading.Lock()
_recorded: dict[str, dict[str, Any]] = {}
_state: dict[str, Any] = {"recording": False, "replay": None}
_pool: concurrent.futures.ThreadPoolExecutor | None = None
#: Replay futures by entry digest.  A forecast that reaches a module the pool
#: has not started takes it back (the future is cancelled and the forecast
#: compiles it, as it always did); one the pool is compiling is waited for
#: and then found in CuPy's disk cache.  Without this the forecast compiled a
#: module a second time beside the pool's copy -- measured on conus12km at
#: 54.9 s of main-thread compiles in a run whose pool compiled all 200.
_inflight: dict[str, concurrent.futures.Future] = {}
#: What the replay answers for a row the engine would now give the compiler in another form: the forecast compiles it.
_OTHER_FORM = object()


def enabled() -> bool:
    flag = os.environ.get(ENVIRONMENT, "").strip().lower()
    return flag not in ("off", "0", "no", "false")


def _compiler():
    from cupy.cuda import compiler

    return compiler


def _cupy_version() -> str:
    import cupy

    return str(cupy.__version__)


def manifest_path() -> Path | None:
    from .cuda_backend import cupy_compat

    root = kernel_warm.cache_root()
    compiler = _compiler()
    # The compiler key comes from cupy_compat: CuPy 14.3 has no _get_cupy_cache_key (the 0.7.11 breakage).
    identity = json.dumps([SCHEMA, _cupy_version(), list(cupy_compat.nvrtc_version(compiler)),
                           cupy_compat.cache_key(compiler)])
    configuration = kernel_plan._state.get("tag_text") or kernel_plan.default_tag_text()
    return (root / "kernels" / hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24] /
            (hashlib.sha256(configuration.encode("utf-8")).hexdigest() + ".json"))


def _compiler_identity() -> dict[str, Any]:
    from .cuda_backend import cupy_compat

    compiler = _compiler()
    return {"cupy": _cupy_version(), "nvrtc": list(cupy_compat.nvrtc_version(compiler)),
            "cache_key": cupy_compat.cache_key(compiler)}


def _form(source: str, options: Any) -> dict[str, Any]:
    """What the compiler is given for this request if it is made now, in whichever thread asks.

    ``woof.fp32.source_for`` is the engine's own rule, the one its cached route calls; the numerics mode decides the
    arithmetic options it adds or drops.  Without woof in the process the text goes to the compiler as it is asked for.
    """
    fp32, text = sys.modules.get("woof.fp32"), source
    if fp32 is not None:
        text = fp32.source_for(source, tuple(options or ()))
    speed = None if fp32 is None else sys.modules.get("woof.core.regional_speed")
    rewrite = sys.modules.get("woof.fp32_source")
    narrow = text != source or (rewrite is not None and rewrite.MARKER in text)
    return {"text": hashlib.sha256(text.encode("utf-8")).hexdigest(), "width": "binary32" if narrow else "as written",
            "numerics": None if speed is None else speed._mode_now()}


def _entry(args: tuple, kwargs: dict, function: Any = None) -> dict[str, Any] | None:
    from .cuda_backend import cupy_compat

    # Named by the loaded CuPy's parameters: 14.3 dropped extra_source, so 14.2's order misnamed every later one.
    bound = cupy_compat.bind_cached_compile(function, args, kwargs, _compiler()) if function is not None else None
    if bound is None:
        bound = dict(zip(_FIELDS, args))
        bound.update(kwargs)
    if bound.get("log_stream") is not None or bound.get("cache_in_memory"):
        return None  # nothing reaches the disk cache to be found later
    source = bound.get("source")
    if not isinstance(source, str):
        return None
    names = bound.get("name_expressions")
    entry = {
        "source": source,
        "options": [str(option) for option in (bound.get("options") or ())],
        "arch": bound.get("arch"),
        "extra_source": bound.get("extra_source"),
        "backend": bound.get("backend", "nvrtc"),
        "enable_cooperative_groups": bool(bound.get("enable_cooperative_groups", False)),
        "name_expressions": None if names is None else [str(name) for name in names],
        "jitify": bool(bound.get("jitify", False)),
        "to_ltoir": bool(bound.get("to_ltoir", False)),
        **cupy_compat.set_flags(bound),
    }
    if not all(isinstance(entry[key], (str, type(None))) for key in ("arch", "extra_source", "backend")):
        return None
    entry["form"] = _form(source, entry["options"])
    return entry


def _digest(entry: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True).encode("utf-8")).hexdigest()


def _plan_directory() -> Path | None:
    return kernel_warm.cache_root() / "kernel-plans"


def install_recorder() -> None:
    """Record every compile-and-cache call this process makes; saved at exit."""

    from .cuda_backend.compile_contract import accept_repeated_flags, hash_nvrtc_library_once

    hash_nvrtc_library_once()  # before the first compiler identity below
    try:
        accept_repeated_flags()  # a pool thread compiles outside any capture, which installs it too
    except ImportError:
        pass  # no CuPy here: nothing compiles
    if os.environ.get(ENVIRONMENT, "").strip().lower() not in ("off", "0", "no", "false"):
        try:
            kernel_plan.install(plan_dir=_plan_directory())
        except Exception:
            pass  # the forecast compiles as it always did
    if _state["recording"] or not enabled():
        return
    compiler = _compiler()
    original = compiler._compile_with_cache_cuda

    def recording(*args: Any, **kwargs: Any) -> Any:
        future = None
        try:
            entry = _entry(args, kwargs, original)
            if entry is not None:
                digest = _digest(entry)
                with _lock:
                    _recorded.setdefault(digest, entry)
                    if not threading.current_thread().name.startswith(_POOL_PREFIX):
                        future = _inflight.pop(digest, None)
        except Exception:
            future = None
        if future is not None:
            record = _state["replay"]
            if future.cancel():
                _count(record, "taken_back")
            else:
                waiting = not future.done()
                try:
                    if waiting:
                        # The replay may need a lock this thread holds (the module's own, taken by an outer
                        # wrapper): hold none while waiting for it (woof.hex.kernel_cache_lock.released).
                        from .kernel_cache_lock import released
                        with released():
                            loaded = future.result()
                    else:
                        loaded = future.result()
                except Exception:
                    loaded = None
                if waiting:
                    _count(record, "waited_for")
                if loaded is not None and loaded is not _OTHER_FORM:
                    module, context = loaded
                    if context is not None and context == _context_token():
                        _count(record, "served_replay")
                        return module
                    _count(record, "replay_context_mismatch")
        return original(*args, **kwargs)

    recording.__wrapped__ = original  # type: ignore[attr-defined]
    compiler._compile_with_cache_cuda = recording
    _state["recording"] = True
    _state["original"] = original
    atexit.register(save_manifest)


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if path.is_file():
        try:
            # The interchange is data. A published 2.8.7 engine need not
            # import a newer orchestration helper to consume its pack.
            document = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(document, dict) or document.get("schema") != PACK_SCHEMA:
                return []
            if document.get("compiler") != _compiler_identity():
                return []
            records = document.get("entries")
            if not isinstance(records, list) or len(records) > MAX_ENTRIES:
                return []
            entries = []
            for row in records:
                entry = row.get("arguments") if isinstance(row, dict) else None
                if (not isinstance(entry, dict) or not isinstance(entry.get("source"), str)
                        or not isinstance(entry.get("form"), dict)):
                    return []
                if row.get("sha256") != _digest(entry):
                    return []
                entries.append(entry)
            return entries
        except (OSError, ValueError, TypeError):
            return []
    return []


def save_manifest() -> None:
    """Merge this run's recorded compiles into the manifest (atomic rewrite)."""

    try:
        path = manifest_path()
        if path is None:
            return
        with _lock:
            new = dict(_recorded)
        if not new:
            return
        existing = {_digest(entry): entry for entry in _load_manifest(path)}
        if all(key in existing for key in new):
            return
        merged = {**existing, **new}
        document = {"schema": PACK_SCHEMA, "compiler": _compiler_identity(),
                    "entries": [{"sha256": _digest(entry), "arguments": entry}
                                for entry in list(merged.values())[-MAX_ENTRIES:]]}
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary = tempfile.mkstemp(prefix=".kernel-pack.", dir=path.parent)
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)
    except Exception:
        pass


def _count(record: dict[str, Any] | None, key: str) -> None:
    if record is not None:
        with _lock:
            record[key] = record.get(key, 0) + 1


def _use_device(device: int) -> None:
    import cupy

    cupy.cuda.Device(device).use()


def _context_token() -> tuple[int, int] | None:
    """Bind a loaded module to its device and live CUDA context.

    Disk images are portable across contexts; loaded module handles are not.
    If context identity is unavailable, retain ordinary image-cache loading.
    """
    try:
        from cupy.cuda import driver, runtime
        context = int(driver.ctxGetCurrent())
        return (int(runtime.getDevice()), context) if context else None
    except Exception:
        return None


def start_replay_async(device_id: int | None = None) -> concurrent.futures.Future | None:
    """Restore the exact plan on a coordinator thread during host preparation.

    Recording must already be installed on the caller. The existing plan owns
    compiler parallelism and foreground single-flight; this thread only moves
    plan loading and validation off the door's foreground path.
    """
    if not enabled():
        return None
    with _lock:
        pending = _state.get("setup_future")
        if pending is not None:
            return pending
        device = kernel_plan._current_device() if device_id is None else int(device_id)
        record = {"status": "queued", "seconds": None, "error": None, "device_id": device}
        _state["setup"] = record

        def setup():
            began = time.monotonic()
            with _lock:
                record["status"] = "running"
            try:
                if device is not None:
                    _use_device(device)
                result = _start_replay(device)
            except Exception as exc:
                with _lock:
                    record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
                warnings.warn(f"kernel prewarm background setup failed; foreground fallback remains active: {exc}",
                              RuntimeWarning, stacklevel=2)
                return None
            else:
                with _lock:
                    record["status"] = "complete"
                return result
            finally:
                with _lock:
                    record["seconds"] = time.monotonic() - began

        pool = concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="hex-prewarm-setup")
        try:
            future = pool.submit(setup)
            _state["setup_future"] = future
        finally:
            pool.shutdown(wait=False)
        return future


def start_replay(device_id: int | None = None) -> dict[str, Any] | None:
    """Set up replay synchronously, or join an already dispatched setup."""
    with _lock:
        pending = _state.get("setup_future")
    if pending is not None:
        return pending.result()
    return _start_replay(device_id)


def _start_replay(device_id: int | None = None) -> dict[str, Any] | None:
    """Validate the plan, then dispatch its compilation and manifest replay."""

    global _pool
    plan_pool = False
    if os.environ.get(ENVIRONMENT, "").strip().lower() not in ("off", "0", "no", "false"):
        try:
            plan_pool = kernel_plan.start(device_id) is not None
        except Exception as exc:
            warnings.warn(f"kernel plan setup failed; manifest and foreground fallback remain active: {exc}",
                          RuntimeWarning, stacklevel=2)
            plan_pool = False
    try:
        return _start_manifest_replay(device_id, plan_pool)
    finally:
        if plan_pool:
            kernel_plan.close(keep_compiler_pool=True)


@contextlib.contextmanager
def _keeping_subnormals(source: str):
    """Compile a unit marked to keep subnormals (woof.cuda_subnormals: the urban schemes) as the engine does.

    The engine puts its hook on the compiler when it first loads such a unit, which is after the replay.  THE BREAKAGE
    THIS PREVENTS: without the hook CuPy's own ``-ftz=true`` comes last and wins, so the module the forecast is handed
    (and the image left on disk under its name) flushes what its first run kept.
    """
    policy = None
    try:
        from woof import cuda_subnormals as policy
    except ImportError:
        pass   # no woof here: nothing carries its mark
    if policy is None or policy.MARKER not in source:
        yield
        return
    with _lock:
        policy.install(_compiler())
    with policy.retained(source):
        yield


def _start_manifest_replay(device_id: int | None, plan_pool: bool) -> dict[str, Any] | None:
    global _pool
    if not enabled() or _state["replay"] is not None:
        return _state["replay"]
    path = manifest_path()
    entries = [] if path is None else _load_manifest(path)
    record: dict[str, Any] = {"manifest": None if path is None else str(path),
                              "entries": len(entries), "compiled_or_found": 0,
                              "failed": 0, "seconds": None, "started_monotonic": time.monotonic()}
    _state["replay"] = record
    if not entries:
        return record
    if device_id is None:
        import cupy

        device_id = int(cupy.cuda.runtime.getDevice())
    device = int(device_id)
    compile_entry = _state.get("original") or _compiler()._compile_with_cache_cuda
    workers = kernel_plan._workers()
    from .cuda_backend import cupy_compat

    # The loaded CuPy's parameters, read through the recorder down to CuPy's own entry.
    fields_of = _compiler()._compile_with_cache_cuda

    def replay(entry: dict[str, Any]):
        try:
            _use_device(device)
            if _form(entry["source"], entry["options"]) != entry["form"]:
                return _OTHER_FORM
            args, flags = cupy_compat.cached_compile_call(entry, fields_of, _compiler())
            with _keeping_subnormals(entry["source"]):
                module = compile_entry(*args, **flags)
            if _form(entry["source"], entry["options"]) != entry["form"]:
                return _OTHER_FORM   # the engine changed its mind during the compile: which form this is, is not known
            return module, _context_token()
        except Exception:
            return None

    def finished(future: concurrent.futures.Future) -> None:
        if future.cancelled():
            return
        with _lock:
            loaded = future.result()
            if loaded is _OTHER_FORM:
                record["other_form"] = record.get("other_form", 0) + 1
            elif loaded is not None:
                record["compiled_or_found"] += 1
            else:
                record["failed"] += 1
            if (record["compiled_or_found"] + record["failed"] + record.get("other_form", 0)
                    + record.get("taken_back", 0) >= record["entries"]):
                record["seconds"] = round(time.monotonic() - record["started_monotonic"], 3)

    own_pool = not plan_pool
    if own_pool:
        _pool = concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix=_POOL_PREFIX)

    def pool_replay(entry: dict[str, Any]):
        # On the plan's pool: name the thread as this module's pool so the
        # recorder treats its calls as replays, not as the forecast's.
        thread = threading.current_thread()
        name = thread.name
        thread.name = f"{_POOL_PREFIX}-{name}"
        try:
            return replay(entry)
        finally:
            thread.name = name

    for entry in entries:
        future = kernel_plan.submit(pool_replay, entry) if plan_pool else None
        if future is None:
            # The plan has no pool to take it: kernel_plan.start hands back the record of a plan already
            # started in this process after its pool was closed (a second forecast in one process, e.g. the
            # suite route after the door's own run), and submit then returns None.  THE BREAKAGE THIS
            # PREVENTS: AttributeError 'NoneType' object has no attribute 'add_done_callback' (land-1017 G0).
            if not own_pool:
                own_pool = True
                _pool = concurrent.futures.ThreadPoolExecutor(workers, thread_name_prefix=_POOL_PREFIX)
            future = _pool.submit(replay, entry)
        with _lock:
            _inflight[_digest(entry)] = future
        future.add_done_callback(finished)
    if own_pool:
        _pool.shutdown(wait=False)
    return record


def start_static(run, device_id: int | None = None):
    """Discover selected column-physics requests after the seam seals its run options."""
    from . import kernel_static
    return kernel_static.start(run, device_id)


def receipt() -> dict[str, Any]:
    from . import kernel_static
    record = _state["replay"]
    with _lock:
        setup = dict(_state["setup"]) if "setup" in _state else None
        recorded = len(_recorded)
        replay = None if record is None else {k: v for k, v in record.items() if k != "started_monotonic"}
    return {"schema": SCHEMA, "enabled": enabled(), "recorded_this_run": recorded, "replay": replay, "setup": setup,
            "kernel_plan": kernel_plan.receipt(),
            "warm_pack": kernel_warm.receipt(), "static": kernel_static.receipt()}
