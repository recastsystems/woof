"""History frames handed to ONE long-lived writer process that reads them in place, with bounded back-pressure.

THE COSTS THIS REMOVES (15 km L127 frame, 37.8 GB of words, 13.5 GB file; history replay bench and the 16-card
run's receipts, 26 Nov 2026; PROFILE-bench.md, PROFILE-timeline.md):

* a new interpreter for every frame (``samehost_forecast_v841._AsyncHistoryWriter._write_in_child``);
* a whole-frame copy to a ``/dev/shm`` spool before that child could start (14 s and 37.8 GB a frame; 87 to 136 s
  to NVMe on the shared bench host);
* a silent wait for a writer slot, and about 78 GB of host memory a frame by code (155 GB for two slots);
* the writer child used the writer module's six-species default, so the 16-card frame gave seven TEMPO species
  (``nc``, ``ng``, ``ni``, ``nifa``, ``nr``, ``nwfa``, ``volg``) empty units (reproduced byte for byte by the
  replay bench). The parent never bound the run's species row on the writer module at all.

WHAT THIS DOES.

* The forecast starts one writer process (``python -m woof.hex.history_pipeline``) when the run starts. It binds
  the writer module's constants as the forecast holds them, plus the run's species row (``SCALAR_NAMES`` of the run
  and the species rows the run registered, :mod:`woof.hex.run_time_registry`), and prepares the deflate library.
* Each frame is assembled straight into a :class:`woof.hex.history_spool.FrameMap` (tmpfs files, no descriptor
  kept). The writer process maps the same files privately and reads them in place: nothing is copied or pickled.
* The writer sees the frame as :class:`StreamedArrays`, a mapping whose ``[name]`` waits until that field is
  assembled, so encoding overlaps assembly when the assembly hands fields over one at a time.
* The f000 overlay, the physical gate and the array hashes run in the forecast process beside the encoder. The
  file is renamed only after the gate passed and every hash finished (``atomic_write(before_publish=...)``).
* A frame is in flight from its slot reservation to its durable mark. At most ``frames_in_flight`` frames (default
  2, ``WOOF_HEX_HISTORY_WRITERS``) and at most the map byte bound are in flight; a capture that must wait prints
  one plain line and its seconds are returned for ``wall_accounting.history_slot_wait``.
* The whole-file SHA-256 is computed after the durable mark, on a writer thread; the frame's record (and so the
  receipt, the products path and ``history-ready.jsonl``) gets it when it is done.

A failed frame (gate refusal, writer error, the writer process ending) fails that frame's future and every later
submission, so the run fails as before. Values, variable order and file layout are the writer function's own:
nothing here touches a byte of the file.
"""
from __future__ import annotations

from collections.abc import Mapping
import concurrent.futures
import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import threading
import time
import traceback
from typing import Any, Callable

SCHEMA = "gpuwm-hex.history-pipeline/v1"
#: ``off``: the per-frame child with its spool copy (the writer before 26 Nov 2026), for comparison.
ENVIRONMENT = "WOOF_HEX_HISTORY_PIPELINE"
#: The frame maps' folder (the spool knob it replaces; default ``/dev/shm``).
ROOT_ENVIRONMENT = "WOOF_HEX_HISTORY_SPOOL"
#: Bound on the frame maps' bytes in flight, GiB (default: the folder's free space at start less 2 GiB).
BYTES_ENVIRONMENT = "WOOF_HEX_HISTORY_MAP_GIB"
#: Seconds between writer and map samples in the timeline (default 5; 0: none).
SAMPLE_ENVIRONMENT = "WOOF_HEX_HISTORY_SAMPLE_SECONDS"
#: Longest wait for map room before the frame fails by name (default 3600 s).
ROOM_WAIT_ENVIRONMENT = "WOOF_HEX_HISTORY_ROOM_WAIT_SECONDS"
ENCODER_BYTES = 4 << 30
WIRE_BYTES_PER_REMOTE_HOST = 1 << 30
GIB = float(1 << 30)


def enabled() -> bool:
    text = os.environ.get(ENVIRONMENT, "on").strip().lower()
    if text not in ("on", "off", "1", "0"):
        raise ValueError(f"{ENVIRONMENT} must be on or off, not {text!r}; prevents an ambiguous writer receipt")
    return text in ("on", "1")


# ------------------------------------------------------------------------------------------------- lazy arrays
class StreamedArrays(Mapping):
    """A frame's arrays as the writer reads them: ``[name]`` waits until that field is assembled.

    The names are known up front, so ``in``, ``len`` and iteration never wait. ``items()`` and ``values()`` wait
    field by field, in sorted name order (the encoder's order).
    """

    def __init__(self, names, get: Callable[[str], Any]) -> None:
        self._names = tuple(sorted(names))
        self._set = frozenset(self._names)
        self._get = get

    def __getitem__(self, name):
        if name not in self._set:
            raise KeyError(name)
        return self._get(name)

    def __contains__(self, name) -> bool:
        return name in self._set

    def __iter__(self):
        return iter(self._names)

    def __len__(self) -> int:
        return len(self._names)

    def keys(self):  # a plain list: dict(...) and {**...} read it without touching a value first
        return list(self._names)


class FrameFailed(RuntimeError):
    """The forecast side refused the frame (gate, hashes) or stopped it; nothing is published."""


# ------------------------------------------------------------------------------------------------- child side
class _ChildFrame:
    def __init__(self, fid: str, request: dict) -> None:
        self.id = fid
        self.path = Path(request["path"])
        self.meta = request.get("meta") or {}
        self.static = request.get("static")
        self.cond = threading.Condition()
        self.names: tuple[str, ...] | None = None
        self.fields: dict[str, tuple] = {}
        self.opened: dict[str, Any] = {}
        self.verdict: Any = None          # None: pending; True: publish; str: refused
        self.ready_at: dict[str, float] = {}
        self.first_wait = 0.0
        self.cancelled = False

    def declare(self, names, meta=None, static=None) -> None:
        with self.cond:
            self.meta = dict(meta or {})
            self.static = static
            self.names = tuple(sorted(names))
            self.cond.notify_all()

    def add(self, fields: dict) -> None:
        now = time.perf_counter()
        with self.cond:
            self.fields.update(fields)
            for name in fields:
                self.ready_at[name] = now
            self.cond.notify_all()

    def decide(self, verdict) -> None:
        with self.cond:
            self.verdict = verdict
            self.cond.notify_all()

    def _wait(self, predicate) -> None:
        with self.cond:
            while not predicate():
                if isinstance(self.verdict, str):
                    raise FrameFailed(self.verdict)
                self.cond.wait()
            if isinstance(self.verdict, str):
                raise FrameFailed(self.verdict)

    def arrays(self) -> StreamedArrays:
        began = time.perf_counter()
        self._wait(lambda: self.names is not None)
        self.first_wait = time.perf_counter() - began
        return StreamedArrays(self.names, self.get)

    def get(self, name: str):
        held = self.opened.get(name)
        if held is not None:
            return held
        self._wait(lambda: name in self.fields)
        from woof.hex.history_spool import open_fields
        array = open_fields({name: self.fields[name]})[name]
        self.opened[name] = array
        return array

    def publish_gate(self) -> None:
        """``before_publish``: drop the maps (the frame is written), then wait for the forecast's verdict."""
        self.opened.clear()
        self._wait(lambda: self.verdict is not None)


def _bind(request: dict) -> tuple[Any, Any, dict]:
    module = importlib.import_module(request["module"])
    found = str(Path(module.__file__).resolve())
    if found != request["module_file"]:
        raise ImportError(f"{request['module']} resolved to {found}, not {request['module_file']}")
    target: Any = module
    for part in request["qualname"].split("."):
        target = getattr(target, part)
    bound: dict[str, Any] = {}
    for name, value in (request.get("constants") or {}).items():
        setattr(module, name, value)
    from woof.hex.history_writer import bind_species
    species = bind_species(module, request.get("species"), request.get("registry"))
    if species is not None:
        bound["species"] = species   # a row that was not bound is said on the forecast's log and in the receipt
    from woof.hex import history_deflate
    bound["deflate"] = (history_deflate.prepare() if request["qualname"] == history_deflate.WRITER
                        else {"engaged": False, "why_not": f"{request['qualname']} is not {history_deflate.WRITER}"})
    return module, target, bound


def _cpu_seconds() -> float:
    usage = os.times()
    return usage.user + usage.system


def _serve() -> int:
    """The writer process: one per forecast, frames written one after another in submission order."""
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # a print in the writer must not corrupt the reply stream
    lock = threading.Lock()

    def reply(message: dict) -> None:
        error = message.get("error")
        if isinstance(error, BaseException) and type(error).__module__ != "builtins":
            # The forecast must be able to unpickle it: a class of this process's own modules may not be importable
            # there under the same name. Builtin errors (OSError, FileExistsError, ValueError ...) go as they are.
            message = {**message, "error": RuntimeError(f"{type(error).__qualname__}: {error}")}
        with lock:
            try:
                pickle.dump(message, stdout, protocol=5)
            except Exception:  # noqa: BLE001 - an unpicklable error goes as text
                message = {k: (repr(v) if k == "error" else v) for k, v in message.items()}
                pickle.dump(message, stdout, protocol=5)
            stdout.flush()

    try:
        if sys.platform.startswith("linux"):
            subprocess.run(["ionice", "-c", "2", "-n", "7", "-p", str(os.getpid())], capture_output=True)
    except OSError:
        pass
    frames: dict[str, _ChildFrame] = {}
    order: list[str] = []
    cond = threading.Condition()
    state = {"closed": False, "target": None}

    def read() -> None:
        while True:
            try:
                message = pickle.load(stdin)
            except (EOFError, OSError):
                message = {"op": "close"}
            except Exception as error:  # noqa: BLE001
                reply({"op": "fault", "error": f"bad request: {type(error).__name__}: {error}"})
                message = {"op": "close"}
            op = message.get("op")
            if op == "bind":
                try:
                    began = time.perf_counter()
                    module, target, bound = _bind(message)
                    state["target"], state["module"] = target, module
                    reply({"op": "bound", "pid": os.getpid(), "seconds": round(time.perf_counter() - began, 3),
                           **bound})
                except Exception:  # noqa: BLE001
                    reply({"op": "fault", "error": traceback.format_exc()})
                continue
            if op == "close":
                with cond:
                    state["closed"] = True
                    for frame in frames.values():
                        if frame.verdict is None:
                            frame.decide("the forecast closed the writer before this frame's verdict")
                    cond.notify_all()
                return
            fid = message.get("id")
            if op == "frame":
                frame = _ChildFrame(fid, message)
                with cond:
                    frames[fid] = frame
                    order.append(fid)
                    cond.notify_all()
                continue
            frame = frames.get(fid)
            if frame is None:
                continue
            if op == "declare":
                frame.declare(message["names"], message.get("meta"), message.get("static"))
            elif op == "fields":
                frame.add(message["fields"])
            elif op == "verdict":
                frame.decide(True if message.get("ok") else str(message.get("error") or "refused"))
            elif op == "cancel":
                frame.cancelled = True
                with cond:
                    if fid in order:
                        order.remove(fid)
                        frames.pop(fid, None)
                frame.decide(f"cancelled: {message.get('why')}")

    reader = threading.Thread(target=read, name="hex-history-pipeline-read", daemon=True)
    reader.start()
    digests = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="hex-history-digest")
    from woof.hex import history_direct
    from woof.hex.history_writer import write_frame
    history_direct.sweep_images()                                        # images of writers that died mid-frame
    history_direct.set_say(lambda line: reply({"op": "say", "line": line}))   # plain lines go to the forecast's log
    while True:
        with cond:
            while not order and not state["closed"]:
                cond.wait()
            if not order:
                break
            fid = order.pop(0)
            frame = frames[fid]
        target = state["target"]
        began = time.perf_counter()
        cpu0 = _cpu_seconds()
        timings: dict[str, Any] = {}
        pending: list[Callable[[], str]] = []
        try:
            if target is None:
                raise RuntimeError("the writer process was never bound to a writer function")
            arrays = frame.arrays()
            snapshot = {**frame.meta, "arrays": arrays}
            arrays = None
            timings["declare_wait_seconds"] = round(frame.first_wait, 3)
            args = (frame.path, snapshot, frame.static)

            def setup(began=began, frame=frame, timings=timings):
                timings["deflate_setup_seconds"] = round(time.perf_counter() - began - frame.first_wait, 3)
            value, deflate = write_frame(target, args, before_publish=frame.publish_gate, timings=timings,
                                         digest_after=pending.append, deflate_setup=setup)
            frame.opened.clear()
            snapshot = args = None
            timings["writer_seconds"] = round(time.perf_counter() - began, 3)
            timings["writer_cpu_seconds"] = round(_cpu_seconds() - cpu0, 3)
            if frame.ready_at:
                timings["last_field_to_durable_seconds"] = round(time.perf_counter() - max(frame.ready_at.values()), 3)
            reply({"op": "durable", "id": fid, "timings": dict(timings), "deflate": deflate,
                   "path": str(frame.path)})

            def finish(fid=fid, value=value, timings=timings, deflate=deflate, pending=pending):
                try:
                    if pending:
                        value["sha256"] = pending[0]()
                    reply({"op": "done", "id": fid, "value": value, "timings": timings, "deflate": deflate})
                except Exception as error:  # noqa: BLE001
                    reply({"op": "failed", "id": fid, "error": error, "traceback": traceback.format_exc()})
            digests.submit(finish)
        except Exception as error:  # noqa: BLE001 - re-raised in the forecast
            frame.opened.clear()
            if frame.cancelled:
                reply({"op": "cancelled", "id": fid})
            else:
                reply({"op": "failed", "id": fid, "error": error, "traceback": traceback.format_exc(),
                       "timings": timings})
        finally:
            with cond:
                frames.pop(fid, None)
    digests.shutdown(wait=True)
    return 0


# ------------------------------------------------------------------------------------------------- forecast side
def _status_bytes(pid: int, key: str) -> int | None:
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as stream:
            for line in stream:
                if line.startswith(key + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _process_cpu_seconds(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as stream:
            fields = stream.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


class FrameHandle:
    """One frame on the forecast side: its map, the fields handed over, the hashes and the verdict."""

    def __init__(self, pipeline: "HistoryPipeline", fid: str, step: int, path: Path) -> None:
        from woof.hex.history_spool import FrameMap
        self.pipeline, self.id, self.step, self.path = pipeline, fid, int(step), Path(path)
        self.map = FrameMap(pipeline.root, step, room=lambda nbytes: pipeline._wait_room(self, nbytes))
        self.future: concurrent.futures.Future = concurrent.futures.Future()
        self.declared: tuple[str, ...] | None = None
        self.handed: set[str] = set()
        self.hashes: dict[str, concurrent.futures.Future] = {}
        self.timings: dict[str, Any] = {}
        self.reserved_at = time.perf_counter()
        self.durable = threading.Event()
        self.verdict_sent = False
        # The frame's wait for map room (pipeline._wait_room): every copy thread's field shares one clock.
        self.room_waiters = 0
        self.room_since = 0.0
        self.room_waited = 0.0
        self.room_said = False

    # The assembly target (identity contract 2: out=callable(name, shape, dtype) -> ndarray).
    def out(self, name: str, shape, dtype):
        # A writer that died released this frame's map: say why, not "frame map is released".
        self.pipeline._raise_if_failed()
        try:
            return self.map.array(name, shape, dtype)
        except BaseException:
            self.pipeline._raise_if_failed()
            raise

    def declare(self, names, *, meta: Mapping[str, Any] | None = None, static: Any = None) -> None:
        """The frame's field names, and what the writer reads besides the arrays (``meta``: the snapshot's other
        keys, e.g. ``receipt`` and ``valid_time``; ``static``: the mesh fields). The writer starts on this."""
        names = tuple(sorted(names))
        if self.declared is not None:
            if names != self.declared:
                raise ValueError(f"frame {self.step}: fields {names} differ from the declared {self.declared}")
            return
        self.declared = names
        self.timings["declared_after_reserve_seconds"] = round(time.perf_counter() - self.reserved_at, 3)
        self.pipeline._send({"op": "declare", "id": self.id, "names": list(names),
                             "meta": dict(meta or {}), "static": static})

    def ready(self, names, arrays: Mapping[str, Any]) -> None:
        """Hand assembled fields (already in the map) to the writer and start their hashes."""
        names = [names] if isinstance(names, str) else list(names)
        fields = self.map.paths()
        self.pipeline._send({"op": "fields", "id": self.id, "fields": {name: fields[name] for name in names}})
        self.handed.update(names)
        for name in names:
            self.hashes[name] = self.pipeline._hash_pool.submit(self.pipeline.array_sha256, arrays[name])

    def publish(self, snapshot: Mapping[str, Any], static: Any = None) -> Mapping[str, Any]:
        """Every field of an assembled snapshot in the map (copying what was assembled elsewhere or replaced by
        the f000 overlay), declared and handed over. Returns the snapshot's arrays as map arrays."""
        arrays = snapshot["arrays"]
        names = sorted(arrays)
        # Declared first, and each field handed over the moment it is in the map, in the writer's (sorted) order:
        # the writer encodes the first fields while the later ones are still being copied. THE COST THIS REMOVES
        # (verify 2, 26 Nov 2026): on the 1-rank path and at f000 the writer started only once the whole frame was
        # in the map, 24 s of the RTX 5090 host's 107 s for the 15 km L127 frame. The writer reads the same map words either way.
        self.declare(names, meta={k: v for k, v in snapshot.items() if k != "arrays"}, static=static)
        began = time.perf_counter()
        copied = []

        def place(name):
            value = arrays[name]
            if self.map.holds(name, value):
                return name, value
            copied.append(name)
            return name, self.map.adopt(name, value)
        workers = min(len(names) or 1, self.pipeline.copy_workers)
        placed: dict[str, Any] = {}

        def hand(name, value):
            placed[name] = value
            if name not in self.handed:
                self.ready([name], placed)
        try:
            if workers > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers,
                                                           thread_name_prefix="hex-history-map") as pool:
                    for name, value in pool.map(place, names):
                        hand(name, value)
            else:
                for name in names:
                    hand(*place(name))
        except BaseException:
            self.pipeline._raise_if_failed()   # a writer that died while the frame was copied: its error, by name
            raise
        if isinstance(arrays, dict):
            arrays.update(placed)   # the snapshot now holds the map arrays; the originals can die
        self.timings["map_copy_seconds"] = round(time.perf_counter() - began, 3)
        self.timings["map_copied_fields"] = len(copied)
        return placed

    def cancel(self, why: BaseException | str = "cancelled") -> None:
        """Give the frame's room back before anything was handed over (its capture failed). Unlike a refusal this
        does not fail the writer: the caller raises its own error."""
        self.verdict_sent = True
        try:
            self.pipeline._send({"op": "cancel", "id": self.id, "why": str(why)})
        except RuntimeError:
            pass
        self.pipeline._release(self)
        self.pipeline._handles.pop(self.id, None)
        if not self.future.done():
            self.future.set_exception(RuntimeError(f"history frame {self.step} cancelled: {why}"))

    def finish(self, error: BaseException | None = None) -> dict[str, str]:
        """Wait for every hash, then tell the writer to publish (or refuse, with the reason). Returns the hashes."""
        hashes: dict[str, str] = {}
        if error is None:
            began = time.perf_counter()
            try:
                for name in sorted(self.hashes):
                    hashes[name] = self.hashes[name].result()
            except BaseException as failed:  # noqa: BLE001
                error = failed
            self.timings["hash_wait_seconds"] = round(time.perf_counter() - began, 3)
        if error is None:
            self.pipeline._send({"op": "verdict", "id": self.id, "ok": True})
        else:
            try:
                if self.declared is None:
                    self.pipeline._send({"op": "declare", "id": self.id, "names": []})
                self.pipeline._send({"op": "verdict", "id": self.id, "ok": False,
                                     "error": f"{type(error).__name__}: {error}"})
            except BaseException:
                # If the writer child is already gone, release this frame's tmpfs map immediately so the
                # caller never observes the failure while the frame map is still on disk.
                self.pipeline._release(self)
                raise
        self.verdict_sent = True
        if error is not None:
            raise error
        return hashes


class HistoryPipeline:
    """The forecast side: the writer process, the frames in flight, back-pressure, samples and receipts."""

    def __init__(self, function: Callable[..., Any], array_sha256: Callable[[Any], str], *,
                 frames_in_flight: int = 2, constants: Mapping[str, Any] | None = None,
                 species: tuple[str, ...] | None = None, registry: Any = None, root: Path | None = None,
                 remote_hosts: int = 0, describe: Callable[[int], str] | None = None,
                 log: Callable[[str], None] | None = None, hash_workers: int = 8) -> None:
        self.function = function
        self.array_sha256 = array_sha256
        self.copy_workers = max(1, int(hash_workers))
        self.frames_in_flight = int(frames_in_flight)
        if self.frames_in_flight < 1:
            raise ValueError("frames in flight must be positive")
        self.root = Path(root or os.environ.get(ROOT_ENVIRONMENT, "/dev/shm"))
        self.root.mkdir(parents=True, exist_ok=True)
        from woof.hex.history_spool import sweep_dead_frames
        sweep_dead_frames(self.root)
        from woof.hex.history_direct import route as direct_route, sweep_images
        sweep_images()
        self.direct_route = direct_route()     # a misspelt WOOF_HEX_HISTORY_DIRECT fails here, before any frame
        self.remote_hosts = int(remote_hosts)
        self.describe = describe or (lambda step: f"step {step}")
        self.log = log or (lambda line: print(line, flush=True))
        self._cond = threading.Condition()
        self._in_flight: dict[str, FrameHandle] = {}
        self._handles: dict[str, FrameHandle] = {}
        self._error: BaseException | None = None
        self._settled = threading.Event()     # a recorded failure's frame maps are released (``_fail``)
        self._closed = False
        self._counter = 0
        self.slot_wait_seconds = 0.0
        self.waits: list[dict[str, Any]] = []
        self.frame_rows: dict[str, dict[str, Any]] = {}
        self.last_frame_bytes = 0
        self.peak_map_bytes = 0
        self.samples = 0
        self._hash_pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(hash_workers)),
                                                                thread_name_prefix="hex-history-hash")
        self.map_bound = self._map_bound()
        self.bound_said: str | None = None
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [p for p in sys.path if p] + ([environment["PYTHONPATH"]] if environment.get("PYTHONPATH") else []))
        # HDF5 in the writer writes through gpuwm_direct (WOOF_HEX_HISTORY_DIRECT, default direct) once its probe
        # passed; otherwise the behind route, said in one line.
        from woof.hex.history_direct import DIRECT_ENVIRONMENT, set_say, writer_environment
        set_say(self.log)
        try:
            environment = writer_environment(environment)
        finally:
            set_say(None)
        self.direct_route = environment.get(DIRECT_ENVIRONMENT, self.direct_route)
        began = time.perf_counter()
        # Not ``-m``: the module must run under its own name, so its classes pickle as woof.hex.history_pipeline.*.
        self._child = subprocess.Popen([sys.executable, "-c", "import sys; from woof.hex.history_pipeline import _serve; "
                                        "sys.exit(_serve())"],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       env=environment, close_fds=True)
        self._send_lock = threading.Lock()
        self._stderr: list[str] = []
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="hex-history-pipeline-stderr",
                                               daemon=True)
        self._stderr_thread.start()
        module = sys.modules[function.__module__]
        self._send({"op": "bind", "module": function.__module__, "qualname": function.__qualname__,
                    "module_file": str(Path(module.__file__).resolve()), "constants": dict(constants or {}),
                    "species": list(species) if species is not None else None, "registry": registry})
        try:
            self.bound = pickle.load(self._child.stdout)
        except (EOFError, OSError, pickle.UnpicklingError) as error:
            self._child.kill()
            self._child.wait()
            time.sleep(0.2)
            raise RuntimeError(f"history writer process did not start ({type(error).__name__}); stderr: "
                               f"{' | '.join(self._stderr[-8:])}") from error
        self.bound["start_seconds"] = round(time.perf_counter() - began, 3)
        if self.bound.get("op") != "bound":
            self._child.kill()
            self._child.wait()
            raise RuntimeError(f"history writer process did not start: {self.bound.get('error')}")
        species_row = self.bound.get("species") or {}
        if species_row and not species_row.get("bound"):
            self.log(f"history writer: the run's species row {tuple(species_row.get('scalar_names') or ())} could not "
                     f"be bound for the writer ({species_row.get('refused')}); units are written from "
                     f"{tuple(species_row.get('kept') or ())} as before")
        self._reader = threading.Thread(target=self._read, name="hex-history-pipeline-reply", daemon=True)
        self._reader.start()
        self.log(f"history writer: one writer process (pid {self.bound.get('pid')}, started in "
                 f"{self.bound['start_seconds']:.1f} s); frames in flight {self.frames_in_flight}; frame maps in "
                 f"{self.root} bounded at {self.map_bound / GIB:.1f} GiB; output memory bound = frame words x "
                 f"{self.frames_in_flight} + {ENCODER_BYTES / GIB:.0f} GiB encoder + "
                 f"{WIRE_BYTES_PER_REMOTE_HOST / GIB:.0f} GiB x {self.remote_hosts} remote host(s)"
                 + (f" + {self._direct_bytes() / GIB:.1f} GiB direct writes" if self._direct_bytes() else "")
                 + (" + one history file's memory image (WOOF_HEX_HISTORY_DIRECT=image, experimental)"
                    if self.direct_route == "image" else "")
                 + f"; file bytes reach the disk by the {self.direct_route} route")
        self._sample_seconds = float(os.environ.get(SAMPLE_ENVIRONMENT, "5") or 0)
        self._sampler_stop = threading.Event()
        self._sampler = None
        if self._sample_seconds > 0:
            import contextvars
            # The timeline's run context (time_ledger.member) is a context variable: carry it to the sampler.
            self._sampler = threading.Thread(target=contextvars.copy_context().run, args=(self._sample,),
                                             name="hex-history-sampler", daemon=True)
            self._sampler.start()

    # --- bounds and back-pressure ------------------------------------------------------------------------------
    def _map_bound(self) -> int:
        text = os.environ.get(BYTES_ENVIRONMENT)
        if text:
            return int(float(text) * GIB)
        try:
            stat = os.statvfs(self.root)
            return max(1 << 30, stat.f_bavail * stat.f_frsize - (2 << 30))
        except (OSError, AttributeError):
            return 1 << 62

    def memory_bound(self, frame_bytes: int | None = None) -> int:
        frame_bytes = self.last_frame_bytes if frame_bytes is None else frame_bytes
        return (int(frame_bytes) * self.frames_in_flight + ENCODER_BYTES
                + WIRE_BYTES_PER_REMOTE_HOST * self.remote_hosts + self._direct_bytes())

    def _direct_bytes(self) -> int:
        """The gpuwm_direct driver's buffers in the writer (0 on the other routes)."""
        from woof.hex.history_direct import direct_memory_bytes
        return direct_memory_bytes() if self.direct_route == "direct" else 0

    def _map_bytes(self) -> int:
        return sum(handle.map.bytes for handle in self._in_flight.values())

    def _oldest(self) -> tuple[str, float]:
        if not self._in_flight:
            return "-", 0.0
        handle = min(self._in_flight.values(), key=lambda h: h.reserved_at)
        return self.describe(handle.step), time.perf_counter() - handle.reserved_at

    def reserve(self, step: int, path: Path) -> FrameHandle:
        """A slot for one frame: waits (and says so once) while the frames in flight or the map bytes are full."""
        began = time.perf_counter()
        said = False
        with self._cond:
            while True:
                self._raise_if_failed(locked=True)
                if self._closed:
                    raise RuntimeError("history writer is closed")
                full = len(self._in_flight) >= self.frames_in_flight
                room = (not self._in_flight or self.last_frame_bytes == 0
                        or self._map_bytes() + self.last_frame_bytes <= self.map_bound)
                if not full and room:
                    break
                if not said:
                    oldest, seconds = self._oldest()
                    why = "" if full else (f" (frame maps {self._map_bytes() / GIB:.1f} GiB of "
                                            f"{self.map_bound / GIB:.1f} GiB)")
                    self.log(f"history writer behind: {self.describe(step)} waits; {len(self._in_flight)} frames "
                             f"writing, oldest {oldest} for {seconds:.0f} s{why}; forecast paused until one is durable")
                    said = True
                self._cond.wait(timeout=60.0)
            self._counter += 1
            fid = f"{int(step)}-{self._counter}"
            handle = FrameHandle(self, fid, step, path)
            try:
                self._in_flight[fid] = handle
                self._handles[fid] = handle
            except BaseException:
                self._in_flight.pop(fid, None)
                self._handles.pop(fid, None)
                self._cond.notify_all()
                raise
        try:
            waited = time.perf_counter() - began
            if said:
                self.slot_wait_seconds += waited
                self.waits.append({"step": int(step), "seconds": round(waited, 3)})
                self.log(f"history writer: {self.describe(step)} went on after {waited:.0f} s")
            handle.timings["slot_wait_seconds"] = round(waited, 3)
            self._send({"op": "frame", "id": fid, "path": str(path)})
        except BaseException:
            self._release(handle)
            with self._cond:
                self._handles.pop(fid, None)
            raise
        return handle

    def _room_total(self) -> int | None:
        try:
            stat = os.statvfs(self.root)
            return int(stat.f_blocks * stat.f_frsize)
        except (OSError, AttributeError):
            return None

    def _room_free(self) -> float:
        try:
            stat = os.statvfs(self.root)
            return stat.f_bavail * stat.f_frsize / GIB
        except (OSError, AttributeError):
            return float("nan")

    def _wait_room(self, handle: FrameHandle, nbytes: int) -> None:
        """A field found no room in the map folder: wait, saying so once per frame, while other frames finish.

        THE BREAKAGE THIS PREVENTS (verify 1, 26 Nov 2026): the limit was measured from each call, and with no older
        frame in flight each call returned after one 2 s wait, so every field of every copy thread re-entered it, the
        limit never fired and the frame waited forever, printing about 4 lines a second. Now the frame's own wait
        clock (the time any of its fields waited) is held on the handle and the frame fails by name at the limit, and a
        frame that alone needs more than the whole folder fails at once."""
        limit = float(os.environ.get(ROOM_WAIT_ENVIRONMENT, "3600"))
        with self._cond:
            self._raise_if_failed(locked=True)
            # Only OLDER frames can finish before this one (the writer writes frames in order): waiting on a newer
            # one would never end.
            others = {fid for fid, held in self._in_flight.items()
                      if fid != handle.id and held.reserved_at < handle.reserved_at}
            total = self._room_total()
            needs = handle.map.bytes + int(nbytes)
            if not others and total is not None and needs > total:
                raise RuntimeError(f"history frame {self.describe(handle.step)}: needs at least {needs / GIB:.2f} GiB "
                                   f"of frame maps, more than all of {self.root} ({total / GIB:.2f} GiB); point "
                                   f"{ROOT_ENVIRONMENT} at a larger folder")
            now = time.perf_counter()
            if handle.room_waiters == 0:
                handle.room_since = now
            handle.room_waiters += 1
            if not handle.room_said:
                handle.room_said = True
                oldest, seconds = self._oldest()
                self.log(f"history writer behind: {self.describe(handle.step)} has no room in {self.root} for "
                         f"{nbytes / GIB:.2f} GiB ({self._room_free():.2f} GiB free); {len(self._in_flight)} frames "
                         f"in flight, oldest {oldest} for {seconds:.0f} s; waiting for room (at most {limit:.0f} s, "
                         f"{ROOM_WAIT_ENVIRONMENT})")
            try:
                while True:
                    waited = handle.room_waited + (time.perf_counter() - handle.room_since)
                    if waited >= limit:
                        raise RuntimeError(f"history frame {self.describe(handle.step)}: no room in {self.root} for "
                                           f"{nbytes / GIB:.2f} GiB after waiting {waited:.0f} s (limit {limit:.0f} s, "
                                           f"{ROOM_WAIT_ENVIRONMENT}); {self._room_free():.2f} GiB free there")
                    self._raise_if_failed(locked=True)
                    if others and not (others & set(self._in_flight)):
                        break          # a frame went durable and gave its pages back: try again
                    self._cond.wait(timeout=max(0.01, min(2.0, limit - waited)))
                    if not others:
                        break          # nothing of ours to wait for: try again (another program may free room)
            finally:
                handle.room_waiters -= 1
                if handle.room_waiters == 0:
                    handle.room_waited += time.perf_counter() - handle.room_since
                handle.timings["room_wait_seconds"] = round(handle.room_waited, 3)

    # --- the writer process --------------------------------------------------------------------------------------
    def _send(self, message: dict) -> None:
        with self._send_lock:
            try:
                pickle.dump(message, self._child.stdin, protocol=5)
                self._child.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:
                raise RuntimeError(f"history writer process is gone: {error}; "
                                   f"stderr: {' | '.join(self._stderr[-5:])}") from error

    def _drain_stderr(self) -> None:
        for line in iter(self._child.stderr.readline, b""):
            text = line.decode("utf-8", "replace").rstrip()
            self._stderr.append(text)
            del self._stderr[:-200]

    def _fail(self, error: BaseException, *, settled: bool = True) -> None:
        """Record the writer's failure. ``settled=False``: the dead writer's frames still hold their maps, and
        ``_raise_if_failed`` waits for ``_settled`` (set once they are released) before anyone is told."""
        with self._cond:
            if self._error is None:
                self._error = error
            if settled:
                self._settled.set()
            self._cond.notify_all()

    def _raise_if_failed(self, *, locked: bool = False) -> None:
        """Raise the writer's recorded failure, once a dead writer's frame maps are released. ``locked``: the caller
        holds ``_cond`` (the reader needs it to release them), so the wait releases it while it waits."""
        if self._error is not None:
            # THE BREAKAGE THIS PREVENTS (close 2, 27 Nov 2026, under load 90): a capture thread heard of a dead
            # writer between the error being recorded and the frames' maps being released, so its caller saw the
            # failure while up to frames-in-flight maps (37.6 GB each at 15 km L127) were still in tmpfs.
            deadline = time.monotonic() + 60
            if locked:
                while not self._settled.is_set() and time.monotonic() < deadline:
                    self._cond.wait(timeout=0.5)
            else:
                self._settled.wait(timeout=60)
            raise RuntimeError(f"history writer failed earlier: {self._error!r}") from self._error

    def _read(self) -> None:
        while True:
            try:
                message = pickle.load(self._child.stdout)
            except Exception as error:  # noqa: BLE001 - EOF, a dead pipe, or a reply this process cannot read
                if not isinstance(error, (EOFError, OSError)) and self._child.poll() is None:
                    self._child.kill()
                    self._child.wait()
                code = self._child.poll()
                with self._cond:
                    pending = [h for h in self._handles.values() if not h.future.done()]
                if pending or not self._closed:
                    failure = RuntimeError(f"history writer process ended (rc={code}, {type(error).__name__}) with "
                                           f"{len(pending)} frame(s) unfinished; stderr: {' | '.join(self._stderr[-8:])}")
                    self._fail(failure, settled=not pending)
                    # Each unfinished frame's map goes first. THE BREAKAGE THIS PREVENTS (verify 1, 26 Nov 2026): the
                    # handles left _in_flight with their maps kept, holding up to frames-in-flight frames in tmpfs
                    # (about 75 GB at 15 km L127) until another hex run swept them.
                    for handle in pending:
                        self._release(handle)
                        handle.durable.set()
                    # And its memory image (WOOF_HEX_HISTORY_DIRECT=image), up to the whole file in tmpfs.
                    from woof.hex.history_direct import sweep_images
                    sweep_images(pid=self._child.pid)
                    self._settled.set()
                    for handle in pending:
                        if not handle.future.done():
                            handle.future.set_exception(failure)
                    with self._cond:
                        self._cond.notify_all()
                return
            op = message.get("op")
            if op == "say":
                self.log(str(message.get("line")))
                continue
            handle = self._handles.get(message.get("id"))
            if op == "fault":
                self._fail(RuntimeError(f"history writer process fault: {message.get('error')}"))
                continue
            if handle is None:
                continue
            if op == "durable":
                handle.timings.update(message.get("timings") or {})
                handle.timings["reserve_to_durable_seconds"] = round(time.perf_counter() - handle.reserved_at, 3)
                handed = handle.timings.get("handover_at")
                if handed is not None:
                    handle.timings["handover_to_durable_seconds"] = round(time.perf_counter() - handed, 3)
                self._release(handle)
            elif op == "done":
                handle.timings.update(message.get("timings") or {})
                handle.timings["reserve_to_done_seconds"] = round(time.perf_counter() - handle.reserved_at, 3)
                value = message.get("value")
                if isinstance(value, dict):
                    value = {**value, "deflate": message.get("deflate"),
                             "pipeline": {k: v for k, v in handle.timings.items() if k != "handover_at"}}
                self._release(handle)
                handle.future.set_result(value)
                self._handles.pop(handle.id, None)
            elif op == "failed":
                error = message.get("error")
                if not isinstance(error, BaseException):
                    error = RuntimeError(str(error))
                error.add_note(f"history writer traceback:\n{message.get('traceback', '')}")
                self._release(handle)
                self._fail(error)
                handle.future.set_exception(error)
                self._handles.pop(handle.id, None)

    def _release(self, handle: FrameHandle) -> None:
        with self._cond:
            if handle.id in self._in_flight:
                self._in_flight.pop(handle.id)
                self.last_frame_bytes = max(self.last_frame_bytes, handle.map.bytes)
                handle.timings["map_bytes"] = handle.map.bytes
                handle.map.release()
                handle.durable.set()
                if self.bound_said is None and self.last_frame_bytes:
                    bound = self.memory_bound()
                    self.bound_said = (f"history output memory bound: {self.frames_in_flight} frames x "
                                       f"{self.last_frame_bytes / GIB:.1f} GiB + {ENCODER_BYTES / GIB:.0f} GiB encoder + "
                                       f"{WIRE_BYTES_PER_REMOTE_HOST / GIB:.0f} GiB x {self.remote_hosts} remote host(s)"
                                       + (f" + {self._direct_bytes() / GIB:.1f} GiB direct writes"
                                          if self._direct_bytes() else "") + " = "
                                       f"{bound / GIB:.1f} GiB")
                    self.log(self.bound_said)
            self._cond.notify_all()

    # --- samples -------------------------------------------------------------------------------------------------
    def sample(self) -> dict[str, Any]:
        with self._cond:
            maps = self._map_bytes()
            in_flight = len(self._in_flight)
        self.peak_map_bytes = max(self.peak_map_bytes, maps)
        return {"writer_rss_bytes": _status_bytes(self._child.pid, "VmRSS"),
                "writer_hwm_bytes": _status_bytes(self._child.pid, "VmHWM"),
                "writer_cpu_seconds": _process_cpu_seconds(self._child.pid),
                "map_bytes": maps, "frames_in_flight": in_flight,
                "rank0_rss_bytes": _status_bytes(os.getpid(), "VmRSS"),
                "rank0_cpu_seconds": _process_cpu_seconds(os.getpid())}

    def _sample(self) -> None:
        from woof.hex import time_ledger
        quiet = 0
        while not self._sampler_stop.wait(self._sample_seconds):
            row = self.sample()
            quiet = 0 if row["frames_in_flight"] else quiet + 1
            if quiet > 1:
                continue       # one row after the last frame, then quiet until the next
            self.samples += 1
            try:
                time_ledger.emit("forecast.output.history.sample", attrs=row)
            except Exception:  # noqa: BLE001 - a sample never stops the forecast
                pass

    # --- the end ---------------------------------------------------------------------------------------------------
    def close(self) -> None:
        if self._closed:
            return
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        try:
            self._send({"op": "close"})
        except RuntimeError:
            pass
        try:
            self._child.stdin.close()
        except OSError:
            pass
        try:
            self._child.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self._child.kill()
            self._child.wait()
        self._reader.join(timeout=60)
        self._stderr_thread.join(timeout=10)
        for stream in (self._child.stdout, self._child.stderr):
            try:
                stream.close()
            except (OSError, ValueError):
                pass
        self._sampler_stop.set()
        if self._sampler is not None:
            self._sampler.join(timeout=10)
        self._hash_pool.shutdown(wait=True)

    def receipt(self) -> dict[str, Any]:
        return {"schema": SCHEMA, "writer_process": {k: v for k, v in self.bound.items() if k != "op"},
                "frames_in_flight": self.frames_in_flight, "map_root": str(self.root),
                "map_bound_bytes": self.map_bound, "peak_map_bytes": self.peak_map_bytes,
                "direct_route": self.direct_route,
                "frame_bytes": self.last_frame_bytes, "memory_bound_bytes": self.memory_bound(),
                "memory_bound_line": self.bound_said, "slot_wait_seconds": round(self.slot_wait_seconds, 3),
                "waits": list(self.waits), "samples": self.samples}


if __name__ == "__main__":
    raise SystemExit(_serve())
