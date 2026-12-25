"""The start-time maps, drawn the moment the forecast writes its first history frame.

THE BREAKAGE THIS PREVENTS: the global and variable-resolution doors rendered their maps only after the whole forecast
(`forecast --no-products`, then `products`), so the first map of a 24 h run waited for all 24 hours to integrate.
On 2026-10-23 the 60 km globe wrote its f000 frame 20 s into the forecast stage and
the f000 maps take 13 s to draw (71 pictures, all views); the run's first map still came only after the forecast
and the full products pass.

The forecast door lists each finished frame in ``history-ready.jsonl`` (its path, step and time, written after the
frame's durable sidecar), or, on an executor that keeps no such list, writes the sidecar itself (the variable-
resolution door's: 2026-10-23 its first look waited for a list that never came). FirstLook waits for the first, then draws that one frame with the products door in
a CPU-only process of its own, into the same tree and case the full products stage writes (same file names, so the
full pass replaces them with identical pictures). The cards are never touched; a forecast that ends without a frame
ends the wait. Nothing here can fail the run: a failed first look is reported, and the full pass draws every frame.

Every draw starts with no visible card (``card_lease.CPU_ONLY``), so the renderer fills its rasters on the CPU. THE
BREAKAGE THIS PREVENTS (woof hex 0.7.11 zoom globe, 60 km with a 30 km CONUS box, one RTX 5090, 18 Dec 2026): the
draws inherited the door's card and the renderer opened a CUDA context in each for its raster fills (542 MiB a draw on
the card, 2,154 MiB with four at once, none of it in the forecast's admission), so a door could not give its card
back at the forecast's end while the draws of the last hours were still running.

Then every later hour, the same way. THE BREAKAGE THIS PREVENTS (a hex global 60 km 24 h
run on woof hex 0.4.4, 2026-10-24): the first look rendered f000 only, so f000 reached the site 62.5 s into the
forecast, then nothing for 3 min, then f001-f024 together after the forecast and the full pass; a 10-day run would hold
every hour after f000 for the whole forecast. After f000 the thread follows the same list and draws each frame the
forecast closes the moment it is closed, one frame per draw and several draws at once (as many as the host's memory
and cores carry, ``live_slots``), so the drawing keeps level with a forecast on many cards; when the forecast ends
(``finish``) the frames it closed last are drawn the same way before the full pass begins. These draws run at low CPU
priority, carry the hour's soundings and the meteogram so far (0.7.13 drew them after the whole forecast), and draw no
windowed map (those need the whole series): the full pass draws those.
Each draw has its own scratch, so draws never share one; the files several draws share in the tree (a view's
georeference and receipts, the case's manifest and index) are written whole and merged under a lock (render_door).
The thread records what it rendered in ``live-frames.json`` beside the forecast folder, which also tells a host (the WOOF
worker) that the door draws every hour itself.

The receipt also lets the full pass skip what is already drawn (``products --live-frames``). THE BREAKAGE THIS
PREVENTS (hex global 60 km 24 h, 2026-10-24): with every hour drawn live, the full pass still redrew all 25
frames' maps after the forecast (81 s), so the run's "done" came no sooner. The receipt names each frame drawn with
exit 0 (its size and mtime, so a frame the forecast rewrote is drawn again), the tree and case it went into, and the
products the draws made; the full pass then draws only the whole-run maps (windowed products), the frames no live
draw took, and the point pictures.

An ensemble runs one first look per member (``global_ensemble``). THE BREAKAGE THIS PREVENTS (a hex
global-120km ensemble, 2 members, GFS 2026-10-24 00Z, 6 h): the ensemble door ran no first look, so
no member's map existed until the forecast and every member's full products pass had ended, and all 610 maps reached
the site at the end. Members of one resident group share a forecast parent folder, so each member's look names its own
``receipt`` and ``log``; a ``gate`` shared by the members' looks bounds how many live draws run at once on the host.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

from .card_lease import CPU_ONLY
from .point_products import LIVE_POINT_SERIES_ENV

READY = "history-ready.jsonl"
DURABLE = "*history.*.nc.durable.json"
LIVE_RECEIPT = "live-frames.json"
#: The CPU priority (nice) the live draws after the first run at: the forecast is on the card.
LIVE_NICE = int(os.environ.get("WOOF_HEX_LIVE_FRAMES_NICE", "10"))
#: WOOF_HEX_LIVE_FRAMES=0 draws f000 only, as 0.4.4 did.
LIVE_ON = os.environ.get("WOOF_HEX_LIVE_FRAMES", "1") != "0"
#: Live draws in flight at once: ``auto`` (default) sizes it from the host (:func:`live_slots`); a number fixes it.
LIVE_SLOTS = os.environ.get("WOOF_HEX_LIVE_FRAMES_SLOTS", "auto")
#: Host memory one live draw (one frame, its views side by side) is budgeted, as a multiple of the frame's history
#: file. MEASURED: see the module's live-draw measurement note (RTX 5090, Arizona zoom globe, 550 km core).
LIVE_DRAW_MEMORY_FACTOR = 20.0
#: Cores one live draw keeps busy on average (measured beside the factor above).
LIVE_DRAW_CORES = 4
#: The share of the host's available memory live draws in flight may plan on (the forecast holds the rest).
LIVE_MEMORY_SHARE = 0.5
#: The run's import gate (ImportGate): a folder the live draws after the first look share, named to each draw in
#: LIVE_IMPORT_GATE_ENV. WOOF_HEX_LIVE_IMPORT_GATE=0 keeps the draws ungated and the floor as it was.
LIVE_IMPORT_GATE_ENV = "WOOF_HEX_IMPORT_GATE"
LIVE_IMPORT_GATE = os.environ.get("WOOF_HEX_LIVE_IMPORT_GATE", "1") != "0"
#: Live draws at least, once the forecast has ended and the import gate is on (FirstLook._floor).
LIVE_FLOOR_AFTER_FORECAST = 2
#: What a view's converter, import or render is planned at before one of its kind has been measured in this run
#: (products_door.RENDERER_MEMORY_BYTES, the renderer's own floor).
GATE_DEFAULT_PEAK = 12 * 1024 ** 3
#: The children the gate holds (render_door._run's log prefixes). Every view's are held, the core's included; the core
#: views go first (CORE_VIEWS, rank 0): a child of another view does not start while a core child waits.
GATE_PREFIXES = ("CONVERT", "CATALOG", "RENDER")
CORE_VIEWS = ("refined-core",)
GATE_POLL_SECONDS = 1.0


def _share(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError:
        return default
    return value if 0.0 < value <= 1.0 else default


#: THE HOST-MEMORY BUDGET (ImportGate): one per host, shared by every woof hex process on it through files (the live
#: draws' core and rest parts beside the forecast, the products pass, the WOOF worker's products retry). Three lines,
#: each a share of the host's memory in use (MemTotal less MemAvailable):
#:   target: steps side by side keep the host under it (the run's planned peak);
#:   hard:   one step with no other beside it may take the host up to it, and a step whose measured need is more than
#:           the host can give under it (with every other step done) is refused by name, or split where it can be;
#:   stop:   a running step grown past what it was admitted at is stopped when the host passes it.
#: THE BREAKAGE THIS PREVENTS (a site run, hex zoom globe, 3 km core r 230 km on 48 km, 297,474 cells, 11
#: views, 72 h, one RTX PRO 6000, 16 cores, 124.8 GiB host, woof hex 0.7.8, 18 Dec 2026): the gate admitted any child
#: when no other held a slot, so the global view's windowed catalog, measured at 116.5 GiB, started alone with 112.8
#: GiB available and was killed; the core part's catalog ran outside the gate and was killed in every core part from
#: f057; the products pass ran 8 views side by side and three series catalogs at once, and the worker's retry 8
#: converters at once (114 GiB together); the host peaked at 124.47 of 124.8 GiB and thousands of maps were lost.
BUDGET_TARGET = _share("GPUWM_HEX_HOST_BUDGET_TARGET", 0.70)
BUDGET_HARD = max(BUDGET_TARGET, _share("GPUWM_HEX_HOST_BUDGET_HARD", 0.90))
BUDGET_STOP = max(BUDGET_HARD, _share("GPUWM_HEX_HOST_BUDGET_STOP", 0.95))
#: WOOF_HEX_HOST_BUDGET=0: the products pass runs its children outside the budget, as before (the live draws' gate
#: has its own switch, WOOF_HEX_LIVE_IMPORT_GATE). GPUWM_HEX_HOST_BUDGET_STOP=1 never stops a running step.
BUDGET_ON = os.environ.get("WOOF_HEX_HOST_BUDGET", "1") != "0"
#: Where the budget's holders are: this folder, else one folder per user in /dev/shm (every process on the host),
#: else the run's own gate folder. The measured peaks are the run's own (its gate folder), whatever the holders' folder.
BUDGET_DIR_ENV = "WOOF_HEX_HOST_BUDGET_DIR"
BUDGET_PEAKS = "budget-peaks.json"
#: A step whose measured need is over what the host can give is refused once that has held this long (the host's use
#: outside the budget moves: a history being written), or at once when it is over the hard line of the whole host.
BUDGET_REFUSE_AFTER_S = 20.0
#: A waiter of the same rank that has waited this long goes before a newcomer, so a step that needs the host to itself
#: is not kept waiting for ever by a stream of small ones.
BUDGET_FAIR_S = 30.0
#: A running step is over what it was admitted at past this factor and slack (the stop line acts only then).
BUDGET_STOP_FACTOR = 1.10
BUDGET_STOP_SLACK = 512 * 1024 ** 2
#: The frame counts kept per step kind in the peaks file (the largest).
BUDGET_KEEP_POINTS = 64
#: A live part that draws only the products the release added (WOOF_HEX_LIVE_ADDED=only) yields at the gate to every
#: other part: its children start only while no other child waits.
LIVE_ADDED_ENV = "WOOF_HEX_LIVE_ADDED"

#: THE FORECAST'S ROOM. THE BREAKAGE THIS PREVENTS (hex zoom 600 km on 62 GB host, 2026-12-18: a 96 -> 3 km zoom globe,
#: 256,130 cells, 600 km core, hrrrv5 + Grell-Freitas, dt 20 s, on a cloud machine, 8 vCPU, 62 GB host, no swap,
#: woof hex 0.7.12 candidate): at forecast hour 4 the kernel killed both the live renderer (rw_wrfbatch, 23.5 GB
#: resident) and the forecast itself (16 GB + 5.7 GB shared memory). The budget read the host's available memory as if
#: nothing outside it would grow, admitted a step alone up to its hard line (90 % of the host) beside the running
#: forecast, planned the view's first import at the 12 GiB default (it measures 20-23.5 GB on this shape: the global view
#: on the 1800 x 901 grid of its picture, 55 levels), and rendered the f000 first look outside the budget altogether.
#: Every first-look draw now names the forecast it runs beside (BESIDE_FORECAST_ENV); the first look keeps the
#: forecast's own resident memory host-wide (forecast-<pid>.json in the budget's holders folder, every
#: FORECAST_SAMPLE_S s), and while a forecast runs the budget keeps its growth free (forecast_growth) and admits a live
#: step only under the target line: one that does not fit there is drawn with fewer import threads where that fits, else
#: deferred to the products pass after the forecast with one line naming why, never started.
BESIDE_FORECAST_ENV = "WOOF_HEX_BESIDE_FORECAST"
FORECAST_FILE_PREFIX = "forecast-"
#: How often the first look measures the forecast, and how old a measurement may be before the budget ignores it (a
#: first look that died without removing its file stops protecting a forecast that is gone).
FORECAST_SAMPLE_S = 5.0
FORECAST_FRESH_S = 60.0
#: The growth a running forecast is kept room for: past the most it has held, this share of it, and never less than
#: FORECAST_GROWTH_FLOOR (a zoom globe's forecast holds level after its first minutes: 24.7-25.2 GiB for 72 h in
#: one such run's 10 s samples, 18 Dec 2026).
FORECAST_GROWTH_SHARE = 0.10
FORECAST_GROWTH_FLOOR = 1024 ** 3
#: What the kernel's out-of-memory killer weighs a live draw at (/proc/self/oom_score_adj, the most there is): if the
#: host still runs out, the kernel takes a draw, never the forecast (a draw the products pass draws again).
LIVE_OOM_SCORE_ADJ = 1000
#: The deferrals the live parts write (products_door) and the first look carries into live-frames.json's "deferred".
DEFERRED_FILE = "deferred.jsonl"

#: WHAT ONE FRAME'S IMPORT HOLDS (rw_wrfbatch --list-products --save-import, the CATALOG step), per 3-D grid point of its
#: converted frame, at IMPORT_REFERENCE_THREADS threads or more, before an import of its kind has been measured in this
#: run: the step is priced from its frame's shape, not at GATE_DEFAULT_PEAK. MEASURED (18 Dec 2026, woof hex
#: 0.7.12's pinned renderer 6ae2402b, a 55-level frame converted onto the WN2 zoom's view grids, the live draws' product
#: lists): the global view, 1800 x 901 x 55 points, 20,283 MiB at 8 threads (238 bytes a point; 23.5 GB on the hrrrv5 box
#: frame); the context view, 1400 x 981 x 55, 16,152 MiB (224); 900 x 451 x 55, 4,950-5,235 MiB, 16 threads 5,088;
#: 600 x 301 x 55, 2,258 MiB. Priced at 270 bytes a point, the box's frame with a margin.
IMPORT_BYTES_PER_POINT = 270
IMPORT_BASE_BYTES = 512 * 1024 ** 2
IMPORT_REFERENCE_THREADS = 8
#: An import's peak at fewer threads, as a share of its peak at IMPORT_REFERENCE_THREADS or more: the import computes its
#: product groups side by side on its thread pool, each with its own working set. MEASURED (same frames): the global
#: view at 1800 x 901 x 55, 20,283 / 15,642 / 14,503 MiB at 8 / 4 / 2 threads in 23.9 / 25.6 / 37.7 s; at 900 x 451 x 55,
#: 5,235 / 3,859 / 3,669 / 3,626 MiB at 8 / 4 / 2 / 1. A count between two listed takes the larger share.
IMPORT_THREAD_SHARE = ((1, 0.70), (2, 0.72), (4, 0.78), (IMPORT_REFERENCE_THREADS, 1.0))
#: A LARGE FRAME (over IMPORT_WHOLE_BYTES at IMPORT_FIELD_BYTES a point) is imported in bands of rows, one frame at a time,
#: by the renderer of gpuwm 3.0.20 (rw-wrfbatch's row_bands, the same two figures): it holds one band's 3-D fields and the
#: finished planes of the hour, so it is priced by its columns. MEASURED (22 Dec 2026, a whole-globe view of
#: 1600 x 801 x 55 points, 225 fields): 6.0 GiB for one hour and 6.3 for two, where the import that held a frame took
#: 18.3 to 19.2.
#: THE BREAKAGE THIS PREVENTS (3 km moving region of 38,802 cells, 22 Dec 2026): the whole-globe view's import of two hours
#: was priced at 37.7 GB, started all the same because no other step was held, and the host ran out of memory.
IMPORT_FIELD_BYTES = 352
IMPORT_WHOLE_BYTES = 4 * 1024 ** 3
IMPORT_BAND_BYTES = 2 * 1024 ** 3
IMPORT_HOUR_BYTES_PER_COLUMN = 3600
#: Such an import is a kind of its own (import_kind), priced, kept and planned at one figure whatever its threads, and
#: never run on fewer to fit: the band's size bounds it, not the products computed side by side. MEASURED (22 Dec 2026):
#: 5.6 GiB on 2 and on 4 threads and 6.0 on 12 at 1600 x 801 x 55; 3.13, 3.14 and 3.22 GB on 1, 2 and 4 at 1152 x 576 x 40.
#: THE BREAKAGE THIS PREVENTS: with IMPORT_THREAD_SHARE a first import on 4 threads that held 5.6 GiB was kept as 7.2,
#: and every later one of the view was refused on a host that had 6.1 for it.
IN_BANDS = "-IN-BANDS"
#: The fewer import threads a live import tries, in order, before it is deferred (two take half again as long as four).
IMPORT_FEWER_THREADS = (4, 2)
#: The 3-D dimensions of a converted (wrfout-shaped) frame.
FRAME_DIMENSIONS = ("west_east", "south_north", "bottom_top")

#: Draws above that floor while the host has room for one more: the cores nothing but the comparison sheets (nice 15
#: and below) is using, and the memory one draw has been seen to take. THE BREAKAGE THIS PREVENTS (WOOF proof
#: the recorded run, a 24 h 128 -> 2 km zoom globe with 15-minute maps on a 16-core one-card box, 2026-11-15): the
#: floor was 4 draws (16 cores / 4, and half the memory at 20 history files a draw), the forecast ended after 44 min
#: with 22 of 97 frames drawn, and the other 75 took 2 h 37 min more at the same pace as beside the forecast (about
#: 125 s a frame), with the card idle: the four draws did not use the cores the forecast gave back.
#: WOOF_HEX_LIVE_FRAMES_ADAPT=0 keeps the floor alone; a fixed WOOF_HEX_LIVE_FRAMES_SLOTS does too.
LIVE_ADAPT = os.environ.get("WOOF_HEX_LIVE_FRAMES_ADAPT", "1") != "0"
#: Idle cores (over the last LIVE_ROOM_WINDOW s) one more draw needs, and how often one more may start: each new
#: draw's load is seen before the next is started.
LIVE_ROOM_CORES = float(os.environ.get("WOOF_HEX_LIVE_ROOM_CORES", "2"))
LIVE_ROOM_EVERY = float(os.environ.get("WOOF_HEX_LIVE_ROOM_EVERY_S", "20"))
LIVE_ROOM_WINDOW = 15.0
#: Processes at this nice or above do not count as busy: they give way to the draws (the comparison sheets, nice 15).
LIVE_ROOM_NICE = 15
#: The host memory kept free whatever the draws need (a share of the total: what the budget's target line leaves),
#: and the margin on a draw's measured peak.
LIVE_MEMORY_RESERVE = 1.0 - BUDGET_TARGET
LIVE_DRAW_PEAK_MARGIN = 1.3


def _cores() -> int:
    """The cores this process may run on (its CPU affinity), else the host's count: what the floor (live_slots) and
    each draw's thread share (_live_draw_threads) are both sized on. THE BREAKAGE THIS PREVENTS (keep-pace measurement,
    test host, 9 Dec 2026, hex-region r600 on woof hex 0.7.6 held to 8 of the host's 24 cores): the floor counted the
    host's 24 cores (6 draws) and the share the process's 8, so each draw after the first look ran on 8 // 6 = 1
    thread and took 5.5 s, against 2.0 s for the same draws on 8 threads."""
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available_memory_bytes() -> int | None:
    """``MemAvailable`` from ``/proc/meminfo``, held to this process's memory cgroup (_meminfo); ``None`` where
    neither can be read."""

    return _meminfo()[1]


def live_slots(frame_bytes: int, *, available: int | None = None, cpus: int | None = None,
               setting: str | None = None) -> int:
    """Live draws in flight at once, from the host: half of its available memory at
    :data:`LIVE_DRAW_MEMORY_FACTOR` history files a draw, and :data:`LIVE_DRAW_CORES` cores a draw. One where the
    memory cannot be read (a guess that is too high is an out-of-memory kill beside the forecast)."""

    setting = LIVE_SLOTS if setting is None else setting
    if str(setting).strip().lower() != "auto":
        try:
            return max(1, int(setting))
        except (TypeError, ValueError):
            return 1
    if available is None:
        available = available_memory_bytes()
    if available is None or frame_bytes <= 0:
        return 1
    cpus = cpus or _cores()
    by_memory = int(LIVE_MEMORY_SHARE * available // max(1.0, LIVE_DRAW_MEMORY_FACTOR * frame_bytes))
    by_cores = cpus // LIVE_DRAW_CORES
    return max(1, min(by_memory, by_cores))


#: The frames, joined by os.pathsep, over which a core-lane part draws its hour's windowed maps (products_door).
LIVE_SERIES_ENV = "WOOF_HEX_LIVE_SERIES"
#: In live-frames.json's windowed_live_views: every view a "rest" part draws (all but refined-core).
REST_VIEWS = "rest-part-views"


def closed_frames(forecast: Path) -> list[Path]:
    """Every frame the forecast has closed, in the order it closed them: its history-ready list, else the frames whose
    durable sidecar names their full size."""
    out: list[Path] = []
    try:
        for line in (forecast / READY).read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("path") and Path(row["path"]) not in out:
                out.append(Path(row["path"]))
    except OSError:
        pass
    if out:
        return out
    for sidecar in sorted(forecast.glob(DURABLE)):
        frame = sidecar.with_name(sidecar.name[: -len(".durable.json")])
        try:
            if frame.stat().st_size == int(json.loads(sidecar.read_text(encoding="utf-8"))["bytes"]):
                out.append(frame)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


#: Threads each live draw after the first look runs (RAYON_NUM_THREADS): "auto" the host's cores over the draws
#: in flight at the floor (live_slots), "0" every core (the renderer's own default, as before). THE BREAKAGE THIS
#: PREVENTS (a recorded run, a 24 h 128 -> 2 km zoom globe on a 16-core one-card box, 2026-11-16):
#: four draws each ran three views side by side on every core, about 100 runnable threads on 16 cores (load average
#: 93-98) the whole run, so a one-core job beside them (the live 3D pack) got almost nothing.
LIVE_DRAW_THREADS = os.environ.get("WOOF_HEX_LIVE_DRAW_THREADS", "auto")


def _live_draw_threads(slots) -> dict:
    """The environment one live draw adds for its share of the cores (LIVE_DRAW_THREADS): {} for every core."""
    setting = str(LIVE_DRAW_THREADS).strip().lower()
    if setting == "auto":
        threads = max(1, _cores() // max(1, int(slots or 1)))
    else:
        try:
            threads = int(setting)
        except ValueError:
            return {}
    return {"RAYON_NUM_THREADS": str(threads)} if threads > 0 else {}


def _host_meminfo() -> tuple[int | None, int | None]:
    """(MemTotal, MemAvailable) in bytes from /proc/meminfo (Windows: what it answers); None for each it does not give."""
    if sys.platform == "win32":
        from .windows_host import host_memory
        return host_memory()
    total = available = None
    try:
        with open("/proc/meminfo", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
                elif line.startswith("MemAvailable:"):
                    available = int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return total, available


#: A memory cgroup limit at or above this is no limit (cgroup v1 writes about 2**63 for "none").
_CGROUP_NO_LIMIT = 1 << 60


def _read_int(path: Path) -> int | None:
    try:
        text = path.read_text(encoding="ascii", errors="replace").strip()
    except OSError:
        return None
    try:
        return int(text)
    except ValueError:
        return None   # "max": no limit


def _stat_value(path: Path, names: tuple[str, ...]) -> int:
    """The first of ``names`` a memory.stat file gives, 0 when it gives none."""
    found: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="ascii", errors="replace").splitlines():
            key, _, value = line.partition(" ")
            if key in names:
                found[key] = int(value)
    except (OSError, ValueError):
        return 0
    return next((found[name] for name in names if name in found), 0)


def cgroup_memory(proc_cgroup: str | Path = "/proc/self/cgroup",
                  root: str | Path = "/sys/fs/cgroup") -> tuple[int | None, int | None]:
    """(limit, available) of the tightest memory cgroup this process runs in, from its own cgroup up to the root:
    cgroup v2 ``memory.max`` and ``memory.current``, v1 ``memory.limit_in_bytes`` and ``memory.usage_in_bytes``;
    available is the limit less what the cgroup holds that the kernel cannot reclaim (its inactive file pages can be).
    (None, None) where no cgroup limits this process. THE BREAKAGE THIS PREVENTS: /proc/meminfo names the whole
    machine, so inside a container or a systemd scope with a memory limit (a rented container box, a node pool's
    scope) the budget planned on memory the cgroup will never give, and the cgroup's own out-of-memory killer took the
    forecast."""
    root = Path(root)
    try:
        lines = Path(proc_cgroup).read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return None, None
    folders: list[tuple[Path, str, str, tuple[str, ...]]] = []
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        hierarchy, controllers, path = parts
        if hierarchy == "0" and controllers == "":
            base, limit, usage, stat = root, "memory.max", "memory.current", ("inactive_file",)
        elif "memory" in controllers.split(","):
            base, limit, usage, stat = root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", (
                "total_inactive_file", "inactive_file")
        else:
            continue
        folder = base.joinpath(*[p for p in path.strip().split("/") if p])
        while True:
            folders.append((folder, limit, usage, stat))
            if folder == base or base not in folder.parents:
                break
            folder = folder.parent
    best: tuple[int | None, int | None] = (None, None)
    for folder, limit_name, usage_name, stat_names in folders:
        limit = _read_int(folder / limit_name)
        if limit is None or limit <= 0 or limit >= _CGROUP_NO_LIMIT:
            continue
        usage = _read_int(folder / usage_name) or 0
        held = max(0, usage - _stat_value(folder / "memory.stat", stat_names))
        available = max(0, limit - held)
        if best[1] is None or available < best[1]:
            best = (limit, available)
    return best


def _meminfo() -> tuple[int | None, int | None]:
    """(total, available) in bytes the host budget plans on: /proc/meminfo's MemTotal and MemAvailable, each held to the
    tightest memory cgroup this process runs in (cgroup_memory); None for each nothing gives."""
    total, available = _host_meminfo()
    limit, room = cgroup_memory()
    if limit is not None:
        total = limit if total is None else min(total, limit)
        available = room if available is None else min(available, room)
    return total, available


_STEP_FOLDER = None


def _step_folder(command):
    """(view, part) of the render-<view>[-series|-windowed|-rest][-standard] folder a command works in, or None."""
    import re

    global _STEP_FOLDER
    if _STEP_FOLDER is None:
        _STEP_FOLDER = re.compile(r"[/\\]render-([a-z0-9-]+?)((?:-series|-windowed|-rest)?(?:-standard)?)[/\\]")
    found = _STEP_FOLDER.search(" ".join(str(part) for part in command))
    return None if found is None else (found.group(1), found.group(2) or "")


def gated_view(command) -> str | None:
    """The view a converter, import or render command works for (its render-<view> folder), or None when the gate
    does not hold it (no such folder). The core views are held too, first in line (step_kind's rank 0)."""
    found = _step_folder(command)
    return None if found is None else found[0]


def core_view(view: str) -> bool:
    return any(view == name or view.startswith(name + "-") for name in CORE_VIEWS)


def step_frames(command) -> int:
    """The frames one command works on: the converter's --history files, the renderer's converted frames."""
    parts = [str(part) for part in command]
    count, history = 0, False
    for part in parts[1:]:
        if part.startswith("--"):
            history = part == "--history"
            continue
        if history or Path(part).name.startswith("wrfout"):
            count += 1
    return max(1, count)


def step_kind(command, log_prefix: str) -> tuple[str, int, int] | None:
    """(key, rank, frames) of a gated command, or None: the key is the view, '/series' for a windowed or series
    import (live core-lane windows and the products pass's whole-run maps share one incremental store a view, so one
    kind), and the log prefix; rank 0 for a core view, 1 for the others."""
    found = _step_folder(command)
    if found is None:
        return None
    view, part = found
    series = "/series" if part.startswith(("-series", "-windowed")) else ""
    # The standard set a view falls back to on a host that cannot hold the full one is its own kind of step.
    standard = "/standard" if part.endswith("-standard") else ""
    return f"{view}{series}{standard}:{log_prefix}", (0 if core_view(view) else 1), step_frames(command)


def _gib(value) -> str:
    return f"{(value or 0) / 2 ** 30:.1f}G"


#: A step kind grows with its frames only where its last BUDGET_GROWTH_STEPS measured counts each held more than this
#: share over the one before: then a count beyond them is planned on that growth. A single jump (a storm named, a
#: window widened), or a flat step, holds at its largest peak instead.
BUDGET_GROWTH_SHARE = 1.05
BUDGET_GROWTH_STEPS = 2


def predicted_need(points: dict, frames: int, total: int | None = None) -> tuple[int | None, str]:
    """The memory one step of ``frames`` frames is planned at, from what steps of its kind measured in this run
    ({frames: peak}): the peak measured at that many frames or at the next count above it, never less than any measured
    at fewer. Beyond the last count measured: where the last counts grew step after step (BUDGET_GROWTH_STEPS steps,
    each over BUDGET_GROWTH_SHARE), the line through the last two, or within one step of them their growth when that is
    more (a step whose memory doubles a frame is planned at double its last peak, not at its last peak); otherwise the
    largest peak measured (a flat step, or one that jumped once, is not extrapolated). (None, why) when the kind has
    never been measured here."""
    pts = sorted((int(n), int(p)) for n, p in (points or {}).items() if int(p) > 0)
    if not pts:
        return None, "not measured yet"
    frames = max(1, int(frames))
    floor = max([p for n, p in pts if n <= frames] or [0])
    above = [(n, p) for n, p in pts if n >= frames]
    if above:
        n, p = above[0]
        need = max(floor, p)
        return need, f"measured {_gib(need)} at {n} frame{'s' if n != 1 else ''}"
    n2, p2 = pts[-1]
    last = pts[-(BUDGET_GROWTH_STEPS + 1):]
    growing = len(last) == BUDGET_GROWTH_STEPS + 1 and all(
        b > BUDGET_GROWTH_SHARE * a for (_, a), (_, b) in zip(last, last[1:]))
    if not growing:
        return floor, f"measured {_gib(floor)} at most, {n2} frame{'s' if n2 != 1 else ''} the most measured"
    n1, p1 = pts[-2]
    need = p2 + (p2 - p1) / (n2 - n1) * (frames - n2)
    how = "on the line through them"
    if frames - n2 <= n2 - n1:
        grown = p2 * (p2 / p1) ** ((frames - n2) / (n2 - n1))
        if grown > need:
            need, how = grown, f"growing {p2 / p1:.1f}x a step"
    if total:
        need = min(need, 4.0 * total)   # past the whole host either way: the figure only names how far
    need = int(max(need, floor))
    return need, (f"measured {_gib(p1)} at {n1} and {_gib(p2)} at {n2} frames, {how}: {_gib(need)} at {frames}")


def budget_holders(run_folder) -> Path:
    """The folder of the host budget's holders (BUDGET_DIR_ENV, else /dev/shm per user, else the run's gate folder)."""
    named = os.environ.get(BUDGET_DIR_ENV, "").strip()
    if named:
        return Path(named)
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return shm / f"gpuwm-hex-host-budget-{getattr(os, 'getuid', lambda: 0)()}"
    return Path(run_folder)


def budget_slots() -> int:
    """Steps the budget holds at once at the most: the host's cores (8 at the least); memory decides below that."""
    return max(8, os.cpu_count() or 1)


class StepRefused(RuntimeError):
    """A step the host budget does not run: its measured need is more than the host can give it, or it grew past what
    it was admitted at while the host passed the stop line and was stopped. The words name the step, its need and the
    host's figures."""


class StepDeferred(StepRefused):
    """A live step the host budget does not run beside the running forecast (see BESIDE_FORECAST_ENV): its need does not
    fit under the target line with the forecast's room kept, at any import thread count tried. The products pass draws it
    after the forecast; the words name the step, its need, the forecast's figures and the breakage."""


def beside_forecast(environ=None) -> bool:
    """Whether this process draws beside a running forecast (the first look's draws set BESIDE_FORECAST_ENV)."""
    return (os.environ if environ is None else environ).get(BESIDE_FORECAST_ENV, "") == "1"


def yield_to_the_forecast(path: str = "/proc/self/oom_score_adj") -> bool:
    """A live draw's process asks the kernel to take it, not the forecast, if the host runs out of memory: its
    oom_score_adj at LIVE_OOM_SCORE_ADJ, which its converters and renderers inherit (raising one's own needs no
    privilege). True when set. THE BREAKAGE THIS PREVENTS (hex zoom 600 km on 62 GB host, 2026-12-18, see
    BESIDE_FORECAST_ENV): the kernel killed the forecast beside the renderer that took its memory."""
    try:
        with open(path, "w", encoding="ascii") as stream:
            stream.write(str(LIVE_OOM_SCORE_ADJ))
        return True
    except OSError:
        return False


def import_share(threads: int | None) -> float:
    """An import's peak at ``threads`` threads as a share of its peak at IMPORT_REFERENCE_THREADS or more."""
    threads = max(1, int(threads or IMPORT_REFERENCE_THREADS))
    for count, share in IMPORT_THREAD_SHARE:
        if threads <= count:
            return share
    return 1.0


def step_threads(env=None) -> int:
    """The threads a renderer child runs its pool on: RAYON_NUM_THREADS in its environment, else the cores this
    process may use."""
    try:
        value = int(str((os.environ if env is None else env).get("RAYON_NUM_THREADS", "")).strip() or 0)
    except ValueError:
        value = 0
    return value if value > 0 else _cores()


def threaded_kind(key: str) -> bool:
    """A step kind whose peak follows its thread count (IMPORT_THREAD_SHARE): an import."""
    return key.endswith(":CATALOG")


def import_kind(key: str, command) -> str:
    """The step kind of an import ``command``: ``key``, or its own kind (IN_BANDS) where the renderer takes its frames in
    bands of rows."""
    if not threaded_kind(key):
        return key
    points = [columns * levels for columns, levels in import_sizes(command)]
    return key + IN_BANDS if points and in_bands(max(points)) else key


def in_bands(points: int) -> bool:
    """Whether the renderer imports a frame of ``points`` 3-D points in bands of rows (IMPORT_WHOLE_BYTES)."""
    return points * IMPORT_FIELD_BYTES > IMPORT_WHOLE_BYTES


def import_sizes(command) -> list[tuple[int, int]]:
    """(columns, levels) of each converted frame an import ``command`` reads, those that can be read."""
    frames = [part for part in map(str, command[1:]) if Path(part).name.startswith("wrfout")]
    return [size for size in map(frame_size, frames) if size and size[0] * size[1] > 0]


_FRAME_POINTS: dict = {}


def frame_points(path) -> int | None:
    """The 3-D grid points of a converted frame, None where it cannot be read."""
    size = frame_size(path)
    return None if size is None else size[0] * size[1]


def frame_size(path) -> tuple[int, int] | None:
    """(columns, levels) of a converted frame (FRAME_DIMENSIONS, read from its header), None where it cannot be read."""
    path = Path(path)
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _FRAME_POINTS:
        points = None
        try:
            import netCDF4

            from .netcdf_lock import NETCDF

            with NETCDF, netCDF4.Dataset(str(path)) as dataset:
                sizes = [len(dataset.dimensions[name]) for name in FRAME_DIMENSIONS]
            points = (sizes[0] * sizes[1], sizes[2])
        except Exception:  # noqa: BLE001 - an unreadable header prices nothing; the default stands
            points = None
        _FRAME_POINTS[key] = points
    return _FRAME_POINTS[key]


def priced_import(command) -> tuple[int | None, str]:
    """What a per-frame import (a CATALOG over converted frames) is priced at from its frames' shape at
    IMPORT_REFERENCE_THREADS threads: IMPORT_BASE_BYTES and IMPORT_BYTES_PER_POINT a 3-D point of its largest frame, for
    each frame it computes at once (one a thread, as the renderer's lanes); a frame imported in bands of rows at a band
    and its columns (IMPORT_WHOLE_BYTES), one frame at a time, at any thread count. (None, why) where no frame can be
    read."""
    frames = [part for part in map(str, command[1:]) if Path(part).name.startswith("wrfout")]
    sizes = import_sizes(command)
    if not sizes:
        return None, "no frame shape read"
    points = [columns * levels for columns, levels in sizes]
    if in_bands(max(points)):
        columns = max(columns for columns, _ in sizes)
        return (IMPORT_BASE_BYTES + IMPORT_BAND_BYTES + columns * IMPORT_HOUR_BYTES_PER_COLUMN,
                f"priced from its frame{'s' if len(sizes) > 1 else ''}: {max(points):,} 3-D points in bands of rows, "
                f"{columns:,} columns at {IMPORT_HOUR_BYTES_PER_COLUMN} bytes")
    lanes = max(1, min(len(frames), IMPORT_REFERENCE_THREADS))
    need = IMPORT_BASE_BYTES + lanes * max(points) * IMPORT_BYTES_PER_POINT
    return need, (f"priced from its frame{'s' if lanes > 1 else ''}: {max(points):,} 3-D points at "
                  f"{IMPORT_BYTES_PER_POINT} bytes{f' x {lanes} at once' if lanes > 1 else ''}")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def forecast_growth(info: dict) -> int:
    """The room kept for a running forecast to grow into: up to the most it has held and FORECAST_GROWTH_SHARE more
    (FORECAST_GROWTH_FLOOR at the least), less what it holds now."""
    resident, peak = int(info.get("resident") or 0), int(info.get("peak") or 0)
    peak = max(peak, resident)
    top = max(int(peak * (1.0 + FORECAST_GROWTH_SHARE)), peak + FORECAST_GROWTH_FLOOR)
    return max(0, top - resident)


def running_forecasts(holders, now: float | None = None) -> list[dict]:
    """Every forecast a first look on this host measures now (its forecast-<pid>.json in the holders' folder, written in
    the last FORECAST_FRESH_S s by a process still alive); a file whose process is gone is removed."""
    out = []
    now = time.time() if now is None else now
    for path in Path(holders).glob(f"{FORECAST_FILE_PREFIX}*.json"):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
            pid = int(info.get("pid") or 0)
        except (OSError, ValueError, TypeError, AttributeError):
            continue
        if pid <= 0 or not _alive(pid):
            try:
                path.unlink()
            except OSError:
                pass
            continue
        if now - float(info.get("at") or 0.0) <= FORECAST_FRESH_S:
            out.append(info)
    return out


def write_forecast(holders, pid: int, resident: int, peak: int, case: str = "") -> Path:
    """Write (whole, atomically) one running forecast's measurement for the host budget (running_forecasts)."""
    holders = Path(holders)
    holders.mkdir(parents=True, exist_ok=True)
    path = holders / f"{FORECAST_FILE_PREFIX}{int(pid)}.json"
    temporary = holders / f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    temporary.write_text(json.dumps({"pid": int(pid), "resident": int(resident), "peak": int(peak), "case": case,
                                     "at": time.time()}), encoding="utf-8")
    os.replace(temporary, path)
    return path


#: The first looks of this process whose forecast is running, and the pids of every live draw they run: the forecast's
#: measurement is this process's tree less those draws (one file a process, however many looks it runs).
_FORECAST_LOCK = threading.Lock()
_FORECAST_LOOKS: set = set()
_DRAW_PIDS: set = set()
_FORECAST_PEAK = [0]


def measure_forecast(holders, case: str = "") -> int | None:
    """Measure the running forecast beside this process's first looks (this process's tree less their draws) and write
    it for the host budget; its resident bytes, None when it could not be written."""
    with _FORECAST_LOCK:
        if not _FORECAST_LOOKS:
            return None
        skip = set(_DRAW_PIDS)
    resident = tree_resident(os.getpid(), skip=skip)
    with _FORECAST_LOCK:
        if not _FORECAST_LOOKS:
            return None
        _FORECAST_PEAK[0] = max(_FORECAST_PEAK[0], resident)
        try:
            write_forecast(holders, os.getpid(), resident, _FORECAST_PEAK[0], case)
        except OSError:
            return None
    return resident


def forecast_running(look, holders) -> None:
    with _FORECAST_LOCK:
        _FORECAST_LOOKS.add(id(look))


def forecast_ended(look, holders) -> None:
    """One look's forecast has ended; with none left in this process its measurement is removed, so the draws after
    the forecast keep no room for it."""
    with _FORECAST_LOCK:
        _FORECAST_LOOKS.discard(id(look))
        if _FORECAST_LOOKS:
            return
        _FORECAST_PEAK[0] = 0
        try:
            (Path(holders) / f"{FORECAST_FILE_PREFIX}{os.getpid()}.json").unlink()
        except OSError:
            pass


def _proc_table() -> dict[int, tuple[int, int]]:
    """pid -> (ppid, resident bytes, shared memory included) of every process, from /proc/<pid>/stat."""
    out: dict[int, tuple[int, int]] = {}
    try:
        page = os.sysconf("SC_PAGE_SIZE")
        entries = os.listdir("/proc")
    except (AttributeError, ValueError, OSError):
        return out
    for name in entries:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as stream:
                text = stream.read()
            rest = text[text.rindex(")") + 2:].split()
            out[int(name)] = (int(rest[1]), int(rest[21]) * page)
        except (OSError, ValueError, IndexError):
            continue
    return out


def tree_resident(root: int, skip=(), table: dict | None = None) -> int:
    """The resident bytes of ``root`` and its descendants, less the subtrees rooted at ``skip``."""
    table = _proc_table() if table is None else table
    children: dict[int, list[int]] = {}
    for pid, (ppid, _rss) in table.items():
        children.setdefault(ppid, []).append(pid)
    skip, todo, seen, total = set(skip), [root], set(), 0
    while todo:
        pid = todo.pop()
        if pid in seen or pid in skip or pid not in table:
            continue
        seen.add(pid)
        total += table[pid][1]
        todo += children.get(pid, [])
    return total


def record_deferral(gate_dir, view: str, part: str, frames, reason: str) -> None:
    """One deferred live step, appended to the run's DEFERRED_FILE: the view, the part (frames or windowed), the frames
    it would have drawn and why; the first look carries them into live-frames.json and the products pass draws them."""
    import fcntl

    folder = Path(gate_dir)
    folder.mkdir(parents=True, exist_ok=True)
    line = json.dumps({"view": view, "part": part, "frames": [Path(f).name for f in frames], "reason": reason})
    with open(folder / DEFERRED_FILE, "a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(line + "\n")


def deferrals(gate_dir) -> dict:
    """{view: {"frames": [...], "windowed": [...], "why": first reason}} from the run's DEFERRED_FILE."""
    out: dict = {}
    try:
        lines = (Path(gate_dir) / DEFERRED_FILE).read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict) or not row.get("view"):
            continue
        entry = out.setdefault(str(row["view"]), {"frames": [], "windowed": [], "why": row.get("reason") or ""})
        bucket = entry["windowed"] if row.get("part") in ("windowed", "series") else entry["frames"]
        for name in row.get("frames") or ():
            if name not in bucket:
                bucket.append(str(name))
    for entry in out.values():
        entry["frames"].sort()
        entry["windowed"].sort()
    return out


def _rss(pid: int) -> int:
    """A process's resident bytes now (VmRSS), 0 when it is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


def _hwm(pid: int) -> int:
    """A process's resident peak so far (VmHWM), 0 when it is gone."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii", errors="replace") as stream:
            for line in stream:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return 0


class ImportGate:
    """The host-memory budget (see BUDGET_TARGET): one gate on the memory-heavy children of every woof hex process on
    the host (each view's converter, CATALOG import and RENDER, the core's included), shared through files: slot files
    held by flock in the holders' folder (budget_holders), so a slot is free the moment its holder exits, is killed or
    crashes, and the run's peaks file (its gate folder), which keeps what each kind of step (view, series or not, and
    prefix) was measured to hold at each frame count (VmHWM).

    A step's need is predicted from those measurements (predicted_need); one never measured is planned at
    GATE_DEFAULT_PEAK, an import at its price from its frame's grid (priced_import), and admitted as before (at once
    when nothing else is held). Every admission keeps a running forecast's growth free, and a live draw's step beside a
    running forecast runs under the target line only, on fewer threads where that fits, else is deferred to the products
    pass (admit, BESIDE_FORECAST_ENV). A measured step starts when
    MemAvailable, less what the target line keeps free and what the running steps may still grow to (their need less
    their resident size now), covers its need; or, with no other step held, when the hard line does. A measured step
    whose need is more than the host can give under the hard line with every other step done (MemTotal at the hard line,
    less what is in use outside the budget) is refused by name (StepRefused): never admitted alone to starve the host.
    Waiting goes by rank: a step does not start while one of a lower rank waits (0 the core views, 1 the others, 2 an
    added-products part's), nor while one of its own rank has waited BUDGET_FAIR_S longer than it. Each admission, wait
    and refusal is printed with its figures.

    THE BREAKAGE THIS PREVENTS (96 -> 3 km zoom globe, 400 km core, convection_permitting, 6 h, woof hex 0.7.6
    on a cloud machine, 8 vCPU, 62.3 GiB and no swap, 10 Dec 2026): two rest parts (context, globe and cyclone views side by
    side) took 15.8-32.2 GB each and ran 55 s sooner than one at a time, but nothing kept two of them from reaching their
    peaks together, about 64 GB beside the forecast's leftovers: an out-of-memory kill of a live draw. The peaks are the
    views' imports, so the gate holds those, not the whole part, and the floor may go to two parts once the forecast has
    ended. And the breakages of 18 Dec 2026 named at BUDGET_TARGET and at BESIDE_FORECAST_ENV."""

    def __init__(self, folder, slots: int | None = None, holders=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.holders = Path(holders) if holders is not None else budget_holders(self.folder)
        self.holders.mkdir(parents=True, exist_ok=True)
        self.slots = max(1, int(slots)) if slots else budget_slots()

    def _steps(self) -> dict:
        try:
            doc = json.loads((self.folder / BUDGET_PEAKS).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        steps = doc.get("steps") if isinstance(doc, dict) else None
        return steps if isinstance(steps, dict) else {}

    def points(self, key: str) -> dict[int, int]:
        """{frames: peak} measured for one kind of step in this run."""
        row = self._steps().get(key) or {}
        out = {}
        for n, p in (row.items() if isinstance(row, dict) else ()):
            try:
                out[int(n)] = int(p)
            except (TypeError, ValueError):
                continue
        return out

    def peak(self, key: str) -> int:
        """The most a kind of step has been measured to hold here, else GATE_DEFAULT_PEAK."""
        return max(self.points(key).values(), default=0) or GATE_DEFAULT_PEAK

    def need(self, key: str, frames: int = 1, total: int | None = None) -> tuple[int | None, str]:
        return predicted_need(self.points(key), frames, total)

    def largest(self, *, series: bool = False, below: float | None = None) -> int | None:
        """The largest peak measured here by any per-frame kind (or any series kind), at most ``below``: what one
        step of a view is planned at by the products pass (products_door.budget_plan)."""
        found = [p for key, row in self._steps().items() if ("/series:" in key) == series
                 for p in (row.values() if isinstance(row, dict) else ()) if isinstance(p, int)
                 and (below is None or p <= below)]
        return max(found, default=None)

    def record(self, key: str, peak: int, frames: int = 1, threads: int | None = None) -> None:
        """Keep a step's measured peak for its kind and frame count; a threaded kind's (threaded_kind) as at
        IMPORT_REFERENCE_THREADS threads (its peak over import_share of the ``threads`` it ran on), so each admission
        prices it at the threads it will run on."""
        import fcntl

        if threads is not None and threaded_kind(key):
            peak = int(round(peak / import_share(threads)))
        with open(self.folder / "peaks.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            steps = self._steps()
            row = steps.get(key) if isinstance(steps.get(key), dict) else {}
            if peak > int(row.get(str(frames)) or 0):
                row[str(int(frames))] = int(peak)
                keep = sorted(row, key=int)[-BUDGET_KEEP_POINTS:]
                steps[key] = {n: row[n] for n in keep}
                temporary = self.folder / f".{BUDGET_PEAKS}.{os.getpid()}.{threading.get_ident()}.tmp"
                temporary.write_text(json.dumps({"schema": "gpuwm-hex.host-budget-peaks/v1", "steps": steps},
                                                sort_keys=True), encoding="utf-8")
                os.replace(temporary, self.folder / BUDGET_PEAKS)

    def _holders(self, mine=None) -> list[dict]:
        """The slots others hold now (a slot file no one can lock), with what each wrote: key, need, pid."""
        import fcntl

        out = []
        for index in range(self.slots):
            path = self.holders / f"slot-{index}"
            if mine is not None and mine[0] == index:
                continue
            with open(path, "a+") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    probe.seek(0)
                    try:
                        out.append(json.loads(probe.read() or "{}"))
                    except ValueError:
                        out.append({})
                    continue
                fcntl.flock(probe, fcntl.LOCK_UN)
        return out

    def _take(self):
        """A free slot (index, open file holding its flock), or None."""
        import fcntl

        for index in range(self.slots):
            stream = open(self.holders / f"slot-{index}", "a+")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                stream.close()
                continue
            return index, stream
        return None

    @staticmethod
    def _write(slot, info: dict) -> None:
        stream = slot[1]
        stream.seek(0)
        stream.truncate()
        stream.write(json.dumps(info))
        stream.flush()

    def _ahead(self, mine, rank: int, since: float) -> int:
        """Steps waiting now that go before one of ``rank`` waiting since ``since``: a lower rank, or the same rank
        waiting BUDGET_FAIR_S longer. Each waiter holds a flock on its wait-* file, which names its rank and start."""
        import fcntl

        count = 0
        for path in self.holders.glob("wait-*"):
            if path == mine:
                continue
            with open(path, "a+") as probe:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError:
                    probe.seek(0)
                    try:
                        info = json.loads(probe.read() or "{}")
                    except ValueError:
                        info = {}
                    other = int(info.get("rank", 1))
                    if other < rank or (other == rank and float(info.get("since", since)) + BUDGET_FAIR_S < since):
                        count += 1
                    continue
                fcntl.flock(probe, fcntl.LOCK_UN)
            try:
                path.unlink()       # a waiter that is gone
            except OSError:
                pass
        return count

    def admit(self, key: str, *, frames: int = 1, rank: int = 1, low: bool = False, say=print, meminfo=None,
              sleep=time.sleep, clock=time.monotonic, priced: tuple[int | None, str] | None = None,
              threads: int | None = None, live: bool | None = None, forecasts=None):
        """Wait for room for one ``key`` step of ``frames`` frames and hold a slot for it: (index, open file, need,
        threads), ``threads`` the import threads its child runs on. Release with release(). ``low``: an added-products
        part's step (rank 2). ``priced``: (need, why) at IMPORT_REFERENCE_THREADS threads from the step's own frames
        (priced_import), what a kind never measured in this run is planned at instead of GATE_DEFAULT_PEAK. ``threads``:
        the threads its child would run on (step_threads); a threaded kind's need is its peak at that count
        (IMPORT_THREAD_SHARE). ``live``: a first-look draw's step (beside_forecast()); ``forecasts``: the running
        forecasts (running_forecasts of the holders' folder).

        Every admission keeps the running forecasts' growth free (forecast_growth). A live step while a forecast runs
        is admitted only under the target line: at its own threads, else at the first of IMPORT_FEWER_THREADS that fits;
        one that cannot fit there beside the forecast with every other step done is deferred by name (StepDeferred), for
        the products pass to draw after the forecast. Raises StepRefused when a measured need is more than the host can
        give."""
        import fcntl

        meminfo = meminfo or _meminfo
        forecasts = forecasts or (lambda: running_forecasts(self.holders))
        live = beside_forecast() if live is None else bool(live)
        rank = max(rank, 2) if low else rank
        asked = max(1, int(threads or IMPORT_REFERENCE_THREADS))
        threaded = threaded_kind(key)
        total, _ = meminfo()
        base, why = self.need(key, frames, total)
        measured = base is not None
        if base is None and priced is not None and priced[0]:
            base, why = int(priced[0]), priced[1]
        known_need = base is not None

        def need_at(count: int) -> int:
            if base is None:
                return GATE_DEFAULT_PEAK
            return int(base * import_share(count)) if threaded else int(base)

        fewer = [t for t in IMPORT_FEWER_THREADS if t < asked] if threaded and known_need else []
        need = need_at(asked)
        began, since, over_since, waited_said = clock(), time.time(), None, False
        mark = self.holders / f"wait-{os.getpid()}-{threading.get_ident()}"
        marker = None
        try:
            while True:
                with open(self.holders / "gate.lock", "a+") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    holders = self._holders()
                    total, available = meminfo()
                    resident = [_rss(int(h.get("pid") or 0)) for h in holders]
                    growing = sum(max(0, int(h.get("need") or 0) - r) for h, r in zip(holders, resident))
                    running = forecasts() or []
                    held = sum(forecast_growth(f) for f in running)
                    forecast_resident = sum(int(f.get("resident") or 0) for f in running)
                    beside = live and bool(running)
                    known = total is not None and available is not None
                    room = available - (1.0 - BUDGET_TARGET) * total - growing - held if known else None
                    alone = available - (1.0 - BUDGET_HARD) * total - held if known else None
                    outside = max(0, total - available - sum(resident)) if known else None
                    ceiling = BUDGET_HARD * total - outside - held if known else None
                    # What a live step can have beside the running forecast with every other step done: under the target
                    # line, less what is in use outside the budget (the forecast among it) and the forecast's growth.
                    live_ceiling = BUDGET_TARGET * total - outside - held if known else None
                    ahead = self._ahead(mark, rank, since)
                    figures = (f"need={_gib(need)} ({why}) frames={frames} available={_gib(available)} "
                               f"in-use-outside={_gib(outside)} growing={_gib(growing)} beside={len(holders)}"
                               + (f" forecast={_gib(forecast_resident)}+{_gib(held)}" if running else "")
                               + (f" threads={asked}" if threaded else ""))
                    count = asked
                    if beside and known_need and live_ceiling is not None and need_at(
                            min([asked, *fewer])) > live_ceiling:
                        fewest = min([asked, *fewer])
                        over_since = clock() if over_since is None else over_since
                        if need_at(fewest) > BUDGET_TARGET * total or clock() - over_since >= BUDGET_REFUSE_AFTER_S:
                            text = (f"HOST-BUDGET deferred {key} over {frames} frame{'s' if frames != 1 else ''}: it "
                                    f"needs {_gib(need_at(fewest))}"
                                    + (f" at {fewest} threads" if threaded else "")
                                    + f" ({why}), more than the {_gib(max(0, live_ceiling))} a live draw can have "
                                    f"beside the running forecast ({BUDGET_TARGET:.0%} of {_gib(total)}, less "
                                    f"{_gib(outside)} in use outside the budget, the forecast's "
                                    f"{_gib(forecast_resident)} among it, and {_gib(held)} kept for the forecast to "
                                    f"grow); the products pass draws it after the forecast (hex zoom 600 km on 62 GB "
                                    f"host, 2026-12-18)")
                            say(text)
                            raise StepDeferred(text)
                        fits = False
                    elif not beside and measured and ceiling is not None and need > ceiling:
                        over_since = clock() if over_since is None else over_since
                        if need > BUDGET_HARD * total or clock() - over_since >= BUDGET_REFUSE_AFTER_S:
                            text = (f"HOST-BUDGET refused {key} over {frames} frame{'s' if frames != 1 else ''}: "
                                    f"it needs {_gib(need)} ({why}), more than the {_gib(max(0, ceiling))} this host "
                                    f"can give one step ({BUDGET_HARD:.0%} of {_gib(total)}, less {_gib(outside)} in "
                                    f"use outside the budget"
                                    + (f" and {_gib(held)} kept for the running forecast to grow" if held else "")
                                    + "); not run, so the host is never starved")
                            say(text)
                            raise StepRefused(text)
                        fits = False
                    elif beside:
                        # Beside a running forecast a live step is admitted under the target line only, never alone
                        # past it: at its own threads, else at fewer (same pictures, a smaller working set).
                        over_since = None
                        fits = False
                        if room is None:
                            fits = not holders
                        else:
                            for count in ([asked, *fewer] if known_need else [asked]):
                                if room >= need_at(count):
                                    fits = True
                                    break
                            if not fits and not known_need:
                                # Never measured nor priced (a converter's or render's first): at once when nothing
                                # else is held and the target line has room, the stop line behind it (run_gated).
                                count, fits = asked, not holders and room > 0
                    elif measured:
                        over_since = None
                        fits = (room is not None and room >= need) or (not holders and (alone is None or alone >= need))
                    elif not known_need:
                        over_since = None
                        fits = not holders or (room is not None and room >= need)
                    else:
                        # Priced from its frames, never measured here: its price is held against what the host has, as a
                        # measured need is, at its own threads or fewer, and running steps end first. A price is an
                        # estimate, so it refuses nothing: with no other step held and room for none of them after
                        # BUDGET_REFUSE_AFTER_S, the step runs at the fewest threads (before, at once, whatever the host
                        # had: 22 Dec 2026, IMPORT_FIELD_BYTES).
                        found = next((t for t in [asked, *fewer]
                                      if (room is not None and room >= need_at(t))
                                      or (not holders and (alone is None or alone >= need_at(t)))), None)
                        if found is not None or holders:
                            over_since = None
                        else:
                            over_since = clock() if over_since is None else over_since
                            if clock() - over_since >= BUDGET_REFUSE_AFTER_S:
                                found = min([asked, *fewer])
                        count, fits = found or asked, found is not None
                    if not ahead and fits:
                        slot = self._take()
                        if slot is not None:
                            need = need_at(count)
                            self._write(slot, {"key": key, "need": need, "pid": os.getpid(), "rank": rank})
                            over = "" if room is None or room >= need else " alone-over-target"
                            fewer_said = (f" fewer-threads={count} (needs {_gib(need)} at {count} threads, "
                                          f"{_gib(need_at(asked))} at {asked})") if count != asked else ""
                            say(f"HOST-BUDGET admit {key}{' low' if rank > 1 else ''} {figures} "
                                f"room={_gib(room)}{over}{fewer_said} waited={clock() - began:.1f}s")
                            return (*slot, need, count)
                    if marker is None:
                        marker = open(mark, "a+")
                        fcntl.flock(marker, fcntl.LOCK_EX)
                        marker.write(json.dumps({"rank": rank, "since": since, "key": key, "need": need}))
                        marker.flush()
                if not waited_said:
                    say(f"HOST-BUDGET wait {key}{' low' if rank > 1 else ''} {figures} room={_gib(room)} "
                        f"waiting-ahead={ahead}")
                    waited_said = True
                sleep(GATE_POLL_SECONDS)
        finally:
            if marker is not None:
                marker.close()
                try:
                    mark.unlink()
                except OSError:
                    pass

    def frames_per_call(self, key: str, frames: int, meminfo=None) -> int:
        """The most frames one call of a ``key`` step may take so that its need fits what the host can give one step
        (a converter's frames are independent, so its call can be split): ``frames`` when it fits or the kind is not
        measured, at least 1."""
        total, available = (meminfo or _meminfo)()
        if total is None or available is None:
            return frames
        holders = self._holders()
        outside = max(0, total - available - sum(_rss(int(h.get("pid") or 0)) for h in holders))
        ceiling = BUDGET_HARD * total - outside
        each = frames
        while each > 1:
            need, _ = self.need(key, each, total)
            if need is None or need <= ceiling:
                break
            each = (each + 1) // 2
        return each

    def started(self, slot, key: str, need: int, pid: int, rank: int = 1) -> None:
        self._write(slot, {"key": key, "need": need, "pid": pid, "rank": rank})

    @staticmethod
    def release(slot) -> None:
        import fcntl

        try:
            fcntl.flock(slot[1], fcntl.LOCK_UN)
        finally:
            slot[1].close()


def run_gated(command, *, gate_dir, log_prefix: str, env=None) -> subprocess.CompletedProcess:
    """render_door._run for a gated child: admitted by the host budget (ImportGate, raising StepRefused when it does
    not fit the host), its resident peak measured while it runs (VmHWM, every 0.5 s) and exactly when it is reaped
    (ru_maxrss), kept for its kind and frame count for the next admission. A child that grows past BUDGET_STOP_FACTOR
    of the need it was admitted at while the host passes the stop line (MemAvailable under 1 - BUDGET_STOP of the host)
    is stopped (SIGKILL) and refused by name: the step that outgrew its measured need goes, never the forecast or a
    step that kept to its own. A live draw's step beside a running forecast is run on the threads it was admitted at
    (RAYON_NUM_THREADS, fewer where that fits), and is stopped and deferred (StepDeferred) when the host passes the stop
    line with the forecast's growth kept, whatever its own need. A child that does nothing at all for the limit is
    stopped and named (step_watch.StepStalled)."""
    import signal

    from . import step_watch

    key, rank, frames = step_kind(command, log_prefix) or (f"{gated_view(command)}:{log_prefix}", 1, 1)
    gate = ImportGate(gate_dir)
    low = os.environ.get(LIVE_ADDED_ENV, "").strip().lower() == "only"
    live = beside_forecast(env)
    threads = step_threads(env)
    priced = priced_import(command) if threaded_kind(key) else None
    key = import_kind(key, command)
    limit = step_watch.stall_seconds()
    with step_watch.waiting():
        slot = gate.admit(key, frames=frames, rank=rank, low=low, say=lambda text: print(text, flush=True),
                          priced=priced, threads=threads, live=live)
    need, threads_run = slot[2], slot[3]
    if threads_run != threads:
        env = {**(os.environ if env is None else env), "RAYON_NUM_THREADS": str(threads_run)}
    try:
        proc = subprocess.Popen([str(part) for part in command], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, errors="replace", env=env)
        gate.started(slot, key, need, proc.pid, rank)
        seen = {"peak": 0, "stopped": None, "beside": None, "stalled": None}
        done = threading.Event()
        quiet = None if limit is None else step_watch.Quiet(proc.pid, limit)

        def watch():
            while not done.wait(0.5):
                seen["peak"] = max(seen["peak"], _hwm(proc.pid))
                if quiet is not None and seen["stalled"] is None and quiet.sample() >= limit:
                    seen["stalled"] = quiet.seconds
                    step_watch.stop_tree(proc.pid)
                    continue
                if BUDGET_STOP >= 1.0 or seen["stopped"] is not None:
                    continue
                rss = _rss(proc.pid)
                if live:
                    # A live step beside a running forecast yields to it: stopped when the host passes the stop line
                    # with the forecast's growth kept, whatever its own need (the products pass draws it after).
                    running = running_forecasts(gate.holders)
                    if running:
                        total, available = _meminfo()
                        held = sum(forecast_growth(f) for f in running)
                        if total and available is not None and available < (1.0 - BUDGET_STOP) * total + held:
                            try:
                                os.kill(proc.pid, signal.SIGKILL)
                            except OSError:
                                continue
                            seen["stopped"] = (rss, available, total)
                            seen["beside"] = (sum(int(f.get("resident") or 0) for f in running), held)
                            continue
                if rss <= need * BUDGET_STOP_FACTOR + BUDGET_STOP_SLACK:
                    continue
                total, available = _meminfo()
                if total and available is not None and available < (1.0 - BUDGET_STOP) * total:
                    try:
                        os.kill(proc.pid, signal.SIGKILL)
                    except OSError:
                        continue
                    seen["stopped"] = (rss, available, total)

        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        outputs: dict = {}
        readers = [threading.Thread(target=lambda name=name, stream=stream: outputs.__setitem__(name, stream.read()),
                                    daemon=True) for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr))]
        for reader in readers:
            reader.start()
        try:
            # Reaped here so its exact resident peak (ru_maxrss) is kept, not only what the 0.5 s samples saw: a step
            # that ends in under half a second, or grows in its last one, is measured as it was.
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            seen["peak"] = max(seen["peak"], int(usage.ru_maxrss) * (1 if sys.platform == "darwin" else 1024))
        finally:
            done.set()
            watcher.join()
            for reader in readers:
                reader.join()
            proc.stdout.close()
            proc.stderr.close()
        stdout, stderr = outputs.get("stdout", ""), outputs.get("stderr", "")
        if seen["stalled"] is not None:
            # Its peak is not a whole step's, so it is not kept for the next admission.
            raise step_watch.StepStalled(step_watch.stalled_words(
                f"{key} over {frames} frame{'s' if frames != 1 else ''}", seen["stalled"]))
        if seen["peak"]:
            gate.record(key, seen["peak"], frames, threads=threads_run)
        if seen["stopped"] is not None and seen["beside"] is not None:
            rss, available, total = seen["stopped"]
            forecast, held = seen["beside"]
            text = (f"HOST-BUDGET deferred {key} over {frames} frame{'s' if frames != 1 else ''}: stopped at "
                    f"{_gib(rss)} resident beside the running forecast ({_gib(forecast)}, {_gib(held)} kept for it to "
                    f"grow) with {_gib(available)} of {_gib(total)} available, under the {1.0 - BUDGET_STOP:.0%} "
                    f"floor and the forecast's growth; the products pass draws it after the forecast (hex zoom 600 km "
                    f"on 62 GB host, 2026-12-18)")
            print(text, flush=True)
            raise StepDeferred(text)
        if seen["stopped"] is not None:
            rss, available, total = seen["stopped"]
            text = (f"HOST-BUDGET stopped {key} over {frames} frame{'s' if frames != 1 else ''} at {_gib(rss)} "
                    f"resident, past the {_gib(need)} it was admitted at, with {_gib(available)} of {_gib(total)} "
                    f"available (under the {1.0 - BUDGET_STOP:.0%} floor): the step that outgrew its need is "
                    f"stopped, not the host; its measured peak is kept for the next admission")
            print(text, flush=True)
            raise StepRefused(text)
        return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    finally:
        gate.release(slot)


class HostRoom:
    """What the host has free for one more live draw, read from /proc on Linux: idle cores (all of /proc/stat's busy
    time less what processes at LIVE_ROOM_NICE or above used) and each running draw's memory (its process tree's
    resident set). ``sample`` returns None where /proc cannot be read: then no draw is started above the floor."""

    def __init__(self):
        try:
            self.cpus = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            self.cpus = os.cpu_count() or 1
        try:
            self.tick, self.page = os.sysconf("SC_CLK_TCK"), os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            self.tick, self.page = 100, 4096
        self.last: tuple[float, int, dict[int, int]] | None = None
        self.window: list[tuple[float, float]] = []   # (seconds, idle cores) per sample, the last LIVE_ROOM_WINDOW s

    @staticmethod
    def _busy_ticks() -> int | None:
        try:
            with open("/proc/stat", encoding="ascii") as stream:
                fields = stream.readline().split()
            if fields[0] != "cpu":
                return None
            # user nice system idle iowait irq softirq steal: busy is all but idle and iowait.
            values = [int(v) for v in fields[1:9]]
            return sum(values) - values[3] - values[4]
        except (OSError, ValueError, IndexError):
            return None

    def _procs(self) -> dict[int, tuple[int, int, int, int]]:
        """pid -> (ppid, cpu ticks, nice, resident bytes) of every process."""
        out = {}
        try:
            entries = os.listdir("/proc")
        except OSError:
            return out
        for name in entries:
            if not name.isdigit():
                continue
            try:
                with open(f"/proc/{name}/stat", encoding="ascii", errors="replace") as stream:
                    text = stream.read()
                rest = text[text.rindex(")") + 2:].split()
                out[int(name)] = (int(rest[1]), int(rest[11]) + int(rest[12]), int(rest[16]), int(rest[21]) * self.page)
            except (OSError, ValueError, IndexError):
                continue
        return out

    def sample(self, draws: list[int]) -> dict | None:
        """Idle cores over the window, and each draw's tree memory now ({pid: bytes}); None without /proc."""
        busy, procs = self._busy_ticks(), self._procs()
        if busy is None or not procs:
            return None
        now = time.monotonic()
        low = {pid: ticks for pid, (_pp, ticks, nice, _rss) in procs.items() if nice >= LIVE_ROOM_NICE}
        if self.last is not None and now - self.last[0] > 0.5:
            seconds = now - self.last[0]
            low_used = sum(ticks - self.last[2].get(pid, 0) for pid, ticks in low.items()
                           if ticks >= self.last[2].get(pid, 0))
            busy_cores = max(0.0, (busy - self.last[1] - low_used) / self.tick / seconds)
            self.window.append((seconds, max(0.0, self.cpus - busy_cores)))
            total = 0.0
            for i in range(len(self.window) - 1, -1, -1):   # the newest samples that span the window
                total += self.window[i][0]
                if total >= LIVE_ROOM_WINDOW:
                    self.window = self.window[i:]
                    break
        if self.last is None or now - self.last[0] > 0.5:
            self.last = (now, busy, low)
        children: dict[int, list[int]] = {}
        for pid, (ppid, *_rest) in procs.items():
            children.setdefault(ppid, []).append(pid)
        memory = {}
        for root in draws:
            todo, seen, rss = [root], set(), 0
            while todo:
                pid = todo.pop()
                if pid in seen or pid not in procs:
                    continue
                seen.add(pid)
                rss += procs[pid][3]
                todo += children.get(pid, [])
            memory[root] = rss
        span = sum(s for s, _ in self.window)
        idle = sum(s * c for s, c in self.window) / span if span >= LIVE_ROOM_WINDOW * 0.6 else None
        return {"idle_cores": idle, "memory": memory}


class FirstLook(threading.Thread):
    def __init__(self, forecast: Path, *, grid: Path | str, init: Path | str, start_time: str, out: Path | str,
                 case: str, extra: Sequence[str] = (), poll_seconds: float = 0.5, log: Path | None = None,
                 receipt: Path | str | None = None, gate: threading.Semaphore | None = None):
        super().__init__(name="first-look", daemon=True)
        self.forecast, self.out, self.case = Path(forecast), Path(out), case
        self.argv = ["products", "--mesh", str(grid), "--init", str(init), "--simulation-start", start_time,
                     "--out", str(out), "--case", case, *extra]
        self.poll, self.log = poll_seconds, Path(log) if log else Path(forecast).parent / "first-look.log"
        self.receipt_path = Path(receipt) if receipt else self.forecast.parent / LIVE_RECEIPT
        self.gate = gate
        self.stopped = threading.Event()
        self.result: dict = {"status": "waiting"}
        self.live: dict = {"out": str(self.out), "case": case, "frames": [], "drawn": [], "stat": {}, "products": [],
                           "draws": []}
        self.lock = threading.Lock()
        self.running: dict[subprocess.Popen, dict] = {}
        self.slots: int | None = None
        # Draws above the floor (more_room): the host's room, the largest memory one finished draw took, when the last
        # draw above the floor started, and the most draws in flight at once.
        self.room: HostRoom | None = None
        self.draw_peak = 0
        self.more_at = 0.0
        self.most = 0
        self.left = 0   # frames still waiting behind the draw being started (_draw_threads)
        # The core lane (_core_lane_on): the frames whose core draw has started, and each lane frame's parts' exits.
        self.cored: set[str] = set()
        self.parts: dict[str, dict[str, int]] = {}
        # The running forecast's measurement for the host budget (measure_forecast), every FORECAST_SAMPLE_S s.
        self.holders = budget_holders(self._gate_dir())
        self.forecast_at = 0.0

    def more_room(self) -> bool:
        """Whether one more draw may start above the floor: adaptive sizing on (LIVE_ADAPT, slots "auto", no shared
        gate), one draw seen to its end (its memory is known), fewer draws than cores, none started above the floor in
        the last LIVE_ROOM_EVERY s, at least LIVE_ROOM_CORES idle cores, and the memory for one more beside the draws
        in flight (each held at the measured peak, LIVE_DRAW_PEAK_MARGIN on top), with LIVE_MEMORY_RESERVE of the host
        kept free."""
        if not LIVE_ADAPT or self.gate is not None or str(LIVE_SLOTS).strip().lower() != "auto" or self.room is None:
            return False
        now = time.monotonic()
        if not self.draw_peak or len(self.running) >= self.room.cpus or now - self.more_at < LIVE_ROOM_EVERY:
            return False
        seen = self.live.get("room_last") or {}
        if seen.get("idle_cores") is None or seen["idle_cores"] < LIVE_ROOM_CORES:
            return False
        total, available = _meminfo()
        if total is None or available is None:
            return False
        need = max(self.draw_peak * LIVE_DRAW_PEAK_MARGIN, 1.0)
        growing = sum(max(0.0, need - info.get("rss", 0)) for info in self.running.values())
        return available - LIVE_MEMORY_RESERVE * total - growing >= need

    def _first_frame(self) -> Path | None:
        ready = self.forecast / READY
        while True:
            stopping = self.stopped.is_set()  # read once more after the stop, so a frame listed just before it counts
            try:
                for line in ready.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    if row.get("path"):
                        return Path(row["path"])
            except (OSError, ValueError):
                pass
            # Executors that write no history-ready.jsonl (the variable-resolution door's) still write each frame's
            # durable sidecar after the frame itself: the earliest frame whose sidecar names its full size is done.
            for sidecar in sorted(self.forecast.glob(DURABLE)):
                frame = sidecar.with_name(sidecar.name[: -len(".durable.json")])
                try:
                    if frame.stat().st_size == int(json.loads(sidecar.read_text(encoding="utf-8"))["bytes"]):
                        return frame
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            if stopping:
                return None
            self.stopped.wait(self.poll)

    def run(self) -> None:
        began = time.monotonic()
        receipt = self.receipt_path
        # The forecast runs from now until finish(): every draw's steps keep its growth free (BESIDE_FORECAST_ENV).
        forecast_running(self, self.holders)
        # Deferrals an earlier run in this folder left would send this run's products pass to frames it rendered.
        (self._gate_dir() / DEFERRED_FILE).unlink(missing_ok=True)
        if LIVE_ON:
            self._save(receipt)  # before the first look, so a host sees it first
        else:
            # A receipt left by an earlier run in this folder would let the full pass skip frames this run never rendered.
            receipt.unlink(missing_ok=True)
        frame = self._first_frame()
        if frame is None:
            self.result = {"status": "no-frame"}
            return
        waited = time.monotonic() - began
        self._measure_forecast(force=True)
        if not LIVE_ON:
            argv = [sys.executable, "-m", "woof.hex.cli", self.argv[0], "--history", str(frame), *self.argv[1:]]
            drawn = time.monotonic()
            with self.gate or nullcontext(), self.log.open("w", encoding="utf-8") as stream:
                # Beside the forecast, through the host budget, as every live draw (BESIDE_FORECAST_ENV).
                proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                        env={**os.environ, **CPU_ONLY, BESIDE_FORECAST_ENV: "1",
                                             **({LIVE_IMPORT_GATE_ENV: str(self._gate_dir())}
                                                if LIVE_IMPORT_GATE else {})})
                with _FORECAST_LOCK:
                    _DRAW_PIDS.add(proc.pid)
                try:
                    while True:
                        try:
                            rc = proc.wait(timeout=FORECAST_SAMPLE_S)
                            break
                        except subprocess.TimeoutExpired:
                            self._measure_forecast()
                finally:
                    with _FORECAST_LOCK:
                        _DRAW_PIDS.discard(proc.pid)
            self.result = {"status": "drawn" if rc == 0 else "failed", "returncode": rc, "frame": str(frame),
                           "frame_wait_seconds": round(waited, 1), "draw_seconds": round(time.monotonic() - drawn, 1),
                           "log": str(self.log)}
            return
        self.result = {"status": "drawing", "frame": str(frame), "frame_wait_seconds": round(waited, 1),
                       "log": str(self.log)}
        try:
            self._follow(first=frame)
        except Exception as error:  # nothing here fails the run: the full pass draws every frame
            self.live["stopped"] = f"{type(error).__name__}: {error}"
            self._save(receipt)

    def _core_lane_on(self) -> bool:
        """Whether each frame after the first look is drawn in two parts: its refined-core view the moment the frame is
        closed, outside the draw slots, and every other view in a slot (products_door.live_part). On unless
        WOOF_HEX_LIVE_CORE_LANE=0, for a single run (no shared gate) whose first look has drawn a refined-core view.
        THE WAIT THIS REMOVES (woof hex 0.7.6, 96 -> 3 km zoom globe, 8 cores, 9 Dec 2026): each hour's core
        maps waited for a draw slot behind the hours before (two slots, each holding a 1.3-1.6 M-point context or
        globe import), landing 80-150 s after the forecast closed the hour, the last at 711 s of a 919 s run."""
        if os.environ.get("WOOF_HEX_LIVE_CORE_LANE", "1").strip() == "0" or self.gate is not None:
            return False
        return (self.out / self.case / "refined-core").is_dir()

    def _core_prefix(self, frame: Path) -> list[Path]:
        """Every frame the forecast has closed up to and including ``frame``, in time order: the series a core part
        draws its hour's windowed maps over."""
        frame = Path(frame)
        # The whole frames already in the folder count too: a run resumed on another machine gets its earlier hours put
        # back whole (each written under a .fetching name and renamed in), and its history-ready list names only the
        # hours after the restart. THE BREAKAGE IT PREVENTS (a 36 h region resumed on another box at hour 4, 0.7.8 to
        # 0.7.13): the hourly-window maps (1 h and 6 h rain, updraft helicity and run wind maxima) of every hour after
        # the restart waited for the end pass, because the series lacked hours 0 to 4. A frame that is not back yet holds
        # back only its own hour's windows, as before; the restored frames are not drawn again.
        restored = frame.parent.glob(frame.name.split(".", 1)[0] + ".*.nc")
        closed = sorted(set(closed_frames(self.forecast)) | set(restored) | {frame}, key=lambda p: p.name)
        return [p for p in closed if p.name <= frame.name]

    def _launch(self, frames: list[Path], first: bool, part: str | None = None) -> bool:
        """Start one live draw of ``frames`` (``part``: "core" or "rest" of a core-lane frame, else the whole frame);
        False when the shared gate (an ensemble's) has no room now."""
        if self.gate is not None and not self.gate.acquire(blocking=False):
            return False
        n = len(self.live["draws"]) + len(self.running)
        scratch = self.out.parent / f"{self.out.name}.live-scratch-{n:03d}"
        # A core-lane part also draws its views' windowed maps (1 h and 6 h QPF, UH maxima, run wind maximum) at its
        # hour, over every hour closed so far (products_door live_core_series); the products pass then keeps them.
        series = self._core_prefix(frames[0]) if part in ("core", "rest") and len(frames) == 1 else []
        if len(series) >= 2:
            views = self.live.setdefault("windowed_live_views", [])
            mark = "refined-core" if part == "core" else REST_VIEWS
            if mark not in views:
                views.append(mark)
        else:
            series = []
        if first:
            # The first look: f000 with its point pictures, at normal priority, logged where hosts look for it.
            argv = [sys.executable, "-m", "woof.hex.cli", self.argv[0], "--history", *map(str, frames), *self.argv[1:],
                    "--scratch", str(scratch), "--keep-frame-cache"]
            log = self.log
        else:
            # Each hour's soundings and the meteogram so far come with its maps (point_products). The other part of a
            # core-lane frame draws them.
            argv = [sys.executable, "-m", "woof.hex.cli", self.argv[0], *self.argv[1:],
                    *(["--no-points"] if part == "rest" else []), "--keep-frame-cache", "--scratch", str(scratch), "--history", *map(str, frames)]
            nice = shutil.which("nice") if LIVE_NICE > 0 else None
            if nice:  # the nice(1) wrapper, not preexec_fn: the door process runs threads
                argv = [nice, "-n", str(LIVE_NICE), *argv]
            log = self.log.with_name(f"live-frames-{n:03d}{'-' + part if part else ''}.log")
        stream = log.open("w", encoding="utf-8")
        try:
            # WOOF_HEX_LIVE_DRAW: a draw of frames while the forecast runs, not the view's end (products_door
            # write_columns_index folds no series; the products pass writes each view's series once).
            # Each draw after the first look runs its converters and renderers on its share of the cores
            # (_live_draw_threads), not every core each.
            # One OpenBLAS thread in the draw's own Python (unless the host names a count): the door's few small
            # array calls left a pool of BLAS threads spinning on every core. THE COST THIS REMOVES (woof hex 0.7.6
            # zoom globe, 9 Dec 2026): 44 of a draw's 48 Python CPU s (blas_thread_server), about 300 CPU s
            # of the run on 8 cores; the pictures and column files the same bytes.
            # Every draw, the first look's included, through the host budget beside the running forecast
            # (BESIDE_FORECAST_ENV): the first look's import is measured too, and never held outside the budget.
            proc = subprocess.Popen(argv, stdout=stream, stderr=subprocess.STDOUT,
                                    env={**os.environ, **CPU_ONLY, "WOOF_HEX_LIVE_DRAW": "1", BESIDE_FORECAST_ENV: "1",
                                         "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "1"),
                                         **({"WOOF_HEX_LIVE_PART": part} if part else {}),
                                         **({LIVE_SERIES_ENV: os.pathsep.join(map(str, series))} if series else {}),
                                         **({LIVE_POINT_SERIES_ENV: os.pathsep.join(
                                             str(p) for frame in frames for p in self._core_prefix(frame))}
                                            if part != "rest" and not first else {}),
                                         **({} if first else self._draw_threads()),
                                         **({} if not LIVE_IMPORT_GATE else
                                            {LIVE_IMPORT_GATE_ENV: str(self._gate_dir())})})
        except OSError:
            stream.close()
            if self.gate is not None:
                self.gate.release()
            raise
        with _FORECAST_LOCK:
            _DRAW_PIDS.add(getattr(proc, "pid", None))
        self.running[proc] = {"frames": frames, "began": time.monotonic(), "scratch": scratch, "stream": stream,
                              "first": first, "beside": len(self.running), "part": part}
        return True

    def _gate_dir(self) -> Path:
        """The run's import gate folder (ImportGate), beside the draws' scratch folders."""
        return self.out.parent / f"{self.out.name}.import-gate"

    def _floor(self) -> int:
        """Whole draws (not core parts) in flight at the least: the floor (live_slots) while the forecast runs; once it
        has ended and the import gate holds the views' children, LIVE_FLOOR_AFTER_FORECAST. MEASURED (zoom
        globe, a cloud machine, 8 vCPU, 62.3 GiB, 10 Dec 2026): the floor was one draw on 62 GiB, and two rest parts at once
        after the forecast ended the run 55 s sooner (20.80 against 21.71 min), every picture the same bytes; the gate
        keeps their imports from reaching their peaks together."""
        floor = self.slots or 1
        if self.stopped.is_set() and LIVE_IMPORT_GATE and self.gate is None:
            floor = max(floor, LIVE_FLOOR_AFTER_FORECAST)
        return floor

    def _draw_threads(self) -> dict:
        """The environment for one live draw's share of the cores. While the forecast runs: the floor's share
        (_live_draw_threads). Once it has ended (finish), the cores are the draws': each draw then started runs on every
        core. A draw's thread count is fixed for its whole life and the draws beside it end long before it does, so a
        share taken at its start leaves cores idle from then on. THE COST THIS REMOVES (woof hex 0.7.6, 96 ->
        3 km zoom globe, 8 vCPU cloud machine, 10 Dec 2026): draws started after the forecast took 8 // (running +
        waiting + 1) = 2 threads and ran on alone, one rest part on 2.0 cores for 340 s with the card idle; 2,262 of
        4,184 vCPU-s were idle from the forecast's end. Before that (9 Dec), the last hour's draw ran on the floor's 4
        threads with the other 4 cores free. Draws side by side on every core cost nothing measured (two draws at 8
        threads each against 4 on 8 cores: 204.7 against 203.1 s)."""
        if self.stopped.is_set() and str(LIVE_DRAW_THREADS).strip().lower() == "auto":
            return {"RAYON_NUM_THREADS": str(_cores())}
        return _live_draw_threads(self.slots)

    def _reap(self) -> None:
        for proc, info in list(self.running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del self.running[proc]
            with _FORECAST_LOCK:
                _DRAW_PIDS.discard(getattr(proc, "pid", None))
            self.draw_peak = max(self.draw_peak, int(info.get("peak", 0)))
            info["stream"].close()
            if self.gate is not None:
                self.gate.release()
            shutil.rmtree(info["scratch"], ignore_errors=True)
            seconds = round(time.monotonic() - info["began"], 1)
            if info["first"]:
                self.result.update(status="drawn" if rc == 0 else "failed", returncode=rc, draw_seconds=seconds)
            self._record(info["frames"], rc, seconds, self.receipt_path, peak=int(info.get("peak", 0)),
                         beside=info.get("beside", 0), part=info.get("part"))

    def _follow(self, first: Path) -> None:
        """Draw every frame the forecast closes, each the moment it is closed, several draws at once, until finish()
        (the forecast has ended) and every closed frame is drawn.

        THE BREAKAGE THIS PREVENTS (an Arizona 96 -> 3 km zoom globe, 36 h, 8 x RTX PRO 6000, woof hex 0.4.10,
        2026-10-30): the forecast closed a frame every 22 s, but one draw ran at a time and took up to eight waiting
        frames (one import after another inside each view), so f000 took 361 s, f001-f008 15 min, and the forecast
        ended with 9 of 37 frames drawn; its products pass then waited 8.5 min for that draw before it began. One
        frame per draw, as many draws at once as the host's memory and cores carry (live_slots), keeps the maps
        level with the forecast."""

        drawn: set[str] = set()
        pending_first = [first]
        while True:
            self._reap()
            stopping = self.stopped.is_set()  # read before the list, so a frame listed just before the stop counts
            pending = pending_first + [p for p in closed_frames(self.forecast)
                                       if str(p) not in drawn and p != first]
            if self.slots is None:
                try:
                    size = first.stat().st_size
                except OSError:
                    size = 0
                self.slots = live_slots(size)
                self.live["slots"] = self.slots
                self.room = HostRoom() if LIVE_ADAPT else None
            self._measure()
            if not stopping:
                self._measure_forecast()
            # The core lane: each closed frame's core view starts at once, beside the slots (_core_lane_on).
            if not pending_first and self._core_lane_on():
                for frame in pending:
                    if str(frame) not in self.cored and self._launch([frame], first=False, part="core"):
                        self.cored.add(str(frame))
            whole = lambda: sum(1 for info in self.running.values() if info.get("part") != "core")  # noqa: E731
            while pending and (whole() < self._floor() or self.more_room()):
                frame = pending[0]
                above = whole() >= self._floor()
                self.left = len(pending) - 1
                is_first = bool(pending_first) and frame == first
                if not self._launch([frame], first=is_first,
                                    part="rest" if not is_first and str(frame) in self.cored else None):
                    break
                if above:
                    self.more_at = time.monotonic()
                self.most = max(self.most, len(self.running))
                self.live["slots_most"] = self.most
                pending.pop(0)
                if pending_first:
                    pending_first = []
                drawn.add(str(frame))
            if stopping and not pending and not self.running:
                return
            time.sleep(self.poll)

    def _measure(self) -> None:
        """Every 5 s: the host's idle cores and each running draw's memory (HostRoom), kept on the draw (its peak) and
        in the receipt (room_last, draw_peak_bytes)."""
        if self.room is None or time.monotonic() - getattr(self, "_measured", 0.0) < 5.0:
            return
        self._measured = time.monotonic()
        try:
            seen = self.room.sample([proc.pid for proc in self.running])
        except Exception:  # noqa: BLE001 - sizing never stops the draws: the floor stands
            seen = None
        if seen is None:
            self.live["room_last"] = None
            return
        for proc, info in self.running.items():
            rss = seen["memory"].get(proc.pid, 0)
            info["rss"] = rss
            info["peak"] = max(int(info.get("peak", 0)), rss)
        self.live["room_last"] = {"idle_cores": None if seen["idle_cores"] is None else round(seen["idle_cores"], 2),
                                  "running": len(self.running)}
        self.live["draw_peak_bytes"] = max([self.draw_peak, *(int(i.get("peak", 0)) for i in self.running.values())])

    def _measure_forecast(self, force: bool = False) -> None:
        """Every FORECAST_SAMPLE_S s: the running forecast's resident memory for the host budget (measure_forecast)."""
        if not force and time.monotonic() - self.forecast_at < FORECAST_SAMPLE_S:
            return
        self.forecast_at = time.monotonic()
        try:
            resident = measure_forecast(self.holders, self.case)
        except Exception:  # noqa: BLE001 - a measurement never stops the draws; the budget's own lines stand
            resident = None
        if resident is not None:
            self.live["forecast_peak_bytes"] = max(int(self.live.get("forecast_peak_bytes") or 0), resident)

    def _deferred(self) -> None:
        """Each view's frames a live draw deferred to the products pass (record_deferral), into the receipt."""
        found = deferrals(self._gate_dir())
        if found:
            self.live["deferred"] = found

    def _record(self, frames: list[Path], rc: int, seconds: float, receipt: Path, peak: int = 0,
                beside: int = 0, part: str | None = None) -> None:
        """One draw in the receipt: the frames it took, its memory peak and the draws in flight when it started, and on
        exit 0 each frame's identity and the products drawn. A core-lane frame counts as drawn (so the full pass does
        not draw it again) once both its parts have ended, both with exit 0."""
        with self.lock:
            done = rc == 0
            if part:
                for path in frames:
                    self.parts.setdefault(path.name, {})[part] = rc
                states = [self.parts.get(path.name, {}) for path in frames]
                done = all(set(st) == {"core", "rest"} and not any(st.values()) for st in states)
                ended = all(set(st) == {"core", "rest"} for st in states)
            else:
                ended = True
            if ended:
                self.live["frames"] += [p.name for p in frames]
            self.live["draws"].append({"frames": len(frames), "first": frames[0].name, "returncode": rc,
                                       "seconds": seconds, "peak_bytes": peak, "beside": beside,
                                       **({"part": part} if part else {})})
            if done:
                for path in frames:
                    try:
                        st = path.stat()
                    except OSError:
                        continue
                    self.live["drawn"].append(path.name)
                    self.live["stat"][path.name] = [st.st_size, st.st_mtime_ns]
                try:
                    manifest = json.loads((self.out / self.case / "products-manifest.json").read_text(encoding="utf-8"))
                    products = set(self.live["products"])
                    for view in manifest.get("views") or ():
                        listed = view.get("products_drawn") or ()
                        products.update(p.strip() for p in (listed.split(",") if isinstance(listed, str) else listed)
                                        if p and p.strip())
                    self.live["products"] = sorted(products)
                except (OSError, ValueError, AttributeError):
                    pass
            self._deferred()
            self._save(receipt)

    def receipt(self) -> Path | None:
        """``live-frames.json`` when a live draw (f000 included) rendered a frame with exit 0, else None: what the
        full pass takes as ``products --live-frames``."""
        return self.receipt_path if self.live["drawn"] else None

    def _save(self, receipt: Path) -> None:
        try:
            temporary = receipt.with_name(f".{receipt.name}.{os.getpid()}.tmp")
            temporary.write_text(json.dumps({"schema": "gpuwm-hex.live-frames/v1", **self.live}, indent=1) + "\n",
                                 encoding="utf-8")
            os.replace(temporary, receipt)
        except OSError:
            pass

    def finish(self, timeout: float | None = None) -> dict:
        """The forecast has ended: draw the frames it closed that no draw has taken yet, let every draw land (up to
        ``timeout``), then stop."""
        self.stopped.set()
        # The forecast has ended: the draws from here on keep no room for it.
        forecast_ended(self, self.holders)
        self.join(timeout)
        if self.is_alive():
            for proc in list(self.running):
                if proc.poll() is None:
                    proc.terminate()
            self.join(30)
        with self.lock:
            self._deferred()
            if LIVE_ON and self.live.get("deferred"):
                self._save(self.receipt_path)
        receipt = self.receipt()
        return {**self.result, "live": {"frames": len(self.live["frames"]), "draws": len(self.live["draws"]),
                                        "drawn": len(self.live["drawn"]), "slots": self.slots, "slots_most": self.most,
                                        "draw_peak_bytes": self.live.get("draw_peak_bytes"),
                                        "receipt": str(receipt) if receipt else None}}
