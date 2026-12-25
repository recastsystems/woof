# SPDX-License-Identifier: Apache-2.0
"""Running a plan: each step is the engine command the plan shows, run as a subprocess (under a card runner when the
step needs a card), under a hard budget, with every start, end, refusal and stop written to ``events.jsonl``.

Steps compose doors that exist: ``woof hex global`` (forecasts and analysis inits), ``sensitivity`` and
``param-grad`` (the gfs_v17 adjoint), an analysis restart of ``forecast`` (members resumed with an edited
state), ``hillclimb edit``, ``hillclimb bench``, ``mesh-plan``.  The two pieces of work done here are small and CPU:
writing a run's state at a history hour as a start (:func:`write_midrun_start`) and placing edits from a gradient
(:func:`aim_edits`).
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .. import compile_memory
from . import investigate_measure as M
from . import investigate_rain as RAIN
from . import pool
from ..netcdf_lock import NETCDF

#: Fields of a start a frame can give: the dycore state, every scalar, the land and sea state.  Each start field
#: lists the frame's names for it, in order: a state file (mpasout, the background file) first, then the
#: forecast's history frame (cuda-history, which names the edge wind normal_u and the skin tsk).
MIDRUN_FIELDS = {"u": ("u", "normal_u"), "w": ("w",), "theta": ("theta",), "rho": ("rho",),
                 **{k: (k,) for k in ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "nc", "ng", "nifa", "nwfa",
                                      "surface_pressure", "smois", "sh2o", "tslb", "sst", "snow", "snowh", "snowc",
                                      "xice", "canwat", "q2", "u10", "v10")},
                 "skintemp": ("skintemp", "tsk"), "t2m": ("t2m", "t2"),
                 # the surface signature follows the ice: a column that froze since the start is land-flagged ice
                 # (xland 1) in the frame.  THE BREAKAGE THIS PREVENTS: the start's 00Z xland (2, open water) under
                 # the frame's new ice stopped the forecast driver ("1 sea-ice column(s) carry xland 2", 18 Dec)
                 "xland": ("xland",), "seaice": ("seaice", "xice")}
#: Scalars the forecast advects that an init file does not hold, so the mid-run start makes them from the frame: the
#: boundary layer's turbulence energy and the ozone.  THE BREAKAGE THIS PREVENTS (a 120 km window at hour 69, 19 Dec
#: 2026): the frame held both, the start took neither and said nothing; the first step opened on the cold start's 0.2
#: m2 s-2 of turbulence energy at every level and on the ozone of 69 hours before.
MIDRUN_MADE = {"tke_edmf": "the engine's cold-start value, 0.2 m2 s-2 at every level; the boundary layer spins up over the "
                           "window's first steps",
               "o3mr": "the ozone of the analysis the run started from"}
#: The run's land and sea-ice state at the frame, beside the mid-run init: the gfs_v17 start door reads it
#: (woof.hex.gfs_v17_start.apply_run_surface), as {its name there: the frame's name}.
RUN_SURFACE_FIELDS = {"tsk": "tsk", "soil_temperature": "tslb", "soil_water": "smois", "snow_water_mm": "snow",
                      "snow_depth_m": "snowh", "ice_fraction": "xice", "xland": "xland"}

#: Card memory a step asks the card runner for (MiB): the forecast door's own floors (docs/gfs-v17.md: 60 km asks
#: 28,877 free since 0.7.15; 120 km one forecast hour held 19,169 at its peak).
FORECAST_MIB = {"global-60km": 28_900, "global-120km": 20_500, "global-240km": 12_000}
#: Host memory a step asks the card runner for (MiB), from the peaks a card queue read on 18 Dec 2026 with a
#: margin: a 60 km forecast 24,616 (33,325 with a state file each frame), 120 km 10,976, the maps 962.  THE BREAKAGE
#: THIS PREVENTS: every step asked 40,000, and the maps step (under 1 GB) waited for host room it never needed.
HOST_MIB = {("forecast", "global-60km"): 30_000, ("forecast_state", "global-60km"): 40_000, ("forecast_state", "global-120km"): 15_000,
            ("forecast", "global-120km"): 15_000, ("forecast", "global-240km"): 8_000, ("maps", None): 2_000}
#: The maps step's card lease (MiB): measured 692 MiB at its peak (18 Dec); 900 fits beside a whole-card 60 km lease
#: (31,600 of 32,607 then), where 1,500 and 3,000 waited behind it.
MAPS_CARD_MIB = 900


class StepError(RuntimeError):
    """A step that failed or was refused, with the reason named."""


class BudgetStop(RuntimeError):
    """The hard budget ended the run before or during a step."""


def _now() -> str:
    from datetime import timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


class Context:
    """What every step reads: the session, the question folder, the plan, the clock and the commands."""

    def __init__(self, session, qdir: Path, plan: dict, *, budget_s: float | None, card_runner: str | None,
                 hex_command: Sequence[str] | None = None, env: Mapping[str, str] | None = None,
                 dry: bool = False, echo: Callable[[str], None] = print):
        self.session = session
        self.qdir = Path(qdir)
        self.plan = plan
        self.budget_s = budget_s
        self.card_runner = card_runner
        self.hex = list(hex_command or [sys.executable, "-m", "woof.hex.cli"])
        self.env = dict(os.environ if env is None else env)
        self.started = time.monotonic()
        self.dry = dry
        self.echo = echo
        self.results: dict[str, dict] = {}
        self.events = self.qdir / "events.jsonl"
        self.said: list[dict] = []   # a dry run's events: handed back, never written
        self.commands: list[dict] = []

    def remaining(self) -> float | None:
        if self.budget_s is None:
            return None
        return self.budget_s - (time.monotonic() - self.started)

    def log(self, step: str, event: str, **fields) -> None:
        row = {"t": _now(), "step": step, "event": event, **fields}
        if self.dry:
            self.said.append(row)
            return
        with open(self.events, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def run(self, step: Mapping[str, Any], argv: Sequence[str], *, card_mib: int | None = None,
            est_s: float | None = None, log: Path | None = None, env: Mapping[str, str] | None = None,
            name: str | None = None, finished_codes: Sequence[int] = (0,)) -> float:
        """Run one command (under the card runner when ``card_mib`` is set) inside the budget; returns its seconds, without its
        wait for the card.
        ``finished_codes`` are the exits of a command that finished; any other stops the question."""
        argv = [str(a) for a in argv]
        if card_mib is not None and self.card_runner:
            runner = pool.words_of(self.card_runner, name or f"hcinv-{step['kind']}", vram_mib=int(card_mib),
                                   host_mib=int(step.get("host_mib") or 40_000),
                                   est_s=max(60, (est_s or 600) * 1.5))
            argv = runner + argv
        else:
            runner = []
        left = self.remaining()
        if left is not None and left <= 0:
            raise BudgetStop(f"the budget ended before {step['id']} ({step['kind']})")
        self.commands.append({"step": step["id"], "argv": argv, "card_mib": card_mib,
                              "env": {k: v for k, v in (env or {}).items()}})
        if self.dry:
            self.echo("would run: " + shlex.join(argv))
            return 0.0
        log = log or (self.qdir / "logs" / f"{step['id']}-{step['kind']}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        began, words = log.with_name(log.name + ".began"), argv
        if runner:
            # THE BREAKAGE THIS PREVENTS (20 Dec 2026): a step's seconds counted its wait in the card queue, and the session quoted them to the next
            # question: a 25 minute gradient was quoted 92 minutes.  The command notes when the runner lets it start.
            began.unlink(missing_ok=True)
            n = len(runner)
            words = [*argv[:n], "sh", "-c", 'date +%s > "$0"; exec "$@"', str(began), *argv[n:]]
        t0, asked = time.monotonic(), time.time()
        with open(log, "a", encoding="utf-8") as out:
            out.write(f"# {_now()} {shlex.join(argv)}\n")
            out.flush()
            proc = subprocess.Popen(words, stdout=out, stderr=subprocess.STDOUT, env={**self.env, **(env or {})},
                                    start_new_session=True)
            try:
                rc = proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                raise BudgetStop(f"the budget ended during {step['id']} ({step['kind']}); its process was stopped "
                                 f"(log {log})") from None
        seconds = time.monotonic() - t0
        if began.is_file():
            waited = min(seconds, max(0.0, float(began.read_text(encoding="utf-8").strip() or 0) - asked))
            began.unlink()
            seconds -= waited
            self.results["_waited"] = round(float(self.results.get("_waited") or 0.0) + waited, 1)
        if rc not in finished_codes:
            raise StepError(f"{step['id']} ({step['kind']}) exited {rc}: {why_stopped(log)}")
        return seconds


#: Words a door's line uses when it says why it stopped (its own refusal, or an error).
STOP_WORDS = ("Nothing ran", "refus", " needs ", "is absent", "Error", "error:", "cannot", "no such", "not found")


def why_stopped(log: Path) -> str:
    """The line of a command's log that says why it stopped (the last refusal or error line), else its last lines.
    THE BREAKAGE THIS PREVENTS: a refused sensitivity door's record quoted six lines of harmless warnings and cut
    off the one that named the missing receipt."""
    lines = [l.strip() for l in log.read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()]
    said = [l for l in lines if not l.startswith("#") and any(w in l for w in STOP_WORDS)]
    if said:
        return said[-1][:600]
    return " | ".join(lines[-4:])[:600]


# ------------------------------------------------------------------------------------------------ forecasts

def forecast_door_has(flag: str) -> bool:
    """Whether the installed forecast door takes a flag (read from its own parser, not guessed)."""
    import argparse
    try:
        from ..forecast_door import add_forecast_parser
    except ImportError:
        return False
    parser = argparse.ArgumentParser()
    add_forecast_parser(parser.add_subparsers())
    door = next(iter(parser._subparsers._group_actions[0].choices.values()))
    return flag in door._option_string_actions


def global_argv(ctx: Context, step: Mapping[str, Any], work: Path, *, stage: str | None) -> list[str]:
    argv = [*ctx.hex, "global", "--row", step["row"], "--source", step["source"], "--cycle", step["cycle"],
            "--hours", f"{float(step['hours']):g}", "--history-every-minutes", str(int(step.get("history_every_minutes", 180))),
            "--work-dir", str(work), "--forecast-arg=--physics-suite=gfs_v17"]
    if step.get("member"):
        argv += ["--member", str(step["member"])]
    if step.get("checkpoint_at") is not None:
        argv += [f"--forecast-arg=--checkpoint-hours={float(step['checkpoint_at']):g}"]
    if step.get("background"):
        # the state file at the restart hour only, where the door can (a state file each frame made a 60 km run 3.7
        # times slower); else at every frame
        if step.get("checkpoint_at") is not None and forecast_door_has("--background-hours"):
            argv += [f"--forecast-arg=--background-hours={float(step['checkpoint_at']):g}"]
        else:
            argv += ["--forecast-arg=--jedi-background"]
    if stage is None:   # the processor stages: mesh, static, init
        argv += ["--skip", "forecast", "--skip", "products", "--skip", "export", "--skip", "score"]
    else:
        # the observation scorecard follows a forecast stage unless skipped: investigate reads its own measure, and
        # the scorer's station fetches (minutes of processor and network time) would hold the step open
        argv += ["--stage", stage, "--skip", "score"]
    return argv


def step_base(ctx: Context, step: dict) -> dict:
    """A forecast through the global door: processor stages, the forecast on a card, then (for the case's own run)
    the standard products through the Rust renderer."""
    work = ctx.session.run_dir(step)
    # a run the session already holds for this step is reused, also when it finished after the plan was written.
    # THE BREAKAGE THIS PREVENTS: resuming Q1 with its base redone queued a second 72 h control over the finished
    # hour-69 control it was redone to pick up (18 Dec; stopped before it reached the card)
    if (step.get("cached") or ctx.session.find_run(step)) and M.history_frames(work):
        return {"run": str(work), "cached": True}
    timing = {}
    timing["prep_s"] = round(ctx.run(step, global_argv(ctx, step, work, stage=None),
                                     log=ctx.qdir / "logs" / f"{step['id']}-prep.log"), 1)
    step = {**step, "host_mib": HOST_MIB.get(("forecast_state" if step.get("background") else "forecast", step["row"]))}
    t = ctx.run(step, global_argv(ctx, step, work, stage="forecast"), card_mib=FORECAST_MIB.get(step["row"], 31_600),
                est_s=step.get("quote", {}).get("card_s"), name=f"hcinv-{step['kind']}-{step['row']}",
                log=ctx.qdir / "logs" / f"{step['id']}-forecast.log")
    timing["forecast_s"] = round(t, 1)
    if step.get("products"):
        timing["products_s"] = round(ctx.run(step, global_argv(ctx, step, work, stage="products"),
                                             log=ctx.qdir / "logs" / f"{step['id']}-products.log"), 1)
    ctx.session.record_run(step, work)
    ctx.session.record_rate({"stage": "forecast_state" if step.get("background") else "forecast", "mesh": step["row"],
                             "card_class": ctx.plan["card"].get("class"), "hours": float(step["hours"]),
                             "seconds": timing["forecast_s"]})
    return {"run": str(work), "timing": timing}


def step_truth(ctx: Context, step: dict) -> dict:
    """An analysis valid at the lead, on the case mesh, through the global door's init stage, or the rain that fell by then
    (processors only)."""
    work = ctx.session.truth_dir(step)
    if step["source"] == RAIN.SOURCE:
        seconds = ctx.run(step, RAIN.argv(step, work))
        ctx.session.record_rate({"stage": "rain_truth", "seconds": round(seconds, 1)})
        return {"init": str(work / "rain.npz")}
    init = work / "init" / "init.nc"
    if not init.is_file():
        argv = [*ctx.hex, "global", "--row", step["row"], "--source", step["source"], "--cycle", step["cycle"],
                "--hours", "1", "--work-dir", str(work), "--skip", "forecast", "--skip", "products",
                "--skip", "export", "--skip", "score"]
        t = ctx.run(step, argv)
        ctx.session.record_rate({"stage": "init", "mesh": step["row"], "source": step["source"], "seconds": round(t, 1)})
    return {"init": str(init)}


# ------------------------------------------------------------------------------------------------ the adjoint

#: host memory a derivative door's lease asks above the door's own price (MiB)
ADJOINT_HOST_MARGIN_MIB = 2_048
#: host memory the lease adds for the kernels a first run compiles ahead, and the cap the door's compile pool is given
#: (compile_memory.MEMORY_ENVIRONMENT), so the job stays inside its lease.  It holds the largest kernel measured.  THE
#: BREAKAGE THIS PREVENTS: Q1's 120 km sensitivity window declared 54,023 MiB, reached 98,857 with 24 compile workers
#: beside it, and the machine ran out of memory (19 Dec 2026).
KERNEL_COMPILE_MIB = 16_384

#: native's sea-ice threshold (xice_threshold) and the categories its conversions write (mpas_atmphys_landuse.F)
XICE_THRESHOLD = 0.02


def ice_crossings(d, init0: Path) -> list[dict]:
    """Convert the columns whose ice crossed the threshold between the run's start and the frame, by MPAS's own rule
    (mpas_atmphys_update_surface.F sst_update, ported in woof.hex.mpasphys.surface_update_v842, and the engine's
    woof.hex.engine_ice_crossing): new ice becomes sea ice (xland 1, isice, soil 16, no vegetation, deep soil 271.4 K,
    soil at the skin, saturated and frozen, ice albedo); melted ice becomes open water (xland 2, iswater, soil 14,
    deep soil and soil at the SST, saturated, no snow, water albedo).  A frame carries the ice but not the categories.
    Any other column whose frame ice reaches the threshold without the ice category gets native init's conversion
    too, the rule the forecast driver admits a start by (woof.hex.surface_signature).
    THE BREAKAGE THIS PREVENTS: the hour-69 start of the 120 km run carried one column that froze during the run with
    its 00Z categories, and the forecast driver inside the sensitivity door refused it twice: "1 sea-ice column(s)
    (xice >= 0.02) carry xland 2 instead of native's 1", then "... carry a vegetation category other than isice (15):
    cells [21807]" (18 Dec)."""
    from netCDF4 import Dataset
    v = d.variables
    if "xice" not in v or "xland" not in v or "ivgtyp" not in v:
        return []
    with NETCDF, Dataset(init0) as d0:
        o = np.asarray(d0.variables["xice"][:], dtype=np.float32).reshape(-1)
        xl0 = np.asarray(d0.variables["xland"][:], dtype=np.float32).reshape(-1)
    x = np.asarray(v["xice"][:], dtype=np.float32).reshape(-1)
    xl = np.asarray(v["xland"][:], dtype=np.float32).reshape(-1)
    ivg = np.asarray(v["ivgtyp"][:]).reshape(-1).astype(np.int64)
    isice = int(np.asarray(v["isice_lu"][:]).reshape(-1)[0]) if "isice_lu" in v else 15
    iswater = int(np.asarray(v["iswater_lu"][:]).reshape(-1)[0]) if "iswater_lu" in v else 17
    thr = np.float32(XICE_THRESHOLD)
    froze = (x >= thr) & ((ivg != isice) | (xl >= 1.5))
    melted = (xl0 < 1.5) & (x < thr) & (o >= thr) & (ivg == isice)
    if not (froze.any() or melted.any()):
        return []

    def put(name, mask, value):
        if name not in v:
            return
        var = v[name]
        a = np.asarray(var[:])
        cells = a.reshape(-1).size == mask.size
        flat = a.reshape(-1) if cells else a.reshape(mask.size, -1)   # (nCells,) or (nCells, nSoilLevels)
        val = np.asarray(value)
        if val.ndim and val.size == mask.size:
            val = val.reshape(-1) if cells else val.reshape(-1, 1)
        m = mask if cells else mask[:, None]
        var[:] = np.where(m, val, flat).astype(a.dtype).reshape(a.shape)

    skin = np.asarray(v["skintemp"][:], dtype=np.float32).reshape(-1) if "skintemp" in v else None
    sst = np.asarray(v["sst"][:], dtype=np.float32).reshape(-1) if "sst" in v else skin
    # open water or vegetated -> sea ice
    put("ivgtyp", froze, isice)
    put("isltyp", froze, 16)
    put("vegfra", froze, 0.0)
    put("xland", froze, 1.0)
    put("tmn", froze, 271.4)
    if skin is not None:
        put("tslb", froze, skin)
    put("smois", froze, 1.0)
    put("sh2o", froze, 0.0)
    put("sfc_albbck", froze, 0.80)
    # sea ice -> open water
    put("ivgtyp", melted, iswater)
    put("isltyp", melted, 14)
    put("vegfra", melted, 0.0)
    put("xland", melted, 2.0)
    if sst is not None:
        put("tmn", melted, sst)
        put("tslb", melted, sst)
    for name in ("snow", "snowc", "snowh"):
        put(name, melted, 0.0)
    put("smois", melted, 1.0)
    put("sh2o", melted, 1.0)
    put("sfc_albbck", melted, 0.08)
    if "seaice" in v:
        put("seaice", froze | melted, (x > 0).astype(np.float32))
    out = []
    for word, mask in (("froze", froze), ("melted", melted)):
        if mask.any():
            cells = ", ".join(str(int(i)) for i in np.flatnonzero(mask)[:8])
            out.append({"field": "surface categories", "why": f"{int(mask.sum())} column(s) {word} between the run's "
                        f"start and the frame (cells {cells}); converted by MPAS's sst_update rule"})
    return out


#: Forecast words only a control run needs, and whether each takes a value: its checkpoint and its state files.
CONTROL_ONLY_WORDS = {"--checkpoint-hours": True, "--background-hours": True, "--jedi-background-hours": True,
                      "--jedi-background": False}


def drop_control_words(words: Sequence[Any]) -> list[str]:
    """A control's forecast words without its checkpoint and state-file words, in either spelling (``--x=V``, ``--x V``).
    THE BREAKAGE THIS PREVENTS: on a card that takes the gradient on the case's own mesh, the hour-69 start kept the
    control's ``--background-hours=69``, and the driver refuses an hour outside the 3 h window ("must name a whole step
    within the run")."""
    out, skip = [], False
    for word in (str(w) for w in words):
        if skip:
            skip = False
            continue
        key, eq, _ = word.partition("=")
        if key in CONTROL_ONLY_WORDS:
            skip = CONTROL_ONLY_WORDS[key] and not eq
            continue
        out.append(word)
    return out


def write_midrun_start(run_dir: Path, valid: datetime, out_dir: Path) -> dict:
    """The run's state at one history frame written as a start: a run folder (``out_dir``) whose init carries the
    frame's dycore state, scalars, land and sea state, and whose plan is the run's own with its start time moved to
    the frame.  The derivative door then steps the forecast's own model from that hour.  Fields a frame does not
    carry (the reference state, the static land and soil categories) stay the run's own."""
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    states = M.history_frames(run_dir, M.STATE_RE)
    histories = M.history_frames(run_dir)
    frames = [f for f in (states.get(valid), histories.get(valid)) if f is not None]
    if not frames:
        raise StepError(f"{run_dir}: no state file or history frame valid at {valid:%Y-%m-%d %HZ}")
    hist = frames[0]
    init0 = run_dir / "init" / "init.nc"
    plan0 = run_dir / "global-plan.json"
    if not init0.is_file() or not plan0.is_file():
        raise StepError(f"{run_dir} holds no init/init.nc or global-plan.json: not a woof hex global run folder")
    target = out_dir / "init" / "init.nc"
    target.parent.mkdir(parents=True, exist_ok=True)
    pending = target.with_name(target.name + ".part")
    shutil.copyfile(init0, pending)
    copied, kept = [], []
    stamp = valid.strftime("%Y-%m-%d_%H:%M:%S")
    with NETCDF, Dataset(pending, "a") as d:
        sources = [Dataset(f) for f in frames]
        try:
            for name, names in MIDRUN_FIELDS.items():
                if name not in d.variables:
                    continue
                dst = d.variables[name]
                done, why = False, []
                for h in sources:   # the state file first, then the history frame of the same hour
                    src_name = next((n for n in names if n in h.variables), None)
                    if src_name is None:
                        why.append(f"{Path(h.filepath()).name}: not carried")
                        continue
                    src = h.variables[src_name]
                    if int(np.prod(src.shape)) == int(np.prod(dst.shape)):
                        dst[:] = np.asarray(src[:]).reshape(dst.shape)
                        copied.append(f"{name} ({Path(h.filepath()).name.split('.')[0]}"
                                      + (f" {src_name})" if src_name != name else ")"))
                        done = True
                        break
                    why.append(f"{Path(h.filepath()).name}: shape {tuple(src.shape)}, the start's {tuple(dst.shape)}")
                if not done:
                    kept.append({"field": name, "why": "; ".join(why)})
            for name, without in MIDRUN_MADE.items():
                h = next((h for h in sources if name in h.variables), None)
                if h is None:
                    kept.append({"field": name, "why": f"no frame carries it: {without}"})
                    continue
                src = h.variables[name]
                if name not in d.variables:
                    made = d.createVariable(name, "f4", d.variables["qv"].dimensions)
                    made.setncatts({k: src.getncattr(k) for k in src.ncattrs() if k != "_FillValue"})
                dst = d.variables[name]
                dst[:] = np.asarray(src[:]).reshape(dst.shape)
                copied.append(f"{name} ({Path(h.filepath()).name.split('.')[0]})")
            surface = write_run_surface(sources, target.parent)
        finally:
            for h in sources:
                h.close()
        # the surface categories follow the frame's ice (see ice_crossings); the run's own start is the 'before'
        kept.extend(ice_crossings(d, init0))
        # the start time a forecast driver reads first (its config_start_time attribute, then xtime).  THE BREAKAGE
        # THIS PREVENTS: the hour-69 start kept the run's 00Z attribute and the forecast driver inside the sensitivity
        # door stopped ("--start-time '2026-12-17_21:00:00' disagrees with the init's config_start_time", 18 Dec)
        if "config_start_time" in d.ncattrs():
            d.setncattr("config_start_time", stamp)
        for name in ("xtime", "initial_time"):
            if name in d.variables:
                var = d.variables[name]
                width = var.shape[-1]
                chars = np.array(list(stamp.ljust(width, " ")[:width]), dtype="S1")
                if var.ndim == 2:
                    var[0, :] = chars
                else:
                    var[:] = chars
    pending.replace(target)
    # the gfs_v17 physics start (land, sea surface, ozone) is built by the start door from the GFS analysis named in
    # the init's receipt, dated at the window's start.  THE BREAKAGE THIS PREVENTS: without the receipt beside the
    # hour-N init, the sensitivity door refused after the card lease began ("the gfs_v17 start needs the GFS
    # analysis this init was made from", 18 Dec, 2 h 40 min queued for a 4 s refusal).
    for name in ("init-source-receipt.json",):
        if (init0.parent / name).is_file():
            shutil.copyfile(init0.parent / name, target.parent / name)
    plan = json.loads(plan0.read_text(encoding="utf-8"))
    words = list(plan.get("commands", {}).get("forecast", []))
    if "--start-time" in words:
        words[words.index("--start-time") + 1] = stamp
    words = drop_control_words(words)
    plan["commands"]["forecast"] = words
    plan["start_time"] = stamp
    plan.setdefault("paths", {})["init"] = str(target)
    plan["midrun"] = {"of_run": str(run_dir), "frame": str(hist), "valid": stamp}
    (out_dir / "global-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    receipt = {"schema": "gpuwm-hex.investigate-midrun-start/v1", "run": str(run_dir),
               "frames": {str(f): sha256(f) for f in frames}, "frame": str(hist), "valid": stamp, "init": str(target), "init_sha256": sha256(target),
               "fields_from_frame": copied, "fields_from_the_run_start": kept + [
                   {"field": "rho_base, theta_base, static and soil categories", "why": "a frame does not carry them; "
                    "they change during a forecast only where ice forms or melts, and those columns are converted "
                    "(ice_crossings)"},
                   {"field": "the gfs_v17 physics start", "why": "built by the gfs_v17 start door from the GFS analysis "
                    "the run started from (its init-source-receipt.json), dated at the window's start; "
                    + ("its soil, snow, land skin and sea-ice skin are then set to the frame's" if surface["written"] else
                       "its land is the analysis's own: " + surface["why"])},
                   {"field": "physics memory no frame holds", "why": NOT_IN_A_FRAME}],
               "run_surface": surface}
    (out_dir / "midrun-start.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


#: What the model carries from step to step that no history frame or state file holds, so a mid-run start opens on the
#: start's own value.  Only a checkpoint holds it.
NOT_IN_A_FRAME = ("the ocean's near-surface warm layer and cool skin and Noah-MP's canopy, snow layers and water table are the "
                  "start's; the convective cloud radiation's first call reads, the precipitation of the step before that the "
                  "land reads, and the microphysics heating of the step before are a first step's")


def write_run_surface(sources: Sequence[Any], folder: Path) -> dict:
    """The land and sea-ice state of the open frames ``sources`` as ``folder``/run-surface.npz, for the gfs_v17 start
    door.  Nothing is written when a field is missing: a soil column from one time under snow of another is neither."""
    from ..gfs_v17_start import RUN_SURFACE_FILE
    found, missing = {}, []
    for name, source in RUN_SURFACE_FIELDS.items():
        h = next((h for h in sources if source in h.variables), None)
        if h is None:
            missing.append(source)
            continue
        values = np.asarray(h.variables[source][:], np.float64)
        found[name] = values[0] if values.shape[0] == 1 else values
    path = Path(folder) / RUN_SURFACE_FILE
    path.unlink(missing_ok=True)
    if missing:
        return {"written": False, "why": f"no frame carries {', '.join(missing)}"}
    np.savez(path, **found)
    return {"written": True, "file": str(path), "fields": list(RUN_SURFACE_FIELDS.values())}


def step_midrun_start(ctx: Context, step: dict) -> dict:
    grad_run = ctx.results.get("gradient_run") or ctx.results.get("case_run")
    if not grad_run:
        raise StepError("no run to take the state from")
    valid = datetime.strptime(ctx.plan["case"]["cycle"], "%Y-%m-%dT%H") + timedelta(hours=float(step["at_h"]))
    out = ctx.qdir / "work" / f"midrun-{step['row']}-h{float(step['at_h']):g}"
    if ctx.dry:
        return {"start": str(out)}
    receipt = write_midrun_start(Path(grad_run["run"]), valid, out)
    return {"start": str(out), "receipt": receipt}


ADJOINT_RADIUS_KM = 600.0

#: The exits of a derivative door that ran to its end: its check passed (0), failed (3) or could not be judged (4), each
#: with a receipt. THE BREAKAGE THIS PREVENTS (a 120 km window from a forecast's hour 69, 19 Dec 2026): the gradient's own
#: check failed, the door exited 3, and the question stopped there, an hour of card time in. The members that test the
#: direction and the report's line on the failed check were never reached.
CHECKED_CODES = (0, 3, 4)


def adjoint_region(ctx: Context) -> dict:
    """The adjoint's measure region: a 600 km circle about the feature's centre at the lead (the low the question is
    about, found on the case's own run).  A circle, not a lat-lon box: a box about a low near 180 degrees crosses the
    date line."""
    feature = ctx.results.get("feature")
    if not feature:
        raise StepError("the feature is not placed: the step that finds it did not run")
    return {"circle": {"lat": round(float(feature["lat"]), 3), "lon": round(float(feature["lon"]), 3),
                       "radius_km": ADJOINT_RADIUS_KM}}


def step_sensitivity(ctx: Context, step: dict) -> dict:
    start = ctx.results.get("midrun_start", {}).get("start")
    if not start:
        raise StepError("no mid-run start")
    out = ctx.qdir / "work" / f"{step['kind']}-{step['row']}"
    if out.exists() and not ctx.dry:
        # an earlier attempt's scratch goes before the door runs again (its log stays in logs/).  THE BREAKAGE THIS
        # PREVENTS: a resumed sensitivity step was refused after 6 h in the card queue because the failed attempt's
        # physics start was still there ("physics initialization destination already exists", 18 Dec)
        shutil.rmtree(out)
    region = adjoint_region(ctx)
    c = region["circle"]
    door = "sensitivity" if step["kind"] == "sensitivity" else "param-grad"
    argv = [*ctx.hex, door, "--suite", "gfs_v17", "--mesh", ctx.results["gradient_mesh"], "--init", start,
            "--steps", str(int(step["steps"])), "--circle", f"{c['lat']:g},{c['lon']:g},{c['radius_km']:g}",
            "--out", str(out)]
    argv += ["--metric", step["metric"]]
    if step["kind"] == "sensitivity":
        argv += ["--check", step.get("check", "full")]   # a plan written before the short check was quoted the full one
    if step.get("levels") and step["metric"] != "ps":
        argv += ["--levels", step["levels"]]
    from . import investigate_plan as P
    gradient = step.get("gradient") or {}
    offload = gradient.get("offload")
    if offload is None:
        # a plan written before the plan named the door's memory route: the price it carries is the offload price
        offload = True
    price = (gradient.get("price_mib") if gradient.get("offload") is not None else
             gradient.get("offload_price_mib") or gradient.get("price_mib")) or 24_000
    cells = P.MESHES[step["row"]]["cells"]
    # the door's memory route named outright, and a lease of its price for that route.  THE BREAKAGE THIS PREVENTS: a
    # plan with no route left the door to choose from the card's free memory; it chose the tape on the card (30,556
    # MiB against 32,149 free) inside a 23,796 MiB lease priced for host offload (Q1, 18 Dec)
    card_mib = lease_card_mib(price, (ctx.plan.get("card") or {}).get("total_mib"))
    step = {**step, "host_mib": adjoint_host_mib(cells, int(step["steps"]), offload=offload, door=door,
                                                 card_mib=card_mib) + KERNEL_COMPILE_MIB}
    t = ctx.run(step, argv, card_mib=card_mib, est_s=step.get("quote", {}).get("card_s"),
                name=f"hcinv-{door}-{step['row']}",
                env={"WOOF_HEX_GFS_V17_OFFLOAD": "1" if offload else "0",
                     compile_memory.MEMORY_ENVIRONMENT: str(KERNEL_COMPILE_MIB)},
                finished_codes=CHECKED_CODES)
    if not ctx.dry and gradient_status(out)["verdict"] is None:
        raise StepError(f"{step['id']} ({step['kind']}) left no receipt with a verdict in {out}: "
                        f"{why_stopped(ctx.qdir / 'logs' / (step['id'] + '-' + step['kind'] + '.log'))}")
    ctx.session.record_rate({"stage": step["kind"], "mesh": step["row"], "card_class": ctx.plan["card"].get("class"),
                             "steps": int(step["steps"]), "seconds": round(t, 1), **check_seconds(out)})
    receipt = out / "receipt.json"
    status = gradient_status(out)
    return {"out": str(out), "region": region, "receipt": str(receipt) if receipt.is_file() else None,
            "verdict": status.get("verdict"), "reach": status.get("reach"), "status": status, "seconds": round(t, 1)}


def lease_card_mib(price_mib: int, total_mib: int | None) -> int:
    """The card memory an adjoint's lease asks for: the door's price and a margin, never more than the card (the
    pool's ceiling)."""
    asked = int(price_mib) + 1_000
    return min(asked, int(total_mib) - 458) if total_mib else asked


def adjoint_host_mib(cells: int, steps: int, *, offload: bool, door: str, card_mib: int) -> int:
    """The host memory (MiB) an adjoint's lease asks for: the door's own price for the memory route the step names
    (gfs_v17_door.host_need_mib) and a fixed margin.  With the tape on the card, the door keeps a share of the leased
    card for it and pins the rest on the host, so the price takes that share.
    THE BREAKAGES THIS PREVENTS: priced without the route, the 120 km window of 15 steps asked for 57,739 MiB where
    host offload needs 50,555, more than a shared 128 GB machine had free; and a 15 % margin asked for 61,155 MiB,
    and that lease waited 10 to 400 MiB short of host room (18 Dec 2026)."""
    from ..ad import gfs_v17_door as G
    share = None if offload else G.tape_card_share_mib(card_mib)
    return G.host_need_mib(cells, 3 * cells, 55, steps, offload=offload, tape_card_mib=share,
                           door=door) + ADJOINT_HOST_MARGIN_MIB


def gradient_files(folder: Path) -> list[Path]:
    """The files of a door's gradient on the mesh, offered or withheld (``sensitivity*.nc``, ``gradient*.nc``). THE BREAKAGE
    THIS PREVENTS: with the gradient withheld, the first file by name was the map's plane, dJ_dtheta_m.nc on 181 x 360
    points, and the step that places the edits stopped on its shape."""
    return sorted(p for pattern in ("sensitivity*.nc", "gradient*.nc") for p in Path(folder).glob(pattern))


def _gradient_field(nc: Path, prefer: Sequence[str] = ("dJ_dtheta_m", "dJ_dtheta")) -> tuple[str, np.ndarray]:
    """The theta gradient from the door's output: the file named (``nc``), else any file the door wrote beside it
    (a field its own check withheld goes to sensitivity.UNCHECKED.nc or a .NOT-JUDGEABLE / .FAILED-CHECK file)."""
    from woof.netcdf_bridge import open_dataset
    nc = Path(nc)
    names = []
    for path in [nc] + [p for p in gradient_files(nc.parent) if p != nc]:
        with open_dataset(path) as ds:
            for name in prefer:
                if name in ds.variables:
                    return name, np.asarray(ds.variables[name][:], np.float64)
            names += sorted(ds.variables)[:6]
    raise StepError(f"{nc.parent} holds no {' or '.join(prefer)} in any file (it holds {', '.join(names[:12])})")


def gradient_source(nc: Path, prefer: Sequence[str] = ("dJ_dtheta_m", "dJ_dtheta")) -> str:
    """Which file the theta gradient was read from, for the report (offered, or withheld by its own check)."""
    from woof.netcdf_bridge import open_dataset
    nc = Path(nc)
    for path in [nc] + [p for p in gradient_files(nc.parent) if p != nc]:
        with open_dataset(path) as ds:
            if any(n in ds.variables for n in prefer):
                return str(path)
    return ""


def find_gradient_file(out: Path) -> Path:
    """The gradient file the door wrote: its receipt's outputs.sensitivity (offered fields); when the theta field was
    withheld by its own check, the file it was written to instead (whether it places an edit: failed_gradient)."""
    out = Path(out)
    receipt = out / "receipt.json"
    if receipt.is_file():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        named = (doc.get("outputs") or {}).get("sensitivity")
        if named and Path(named).is_file():
            return Path(named)
    for name in ("sensitivity.nc", "gradient.nc"):
        if (out / name).is_file():
            return out / name
    hits = gradient_files(out)
    if not hits:
        raise StepError(f"{out}: no gradient file")
    return hits[0]


def check_seconds(out: Path) -> dict:
    """What the door's check cost: its runs of the window and their seconds, from the receipt's stages ({} without one)."""
    receipt = Path(out) / "receipt.json"
    if not receipt.is_file():
        return {}
    stages = json.loads(receipt.read_text(encoding="utf-8")).get("stages") or []
    runs = [float(s.get("seconds") or 0.0) for s in stages if str(s.get("stage", "")).startswith("nudged forward")]
    return {"check_s": round(sum(runs), 1), "check_forwards": len(runs)} if runs else {}


def gradient_status(out: Path) -> dict:
    """The door's own verdict on the gradient and the fields it offered or withheld."""
    receipt = Path(out) / "receipt.json"
    if not receipt.is_file():
        return {"verdict": None}
    doc = json.loads(receipt.read_text(encoding="utf-8"))
    check = doc.get("check") or {}
    outs = doc.get("outputs") or {}
    return {"verdict": check.get("verdict"), "offered": check.get("offered"), "line": check.get("line"),
            "multipliers": {f: d.get("verdict") for f, d in (check.get("alone") or {}).items() if isinstance(d, dict)},   # param-grad
            "offered_fields": outs.get("offered") or check.get("offered_fields"),
            "withheld_fields": outs.get("withheld") or check.get("withheld_fields"),
            "metric": doc.get("metric"), "params": doc.get("params"), "reach": check.get("reach"), "damped": doc.get("damped")}


def aim_edits(gradient_nc: Path, start_init: Path, region: Mapping[str, Any], *, delta_k: float = 1.0,
              radius_km: float = 400.0, decoy_min_km: float = 1800.0, leave_out: Sequence[int] = ()) -> dict:
    """Place a thermal edit where the gradient's temperature sensitivity is strongest, and a decoy where it is near
    zero.  The gradient's own variable is the start's theta at fixed density, so the edits perturb theta at fixed
    density (balance "none") over a few hundred kilometres, in the layer that carries most of the gradient there."""
    from woof.netcdf_bridge import open_dataset
    name, g = _gradient_field(Path(gradient_nc))
    with open_dataset(Path(start_init)) as ds:
        lat = np.degrees(np.asarray(ds.variables["latCell"][:], np.float64))
        lon = M.wrap180(np.degrees(np.asarray(ds.variables["lonCell"][:], np.float64)))
        area = np.asarray(ds.variables["areaCell"][:], np.float64)
        rho = np.asarray(ds.variables["rho"][0], np.float64)
        th = np.asarray(ds.variables["theta"][0], np.float64)
        qv = np.asarray(ds.variables["qv"][0], np.float64)
    ncell = lat.size
    g = np.squeeze(g)
    if g.shape[0] != ncell:
        g = g.T   # (levels, cells) -> (cells, levels)
    if g.shape[0] != ncell:
        raise StepError(f"{name} has shape {g.shape}, which does not match the start's {ncell} cells")
    if len(leave_out):   # the few columns where the model does not follow the gradient to the size of an edit
        g = np.array(g, np.float64)
        g[np.asarray(leave_out, int)] = 0.0
    p = M.P0 * (M.RD * rho * th * (1.0 + M.RV / M.RD * qv) / M.P0) ** (M.CP / M.CV)
    # the column of each cell, weighted by the gradient's magnitude; summed over a disc of radius_km
    xyz = M.unit_xyz(lat, lon)
    col = np.abs(g).sum(axis=1)
    peak_cells = np.argsort(col)[::-1][:400]
    feature_lat, feature_lon = float(region["circle"]["lat"]), float(region["circle"]["lon"])

    def disc_sum(c):
        d = M.EARTH_RADIUS_KM * np.arccos(np.clip(xyz @ xyz[c], -1.0, 1.0))
        w = np.clip(1.0 - np.maximum(d - radius_km, 0.0) / (0.5 * radius_km), 0.0, 1.0)
        return w, (g * w[:, None]).sum(axis=0)

    best = None
    for c in peak_cells[:120]:
        w, by_level = disc_sum(c)
        if best is None or np.abs(by_level).sum() > np.abs(best[2]).sum():
            best = (c, w, by_level)
    c, w, by_level = best
    strong = np.nonzero(np.abs(by_level) >= 0.3 * np.abs(by_level).max())[0]
    k0, k1 = int(strong.min()), int(strong.max())
    p_bottom = float(np.median(p[w > 0.5, k0])) / 100.0 + 25.0
    p_top = float(np.median(p[w > 0.5, k1])) / 100.0 - 25.0
    layer = {"bottom_hpa": round(min(1050.0, p_bottom), 1), "top_hpa": round(max(50.0, p_top), 1), "taper_hpa": 50.0}
    sign = float(np.sign(by_level[k0:k1 + 1].sum()))
    predicted = float((g[:, k0:k1 + 1] * w[:, None]).sum() * delta_k * (1.0 + 1.61 * float(np.mean(qv[w > 0.5, k0]))))
    # the decoy: the disc whose summed gradient in the same layer is smallest, far from the target and the box,
    # at a similar latitude
    candidates = np.nonzero((np.abs(lat - lat[c]) <= 15.0) &
                            (M.EARTH_RADIUS_KM * np.arccos(np.clip(xyz @ xyz[c], -1, 1)) >= decoy_min_km) &
                            (M.distance_km(lat, lon, feature_lat, feature_lon) >= decoy_min_km))[0]
    if candidates.size == 0:
        raise StepError("no place for a decoy edit at a similar latitude far from the target")
    pick = candidates[np.linspace(0, candidates.size - 1, min(300, candidates.size)).astype(int)]
    decoy = None
    for d in pick:
        wd, lv = disc_sum(d)
        s = abs(float(lv[k0:k1 + 1].sum()))
        if decoy is None or s < decoy[1]:
            decoy = (d, s, wd)
    d, dsum, wd = decoy
    decoy_predicted = float((g[:, k0:k1 + 1] * wd[:, None]).sum() * delta_k)

    def edit(at, dk):
        return {"kind": "thermal", "region": {"circle": {"lat": round(float(lat[at]), 2), "lon": round(float(lon[at]), 2),
                                                         "radius_km": radius_km, "taper_km": 0.5 * radius_km}},
                "layer": layer, "delta_t_k": dk, "balance": "none"}
    members = [
        {"name": "target-plus", "about": f"+{delta_k:g} K where the gradient is strongest", "edits": [edit(c, delta_k)]},
        {"name": "target-minus", "about": f"-{delta_k:g} K at the same place", "edits": [edit(c, -delta_k)]},
        {"name": "decoy", "about": f"+{delta_k:g} K where the gradient is near zero", "edits": [edit(d, delta_k)]},
    ]
    units = "the measure's units"
    source = gradient_source(Path(gradient_nc))
    withheld = any(w in Path(source).name for w in ("UNCHECKED", "NOT-JUDGEABLE", "FAILED"))
    return {"gradient_field": name, "gradient_file": source, "gradient_offered": not withheld,
            "columns_left_out": len(leave_out),
            "target": {"lat": round(float(lat[c]), 2),
            "lon": round(float(lon[c]), 2), "levels_1based": [k0 + 1, k1 + 1], "layer": layer,
            "gradient_sign": sign, "predicted_change_plus": predicted},
            "decoy": {"lat": round(float(lat[d]), 2), "lon": round(float(lon[d]), 2),
                      "predicted_change": decoy_predicted, "ratio_to_target": abs(decoy_predicted) / max(abs(predicted), 1e-30)},
            "members": members, "delta_k": delta_k, "radius_km": radius_km,
            "rule": "the disc of radius_km with the largest summed |gradient| among the 120 strongest columns; the "
                    "layer of levels carrying at least 30 % of its peak; the decoy the disc at a similar latitude "
                    f"(within 15 degrees), at least {decoy_min_km:g} km from the target and the measure, whose summed "
                    "gradient in that layer is smallest; prediction = the gradient's temperature part times the change "
                    "(theta_m = theta (1 + 1.61 qv))", "units": units}


def failed_gradient(out: Path) -> str | None:
    """Why the gradient in ``out`` may not place an edit (woof.hex.ad.gfs_v17_verdict.places_edits: its derivative is wrong,
    or the model answers a 1 K edit by too different an amount).  None when it may."""
    from ..ad.gfs_v17_verdict import FAIL, places_edits
    receipt = Path(out) / "receipt.json"
    check = (json.loads(receipt.read_text(encoding="utf-8")).get("check") or {}) if receipt.is_file() else {}
    if "FAILED" in Path(gradient_source(find_gradient_file(Path(out)))).name:
        check = {**check, "verdict": FAIL}
    allowed, why = places_edits(check)
    return None if allowed else (f"{why}, and no cause is named" if why.endswith("places no edit") else
                                 f"{why}; so it places no edit and no cause is named")


def step_aim_edits(ctx: Context, step: dict) -> dict:
    sens = ctx.results.get("sensitivity")
    if not sens:
        raise StepError("no sensitivity result")
    failed = failed_gradient(Path(sens["out"]))
    if failed:
        aim = {"gradient_failed": failed, "gradient_offered": False, "members": []}
        path = ctx.qdir / "aim.json"
        path.write_text(json.dumps(aim, indent=2) + "\n", encoding="utf-8")
        ctx.echo(f"[{step['id']}] {failed}")
        return {"aim": str(path), **aim}
    nc = find_gradient_file(Path(sens["out"]))
    aim = aim_edits(nc, Path(ctx.results["midrun_start"]["start"]) / "init" / "init.nc", sens["region"],
                    delta_k=float(step.get("delta_k", 1.0)),
                    leave_out=(((sens.get("reach") or {}).get("where") or {}).get("columns") or ()))
    keep = set(ctx.plan["values"].get("members") or ["target-plus", "target-minus", "decoy"])
    aim["members"] = [m for m in aim["members"] if m["name"] in keep]
    path = ctx.qdir / "aim.json"
    path.write_text(json.dumps(aim, indent=2) + "\n", encoding="utf-8")
    return {"aim": str(path), **aim}


# ------------------------------------------------------------------------------------------------ edited members

def find_restart_files(run_dir: Path, valid: datetime) -> dict:
    """The control's checkpoint and its state file (mpasout, the background file) at an hour (--checkpoint-hours)."""
    fc = Path(run_dir) / "forecast"
    stamps = (valid.strftime("%Y-%m-%d_%H"), valid.strftime("%Y%m%d%H"), valid.strftime("%Y-%m-%dT%H"),
              valid.strftime("%Y-%m-%d_%H.%M.%S"))
    states = M.history_frames(run_dir, M.STATE_RE)
    background = states.get(valid)
    candidates = [p for p in fc.rglob("*") if p.is_file() and ("checkpoint" in p.name.lower() or p.suffix == ".pkl")
                  and not p.name.endswith((".json", ".part", ".tmp"))]
    ckpts = sorted(p for p in candidates if any(t in p.name or t in str(p.parent.name) for t in stamps))
    if not ckpts:
        raise StepError(f"{fc}: no checkpoint at {valid:%Y-%m-%d %HZ} (was the run made with --checkpoint-hours?)")
    if background is None:
        raise StepError(f"{fc}: no state file (mpasout) at {valid:%Y-%m-%d %HZ} (did the run write its background "
                        "file there?)")
    return {"checkpoint": str(ckpts[-1]), "background": str(background)}


def step_restart_members(ctx: Context, step: dict) -> dict:
    """Each member: the aimed edits applied (through hillclimb edit's own apply_edits) to the control's state at the
    window's start, then the forecast resumed from the control's checkpoint with that state as its analysis, to the
    lead.  A "restart-control" member resumes with the state unedited, so a member's
    difference is its edit's and not the restart's."""
    try:
        from .edit_apply import apply_edits
    except ImportError:
        raise StepError("hillclimb edit's apply_edits is not in this install (woof.hex.hillclimb.edit_apply); the "
                        "confirming members need it") from None
    if (ctx.results.get("aim_edits") or {}).get("gradient_failed"):
        return {"members": [], "why": "no member was run: " + ctx.results["aim_edits"]["gradient_failed"]}
    case_run = Path(ctx.results["case_run"]["run"])
    cycle = datetime.strptime(ctx.plan["case"]["cycle"], "%Y-%m-%dT%H")
    at = cycle + timedelta(hours=float(step["at_h"]))
    files = find_restart_files(case_run, at)
    plan = json.loads((case_run / "global-plan.json").read_text(encoding="utf-8"))
    # the control's own forecast words, less what only the control needs: its checkpoint and a state file each frame
    # (a member resumes from that checkpoint; it writes neither)
    words = drop_control_words(plan["commands"]["forecast"])
    aim = ctx.results.get("aim_edits", {})
    members = [{"name": "restart-control", "about": "the control's state, unedited", "edits": []}] + list(aim.get("members", []))
    out_root = ctx.qdir / "work" / "members"
    done, lines = [], []
    for member in members:   # the edits on the processors, before the card is taken
        mdir = out_root / member["name"]
        mdir.mkdir(parents=True, exist_ok=True)
        analysis = Path(files["background"])
        receipt = None
        if member["edits"]:
            analysis = mdir / "analysis.nc"
            # the state file carries no mesh: the run's own start supplies it (and the heights and base state)
            receipt = apply_edits(member["edits"], files["background"], analysis, grid=case_run / "init" / "init.nc",
                                  suite="gfs_v17")
            (mdir / "edit-receipt.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n", encoding="utf-8")
        argv = [*ctx.hex] + _replace(words, {"--out": str(mdir / "forecast"), "--scratch": str(mdir / "scratch")}) + \
            ["--restart-from", files["checkpoint"], "--da-analysis", str(analysis)]
        env = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in ((receipt or {}).get("forecast_env") or {}).items())
        log = ctx.qdir / "logs" / f"{step['id']}-{member['name']}.log"
        lines += [f"t=$(date +%s)", f"{env + ' ' if env else ''}{shlex.join(str(a) for a in argv)} > {shlex.quote(str(log))} 2>&1 "
                  f"|| {{ echo {member['name']} failed $? >> {shlex.quote(str(out_root / 'times.txt'))}; exit 3; }}",
                  f"echo {member['name']} $(( $(date +%s) - t )) >> {shlex.quote(str(out_root / 'times.txt'))}"]
        done.append({"name": member["name"], "about": member.get("about"), "run": str(mdir),
                     "edits": member["edits"], "edit_receipt": str(mdir / "edit-receipt.json") if receipt else None})
    # every member in one card lease: on a shared queue, separate leases let other jobs in between them
    script = out_root / "members.sh"
    (out_root / "times.txt").write_text("", encoding="utf-8")
    script.write_text("#!/bin/bash\nset -u\n" + "\n".join(lines) + "\n", encoding="utf-8")
    t = ctx.run({**step, "host_mib": HOST_MIB.get(("forecast_state", step["row"]), 40_000)}, ["bash", str(script)],
                card_mib=FORECAST_MIB.get(step["row"], 31_600), est_s=300 * len(members),
                name=f"hcinv-members-{step['row']}")
    seconds = {}
    for line in (out_root / "times.txt").read_text(encoding="utf-8").split("\n"):
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            seconds[parts[0]] = float(parts[1])
    for d in done:
        d["seconds"] = seconds.get(d["name"])
        if d["seconds"]:
            ctx.session.record_rate({"stage": "restart_member", "mesh": step["row"],
                                     "card_class": ctx.plan["card"].get("class"), "hours": float(step["hours"]),
                                     "seconds": d["seconds"]})
    _ = t
    return {"members": done, "restart": files}


def _replace(words: Sequence[str], values: Mapping[str, str]) -> list[str]:
    out = list(words)
    for flag, value in values.items():
        if flag in out:
            out[out.index(flag) + 1] = value
        else:
            out += [flag, value]
    return out


# ------------------------------------------------------------------------------------------------ other doors

def step_edit_set(ctx: Context, step: dict) -> dict:
    import importlib.util
    if importlib.util.find_spec("woof.hex.hillclimb.edit") is None and importlib.util.find_spec(
            "woof.hex.hillclimb.edit_spec") is None:
        raise StepError("hillclimb edit is not in this install; the what-if template runs through it")
    spec = {"schema": "gpuwm-hex.hillclimb-edit-set/v1", "name": ctx.qdir.name[:80],
            "base": {"mesh": step["row"], "source": step["source"], "cycle": step["cycle"], "suite": "gfs_v17",
                     "hours": float(step["hours"]), "history_every_hours": 3},
            "members": [{"name": m["name"], "edits": [{k: v for k, v in e.items() if v is not None} for e in m["edits"]]}
                        for m in step["members"]],
            "products": {"every_hours": float(step["hours"]), "maps": ["mslp", "precip", "t2m"]}}
    path = ctx.qdir / "edit-set.json"
    path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    out = ctx.qdir / "work" / "edit-set"
    t = ctx.run(step, [*ctx.hex, "hillclimb", "edit", "--spec", str(path), "--out", str(out)],
                card_mib=FORECAST_MIB.get(step["row"], 31_600), est_s=step.get("quote", {}).get("card_s"),
                name="hcinv-editset")
    return {"spec": str(path), "out": str(out), "seconds": round(t, 1)}


def step_zoom(ctx: Context, step: dict) -> dict:
    feature = ctx.results.get("feature") or {}
    region = ctx.plan["question"].get("region") or {}
    circle = region.get("circle") or {"lat": feature.get("lat"), "lon": feature.get("lon")}
    if circle.get("lat") is None:
        raise StepError("the zoom needs a place: name one in the question or give --at LAT,LON")
    out = ctx.qdir / "work" / "zoom"
    argv = [*ctx.hex, "mesh-plan", "--global-mesh", "--generate", "--run", "--point", f"{circle['lat']},{circle['lon']}",
            "--radius-km", f"{step['radius_km']:g}", "--fine-dx-m", f"{step['fine_km'] * 1000:g}",
            "--background-km", f"{step['background_km']:g}", "--source", step["source"], "--cycle", step["cycle"],
            "--hours", f"{float(step['hours']):g}", "--physics-suite", "gfs_v17",
            "--card", ctx.plan["card"].get("class", "32gb"), "--out-dir", str(out)]
    t = ctx.run(step, argv, card_mib=31_600, est_s=step.get("quote", {}).get("card_s"), name="hcinv-zoom")
    ctx.results.setdefault("runs", {})["zoom"] = str(out)
    return {"out": str(out), "seconds": round(t, 1)}


def step_bench_score(ctx: Context, step: dict) -> dict:
    """The frozen cases' scored control runs (hillclimb bench: ROOT/control/<case>/reduced.npz, no card) scored for
    the question's field, lead and part of the globe."""
    try:
        from .bench import score_runs
        from .bench_common import all_cases, bench_root
    except ImportError:
        raise StepError("hillclimb bench is not in this install; the bias template scores through it") from None
    q = ctx.plan["question"]
    split = step.get("split", "dev")
    kind = q["measure"]["kind"]
    var = {"low_depth": "mslp", "high_strength": "mslp", "ps_box": "mslp", "t2m_box": "t2m"}.get(kind, kind)
    if var not in ("mslp", "t2m", "t850", "t500", "z500", "t"):
        raise StepError(f"{kind}: no signed bias for this measure in the frozen scorer. "
                        "Choose mslp, t2m, t850, t500, z500 or t (station temperature).")
    region = q.get("region") or {}
    lat = (region.get("circle") or {}).get("lat")
    if lat is None and "box" in region:
        lat = 0.5 * (region["box"]["south"] + region["box"]["north"])
    part = "globe" if lat is None else ("nh" if lat > 20 else "sh" if lat < -20 else "tropics")
    select = {"var": var, "region": part, "lead_h": [int(q.get("lead_h") or 72)]}
    root = bench_root()
    runs = {c["id"]: root / "control" / c["id"] for c in all_cases() if c.get("split") == split
            and (root / "control" / c["id"] / "reduced.npz").is_file()}
    if not runs:
        raise StepError(f"no scored control run of the {split} cases under {root / 'control'} (hillclimb bench run "
                        "makes them)")
    result = score_runs({k: str(v) for k, v in runs.items()}, split=split, select=select)
    path = ctx.qdir / "bench-score.json"
    path.write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return {"score": str(path), "select": select, "cases": sorted(runs), "result": result}


def step_recipe_trial(ctx: Context, step: dict) -> dict:
    """The forecast again with one physics multiplier changed: the offered multiplier the gradient says moves the
    measure most, stepped the way that shrinks the error.  The recipe and its forecast words come from hillclimb's own
    recipe code (recipe.load(...).env(), .global_args(), .forecast_args())."""
    try:
        from .recipe import load as recipe_load
    except ImportError:
        raise StepError("hillclimb's recipe words are not in this install (woof.hex.hillclimb.recipe); the physics "
                        "template's trial runs through them") from None
    pg = ctx.results.get("param_grad") or {}
    params = (pg.get("status") or {}).get("params") or {}
    offered = params.get("gradient") or {}
    if not offered:
        raise StepError("param-grad offered no multiplier (its check withheld every one): nothing to try")
    term, grad = max(offered.items(), key=lambda kv: abs(float(kv[1])))
    # a larger gradient the door's check withheld is named beside the term that is tried.  THE BREAKAGE THIS PREVENTS: with
    # theta withheld the question changed u, whose gradient was eleven times smaller, and said nothing of theta (19 Dec 2026)
    larger = {f: float(v["value"]) for f, v in (params.get("not_offered") or {}).items()
              if abs(float(v.get("value") or 0.0)) > abs(float(grad))}
    errors = [e["error"] for e in ((ctx.results.get("numbers") or {}).get("runs", {}).get(ctx.plan["case"]["source"], {})
                                   .get("errors") or [])]
    if not errors:
        from . import investigate_report as R
        R.measure_all(ctx, {})
        errors = [e["error"] for e in ctx.results["numbers"]["runs"][ctx.plan["case"]["source"]]["errors"]]
    want = -1.0 if sum(errors) > 0 else 1.0   # the measure should go down when it is too high, up when too low
    value = round(min(1.5, max(0.5, 1.0 + float(step.get("step", 0.1)) * want * (1.0 if float(grad) > 0 else -1.0))), 4)
    recipe = recipe_load({"schema": "gpuwm-hex-hillclimb-recipe/1", "bench": "hex-gfs_v17-60km",
                          "options": {f"mult.{term}": value},
                          "note": f"investigate {ctx.qdir.name}: dJ/d(alpha_{term}) = {float(grad):.4g}"})
    work = ctx.session.root / "runs" / f"{ctx.plan['case']['source']}-60km-recipe-{recipe.recipe_id[:12]}"
    trial = {**step, "kind": "base", "source": ctx.plan["case"]["source"], "products": False}
    base = global_argv(ctx, trial, work, stage=None) + list(recipe.global_args())
    fc = global_argv(ctx, trial, work, stage="forecast") + list(recipe.global_args()) + \
        [f"--forecast-arg={a}" for a in recipe.forecast_args()]
    env = dict(recipe.env())
    ctx.run(step, base, env=env, log=ctx.qdir / "logs" / f"{step['id']}-prep.log")
    t = ctx.run(step, fc, env=env, card_mib=FORECAST_MIB.get(step["row"], 31_600), est_s=step.get("quote", {}).get("card_s"),
                name="hcinv-recipe-global-60km", log=ctx.qdir / "logs" / f"{step['id']}-forecast.log")
    ctx.results.setdefault("runs", {})["recipe"] = str(work)
    trial_doc = {"term": term, "gradient": float(grad), "check": (pg.get("status") or {}).get("multipliers", {}).get(term),
                 "value": value, "recipe": recipe.to_json(),
                 "recipe_id": recipe.recipe_id, "run": str(work), "seconds": round(t, 1), "larger_withheld": larger}
    ctx.results["trial"] = trial_doc
    return trial_doc


STEPS: dict[str, Callable[[Context, dict], dict]] = {
    "base": step_base, "gradient_run": step_base, "truth": step_truth, "midrun_start": step_midrun_start,
    "sensitivity": step_sensitivity, "param_grad": step_sensitivity, "aim_edits": step_aim_edits,
    "restart_members": step_restart_members, "edit_set": step_edit_set, "zoom_run": step_zoom,
    "bench_score": step_bench_score, "recipe_trial": step_recipe_trial,
}
