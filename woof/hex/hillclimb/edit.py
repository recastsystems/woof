# SPDX-License-Identifier: Apache-2.0
"""``woof hex hillclimb edit``: balanced state edits run as a set beside an unedited control.

    woof hex hillclimb edit --spec edits.json --out RUN

EXPERIMENTAL, off by default: nothing here runs unless the word is typed, and no forecast changes because it exists.

An edit set names one base forecast (a global row or a mesh-plan variable mesh, a source and cycle, a physics suite
and a length) and a list of members, each a list of state edits (:mod:`.edit_apply`: temperature or moisture in a
region and layer, a balanced vortex put in or taken out, a feature moved, a sea-surface temperature patch, physics
constants).  The command composes doors that exist and reimplements none of them:

  base       the global door (``woof hex global --skip forecast ...``) or ``mesh-plan --global-mesh --generate
             --run`` builds the mesh, static and start, and its plan names the forecast door's argument vector;
  edits      each member's edits are applied to a copy of the start (or, with ``restart_at``, to the control's
             state at that hour: the control writes a checkpoint and its background there, the member resumes from
             the checkpoint with its edited state as the analysis, so the control is shared up to that hour);
  forecasts  the control and each member through the forecast door with the base's own argument vector (only the
             start, the output folder and the case label differ), one after another on one card or one per card
             over ``--devices``; each samples its surface-pressure tendency (``--balance-series``) over the cells
             its edits touched;
  balance    the first hour's mean |dps/dt| over a member's edited cells against the control's over the same
             cells: past the stated bound the member is warned of, or with policy ``refuse`` stopped and recorded
             as refused, by name;
  products   difference maps against the control through the Rust renderer, a numbers table, MSLP-minimum tracks
             (:mod:`.edit_products`), and ``hillclimb-edit-receipt.json`` with the spec, every edit's before and
             after statistics, digests, timings and card peaks;
  noise      with two or more members (``noise.member``; ``--no-noise`` turns it off), one more forecast, the noise
             twin: the control's start with theta one float32 ulp higher in one value (:mod:`.edit_noise`).  Its
             difference from the control is what round-off alone grows into; each member's differences are marked
             within noise where they are at or under it, in the numbers, in per-cell files and on maps.

What-if, attribution and forecast-uncertainty experiments are the purpose: a member answers "how would this forecast
change if the start were different here".
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import queue
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .edit_spec import (CONTROL, MODEL_KINDS, NOISE, RECEIPT_SCHEMA, SCHEMA_ID, EditRefusal, canonical_sha256,
                        check_spec, edit_with_defaults, forecast_names, noise_runs, schema_text, validate_edit)

#: The cells a member's balance check is read over are named in this file for every forecast of the set.
REGIONS_FILE = "balance-regions.npz"
EXIT_OK, EXIT_REFUSED, EXIT_MEMBERS = 0, 2, 3


# ------------------------------------------------------------------------------------------------ public API
def apply_edits(edits, init_in, init_out, *, grid=None, suite=None):
    """One member's edits applied to a start (or a state file) written to ``init_out``: :func:`.edit_apply.apply_edits`."""
    from .edit_apply import apply_edits as _apply
    return _apply(edits, init_in, init_out, grid=grid, suite=suite)


def edit_direction(edit, start, *, grid=None, size=None):
    """A thermal or moisture edit's state increment per unit of its amount: :func:`.edit_apply.edit_direction`."""
    from .edit_apply import edit_direction as _direction
    return _direction(edit, start, grid=grid, size=size)


def apply_edit(edit, init_in, init_out, case=None):
    """One start edit (the bench's form): :func:`.edit_apply.apply_edit`."""
    from .edit_apply import apply_edit as _apply
    return _apply(edit, init_in, init_out, case)


def _utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _set_flag(argv: list[str], flag: str, value: str | None) -> list[str]:
    """``argv`` with ``flag`` given ``value`` (replaced where present, else appended); None removes it."""
    out: list[str] = []
    skip = False
    for index, token in enumerate(argv):
        if skip:
            skip = False
            continue
        if token == flag:
            skip = True
            continue
        if token.startswith(flag + "="):
            continue
        out.append(token)
    if value is not None:
        out += [flag, value]
    return out


def _flag(argv: Sequence[str], flag: str) -> str | None:
    found = None
    for index, token in enumerate(argv):
        if token == flag and index + 1 < len(argv):
            found = argv[index + 1]
        elif token.startswith(flag + "="):
            found = token.split("=", 1)[1]
    return found


# ------------------------------------------------------------------------------------------------ the base
def _global_argv(base: Mapping[str, Any], work: Path) -> list[str]:
    every = float(base["history_every_hours"])
    argv = ["global", "--row", str(base["mesh"]), "--cycle", str(base["cycle"]), "--work-dir", str(work),
            "--source", str(base["source"]), "--hours", f"{float(base['hours']):g}",
            "--history-every-minutes", str(int(round(every * 60))),
            f"--forecast-arg=--physics-suite={base['suite']}"]
    argv += [f"--forecast-arg={item}" for item in base.get("forecast_args") or ()]
    return argv


def _mesh_plan_spec(base: Mapping[str, Any], out: Path) -> Path:
    given = base["mesh"]["mesh_plan"]
    if isinstance(given, str):
        return Path(given).expanduser().absolute()
    path = out / "mesh-plan-spec.json"
    path.write_text(json.dumps(given, indent=2) + "\n", encoding="utf-8")
    return path


#: The visible card's name -> mesh-plan's --card key (woof.hex.mesh_point.CARD_ALIASES), for pricing the base.
CARD_NAMES = (("rtx pro 6000", "rtx-pro-6000"), ("5090", "rtx-5090"), ("4090", "rtx-4090"),
              ("5070 ti", "rtx-5070-ti"), ("3080", "rtx-3080"), ("h100", "h100"), ("h200", "h200"), ("b200", "b200"),
              ("a100", "a100"), ("l40s", "l40s"))
CARD_ENV = "WOOF_HEX_EDIT_CARD"


def card_key() -> str | None:
    """mesh-plan's --card for the first visible card (WOOF_HEX_EDIT_CARD names one instead), or None."""
    named = os.environ.get(CARD_ENV)
    if named:
        return named
    try:
        from woof.gpu_smi import command
        found = subprocess.run([*command(), "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=20)
    except (ImportError, OSError, subprocess.SubprocessError):
        return None
    lines = [line.strip().lower() for line in (found.stdout or "").splitlines() if line.strip()]
    for word, key in CARD_NAMES:
        if lines and word in lines[0]:
            return key
    return None


def _mesh_plan_argv(base: Mapping[str, Any], out: Path, spec_path: Path, *, run: bool) -> list[str]:
    every = float(base["history_every_hours"])
    argv = ["mesh-plan", "--spec", str(spec_path), "--global-mesh"]
    card = card_key()
    if card:
        argv += ["--card", card]
    if run:
        # The base run is one history interval long: it makes the start and the forecast door's argument vector
        # (and warms the kernels); the control and the members are then run whole from that vector.
        argv += ["--generate", "--run", "--source", str(base["source"]), "--cycle", str(base["cycle"]),
                 "--hours", f"{every:g}", "--history-every-minutes", str(int(round(every * 60))),
                 "--physics-suite", str(base["suite"]), "--out-dir", str(out / "base")]
        argv += [f"--forecast-arg={item}" for item in base.get("forecast_args") or ()]
    else:
        argv += ["--plan-only", "--physics-suite", str(base["suite"])]
    return argv


def plan_base(spec: Mapping[str, Any], out: Path | None) -> dict[str, Any]:
    """What the base will be, without building or downloading anything (``--check``)."""
    base = spec["base"]
    if isinstance(base["mesh"], str):
        from ..cli import build_parser
        from .. import global_door
        argv = _global_argv(base, (out or Path("hillclimb-edit-check")) / "base")
        args = build_parser("global").parse_args([*argv, "--stage", "plan"])
        if str(base["cycle"]) == "latest":
            from ..global_cycle import resolve_cycle_argument
            resolve_cycle_argument(args, say=lambda text: None, wait=False)
        value = global_door.plan(args)
        return {"producer": "global", "cycle": value["cycle"], "row": value["row"]["id"], "mesh": value["mesh"]["id"],
                "cells": value["mesh"].get("cells"), "suite": base["suite"], "start_time": value["start_time"],
                "hours": value["hours"], "history_every_minutes": value["history_every_minutes"],
                "cards": value.get("cards"), "step": value.get("step")}
    import tempfile
    with tempfile.TemporaryDirectory(prefix="hillclimb-edit-check-") as folder:
        spec_path = _mesh_plan_spec(base, Path(folder))
        command = [sys.executable, "-m", "woof.hex.cli", *_mesh_plan_argv(base, Path(folder), spec_path, run=False),
                   "--json"]
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise EditRefusal(f"mesh-plan refused the base mesh: {(result.stderr or result.stdout).strip()[-600:]}")
    try:
        plan = json.loads(result.stdout)
    except json.JSONDecodeError:
        plan = {"report": result.stdout[-2000:]}
    return {"producer": "mesh-plan", "spec": str(spec_path), "plan": plan, "suite": base["suite"]}


def make_base(spec: Mapping[str, Any], out: Path, status, prefix: Sequence[str] = ()) -> dict[str, Any]:
    """Build the base start and read the forecast door's argument vector from the producing door's own record."""
    base = spec["base"]
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if isinstance(base["mesh"], str):
        work = out / "base"
        argv = [*_global_argv(base, work), "--skip", "forecast", "--skip", "products", "--skip", "export",
                "--skip", "score"]
        rc = _logged([sys.executable, "-m", "woof.hex.cli", *argv], logs / "base.log", dict(os.environ))
        if rc:
            raise EditRefusal(f"the base (woof hex {' '.join(argv[:3])} ...) exited {rc}; log {logs / 'base.log'}")
        plan = json.loads((work / "global-plan.json").read_text(encoding="utf-8"))
        forecast = [str(a) for a in plan["commands"]["forecast"]]
        info = {"producer": "global", "plan": str(work / "global-plan.json"), "row": plan["row"]["id"],
                "mesh": plan["mesh"]["id"], "cells": plan["mesh"].get("cells"), "mesh_rows": plan["paths"]["mesh_rows"],
                "start_time": plan["start_time"], "case": plan["case"]}
    else:
        spec_path = _mesh_plan_spec(base, out)
        argv = _mesh_plan_argv(base, out, spec_path, run=True)
        # mesh-plan's base runs a forecast of one history interval: a card job, under the forecasts' prefix.
        lease = [p.replace("{member}", "base") for p in prefix]
        rc = _logged([*lease, sys.executable, "-m", "woof.hex.cli", *argv], logs / "base.log", dict(os.environ))
        receipts = sorted((out / "base").glob("**/*receipt*.json"), key=lambda p: p.stat().st_mtime)
        record = None
        for path in reversed(receipts):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if (doc.get("started_stages") or {}).get("forecast"):
                record, record_path = doc, path
                break
        if rc or record is None:
            raise EditRefusal(f"the base (woof hex mesh-plan --global-mesh --generate --run) exited {rc}"
                              f"{'' if record else ' with no forecast stage in its receipt'}; log {logs / 'base.log'}")
        door = [str(a) for a in record["started_stages"]["forecast"]["argv"]]
        forecast = door[door.index("forecast"):]
        forecast = _set_flag(forecast, "--hours", f"{float(base['hours']):g}")
        info = {"producer": "mesh-plan", "receipt": str(record_path), "mesh": _flag(forecast, "--mesh"),
                "start_time": _flag(forecast, "--start-time"), "mesh_rows": os.environ.get("WOOF_HEX_MESH_ROWS"),
                "case": f"{_flag(forecast, '--mesh')}-{str(base['cycle']).replace('-', '').replace('T', '')}"}
    info.update({"forecast_argv": forecast, "init": _flag(forecast, "--init"), "grid": _flag(forecast, "--grid"),
                 "static": _flag(forecast, "--static"), "suite": base["suite"],
                 "seconds": round(time.monotonic() - started, 1)})
    from .edit_apply import _sha256
    info["init_sha256"] = _sha256(Path(info["init"]))
    return info


def _logged(command: Sequence[str], log: Path, env: Mapping[str, str]) -> int:
    with log.open("w", encoding="utf-8") as stream:
        stream.write("argv: " + " ".join(shlex.quote(str(c)) for c in command) + "\n")
        stream.flush()
        return subprocess.run(list(command), stdout=stream, stderr=subprocess.STDOUT, env=dict(env)).returncode


# ------------------------------------------------------------------------------------------------ footprints
def geometric_footprint(geom, edit: Mapping[str, Any]) -> np.ndarray:
    """The cells an edit can touch, from its shape alone (known before any state is read, so every forecast of the
    set samples the same cells; a superset of the cells the edit moves)."""
    from .edit_geometry import KM
    kind = edit["kind"]
    if kind in MODEL_KINDS:
        return np.zeros(0, np.int64)
    if kind == "vortex":
        reach = float(edit["outer_radius_km"]) + (float(edit["search_km"]) if edit["action"] == "remove" else 0.0)
        d = geom.distance_m(geom.cell_xyz, float(edit["lat"]), float(edit["lon"]))
        return np.flatnonzero(d < reach * KM)
    return np.flatnonzero(geom.region_weight(edit["region"]) > 0)


def write_regions(members: Sequence[Mapping[str, Any]], init: Path, path: Path) -> dict[str, int]:
    from netCDF4 import Dataset
    from ..netcdf_lock import NETCDF
    from .edit_geometry import Geometry
    with NETCDF, Dataset(init) as ds:
        geom = Geometry.from_dataset(ds)
    regions = {}
    for member in members:
        cells = np.zeros(0, np.int64)
        for edit in member["edits"]:
            cells = np.union1d(cells, geometric_footprint(geom, edit))
        if cells.size:
            regions[member["name"]] = cells.astype(np.int64)
    np.savez(path, **regions)
    return {name: int(cells.size) for name, cells in regions.items()}


# ------------------------------------------------------------------------------------------------ forecasts
def read_balance(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    except (OSError, ValueError):
        pass
    return rows


def first_hour(rows: Sequence[Mapping[str, Any]], region: str, start_seconds: float) -> dict[str, Any] | None:
    """The mean, over the first forecast hour from ``start_seconds``, of a region's mean |dps/dt| (hPa/h)."""
    window = [r for r in rows if start_seconds < float(r["time_seconds"]) <= start_seconds + 3600.0 + 1e-6]
    if not window or float(window[-1]["time_seconds"]) < start_seconds + 3600.0 - 1e-6:
        return None
    values = [((r.get("regions") or {}).get(region) or {}).get("mean_abs_dps_dt_hpa_per_h") for r in window]
    peaks = [((r.get("regions") or {}).get(region) or {}).get("max_abs_dps_dt_hpa_per_h") for r in window]
    if any(v is None for v in values):
        return None
    return {"mean_abs_dps_dt_hpa_per_h": float(np.mean(values)), "largest_step_mean": float(np.max(values)),
            "max_cell_abs_dps_dt_hpa_per_h": float(np.max(peaks)), "steps": len(window),
            "domain_mean_abs_dps_dt_hpa_per_h": float(np.mean([r["mean_abs_dps_dt_hpa_per_h"] for r in window]))}


def balance_verdict(member: Mapping[str, Any] | None, control: Mapping[str, Any] | None,
                    bound: Mapping[str, Any]) -> dict[str, Any]:
    if member is None or control is None:
        return {"verdict": "not read", "why": "the first hour's balance samples are missing"}
    m, c = member["mean_abs_dps_dt_hpa_per_h"], control["mean_abs_dps_dt_hpa_per_h"]
    excess, ratio = m - c, (m / c if c > 0 else None)
    out = {"member": member, "control": control, "excess_hpa_per_h": excess, "ratio": ratio,
           "bound": {"max_excess_hpa_per_h": bound["max_excess_hpa_per_h"], "max_ratio": bound["max_ratio"]}}
    past = []
    if excess > float(bound["max_excess_hpa_per_h"]):
        past.append(f"the first hour's mean |dps/dt| over the edited cells is {m:.3f} hPa/h against the control's "
                    f"{c:.3f}, {excess:.3f} hPa/h more (bound {bound['max_excess_hpa_per_h']:g})")
    if ratio is not None and ratio > float(bound["max_ratio"]):
        past.append(f"{ratio:.2f} times the control's (bound {bound['max_ratio']:g})")
    out["verdict"] = "jolt" if past else "balanced"
    if past:
        out["words"] = "; ".join(past)
    return out


def _hydrostatic_words(row: Mapping[str, Any]) -> str | None:
    """The words naming a member whose edited columns are out of hydrostatic balance (None when they are within)."""
    check = (row.get("edit_summary") or {}).get("hydrostatic") or {}
    if check.get("within") is not False:
        return None
    return (f"the edited columns' hydrostatic residual is {check['ratio']:.4g} times the start's (limit "
            f"{check['limit_ratio']:g}): written without its mass rebuild, it starts with vertical waves")


#: Seconds waited before each new try of a forecast the door refused at admission for want of card memory.
ADMISSION_WAITS = (20.0, 60.0, 120.0)
#: The forecast door's own words when its admission finds the card short (woof.hex.device_admission).
ADMISSION_SHORT = "Not enough GPU memory for"


def refused_at_admission(log: Path) -> bool:
    """Whether a forecast's log ends in the door's admission refusal for card memory (no step was taken)."""
    try:
        tail = log.read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        return False
    return ADMISSION_SHORT in tail


class Forecast:
    """One forecast door run, sampled every two seconds for its card memory, with an optional watcher.

    A forecast the door refuses at admission for card memory is tried again after a wait (ADMISSION_WAITS).  THE
    BREAKAGE THIS PREVENTS (60 km noise-twin set on a 32 GB card, 18 Dec 2026): the set's lease was granted while the last
    holder's process still held its card memory, so the control was refused 462.8 MiB short in 2 s and the four
    members and the twin then ran with nothing to compare against; an earlier try lost four of six forecasts the
    same way to 3.5 GB held outside the pool.
    """

    def __init__(self, name: str, argv: Sequence[str], env: Mapping[str, str], log: Path,
                 prefix: Sequence[str] = ()):
        self.name, self.argv, self.env, self.log = name, list(argv), dict(env), log
        self.prefix = [p.replace("{member}", name) for p in prefix]
        self.stopped: str | None = None

    def run(self, watch=None) -> dict[str, Any]:
        waits = list(ADMISSION_WAITS)
        retries = []
        while True:
            result = self._once(watch, append=bool(retries))
            if result["returncode"] == 0 or self.stopped or not waits or not refused_at_admission(self.log):
                break
            wait = waits.pop(0)
            retries.append({"after_seconds": result["wall_seconds"], "waited_seconds": wait})
            with self.log.open("a", encoding="utf-8") as stream:
                stream.write(f"\nhillclimb edit: the door refused {self.name} at admission for card memory; trying "
                             f"again in {wait:g} s\n")
            for folder in (_flag(self.argv, "--out"), _flag(self.argv, "--scratch")):
                # the refused try's own folders (its receipt; a scratch tree the driver takes only when absent)
                if folder and Path(folder).name in ("forecast", self.name):
                    shutil.rmtree(folder, ignore_errors=True)
            time.sleep(wait)
        if retries:
            result["admission_retries"] = retries
        return result

    def _once(self, watch=None, append: bool = False) -> dict[str, Any]:
        from ..card_fit import _gpu_memory_by_card, _process_group
        command = [*self.prefix, sys.executable, "-m", "woof.hex.cli", *self.argv]
        started = time.monotonic()
        peak = 0.0
        with self.log.open("a" if append else "w", encoding="utf-8") as stream:
            stream.write("argv: " + " ".join(shlex.quote(c) for c in command) + "\n")
            stream.flush()
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=self.env,
                                       start_new_session=True)
            try:
                while process.poll() is None:
                    pids, _, _ = _process_group(process.pid)
                    cards = _gpu_memory_by_card(pids)
                    if cards:
                        peak = max(peak, max(cards.values()))
                    if watch is not None and self.stopped is None:
                        reason = watch()
                        if reason:
                            self.stopped = reason
                            os.killpg(process.pid, signal.SIGTERM)
                    time.sleep(2.0)
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
        return {"returncode": process.returncode, "wall_seconds": round(time.monotonic() - started, 1),
                "peak_process_vram_mib": peak or None, "log": str(self.log), "stopped": self.stopped}


def history_frames(folder: Path) -> list[tuple[float, Path]]:
    """(lead hours, path) of a forecast folder's history frames, from each frame's own valid time and the folder's
    receipt start (or the first frame)."""
    from .edit_products import history_frames as frames
    return frames(folder)


def steady_rate(folder: Path) -> dict[str, Any] | None:
    """Seconds per forecast hour between the first and the last history frame written (start-up excluded)."""
    frames = history_frames(folder)
    if len(frames) < 3:
        return None
    (h0, p0), (h1, p1) = frames[1], frames[-1]
    dt = p1.stat().st_mtime - p0.stat().st_mtime
    if h1 <= h0 or dt <= 0:
        return None
    return {"seconds_per_forecast_hour": round(dt / (h1 - h0), 3), "from_hour": h0, "to_hour": h1,
            "basis": "history frame write times (the frames after the first), start-up and kernel build excluded"}


# ------------------------------------------------------------------------------------------------ the run
def products_again(out: Path | str) -> dict[str, Any]:
    """Draw the products of a run folder whose forecasts have run (its receipt names them), and rewrite the receipt."""
    out = Path(out).expanduser().absolute()
    path = out / "hillclimb-edit-receipt.json"
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EditRefusal(f"{path} cannot be read ({error}): --products-only needs a run folder whose forecasts ran")
    run = EditSetRun(receipt["spec"], receipt["spec_with_defaults"], out, forecast_prefix=None, keep_history=True,
                     products=True)
    run.receipt = receipt
    run.base = {**receipt["base"]}
    run.rows = {row["name"]: row for row in receipt["members"]}
    from .edit_products import make_products
    started = time.monotonic()
    ran = [n for n, r in run.rows.items() if r["outcome"] in ("ran", "jolt")]
    receipt["products"] = make_products(run, ran)
    receipt["timings"]["products_seconds"] = round(time.monotonic() - started, 1)
    receipt["members"] = list(run.rows.values())
    run.save()
    return receipt


def run_edit_set(spec_or_path: Any, out: Path | str | None, *, devices: str | None = None, check: bool = False,
                 only: Sequence[str] | None = None, forecast_prefix: str | None = None, keep_history: bool = True,
                 products: bool = True, one_lease: str | None = None, noise: str | None = None) -> dict[str, Any]:
    """Run an edit set (a dict, or the path of its JSON) into ``out``; returns the receipt (written to
    ``out/hillclimb-edit-receipt.json``).  ``check`` validates and plans only.  ``noise`` (auto, on, off) replaces
    the spec's noise.member."""
    if isinstance(spec_or_path, (str, Path)):
        try:
            given = json.loads(Path(spec_or_path).read_text(encoding="utf-8"))
        except OSError as error:
            raise EditRefusal(f"--spec {spec_or_path} cannot be read: {error}") from None
        except json.JSONDecodeError as error:
            raise EditRefusal(f"--spec {spec_or_path} is not JSON: {error}") from None
    else:
        given = spec_or_path
    if noise is not None:
        given = {**given, "noise": {**dict(given.get("noise") or {}), "member": noise}} if isinstance(given, dict) \
            else given
    spec = check_spec(given)
    if devices is not None:
        spec["devices"] = devices
    if only:
        unknown = sorted(set(only) - {m["name"] for m in spec["members"]})
        if unknown:
            raise EditRefusal(f"--members names members the set does not have: {', '.join(unknown)}")
        spec["members"] = [m for m in spec["members"] if m["name"] in set(only)]
    out = None if out is None else Path(out).expanduser().absolute()
    if check:
        planned = plan_base(spec, out)
        # Every forecast the set will run (the quote counts these): the noise twin is one of them when it runs.
        return {"schema": RECEIPT_SCHEMA, "check": True, "spec_sha256": canonical_sha256(given), "spec": spec,
                "base": planned, "members": [m["name"] for m in spec["members"]],
                "forecasts": forecast_names(spec), "noise": {**spec["noise"], "runs": noise_runs(spec)},
                "exit_code": EXIT_OK}
    if out is None:
        raise EditRefusal("--out is required to run an edit set")
    if forecast_prefix and one_lease:
        raise EditRefusal("--forecast-prefix and --one-lease are alternatives: one lease per forecast, or one for all")
    return EditSetRun(given, spec, out, forecast_prefix=forecast_prefix, keep_history=keep_history,
                      products=products, one_lease=one_lease).run()


class EditSetRun:
    def __init__(self, given, spec, out: Path, *, forecast_prefix, keep_history, products, one_lease=None):
        self.given, self.spec, self.out = given, spec, out
        self.prefix = shlex.split(forecast_prefix) if forecast_prefix else []
        self.one_lease = shlex.split(one_lease) if one_lease else []
        self.keep_history, self.products = keep_history, products
        self.restart = float(spec.get("restart_at") or 0.0)
        self.noise_on = noise_runs(spec)
        self.twin: dict[str, Any] | None = None
        self.receipt: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA, "edit_set_schema": SCHEMA_ID, "started_utc": _utc(), "spec": given,
            "spec_sha256": canonical_sha256(given), "spec_with_defaults": spec, "version": _versions(),
            "experimental": True, "members": [], "timings": {}}

    # -------------------------------------------------------------- receipt
    def save(self) -> None:
        for row in getattr(self, "rows", {}).values():
            row["status"] = row.get("outcome")
        path = self.out / "hillclimb-edit-receipt.json"
        pending = path.with_name(path.name + ".part")
        pending.write_text(json.dumps(self.receipt, indent=2, default=str) + "\n", encoding="utf-8")
        pending.replace(path)

    def run(self) -> dict[str, Any]:
        from ..run_status import StatusWriter
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "logs").mkdir(exist_ok=True)
        (self.out / "edit-set.json").write_text(json.dumps(self.given, indent=2) + "\n", encoding="utf-8")
        status = StatusWriter(self.out, "hillclimb-edit", stages=("base", "edits", "forecasts", "products"),
                              row=str(self.spec["base"]["mesh"]))
        began = time.monotonic()
        from .. import run_stop
        stops = run_stop.take(status, command="hillclimb edit", work=self.out,
                              receipt=lambda reason: (self.receipt.__setitem__("stopped", reason), self.save()))
        try:
            status.stage("base")
            # A mesh-plan base runs one history interval on the card: under the forecasts' lease command, or under
            # --one-lease's own command as a lease of its own (it ran unleased under --one-lease before).
            base = make_base(self.spec, self.out, status, self.prefix or self.one_lease)
            self.base = base
            self.receipt["base"] = {k: v for k, v in base.items() if k != "forecast_argv"}
            self.receipt["base"]["forecast_argv"] = base["forecast_argv"]
            self.receipt["timings"]["base_seconds"] = base["seconds"]
            self.save()
            if self.spec.get("aim"):
                self._aim(status)
            regions = write_regions(self.spec["members"], Path(base["init"]), self.out / REGIONS_FILE)
            self.receipt["balance_regions"] = {"file": str(self.out / REGIONS_FILE), "cells": regions}
            status.stage("edits")
            self.rows = {CONTROL: {"name": CONTROL, "edits": [], "outcome": "pending"}}
            for member in self.spec["members"]:
                self.rows[member["name"]] = {"name": member["name"], "about": member.get("about"),
                                             "edits_given": member["edits"], "outcome": "pending"}
            self._plan_twin()
            if not self.restart:
                self._start_edits()
            status.stage("forecasts")
            self._forecasts(status)
            self.receipt["members"] = list(self.rows.values())
            self.save()
            if self.products:
                status.stage("products")
                started = time.monotonic()
                from .edit_products import make_products
                ran = [n for n, r in self.rows.items() if r["outcome"] in ("ran", "jolt")]
                self.receipt["products"] = make_products(self, ran)
                self.receipt["timings"]["products_seconds"] = round(time.monotonic() - started, 1)
            if not self.keep_history:
                for row in self.rows.values():
                    folder = Path(row.get("paths", {}).get("forecast", ""))
                    if folder.is_dir() and folder.is_relative_to(self.out):
                        shutil.rmtree(folder)
                        row["paths"]["forecast_deleted"] = True
            failed = [n for n, r in self.rows.items() if r["outcome"] not in ("ran",)]
            self.receipt["exit_code"] = EXIT_MEMBERS if failed else EXIT_OK
            self.receipt["not_ran_or_warned"] = failed
            self.receipt["timings"]["total_seconds"] = round(time.monotonic() - began, 1)
            self.receipt["finished_utc"] = _utc()
            self.save()
            status.done(f"{len(self.rows)} forecasts: " + ", ".join(f"{n} {r['outcome']}" for n, r in self.rows.items()))
            return self.receipt
        except EditRefusal as error:
            self.receipt["refused"] = str(error)
            self.receipt["exit_code"] = EXIT_REFUSED
            self.save()
            status.refused(str(error))
            raise
        except Exception as error:
            self.receipt["failed"] = f"{type(error).__name__}: {error}"
            self.receipt["exit_code"] = 1
            self.save()
            status.failed(self.receipt["failed"])
            raise
        except BaseException as error:
            stops.record(error)
            raise
        finally:
            stops.release()

    def _aim(self, status) -> None:
        from .edit_aim import run_aim
        aim = self.spec["aim"]
        status.note("aim: the sensitivity door on the start")
        try:
            record = run_aim(self, aim)
        except EditRefusal as error:
            self.receipt["aim"] = {"refused": str(error)}
            status.note(f"aim refused: {error}")
            return
        self.receipt["aim"] = record
        if aim.get("add_member"):
            self.spec["members"].append({"name": "aimed", "about": f"the aim's proposal for {aim['measure']}",
                                         "edits": [edit_with_defaults(record["proposed_edit"])]})
        self.save()

    # -------------------------------------------------------------- the noise twin
    def _plan_twin(self) -> None:
        """Name the noise twin's row and the value it changes (the receipt's ``noise``)."""
        if not self.noise_on:
            mode = self.spec["noise"]["member"]
            self.receipt["noise"] = {"runs": False, "member": mode,
                                     "why": "noise.member off" if mode == "off" else "fewer than two members"}
            return
        from .edit_noise import twin_site
        with np.load(self.out / REGIONS_FILE) as held:
            regions = {k: np.asarray(held[k]) for k in held.files}
        self.twin = twin_site(Path(self.base["init"]), regions)
        self.receipt["noise"] = {"runs": True, "member": self.spec["noise"]["member"],
                                 "rings": self.spec["noise"]["rings"], "site": self.twin}
        self.rows[NOISE] = {"name": NOISE, "about": "the noise twin: the control's start with theta one float32 ulp "
                                                    "higher in one value", "edits_given": [], "outcome": "pending"}

    def _make_twin(self, state_in: Path, state_out: Path) -> None:
        from .edit_noise import make_twin
        row = self.rows[NOISE]
        record = make_twin(state_in, state_out, self.twin["cell"], self.twin["level"])
        (self._member_dir(NOISE) / "edits.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        row["edits"] = [record]
        row["edit_summary"] = {"fields_changed": [record["field"]], "footprint_cells": 1,
                               "sha256_in": record["sha256_in"], "sha256_out": record["sha256_out"]}
        row["forecast_env"] = {}
        row.setdefault("paths", {})["start"] = str(state_out)
        row["timings"] = {"edit_seconds": record["seconds"]}

    # -------------------------------------------------------------- edits
    def _member_dir(self, name: str) -> Path:
        folder = self.out / "members" / name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _apply(self, member: Mapping[str, Any], state_in: Path, state_out: Path, grid: Path | None) -> None:
        from .edit_apply import apply_edits as _apply
        row = self.rows[member["name"]]
        started = time.monotonic()
        result = _apply(member["edits"], state_in, state_out, grid=grid, suite=self.spec["base"]["suite"])
        (self._member_dir(member["name"]) / "edits.json").write_text(json.dumps(result, indent=2, default=str)
                                                                    + "\n", encoding="utf-8")
        row["edits"] = result["edits"]
        row["edit_summary"] = {k: result.get(k) for k in ("fields_changed", "footprint_cells", "hydrostatic",
                                                          "fields", "sha256_in", "sha256_out")}
        row["forecast_env"] = result["forecast_env"]
        row.setdefault("paths", {})["start"] = result["init_out"]
        row["timings"] = {"edit_seconds": round(time.monotonic() - started, 2)}

    def _start_edits(self) -> None:
        init = Path(self.base["init"])
        self.rows[CONTROL]["paths"] = {"start": str(init)}
        self.rows[CONTROL]["timings"] = {}
        for member in self.spec["members"]:
            edited = self._member_dir(member["name"]) / "init.nc"
            self._apply(member, init, edited, None)
            # The start's own records go beside the edited start: the gfs_v17 start reads the analysis the init was
            # made from in init-source-receipt.json beside it.  THE BREAKAGE THIS PREVENTS (60/15 km edit proof, 18
            # Dec 2026): every edited member stopped before its first step with "the gfs_v17 start needs the GFS
            # analysis this init was made from; init-source-receipt.json is absent".
            if Path(self.rows[member["name"]]["paths"]["start"]) == edited:
                for record in init.parent.glob("*.json"):
                    shutil.copy2(record, edited.parent / record.name)
        if NOISE in self.rows:
            twin = self._member_dir(NOISE) / "init.nc"
            self._make_twin(init, twin)
            for record in init.parent.glob("*.json"):
                shutil.copy2(record, twin.parent / record.name)
        self.save()

    # -------------------------------------------------------------- forecasts
    def _env(self, device: str | None) -> dict[str, str]:
        from ..turbo_controls import apply_fast_default
        apply_fast_default(self.spec["base"]["suite"])
        env = {**os.environ, "WOOF_HEX_OBSERVATION_SCORING": "off",
               "WOOF_HEX_BALANCE_REGIONS": str(self.out / REGIONS_FILE)}
        rows = self.base.get("mesh_rows")
        if rows:
            env["WOOF_HEX_MESH_ROWS"] = os.pathsep.join(filter(None, [rows, os.environ.get("WOOF_HEX_MESH_ROWS")]))
        if device is not None:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            if visible:
                names = [v.strip() for v in visible.split(",") if v.strip()]
                device = names[int(device)] if int(device) < len(names) else device
            env["CUDA_VISIBLE_DEVICES"] = str(device)
        return env

    def _argv(self, name: str, start: Path | None, extra: Sequence[str]) -> list[str]:
        argv = list(self.base["forecast_argv"])
        folder = self._member_dir(name)
        if start is not None:
            argv = _set_flag(argv, "--init", str(start))
        argv = _set_flag(argv, "--out", str(folder / "forecast"))
        # One scratch tree per forecast.  THE BREAKAGE THIS PREVENTS (120 km gfs_v17, --devices 0,0, 18 Dec 2026): the
        # forecast driver takes its scratch tree only when it is absent and keeps a failed run's, so forecasts side by
        # side on one shared tree stopped at once ("cache root must be absent"), and after one failed forecast every
        # later one would have.
        argv = _set_flag(argv, "--scratch", str(self.out / "scratch" / name))
        label = _flag(argv, "--case-label") or self.base.get("case") or "hillclimb-edit"
        argv = _set_flag(argv, "--case-label", f"{label}-{name}")
        source = _flag(argv, "--init-source")
        if source is not None and name != CONTROL:
            argv = _set_flag(argv, "--init-source", f"{source}; state-edit member {name}")
        # No store keeper beside the forecasts: the set's products are drawn from the histories, and the keeper took
        # half the host's cores and wrote a 220 MB record for every 60 km frame of every member (96 GB box, 18 Dec
        # 2026: 1.3 GB for a 24 h control and two members).
        if "--store" not in argv and "--no-store" not in argv:
            argv.append("--no-store")
        return [*argv, "--balance-series", *extra]

    def _forecasts(self, status) -> None:
        if self.one_lease:
            if self.restart:
                raise EditRefusal("--one-lease runs every forecast in one lease; a restart_at set edits the control's "
                                  "state between its forecasts, so give it --forecast-prefix instead")
            return self._forecasts_one_lease(status)
        devices = [d.strip() for d in str(self.spec.get("devices") or "").split(",") if d.strip()] or [None]
        control_done = threading.Event()
        work: "queue.Queue[str]" = queue.Queue()
        for name in self.rows:
            work.put(name)
        lock = threading.Lock()

        def worker(device):
            while True:
                try:
                    name = work.get_nowait()
                except queue.Empty:
                    return
                if name != CONTROL and self.restart:
                    control_done.wait()    # a member resumes from the control's checkpoint
                try:
                    self._one_forecast(name, device, status, lock)
                finally:
                    if name == CONTROL:
                        control_done.set()

        threads = [threading.Thread(target=worker, args=(d,), name=f"edit-card-{d}") for d in devices]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def _prepare(self, name: str, device) -> tuple[list[str], dict[str, str]] | None:
        """The forecast's argument vector and environment, its edits made first for a restart member (None when the
        member is refused before it runs)."""
        row = self.rows[name]
        folder = self._member_dir(name)
        env = self._env(device)
        extra: list[str] = []
        start: Path | None = Path(row["paths"]["start"]) if row.get("paths", {}).get("start") else None
        if self.restart:
            hours = f"{self.restart:g}"
            if name == CONTROL:
                # The state at restart_at only (the ArWen route writes one 1.1 GB background at 60 km per frame
                # otherwise); the MPAS suite route writes its background at every frame and has no hour selection.
                from ..physics_suites import mpas_suite_names
                mpas_route = self.spec["base"]["suite"] in mpas_suite_names()
                extra += ["--checkpoint-hours", hours,
                          *(["--jedi-background"] if mpas_route else ["--background-hours", hours])]
                start = Path(self.base["init"])
            else:
                try:
                    checkpoint, background = self._restart_files()
                    if name == NOISE:
                        self._make_twin(background, folder / "analysis.nc")
                    else:
                        member = next(m for m in self.spec["members"] if m["name"] == name)
                        self._apply(member, background, folder / "analysis.nc", Path(self.base["init"]))
                    extra += ["--restart-from", str(checkpoint), "--da-analysis", str(folder / "analysis.nc")]
                    start = Path(self.base["init"])
                    row["restart"] = {"hour": self.restart, "checkpoint": str(checkpoint), "background": str(background)}
                except EditRefusal as error:
                    row.update(outcome="refused", reason=str(error))
                    return None
        static = _hydrostatic_words(row)
        if static and self.spec["balance"]["policy"] == "refuse":
            row.update(outcome="refused", reason=f"refused before its run: {static}")
            return None
        env.update(row.get("forecast_env") or {})
        member = next((m for m in self.spec["members"] if m["name"] == name), {})
        if "recipe" in member:
            from . import bench, ml
            candidate = bench.load_recipe(member["recipe"])
            row["recipe_id"] = candidate.recipe_id
            env.update(candidate.env())
            extra.extend(candidate.forecast_args())
            if candidate.track == "ml":
                import uuid
                proof = folder / f"ml-{uuid.uuid4().hex}.json"
                settings, binding = ml.forecast_env(ml.settings(candidate.options), None, start or self.base["init"],
                                                     self.base["grid"], proof)
                env.update(settings)
                row["ml"] = {"binding": binding, "evidence": str(proof)}
        argv = self._argv(name, start, extra)
        row.setdefault("paths", {})["forecast"] = str(folder / "forecast")
        row["forecast_argv"] = argv
        row["device"] = None if device is None else str(device)
        if (folder / "forecast").exists():
            shutil.rmtree(folder / "forecast")
        for stale in folder.glob("forecast.physics-init.nc*"):
            stale.unlink()
        scratch = Path(_flag(argv, "--scratch"))
        if scratch.is_relative_to(self.out / "scratch"):
            shutil.rmtree(scratch, ignore_errors=True)     # this forecast's own tree from an earlier attempt
            scratch.parent.mkdir(parents=True, exist_ok=True)
        return argv, env

    def _finish(self, name: str, result: Mapping[str, Any], lock) -> None:
        row = self.rows[name]
        folder = self._member_dir(name)
        row["forecast"] = dict(result)
        row.setdefault("timings", {})["forecast_wall_seconds"] = result["wall_seconds"]
        rate = steady_rate(folder / "forecast")
        if rate:
            row["timings"].update(rate)
        row["card_peak_mib"] = result["peak_process_vram_mib"]
        if result["stopped"]:
            row.update(outcome="refused", reason=result["stopped"])
        elif result["returncode"]:
            row.update(outcome="failed", reason=f"the forecast door exited {result['returncode']}; log {result['log']}")
        else:
            row["outcome"] = "ran"
        if row.get("ml") and row["outcome"] == "ran":
            proof = Path(row["ml"]["evidence"])
            if not proof.is_file():
                row.update(outcome="failed", reason="no ML application receipt for this member")
            else:
                row["ml"]["applied"] = json.loads(proof.read_text())
        self._balance(name)
        # The forecast door's physics start beside the folder is the start's copy with the suite's fields: rebuilt
        # by any rerun, never read after the forecast.
        for spent in folder.glob("forecast.physics-init.nc*"):
            spent.unlink()
        with lock:
            self.receipt["members"] = list(self.rows.values())
            self.save()

    def _one_forecast(self, name: str, device, status, lock) -> None:
        prepared = self._prepare(name, device)
        if prepared is None:
            return
        argv, env = prepared
        status.note(f"forecast {name} started")
        watch = (self._watcher(name) if (name not in (CONTROL, NOISE) and self.spec["balance"]["policy"] == "refuse")
                 else None)
        result = Forecast(name, argv, env, self.out / "logs" / f"forecast-{name}.log", self.prefix).run(watch)
        self._finish(name, result, lock)
        status.note(f"forecast {name}: {self.rows[name]['outcome']}")

    def _forecasts_one_lease(self, status) -> None:
        """Every forecast back to back inside ONE run of the lease command (--one-lease): the card is asked for once,
        for the forecasts only (the edits are made before, the products after)."""
        jobs = []
        for name in self.rows:
            prepared = self._prepare(name, None)
            if prepared is None:
                continue
            argv, env = prepared
            changed = {k: v for k, v in env.items() if os.environ.get(k) != v}
            jobs.append({"name": name, "argv": argv, "env": changed,
                         "log": str(self.out / "logs" / f"forecast-{name}.log"),
                         "watch": name not in (CONTROL, NOISE) and self.spec["balance"]["policy"] == "refuse"})
        plan = self.out / "forecast-batch.json"
        results = self.out / "forecast-batch-results.json"
        plan.write_text(json.dumps({"out": str(self.out), "jobs": jobs, "results": str(results)}, indent=2) + "\n",
                        encoding="utf-8")
        results.unlink(missing_ok=True)
        status.note(f"{len(jobs)} forecasts in one lease")
        command = [*self.one_lease, sys.executable, "-m", "woof.hex.hillclimb.edit", "--batch", str(plan)]
        started = time.monotonic()
        rc = _logged(command, self.out / "logs" / "forecast-batch.log", dict(os.environ))
        self.receipt["timings"]["one_lease_wall_seconds"] = round(time.monotonic() - started, 1)
        done = json.loads(results.read_text(encoding="utf-8")) if results.is_file() else {}
        lease = done.pop("_lease", {})
        # The card time the set held (the lease granted to released), apart from the wait in the queue before it.
        self.receipt["timings"]["card_held_seconds"] = lease.get("held_seconds")
        self.receipt["timings"]["lease_granted_utc"] = lease.get("granted_utc")
        lock = threading.Lock()
        for job in jobs:
            result = done.get(job["name"])
            if result is None:
                self.rows[job["name"]].update(outcome="failed", reason=f"the lease command exited {rc} before this "
                                                                       "forecast ran; log logs/forecast-batch.log")
                continue
            self._finish(job["name"], result, lock)

    def _restart_files(self) -> tuple[Path, Path]:
        """The control's checkpoint and background at restart_at, named by their valid time (checkpoint.<valid>.pkl,
        mpasout.<valid>.nc, as the forecast door writes them)."""
        folder = self._member_dir(CONTROL) / "forecast"
        start = _dt.datetime.strptime(self.base["start_time"], "%Y-%m-%d_%H:%M:%S")
        valid = (start + _dt.timedelta(hours=self.restart)).strftime("%Y-%m-%d_%H.%M.%S")
        checkpoint, background = folder / f"checkpoint.{valid}.pkl", folder / f"mpasout.{valid}.nc"
        if not checkpoint.is_file() or not background.is_file():
            raise EditRefusal(f"the control wrote no checkpoint and background valid at {valid} in {folder} (needed "
                              "by restart_at); its log is logs/forecast-control.log")
        return checkpoint, background

    def _balance(self, name: str) -> None:
        if name == CONTROL:
            return
        row = self.rows[name]
        if name == NOISE:
            row["balance"] = {"verdict": "not checked", "why": "the noise twin: one float32 ulp in one value"}
            return
        bound = self.spec["balance"]
        if bound["policy"] == "off" or not (self.receipt.get("balance_regions") or {}).get("cells", {}).get(name):
            row["balance"] = {"verdict": "not checked",
                              "why": "policy off" if bound["policy"] == "off" else "no state edit"}
            return
        start = self.restart * 3600.0
        mine = first_hour(read_balance(self._member_dir(name) / "forecast" / "balance-series.jsonl"), name, start)
        theirs = first_hour(read_balance(self._member_dir(CONTROL) / "forecast" / "balance-series.jsonl"), name,
                            start)
        row["balance"] = balance_verdict(mine, theirs, bound)
        static = _hydrostatic_words(row)
        if static:
            # The surface tendency reads only the column's mass: an edit written without its rebuild keeps that mass
            # and jolts in the vertical instead (60 km gfs_v17, 18 Dec 2026: residual 11,760 times the start's,
            # first-hour excess 0.21 hPa/h).  The static check names it.
            words = [w for w in (row["balance"].get("words"), static) if w]
            row["balance"].update(verdict="jolt", words="; ".join(words), hydrostatic=row["edit_summary"]["hydrostatic"])
        if row["balance"]["verdict"] == "jolt" and row["outcome"] == "ran":
            row["outcome"] = "jolt"
            row["warning"] = f"member {name} jolts: {row['balance']['words']}"

    def _watcher(self, name: str):
        start = self.restart * 3600.0
        bound = self.spec["balance"]
        mine_path = self._member_dir(name) / "forecast" / "balance-series.jsonl"
        control_path = self._member_dir(CONTROL) / "forecast" / "balance-series.jsonl"

        def watch():
            mine = first_hour(read_balance(mine_path), name, start)
            if mine is None:
                return None
            theirs = first_hour(read_balance(control_path), name, start)
            if theirs is None:
                return None
            verdict = balance_verdict(mine, theirs, bound)
            if verdict["verdict"] == "jolt":
                return f"refused by the balance check after its first hour: {verdict['words']}"
            return None
        return watch


def _versions() -> dict[str, Any]:
    from importlib import metadata
    out = {}
    for name in ("recast-woof",):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


# ------------------------------------------------------------------------------------------------ the door
def run_edit_command(args: argparse.Namespace) -> int:
    if args.print_schema:
        sys.stdout.write(schema_text())
        return 0
    if args.products_only:
        if args.out is None:
            raise EditRefusal("--products-only needs --out, the run folder whose forecasts ran")
        receipt = products_again(args.out)
        print(f"RECEIPT {Path(args.out).absolute() / 'hillclimb-edit-receipt.json'}", flush=True)
        return int(receipt.get("exit_code", EXIT_OK))
    if args.spec is None:
        raise EditRefusal("--spec is required (or --print-schema)")
    only = [m.strip() for m in args.members.split(",") if m.strip()] if args.members else None
    receipt = run_edit_set(args.spec, args.out, devices=args.devices, check=args.check, only=only,
                           forecast_prefix=args.forecast_prefix, keep_history=args.keep_history == "yes",
                           products=not args.no_products, one_lease=args.one_lease,
                           noise="off" if getattr(args, "no_noise", False) else None)
    if args.check:
        print(json.dumps(receipt, indent=2, default=str))
        return EXIT_OK
    for row in receipt.get("members", []):
        line = f"{row['name']}: {row['outcome']}"
        if row.get("warning") or row.get("reason"):
            line += f" ({row.get('warning') or row.get('reason')})"
        print(line, flush=True)
    print(f"RECEIPT {Path(args.out).absolute() / 'hillclimb-edit-receipt.json'}", flush=True)
    return int(receipt["exit_code"])


def add_parsers(words: argparse._SubParsersAction) -> None:
    parser = words.add_parser(
        "edit", help="EXPERIMENTAL: physically balanced state edits run as members beside an unedited control, with "
                     "difference maps, a numbers table and a receipt",
        description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--spec", type=Path, default=None, metavar="EDITS.json",
                        help="the edit set (gpuwm-hex.hillclimb-edit-set/v1; --print-schema prints its JSON Schema)")
    parser.add_argument("--out", type=Path, default=None, metavar="RUN", help="the run folder")
    parser.add_argument("--devices", default=None, metavar="D0,D1,...",
                        help="cards (indices within CUDA_VISIBLE_DEVICES) the members are spread over, one forecast "
                             "per card at a time (default: the spec's devices, else the visible card)")
    parser.add_argument("--check", action="store_true",
                        help="validate the edit set and plan the base; build, download and run nothing")
    parser.add_argument("--print-schema", action="store_true", help="print the edit set's JSON Schema and exit")
    parser.add_argument("--members", default=None, metavar="NAME,...",
                        help="run only these members (the control always runs)")
    parser.add_argument("--forecast-prefix", default=None, metavar="'CMD ...'",
                        help="a command each forecast runs under, e.g. a card queue's lease command ending in --; "
                             "{member} is replaced by the member's name")
    parser.add_argument("--one-lease", default=None, metavar="'CMD ...'",
                        help="run every forecast back to back inside one run of this command (a card queue's lease "
                             "command ending in --), so they ask for the card once; an aim's gradient and the first "
                             "hour of a mesh-plan base run before them, each asking for itself; not with restart_at")
    parser.add_argument("--keep-history", choices=("yes", "no"), default="yes",
                        help="keep each forecast's history after the products (default yes)")
    parser.add_argument("--no-products", action="store_true", help="run the forecasts and the balance check only")
    parser.add_argument("--no-noise", action="store_true",
                        help="run no noise twin (the control's start one float32 ulp apart in one value, run by "
                             "default beside two or more members to mark differences within noise)")
    parser.add_argument("--products-only", action="store_true",
                        help="draw the products of --out, whose forecasts have run, and rewrite its receipt")
    parser.set_defaults(handler=run_edit_command)


def run_batch(plan_path: Path) -> int:
    """The forecasts of a --one-lease plan, one after another, in this process's lease; results by name."""
    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    out = Path(plan["out"])
    # This process runs inside the lease: from here to its end is the card time the set held, the queue's wait
    # before it excluded.
    lease_started = time.monotonic()
    results: dict[str, Any] = {"_lease": {"granted_utc": _utc()}}
    control_rows = out / "members" / CONTROL / "forecast" / "balance-series.jsonl"
    for job in plan["jobs"]:
        watch = None
        if job.get("watch"):
            spec = json.loads((out / "hillclimb-edit-receipt.json").read_text(encoding="utf-8"))["spec_with_defaults"]
            mine = out / "members" / job["name"] / "forecast" / "balance-series.jsonl"

            def watch(name=job["name"], mine=mine, bound=spec["balance"]):
                a, b = first_hour(read_balance(mine), name, 0.0), first_hour(read_balance(control_rows), name, 0.0)
                verdict = balance_verdict(a, b, bound) if a and b else {"verdict": "pending"}
                return (f"refused by the balance check after its first hour: {verdict['words']}"
                        if verdict["verdict"] == "jolt" else None)
        env = {**os.environ, **job["env"]}
        results[job["name"]] = Forecast(job["name"], job["argv"], env, Path(job["log"])).run(watch)
        results["_lease"]["held_seconds"] = round(time.monotonic() - lease_started, 1)
        Path(plan["results"]).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    results["_lease"].update(released_utc=_utc(), held_seconds=round(time.monotonic() - lease_started, 1))
    Path(plan["results"]).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--batch":
        raise SystemExit(run_batch(Path(sys.argv[2])))
    raise SystemExit("usage: python -m woof.hex.hillclimb.edit --batch PLAN.json")


__all__ = ["add_parsers", "run_edit_set", "apply_edits", "apply_edit", "edit_direction", "validate_edit", "canonical_sha256",
           "run_edit_command", "EditRefusal"]
