#!/usr/bin/env python3
"""Runner of the 4dvar engine: three phases, each in its own process, with a warm-chain hook.

  - Phase 1 (--phase da): runs stage 1 and stage 2 of the 4D-Var analysis in a dedicated GPU Python
    process, writes the analysis (with the +0 m Monin-Obukhov t2m/q2/u10/v10 diagnostics updated),
    synoptic-debiased LBCs and da_receipt.json, and exits, releasing its CUDA context before the
    forecast starts.
  - Phase 2 (forecast): runs an unmodified standalone WOOF-HEX-A hrrrv5 forecast
    (--radiation-seconds 180) on the freed GPU, with the --restart-from + --da-analysis
    warm-chain hook.
  - Phase 3 (receipt): writes cycle_receipt.json with the recipe SHA-256, the subprocess isolation
    record, the MRMS check (mrms_files_opened == [], Jo_mrms_z == 0.0) and the nvidia-smi peak
    memory.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

warnings.filterwarnings(
    "ignore",
    message=r"The global interpreter lock \(GIL\) has been enabled.*",
    category=RuntimeWarning,
)

import netCDF4 as nc
import numpy as np
from scipy.ndimage import gaussian_filter
import yaml

from woof_rda.station_names import station_key
from woof_rda.config import load_and_validate_config, sha256_file
from woof_rda.engines.window_steps import (
    WindowUnstableError, at_step, forecast_step, plan_window_steps, regional_slot_steps, run_stepping_down,
)
from woof_rda import vram_need
from woof_rda.doctor import query_nvidia_gpus
from woof_rda.devices import card_id, find_card
from woof_rda.engines.fourdvar.whole_files import whole
from woof_rda.errors import EXIT_WINDOW_UNSTABLE, InsufficientVramError, MissingDataError, RefusedInputError

RVORD = 461.6 / 287.0
RD = 287.0
P0 = 100000.0
GAMMA = 1.4


def _early_parse_arg(flag: str) -> Optional[str]:
    prefix = f"{flag}="
    for i, a in enumerate(sys.argv):
        if a == flag and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith(prefix):
            return a[len(prefix):]
    return None


if __name__ == "__main__" and _early_parse_arg("--phase") == "da":
    _gpu_s = _early_parse_arg("--gpu")
    if _gpu_s is not None:
        from woof_rda.devices import card_id as _card_id

        os.environ["CUDA_VISIBLE_DEVICES"] = _card_id(int(_gpu_s))
    os.environ["WOOF_SATMEDMF_FAST_FLOAT"] = "1"
    os.environ["WOOF_SATMEDMF_SCALAR_PROMOTE"] = "1"
    os.environ["WOOF_SAS_FAST_FLOAT"] = "1"
    os.environ["WOOF_HEX_NUMERICS"] = "fast"


class NvidiaSmiPeakMonitor:
    """Polls nvidia-smi every 0.5 s for physical GPU memory.used (MiB)."""

    def __init__(self, gpu_id: int, interval_s: float = 0.5) -> None:
        self.gpu_id = int(gpu_id)
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "init"
        self.peak_mib_by_phase: Dict[str, float] = {}
        self.overall_peak_mib = 0.0
        self.n_samples = 0
        self._thr = threading.Thread(target=self._run, daemon=True)

    def start(self, phase: str = "da") -> None:
        self.set_phase(phase)
        self._thr.start()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self._phase = phase
            self.peak_mib_by_phase.setdefault(phase, 0.0)

    def _run(self) -> None:
        cmd = [
            "nvidia-smi",
            f"--id={card_id(self.gpu_id)}",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, timeout=30.0).strip()
                mib = float(out.splitlines()[0].strip())
                with self._lock:
                    self.n_samples += 1
                    if mib > self.overall_peak_mib:
                        self.overall_peak_mib = mib
                    if mib > self.peak_mib_by_phase.get(self._phase, 0.0):
                        self.peak_mib_by_phase[self._phase] = mib
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._thr.join(timeout=3.0)
        with self._lock:
            return {
                "gpu_id": self.gpu_id,
                "interval_s": self.interval_s,
                "n_samples": self.n_samples,
                "overall_peak_gib": round(self.overall_peak_mib / 1024.0, 3),
                "by_phase_peak_gib": {k: round(v / 1024.0, 3) for k, v in self.peak_mib_by_phase.items()},
            }


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    if not overrides:
        return out
    for dotted_key, val in overrides.items():
        parts = dotted_key.split(".")
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = val
    return out


def fp32_forecast_env(gpu_id: int, mesh_rows_json: Optional[str | Path] = None) -> Dict[str, str]:
    """Build Blackwell/sm_120/sm_103 FP32-safe environment for standalone WOOF-HEX-A forecasts."""
    from woof_rda.devices import card_env

    cards = card_env(gpu_id)
    env = {
        **os.environ,
        **cards,
        "WOOF_SATMEDMF_FAST_FLOAT": "1",
        "WOOF_SATMEDMF_SCALAR_PROMOTE": "1",
        "WOOF_SAS_FAST_FLOAT": "1",
        "WOOF_HEX_NUMERICS": "fast",
        "WOOF_HEX_NO_ROLLBACK": "1",
        "WOOF_HEX_DEFER_HEALTH_LEDGER": "1",
        "WOOF_HEX_DEFER_RUC_SYNC": "1",
        "WOOF_HEX_VALIDATE_CADENCE": "0",
        "WOOF_HEX_SINGLE_PASS_CLAMP": "1",
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "32"),
        "FAST_GEOM_THREADS": os.environ.get("FAST_GEOM_THREADS", "8"),
    }
    if mesh_rows_json is not None:
        env["WOOF_HEX_MESH_ROWS"] = str(mesh_rows_json)
    return env


def _parse_mpas_time_utc(text: str) -> Optional[dt.datetime]:
    s = str(text).strip().strip("'\"")
    m = re.search(r"(\d{4})-(\d{2})-(\d{2})[_T ](\d{2})[:.](\d{2})[:.](\d{2})", s)
    if not m:
        return None
    y, mo, d, H, M, S = (int(g) for g in m.groups())
    return dt.datetime(y, mo, d, H, M, S, tzinfo=dt.timezone.utc)


def resolve_restart_origin_start_and_hours(
    *,
    start_time_mpas: str,
    hours: float,
    restart_from: Optional[Path] = None,
    init_nc: Optional[Path] = None,
    checkpoint_hours: Optional[float] = None,
    restart_origin_start_time_mpas: Optional[str] = None,
) -> Tuple[str, float, Optional[float], float]:
    """Resolve `woof hex` / `gpuwm-hex` origin `--start-time` and total `--hours` when `--restart-from` is active.

    Prevents the moving-carrier refusal:
        "the moving carrier belongs to a run that started <origin_time>; this case starts <T0>"

    When resuming from a checkpoint at T0 = origin_time + spinup_hours, `woof hex` / `gpuwm-hex` expects:
      - `--start-time` = origin_time (`T0 - spinup_hours`)
      - `--hours` = `spinup_hours + lead_hours`
      - `--checkpoint-hours` = `spinup_hours + checkpoint_hours` (if set)

    Returns `(eff_start_time_mpas, eff_hours, eff_checkpoint_hours, spinup_hours)`.
    """
    lead_h = float(hours)
    if restart_from is None:
        return str(start_time_mpas), lead_h, checkpoint_hours, 0.0

    t0_dt = _parse_mpas_time_utc(start_time_mpas)
    if t0_dt is None:
        return str(start_time_mpas), lead_h, checkpoint_hours, 0.0

    origin_dt: Optional[dt.datetime] = None
    spinup_h: float = 0.0

    # Priority 1: explicit origin override
    if restart_origin_start_time_mpas:
        cand = _parse_mpas_time_utc(restart_origin_start_time_mpas)
        if cand is not None:
            origin_dt = cand
            if origin_dt < t0_dt:
                spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0

    # Priority 2a: inspect tiny JSON sidecar (<ckpt>.pkl.json) before touching multi-GB pickle
    if origin_dt is None and restart_from is not None:
        rp = Path(restart_from)
        sidecar = Path(f"{rp}.json")
        if sidecar.is_file():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                if isinstance(meta, Mapping):
                    t_sec_val = None
                    for k_sec in ("time_seconds", "elapsed_seconds", "sim_time_s"):
                        if meta.get(k_sec) is not None:
                            try:
                                t_sec_val = float(meta[k_sec])
                                break
                            except (TypeError, ValueError):
                                pass
                    for k_orig in ("origin_time", "run_start_time", "origin_start_time", "start_time", "initial_time"):
                        if meta.get(k_orig):
                            cand = _parse_mpas_time_utc(str(meta[k_orig]))
                            if cand is not None:
                                origin_dt = cand
                                break
                    vt_meta = _parse_mpas_time_utc(str(meta["valid_time"])) if meta.get("valid_time") else t0_dt
                    if origin_dt is not None:
                        if origin_dt < t0_dt:
                            if t_sec_val is not None and t_sec_val > 0.0:
                                spinup_h = t_sec_val / 3600.0
                            else:
                                spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0
                    elif t_sec_val is not None and t_sec_val > 0.0 and vt_meta is not None:
                        cand_origin = vt_meta - dt.timedelta(seconds=t_sec_val)
                        if cand_origin < t0_dt:
                            origin_dt = cand_origin
                            spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0
            except Exception:
                pass

    # Priority 2b: inspect small (<256 MiB) checkpoint pickle (`origin_time` / `time_seconds`)
    if origin_dt is None and restart_from is not None:
        rp = Path(restart_from)
        if rp.is_file() and 16 < rp.stat().st_size < (256 * 1024 * 1024):
            try:
                import pickle

                with rp.open("rb") as fh:
                    obj = pickle.load(fh)
                if isinstance(obj, Mapping):
                    for k_orig in ("origin_time", "run_start_time", "origin_start_time", "start_time", "initial_time"):
                        if obj.get(k_orig):
                            cand = _parse_mpas_time_utc(str(obj[k_orig]))
                            if cand is not None:
                                origin_dt = cand
                                break
                    t_sec_val = None
                    for k_sec in ("time_seconds", "elapsed_seconds", "sim_time_s"):
                        if obj.get(k_sec) is not None:
                            try:
                                t_sec_val = float(obj[k_sec])
                                break
                            except (TypeError, ValueError):
                                pass
                    vt_obj = _parse_mpas_time_utc(str(obj["valid_time"])) if obj.get("valid_time") else t0_dt
                    if origin_dt is not None:
                        if origin_dt < t0_dt:
                            if t_sec_val is not None and t_sec_val > 0.0:
                                spinup_h = t_sec_val / 3600.0
                            else:
                                spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0
                    elif t_sec_val is not None and t_sec_val > 0.0 and vt_obj is not None:
                        cand_origin = vt_obj - dt.timedelta(seconds=t_sec_val)
                        if cand_origin < t0_dt:
                            origin_dt = cand_origin
                            spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0
            except Exception:
                pass

    # Priority 3: read cold origin xtime from init_nc when strictly earlier than T0
    if origin_dt is None and init_nc is not None and Path(init_nc).is_file():
        init_xt = _read_xtime_utc(Path(init_nc))
        if init_xt is not None and init_xt < t0_dt:
            origin_dt = init_xt
            spinup_h = (t0_dt - origin_dt).total_seconds() / 3600.0

    if origin_dt is not None and spinup_h > 0.0:
        eff_start = origin_dt.strftime("%Y-%m-%d_%H:%M:%S")
        eff_hours = lead_h + spinup_h
        eff_ckpt = (float(checkpoint_hours) + spinup_h) if checkpoint_hours is not None else None
        return eff_start, eff_hours, eff_ckpt, spinup_h
    return str(start_time_mpas), lead_h, checkpoint_hours, 0.0


def program_of_this_run() -> Dict[str, Any]:
    """The versions of the program and one hash over its files, for the receipt.

    Every .py, .cu and .cuh file of woof_rda and of woof.hex counts, with its name. The breakage this prevents: two runs
    with one recipe and two sources (reports from 25 and from 35 dBZ, 15 June 2025) left the same receipt."""
    import hashlib

    import woof.hex
    import woof_rda

    def files_hash(folder: Path) -> str:
        h = hashlib.sha256()
        for path in sorted(p for p in folder.rglob("*") if p.suffix in (".py", ".cu", ".cuh")):
            h.update(path.relative_to(folder).as_posix().encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
        return h.hexdigest()

    return {
        "woof_version": str(getattr(sys.modules["woof"], "__version__", "unknown")),
        "woof_rda_version": str(woof_rda.__version__),
        "woof_rda_files_sha256": files_hash(Path(woof_rda.__file__).resolve().parent),
        "woof_hex_files_sha256": files_hash(Path(woof.hex.__file__).resolve().parent),
    }


def build_gpuwm_hex_forecast_cmd(
    *,
    mesh_row: str,
    grid_nc: Path,
    static_nc: Path,
    init_nc: Path,
    lbc_dir: Path,
    start_time_mpas: str,
    hours: float,
    out_dir: Path,
    scratch_dir: Path,
    dt_s: int = 20,
    radiation_seconds: int = 180,
    history_every_min: int = 15,
    case_label: str = "woof_rda_fc",
    physics_suite: str = "hrrrv5",
    restart_from: Optional[Path] = None,
    da_analysis: Optional[Path] = None,
    checkpoint_hours: Optional[float] = None,
    python_exe: Optional[str] = None,
    n_acoustic_sub_steps: Optional[int] = None,
) -> List[str]:
    """Construct standalone WOOF-HEX-A forecast CLI command with --restart-from + --da-analysis warm-chain support."""
    eff_start_time, eff_hours, eff_ckpt_hours, _ = resolve_restart_origin_start_and_hours(
        start_time_mpas=start_time_mpas,
        hours=hours,
        restart_from=restart_from,
        init_nc=init_nc,
        checkpoint_hours=checkpoint_hours,
    )
    cmd = [
        python_exe or sys.executable,
        "-m",
        "woof.hex.cli",
        "forecast",
        "--mesh",
        str(mesh_row),
        "--grid",
        str(grid_nc),
        "--static",
        str(static_nc),
        "--init",
        str(init_nc),
        "--lbc-dir",
        str(lbc_dir),
        "--start-time",
        str(eff_start_time),
        "--init-source",
        str(case_label),
        "--hours",
        f"{float(eff_hours):.4f}",
        "--dt",
        str(int(dt_s)),
        "--radiation-seconds",
        str(int(radiation_seconds)),
        "--history-every-minutes",
        str(int(history_every_min)),
        "--history-codec",
        "deflate-fast",
        "--case-label",
        str(case_label),
        "--no-products",
        "--no-store",
        "--waves",
        "off",
        "--physics-suite",
        str(physics_suite),
        "--numerics",
        "fast",
        "--scratch",
        str(scratch_dir),
        "--out",
        str(out_dir),
    ]
    if n_acoustic_sub_steps is not None:
        # The breakage this prevents: with none named the hrrrv5 suite's table for the mesh gave 2, and the forecast ran with
        # half of the sound steps of the analysis window it starts from.
        cmd.extend(["--acoustic-substeps", str(int(n_acoustic_sub_steps))])
    if eff_ckpt_hours is not None:
        cmd.extend(["--checkpoint-hours", repr(float(eff_ckpt_hours))])
    if restart_from is not None:
        cmd.extend(["--restart-from", str(restart_from)])
    if da_analysis is not None:
        cmd.extend(["--da-analysis", str(da_analysis)])
    return cmd


def run_gpuwm_hex_forecast(
    *,
    gpu_id: int,
    mesh_row: str,
    grid_nc: Path,
    static_nc: Path,
    init_nc: Path,
    lbc_dir: Path,
    start_time_mpas: str,
    hours: float,
    out_dir: Path,
    dt_s: int = 20,
    radiation_seconds: int = 180,
    history_every_min: int = 15,
    case_label: str = "woof_rda_fc",
    physics_suite: str = "hrrrv5",
    mesh_rows_json: Optional[Path] = None,
    restart_from: Optional[Path] = None,
    da_analysis: Optional[Path] = None,
    checkpoint_hours: Optional[float] = None,
    n_acoustic_sub_steps: Optional[int] = None,
) -> float:
    """Launch unmodified standalone WOOF-HEX-A forecast on a clean GPU."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir = out_dir / "_scratch"
    shutil.rmtree(scratch_dir, ignore_errors=True)
    cmd = build_gpuwm_hex_forecast_cmd(
        mesh_row=mesh_row,
        grid_nc=grid_nc,
        static_nc=static_nc,
        init_nc=init_nc,
        lbc_dir=lbc_dir,
        start_time_mpas=start_time_mpas,
        hours=hours,
        out_dir=out_dir,
        scratch_dir=scratch_dir,
        dt_s=dt_s,
        radiation_seconds=radiation_seconds,
        history_every_min=history_every_min,
        case_label=case_label,
        physics_suite=physics_suite,
        restart_from=restart_from,
        da_analysis=da_analysis,
        checkpoint_hours=checkpoint_hours,
        n_acoustic_sub_steps=n_acoustic_sub_steps,
    )
    env = fp32_forecast_env(gpu_id, mesh_rows_json=mesh_rows_json)
    t0 = time.perf_counter()
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    shutil.rmtree(scratch_dir, ignore_errors=True)
    if r.returncode != 0:
        raise RuntimeError(f"Forecast {case_label} failed rc={r.returncode}: {r.stderr[-1000:]}")
    return round(wall, 2)


def check_fourdvar_vram_upfront(
    gpu_id: int,
    cfg: Mapping[str, Any],
    *,
    mesh_receipt_path: Path,
    max_vram_gib: Optional[float] = None,
) -> float:
    """Refuse (rc=5) before touching the card when the mesh's resident need does not fit; return the budget to use.

    The need is sized from the mesh (``woof_rda.vram_need``), not a fixed 80 GiB: the tape goes to pinned host memory
    beyond the budget, so a 32 GB card runs any mesh whose model and solver state it holds. The recipe's
    ``hardware_gates.min_vram_gib`` is no longer a floor; below it the tape spills (slower, not refused).
    """
    hw = cfg.get("hardware_gates") or {}
    n_cells, n_levels = vram_need.mesh_size(mesh_receipt_path)
    gpus = query_nvidia_gpus()
    match = find_card(gpus, gpu_id)
    if match is None:
        raise InsufficientVramError(f"INSUFFICIENT GPU VRAM: GPU {gpu_id} not detected via nvidia-smi")
    free_gib = float(match["free_gib"])
    refusal, budget, need = vram_need.admit(free_gib, n_cells, n_levels, max_vram_gib=max_vram_gib, hardware_gates=hw,
                                             threads=vram_need.card_threads(match.get("uuid"), match.get("compute_cap")))
    if refusal is not None:
        raise InsufficientVramError(f"INSUFFICIENT GPU VRAM on GPU {gpu_id} for the 4dvar engine: {refusal}")
    floor = hw.get("min_vram_gib")
    if floor is not None and budget < float(floor):
        print(f"[woof-rda] GPU {gpu_id}: budget {budget:.1f} GiB (mesh keeps {need:.1f} GiB on the card) is below the "
              f"recipe's {float(floor):.0f} GiB in-card tape profile: the tape spills to pinned host memory", flush=True)
    return budget


def window_host_bytes(n_cells: int, n_levels: int, n_steps: int, m_cfg: Mapping[str, Any], n_edges: Optional[int] = None) -> int:
    """Main memory in which the window keeps its steps for the backward run: about 9.5 kB a cell and step.

    Counted from the arrays of FastCompiledHrrrv5Model._ensure_pinned_ring and InnerPhysicsCompiledHrrrv5Model.
    _ensure_phys_pinned_ring: two states a step, the heating, and what the boundary layer, the ground and the radiation read.
    What a small card's tape sends to main memory comes on top and is watched while it goes there (hostmem.host_room_problem)."""
    c, e, nz = int(n_cells) + 1, (int(n_edges) if n_edges is not None else 3 * int(n_cells)) + 1, int(n_levels)
    low = min(nz, 28)
    state = nz * c * 2 + nz * e + (nz + 1) * c + 8 * nz * c
    step = 2 * state + nz * c
    if any(bool(m_cfg.get(k, True)) for k in ("enable_pbl", "enable_lsm", "enable_rad")):
        step += 3 * low * c + low * e + 4 * c
    if bool(m_cfg.get("enable_rad", True)):
        step += 7 * nz * c + low * e + 4 * c
    return 4 * step * int(n_steps)


def check_window_host_memory(n_cells: int, n_levels: int, step_s: float, m_cfg: Mapping[str, Any], n_edges: Optional[int] = None) -> int:
    """Refuse before the start when main memory cannot hold the window's steps; returns the need in bytes.

    The breakage this prevents: a 480 km area needs 48 GiB at 3 km and 108 GiB at 2.25 km (202,121 cells, 60 steps), more
    than a machine with 128 GB has free beside the system. Only the card was looked at, and the run was ended by the system
    minutes later, without a word of the reason."""
    from woof_rda.errors import InsufficientHostMemoryError
    from woof_rda.hostmem import HOST_FLOOR_BYTES, host_bytes_left

    n_steps = int(round(float(m_cfg["window_minutes"]) * 60.0 / float(step_s)))
    need, left = window_host_bytes(n_cells, n_levels, n_steps, m_cfg, n_edges), host_bytes_left()
    if left is not None and need + HOST_FLOOR_BYTES > left:
        g = float(1 << 30)
        raise InsufficientHostMemoryError(
            f"MAIN MEMORY: the analysis window of {n_steps} steps on {int(n_cells):,} cells keeps {need / g:.0f} GiB in main memory, "
            f"and this machine has {left / g:.0f} GiB free ({HOST_FLOOR_BYTES / g:.0f} GiB stay unused); take a smaller area, a "
            f"coarser mesh, or a machine with more memory")
    return need


def resolve_init_routing(
    *,
    background: str,
    mesh_receipt_path: Path,
    t0_dt: dt.datetime,
    window_minutes: int = 15,
    ctrl_dir: Optional[Path] = None,
    bg_beg_nc: Optional[Path] = None,
    bg_end_nc: Optional[Path] = None,
    lbc_dir_override: Optional[Path] = None,
    restart_from: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate mesh receipt and resolve RRFS vs HRRR init/LBC/background routing cleanly."""
    src = background.strip().lower()
    if src not in ("rrfs", "hrrr"):
        raise RefusedInputError(f"INVALID BACKGROUND '{background}': expected 'rrfs' or 'hrrr'")
    if not mesh_receipt_path.is_file():
        raise MissingDataError(f"Mesh receipt not found: {mesh_receipt_path}")
    try:
        rec = json.loads(mesh_receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RefusedInputError(f"Malformed mesh receipt {mesh_receipt_path}: {exc}") from exc

    for key in ("mesh_row", "grid_nc", "static_nc", "init_nc", "lbc_dir"):
        if not rec.get(key):
            raise RefusedInputError(f"Mesh receipt missing required field '{key}': {mesh_receipt_path}")

    grid_nc = Path(rec["grid_nc"])
    static_nc = Path(rec["static_nc"])
    init_nc = Path(rec["init_nc"])
    lbc_dir = Path(lbc_dir_override) if lbc_dir_override is not None else Path(rec["lbc_dir"])
    mesh_rows_json = Path(rec["mesh_rows_json"]) if rec.get("mesh_rows_json") else None

    for role, p in (("grid_nc", grid_nc), ("static_nc", static_nc), ("init_nc", init_nc)):
        if not p.is_file():
            raise MissingDataError(f"Missing {role}: {p}")
    if not lbc_dir.is_dir():
        raise MissingDataError(f"Missing lbc_dir: {lbc_dir}")

    t_beg_dt = t0_dt - dt.timedelta(minutes=int(window_minutes))
    if bg_beg_nc is None and ctrl_dir is not None:
        bg_beg_nc = ctrl_dir / f"history.{t_beg_dt.strftime('%Y-%m-%d_%H.%M.%S')}.nc"
    if bg_end_nc is None and ctrl_dir is not None:
        bg_end_nc = ctrl_dir / f"history.{t0_dt.strftime('%Y-%m-%d_%H.%M.%S')}.nc"
    if bg_beg_nc is None:
        bg_beg_nc = init_nc
    if bg_end_nc is None:
        bg_end_nc = init_nc

    for role, p in (("bg_beg_nc", bg_beg_nc), ("bg_end_nc", bg_end_nc)):
        if not p.is_file():
            raise MissingDataError(f"Missing {role}: {p}")
    if restart_from is not None and not restart_from.is_file():
        raise MissingDataError(f"Missing --restart-from checkpoint: {restart_from}")

    # The two states of the window must be of the window's own times, the start file too when it stands in for one.
    # THE BREAKAGE THIS PREVENTS: with no control run named, a start file of any age was taken for the forecast and the
    # analysis stamped with the asked time (20 Aug 2026, 16:00 for 17:15: vapour off by 1.6 g/kg, 11 heavy columns of 73).
    for role, p_chk, exp_dt in (("bg_beg_nc", bg_beg_nc, t_beg_dt), ("bg_end_nc", bg_end_nc, t0_dt)):
        if "xtime" in _nc_var_names(p_chk):
            xt = _read_xtime_utc(p_chk)
            if xt is not None and abs((xt - exp_dt).total_seconds()) > 60.0:
                stands_in = "" if p_chk != init_nc else (
                    "; this is the start file of the mesh receipt, used because no control forecast was named: name the folder of "
                    "the control forecast's history files with --ctrl-dir (or the two states with --bg-beg and --bg-end)")
                raise RefusedInputError(
                    f"XTIME MISMATCH on {role} ({p_chk.name}): file xtime={xt.isoformat()} != expected {exp_dt.isoformat()}{stands_in}"
                )

    return {
        "background": src,
        "lbc_source": src,
        "mesh_row": str(rec["mesh_row"]),
        "mesh_rows_json": mesh_rows_json,
        "grid_nc": grid_nc,
        "static_nc": static_nc,
        "init_nc": init_nc,
        "lbc_dir": lbc_dir,
        "bg_beg_nc": bg_beg_nc,
        "bg_end_nc": bg_end_nc,
        "restart_from": restart_from,
        "t_beg_dt": t_beg_dt,
        "t0_dt": t0_dt,
        "label_prefix": f"woof_rda_4dvar_{src}",
    }


def refuse_without_reports(
    z_slots: Sequence[Any], vr_slots: Sequence[Any], aux: Mapping[str, Any], o_cfg: Mapping[str, Any],
    aux_obs_root: Optional[Path], obs_dir: Path, t_beg_dt: dt.datetime, t0_dt: dt.datetime,
) -> None:
    """Stop when no report of any kind falls into the window.

    THE BREAKAGE THIS PREVENTS: with the wrong time or the wrong folder asked, nothing matched, the search had nothing to
    fit, and the unchanged forecast was written and stamped as an analysis."""
    slots = [*z_slots, *vr_slots]
    for name in ("sfc_slots", "upper_s1", "upper_s2") + (("glm_slots",) if bool(o_cfg.get("goes_glm_lightning", True)) else ()):
        slots.extend(aux.get(name) or [])
    if any(s is not None for s in slots):
        return
    if bool(o_cfg.get("goes_abi_clear_wv", True)) and _goes_abi_closest(aux_obs_root, t0_dt) is not None:
        return
    where = f"{obs_dir}" + (f" and {aux_obs_root}" if aux_obs_root is not None else "")
    raise MissingDataError(
        f"NO REPORTS for {t_beg_dt:%Y-%m-%d %H:%M} to {t0_dt:%Y-%m-%d %H:%M} UTC in {where}: check --start (UTC) and "
        f"--obs-dir, or gather them with `woof rda build-obs`")


def _nc_var_names(nc_path: Path) -> set[str]:
    try:
        with nc.Dataset(str(nc_path), "r") as ds:
            return set(ds.variables.keys())
    except Exception:
        return set()


def _read_xtime_utc(nc_path: Path) -> Optional[dt.datetime]:
    try:
        with nc.Dataset(str(nc_path), "r") as ds:
            if "xtime" not in ds.variables:
                return None
            raw = ds["xtime"][0]
            s = (raw.tobytes().decode("ascii", errors="ignore") if hasattr(raw, "tobytes") else "".join(str(c) for c in raw))
            s = s.split("\x00")[0].strip()
            return dt.datetime.strptime(s, "%Y-%m-%d_%H:%M:%S").replace(tzinfo=dt.timezone.utc)
    except Exception:
        return None


def apply_scale_selective_synoptic_anchor(
    init_ref_nc: Path,
    bg_nc: Path,
    hourly_anl_nc: Path,
    out_nc: Path,
    *,
    scale_km: float = 200.0,
    weight: float = 0.25,
) -> Dict[str, Any]:
    """Gentle hourly >200 km Gaussian low-pass blend toward fresh hourly RRFS/HRRR analysis.

    Blends only large-scale (>200 km) theta, qv, u, and skintemp while keeping 100% of <100 km
    storm structure and 100% of hydrometeors completely warm. Uses domain-mean latitude scaling
    and exact MPAS EOS (Rv/Rd = 461.6/287.0).
    """
    t0 = time.perf_counter()
    shutil.copy2(bg_nc, out_nc)
    if not hourly_anl_nc.is_file():
        return {"applied": False, "reason": f"missing {hourly_anl_nc}"}

    with nc.Dataset(str(init_ref_nc), "r") as di:
        lat_c = np.degrees(np.asarray(di["latCell"][:], np.float64))
        lon_c = np.degrees(np.asarray(di["lonCell"][:], np.float64))
        lon_c = np.where(lon_c > 180.0, lon_c - 360.0, lon_c)
        lat_e = np.degrees(np.asarray(di["latEdge"][:], np.float64))
        lon_e = np.degrees(np.asarray(di["lonEdge"][:], np.float64))
        lon_e = np.where(lon_e > 180.0, lon_e - 360.0, lon_e)
        bdy_c = np.asarray(di["bdyMaskCell"][:], np.int32)
        bdy_e = np.asarray(di["bdyMaskEdge"][:], np.int32)

    dx_km = 25.0
    cos_ref = max(0.2, math.cos(math.radians(float(np.mean(lat_c)))))
    dlat = dx_km / 111.195
    dlon = dx_km / (111.195 * cos_ref)
    glats = np.arange(float(lat_c.min()) - 0.5, float(lat_c.max()) + 0.5, dlat)
    glons = np.arange(float(lon_c.min()) - 0.5, float(lon_c.max()) + 0.5, dlon)
    ny, nx = len(glats), len(glons)
    sigma_pts = float(scale_km) / dx_km

    iy_c = np.clip(np.round((lat_c - glats[0]) / dlat).astype(np.int32), 0, ny - 1)
    ix_c = np.clip(np.round((lon_c - glons[0]) / dlon).astype(np.int32), 0, nx - 1)
    flat_c = iy_c * nx + ix_c
    cnt_c = np.bincount(flat_c, minlength=ny * nx).reshape(ny, nx).astype(np.float64)
    has_c = cnt_c > 0

    iy_e = np.clip(np.round((lat_e - glats[0]) / dlat).astype(np.int32), 0, ny - 1)
    ix_e = np.clip(np.round((lon_e - glons[0]) / dlon).astype(np.int32), 0, nx - 1)
    flat_e = iy_e * nx + ix_e
    cnt_e = np.bincount(flat_e, minlength=ny * nx).reshape(ny, nx).astype(np.float64)
    has_e = cnt_e > 0

    def _lowpass(diff_1d: np.ndarray, flat_idx: np.ndarray, cnt: np.ndarray, has: np.ndarray, iy: np.ndarray, ix: np.ndarray) -> np.ndarray:
        s = np.bincount(flat_idx, weights=diff_1d.astype(np.float64), minlength=ny * nx).reshape(ny, nx)
        g = np.where(has, s / np.maximum(1.0, cnt), 0.0)
        num = gaussian_filter(g * has.astype(np.float64), sigma=sigma_pts, mode="nearest")
        den = np.maximum(1e-6, gaussian_filter(has.astype(np.float64), sigma=sigma_pts, mode="nearest"))
        return (num / den).astype(np.float32)[iy, ix]

    keep_c = (bdy_c == 0).astype(np.float32)
    keep_e = (bdy_e == 0).astype(np.float32)
    stats: Dict[str, Any] = {}

    with nc.Dataset(str(hourly_anl_nc), "r") as dh, nc.Dataset(str(out_nc), "r+") as da:
        for vn, cap, is_edge in (("theta", 2.0, False), ("qv", 0.0015, False), ("u", 4.0, True)):
            if vn not in da.variables or vn not in dh.variables:
                continue
            a = np.asarray(da[vn][0], np.float32)
            h = np.asarray(dh[vn][0], np.float32)
            if a.shape != h.shape:
                continue
            diff = h - a
            inc = np.zeros_like(a)
            kmask = keep_e if is_edge else keep_c
            for k in range(a.shape[1]):
                lp = (
                    _lowpass(diff[:, k], flat_e, cnt_e, has_e, iy_e, ix_e)
                    if is_edge
                    else _lowpass(diff[:, k], flat_c, cnt_c, has_c, iy_c, ix_c)
                )
                inc[:, k] = np.clip(weight * lp, -cap, cap) * kmask
            new_v = a + inc
            if vn == "qv":
                new_v = np.clip(new_v, 1e-7, 0.035)
            elif vn == "theta":
                new_v = np.clip(new_v, 180.0, 750.0)
            da[vn][0] = new_v
            stats[f"{vn}_rms_blend"] = round(float(np.sqrt(np.mean(inc * inc))), 4)

        if "skintemp" in da.variables and "skintemp" in dh.variables:
            a = np.asarray(da["skintemp"][0], np.float32)
            h = np.asarray(dh["skintemp"][0], np.float32)
            inc = np.clip(weight * _lowpass(h - a, flat_c, cnt_c, has_c, iy_c, ix_c), -2.0, 2.0) * keep_c
            da["skintemp"][0] = a + inc
            stats["skintemp_rms_blend_K"] = round(float(np.sqrt(np.mean(inc * inc))), 4)

        if all(k in da.variables for k in ("theta", "qv", "rho", "pressure_base", "pressure_p")):
            th = np.asarray(da["theta"][0], np.float64)
            qv = np.asarray(da["qv"][0], np.float64)
            rho = np.asarray(da["rho"][0], np.float64)
            pb = np.asarray(da["pressure_base"][0], np.float64)
            thm = th * (1.0 + RVORD * np.maximum(0.0, qv))
            p_tot = P0 * np.power(np.maximum(1e-6, RD * rho * thm / P0), GAMMA)
            da["pressure_p"][0] = (p_tot - pb).astype(np.float32)
            if "pressure" in da.variables:
                da["pressure"][0] = p_tot.astype(np.float32)

    return {
        "applied": True,
        "hourly_anl_nc": str(hourly_anl_nc),
        "scale_km": float(scale_km),
        "weight": float(weight),
        "wall_s": round(time.perf_counter() - t0, 2),
        **stats,
    }


#: The columns each point family's loader reads; a file of the family without one of them is refused by name.
VAD_KEYS = ("epoch", "qc_flag", "u", "v", "lat", "lon", "z_msl", "se_u", "se_v")
SURFACE_DENSE_KEYS = ("split_withheld", "epoch", "lat", "lon", "T2m_k", "qv2m", "u10", "v10", "station")
GLM_GRID_KEYS = ("bin_start_epoch", "lat_centers", "lon_centers", "fed_5min_10km")
GLM_POINT_KEYS = ("lat", "lon", "epoch", "fed_5min_10km")
VAD_PATTERNS = ("vad_winds_*Z.npz", "vad_winds*.npz")
SURFACE_DENSE_PATTERNS = ("surface_dense_*.npz",)
GLM_PATTERNS = ("goes*_glm_*.npz",)
ABI_PATTERNS = ("goes*_abi_*.npz",)


def _find_all(root: Optional[Path], patterns: Sequence[str]) -> List[Path]:
    """Every file of one observation family in a cycle's aux folder (the union of its patterns, sorted).

    THE BREAKAGE THIS PREVENTS: until 1.2.5 only the first file of each family was read, so observations dropped
    beside the public file (range towers, profilers, a second lightning source) were silently left out.
    """
    if root is None or not root.is_dir():
        return []
    found = {p for pat in patterns for p in root.glob(pat) if "verif" not in p.name.lower()}
    return whole(sorted(found))


def _row_identity(cols: Mapping[str, np.ndarray]) -> np.ndarray:
    """One opaque key per row, equal only for rows equal in every column (NaN equal to the same NaN)."""
    n = len(next(iter(cols.values())))
    parts = []
    for k in sorted(cols):
        a = np.asarray(cols[k])
        if a.dtype.kind in "fc":
            b = np.ascontiguousarray(a.astype(np.float64)).view(np.uint8).reshape(n, -1)
        elif a.dtype.kind in "iub":
            b = np.ascontiguousarray(a.astype(np.int64)).view(np.uint8).reshape(n, -1)
        else:
            s = np.asarray([str(x) for x in a.tolist()], dtype=np.str_)
            b = np.ascontiguousarray(s).view(np.uint8).reshape(n, -1)
        parts.append(b)
    m = np.ascontiguousarray(np.concatenate(parts, axis=1))
    return m.view(np.dtype((np.void, m.shape[1]))).ravel()


def _merge_point_files(paths: Sequence[Path], keys: Sequence[str], optional: Mapping[str, Any] = {}) -> Optional[Dict[str, np.ndarray]]:
    """The rows of every file of one point family, concatenated; a row repeated across files counts once.

    ``optional`` columns come along where a file has them; where it has not, the rows hold the value given with the name.
    """
    if not paths:
        return None
    cols: Dict[str, List[np.ndarray]] = {k: [] for k in keys}
    extra: Dict[str, List[np.ndarray]] = {k: [] for k in optional}
    for p in paths:
        with np.load(p, allow_pickle=True) as d:
            missing = [k for k in keys if k not in d.files]
            if missing:
                raise MissingDataError(f"observation file {p} lacks {missing} (its family needs {list(keys)})")
            n = len(d[keys[0]])
            for k in keys:
                a = np.asarray(d[k])
                if a.shape[:1] != (n,):
                    raise MissingDataError(f"observation file {p}: column {k} has {a.shape[:1]} rows, {keys[0]} has {n}")
                cols[k].append(a)
            for k, blank in optional.items():
                extra[k].append(np.asarray(d[k]).astype(type(blank)) if k in d.files and len(d[k]) == n else np.full(n, blank))
    merged = {k: np.concatenate(v) for k, v in cols.items()}
    more = {k: np.concatenate(v) for k, v in extra.items()}
    if len(paths) > 1 and len(merged[keys[0]]) > 0:
        _, first = np.unique(_row_identity(merged), return_index=True)
        keep = np.sort(first)
        merged = {k: v[keep] for k, v in merged.items()}
        more = {k: v[keep] for k, v in more.items()}
    return {**merged, **more}


def resolve_radar_window_dir(obs_dir: Path, t0_dt: dt.datetime, window_minutes: int = 15) -> Path:
    """The folder a 4dvar cycle at T0 reads its radar from: --obs-dir itself when it holds radar_z.nc4, else the
    window folder `woof rda build-obs` wrote under it (w{N}_{HHMM}_{HHMM}Z for the recipe's window, then w15_...).

    THE BREAKAGE THIS PREVENTS: until 1.2.7 the analysis read radar only from --obs-dir itself, so given the folder
    build-obs wrote (as the fast engine and the README take it) it read no radar, while status.json counted the
    window folder's radar as used.
    """
    obs_dir = Path(obs_dir)
    if (obs_dir / "radar_z.nc4").is_file():
        return obs_dir
    for n in dict.fromkeys((int(window_minutes), 15)):
        w = obs_dir / f"w{n}_{t0_dt - dt.timedelta(minutes=n):%H%M}_{t0_dt:%H%M}Z"
        if (w / "radar_z.nc4").is_file():
            return w
    return obs_dir


def _buildobs_surface_points(station_dirs: Sequence[Path], t0_dt: dt.datetime) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Path]]:
    """The training stations `woof rda build-obs` wrote for the cycle at T0 (surface_obs_*.nc4, never the held-out
    file), as the dense-surface columns the analysis reads, and the file they came from.

    THE BREAKAGE THIS PREVENTS: until 1.2.7 the 4dvar analysis read stations only from surface_dense_*.npz in
    --aux-obs-dir, which no public command writes, so a public cycle (build-obs, then run) analysed radar alone
    while its status counted the stations of the build-obs file as used.
    """
    from woof_rda.engines.fast.cycle_driver import resolve_surface_obs_path
    from woof_rda.engines.fast.multi_radar_obs_gpu import mixing_ratio

    seen = []
    for d in station_dirs:
        if d is None:
            continue
        d = Path(d)
        if d in seen or not d.is_dir():
            continue
        seen.append(d)
        try:
            p = resolve_surface_obs_path(d, t0_dt, t0_dt - dt.timedelta(minutes=15))
        except MissingDataError:
            continue
        try:
            with nc.Dataset(str(p), "r") as ds:
                md = ds.groups["MetaData"]
                ov = ds.groups["ObsValue"]
                lat = np.asarray(md["latitude"][:], dtype=np.float64)
                n = len(lat)

                def _ov(name: str) -> np.ndarray:
                    if name not in ov.variables:
                        return np.full(n, np.nan, dtype=np.float64)
                    return np.ma.filled(np.ma.asarray(ov[name][:], dtype=np.float64), np.nan)

                sid = md["stationIdentification"][:] if "stationIdentification" in md.variables else np.arange(n)
                pts = {
                    "split_withheld": np.zeros(n, dtype=np.int8),
                    "epoch": np.asarray(md["dateTime"][:], dtype=np.float64),
                    "lat": lat,
                    "lon": np.asarray(md["longitude"][:], dtype=np.float64),
                    "T2m_k": _ov("airTemperature"),
                    "elev": np.asarray(md["stationElevation"][:], dtype=np.float64) if "stationElevation" in md.variables else np.full(n, np.nan),
                    "qv2m": mixing_ratio(_ov("specificHumidity")),
                    "u10": _ov("windEastward"),
                    "v10": _ov("windNorthward"),
                    "station": np.asarray([str(x) for x in np.asarray(sid).tolist()], dtype=object),
                }
        except (OSError, RuntimeError, KeyError, IndexError) as exc:       # cut short or empty: the radar goes on without it
            print(f"woof rda: {p} cannot be read ({type(exc).__name__}: {exc}); the analysis goes on without its stations", file=sys.stderr, flush=True)
            continue
        return pts, p
    return None, None


def _station_omb_oma(slots: Sequence[Any], bg_nc: Path, an_nc: Path) -> Optional[Dict[str, Any]]:
    """Station minus background and station minus analysis (T2m, q2m, u10, v10) over the reports of all the window's slots:
    count, mean and root mean square over each variable's valid reports, against the two files' surface fields at T0.

    All slots, because a report sits only in the slot nearest its time and airports report some minutes before the hour:
    the last slot alone held 0 to 3 of the public file's stations in four cycles of 20 Aug 2026.
    None without any report."""
    live = [s for s in slots if s is not None and s.n_obs > 0]
    if not live:
        return None
    cat = lambda name: np.concatenate([np.asarray(getattr(s, name).get()) for s in live])
    ci = cat("cell_idx").astype(np.int64)
    obs = {
        "T2m": (cat("t_obs"), cat("valid_t"), "t2m"),
        "q2m": (cat("qv_obs"), cat("valid_qv"), "q2"),
        "u10": (cat("u_obs"), cat("valid_uv"), "u10"),
        "v10": (cat("v_obs"), cat("valid_uv"), "v10"),
    }
    out: Dict[str, Any] = {}
    with nc.Dataset(str(bg_nc), "r") as fb, nc.Dataset(str(an_nc), "r") as fa:
        for k, (o, ok, var) in obs.items():
            if var not in fb.variables or var not in fa.variables:
                out[k] = None
                continue
            b = np.asarray(fb[var][0, :] if fb[var].ndim == 2 else fb[var][:], dtype=np.float64)[ci]
            a = np.asarray(fa[var][0, :] if fa[var].ndim == 2 else fa[var][:], dtype=np.float64)[ci]
            m = (np.asarray(ok) > 0) & np.isfinite(b) & np.isfinite(a)
            o64 = np.asarray(o, dtype=np.float64)
            if not np.any(m):
                out[k] = {"n": 0}
                continue
            omb, oma = o64[m] - b[m], o64[m] - a[m]
            out[k] = {
                "n": int(m.sum()),
                "omb_mean": float(omb.mean()), "omb_rms": float(np.sqrt(np.mean(omb * omb))),
                "oma_mean": float(oma.mean()), "oma_rms": float(np.sqrt(np.mean(oma * oma))),
            }
    return out



#: the station quantities, by the DenseSurfaceObs suffix and the history variable that holds the forecast's own value
_STATION_FORECAST_FIELDS = (("t", "t2m"), ("qv", "q2"), ("u", "u10"), ("v", "v10"))


def attach_forecast_station_values(
    sfc_slots: Sequence[Any], h_beg: Path, h_end: Path, slot_mins: Sequence[float], win_min: float,
) -> Dict[str, Any]:
    """(1.2.11) Give each station slot the forecast's own t2m, q2, u10 and v10 at its stations.

    The analysis file's 2 m and 10 m fields are the forecast's own fields plus the inner model's Monin-Obukhov
    increment (InnerPhysicsCompiledHrrrv5Model.write_surface_soil_to_nc), but the station term compared each station
    with the inner model's Monin-Obukhov value alone: the solvers add (forecast - inner background) per station only
    from these values (all7_obs_operators_gpu.anchor_station_values), and nothing filled them.  Where the inner value
    sat above the forecast's own, the stations read colder than it, the solver cooled the skin and the top soil, and
    the file's 2 m temperature went colder than both the forecast and the stations.  The values come from the
    window's two history files, in time between them.
    THE BREAKAGE THIS PREVENTS: an analysis that fits the stations inside the solver and fits them worse than the
    background in the file it writes (21 Dec 2026 04Z, a stable night: mean T2m O-B +0.38 K, O-A +1.18 K)."""
    import cupy as cp

    info: Dict[str, Any] = {"forecast_values_at_stations": False, "files": [str(h_beg), str(h_end)]}
    fields: Dict[str, Dict[str, np.ndarray]] = {}
    for role, path in (("beg", Path(h_beg)), ("end", Path(h_end))):
        with nc.Dataset(str(path), "r") as ds:
            missing = [var for _, var in _STATION_FORECAST_FIELDS if var not in ds.variables]
            if missing:
                # a window started from the init file has no 2 m fields: the term compares with the inner value
                info["reason"] = f"{path.name} has no {', '.join(missing)}"
                return info
            fields[role] = {var: np.asarray(ds[var][0, :] if ds[var].ndim == 2 else ds[var][:], dtype=np.float64)
                            for _, var in _STATION_FORECAST_FIELDS}
    span = max(1.0e-6, float(win_min))
    for slot, minute in zip(sfc_slots, slot_mins):
        if slot is None or int(slot.n_obs) == 0:
            continue
        w = min(1.0, max(0.0, float(minute) / span))
        ci = np.asarray(slot.cell_idx.get(), dtype=np.int64)
        for key, var in _STATION_FORECAST_FIELDS:
            val = (1.0 - w) * fields["beg"][var][ci] + w * fields["end"][var][ci]
            setattr(slot, f"bg_{key}_outer", cp.asarray(val.astype(np.float32)))
    info["forecast_values_at_stations"] = True
    return info


def station_notes(aux: Dict[str, Any]) -> List[str]:
    """What a cycle's result says when its analysis used no surface station; nothing when it used some."""
    info = aux.get("sfc_info") or {}
    if int(info.get("stations_used") or 0) > 0:
        return []
    others = [name for name, there in (
        ("radar wind profiles", int(aux.get("vad_levels") or 0) > 0),
        ("aircraft profiles", int((aux.get("aircraft_profiles") or {}).get("levels") or 0) > 0),
        ("lightning", any(s is not None for s in aux.get("glm_slots") or [])),
    ) if there]
    rows = int(info.get("rows_in_files") or 0)
    why = f"None of the {rows} station reports could be used" if rows else "No station reports were available"
    used = f"radar and {' and '.join(others)}, and no surface stations" if others else "radar only"
    return [f"{why}: the analysis used {used}."]


def forecast_minus_inner_at_stations(slots: Sequence[Any]) -> Optional[Dict[str, float]]:
    """The solver's (forecast - inner background) at the valid reports of all slots, mean and rms per quantity."""
    live = [s for s in slots if s is not None and s.n_obs > 0 and getattr(s, "bias_t", None) is not None]
    if not live:
        return None
    cat = lambda name: np.concatenate([np.asarray(getattr(s, name).get()) for s in live])
    out: Dict[str, float] = {}
    for key, valid in (("t", "valid_t"), ("qv", "valid_qv"), ("u", "valid_uv"), ("v", "valid_uv")):
        b = cat(f"bias_{key}").astype(np.float64)[cat(valid) > 0]
        if b.size:
            out[f"{key}_mean"] = float(b.mean())
            out[f"{key}_rms"] = float(np.sqrt(np.mean(b * b)))
    return out

def _load_glm_grids(paths: Sequence[Path]) -> List[Dict[str, np.ndarray]]:
    """Every lightning file of a cycle, in either layout the fetchers write.

    gridded: ``bin_start_epoch[bin], lat_centers[y], lon_centers[x], fed_5min_10km[bin, y, x]``;
    sparse (one row per lit 10 km cell and 5-min bin, ``epoch`` = the bin's end): ``lat, lon, epoch, fed_5min_10km``.
    THE BREAKAGE THIS PREVENTS: the GLM fetcher's own sparse files raised KeyError (bin_start_epoch) in the cycle.
    """
    grids = []
    for p in paths:
        with np.load(p, allow_pickle=True) as d:
            files = set(d.files)
            if set(GLM_GRID_KEYS) <= files and np.asarray(d["fed_5min_10km"]).ndim == 3:
                grids.append({k: np.asarray(d[k]) for k in GLM_GRID_KEYS})
            elif set(GLM_POINT_KEYS) <= files and np.asarray(d["fed_5min_10km"]).ndim == 1:
                grids.append({k: np.asarray(d[k]) for k in GLM_POINT_KEYS})
            else:
                raise MissingDataError(
                    f"lightning file {p} is in neither layout: gridded {list(GLM_GRID_KEYS)} with "
                    f"fed_5min_10km[bin, y, x], or sparse {list(GLM_POINT_KEYS)} with one row per lit cell and bin"
                )
    return grids


def _glm_slot_points(grids: Sequence[Mapping[str, np.ndarray]], ep: float) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(lat, lon, flash density) of every lit cell in each file's 5-min bin nearest the slot (within 10 min)."""
    la_l, lo_l, fv_l = [], [], []
    for g in grids:
        if "bin_start_epoch" not in g:   # sparse rows: the bin of each row ends at its epoch
            ends = np.unique(g["epoch"].astype(np.float64))
            if ends.size == 0:
                continue
            bi = int(np.argmin(np.abs((ends - 150.0) - ep)))
            if abs((ends[bi] - 150.0) - ep) > 600.0:
                continue
            sel = (g["epoch"].astype(np.float64) == ends[bi]) & (g["fed_5min_10km"] > 0)
            if not np.any(sel):
                continue
            la_l.append(g["lat"][sel].astype(np.float64))
            lo_l.append(g["lon"][sel].astype(np.float64))
            fv_l.append(g["fed_5min_10km"][sel].astype(np.float32))
            continue
        starts = g["bin_start_epoch"].astype(np.float64)
        if starts.size == 0:
            continue
        bi = int(np.argmin(np.abs((starts + 150.0) - ep)))
        if abs((starts[bi] + 150.0) - ep) > 600.0:
            continue
        fed2d = g["fed_5min_10km"][bi]
        yy, xx = np.where(fed2d > 0)
        if len(yy) == 0:
            continue
        la_l.append(g["lat_centers"][yy].astype(np.float64))
        lo_l.append(g["lon_centers"][xx].astype(np.float64))
        fv_l.append(fed2d[yy, xx].astype(np.float32))
    if not la_l:
        return None
    return np.concatenate(la_l), np.concatenate(lo_l), np.concatenate(fv_l)


def _max_per_cell(ci: np.ndarray, fv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One value per mesh cell, the largest: the same storm seen by two lightning sources is not counted twice."""
    u, inv = np.unique(ci, return_inverse=True)
    mx = np.full(len(u), -np.inf, dtype=np.float64)
    np.maximum.at(mx, inv, fv.astype(np.float64))
    return u.astype(ci.dtype), mx.astype(np.float32)


def _file_day(name: str) -> Optional[dt.date]:
    """The day in a picture's file name: 20261209 or 2026-12-09, or with the day of the year, as NOAA counts it, 2026343 or
    s2026343, either with a clock after it or none; None when there is none."""
    m = re.search(r"(?<!\d)(20\d\d)(\d{3})(?:\d{4}|\d{6})?(?!\d)|(?<![a-z0-9])s(20\d\d)(\d{3})\d{7}(?!\d)", name)
    year, day = (m[1] or m[3], int(m[2] or m[4])) if m else ("", 0)
    if 1 <= day <= 366:
        return dt.date(int(year), 1, 1) + dt.timedelta(days=day - 1)
    m = re.search(r"(20\d\d)(-?)(0[1-9]|1[0-2])\2(0[1-9]|[12]\d|3[01])", name)
    try:
        return dt.date(int(m[1]), int(m[3]), int(m[4])) if m else None
    except ValueError:
        return None


def _goes_abi_closest(aux_obs_root: Optional[Path], t0_dt: dt.datetime) -> Optional[Tuple[Path, int]]:
    """(file, slot index) of the ABI slot closest to t0 over every ABI file, or None when none is within 20 min."""
    tgt_min = t0_dt.hour * 60 + t0_dt.minute
    best: Optional[Tuple[Path, int]] = None
    best_diff = 1e9
    for p in _find_all(aux_obs_root, ABI_PATTERNS):
        with np.load(p, allow_pickle=True) as d:
            slots = [str(s) for s in d["slots"]]
        # The slots carry the clock only; the day is in the file's name. A file of another day has the same clock times.
        day = _file_day(p.name)
        ahead = 0 if day is None else (t0_dt.date() - day).days
        last, passed_midnight = -1, False
        for i, sl in enumerate(slots):
            try:
                hh, mm = sl.replace("Z", "").split(":")
                raw_diff = abs((int(hh) * 60 + int(mm)) - tgt_min)
                diff = min(raw_diff, 1440 - raw_diff)
            except Exception:
                continue
            now = int(hh) * 60 + int(mm)
            passed_midnight, last = passed_midnight or now < last, now
            if abs(ahead) > 1 or (ahead == 1 and not passed_midnight and raw_diff < 720) or (ahead == -1 and raw_diff < 720):
                continue
            if diff < best_diff:
                best_diff, best = diff, (p, i)
    if best is None or best_diff > 20:
        return None
    return best


def nearest_slot(epoch: np.ndarray, slot_eps: Sequence[float], reach_s: float) -> np.ndarray:
    """The slot nearest each report's own time, or -1 where that is more than ``reach_s`` away, the time is missing or the
    report is later than the analysis (the last slot).

    The breakage the last one prevents: two analyses of one hour in one --out-dir share their station file, and the one for
    18:15 used 305 reports from after 18:15 among its 610 (Iowa, 21 May 2024)."""
    epoch, slot_eps = np.asarray(epoch, dtype=np.float64), np.asarray(slot_eps, dtype=np.float64)
    away = np.abs(epoch[:, None] - slot_eps[None, :])
    k = np.argmin(away, axis=1)
    return np.where((away[np.arange(len(k)), k] <= reach_s) & (epoch <= slot_eps.max()), k, -1)


def share_between_reports(stations: Sequence[Sequence[Any]], valid: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Weights that make all reports of one station in the window count as one, for one quantity.

    ``stations`` and ``valid`` hold one entry per slot: the reports' station names and 1 where the quantity can be used.
    Each of a station's n usable reports gets 1/n, which is its error raised by the root of n: a sensor and its site are
    as wrong at 17:05 as at 17:00, so n reports know no more than one.
    """
    keys = np.array([station_key(x) for names in stations for x in names], dtype=str)
    ok = np.concatenate([np.asarray(v) for v in valid]) > 0 if len(valid) else np.zeros(0, dtype=bool)
    _, back = np.unique(keys, return_inverse=True)
    n = np.bincount(back[ok], minlength=int(back.max()) + 1 if back.size else 1)
    w = np.where(ok, 1.0 / np.maximum(1, n[back]), 0.0).astype(np.float32) if back.size else np.zeros(0, dtype=np.float32)
    return np.split(w, np.cumsum([len(v) for v in valid])[:-1]) if len(valid) else []


#: A level of a radar's own wind profile farther than this from the first guess is left out. Echoes that stand still (the ground seen
#: beside the beam, -8 to -18 dBZ, within 30 km) make a level of no wind with the smallest stated error of all. 326 levels of 22 volumes:
#: the 9 false ones (24 to 59 m/s off an hourly forecast) go, none of the 293 right ones. At 15 m/s 13 right ones went too: over the storm
#: at London, Kentucky, 17 May 2025, the first guess was 19 m/s too strong at 9 km and the profile was right.
PROFILE_CHECK_MS = 20.0


def _load_optional_aux_obs(
    aux_obs_root: Optional[Path],
    geom: Any,
    tree_deg: Any,
    t_beg_ep: float,
    t0_dt: dt.datetime,
    slot_eps: Sequence[float],
    o_cfg: Mapping[str, Any],
    w_vad_s1: float,
    w_vad_s2: float,
    station_dirs: Sequence[Path] = (),
    start_nc: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load optional VAD, dense surface (strictly split_withheld==0), and GOES GLM slots (zero MRMS/RAOB/ACARS).

    Surface stations come from surface_dense_*.npz in the aux folder; with none there, from the training file
    `woof rda build-obs` wrote in the first of station_dirs that has one (the held-out file is never read)."""
    import cupy as cp
    from woof_rda.engines.fast.multi_radar_obs_gpu import build_obs_interp3d, station_cells, station_on_model_ground
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import (
        DenseSurfaceObs,
        GoesGlmSlotObs,
        UpperAir3DObs,
    )

    t0_ep = t0_dt.timestamp()
    center_lat = float(np.mean(geom.lat_deg))
    cos_ref = max(0.2, math.cos(math.radians(center_lat)))

    # 1. VAD wind profiles (qc_flag == vad_qc_flag_good)
    # Each profile goes to the slot nearest its own time. At the window's end alone, a profile 15 minutes old was compared
    # with a wind that had changed by 0.8 to 1.8 m/s rms (3.7 in rain, 19 Dec 2026 19Z).
    mids = [0.5 * (a + b) for a, b in zip(slot_eps[:-1], slot_eps[1:])]
    spans = list(zip([-math.inf] + mids, mids + [math.inf]))
    vad_s1: List[Any] = [None] * len(spans)
    vad_s2: List[Any] = [None] * len(spans)
    n_vad = 0
    d = _merge_point_files(_find_all(aux_obs_root, VAD_PATTERNS), VAD_KEYS)
    if d is not None:
        ep = d["epoch"].astype(np.float64)
        qc = d["qc_flag"].astype(np.int32)
        qc_good = int(o_cfg.get("vad_qc_flag_good", 0))
        m = (qc == qc_good) & (ep >= t_beg_ep - 900.0) & (ep <= t0_ep + 120.0) & np.isfinite(d["u"]) & np.isfinite(d["v"])
        guess = None
        if start_nc is not None and m.any():
            from woof_rda.engines.fast.multi_radar_obs_gpu import first_guess_wind
            guess = first_guess_wind(start_nc, geom, tree_deg, *(d[k][m].astype(np.float64) for k in ("lat", "lon", "z_msl")))
        if guess is not None:
            far = np.hypot(d["u"][m] - guess[0], d["v"][m] - guess[1]) > PROFILE_CHECK_MS
            if far.any():
                print(f"radar wind profiles: {int(far.sum())} of {far.size} levels are over {PROFILE_CHECK_MS:.0f} m/s from the first guess and are left out", flush=True)
                m[np.flatnonzero(m)[far]] = False
        for i, (lo, hi) in enumerate(spans):
            mi = m & (ep >= lo) & (ep < hi)
            if not np.any(mi):
                continue
            ip_v, val_v = build_obs_interp3d(
                geom, tree_deg, d["lat"][mi].astype(np.float64), d["lon"][mi].astype(np.float64), d["z_msl"][mi].astype(np.float64)
            )
            if ip_v.nObs == 0:
                continue
            n = int(ip_v.nObs)
            n_vad += n
            sig_uv = np.maximum(1.1, np.hypot(d["se_u"][mi][val_v], d["se_v"][mi][val_v])).astype(np.float32)
            u_o, v_o = d["u"][mi][val_v].astype(np.float32), d["v"][mi][val_v].astype(np.float32)
            for slots, w_v in ((vad_s1, w_vad_s1), (vad_s2, w_vad_s2)):
                slots[i] = UpperAir3DObs(
                    interp=ip_v,
                    u_obs=cp.asarray(u_o),
                    v_obs=cp.asarray(v_o),
                    t_obs=cp.full(n, 280.0, dtype=cp.float32),
                    qv_obs=cp.full(n, 0.005, dtype=cp.float32),
                    inv_sig_uv=cp.asarray((1.0 / sig_uv).astype(np.float32)),
                    inv_sig_t=cp.ones(n, dtype=cp.float32),
                    inv_sig_qv=cp.ones(n, dtype=cp.float32),
                    w_uv=cp.full(n, w_v, dtype=cp.float32),
                    w_t=cp.zeros(n, dtype=cp.float32),
                    w_qv=cp.zeros(n, dtype=cp.float32),
                    counts={"vad": n, "raob": 0, "acars": 0, "mapped_in_domain": n},
                )

    # 1b. Aircraft ascent/descent profiles: the acars_*.npz an aux folder holds (only when a user put one there:
    # `woof rda sharp-acars` writes one), each level within the analysis window; recipe key aircraft_profiles: false
    # leaves them out
    ac_up: List[Any] = [None] * len(spans)
    ac_info: Dict[str, Any] = {"enabled": bool(o_cfg.get("aircraft_profiles", True)), "levels": 0, "files": []}
    ac_files = whole(sorted(Path(aux_obs_root).glob("acars_*.npz"))) if (
        ac_info["enabled"] and aux_obs_root is not None and Path(aux_obs_root).is_dir()) else []
    if ac_files:
        from woof_rda.engines.fourdvar.all7_obs_operators_gpu import load_upper_air_3d_obs, start_log_pressure

        logp = start_log_pressure(start_nc) if start_nc is not None else None      # an aircraft's height is a pressure height
        ac_up = [load_upper_air_3d_obs(
            Path(aux_obs_root), geom, tree_deg, t_beg_ep, t0_ep, logp_model_cnz=logp, include_raob=False,
            include_acars=True, include_vad=False, w_acars=float(o_cfg.get("w_aircraft_profiles", 1.0)), acars_between=span,
        ) for span in spans]
        ac_info["files"] = [str(ac_files[0])]
        ac_info["levels"] = sum(int(a.interp.nObs) for a in ac_up if a is not None)
    vad_on = bool(o_cfg.get("vad_wind_profiles", True))
    upper_s1 = [_merge_upper_air(v if vad_on else None, a, geom) for v, a in zip(vad_s1, ac_up)]
    upper_s2 = [_merge_upper_air(v if vad_on else None, a, geom) for v, a in zip(vad_s2, ac_up)]

    # 2. Dense surface training stations (strictly split_withheld == 0)
    from woof_rda.engines.fourdvar.station_networks import network_name

    sfc_slots: List[Optional[DenseSurfaceObs]] = []
    sfc_files = _find_all(aux_obs_root, SURFACE_DENSE_PATTERNS)
    sfc_d = _merge_point_files(sfc_files, SURFACE_DENSE_KEYS, optional={"source_net": "", "elev_m": float("nan")})
    if sfc_d is not None:
        sfc_d["elev"] = sfc_d.pop("elev_m")      # these files too: a station far above or below the model's ground is left out
    sfc_source = [str(p) for p in sfc_files]
    if sfc_d is None:
        sfc_d, p_bo = _buildobs_surface_points(list(station_dirs), t0_dt)
        sfc_source = [str(p_bo)] if p_bo is not None else []
    sfc_used: set = set()
    sfc_off_ground: set = set()   # more than 100 m from the model's ground: not used
    # Each report enters the cost once, in the slot nearest its own time and at most half_sfc from it, and all reports of
    # one station share the weight of one (share_between_reports).  THE BREAKAGE THIS PREVENTS: until 1.2.11 every slot
    # took every report within half_sfc of it, each time with its full weight.  A station of the public build-obs file
    # then counted 5.7 times, and on 20 Aug 2026 18Z a station of the other networks 14 times and an airport 8 times: its
    # error stood in the cost at about a quarter of what the recipe asks for (1 / sqrt(14)).
    half_sfc = float(o_cfg.get("dense_sfc_half_win_sec", 1200.0))
    sfc_at = nearest_slot(sfc_d["epoch"], slot_eps, half_sfc) if sfc_d is not None else None
    sfc_names: List[Any] = []
    sfc_valid: Dict[str, List[np.ndarray]] = {"valid_t": [], "valid_qv": [], "valid_uv": []}
    bdy = geom.bdyWeight.get()
    for i_slot in range(len(slot_eps)):
        if sfc_d is None:
            sfc_slots.append(None)
            continue
        m = (sfc_d["split_withheld"] == 0) & (sfc_at == i_slot)
        if not np.any(m):
            sfc_slots.append(None)
            continue
        dists, idx = station_cells(geom, tree_deg, sfc_d["lat"][m], sfc_d["lon"][m], cos_ref, sfc_d["source_net"][m] if "source_net" in sfc_d else None)
        ok = (dists < 0.08) & (bdy[idx] > 0.15)
        if "elev" in sfc_d:
            level = station_on_model_ground(sfc_d["elev"][m], geom, idx)
            sfc_off_ground.update(str(x) for x in np.asarray(sfc_d["station"][m][ok & ~level]).tolist())
            ok &= level
        if not np.any(ok):
            sfc_slots.append(None)
            continue
        ci = idx[ok].astype(np.int32)
        tv = sfc_d["T2m_k"][m][ok].astype(np.float64)
        qv = sfc_d["qv2m"][m][ok].astype(np.float64)
        uv = sfc_d["u10"][m][ok].astype(np.float64)
        vv = sfc_d["v10"][m][ok].astype(np.float64)
        vt = (np.isfinite(tv) & (tv > 230.0) & (tv < 325.0)).astype(np.float32)
        vq = (np.isfinite(qv) & (qv > 1e-5) & (qv < 0.035)).astype(np.float32)
        vuv = (np.isfinite(uv) & np.isfinite(vv) & (np.abs(uv) < 40.0) & (np.abs(vv) < 40.0)).astype(np.float32)
        sfc_slots.append(
            DenseSurfaceObs(
                cell_idx=cp.asarray(ci),
                t_obs=cp.asarray(np.where(vt > 0, tv, 290.0).astype(np.float32)),
                qv_obs=cp.asarray(np.where(vq > 0, qv, 0.01).astype(np.float32)),
                u_obs=cp.asarray(np.where(vuv > 0, uv, 0.0).astype(np.float32)),
                v_obs=cp.asarray(np.where(vuv > 0, vv, 0.0).astype(np.float32)),
                valid_t=cp.asarray(vt),
                valid_qv=cp.asarray(vq),
                valid_uv=cp.asarray(vuv),
                n_obs=int(len(ci)),
                n_train_stations=int(len(np.unique(sfc_d["station"][m][ok]))),
                station=np.asarray(sfc_d["station"][m][ok]).astype(str),
                network=np.array([network_name(x) for x in (sfc_d["source_net"][m][ok] if "source_net" in sfc_d else [""] * len(ci))], dtype=str),
            )
        )
        sfc_used.update(str(x) for x in np.asarray(sfc_d["station"][m][ok]).tolist())
        sfc_names.append(np.asarray(sfc_d["station"][m][ok]).tolist())
        for name, v in (("valid_t", vt), ("valid_qv", vq), ("valid_uv", vuv)):
            sfc_valid[name].append(v)
    for name, valid in sfc_valid.items():
        for slot, w in zip([s for s in sfc_slots if s is not None], share_between_reports(sfc_names, valid)):
            setattr(slot, name, cp.asarray(w))

    # 3. GOES GLM lightning slots
    glm_slots: List[Optional[GoesGlmSlotObs]] = []
    glm_grids = _load_glm_grids(_find_all(aux_obs_root, GLM_PATTERNS))
    if glm_grids:
        from woof_rda.engines.fast.multi_radar_obs_gpu import start_air
        from woof_rda.engines.fourdvar.all7_obs_operators_gpu import mixed_phase_weights

        air_t = start_air(start_nc)[0]
    for ep in slot_eps:
        pts = _glm_slot_points(glm_grids, ep)
        if pts is None:
            glm_slots.append(None)
            continue
        la, lo, fv = pts
        dists, idx = tree_deg.query(np.column_stack([la, lo * cos_ref]), k=1)
        ok = (dists < 0.08) & (bdy[idx] > 0.15)
        if not np.any(ok):
            glm_slots.append(None)
            continue
        ci, fv_ok = idx[ok].astype(np.int32), fv[ok]
        if len(glm_grids) > 1:
            ci, fv_ok = _max_per_cell(ci, fv_ok)
        glm_slots.append(GoesGlmSlotObs(cell_idx=cp.asarray(ci), fed=cp.asarray(fv_ok), n_obs=int(len(ci)),
                                        level_w=cp.asarray(mixed_phase_weights(air_t[ci].T))))

    sfc_info = {
        "source_files": sfc_source,
        "rows_in_files": int(len(sfc_d["lat"])) if sfc_d is not None else 0,
        "stations_used": int(len(sfc_used)),
        "stations_off_the_model_ground": int(len(sfc_off_ground)),
        "stations_per_slot": [int(s.n_train_stations) if s is not None else 0 for s in sfc_slots],
        "obs_per_slot": [int(s.n_obs) if s is not None else 0 for s in sfc_slots],
        "station_weights": {k: round(float(sum(float(np.sum(w)) for w in share_between_reports(sfc_names, v))), 3)
                            for k, v in sfc_valid.items()},        # one for each station that gave the quantity
    }
    return {"vad_s1": vad_s1, "vad_s2": vad_s2, "vad_levels": n_vad, "upper_s1": upper_s1, "upper_s2": upper_s2, "sfc_slots": sfc_slots,
            "glm_slots": glm_slots, "center_lat": center_lat, "sfc_info": sfc_info, "aircraft_profiles": ac_info}


def _merge_upper_air(a: Any, b: Any, geom: Any) -> Any:
    """One UpperAir3DObs of two (VAD winds and aircraft profiles); either may be None."""
    if a is None or b is None:
        return a if b is None else b
    import cupy as cp
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import UpperAir3DObs, _concat_interp3d

    cat = lambda name: cp.concatenate([getattr(a, name), getattr(b, name)])
    counts = {k: int(a.counts.get(k, 0)) + int(b.counts.get(k, 0)) for k in set(a.counts) | set(b.counts)}
    return UpperAir3DObs(
        interp=_concat_interp3d([a.interp, b.interp], geom.nVert),
        u_obs=cat("u_obs"), v_obs=cat("v_obs"), t_obs=cat("t_obs"), qv_obs=cat("qv_obs"),
        inv_sig_uv=cat("inv_sig_uv"), inv_sig_t=cat("inv_sig_t"), inv_sig_qv=cat("inv_sig_qv"),
        w_uv=cat("w_uv"), w_t=cat("w_t"), w_qv=cat("w_qv"), counts=counts,
    )


def _load_goes_abi_closest(
    aux_obs_root: Optional[Path],
    geom: Any,
    tree_deg: Any,
    t0_dt: dt.datetime,
    center_lat: float,
    bg_temp_nzc: Any,
    bg_qv_nzc: Any,
    bg_p_nzc: Any,
    stride: int = 5,
) -> Any:
    import cupy as cp
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import GoesAbiClearWvObs, calibrate_abi, goes_longitude, wv_path

    hit = _goes_abi_closest(aux_obs_root, t0_dt)
    if hit is None:
        return None
    p, best_i = hit
    d = np.load(p, allow_pickle=True)
    lat = d["lat"][::stride, ::stride].ravel().astype(np.float64)
    lon = d["lon"][::stride, ::stride].ravel().astype(np.float64)
    clr = (d["clear_sky_mask"][best_i, ::stride, ::stride].ravel() > 0) & (d["box_mask"][::stride, ::stride].ravel() > 0)
    c08 = d["tb_C08"][best_i, ::stride, ::stride].ravel().astype(np.float32)
    c09 = d["tb_C09"][best_i, ::stride, ::stride].ravel().astype(np.float32)
    c10 = d["tb_C10"][best_i, ::stride, ::stride].ravel().astype(np.float32)
    m = clr & np.isfinite(c08) & np.isfinite(c09) & np.isfinite(c10) & (c08 > 210.0) & (c10 > 220.0)
    if not np.any(m):
        return None
    cos_ref = max(0.2, math.cos(math.radians(center_lat)))
    dists, idx = tree_deg.query(np.column_stack([lat[m], lon[m] * cos_ref]), k=1)
    bdy = geom.bdyWeight.get()
    ok = (dists < 0.08) & (bdy[idx] > 0.15)
    if not np.any(ok):
        return None
    ci = cp.asarray(idx[ok].astype(np.int32))
    tb8 = cp.asarray(c08[m][ok])
    tb9 = cp.asarray(c09[m][ok])
    tb10 = cp.asarray(c10[m][ok])
    abi = GoesAbiClearWvObs(
        cell_idx=ci, tb_c08=tb8, tb_c09=tb9, tb_c10=tb10, n_obs=int(ci.size), bias_c08=0.0, bias_c09=0.0, bias_c10=0.0,
        path=cp.asarray(wv_path(geom, idx[ok], goes_longitude(p.name, float(np.mean(geom.lon_deg))))),
    )
    abi.bias_c08, abi.bias_c09, abi.bias_c10 = (calibrate_abi(abi, bg_temp_nzc, bg_qv_nzc, bg_p_nzc) / abi.n_obs).tolist()
    return abi


def run_phase_da(
    *,
    routing: Dict[str, Any],
    obs_win_dir: Path,
    aux_obs_root: Optional[Path],
    gpu_id: int,
    cfg: Dict[str, Any],
    run_dir: Path,
    warm_start: bool = False,
    max_vram_gib: Optional[float] = None,
) -> Dict[str, Any]:
    """Phase 1: run the 4D-Var analysis in its own GPU subprocess, which exits before the forecast starts."""
    from woof_rda.engines.fast.cycle_driver import FileAccessTracker
    _mrms_tracker = FileAccessTracker()
    _mrms_tracker.install_audit_hook()
    _mrms_tracker.set_phase("analysis")

    import cupy as cp
    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
    from woof_rda.engines.fast.multi_radar_obs_gpu import build_mpas_kdtree, load_nexrad_window_slots
    from woof_rda.engines.fourdvar.compiled_hrrrv5_model import GAMMA as _G, P0 as _P0, RCP as _RCP, RD as _RD
    from woof_rda.engines.fourdvar.inner_physics_control_and_obs import InnerPhysicsControlTransform
    from woof_rda.engines.fourdvar.analysis_writer import write_analysis, write_corrected_boundaries
    from woof_rda.engines.fourdvar.obs_and_b_gpu import ControlConfig, build_nexrad_cloud_rh_slot, lifting_level_agl
    from woof_rda.engines.fourdvar.obs_norm import compute_obs_count_norm_factors
    from woof_rda.engines.fourdvar.inner_loop_model import InnerLoopModel
    from woof_rda.engines.fourdvar.storm_rules import storm_rules
    from woof_rda.engines.fourdvar.lbfgs_solver import first_pass_control, run_preconditioned_lbfgs_window, start_vector

    t_da_wall0 = time.perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)

    m_cfg = cfg["model"]
    o_cfg = cfg["observations"]
    rules = storm_rules(o_cfg)
    g_cfg = cfg["guardrails"]
    s1_cfg = cfg["stage1_synoptic"]
    s2_cfg = cfg["stage2_storm"]

    step_plan = plan_window_steps(m_cfg, routing["init_nc"])
    dt_s = step_plan.steps[0]
    n_steps = int(round(float(m_cfg["window_minutes"]) * 60.0 / dt_s))
    n_sub = int(m_cfg["n_acoustic_sub_steps"])
    write_mode = str(m_cfg.get("write_mode", "incremental"))
    update_surface_diags = bool(m_cfg.get("update_surface_diagnostics", True))
    use_mo_surface = bool(o_cfg.get("dense_surface_monin_obukhov_coupled_tskin", True))

    t_beg_dt: dt.datetime = routing["t_beg_dt"]
    t0_dt: dt.datetime = routing["t0_dt"]
    t_beg_ep = t_beg_dt.timestamp()
    h_beg: Path = routing["bg_beg_nc"]
    h_end: Path = routing["bg_end_nc"]

    stage_times: Dict[str, float] = {}
    t_obs0 = time.perf_counter()
    geom = MpasGpuGeometry.from_mpas_nc(routing["init_nc"])
    tree_deg = build_mpas_kdtree(geom)

    win_min = int(round(float(m_cfg.get("window_minutes", 15))))
    slot_step = max(1, int(round(float(m_cfg.get("slot_interval_minutes", 5)))))
    slot_mins = list(range(0, win_min + 1, slot_step))
    if slot_mins[-1] != win_min:
        slot_mins.append(win_min)
    slot_steps = regional_slot_steps(slot_mins, dt_s, n_steps)
    slot_eps = [t_beg_ep + m * 60.0 for m in slot_mins]
    z_slots, vr_slots = load_nexrad_window_slots(
        obs_win_dir,
        geom,
        tree_deg,
        slot_eps,
        half_slot_sec=float(o_cfg["half_slot_sec"]),
        sigma_z_echo=float(o_cfg["sigma_z_echo"]),
        sigma_z_clear=float(o_cfg["sigma_z_clear"]),
        sigma_vr=float(o_cfg["sigma_vr"]),
        start_nc=routing["init_nc"],
        echo_weight_from_reports_read=rules.echo_weight_from_reports_read,
        radial_wind_over_beam=rules.radial_wind_over_beam_without_fall,
    )
    if not bool(o_cfg.get("nexrad_3d_z", True)):
        z_slots = [None] * len(slot_mins)
    if not bool(o_cfg.get("nexrad_3d_vr", True)):
        vr_slots = [None] * len(slot_mins)
    cloud_base = lifting_level_agl(routing["init_nc"]) if rules.moist_air_above_cloud_base_only else None
    rh_slots = [
        build_nexrad_cloud_rh_slot(z_slots[i], geom, z_thresh_dbz=25.0, cloud_base_agl=cloud_base) if (bool(o_cfg.get("nexrad_incloud_rh", True)) and z_slots[i] is not None) else None
        for i in range(len(slot_mins))
    ]
    use_obs_norm = bool(g_cfg.get("obs_count_normalization", True))
    norm_kw = dict(
        n_ref_echo=float(g_cfg.get("n_ref_z_echo", 1_400_000.0)),
        n_ref_clear=float(g_cfg.get("n_ref_z_clear", 40_000.0)),
        n_ref_vr=float(g_cfg.get("n_ref_vr", 1_400_000.0)),
        clamp_min=float(g_cfg["norm_clamp_min"]),
        clamp_max=float(g_cfg["norm_clamp_max"]),
    )
    norm_f = compute_obs_count_norm_factors(z_slots, vr_slots, **norm_kw) if use_obs_norm else None
    norm_s1 = compute_obs_count_norm_factors([], vr_slots, **norm_kw) if use_obs_norm else None
    aux = _load_optional_aux_obs(
        aux_obs_root,
        geom,
        tree_deg,
        t_beg_ep,
        t0_dt,
        slot_eps,
        o_cfg,
        float(s1_cfg["weights"]["w_vad"]),
        float(s2_cfg["weights"]["w_vad"]),
        station_dirs=[d for d in (aux_obs_root, Path(obs_win_dir), Path(obs_win_dir).parent) if d is not None],
        start_nc=routing["init_nc"],
    )
    refuse_without_reports(z_slots, vr_slots, aux, o_cfg, aux_obs_root, Path(obs_win_dir), t_beg_dt, t0_dt)
    aux["sfc_info"]["operator"] = attach_forecast_station_values(aux["sfc_slots"], h_beg, h_end, slot_mins, win_min)
    from woof_rda.engines.fourdvar.station_check import check_station_reports
    aux["sfc_info"]["check"] = check_station_reports(aux["sfc_slots"], geom)      # before the networks: a broken airport would shift them all
    from woof_rda.engines.fourdvar.station_networks import station_network_settings, treat_station_networks
    aux["sfc_info"]["networks"] = treat_station_networks(
        aux["sfc_slots"], geom, station_network_settings(o_cfg), t0_epoch=t0_dt.timestamp(),
        table_files=_find_all(aux_obs_root, ("station_offsets_*.csv",)))
    stage_times["obs_load_s"] = round(time.perf_counter() - t_obs0, 2)

    t_b0 = time.perf_counter()
    model = InnerLoopModel(
        routing["grid_nc"],
        routing["init_nc"],
        h_beg,
        dt=dt_s,
        n_acoustic_sub_steps=n_sub,
        use_tempo=bool(m_cfg["use_tempo"]),
        use_lagged_heating=bool(m_cfg["use_lagged_heating"]),
        hold_fct_bounds_ad=m_cfg.get("hold_fct_bounds_ad"),
        enable_pbl=bool(m_cfg["enable_pbl"]),
        enable_lsm=bool(m_cfg["enable_lsm"]),
        enable_rad=bool(m_cfg["enable_rad"]),
        smooth_switches=bool(m_cfg["smooth_switches"]),
        smooth_tempo_q_scale=float(m_cfg["smooth_tempo_q_scale"]),
        t0_utc_epoch=t_beg_ep,
        max_vram_gib=float(max_vram_gib) if max_vram_gib is not None else 88.0,
        bdy_target_ncs=[(0.0, h_beg), (float(m_cfg["window_minutes"]) * 60.0, h_end)],
        bg_end_nc=h_end,
        use_pinned_snaps=True,
    )
    from woof_rda.engines.fast.tempo_refl_gpu import graupel_closure_of_file, particle_kinds_of_files

    model.graupel_closure = graupel_closure_of_file(h_beg)
    model.storm_rules = rules
    model.echo_kinds = particle_kinds_of_files(h_beg, h_end)
    print("[obs] graupel in the reflectivity operator: %sthe forecast's middle one over 0.5 g/kg has intercept %.2g m^-4, density %.0f kg/m3, %.0f %% of it hail"
          % ("each cell its own, from both ends of the window; " if model.echo_kinds else "",
             model.graupel_closure.n0, model.graupel_closure.density, 100.0 * model.graupel_closure.hail), flush=True)
    from woof_rda.engines.fourdvar.obs_and_b_gpu import read_reports_as_the_operator_does

    echo_reports = read_reports_as_the_operator_does(z_slots, slot_mins, win_min, (h_beg, h_end), model.echo_kinds)
    if bool(o_cfg.get("leave_out_bright_band", False)):       # experimental, off by default
        from woof_rda.engines.fourdvar.obs_and_b_gpu import mark_bright_band

        echo_reports["bright_band"] = mark_bright_band(z_slots, slot_mins, win_min, (h_beg, h_end), geom)
    print("[obs] echo reports that agree with the forecast and are held to the operator's own reading of it: %d of %d, moved by %.1f dB on average"
          % (echo_reports["reports_moved"], echo_reports["reports_of_echo"], echo_reports["mean_move_db"]), flush=True)
    stage_times["model_build_s"] = round(time.perf_counter() - t_b0, 2)

    def _bg_thermo(bg_pad: Mapping[str, cp.ndarray]) -> Tuple[cp.ndarray, cp.ndarray, cp.ndarray]:
        nC = model.n_cells
        rho_zz = cp.maximum(np.float32(1e-4), bg_pad["rho"][:, :nC])
        rt = bg_pad["rho_theta"][:, :nC]
        qv = cp.clip(bg_pad["scalars"][0, :, :nC], np.float32(1e-7), np.float32(0.035))
        thm = rt / rho_zz
        th = thm / (np.float32(1.0) + np.float32(RVORD) * qv)
        rho_dry = rho_zz * model.zz_d
        p = np.float32(_P0) * cp.power(cp.maximum(np.float32(1e-6), np.float32(_RD) * rho_dry * thm / np.float32(_P0)), np.float32(_G))
        t_k = th * cp.power(cp.maximum(np.float32(100.0), p) / np.float32(_P0), np.float32(_RCP))
        return t_k, qv, p

    sum_s1: Optional[Dict[str, Any]] = None
    endpoint_bg: Optional[Dict[str, cp.ndarray]] = None
    du_syn_edge_np = dth_syn_np = dqv_syn_np = None

    # Stage 1: synoptic-scale 4D-Var (skipped in warm-start cycles unless enabled)
    from woof_rda.engines.fourdvar.true_spread import true_spread_pair

    parts1, parts2 = true_spread_pair(s1_cfg, s2_cfg)
    v_kept: Optional[List[np.ndarray]] = None
    run_s1 = bool(s1_cfg.get("enabled", True)) and (not warm_start)
    if run_s1:
        ts1 = time.perf_counter()
        cs1 = s1_cfg["ctrl_sigma"]
        cfg1 = ControlConfig(
            sigma_u=cs1["u"],
            sigma_v=cs1["v"],
            sigma_w=cs1["w"],
            sigma_th=cs1["th"],
            sigma_qv=cs1["qv"],
            sigma_sr=cs1["sr"],
            sigma_ss=cs1["ss"],
            sigma_sg=cs1["sg"],
            jb_weight=float(s1_cfg.get("jb_weight", 1.0)),
            true_spread=parts1 is not None,
        )
        xform1 = InnerPhysicsControlTransform(
            model,
            geom,
            cfg1,
            large_parts=parts1,
            sigma_tskin=0.0,
            soil_couple=0.0,
            w_syn_uv=float(s1_cfg["w_syn_uv"]),
            w_syn_tq=float(s1_cfg["w_syn_tq"]),
            sigma_syn_u=float(s1_cfg["sigma_syn_u"]),
            sigma_syn_th=float(s1_cfg["sigma_syn_th"]),
            sigma_syn_qv=float(s1_cfg["sigma_syn_qv"]),
        )
        xform1.block_scale_rel = tuple(float(x) for x in s1_cfg["block_scale_rel"])
        t0_g, qv0, p0_g = _bg_thermo(xform1.base.bg_pad)
        abi_obs = (
            _load_goes_abi_closest(
                aux_obs_root, geom, tree_deg, t0_dt, aux["center_lat"], t0_g, qv0, p0_g, stride=int(o_cfg["goes_abi_stride"])
            )
            if bool(o_cfg.get("goes_abi_clear_wv", True))
            else None
        )
        # a recipe may let the wide first stage hear the stations (weights.w_dense_sfc; 0 in the shipped ones)
        sfc_in_s1 = float(s1_cfg["weights"].get("w_dense_sfc", 0.0)) > 0.0
        obs_s1 = {
            slot_steps[i]: {
                "z": None,
                "vr": vr_slots[i],
                "rh": None,
                "glm": None,
                "sfc": aux["sfc_slots"][i] if sfc_in_s1 else None,
                "upper": aux["upper_s1"][i],
                "abi": abi_obs if m == win_min else None,
            }
            for i, m in enumerate(slot_mins)
        }
        w1 = s1_cfg["weights"]
        _, v_s1, sum_s1, endpoint_bg = run_preconditioned_lbfgs_window(
            model,
            xform1,
            obs_s1,
            n_steps,
            max_iters=int(s1_cfg["max_iters"]),
            lbfgs_m=int(s1_cfg["lbfgs_m"]),
            w_z=0.0,
            w_clear=0.0,
            w_vr=float(w1["w_vr"]),
            w_rh=0.0,
            w_upper_uv=float(w1["w_upper_uv"]),
            w_upper_tq=0.0,
            w_dense_sfc=float(w1.get("w_dense_sfc", 0.0)),
            **({"sigma_t2m": float(o_cfg["sigma_t2m"])} if sfc_in_s1 else {}),
            use_mo_surface=use_mo_surface,
            w_abi_wv=float(w1["w_abi_wv"]),
            w_glm=0.0,
            max_step_rms=float(s1_cfg["max_step_rms"]),
            init_step_scale=float(s1_cfg.get("init_step_scale", 0.07)),
            obs_norm=norm_s1,
            min_iters_required=int(g_cfg["min_iters_required"]),
            min_cost_drop_pct=float(g_cfg["min_cost_drop_pct"]),
            gradient_guard=g_cfg.get("gradient_guard"),
            tag=f"{routing['label_prefix']}_s1_syn",
        )
        atm1 = xform1.atm_xform
        vs_syn = [v_s1[atm1.n_base + j * atm1.syn_field_size : atm1.n_base + (j + 1) * atm1.syn_field_size] for j in range(4)]
        du_syn_g = atm1.large_increment(vs_syn[0], 0)
        dv_syn_g = atm1.large_increment(vs_syn[1], 1)
        dth_syn_g = atm1.large_increment(vs_syn[2], 2)
        dqv_syn_g = atm1.large_increment(vs_syn[3], 3)
        if atm1.large is not None:
            dqv_syn_g = dqv_syn_g * atm1.base.qv_shape   # the boundary files get the vapour change the analysis gets
        dth_syn_np = cp.asnumpy(dth_syn_g)
        dqv_syn_np = cp.asnumpy(dqv_syn_g)
        du_syn_edge_np = cp.asnumpy(
            model.cell_uv_to_edge(cp.ascontiguousarray(du_syn_g), cp.ascontiguousarray(dv_syn_g))[:, : model.n_edges]
        )
        # the second pass goes on from here with the forecast still as its background (first_pass_control)
        v_kept = first_pass_control(v_s1, xform1, s1_cfg, s2_cfg)
        if v_kept is None:
            x0_syn_pad, _ = xform1.forward(v_s1)
            nC, nE = model.n_cells, model.n_edges
            model.state0_host["rho"] = cp.asnumpy(x0_syn_pad["rho"][:, :nC]).astype(np.float32)
            model.state0_host["rho_theta"] = cp.asnumpy(x0_syn_pad["rho_theta"][:, :nC]).astype(np.float32)
            model.state0_host["rho_u"] = cp.asnumpy(x0_syn_pad["rho_u"][:, :nE]).astype(np.float32)
            model.state0_host["rho_w"] = cp.asnumpy(x0_syn_pad["rho_w"][:, :nC]).astype(np.float32)
            model.state0_host["scalars"] = cp.asnumpy(x0_syn_pad["scalars"][:, :, :nC]).astype(np.float32)
            model.tskin0_d = x0_syn_pad["tskin"].copy()
            model.tsoil0_d = x0_syn_pad["tsoil"].copy()
            del x0_syn_pad
        del xform1, v_s1
        stage_times["stage1_synoptic_s"] = round(time.perf_counter() - ts1, 2)
    else:
        abi_obs = None
        stage_times["stage1_synoptic_s"] = 0.0

    # Stage 2: storm-scale 4D-Var
    ts2 = time.perf_counter()
    cs2 = s2_cfg["ctrl_sigma"]
    cfg2 = ControlConfig(
        sigma_u=cs2["u"],
        sigma_v=cs2["v"],
        sigma_w=cs2["w"],
        sigma_th=cs2["th"],
        sigma_qv=cs2["qv"],
        sigma_sr=cs2["sr"],
        sigma_ss=cs2["ss"],
        sigma_sg=cs2["sg"],
        jb_weight=float(s2_cfg.get("jb_weight", 1.0)),
        true_spread=parts2 is not None,
    )
    xform2 = InnerPhysicsControlTransform(
        model,
        geom,
        cfg2,
        large_parts=parts2,
        sigma_tskin=float(s2_cfg["sigma_tskin"]) if use_mo_surface else 0.0,
        soil_couple=float(s2_cfg["soil_couple"]) if use_mo_surface else 0.0,
        sfc_grid_km=float(s2_cfg["sfc_grid_km"]),
        sfc_corr_km=float(s2_cfg["sfc_corr_km"]),
        w_syn_uv=float(s2_cfg["w_syn_uv"]),
        w_syn_tq=float(s2_cfg["w_syn_tq"]),
        sigma_syn_u=float(s2_cfg["sigma_syn_u"]),
        sigma_syn_th=float(s2_cfg["sigma_syn_th"]),
        sigma_syn_qv=float(s2_cfg["sigma_syn_qv"]),
    )
    bs2 = [float(x) for x in s2_cfg["block_scale_rel"]]
    if not use_mo_surface and len(bs2) >= 13:
        bs2[12] = 0.0
    xform2.block_scale_rel = tuple(bs2)
    if abi_obs is None and bool(o_cfg.get("goes_abi_clear_wv", True)):
        t0_g, qv0, p0_g = _bg_thermo(xform2.base.bg_pad)
        abi_obs = _load_goes_abi_closest(
            aux_obs_root, geom, tree_deg, t0_dt, aux["center_lat"], t0_g, qv0, p0_g, stride=int(o_cfg["goes_abi_stride"])
        )

    obs_s2 = {
        slot_steps[i]: {
            "z": z_slots[i],
            "vr": vr_slots[i],
            "rh": rh_slots[i],
            "glm": aux["glm_slots"][i] if bool(o_cfg.get("goes_glm_lightning", True)) else None,
            "sfc": aux["sfc_slots"][i],
            "upper": aux["upper_s2"][i],
            "abi": abi_obs if m == win_min else None,
        }
        for i, m in enumerate(slot_mins)
    }
    w2 = s2_cfg["weights"]
    endpoint_opt, v_s2, sum_s2, ep_bg_s2 = run_preconditioned_lbfgs_window(
        model,
        xform2,
        obs_s2,
        n_steps,
        max_iters=int(s2_cfg["max_iters"]),
        lbfgs_m=int(s2_cfg["lbfgs_m"]),
        w_z=float(w2["w_z"]),
        w_clear=float(w2["w_clear"]),
        w_vr=float(w2["w_vr"]),
        w_rh=float(w2["w_rh"]),
        w_upper_uv=float(w2["w_upper_uv"]),
        w_upper_tq=0.0,
        w_dense_sfc=float(w2["w_dense_sfc"]),
        sigma_t2m=float(o_cfg["sigma_t2m"]),
        use_mo_surface=use_mo_surface,
        w_abi_wv=float(w2["w_abi_wv"]),
        w_glm=float(w2["w_glm"]),
        pos_z_mult=float(w2["pos_z_mult"]),
        neg_z_mult=float(w2["neg_z_mult"]),
        max_step_rms=float(s2_cfg["max_step_rms"]),
        init_step_scale=float(s2_cfg.get("init_step_scale", 0.07)),
        obs_norm=norm_f,
        max_clear_to_z_ratio=float(g_cfg["max_clear_to_z_ratio"]),
        min_iters_required=int(g_cfg["min_iters_required"]),
        min_cost_drop_pct=float(g_cfg["min_cost_drop_pct"]),
        gradient_guard=g_cfg.get("gradient_guard"),
        relinearize_at_iter=int(s2_cfg.get("relinearize_at_iter", 0)),
        v_start=start_vector(v_kept, xform2),
        tag=f"{routing['label_prefix']}_s2_storm",
    )
    if endpoint_bg is None:
        endpoint_bg = ep_bg_s2

    # Write analysis NetCDF with +0m u10/v10/t2m/q2 diagnostic update fix.
    t_wr0 = time.perf_counter()
    out_an = run_dir / f"an_{t0_dt.strftime('%H%M')}.nc"
    wb_stats = write_analysis(
        model,
        endpoint_opt,
        endpoint_bg,
        init_nc=routing["init_nc"],
        bg_end_nc=h_end,
        out_nc=out_an,
        stamp=t0_dt.strftime("%Y-%m-%d_%H:%M:%S"),
        write_mode=write_mode,
        use_mo_surface=use_mo_surface,
        update_surface_diags=update_surface_diags,
    )
    stage_times["write_analysis_s"] = round(time.perf_counter() - t_wr0, 2)
    surface_stations = dict(aux["sfc_info"])
    aircraft_profiles = dict(aux.get("aircraft_profiles", {}))
    surface_stations["t0_against_background_and_analysis"] = _station_omb_oma(aux["sfc_slots"], Path(h_end), out_an)
    surface_stations["operator"]["t0_forecast_minus_inner"] = forecast_minus_inner_at_stations(aux["sfc_slots"])
    notes = station_notes(aux)
    for line in notes:
        print(f"[4dvar] note: {line}", flush=True)

    diff_phys = list(model.inner_window_differentiated_physics)
    omit_phys = list(model.inner_window_omitted_physics)
    ptx_verif = dict(model.ptx_verification)
    model_metrics = dict(model.metrics)
    model.close()
    roughness_from = model.roughness_from          # the receipt is written after the model is gone
    del model, xform2, endpoint_opt, endpoint_bg, v_s2
    cp.get_default_memory_pool().free_all_blocks()
    stage_times["stage2_storm_s"] = round(time.perf_counter() - ts2, 2)

    # Synoptic-debiased LBC copy (when Stage 1 ran)
    fc_lbc_dir = routing["lbc_dir"]
    if du_syn_edge_np is not None and bool(s1_cfg.get("debiased_lbc", True)):
        fc_lbc_dir = write_corrected_boundaries(
            routing["lbc_dir"], run_dir / "lbc_debiased", du_syn_edge_np, dth_syn_np, dqv_syn_np, s1_cfg
        )

    da_out = {
        "background": routing["background"],
        "lbc_source": routing["lbc_source"],
        "gpu_id": int(gpu_id),
        "warm_start": bool(warm_start),
        "dt_s": dt_s,
        "mesh_dt_limit_s": round(step_plan.limit_s, 3),
        "n_steps": n_steps,
        "n_acoustic_sub_steps": n_sub,
        "smooth_switches": bool(m_cfg["smooth_switches"]),
        "write_mode": write_mode,
        "update_surface_diagnostics": update_surface_diags,
        "inner_window_differentiated_physics": diff_phys,
        "inner_window_omitted_physics": omit_phys,
        "inner_vs_forecast_physics_note": (
            "Smooth TEMPO twin used in inner 4D-Var loop only; scored +3h forecast runs unmodified hrrrv5 TEMPO with --radiation-seconds 180"
            if bool(m_cfg["smooth_switches"])
            else "Unmodified TEMPO v3.2.5 microphysics used in inner 4D-Var loop; scored +3h forecast runs unmodified hrrrv5 TEMPO with --radiation-seconds 180"
        ),
        "roughness_length_from": roughness_from,
        "ptx_verification": ptx_verif,
        "wengert_hits": int(model_metrics.get("wengert_hits", 0)),
        "host_snap_spills": int(model_metrics.get("host_snap_spills", 0)),
        "stage_times_s": stage_times,
        "da_total_wall_s": round(time.perf_counter() - t_da_wall0, 2),
        "stage1_summary": sum_s1,
        "stage2_summary": sum_s2,
        "incremental_writeback_stats": wb_stats,
        "mrms_files_opened": _mrms_tracker.mrms_files_analysis(),
        "surface_stations": surface_stations,
        "notes": notes,
        "echo_reports": echo_reports,
        "aircraft_profiles": aircraft_profiles,
        "true_spread": {"stage1_synoptic": parts1, "stage2_storm": parts2},
        "out_an_nc": str(out_an),
        "lbc_dir": str(fc_lbc_dir),
    }
    (run_dir / "da_receipt.json").write_text(json.dumps(da_out, indent=2) + "\n", encoding="utf-8")
    return da_out


def run_full_cycle(
    *,
    background: str,
    config_path: Optional[Path],
    mesh_receipt_path: Path,
    obs_win_dir: Path,
    t0_dt: dt.datetime,
    gpu_id: int,
    out_dir: Path,
    aux_obs_root: Optional[Path] = None,
    ctrl_dir: Optional[Path] = None,
    bg_beg_nc: Optional[Path] = None,
    bg_end_nc: Optional[Path] = None,
    restart_from: Optional[Path] = None,
    checkpoint_hours: Optional[float] = None,
    hourly_anchor_nc: Optional[Path] = None,
    warm_start: bool = False,
    max_vram_gib: Optional[float] = None,
    overrides: Optional[Dict[str, Any]] = None,
    skip_forecast: bool = False,
    expected_config_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one 4dvar engine cycle in three phases (analysis subprocess, then the standalone forecast, then the receipt)."""
    t_total0 = time.perf_counter()
    cfg, resolved_cfg_path, cfg_sha = load_and_validate_config(
        "4dvar",
        background=background,
        config_arg=config_path,
        expected_sha256=expected_config_sha256,
        verify_lock=(overrides is None),
    )
    if overrides:
        cfg = apply_overrides(cfg, overrides)

    max_vram_gib = check_fourdvar_vram_upfront(
        gpu_id, cfg, mesh_receipt_path=mesh_receipt_path, max_vram_gib=max_vram_gib
    )
    if not obs_win_dir.is_dir():
        raise MissingDataError(f"Observation window directory not found: {obs_win_dir}")

    m_cfg = cfg["model"]
    obs_win_dir = resolve_radar_window_dir(obs_win_dir, t0_dt, int(m_cfg["window_minutes"]))
    routing = resolve_init_routing(
        background=background,
        mesh_receipt_path=mesh_receipt_path,
        t0_dt=t0_dt,
        window_minutes=int(m_cfg["window_minutes"]),
        ctrl_dir=ctrl_dir,
        bg_beg_nc=bg_beg_nc,
        bg_end_nc=bg_end_nc,
        restart_from=restart_from,
    )

    from woof_rda.engines.fast.cycle_driver import CycleOverlapLock
    cycle_id = f"c_{t0_dt:%Y%m%dT%H%MZ}"
    lock = CycleOverlapLock(out_dir, cycle_id)
    lock.acquire()
    try:
        return _run_full_cycle_locked(
            cfg=cfg,
            resolved_cfg_path=resolved_cfg_path,
            cfg_sha=cfg_sha,
            routing=routing,
            mesh_receipt_path=mesh_receipt_path,
            obs_win_dir=obs_win_dir,
            aux_obs_root=aux_obs_root,
            hourly_anchor_nc=hourly_anchor_nc,
            checkpoint_hours=checkpoint_hours,
            warm_start=warm_start,
            t0_dt=t0_dt,
            gpu_id=gpu_id,
            max_vram_gib=max_vram_gib,
            out_dir=out_dir,
            skip_forecast=skip_forecast,
            t_total0=t_total0,
        )
    finally:
        lock.release()


def _run_full_cycle_locked(
    *,
    cfg: Dict[str, Any],
    resolved_cfg_path: Path,
    cfg_sha: str,
    routing: Dict[str, Any],
    mesh_receipt_path: Path,
    obs_win_dir: Path,
    aux_obs_root: Optional[Path],
    hourly_anchor_nc: Optional[Path],
    checkpoint_hours: Optional[float],
    warm_start: bool,
    t0_dt: dt.datetime,
    gpu_id: int,
    max_vram_gib: Optional[float],
    out_dir: Path,
    skip_forecast: bool,
    t_total0: float,
) -> Dict[str, Any]:
    m_cfg = cfg["model"]
    step_plan = plan_window_steps(m_cfg, routing["init_nc"])
    if step_plan.steps[0] < step_plan.wanted_s:
        print(f"[woof-rda] the analysis window runs at a {step_plan.steps[0]:g} s step: the mesh admits "
              f"{step_plan.limit_s:.1f} s and the recipe asks {step_plan.wanted_s:g} s", flush=True)
    program = program_of_this_run()                       # before the run: the files may be changed while it works
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml_path = out_dir / "resolved_recipe.yaml"

    anchor_info: Dict[str, Any] = {"applied": False}
    bg_end_for_da = routing["bg_end_nc"]
    if hourly_anchor_nc is not None:
        bg_anchored = out_dir / f"bg_anchored_{t0_dt.strftime('%H%M')}.nc"
        anchor_info = apply_scale_selective_synoptic_anchor(
            routing["init_nc"],
            routing["bg_end_nc"],
            hourly_anchor_nc,
            bg_anchored,
            scale_km=float(m_cfg.get("hourly_synoptic_anchor_scale_km", 200.0)),
            weight=float(m_cfg.get("hourly_synoptic_anchor_weight", 0.25)),
        )
        if anchor_info.get("applied"):
            bg_end_for_da = bg_anchored

    # --- phase 1: isolated DA subprocess (exits cleanly before standalone forecast) ---
    smi_da = NvidiaSmiPeakMonitor(gpu_id=gpu_id, interval_s=0.5)
    smi_da.start(phase="da_4dvar")
    cmd_da = [
        sys.executable,
        "-m",
        "woof_rda.engines.fourdvar.runner",
        "--phase",
        "da",
        "--background",
        routing["background"],
        "--config",
        str(resolved_yaml_path),
        "--mesh-receipt",
        str(mesh_receipt_path),
        "--obs-dir",
        str(obs_win_dir),
        "--start",
        t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "--gpu",
        str(gpu_id),
        "--out-dir",
        str(out_dir),
        "--bg-beg",
        str(routing["bg_beg_nc"]),
        "--bg-end",
        str(bg_end_for_da),
    ]
    if aux_obs_root is not None:
        cmd_da.extend(["--aux-obs-dir", str(aux_obs_root)])
    if max_vram_gib is not None:
        cmd_da.extend(["--max-vram-gib", str(max_vram_gib)])
    if warm_start:
        cmd_da.append("--warm-start")

    mesh_cells, mesh_levels = vram_need.mesh_size(mesh_receipt_path)

    def _analyse(step_s: float) -> subprocess.CompletedProcess:
        check_window_host_memory(mesh_cells, mesh_levels, step_s, m_cfg)
        resolved_yaml_path.write_text(yaml.safe_dump(at_step(cfg, step_s), sort_keys=False), encoding="utf-8")
        r = subprocess.run(cmd_da, env={**os.environ, "PYTHONUNBUFFERED": "1"})
        if r.returncode == EXIT_WINDOW_UNSTABLE:
            raise WindowUnstableError("the analysis model left its valid range; the values are in the log above")
        return r

    try:
        r_da, unstable_steps = run_stepping_down(step_plan.steps, _analyse)
    finally:
        da_vram = smi_da.stop()
    if r_da.returncode == 3:
        raise RefusedInputError("WOOF-RDA 4dvar analysis subprocess refused input (rc=3)")
    if r_da.returncode == 4:
        raise MissingDataError("WOOF-RDA 4dvar analysis subprocess missing required data (rc=4)")
    if r_da.returncode == 5:
        raise InsufficientVramError("WOOF-RDA 4dvar analysis subprocess: insufficient GPU memory (rc=5)")
    if r_da.returncode != 0:
        raise RuntimeError(f"WOOF-RDA 4dvar analysis subprocess failed rc={r_da.returncode}")
    da_rec = json.loads((out_dir / "da_receipt.json").read_text(encoding="utf-8"))

    # --- phase 2: standalone WOOF-HEX-A forecast on clean GPU (with --restart-from + --da-analysis hook) ---
    fc_wall = 0.0
    fc_vram: Dict[str, Any] = {"overall_peak_gib": 0.0}
    fc_dir = out_dir / "fc_3h"
    if not skip_forecast:
        smi_fc = NvidiaSmiPeakMonitor(gpu_id=gpu_id, interval_s=0.5)
        smi_fc.start(phase="free_forecast")
        use_warm_chain = routing["restart_from"] is not None
        fc_init_nc = routing["init_nc"] if use_warm_chain else Path(da_rec["out_an_nc"])
        fc_start_time_mpas = t0_dt.strftime("%Y-%m-%d_%H:%M:%S")
        fc_hours = float(m_cfg["free_forecast_hours"])
        fc_checkpoint_hours = checkpoint_hours
        if use_warm_chain:
            fc_start_time_mpas, fc_hours, fc_checkpoint_hours, _ = resolve_restart_origin_start_and_hours(
                start_time_mpas=fc_start_time_mpas,
                hours=fc_hours,
                restart_from=routing["restart_from"],
                init_nc=fc_init_nc,
                checkpoint_hours=fc_checkpoint_hours,
            )
        fc_wall = run_gpuwm_hex_forecast(
            gpu_id=gpu_id,
            mesh_row=routing["mesh_row"],
            grid_nc=routing["grid_nc"],
            static_nc=routing["static_nc"],
            init_nc=fc_init_nc,
            lbc_dir=Path(da_rec["lbc_dir"]),
            start_time_mpas=fc_start_time_mpas,
            hours=fc_hours,
            out_dir=fc_dir,
            dt_s=forecast_step(m_cfg, step_plan.limit_s),
            radiation_seconds=int(m_cfg["free_forecast_radiation_seconds"]),
            history_every_min=int(m_cfg["free_forecast_history_every_minutes"]),
            case_label=f"{routing['label_prefix']}_{t0_dt.strftime('%H%MZ')}",
            physics_suite=str(m_cfg.get("free_forecast_suite", "hrrrv5")),
            mesh_rows_json=routing["mesh_rows_json"],
            restart_from=routing["restart_from"],
            da_analysis=Path(da_rec["out_an_nc"]) if use_warm_chain else None,
            checkpoint_hours=fc_checkpoint_hours,
            n_acoustic_sub_steps=int(m_cfg["n_acoustic_sub_steps"]),
        )
        fc_vram = smi_fc.stop()

    st = dict(da_rec["stage_times_s"])
    st["free_forecast_s"] = round(fc_wall, 2)
    da_cold_s = st["obs_load_s"] + st["stage1_synoptic_s"] + st["stage2_storm_s"]
    da_warm_est_s = st["obs_load_s"] + st["stage2_storm_s"]
    s1_deg = bool((da_rec.get("stage1_summary") or {}).get("degraded", False))
    s2_deg = bool((da_rec.get("stage2_summary") or {}).get("degraded", False))
    degraded = s1_deg or s2_deg

    receipt = {
        "system_name": cfg["system_name"],
        "recipe_version": cfg["recipe_version"],
        "program": program,
        "recipe_path": str(resolved_cfg_path),
        "recipe_sha256": cfg_sha,
        "resolved_recipe_sha256": sha256_file(resolved_yaml_path),
        "background": routing["background"],
        "lbc_source": routing["lbc_source"],
        "t0_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "cold_start": not warm_start,
        "warm_chain_restart_from": str(routing["restart_from"]) if routing["restart_from"] else None,
        "window_minutes": float(m_cfg["window_minutes"]),
        "dt_s": da_rec["dt_s"],
        "recipe_dt_s": step_plan.wanted_s,
        "mesh_dt_limit_s": round(step_plan.limit_s, 3),
        "unstable_steps_s": unstable_steps,
        "n_steps": da_rec["n_steps"],
        "n_acoustic_sub_steps": da_rec["n_acoustic_sub_steps"],
        "smooth_switches": da_rec["smooth_switches"],
        "write_mode": da_rec["write_mode"],
        "update_surface_diagnostics": da_rec["update_surface_diagnostics"],
        "inner_window_differentiated_physics": da_rec["inner_window_differentiated_physics"],
        "inner_window_omitted_physics": da_rec["inner_window_omitted_physics"],
        "inner_vs_forecast_physics_note": da_rec["inner_vs_forecast_physics_note"],
        "hourly_synoptic_anchor": anchor_info,
        "mrms_files_opened": list(da_rec.get("mrms_files_opened", [])),
        "Jo_mrms_z": 0.0,
        "include_raob": False,
        "include_acars": False,
        "include_mrms": False,
        "degraded": degraded,
        "wengert_hits": da_rec["wengert_hits"],
        "host_snap_spills": da_rec["host_snap_spills"],
        "roughness_length_from": da_rec.get("roughness_length_from"),
        "ptx_verification": da_rec["ptx_verification"],
        "gpu_id": int(gpu_id),
        "da_process_exited_before_forecast": True,
        "peak_vram_counts": "all memory in use on the card, other programs' included",
        "peak_vram_da_gib": da_vram.get("overall_peak_gib"),
        "peak_vram_forecast_gib": fc_vram.get("overall_peak_gib"),
        "peak_vram_overall_gib": max(
            float(da_vram.get("overall_peak_gib") or 0.0), float(fc_vram.get("overall_peak_gib") or 0.0)
        ),
        "stage_wall_times_s": st,
        "cold_cycle_1card_min": round((da_cold_s + fc_wall) / 60.0, 2),
        "warm_cycle_1card_est_min": round((da_warm_est_s + fc_wall) / 60.0, 2),
        "total_wall_s": round(time.perf_counter() - t_total0, 2),
        "stage1_summary": da_rec["stage1_summary"],
        "stage2_summary": da_rec["stage2_summary"],
        "incremental_writeback_stats": da_rec["incremental_writeback_stats"],
        "radar_window_dir": str(obs_win_dir),
        "surface_stations": da_rec.get("surface_stations"),
        "notes": da_rec.get("notes") or [],
        "aircraft_profiles": da_rec.get("aircraft_profiles"),
        "out_an_nc": da_rec["out_an_nc"],
        "forecast_dir": str(fc_dir) if not skip_forecast else None,
    }
    (out_dir / "cycle_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def _parse_iso_utc(s: str) -> dt.datetime:
    try:
        t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        return (t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)).astimezone(dt.timezone.utc)   # without a zone it is UTC
    except Exception as exc:
        raise RefusedInputError(f"INVALID UTC TIME '{s}': {exc}") from exc


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="WOOF-RDA 4dvar engine runner")
    ap.add_argument("--phase", choices=["full", "da"], default="full")
    ap.add_argument("--background", choices=["rrfs", "hrrr"], default="rrfs")
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--mesh-receipt", type=Path, required=True)
    ap.add_argument("--obs-dir", type=Path, required=True)
    ap.add_argument("--aux-obs-dir", type=Path, default=None)
    ap.add_argument("--ctrl-dir", type=Path, default=None)
    ap.add_argument("--bg-beg", type=Path, default=None)
    ap.add_argument("--bg-end", type=Path, default=None)
    ap.add_argument("--restart-from", type=Path, default=None)
    ap.add_argument("--checkpoint-hours", type=float, default=None)
    ap.add_argument("--hourly-anchor-nc", type=Path, default=None)
    ap.add_argument("--warm-start", action="store_true")
    ap.add_argument("--start", required=True, help="Analysis time T0 UTC ISO (e.g. 2026-12-06T19:00:00Z)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--max-vram-gib", type=float, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-forecast", action="store_true")
    args = ap.parse_args(argv)

    t0_dt = _parse_iso_utc(args.start)
    if args.phase == "da":
        if args.config is None or not args.config.is_file():
            raise MissingDataError("Missing required --config YAML for --phase da")
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        routing = resolve_init_routing(
            background=args.background,
            mesh_receipt_path=args.mesh_receipt,
            t0_dt=t0_dt,
            window_minutes=int(cfg["model"]["window_minutes"]),
            ctrl_dir=args.ctrl_dir,
            bg_beg_nc=args.bg_beg,
            bg_end_nc=args.bg_end,
            restart_from=args.restart_from,
        )
        run_phase_da(
            routing=routing,
            obs_win_dir=args.obs_dir,
            aux_obs_root=args.aux_obs_dir,
            gpu_id=args.gpu,
            cfg=cfg,
            run_dir=args.out_dir,
            warm_start=args.warm_start,
            max_vram_gib=args.max_vram_gib,
        )
        return 0

    run_full_cycle(
        background=args.background,
        config_path=args.config,
        mesh_receipt_path=args.mesh_receipt,
        obs_win_dir=args.obs_dir,
        aux_obs_root=args.aux_obs_dir,
        ctrl_dir=args.ctrl_dir,
        bg_beg_nc=args.bg_beg,
        bg_end_nc=args.bg_end,
        restart_from=args.restart_from,
        checkpoint_hours=args.checkpoint_hours,
        hourly_anchor_nc=args.hourly_anchor_nc,
        warm_start=args.warm_start,
        t0_dt=t0_dt,
        gpu_id=args.gpu,
        max_vram_gib=args.max_vram_gib,
        out_dir=args.out_dir,
        skip_forecast=args.skip_forecast,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RefusedInputError, MissingDataError, InsufficientVramError) as exc:
        print(f"REFUSED (rc={exc.exit_code}): {exc}", file=sys.stderr, flush=True)
        sys.exit(exc.exit_code)
    except FloatingPointError as exc:
        print(f"UNSTABLE (rc={EXIT_WINDOW_UNSTABLE}): {exc}", file=sys.stderr, flush=True)
        sys.exit(EXIT_WINDOW_UNSTABLE)
