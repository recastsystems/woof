#!/usr/bin/env python3
"""Cycle driver of the fast engine (radar-only incremental 4D-Var with a simplified inner model).

Method:
    Incremental 4D-Var with a simplified convective-scale inner model; Level-II WSR-88D radar and
    ASOS surface stations; no MRMS in the analysis.
Product label on public maps, status.json and manifest.json:
    "Rapid-Update Forecast" by default (override with --public-label; checked by the site word guard).

Contract:
  - Distinct exit codes, each refusal on one line with no Python traceback:
      3 = refused input (4-corner CONUS check, xtime mismatch, a hex engine without the strided-RK kernels, overlap lock, invalid args)
      4 = missing required data (mesh receipt, init_nc, obs, bridges, no radar in range, unreachable live upstream)
      5 = insufficient GPU memory (free-memory and --max-vram-gib check before any GPU work)
  - Rust programs (rw_mpas_convert, rw_wrfbatch) found on WOOF's own ladder (woof.hex.engines: the
    environment, the wheel, woof's bridge folder with its on-demand fetch, PATH); maps are drawn by
    WOOF's renderer with WOOF's basemaps (woof.rustwx.renderer_env)
  - Module-level threading.RLock (_NC_LOCK) around every netCDF4.Dataset open on the render and pack paths
    (avoids HDF5 SIGSEGV)
  - Non-blocking fcntl.flock overlap locks on out_dir/.cycle.lock and /dev/shm/woof_rda_fast_<cycle_id>.lock
  - A failed-state status.json and /dev/shm scratch cleanup in try/except/finally
  - Warm-start cycling (--warm-start <prev_dir>, --checkpoint-mode warm|cold|none) with xtime validation
  - The 144-site lower-48 WSR-88D registry and a 4-corner CONUS bounds check
  - A general CONUS observation builder (build_cycle_obs.py) and live AWS S3 Level-II chunk ingest (--live)
  - Solver settings read from the frozen recipe; the recipe and its SHA-256 recorded in every receipt
  - mrms_files_opened_analysis ([]) tracked apart from mrms_files_opened_verif_panel ([...])
  - prob_z40 not written, radar wind observation counts, control forecast maps, public word guard
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings(
    "ignore",
    message=r"The global interpreter lock \(GIL\) has been enabled.*",
    category=RuntimeWarning,
)

try:
    import fcntl
except ImportError:  # pragma: no cover (Windows unit tests)
    fcntl = None  # type: ignore[assignment]

import netCDF4 as nc
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree

from woof_rda.configs import CONFIGS_DIR
from woof_rda.errors import (
    EXIT_INSUFFICIENT_VRAM,
    EXIT_MISSING_DATA,
    EXIT_OK,
    EXIT_REFUSED_INPUT,
    CycleTerminated,
    InsufficientVramError,
    MissingDataError,
    RefusedInputError,
)
from woof_rda.obs.nexrad_sites import NEXRAD_SITES, find_covering_radars, find_covering_radars_for_box

PKG_ROOT = Path(__file__).resolve().parent

# Exit codes and refusal exception classes are imported from woof_rda.errors


_TERM_SEEN = False


def _on_term_signal(signum: int, frame: Any) -> None:
    global _TERM_SEEN
    if _TERM_SEEN:
        return
    _TERM_SEEN = True
    raise CycleTerminated(f"cycle stopped by signal {signal.Signals(signum).name}")


def install_term_handlers() -> None:
    global _TERM_SEEN
    _TERM_SEEN = False
    for sig_name in ("SIGTERM", "SIGHUP", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _on_term_signal)
        except (ValueError, OSError, AttributeError):
            pass


class _SingleLineArgumentParser(argparse.ArgumentParser):
    """Refuse invalid CLI arguments (e.g. --profile 5km) with a clean single-line RefusedInputError (rc 3)."""
    def error(self, message: str) -> None:
        raise RefusedInputError(f"INVALID ARGUMENT: {message}")


METHOD_LABEL = "Incremental 4D-Var (Simplified Inner Model)"
DEFAULT_PUBLIC_BRAND = "Rapid-Update Forecast"
PUBLIC_BRAND = DEFAULT_PUBLIC_BRAND  # backward-compatible module attribute

FORBIDDEN_PUBLIC_PATTERNS = (
    re.compile(r"\bDA\b"),
    re.compile(r"\b4D[\s-]?Var\b", re.IGNORECASE),
    re.compile(r"\bHRRR\b", re.IGNORECASE),
    re.compile(r"\bRRFS\b", re.IGNORECASE),
    re.compile(r"\bMRMS\b", re.IGNORECASE),
    re.compile(r"\bNEXRAD\b", re.IGNORECASE),
    re.compile(r"\bvad_wind\b", re.IGNORECASE),
    re.compile(r"frozen\s+radar-only\s+configuration", re.IGNORECASE),
    re.compile(r"\bradar-only\b", re.IGNORECASE),
    re.compile(r"\bNOAA\b"),
    re.compile(r"\bNWS\b"),
    re.compile(r"\bRTX\s+\d+", re.IGNORECASE),
)

# HDF5 inside the netCDF4 wheel is not thread-safe; every render/pack netCDF4 open acquires _NC_LOCK.
_NC_LOCK = threading.RLock()



class FileAccessTracker:
    """Dynamically records every file opened in analysis vs post-forecast verification/render phases."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.phase: str = "analysis"
        self.analysis_files: List[str] = []
        self.verif_panel_files: List[str] = []
        self._hook_installed = False

    def reset(self) -> None:
        with self._lock:
            self.phase = 'analysis'
            self.analysis_files.clear()
            self.verif_panel_files.clear()

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def record(self, path: Any, phase: Optional[str] = None) -> None:
        p_str = str(path)
        with self._lock:
            ph = phase or self.phase
            if ph == "analysis":
                self.analysis_files.append(p_str)
            else:
                self.verif_panel_files.append(p_str)

    def install_audit_hook(self) -> None:
        if self._hook_installed:
            return
        self._hook_installed = True

        def _hook(event: str, args: Tuple[Any, ...]) -> None:
            if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
                p_str = os.fsdecode(args[0])
                if "mrms" in p_str.lower():
                    self.record(p_str)

        try:
            sys.addaudithook(_hook)
        except Exception:
            pass
        # Wrap netCDF4.Dataset so C-level nc_open calls are always recorded (cannot be bypassed)
        global _ACTIVE_NC_TRACKER
        _ACTIVE_NC_TRACKER = self
        if not getattr(nc.Dataset, "_woof_tracked", False):
            _orig_ds = nc.Dataset
            class _TrackedDataset(_orig_ds):  # type: ignore[misc,valid-type]
                _woof_tracked = True
                def __init__(self, filename, *a, **kw):
                    p_str = os.fsdecode(filename) if isinstance(filename, (str, bytes, os.PathLike)) else str(filename)
                    tr = _ACTIVE_NC_TRACKER
                    if tr is not None:
                        tr.record(p_str)
                        if tr.phase == "analysis" and "mrms" in p_str.lower():
                            raise RefusedInputError(f"MRMS OPEN REFUSED DURING ANALYSIS: {p_str}")
                    super().__init__(filename, *a, **kw)
            nc.Dataset = _TrackedDataset  # type: ignore[misc]

    def mrms_files_analysis(self) -> List[str]:
        with self._lock:
            return sorted({p for p in self.analysis_files if "mrms" in p.lower()})

    def mrms_files_verif_panel(self) -> List[str]:
        with self._lock:
            return sorted({p for p in self.verif_panel_files if "mrms" in p.lower()})


_FILE_TRACKER = FileAccessTracker()
_ACTIVE_NC_TRACKER: Optional[FileAccessTracker] = None


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_bounds_wesn(bounds_str: str) -> Tuple[float, float, float, float]:
    try:
        parts = [float(x.strip()) for x in bounds_str.split(",")]
        if len(parts) != 4:
            raise ValueError("expected 4 comma-separated floats W,E,S,N")
        w, e, s, n = parts
    except Exception as exc:
        raise RefusedInputError(f"INVALID BOUNDS '{bounds_str}': expected W,E,S,N ({exc})") from exc
    if not (w < e and s < n):
        raise RefusedInputError(f"INVALID BOUNDS '{bounds_str}': require W < E and S < N")
    return w, e, s, n


def parse_center_latlon(center_str: str) -> Tuple[float, float]:
    try:
        parts = [float(x.strip()) for x in center_str.split(",")]
        if len(parts) != 2:
            raise ValueError("expected LAT,LON")
        return parts[0], parts[1]
    except Exception as exc:
        raise RefusedInputError(f"INVALID CENTER '{center_str}': expected LAT,LON ({exc})") from exc


def parse_start_time(start_str: str) -> Tuple[dt.datetime, bool]:
    s = start_str.strip()
    if s.lower() == "now":
        now_utc = dt.datetime.now(dt.timezone.utc).replace(second=0, microsecond=0)
        return now_utc - dt.timedelta(minutes=now_utc.minute % 15), True
    try:
        t0 = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if t0.tzinfo is None:
            t0 = t0.replace(tzinfo=dt.timezone.utc)
        else:
            t0 = t0.astimezone(dt.timezone.utc)
        return t0, False
    except Exception as exc:
        raise RefusedInputError(f"INVALID START TIME '{start_str}': {exc}") from exc


def assert_conus_domain_and_radars(
    center_lat: float,
    center_lon: float,
    bounds_wesn: Tuple[float, float, float, float],
    cfg: Dict[str, Any],
) -> List[Tuple[str, float, float, float, float]]:
    """Validate center and all 4 box corners against lower-48 CONUS bounds, and verify radar coverage."""
    dg = cfg["start_analysis"]["domain_guard"]
    lat_lo, lat_hi = float(dg["lat_bounds_deg"][0]), float(dg["lat_bounds_deg"][1])
    lon_lo, lon_hi = float(dg["lon_bounds_deg"][0]), float(dg["lon_bounds_deg"][1])
    w, e, s, n = bounds_wesn

    check_pts = [
        ("center", center_lat, center_lon),
        ("SW corner", s, w),
        ("SE corner", s, e),
        ("NW corner", n, w),
        ("NE corner", n, e),
    ]
    for label, lat, lon in check_pts:
        if not (lat_lo <= lat <= lat_hi and lon_lo <= lon <= lon_hi):
            raise RefusedInputError(
                f"DOMAIN REFUSED: {label} ({lat:.3f}, {lon:.3f}) is outside lower-48 CONUS "
                f"lat=[{lat_lo}, {lat_hi}], lon=[{lon_lo}, {lon_hi}]. {dg['refusal_reason']}"
            )

    max_range_km = float(dg.get("radar_max_range_km", 230.0))
    min_radars = int(dg.get("min_covering_radars", 1))
    covering = find_covering_radars_for_box(w, e, s, n, max_range_km=max_range_km)
    if len(covering) < min_radars:
        raise MissingDataError(
            f"NO RADAR IN RANGE: found {len(covering)} WSR-88D sites within {max_range_km:.0f} km of bounds "
            f"[{w:.2f},{e:.2f},{s:.2f},{n:.2f}] (minimum required: {min_radars})"
        )
    return covering


def assert_file_exists(path: Path, role: str) -> Path:
    if not path.is_file():
        raise MissingDataError(f"MISSING REQUIRED INPUT [{role}]: {path}")
    return path


def assert_dir_has_files(path: Path, glob_pat: str, role: str) -> List[Path]:
    if not path.is_dir():
        raise MissingDataError(f"MISSING REQUIRED INPUT DIR [{role}]: {path}")
    hits = sorted(path.glob(glob_pat))
    if not hits:
        raise MissingDataError(f"MISSING REQUIRED INPUT FILES [{role}]: no '{glob_pat}' in {path}")
    return hits


def resolve_bridge(name: str) -> Path:
    """Find one of WOOF's Rust programs on WOOF's own ladder (woof.hex.engines), fetching it on demand
    where the release offers that; refuse with rc 4 and WOOF's own remedy when it is not there."""
    try:
        from woof.hex import engines
    except Exception as exc:
        raise MissingDataError(f"MISSING REQUIRED BRIDGE [{name}]: WOOF's hex engine does not import ({exc})") from exc
    spec = {"rw_mpas_convert": engines.CONVERT, "rw_wrfbatch": engines.RENDERER}.get(name)
    if spec is None:
        raise MissingDataError(f"MISSING REQUIRED BRIDGE [{name}]: not one of WOOF's programs")
    try:
        return Path(engines.resolve(spec))
    except Exception as exc:
        reason = " ".join(str(exc).split())
        raise MissingDataError(f"MISSING REQUIRED BRIDGE [{name}]: {reason[:700]}") from exc


def render_env() -> Dict[str, str]:
    """The renderer's environment: WOOF's basemaps pinned (woof.rustwx.renderer_env), CPU raster fill."""
    try:
        from woof.rustwx import renderer_env
        env = dict(renderer_env())
    except Exception:
        env = dict(os.environ)
    env["RUSTWX_RASTER_DEVICE"] = "cpu"
    return env


def check_site_word_guard(payload_text: str, context: str) -> None:
    for pat in FORBIDDEN_PUBLIC_PATTERNS:
        m = pat.search(payload_text)
        if m:
            raise RefusedInputError(
                f"SITE WORD GUARD VIOLATION in {context}: matched forbidden token {m.group(0)!r}"
            )


def sanitize_public_failure_reason(reason: str) -> str:
    """Ensure even failure_reason in public status.json never leaks forbidden internal tokens."""
    out = " ".join(reason.splitlines()).strip()[:300]
    for pat in FORBIDDEN_PUBLIC_PATTERNS:
        out = pat.sub("[internal]", out)
    return out or "Cycle halted due to a runtime validation or data error."


def _parse_ver_tuple(ver_str: str) -> Tuple[int, ...]:
    nums = re.findall(r"\d+", ver_str)
    return tuple(int(x) for x in nums[:3]) if nums else (0, 0, 0)


def verify_pinned_hexcore(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Check that WOOF's hex engine (woof.hex) carries the strided-RK kernels this engine needs; print
    which install it is.  Inside WOOF the hex engine has no version of its own (it is recast-woof's), so
    the recipe's ``require_hex076_strided_rk`` is checked on the kernels themselves; refuse rc 3."""
    import importlib

    eng = cfg.get("engine", {})
    req_strided = bool(eng.get("require_hex076_strided_rk", True))
    try:
        hex_engine = importlib.import_module("woof.hex")
        driver_rrfs = importlib.import_module("woof.hex.mpasphys.rrfs.driver_rrfs")
    except Exception as exc:
        raise RefusedInputError(f"HEX ENGINE GUARD REFUSED: unable to import woof.hex ({exc})") from exc

    dist = str(getattr(hex_engine, "DISTRIBUTION_NAME", "recast-woof"))
    ver = str(getattr(hex_engine, "__version__", "0+unknown"))
    hfile = str(getattr(hex_engine, "__file__", "<unknown>"))
    print(f"[fast] hex engine {dist} {ver} path={hfile}", flush=True)
    try:
        src = inspect.getsource(driver_rrfs)
    except Exception:
        src = ""
    has_strided = "mpas_rk_cells_strided_v842_f32" in src and "mpas_rk_edges_strided_v842_f32" in src
    if req_strided and not has_strided:
        raise RefusedInputError(
            f"HEX ENGINE GUARD REFUSED: {dist} {ver} ({hfile}) lacks the strided-RK kernels "
            "(mpas_rk_cells_strided_v842_f32 / mpas_rk_edges_strided_v842_f32) the fast engine needs; "
            "recast-woof 1.2.3 and later carry them"
        )
    return {
        "hexcore_version": f"{dist} {ver}",
        "hexcore_file": hfile,
        "hex076_strided_rk_verified": bool(has_strided),
    }


def query_gpu_free_vram_gib(gpu_ids: Sequence[int]) -> Dict[int, float]:
    """Return {gpu_id: free_vram_gib} via nvidia-smi."""
    from woof_rda.devices import card_numbers_by_smi_index, smi_values_by_card

    by_smi = card_numbers_by_smi_index(gpu_ids)
    idx_arg = ",".join(by_smi)
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", idx_arg, "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.STDOUT, timeout=120.0,
        )
    except Exception as exc:
        raise InsufficientVramError(f"GPU VRAM CHECK FAILED: unable to query nvidia-smi for GPUs {list(gpu_ids)} ({exc})") from exc
    free_map: Dict[int, float] = {}
    for gid, mib in smi_values_by_card(out.strip(), by_smi):
        if gid >= 0:
            free_map[gid] = mib / 1024.0
    for g in gpu_ids:
        if g not in free_map:
            raise InsufficientVramError(f"GPU VRAM CHECK FAILED: GPU {g} not reported by nvidia-smi")
    return free_map


def check_gpu_vram_upfront(
    gpu_ids: Sequence[int],
    cfg: Dict[str, Any],
    min_vram_gib_override: Optional[float] = None,
    max_vram_gib: Optional[float] = None,
    skip_ctrl: bool = False,
) -> Dict[int, float]:
    """Verify free VRAM (and --max-vram-gib cap) upfront before doing any GPU work; refuse rc 5 if insufficient."""
    gates = cfg.get("hardware_gates", {})
    is_single = len(gpu_ids) == 1
    req_da = (
        float(min_vram_gib_override)
        if min_vram_gib_override is not None
        else float(gates.get("min_vram_1card_gib", 28.6) if is_single else gates.get("min_vram_2card_analysis_gib", 25.6))
    )
    req_ctrl = (
        float(min_vram_gib_override)
        if min_vram_gib_override is not None
        else float(gates.get("min_vram_2card_control_gib", 17.5))
    )

    free_map = query_gpu_free_vram_gib(gpu_ids)
    da_gpu = gpu_ids[0]
    if free_map[da_gpu] < req_da:
        raise InsufficientVramError(
            f"INSUFFICIENT GPU VRAM on GPU {da_gpu}: {free_map[da_gpu]:.2f} GiB free < {req_da:.2f} GiB required"
        )
    # If --max-vram-gib is explicitly set way below the required pool floor (e.g. 12 GiB), refuse immediately.
    if max_vram_gib is not None and float(max_vram_gib) < max(1.0, req_da - 1.0):
        raise InsufficientVramError(
            f"INSUFFICIENT GPU VRAM CAP: --max-vram-gib {max_vram_gib:.2f} GiB is below required {req_da:.2f} GiB "
            f"(allowed pool margin 1.0 GiB)"
        )
    if len(gpu_ids) > 1 and not skip_ctrl:
        ctrl_gpu = gpu_ids[1]
        if free_map[ctrl_gpu] < req_ctrl:
            raise InsufficientVramError(
                f"INSUFFICIENT GPU VRAM on control GPU {ctrl_gpu}: {free_map[ctrl_gpu]:.2f} GiB free < {req_ctrl:.2f} GiB required"
            )
    return free_map


class CycleOverlapLock:
    """Exclusive non-blocking fcntl.flock on both out_dir/.cycle.lock and /dev/shm/woof_rda_fast_<cycle_id>.lock."""

    def __init__(self, out_dir: Path, cycle_id: str) -> None:
        self.out_lock_path = out_dir / ".cycle.lock"
        shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
        out_tag = hashlib.sha256(str(out_dir.resolve()).encode("utf-8")).hexdigest()[:8]
        self.shm_lock_path = shm_base / f"woof_rda_fast_{cycle_id}_{out_tag}.lock"
        self._fds: List[Any] = []
        self.acquired = False

    def acquire(self) -> None:
        self.out_lock_path.parent.mkdir(parents=True, exist_ok=True)
        self.shm_lock_path.parent.mkdir(parents=True, exist_ok=True)
        for p in (self.out_lock_path, self.shm_lock_path):
            f = open(p, "a+", encoding="utf-8")
            try:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                f.seek(0)
                f.truncate()
                f.write(f"pid={os.getpid()} acquired_utc={utc_now_iso()}\n")
                f.flush()
                self._fds.append(f)
            except (BlockingIOError, OSError) as exc:
                f.close()
                self.release()
                raise RefusedInputError(
                    f"OVERLAP LOCK REFUSED: another cycle process already holds {p}"
                ) from exc
        self.acquired = True

    def release(self) -> None:
        # Unlink /dev/shm lock while still holding exclusive flock (no .lock file is left behind)
        if self.acquired:
            try:
                self.shm_lock_path.unlink(missing_ok=True)
            except Exception:
                pass
        for f in reversed(self._fds):
            try:
                if fcntl is not None:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        self._fds.clear()
        self.acquired = False


def read_nc_xtime(nc_path: Path) -> dt.datetime:
    """Read MPAS xtime[0] string (YYYY-MM-DD_HH:MM:SS) as UTC datetime."""
    with _NC_LOCK, nc.Dataset(str(nc_path), "r") as ds:
        if "xtime" not in ds.variables:
            raise RefusedInputError(f"INVALID MPAS FILE (missing xtime variable): {nc_path}")
        raw = ds["xtime"][0]
        if hasattr(raw, "tobytes"):
            s = raw.tobytes().decode("ascii", errors="ignore").strip().rstrip("\x00")
        else:
            s = "".join(
                c.decode("ascii", errors="ignore") if isinstance(c, (bytes, bytearray)) else str(c)
                for c in raw
            ).strip().rstrip("\x00")
    s_clean = s.split("\x00")[0].strip()
    for fmt in ("%Y-%m-%d_%H:%M:%S", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s_clean, fmt).replace(tzinfo=dt.timezone.utc)
        except ValueError:
            continue
    raise RefusedInputError(f"UNPARSEABLE xtime '{s_clean}' in {nc_path}")


def assert_xtime_matches(nc_path: Path, expected_dt: dt.datetime, role: str, tolerance_s: float = 60.0) -> dt.datetime:
    actual = read_nc_xtime(nc_path)
    if abs((actual - expected_dt).total_seconds()) > tolerance_s:
        raise RefusedInputError(
            f"XTIME MISMATCH [{role}]: {nc_path} has xtime={actual:%Y-%m-%dT%H:%M:%SZ}, "
            f"expected {expected_dt:%Y-%m-%dT%H:%M:%SZ}"
        )
    return actual


def resolve_surface_obs_path(obs_dir: Path, t0_dt: dt.datetime, window_start_dt: dt.datetime) -> Path:
    """Resolve cycle-hour surface obs file (surface_obs_YYYYMMDD_HHZ.nc4) with clean backward-compatible fallback."""
    t_prev_hr = t0_dt - dt.timedelta(hours=1)
    cands = [
        obs_dir / f"surface_obs_{t0_dt:%Y%m%d_%H%MZ}.nc4",
        obs_dir / f"surface_obs_{t0_dt:%Y%m%d_%HZ}.nc4",
        obs_dir / f"surface_obs_{t_prev_hr:%Y%m%d_%HZ}.nc4",
        obs_dir / f"w15_{(t0_dt - dt.timedelta(minutes=15)):%H%M}_{t0_dt:%H%M}Z" / "surface_asos.nc4",
        obs_dir / f"full_{window_start_dt:%H%M}_{t0_dt:%H%M}Z" / "surface_asos.nc4",
    ]
    # Backward compatibility with historical KBMX 18-19Z archive layout only when cycle overlaps 18-19Z
    if t0_dt.strftime("%Y%m%d") == "20261206" and dt.datetime(2026, 12, 6, 18, 0, tzinfo=dt.timezone.utc) <= t0_dt <= dt.datetime(2026, 12, 6, 19, 15, tzinfo=dt.timezone.utc):
        cands.append(obs_dir / "full_1800_1900Z" / "surface_asos.nc4")
    for p in cands:
        if p.is_file():
            return p
    raise MissingDataError(
        f"MISSING REQUIRED INPUT [obs.surface_obs]: expected {cands[0]} (also checked fallback paths in {obs_dir})"
    )


def stations_or_none(obs_dir: Path, t0_dt: dt.datetime, window_start_dt: dt.datetime) -> Optional[Path]:
    """The cycle's station file, or None when the observation build's receipt says that no source gave a station report:
    the cycle then goes on with radar and its result says so.  A station file missing for any other reason still stops
    the cycle by name.  A station file that cannot be read (empty, cut short) is named and left out."""
    try:
        path = resolve_surface_obs_path(obs_dir, t0_dt, window_start_dt)
        try:
            with _NC_LOCK, nc.Dataset(str(path), "r") as ds:
                for group in ("MetaData", "ObsValue"):
                    for var in ds.groups[group].variables.values():
                        var[:]
        except (OSError, RuntimeError, KeyError) as exc:
            print(f"woof rda: {path} cannot be read ({type(exc).__name__}: {exc}); the analysis goes on without its stations", file=sys.stderr, flush=True)
            return None
        return path
    except MissingDataError:
        for name in ("obs_build_receipt.json", "live_ingest_receipt.json"):
            try:
                note = json.loads((obs_dir / name).read_text(encoding="utf-8"))["surface_obs"].get("note")
            except (OSError, ValueError, KeyError, AttributeError):
                continue
            if note:
                return None
        raise


def no_station_notes(obs_counts: Dict[str, int], station_file: Optional[Path]) -> List[str]:
    """What the cycle's result says when its analysis used no surface station; nothing when it used some."""
    if int(obs_counts.get("asos") or 0) > 0:
        return []
    why = "No station reports were available" if station_file is None else "None of the station reports could be used"
    return [f"{why}: the analysis used radar only."]


def radar_file_times(p: Path) -> np.ndarray:
    """The times (epoch seconds) of the reports in a radar file; none in an empty one."""
    try:
        with _NC_LOCK, nc.Dataset(str(p), "r") as ds:
            t = np.ma.filled(np.ma.asarray(ds.groups["MetaData"]["dateTime"][:], dtype=np.float64), np.nan)
    except (OSError, RuntimeError, KeyError, IndexError) as exc:
        raise RefusedInputError(f"UNREADABLE RADAR FILE: {p} ({type(exc).__name__}: {exc})") from exc
    return t[np.isfinite(t)]


def refuse_radar_of_another_day(p: Path, tb: dt.datetime, te: dt.datetime) -> None:
    """A window's folder is named by hour and minute only, so last week's w15_1700_1715Z has the right name and none of today's
    reports: the cycle ran on, used no radar and said nothing."""
    t = radar_file_times(p)
    if t.size and not np.any((t >= tb.timestamp() - 600.0) & (t <= te.timestamp() + 600.0)):
        first, last = (dt.datetime.fromtimestamp(float(x), dt.timezone.utc) for x in (t.min(), t.max()))
        raise RefusedInputError(
            f"RADAR FILE OF ANOTHER TIME: {p} holds reports from {first:%Y-%m-%d %H:%MZ} to {last:%Y-%m-%d %H:%MZ}; "
            f"this analysis reads {tb:%Y-%m-%d %H:%MZ} to {te:%Y-%m-%d %H:%MZ}. Build the radar files for this day."
        )


def require_boundary_files(lbc_dir: Path, start_dt: dt.datetime, end_dt: dt.datetime) -> None:
    """The forecast reads the boundary file at or after its last minute. A folder that ends too early stopped the forecast only
    after every search was done."""
    times = []
    for p in sorted(lbc_dir.glob("lbc.*.nc")):
        try:
            times.append(dt.datetime.strptime(p.name, "lbc.%Y-%m-%d_%H.%M.%S.nc").replace(tzinfo=dt.timezone.utc))
        except ValueError:
            continue
    if not times:
        return                                                             # other names: the forecast reads them its own way
    every = min((b - a for a, b in zip(times, times[1:])), default=dt.timedelta(hours=1))
    missing = start_dt.replace(minute=0, second=0, microsecond=0) if times[0] > start_dt else None
    if missing is None and times[-1] < end_dt:
        missing = times[-1] + every
    if missing is not None:
        raise MissingDataError(
            f"MISSING BOUNDARY FILE for {missing:%Y-%m-%d %H:%MZ}: {lbc_dir} holds {times[0]:%Y-%m-%d %H:%MZ} to "
            f"{times[-1]:%Y-%m-%d %H:%MZ}, and this forecast runs from {start_dt:%H:%MZ} to {end_dt:%Y-%m-%d %H:%MZ}"
        )


def count_radar_sites(vr_nc_path: Path) -> int:
    """How many radars gave a wind report (never a number written into the code)."""
    if not vr_nc_path.is_file():
        return 0
    _FILE_TRACKER.record(vr_nc_path, "analysis")
    with _NC_LOCK, nc.Dataset(str(vr_nc_path), "r") as ds:
        md = ds.groups["MetaData"]
        if "stationIdentification" not in md.variables:
            return int(md["height"].size > 0)
        return len({s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in md["stationIdentification"][:]})


class GpuVramMonitor:
    """Samples real nvidia-smi memory.used (MiB) on allowed GPUs only."""

    def __init__(self, gpu_ids: Sequence[int], interval_s: float = 2.0) -> None:
        self.gpu_ids = [int(g) for g in gpu_ids]
        self.interval_s = interval_s
        self.peak_mib: Dict[int, float] = {g: 0.0 for g in self.gpu_ids}
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        from woof_rda.devices import card_numbers_by_smi_index, smi_values_by_card

        # the caller's card numbers, as nvidia-smi knows the cards (index or UUID): card N is not the box's card N
        # when CUDA_VISIBLE_DEVICES is set
        by_smi = card_numbers_by_smi_index(self.gpu_ids)
        idx_arg = ",".join(by_smi)
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "-i", idx_arg, "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
                    text=True, stderr=subprocess.DEVNULL, timeout=30.0,
                )
                for gi, mb in smi_values_by_card(out.strip(), by_smi):
                    if gi in self.peak_mib and mb > self.peak_mib[gi]:
                        self.peak_mib[gi] = mb
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        return {f"gpu{g}_peak_gib": round(mb / 1024.0, 3) for g, mb in self.peak_mib.items()}


def fp32_env(gpu_id: int, mesh_rows: str, cfg: Dict[str, Any], omp_threads: int = 16) -> Dict[str, str]:
    from woof_rda.devices import card_env

    cards = card_env(gpu_id)
    env = os.environ.copy()
    env.update(cards)
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["WOOF_HEX_MESH_ROWS"] = mesh_rows
    for k, v in cfg.get("engine", {}).get("sm120_sm103_fp32_env", {}).items():
        env[str(k)] = str(v)
    return env


_SUBPROC_LOCK = threading.Lock()
_ACTIVE_SUBPROCS: List[subprocess.Popen] = []


def _terminate_active_subprocs() -> None:
    """Terminate all active child forecast processes before removing /dev/shm scratch."""
    with _SUBPROC_LOCK:
        procs = list(_ACTIVE_SUBPROCS)
    for p in procs:
        if p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
    for p in procs:
        if p.poll() is None:
            try:
                p.wait(timeout=5.0)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=3.0)
                except Exception:
                    pass


def run_hrrrv5_gpu(
    gpu_id: int,
    mesh_info: Dict[str, Any],
    cfg: Dict[str, Any],
    init_nc: Path,
    start_mpas: str,
    hours: float,
    hist_min: int,
    out_dir: Path,
    tag: str,
    dt_s: float,
    checkpoint_hours: Optional[float] = None,
    restart_from: Optional[Path] = None,
    da_analysis: Optional[Path] = None,
) -> float:
    t0 = time.time()
    sc = out_dir.parent / f"sc_{tag}"
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(sc, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    eng = cfg["engine"]
    waves_raw = eng.get("waves", "off")
    waves_str = "on" if waves_raw is True else ("off" if waves_raw is False else str(waves_raw))
    py_exe = sys.executable
    cmd = [
        py_exe, "-m", "woof.hex.cli", "forecast",
        "--mesh", mesh_info["mesh_row"],
        "--grid", mesh_info["grid_nc"],
        "--static", mesh_info["static_nc"],
        "--init", str(init_nc),
        "--lbc-dir", mesh_info["lbc_dir"],
        "--start-time", start_mpas,
        "--init-source", tag,
        "--hours", repr(hours),
        "--dt", str(dt_s),
        "--history-every-minutes", str(hist_min),
        "--history-codec", str(eng.get("history_codec", "deflate-fast")),
        "--no-products", "--no-store", "--waves", waves_str,
        "--physics-suite", str(eng.get("physics_suite", "hrrrv5")),
        "--numerics", str(eng.get("numerics", "fast")),
        "--scratch", str(sc),
        "--out", str(out_dir),
    ]
    if checkpoint_hours is not None:
        cmd.extend(["--checkpoint-hours", repr(checkpoint_hours)])
    if restart_from is not None:
        cmd.extend(["--restart-from", str(restart_from)])
    rad_sec = eng.get("radiation_seconds")
    if rad_sec is not None:
        cmd.extend(["--radiation-seconds", str(int(rad_sec))])
    if da_analysis is not None:
        cmd.extend(["--da-analysis", str(da_analysis)])
    log_p = out_dir.parent / f"{tag}.log"
    with log_p.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd, env=fp32_env(gpu_id, mesh_info["mesh_rows_json"], cfg),
            stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
        )
        with _SUBPROC_LOCK:
            _ACTIVE_SUBPROCS.append(proc)
        try:
            rc = proc.wait()
        finally:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=10.0)
                except Exception:
                    try:
                        proc.kill()
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
            with _SUBPROC_LOCK:
                if proc in _ACTIVE_SUBPROCS:
                    _ACTIVE_SUBPROCS.remove(proc)
    shutil.rmtree(sc, ignore_errors=True)
    if rc != 0:
        tail = log_p.read_text(errors="replace")[-1500:]
        raise RuntimeError(f"hrrrv5 forecast {tag} on GPU {gpu_id} FAILED rc={rc}: {tail.splitlines()[-1] if tail.splitlines() else ''}")
    return round(time.time() - t0, 2)


def merge_history_into_init(template_init: Path, hist_nc: Path, out_nc: Path, stamp_mpas: str) -> Path:
    out_nc.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template_init, out_nc)
    with _NC_LOCK, nc.Dataset(str(hist_nc), "r") as dh, nc.Dataset(str(out_nc), "r+") as di:
        for v in dh.variables:
            if v in di.variables and dh[v].shape == di[v].shape and "Time" in dh[v].dimensions:
                di[v][:] = dh[v][:]
        if "xtime" in di.variables:
            di["xtime"][0, :] = np.array(list(stamp_mpas.ljust(64)), dtype="S1")
        di.setncattr("mminlu", "MODIFIED_IGBP_MODIS_NOAH")
    return out_nc


def _mpas_refl_1d(hist_nc: Path, diag_nc: Optional[Path]) -> np.ndarray:
    for p in (diag_nc, hist_nc):
        if p is not None and p.is_file():
            with _NC_LOCK, nc.Dataset(str(p), "r") as ds:
                for k in ("refl10cm_max", "refl10cm_1km_max"):
                    if k in ds.variables:
                        arr = np.asarray(ds[k][0], dtype=np.float64)
                        if np.nanmax(arr) > 0.5:
                            return np.where(np.isfinite(arr), np.maximum(0.0, arr), 0.0)
                if "refl10cm" in ds.variables:
                    arr = np.asarray(ds["refl10cm"][0], dtype=np.float64)
                    a_max = np.nanmax(arr, axis=1) if arr.ndim == 2 else arr
                    if np.nanmax(a_max) > 0.5:
                        return np.where(np.isfinite(a_max), np.maximum(0.0, a_max), 0.0)
    with _NC_LOCK, nc.Dataset(str(hist_nc), "r") as ds:
        rho = np.asarray(ds["rho"][0], dtype=np.float64)
        qr = np.maximum(0.0, np.asarray(ds["qr"][0], dtype=np.float64))
        qs = np.maximum(0.0, np.asarray(ds["qs"][0], dtype=np.float64))
        qg = np.maximum(0.0, np.asarray(ds["qg"][0], dtype=np.float64))
        z_e = 3.63e9 * np.power(rho * qr, 1.75) + 9.80e8 * np.power(rho * qs, 1.75) + 4.33e10 * np.power(rho * qg, 1.75)
        z_max = np.max(z_e, axis=1)
        out = np.where(z_max > 1e-2, 10.0 * np.log10(np.maximum(1e-2, z_max)), 0.0)
        return np.where(np.isfinite(out), np.maximum(0.0, out), 0.0)


def extract_c2_frame(hist_nc: Path, diag_nc: Optional[Path], grid_idx: np.ndarray, shape_2d: Tuple[int, int]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    out["refl10cm_max"] = _mpas_refl_1d(hist_nc, diag_nc)[grid_idx].reshape(shape_2d).astype(np.float32)
    uh = np.zeros(shape_2d, dtype=np.float32)
    mslp = None
    if diag_nc is not None and diag_nc.is_file():
        with _NC_LOCK, nc.Dataset(str(diag_nc), "r") as dd:
            for k in ("updraft_helicity_max", "uh_max_25", "updraft_helicity"):
                if k in dd.variables:
                    uh = np.asarray(dd[k][0], dtype=np.float32)[grid_idx].reshape(shape_2d)
                    break
            if "mslp" in dd.variables:
                mslp = (np.asarray(dd["mslp"][0], dtype=np.float32)[grid_idx] / 100.0).reshape(shape_2d)
    with _NC_LOCK, nc.Dataset(str(hist_nc), "r") as dh:
        t2k = np.asarray(dh["t2m"][0], dtype=np.float64)[grid_idx] if "t2m" in dh.variables else np.full(grid_idx.shape, 288.15)
        out["t2m"] = (t2k - 273.15).reshape(shape_2d).astype(np.float32)
        if "q2" in dh.variables and "surface_pressure" in dh.variables:
            q2 = np.maximum(1e-6, np.asarray(dh["q2"][0], dtype=np.float64)[grid_idx])
            ps = np.asarray(dh["surface_pressure"][0], dtype=np.float64)[grid_idx]
            ev = (q2 * ps) / (0.622 + q2)          # q2 is kg vapour per kg dry air
            ln_e = np.log(np.maximum(1.0, ev) / 611.2)
            out["td2m"] = ((243.5 * ln_e) / (17.67 - ln_e)).reshape(shape_2d).astype(np.float32)
        else:
            out["td2m"] = np.full(shape_2d, np.nan, dtype=np.float32)
        out["u10"] = (np.asarray(dh["u10"][0], dtype=np.float32)[grid_idx].reshape(shape_2d)
                      if "u10" in dh.variables else np.full(shape_2d, np.nan, dtype=np.float32))
        out["v10"] = (np.asarray(dh["v10"][0], dtype=np.float32)[grid_idx].reshape(shape_2d)
                      if "v10" in dh.variables else np.full(shape_2d, np.nan, dtype=np.float32))
        if mslp is None and "surface_pressure" in dh.variables and "ter" in dh.variables:
            ps = np.asarray(dh["surface_pressure"][0], dtype=np.float64)[grid_idx]
            ter = np.asarray(dh["ter"][:], dtype=np.float64)[grid_idx]
            mslp = ((ps * np.exp(9.80665 * ter / (287.0 * np.maximum(240.0, t2k)))) / 100.0).reshape(shape_2d).astype(np.float32)
        out["mslp"] = mslp if mslp is not None else np.full(shape_2d, np.nan, dtype=np.float32)
        out["rainnc"] = (np.asarray(dh["rainnc"][0], dtype=np.float32)[grid_idx].reshape(shape_2d)
                         if "rainnc" in dh.variables else np.zeros(shape_2d, dtype=np.float32))
        out["uh_2to5km"] = uh
    return out


def pack_c2_fields_nc(
    out_nc: Path,
    arm_name: str,
    t0_dt: dt.datetime,
    fc_dir: Path,
    leads: List[int],
    glats: np.ndarray,
    glons: np.ndarray,
    grid_idx: np.ndarray,
    bounds_wesn: str,
    obs_dir: Optional[Path],
    profile_name: str,
    grid_dx_km: float = 3.0,
) -> Path:
    la2, lo2 = np.meshgrid(glats, glons, indexing="ij")
    shape_2d = la2.shape
    frames: List[Dict[str, np.ndarray]] = []
    obs_frames: List[np.ndarray] = []
    leads_ok: List[int] = []
    for lead in leads:
        vt = t0_dt + dt.timedelta(minutes=lead)
        mpas_s = vt.strftime("%Y-%m-%d_%H.%M.%S")
        h_nc = fc_dir / f"history.{mpas_s}.nc"
        if not h_nc.is_file():
            continue
        d_nc = fc_dir / f"diag.{mpas_s}.nc"
        frames.append(extract_c2_frame(h_nc, d_nc if d_nc.is_file() else None, grid_idx, shape_2d))
        leads_ok.append(lead)
        obs_2d = np.full(shape_2d, np.nan, dtype=np.float32)
        if obs_dir is not None:
            tag = vt.strftime("%Y%m%dT%H%MZ")
            for cand in (obs_dir / "mrms_3d_nc" / f"mrms_3d_{tag}.nc", obs_dir / "mrms_comp5m_nc" / f"mrms_comp_{tag}.nc"):
                if cand.is_file():
                    _FILE_TRACKER.record(cand, "verif_panel")
                    with _NC_LOCK, nc.Dataset(str(cand), "r") as dm:
                        mlats = np.asarray(dm["latitude"][:], dtype=np.float64)
                        mlons = np.asarray(dm["longitude"][:], dtype=np.float64)
                        comp = np.asarray(dm["composite_reflectivity"][:], dtype=np.float64)
                    comp = np.where(comp <= -900.0, np.nan, np.where(comp < 0.0, 0.0, comp))
                    if mlats.size > 1 and mlats[0] > mlats[-1]:
                        mlats = mlats[::-1].copy(); comp = comp[::-1, :].copy()
                    if mlons.size > 1 and mlons[0] > mlons[-1]:
                        mlons = mlons[::-1].copy(); comp = comp[:, ::-1].copy()
                    iy = np.clip(np.round((la2 - mlats[0]) / (mlats[1] - mlats[0])).astype(int), 0, comp.shape[0] - 1)
                    ix = np.clip(np.round((lo2 - mlons[0]) / (mlons[1] - mlons[0])).astype(int), 0, comp.shape[1] - 1)
                    obs_2d = comp[iy, ix].astype(np.float32)
                    break
        obs_frames.append(obs_2d)

    out_nc.parent.mkdir(parents=True, exist_ok=True)
    with _NC_LOCK, nc.Dataset(str(out_nc), "w", format="NETCDF4") as ds:
        ds.createDimension("time", len(leads_ok))
        ds.createDimension("lat", len(glats))
        ds.createDimension("lon", len(glons))
        ds.cycle = "c2"
        ds.analysis_t0_utc = t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        ds.domain_bounds_wesn = bounds_wesn
        ds.grid_spacing_km = float(grid_dx_km)
        ds.arm = arm_name
        ds.method_label = f"{METHOD_LABEL} ({profile_name})" if arm_name != "ctrl" else f"Unassimilated Control ({profile_name})"
        ds.physics_suite = "hrrrv5"
        ds.nexrad_only = "true"
        v = ds.createVariable("lead_minutes", "i4", ("time",)); v[:] = np.array(leads_ok, dtype=np.int32)
        v = ds.createVariable("valid_epoch_s", "i8", ("time",))
        v[:] = np.array([int((t0_dt + dt.timedelta(minutes=l)).timestamp()) for l in leads_ok], dtype=np.int64)
        v = ds.createVariable("lat", "f4", ("lat",)); v[:] = glats.astype(np.float32)
        v = ds.createVariable("lon", "f4", ("lon",)); v[:] = glons.astype(np.float32)
        units_map = {
            "refl10cm_max": "dBZ", "uh_2to5km": "m2 s-2",
            "t2m": "degC", "td2m": "degC", "u10": "m s-1", "v10": "m s-1",
            "mslp": "hPa", "rainnc": "mm",
        }
        for k, u in units_map.items():
            var = ds.createVariable(k, "f4", ("time", "lat", "lon"), zlib=True, complevel=3)
            var[:] = np.stack([fr[k] for fr in frames], axis=0).astype(np.float32)
            var.units = u
        vo = ds.createVariable("obs_mrms_refl", "f4", ("time", "lat", "lon"), zlib=True, complevel=3)
        vo[:] = np.stack(obs_frames, axis=0).astype(np.float32)
        vo.units = "dBZ"
    return out_nc


def _stamp_wrfout_public(wrf_nc: Path, t0_mpas: str, public_label: str) -> None:
    check_site_word_guard(public_label, "wrfout public_label")
    with _NC_LOCK, nc.Dataset(str(wrf_nc), "r+") as dw:
        dw.setncattr("SIMULATION_START_DATE", t0_mpas)
        dw.setncattr("START_DATE", t0_mpas)
        for attr in list(dw.ncattrs()):
            val = dw.getncattr(attr)
            if isinstance(val, str) and (
                "model" in attr.lower() or "label" in attr.lower()
                or attr in ("TITLE", "SOURCE")
                or any(p.search(val) for p in FORBIDDEN_PUBLIC_PATTERNS)
            ):
                dw.setncattr(attr, public_label)


def _stamp_lead_minutes_header(png_path: Path, valid_txt: str) -> None:
    """Replace rw_wrfbatch's top-right hour-only F001/F002 badge in the white margin header
    with plain minute lead text (e.g. 'Valid 12/06 20:00Z | +60 min'), never touching the map area."""
    check_site_word_guard(valid_txt, "map header valid_txt")
    im = Image.open(str(png_path)).convert("RGB")
    w, h = im.size
    # rw_wrfbatch places 'Valid MM/DD HHZ | F00X' in the top-right white margin (y=0..42, x=w-340..w)
    if w >= 600 and h >= 400:
        draw = ImageDraw.Draw(im)
        bg = im.getpixel((w - 6, 8))
        draw.rectangle([w - 360, 4, w - 6, 44], fill=bg)
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        except Exception:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), valid_txt, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((w - 18 - tw, 16), valid_txt, fill=(32, 36, 42), font=font)
        im.save(str(png_path))


def temperature_scale_of_the_cycle(
    fc_dirs: Sequence[Path], mesh_grid_nc: Path, wesn: Tuple[float, float, float, float], t0_dt: dt.datetime, leads: Sequence[int],
) -> Optional[str]:
    """The 2 m temperature scale of every map of the cycle, as the renderer takes it: from the coldest to the warmest
    value of all lead times of the forecasts given, inside the map, out to whole 10 F and at least 40 F wide.

    THE BREAKAGE THIS PREVENTS: each lead time is drawn by a program of its own, which chose its own scale: the first
    maps of a run ran from -60 to 120 F and the later ones from 45 to 120 F, so one temperature changed its colour."""
    with _NC_LOCK, nc.Dataset(str(mesh_grid_nc), "r") as g:
        lat = np.degrees(np.asarray(g["latCell"][:], dtype=np.float64))
        lon = (np.degrees(np.asarray(g["lonCell"][:], dtype=np.float64)) + 180.0) % 360.0 - 180.0
    west, east, south, north = wesn
    inside = (lat >= south) & (lat <= north) & ((lon - west) % 360.0 <= (east - west) % 360.0)
    low, high = math.inf, -math.inf
    for d in fc_dirs:
        for lead in leads:
            f = Path(d) / f"history.{t0_dt + dt.timedelta(minutes=int(lead)):%Y-%m-%d_%H.%M.%S}.nc"
            if not f.is_file():
                continue
            with _NC_LOCK, nc.Dataset(str(f), "r") as ds:
                if "t2m" not in ds.variables:
                    continue
                v = np.ma.filled(np.ma.asarray(ds["t2m"][0], dtype=np.float64), np.nan)[inside]
            v = v[np.isfinite(v)]
            if v.size:
                low, high = min(low, float(v.min())), max(high, float(v.max()))
    if low > high:
        return None
    lo, hi = (10 * f((k - 273.15) * 0.18 + 3.2) for f, k in ((math.floor, low), (math.ceil, high)))
    while hi - lo < 40:
        hi, lo = (hi + 10, lo) if (hi - lo) % 20 else (hi, lo - 10)
    return f"2m_temperature={lo}:{hi}:1"


def convert_window(wesn: Tuple[float, float, float, float]) -> str:
    """The converter's window, ``region:LAT,LON,WIDTH_KM,HEIGHT_KM``, that covers the whole map of a latitude and longitude box.

    THE BREAKAGE THIS PREVENTS (13 July 2026, Florida and Georgia): the window was the box measured through its middle. On
    the map the box is wider at the edge nearer the equator and its parallels are bowed, so a white margin of 3 % stood
    on each side and storms ended at it in a straight line."""
    west, east, south, north = wesn
    lat, lon = 0.5 * (south + north), 0.5 * (west + east)
    widest = 0.0 if south < 0.0 < north else min(abs(south), abs(north))
    half = math.radians(0.5 * (east - west))
    bow = 6371.0 * 0.5 * half * half * abs(math.sin(math.radians(lat)) * math.cos(math.radians(lat)))
    width = max(400.0, (east - west) * 111.32 * math.cos(math.radians(widest)) * 1.05)
    height = max(400.0, ((north - south) * 111.32 + 2.0 * bow) * 1.05)
    return f"region:{lat:.4f},{lon:.4f},{width:.1f},{height:.1f}"


def forecast_area_argument(mesh_grid_nc: Path, work: Path) -> List[str]:
    """``--overlays FILE`` for the renderer: the edge of the cells a region's maps draw, the ground past it grey, as on the
    maps of ``woof hex``. Nothing on a globe.

    THE BREAKAGE THIS PREVENTS (13 July 2026, 3 km, Florida and Georgia): the map window is a box, the region a circle whose
    outer seven rows are not drawn, and the corners of the box were white like dry ground.

    The words "outside the line: no forecast" are left out: with them the temperature map's line is too long, and the renderer
    moves its valid time, in whole hours, to a row the minutes are not stamped on (_stamp_lead_minutes_header)."""
    from woof.hex import forecast_area

    with _NC_LOCK:
        area = forecast_area.overlay(mesh_grid_nc)
    if area is None:
        return []
    path = Path(work) / "forecast-area.json"
    path.write_text(json.dumps({"areas": [{k: v for k, v in area.items() if k != "note"}]}) + "\n", encoding="utf-8")
    return ["--overlays", str(path)]


def render_site_products_parallel(
    fc_dir: Path,
    mesh_grid_nc: Path,
    cycle_dir: Path,
    t0_dt: dt.datetime,
    bounds_wesn: str,
    site_leads: List[int],
    site_products: List[Dict[str, str]],
    obs_dir: Optional[Path],
    public_label: str = DEFAULT_PUBLIC_BRAND,
    out_subdir: str = "forecast",
    render_observed_sheets: bool = True,
    also_drawn: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Render site-compliant Native Rust rw_mpas_convert + rw_wrfbatch PNGs under _NC_LOCK (zero forbidden words)."""
    check_site_word_guard(public_label, "render public_label")
    rw_convert = str(resolve_bridge("rw_mpas_convert"))
    rw_batch = str(resolve_bridge("rw_wrfbatch"))

    w_s, e_s, s_s, n_s = [float(x) for x in bounds_wesn.split(",")]
    mpas_window = convert_window((w_s, e_s, s_s, n_s))
    t0_mpas = t0_dt.strftime("%Y-%m-%d_%H:%M:%S")
    t0_hdr = t0_dt.strftime("%Y-%m-%d %H:%MZ")
    pub_root = cycle_dir / "public" / out_subdir
    pub_sheets = cycle_dir / "public" / "sheets"
    if render_observed_sheets:
        pub_sheets.mkdir(parents=True, exist_ok=True)
    tmp_root = cycle_dir / f"_rust_render_tmp_{out_subdir}"
    shutil.rmtree(tmp_root, ignore_errors=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    env = render_env()
    if not env.get("RUSTWX_SCALES"):                   # a scale the user set stays
        scale = temperature_scale_of_the_cycle((fc_dir, *also_drawn), mesh_grid_nc, (w_s, e_s, s_s, n_s), t0_dt, site_leads)
        if scale:
            env["RUSTWX_SCALES"] = scale
    area_argument = forecast_area_argument(Path(mesh_grid_nc), tmp_root)

    def render_one_lead(lead: int) -> Tuple[int, List[Dict[str, Any]], Optional[str]]:
        vt = t0_dt + dt.timedelta(minutes=lead)
        mpas_s = vt.strftime("%Y-%m-%d_%H.%M.%S")
        h_nc = fc_dir / f"history.{mpas_s}.nc"
        if not h_nc.is_file():
            raise MissingDataError(f"MISSING FORECAST FRAME for rendering +{lead} min: {h_nc}")
        lwork = tmp_root / f"f{lead:03d}"
        cf_dir = lwork / "cf"
        cf_dir.mkdir(parents=True, exist_ok=True)
        r1 = subprocess.run([
            rw_convert,
            "--history", str(h_nc), "--mesh", str(mesh_grid_nc),
            "--window", mpas_window,
            "--out-dir", str(cf_dir), "--model-label", public_label, "--clobber",
        ], capture_output=True, text=True, env=env)
        if r1.returncode != 0:
            raise RuntimeError(f"rw_mpas_convert failed at +{lead} min: {r1.stderr[-400:]}")
        wrfouts = sorted(cf_dir.glob("wrfout_d01_*"))
        if not wrfouts:
            raise RuntimeError(f"rw_mpas_convert produced no wrfout at +{lead} min")
        wrf_p = wrfouts[0]
        _stamp_wrfout_public(wrf_p, t0_mpas, public_label)

        unique_slugs = sorted({p["rw_slug"] for p in site_products})
        png_dir = lwork / "png"
        png_dir.mkdir(parents=True, exist_ok=True)
        lead_txt = f"+{lead} min"
        valid_hdr = f"Valid {vt:%m/%d %H:%MZ} | {lead_txt}"
        footer_title = f"{public_label} | Init {t0_hdr} | {lead_txt} (Valid {vt:%H:%MZ})"
        check_site_word_guard(footer_title, f"rw_wrfbatch footer +{lead}m")
        r2 = subprocess.run([
            rw_batch,
            "--store-root", str(cf_dir), "--out-dir", str(png_dir),
            "--bounds", bounds_wesn,
            "--forecast-start", t0_mpas,
            "--products", ",".join(unique_slugs),
            "--source-label", f"{public_label} ({lead_txt})",
            "--footer-title", footer_title,
            "--footer-valid", valid_hdr,
            "--radar-colors", "standard",
            *area_argument,
            str(wrf_p),
        ], capture_output=True, text=True, env=env)
        if r2.returncode != 0:
            raise RuntimeError(f"rw_wrfbatch failed at +{lead} min: {r2.stderr[-400:]}")

        rendered_pngs = sorted(png_dir.rglob("*.png"))
        for rp in rendered_pngs:
            _stamp_lead_minutes_header(rp, valid_hdr)
        slug_to_png: Dict[str, Path] = {}
        for rp in rendered_pngs:
            for sl in unique_slugs:
                if sl in rp.name or sl in str(rp.parent.name):
                    slug_to_png[sl] = rp

        entries: List[Dict[str, Any]] = []
        for spec in site_products:
            prod = spec["product"]
            fld = spec["field"]
            sl = spec["rw_slug"]
            src_png = slug_to_png.get(sl)
            if src_png is None and rendered_pngs:
                src_png = rendered_pngs[0]
            if src_png is None:
                raise RuntimeError(f"rw_wrfbatch produced no PNG for slug={sl} at +{lead} min")
            dest_png = pub_root / f"f{lead:03d}" / f"{fld}.png"
            dest_png.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_png, dest_png)
            rel = str(dest_png.relative_to(cycle_dir / "public")).replace("\\", "/")
            check_site_word_guard(rel, "public PNG path")
            entries.append({
                "product": prod if out_subdir == "forecast" else out_subdir,
                "lead_minutes": lead,
                "lead_label": lead_txt,
                "field": fld,
                "valid_utc": vt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "path": rel,
                "bytes": dest_png.stat().st_size,
            })

        # Observed-radar-beside-forecast comparison sheet at +0 min and +60 min (plain '+60 min', zero 'F001')
        sheet_rel: Optional[str] = None
        if render_observed_sheets and lead in (0, 60) and obs_dir is not None and "composite_reflectivity" in slug_to_png:
            tag = vt.strftime("%Y%m%dT%H%MZ")
            mrms_p = obs_dir / "mrms_3d_nc" / f"mrms_3d_{tag}.nc"
            if mrms_p.is_file():
                _FILE_TRACKER.record(mrms_p, "verif_panel")
                obs_cf = lwork / "obs_cf"
                obs_png_dir = lwork / "obs_png"
                obs_cf.mkdir(parents=True, exist_ok=True)
                obs_png_dir.mkdir(parents=True, exist_ok=True)
                obs_wrf = obs_cf / wrf_p.name
                shutil.copy2(wrf_p, obs_wrf)
                with _NC_LOCK, nc.Dataset(str(mrms_p), "r") as dm:
                    mlats = np.asarray(dm["latitude"][:], dtype=np.float64)
                    mlons = np.asarray(dm["longitude"][:], dtype=np.float64)
                    comp = np.asarray(dm["composite_reflectivity"][:], dtype=np.float64)
                comp = np.where(comp <= -900.0, np.nan, np.where(comp < 0.0, 0.0, comp))
                if mlats.size > 1 and mlats[0] > mlats[-1]:
                    mlats = mlats[::-1].copy(); comp = comp[::-1, :].copy()
                if mlons.size > 1 and mlons[0] > mlons[-1]:
                    mlons = mlons[::-1].copy(); comp = comp[:, ::-1].copy()
                with _NC_LOCK, nc.Dataset(str(obs_wrf), "r+") as dw:
                    wlat = np.asarray(dw["XLAT"][0], dtype=np.float64)
                    wlon = np.asarray(dw["XLONG"][0], dtype=np.float64)
                    iy = np.clip(np.round((wlat - mlats[0]) / (mlats[1] - mlats[0])).astype(int), 0, comp.shape[0] - 1)
                    ix = np.clip(np.round((wlon - mlons[0]) / (mlons[1] - mlons[0])).astype(int), 0, comp.shape[1] - 1)
                    inb = (wlat >= mlats[0]) & (wlat <= mlats[-1]) & (wlon >= mlons[0]) & (wlon <= mlons[-1])
                    mw = np.where(inb & np.isfinite(comp[iy, ix]), comp[iy, ix], 0.0).astype(np.float32)
                    if "REFD_MAX" in dw.variables:
                        dw["REFD_MAX"][0] = mw
                    if "REFL_10CM" in dw.variables:
                        dw["REFL_10CM"][0, :, :, :] = mw[None, :, :]
                _stamp_wrfout_public(obs_wrf, t0_mpas, "Observed Radar (1 km)")
                obs_valid_hdr = f"Observed {vt:%m/%d %H:%MZ} | {lead_txt}"
                obs_footer = f"Observed Radar (1 km) | Init {t0_hdr} | {lead_txt} (Valid {vt:%H:%MZ})"
                check_site_word_guard(obs_footer, f"observed footer +{lead}m")
                r_obs = subprocess.run([
                    rw_batch,
                    "--store-root", str(obs_cf), "--out-dir", str(obs_png_dir),
                    "--bounds", bounds_wesn,
                    "--forecast-start", t0_mpas,
                    "--products", "composite_reflectivity",
                    "--source-label", f"Observed Radar ({lead_txt})",
                    "--footer-title", obs_footer,
                    "--footer-valid", obs_valid_hdr,
                    "--radar-colors", "standard",
                    str(obs_wrf),
                ], capture_output=True, text=True, env=env)
                obs_pngs = sorted(obs_png_dir.rglob("*.png")) if r_obs.returncode == 0 else []
                if obs_pngs:
                    _stamp_lead_minutes_header(obs_pngs[0], obs_valid_hdr)
                    im_obs = Image.open(str(obs_pngs[0])).convert("RGB")
                    im_fc = Image.open(str(slug_to_png["composite_reflectivity"])).convert("RGB")
                    w_t = min(im_obs.width, im_fc.width)
                    h_t = min(im_obs.height, im_fc.height)
                    im_obs = im_obs.resize((w_t, h_t), Image.Resampling.LANCZOS)
                    im_fc = im_fc.resize((w_t, h_t), Image.Resampling.LANCZOS)
                    hdr_h, lbl_h, pad = 50, 38, 12
                    canvas = Image.new("RGB", (2 * w_t + 3 * pad, hdr_h + lbl_h + h_t + 2 * pad), (16, 20, 26))
                    draw = ImageDraw.Draw(canvas)
                    try:
                        f_t = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
                        f_l = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
                    except Exception:
                        f_t = f_l = ImageFont.load_default()
                    banner = f"{public_label} | Init {t0_hdr} | {lead_txt} (Valid {vt:%H:%MZ})"
                    check_site_word_guard(banner, f"observed sheet banner +{lead}m")
                    draw.text((pad, 13), banner, fill=(242, 246, 252), font=f_t)
                    draw.text((pad + 4, hdr_h + 6), f"Observed Radar (1 km) | {lead_txt}", fill=(255, 224, 130), font=f_l)
                    draw.text((2 * pad + w_t + 4, hdr_h + 6), f"{public_label} (Composite Reflectivity) | {lead_txt}", fill=(255, 224, 130), font=f_l)
                    canvas.paste(im_obs, (pad, hdr_h + lbl_h))
                    canvas.paste(im_fc, (2 * pad + w_t, hdr_h + lbl_h))
                    sheet_p = pub_sheets / f"observed_vs_forecast_f{lead:03d}.png"
                    canvas.save(str(sheet_p))
                    sheet_rel = str(sheet_p.relative_to(cycle_dir / "public")).replace("\\", "/")
                    check_site_word_guard(sheet_rel, "observed sheet path")
        return lead, entries, sheet_rel

    all_entries: List[Dict[str, Any]] = []
    sheets: List[str] = []
    with cf.ThreadPoolExecutor(max_workers=min(max(1, len(site_leads)), 6)) as ex:
        for _lead, ents, sh in ex.map(render_one_lead, site_leads):
            all_entries.extend(ents)
            if sh:
                sheets.append(sh)
    shutil.rmtree(tmp_root, ignore_errors=True)
    return {"products": all_entries, "observed_vs_forecast_sheets": sorted(sheets)}


def write_status_files(
    out_dir: Path,
    cycle_id: str,
    t0_dt: dt.datetime,
    stage: str,
    stage_timings: Dict[str, Any],
    obs_counts: Dict[str, int],
    start_source_desc: str,
    done: bool,
    public_label: str = DEFAULT_PUBLIC_BRAND,
    forecast_ready_utc: Optional[str] = None,
    measured_cycle_s: Optional[float] = None,
    failure_reason: Optional[str] = None,
    notes: Optional[Sequence[str]] = None,
) -> None:
    """Write site-compliant status.json (checked by extended word guard) + owner/status_internal.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    now_iso = utc_now_iso()
    eta_iso = (
        (dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=measured_cycle_s)).strftime("%Y-%m-%dT%H:%M:%SZ")
        if (done and measured_cycle_s is not None) else None
    )
    status_public: Dict[str, Any] = {
        "schema": "rapid-update-forecast-status/2",
        "product": public_label,
        "cycle_id": cycle_id,
        "valid_time": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_utc": now_iso,
        "stage": stage,
        "cycle_complete": bool(done),
        "forecast_ready_utc": forecast_ready_utc,
        "eta_next_forecast_utc": eta_iso,
        "start_analysis_source": start_source_desc,
        "assimilated_observations": [
            {"key": "radar_reflectivity", "label": "Radar reflectivity", "count": int(obs_counts.get("radar_z", 0))},
            {"key": "radar_radial_velocity", "label": "Radar radial velocity", "count": int(obs_counts.get("radar_vr", 0))},
            {"key": "surface_stations", "label": "Surface weather stations", "count": int(obs_counts.get("asos", 0))},
        ],
        "unavailable_observations": [
            {"key": "satellite_ir", "label": "Geostationary infrared", "reason": "Not included in this forecast service"},
            {"key": "lightning", "label": "Lightning flash extent", "reason": "Not included in this forecast service"},
        ],
    }
    if failure_reason is not None:
        status_public["failure_reason"] = sanitize_public_failure_reason(failure_reason)
    if notes:
        status_public["notes"] = list(notes)
    pub_txt = json.dumps(status_public, indent=2) + "\n"
    check_site_word_guard(pub_txt, "status.json")
    (out_dir / "status.json").write_text(pub_txt, encoding="utf-8")

    owner_dir = out_dir / "owner"
    owner_dir.mkdir(parents=True, exist_ok=True)
    status_owner: Dict[str, Any] = {
        "schema": "woof-nowcast-owner-status/2",
        "method": METHOD_LABEL,
        "cycle_id": cycle_id,
        "valid_time": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "updated_utc": now_iso,
        "stage": stage,
        "cycle_complete": bool(done),
        "forecast_ready_utc": forecast_ready_utc,
        "stage_timings": stage_timings,
        "nexrad_only": True,
        "mrms_files_opened_analysis": _FILE_TRACKER.mrms_files_analysis(),
        "mrms_files_opened_verif_panel": _FILE_TRACKER.mrms_files_verif_panel(),
        "obs_counts": obs_counts,
    }
    if failure_reason is not None:
        status_owner["failure_reason"] = failure_reason
    (owner_dir / "status_internal.json").write_text(json.dumps(status_owner, indent=2) + "\n", encoding="utf-8")



def prune_old_warm_states(out_dir: Path, keep_n: int) -> List[str]:
    """Prune heavy ~4.4 GB warm-restart files from completed cycles older than the newest keep_n cycles,
    while preserving compact fields/, public/, owner/, cycle_receipt.json, and done.json."""
    if keep_n <= 0:
        return []
    cycles_root = out_dir / "cycles"
    if not cycles_root.is_dir():
        return []
    done_dirs = sorted([d for d in cycles_root.iterdir() if d.is_dir() and (d / "done.json").is_file()])
    if len(done_dirs) <= keep_n:
        return []
    # Never delete any anchor_init.nc or checkpoint path still referenced by a kept cycle's warm_state.json.
    protected: set[Path] = set()
    for keep_dir in done_dirs[-keep_n:]:
        ws_p = keep_dir / "warm_state.json"
        if ws_p.is_file():
            try:
                ws = json.loads(ws_p.read_text(encoding="utf-8"))
                for k in ("anchor_init_nc", "control_init_nc", "restart_checkpoint_pkl", "ctrl_restart_checkpoint_pkl", "analysis_t0_nc"):
                    v = ws.get(k)
                    if v:
                        protected.add(Path(v).resolve())
            except Exception:
                pass
    pruned: List[str] = []
    heavy_names = (
        "restart_checkpoint.pkl", "restart_checkpoint.pkl.json",
        "ctrl_restart_checkpoint.pkl", "ctrl_restart_checkpoint.pkl.json",
        "analysis_t0.nc", "anchor_init.nc",
    )
    for old_dir in done_dirs[:-keep_n]:
        removed_any = False
        for hn in heavy_names:
            hp = old_dir / hn
            if hp.is_file():
                if hp.resolve() in protected:
                    continue
                try:
                    hp.unlink()
                    removed_any = True
                except Exception:
                    pass
        if removed_any:
            pruned.append(old_dir.name)
    return pruned


def run_control_continuing_gpu(
    ctrl_gpu: int,
    mesh_info: Dict[str, Any],
    cfg: Dict[str, Any],
    anchor_init_nc: Path,
    orig_start_mpas: str,
    t0_hours_from_anchor: float,
    total_hours_from_anchor: float,
    common_hist_min: int,
    ctrl_fc_dir: Path,
    dt_4d: float,
    profile: str,
    prev_ctrl_ckpt: Optional[Path] = None,
    save_ctrl_ckpt_to: Optional[Path] = None,
) -> float:
    """Run unassimilated control without growing from cold anchor every warm cycle.
    Advances to T0 (restarting from prev_ctrl_ckpt if available, saving a fresh checkpoint at T0),
    then runs the +2h verification forecast from that T0 checkpoint (constant ~2.25h wall time forever)."""
    t0 = time.time()
    step1_dir = ctrl_fc_dir.parent / "ctrl_step_to_t0"
    # Step A: Advance control to T0 and emit checkpoint at T0
    run_hrrrv5_gpu(
        ctrl_gpu, mesh_info, cfg, anchor_init_nc, orig_start_mpas, t0_hours_from_anchor,
        common_hist_min, step1_dir, f"fast_ctrl_to_t0_{profile}", dt_4d,
        checkpoint_hours=t0_hours_from_anchor, restart_from=prev_ctrl_ckpt,
    )
    cks = sorted(step1_dir.glob("checkpoint.*.pkl"))
    if not cks:
        raise RuntimeError(f"Missing control checkpoint in {step1_dir}")
    ctrl_ckpt_t0 = ctrl_fc_dir.parent / "ctrl_ckpt_t0.pkl"
    shutil.move(str(cks[0]), str(ctrl_ckpt_t0))
    if cks[0].with_suffix(".pkl.json").is_file():
        shutil.move(str(cks[0].with_suffix(".pkl.json")), str(ctrl_ckpt_t0.with_suffix(".pkl.json")))
    # Keep T0 history file from step1_dir so +0m is present in ctrl_fc_dir
    h_t0_cands = sorted(step1_dir.glob("history.*.nc"))
    h_t0_saved = None
    if h_t0_cands:
        h_t0_saved = ctrl_fc_dir.parent / h_t0_cands[-1].name
        shutil.copy2(h_t0_cands[-1], h_t0_saved)
    shutil.rmtree(step1_dir, ignore_errors=True)

    # Step B: Advance +2h from ctrl_ckpt_t0
    run_hrrrv5_gpu(
        ctrl_gpu, mesh_info, cfg, anchor_init_nc, orig_start_mpas, total_hours_from_anchor,
        common_hist_min, ctrl_fc_dir, f"fast_ctrl_fc2h_{profile}", dt_4d,
        checkpoint_hours=None, restart_from=ctrl_ckpt_t0,
    )
    if h_t0_saved is not None and h_t0_saved.is_file():
        dst_t0 = ctrl_fc_dir / h_t0_saved.name
        if not dst_t0.is_file():
            shutil.copy2(h_t0_saved, dst_t0)
        h_t0_saved.unlink(missing_ok=True)
    if save_ctrl_ckpt_to is not None:
        save_ctrl_ckpt_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ctrl_ckpt_t0, save_ctrl_ckpt_to)
        if ctrl_ckpt_t0.with_suffix(".pkl.json").is_file():
            shutil.copy2(ctrl_ckpt_t0.with_suffix(".pkl.json"), save_ctrl_ckpt_to.with_suffix(".pkl.json"))
    ctrl_ckpt_t0.unlink(missing_ok=True)
    ctrl_ckpt_t0.with_suffix(".pkl.json").unlink(missing_ok=True)
    return round(time.time() - t0, 2)


def slots_read_elsewhere(n_slots: int, read_before: bool, last: bool) -> set:
    """The window's slots whose sweeps another analysis reads: the first when an analysis stands at the window's start, the last
    when the T0 analysis follows. Sweeps read three times pull three times as hard as their error allows."""
    return ({0} if read_before else set()) | ({n_slots - 1} if last else set())


def grid_if_weighed(grid: Any, w_z: float, w_comp: float) -> Any:
    """The grid at the window's end for the window's water analysis, if the recipe gives it weight. With weight 0 it must not be
    handed on: as a map of deep storms alone it doubles the spread of snow and holds graupel back everywhere else, and the start
    of 20 Aug 2026 got 18.5 Mt of snow from it (5.0 Mt before, 5.3 without the grid)."""
    return grid if w_z > 0.0 or w_comp > 0.0 else None


def control_start(warm_state: Optional[Dict[str, Any]], init_nc: Path) -> Tuple[Optional[Path], str]:
    """The start file of the forecast without reports: the first cycle's own, carried from cycle to cycle. ``anchor_init_nc`` of a
    warm state is the first analysis, so a control begun from it holds the reports it is meant to leave out."""
    if warm_state is None:
        return init_nc, ""
    kept = warm_state.get("control_init_nc")
    if kept and Path(kept).is_file():
        return Path(kept), ""
    return None, "No comparison forecast without the reports was made: the file the first cycle started from is gone."


def load_warm_start_state(warm_start_arg: Path) -> Dict[str, Any]:
    """Load warm_state.json from either a cycle directory or a parent out_dir containing checkpoint.json."""
    if not warm_start_arg.exists():
        raise MissingDataError(f"MISSING WARM-START PATH: {warm_start_arg}")
    ws_path = warm_start_arg / "warm_state.json"
    if not ws_path.is_file():
        ckpt_json = warm_start_arg / "checkpoint.json"
        if ckpt_json.is_file():
            doc = json.loads(ckpt_json.read_text(encoding="utf-8"))
            if "last_warm_state_path" in doc:
                ws_path = Path(doc["last_warm_state_path"])
            elif "last_cycle_dir" in doc:
                ws_path = Path(doc["last_cycle_dir"]) / "warm_state.json"
    if not ws_path.is_file():
        raise MissingDataError(
            f"MISSING WARM-START STATE [warm_state.json]: not found under {warm_start_arg} "
            "(previous cycle must run with --checkpoint-mode warm)"
        )
    state = json.loads(ws_path.read_text(encoding="utf-8"))
    for k in ("valid_time_utc", "anchor_start_utc", "anchor_init_nc", "analysis_t0_nc", "restart_checkpoint_pkl"):
        if k not in state or not state[k]:
            raise MissingDataError(f"INCOMPLETE warm_state.json ({ws_path}): missing '{k}'")
    for k in ("anchor_init_nc", "analysis_t0_nc", "restart_checkpoint_pkl"):
        assert_file_exists(Path(state[k]), f"warm_start.{k}")
    return state


def build_arg_parser() -> argparse.ArgumentParser:
    ap = _SingleLineArgumentParser(description="WOOF-RDA fast engine cycle runner")
    default_cfg = CONFIGS_DIR / "fast_2026-12-07.yaml"
    ap.add_argument("--config", type=Path, default=default_cfg)
    ap.add_argument("--profile", choices=("3km", "2km"), default="3km")
    ap.add_argument("--start", type=str, default="2026-12-06T19:00:00Z", help="Analysis valid time UTC ISO or 'now'")
    ap.add_argument("--center", type=str, default="33.17,-86.77", help="Domain center LAT,LON (lower-48 CONUS only)")
    ap.add_argument("--bounds", type=str, default="-92.2,-81.3,29.5,36.9", help="Verification/render bounds W,E,S,N")
    ap.add_argument("--mesh-receipt", type=Path, default=None, help="JSON receipt containing mesh_row, grid_nc, static_nc, init_nc, lbc_dir, mesh_rows_json")
    ap.add_argument("--obs-dir", type=Path, default=None, help="Offline/cached NetCDF4 observation root")
    ap.add_argument("--live", action="store_true", help="Stream real live Level-II chunks from s3://unidata-nexrad-level2-chunks/ + live surface obs")
    ap.add_argument("--live-duration-sec", type=float, default=20.0, help="Live chunk collection duration in seconds")
    ap.add_argument("--dry-run-ingest", action="store_true", help="With --live, collect and build live cycle obs + latency receipt, then exit rc 0 without GPU work")
    ap.add_argument("--live-probe", action="store_true", help="Run a 20s live AWS Level-II chunk latency probe alongside --obs-dir replay")
    ap.add_argument("--warm-start", type=Path, default=None, help="Prior cycle dir (or out_dir with checkpoint.json) for true 15-min warm-start cycling")
    ap.add_argument("--checkpoint-mode", choices=("warm", "cold", "none"), default="warm", help="Save warm restart checkpoint (warm) or omit 4.5 GB checkpoint files (cold/none)")
    ap.add_argument("--cold-window-min", type=int, default=None, help="Cold-start assimilation lookback minutes (default from YAML: 60; set 30 to cold-start at :30 from :00 init)")
    ap.add_argument("--gpus", type=str, default="0,1", help="Comma-separated GPU IDs (e.g. '0,1' for 2-card or '0' for 1-card)")
    ap.add_argument("--min-vram-gib", type=float, default=None, help="Override upfront minimum free VRAM gate (GiB)")
    ap.add_argument("--max-vram-gib", type=float, default=None, help="Optional CuPy memory pool cap in GiB")
    ap.add_argument("--public-label", type=str, default=None, help="Customer-facing product label (default: 'Rapid-Update Forecast')")
    ap.add_argument("--skip-ctrl", action="store_true", help="Skip parallel unassimilated control forecast on 2nd GPU")
    ap.add_argument("--no-control-maps", action="store_true", help="Skip rendering control forecast PNG maps (sets control_maps: null)")
    ap.add_argument("--keep-warm-states", type=int, default=2, help="Keep newest N cycles warm restart files; prune older heavy checkpoints (0 = keep all)")
    ap.add_argument("--skip-render", action="store_true", help="Skip PNG rendering (for fast scoring benchmarks)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Cycle output root directory")
    return ap


def run_cycle(args: argparse.Namespace) -> int:
    _FILE_TRACKER.reset()
    _FILE_TRACKER.install_audit_hook()
    _FILE_TRACKER.set_phase("analysis")

    t_wall_all = time.time()
    assert_file_exists(args.config, "frozen_config")
    from woof_rda.config import verify_config_sha256
    verify_config_sha256(args.config, strict_builtin=True)
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    prof = cfg["mesh_profiles"]["profiles"][args.profile]
    slv = cfg["solver"]
    sa_cfg = slv["stage_a"]
    sb_cfg = slv["stage_b"]
    p2a_cfg = slv["polish_2a"]
    p2c_cfg = slv["polish_2c_asos"]
    p2b_cfg = slv["polish_2b"]
    write_limits = slv.get("write_limits")

    public_label = args.public_label or str(cfg.get("public_product_label", DEFAULT_PUBLIC_BRAND))
    check_site_word_guard(public_label, "--public-label")

    # 1. Parse & validate domain (center + all 4 corners inside lower-48 CONUS + at least 1 WSR-88D radar)
    c_lat, c_lon = parse_center_latlon(args.center)
    bounds_tuple = parse_bounds_wesn(args.bounds)
    covering_radars = assert_conus_domain_and_radars(c_lat, c_lon, bounds_tuple, cfg)

    # 2. Parse start time
    t0_dt, is_now = parse_start_time(args.start)
    cycle_id = f"c_{t0_dt:%Y%m%dT%H%MZ}"
    out_dir = args.out_dir

    # Fast path for --live --dry-run-ingest (real live CONUS chunk stream smoke test, zero GPU required)
    if args.live and args.dry_run_ingest:
        from woof_rda.obs.build_cycle_obs import collect_live_cycle_obs
        live_obs_dir = out_dir / "live_obs" / cycle_id
        try:
            rec = collect_live_cycle_obs(
                t0_dt=t0_dt,
                bounds_wesn=bounds_tuple,
                out_dir=live_obs_dir,
                window_min=int(prof["warm_cadence_min"]),
                cadence_min=int(prof["warm_cadence_min"]),
                chunk_duration_sec=float(args.live_duration_sec),
            )
        except MissingDataError:
            raise
        except Exception as exc:
            raise MissingDataError(f"LIVE INGEST FAILED: {exc}") from exc
        print(
            f"[fast] LIVE INGEST COMPLETE: {rec['total_chunks_decoded']} chunks "
            f"({rec['live_arriving_chunks']} live arriving, median={rec['live_arriving_latency_s'].get('median')}s) -> {live_obs_dir}",
            flush=True,
        )
        return EXIT_OK

    # 3. Fail-first validation before touching GPUs or creating scratch.
    # 3a. WOOF's hex engine carries the strided-RK kernels
    hexcore_info = verify_pinned_hexcore(cfg)

    # 3b. Native Rust bridges (only required when rendering maps)
    if not args.skip_render:
        resolve_bridge("rw_mpas_convert")
        resolve_bridge("rw_wrfbatch")

    # 3c. Mesh receipt + required mesh/LBC files
    if args.mesh_receipt is None:
        raise MissingDataError("MISSING REQUIRED INPUT [mesh_receipt]: pass --mesh-receipt PATH")
    assert_file_exists(args.mesh_receipt, "mesh_receipt")
    mesh_info = json.loads(args.mesh_receipt.read_text(encoding="utf-8"))
    for k in ("mesh_row", "grid_nc", "static_nc", "init_nc", "mesh_rows_json", "lbc_dir"):
        if k not in mesh_info:
            raise MissingDataError(f"MISSING KEY '{k}' in mesh receipt: {args.mesh_receipt}")
    for k in ("grid_nc", "static_nc", "init_nc", "mesh_rows_json"):
        assert_file_exists(Path(mesh_info[k]), f"mesh.{k}")
    assert_dir_has_files(Path(mesh_info["lbc_dir"]), "lbc.*.nc", "mesh.lbc_dir")

    if not args.live and args.obs_dir is None:
        raise MissingDataError("MISSING REQUIRED OBSERVATION SOURCE: specify either --obs-dir PATH or --live")

    # 3d. Warm-start vs Cold-start window resolution + strict xtime check
    warm_state: Optional[Dict[str, Any]] = None
    is_warm = args.warm_start is not None
    if is_warm:
        warm_state = load_warm_start_state(args.warm_start)
        t_prev_dt = dt.datetime.fromisoformat(warm_state["valid_time_utc"].replace("Z", "+00:00")).astimezone(dt.timezone.utc)
        anchor_start_dt = dt.datetime.fromisoformat(warm_state["anchor_start_utc"].replace("Z", "+00:00")).astimezone(dt.timezone.utc)
        delta_min = int(round((t0_dt - t_prev_dt).total_seconds() / 60.0))
        if delta_min not in (15, 30):
            raise RefusedInputError(
                f"WARM-START CADENCE MISMATCH: T0 ({t0_dt:%Y-%m-%dT%H:%M:%SZ}) - T_prev ({t_prev_dt:%Y-%m-%dT%H:%M:%SZ}) "
                f"= {delta_min} min (expected 15 or 30 min)"
            )
        prev_an_nc = Path(warm_state["analysis_t0_nc"])
        assert_xtime_matches(prev_an_nc, t_prev_dt, "warm_start.analysis_t0_nc")
        t_start_window = t_prev_dt
        cycle_min = delta_min
        n_cycles = 1
        start_source_desc = f"Prior rapid-update analysis ({t_prev_dt:%Y-%m-%d %H:%MZ})"
    else:
        cold_window_min = int(args.cold_window_min if args.cold_window_min is not None else prof["default_cold_window_min"])
        cycle_min = int(prof["cold_cadence_min"])
        if cold_window_min <= 0 or cold_window_min % cycle_min != 0:
            raise RefusedInputError(
                f"INVALID --cold-window-min {cold_window_min}: must be a positive multiple of {cycle_min} min"
            )
        n_cycles = cold_window_min // cycle_min
        t_start_window = t0_dt - dt.timedelta(minutes=cold_window_min)
        anchor_start_dt = t_start_window
        assert_xtime_matches(Path(mesh_info["init_nc"]), t_start_window, "mesh.init_nc")
        prefix = "Latest national hourly analysis" if is_now else "National hourly analysis"
        start_source_desc = f"{prefix} ({t_start_window:%Y-%m-%d %H:%MZ})"
    check_site_word_guard(start_source_desc, "start_analysis_source")
    fc_hours = float(cfg["cycling"]["forecast_hours"])
    require_boundary_files(Path(mesh_info["lbc_dir"]), t_start_window, t0_dt + dt.timedelta(hours=fc_hours))

    # 3e. Validate offline obs upfront (if --obs-dir provided)
    obs_dir = args.obs_dir
    if obs_dir is not None:
        for c_idx in range(n_cycles):
            tb = t_start_window + dt.timedelta(minutes=c_idx * cycle_min)
            te = tb + dt.timedelta(minutes=cycle_min)
            wname = f"w{cycle_min}_{tb:%H%M}_{te:%H%M}Z"
            wdir = obs_dir / wname
            assert_file_exists(wdir / "radar_z.nc4", f"obs.{wname}.radar_z")
            assert_file_exists(wdir / "radar_vr.nc4", f"obs.{wname}.radar_vr")
            for name in ("radar_z.nc4", "radar_vr.nc4"):
                refuse_radar_of_another_day(wdir / name, tb, te)
        stations_or_none(obs_dir, t0_dt, t_start_window)

    # 3f. Parse GPUs & enforce upfront VRAM gate (exit code 5 on failure)
    try:
        gpu_list = [int(x.strip()) for x in args.gpus.split(",") if x.strip()]
    except Exception as exc:
        raise RefusedInputError(f"INVALID --gpus '{args.gpus}': {exc}") from exc
    if not gpu_list:
        raise RefusedInputError("INVALID --gpus: at least one GPU ID is required")
    free_vram_init = check_gpu_vram_upfront(
        gpu_list, cfg,
        min_vram_gib_override=args.min_vram_gib,
        max_vram_gib=args.max_vram_gib,
        skip_ctrl=args.skip_ctrl,
    )
    da_gpu = gpu_list[0]
    ctrl_gpu = gpu_list[1] if len(gpu_list) > 1 else None

    # 4. Take exclusive non-blocking overlap locks before mutating out_dir/status.json or /dev/shm.
    lock = CycleOverlapLock(out_dir, cycle_id)
    lock.acquire()

    cycle_dir = out_dir / "cycles" / cycle_id
    _shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir())
    _out_tag = hashlib.sha256(str(out_dir.resolve()).encode("utf-8")).hexdigest()[:10]
    shm_run = _shm_base / f"woof_rda_fast_{cycle_id}_{_out_tag}"
    vram_mon: Optional[GpuVramMonitor] = None
    ctrl_exec: Optional[cf.ThreadPoolExecutor] = None
    stage_timings: Dict[str, Any] = {}
    obs_counts: Dict[str, int] = {
        "radar_z": 0, "radar_vr": 0, "radar_sites_active": 0, "asos": 0,
    }

    try:
        cycle_dir.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(shm_run, ignore_errors=True)
        shm_run.mkdir(parents=True, exist_ok=True)

        # Set CUDA_VISIBLE_DEVICES to da_gpu before importing cupy in this process.
        from woof_rda.devices import card_id

        os.environ["CUDA_VISIBLE_DEVICES"] = card_id(da_gpu)
        import cupy as cp
        if args.max_vram_gib is not None:
            cap_bytes = int(args.max_vram_gib * (1024 ** 3))
            cp.get_default_memory_pool().set_limit(size=cap_bytes)
            print(f"[fast] Applied --max-vram-gib={args.max_vram_gib} ({cap_bytes:,} bytes)", flush=True)

        from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry
        from woof_rda.engines.fast.multi_radar_obs_gpu import (
            build_mpas_kdtree,
            load_nexrad_3d_as_mrms_grid,
            load_nexrad_window_slots,
            reports_used,
        )
        from woof_rda.engines.fast.nl4dvar_solver_gpu import (
            NL4DVarConfig,
            apply_meso_asos_dual_3dvar,
            load_bg_state_gpu,
            solve_nl4dvar_window,
            write_nl4dvar_analysis_to_init,
        )
        from woof_rda.obs.stream_nexrad_chunks import run_live_stream_benchmark

        vram_mon = GpuVramMonitor(gpu_list, interval_s=1.5)
        vram_mon.start()

        def record_stage(name: str, t0_s: float, extra: Optional[Dict[str, Any]] = None) -> float:
            dur = round(time.time() - t0_s, 2)
            rec: Dict[str, Any] = {"wall_s": dur, "completed_utc": utc_now_iso()}
            if extra:
                rec.update(extra)
            stage_timings[name] = rec
            return dur

        # 5. Stage 1: Radar Ingest (real --live chunk collection or --live-probe + cached obs)
        t_ing = time.time()
        write_status_files(
            out_dir, cycle_id, t0_dt, "radar_ingest", stage_timings, obs_counts,
            start_source_desc, done=False, public_label=public_label,
        )
        live_probe_summary: Optional[Dict[str, Any]] = None
        live_bandwidth_mb = 0.0
        if args.live and obs_dir is None:
            from woof_rda.obs.build_cycle_obs import collect_live_cycle_obs
            live_obs_dir = out_dir / "live_obs" / cycle_id
            try:
                live_rec = collect_live_cycle_obs(
                    t0_dt=t0_dt,
                    bounds_wesn=bounds_tuple,
                    out_dir=live_obs_dir,
                    window_min=n_cycles * cycle_min,
                    cadence_min=cycle_min,
                    chunk_duration_sec=float(args.live_duration_sec),
                )
            except MissingDataError:
                raise
            except Exception as exc:
                raise MissingDataError(f"LIVE INGEST FAILED: {exc}") from exc
            obs_dir = live_obs_dir
            live_bandwidth_mb = float(live_rec.get("bandwidth_mb", 0.0))
            live_probe_summary = live_rec
        elif args.live_probe:
            probe_sites = [c[0] for c in covering_radars[:9]]
            probe_dir = out_dir / "live_radar_probe"
            probe_receipt = run_live_stream_benchmark(
                sites=probe_sites, out_dir=probe_dir,
                duration_sec=float(args.live_duration_sec), poll_interval_sec=2.0, workers=24,
            )
            chunk_bytes = sum(
                r.get("size_bytes", 0)
                for r in probe_receipt.get("live_arriving_chunks", []) + probe_receipt.get("initial_snapshot_chunks", [])
            )
            live_bandwidth_mb = round(chunk_bytes / 1e6, 3)
            live_probe_summary = {
                "sites": probe_sites,
                "bandwidth_mb": live_bandwidth_mb,
                "live_arriving_summary": probe_receipt.get("live_arriving_summary", {}),
                "receipt_path": str(probe_dir / "live_chunk_latency_receipt.json"),
            }
        radar_ingest_s = record_stage("radar_ingest", t_ing, {"live_bandwidth_mb": live_bandwidth_mb})

        assert obs_dir is not None
        asos_train_p = stations_or_none(obs_dir, t0_dt, t_start_window)
        if asos_train_p is not None:
            _FILE_TRACKER.record(asos_train_p, "analysis")

        # 6. Stage 2: Prep GPU Geometry + Start Parallel Control on GPU 2 (if 2 cards)
        t_prep = time.time()
        write_status_files(
            out_dir, cycle_id, t0_dt, "prep_geometry", stage_timings, obs_counts,
            start_source_desc, done=False, public_label=public_label,
        )
        anchor_init_nc = Path(warm_state["anchor_init_nc"]) if warm_state is not None else Path(mesh_info["init_nc"])
        start_bg_nc = Path(warm_state["analysis_t0_nc"]) if warm_state is not None else anchor_init_nc
        geom = MpasGpuGeometry.from_mpas_nc(str(anchor_init_nc))
        tree = build_mpas_kdtree(geom)
        prep_s = record_stage("prep", t_prep, {"nCells": geom.nCells, "nVert": geom.nVert, "profile": args.profile, "warm_start": is_warm})

        common_hist_min = int(cfg["cycling"]["history_every_minutes"])
        dt_4d = float(prof["dt_s"])
        lookback_s = float(cfg["observations"]["radar_lookback_sec"])
        orig_start_mpas = anchor_start_dt.strftime("%Y-%m-%d_%H:%M:%S")
        total_hours_from_anchor = ((t0_dt - anchor_start_dt).total_seconds() / 3600.0) + fc_hours

        ctrl_fc_dir = shm_run / "ctrl_fc"
        ctrl_fut = None
        prev_ctrl_ckpt = None
        if warm_state is not None and warm_state.get("ctrl_restart_checkpoint_pkl"):
            _pcc = Path(warm_state["ctrl_restart_checkpoint_pkl"])
            if _pcc.is_file():
                prev_ctrl_ckpt = _pcc
        ctrl_ckpt_save = (cycle_dir / "ctrl_restart_checkpoint.pkl") if (args.checkpoint_mode == "warm") else None
        t0_hours_from_anchor = (t0_dt - anchor_start_dt).total_seconds() / 3600.0
        control_init_nc, control_note = control_start(warm_state, Path(mesh_info["init_nc"]))
        want_ctrl = ctrl_gpu is not None and not args.skip_ctrl
        if want_ctrl and control_init_nc is None:
            print(f"[fast] note: {control_note}", flush=True)
        if want_ctrl and control_init_nc is not None:
            ctrl_exec = cf.ThreadPoolExecutor(max_workers=1)
            ctrl_fut = ctrl_exec.submit(
                run_control_continuing_gpu,
                ctrl_gpu, mesh_info, cfg, control_init_nc, orig_start_mpas,
                t0_hours_from_anchor, total_hours_from_anchor, common_hist_min, ctrl_fc_dir,
                dt_4d, args.profile, prev_ctrl_ckpt, ctrl_ckpt_save,
            )
            ctrl_span_h = (cycle_min / 60.0 if prev_ctrl_ckpt else t0_hours_from_anchor) + fc_hours
            print(f"[fast] Launched parallel continuing Control forecast ({ctrl_span_h:.2f}h, warm_ctrl={prev_ctrl_ckpt is not None}) on GPU {ctrl_gpu}", flush=True)

        # 7. Stage 3: Incremental 4D-Var Cycling (100% YAML-driven, zero MRMS)
        cur_init = start_bg_nc
        prev_ckpt: Optional[Path] = Path(warm_state["restart_checkpoint_pkl"]) if warm_state is not None else None
        orig_init_for_ckpt = anchor_init_nc
        cycle_diags: List[Dict[str, Any]] = []
        active_sites_max = 0

        sa_scales_dyn = tuple(tuple(x) for x in sa_cfg["scales_dyn"])
        sa_scales_hyd = tuple(tuple(x) for x in sa_cfg["scales_hyd"])
        sb_scales_dyn = tuple(tuple(x) for x in sb_cfg["scales_dyn"])
        sb_scales_hyd = tuple(tuple(x) for x in sb_cfg["scales_hyd"])

        for c_idx in range(n_cycles):
            tb = t_start_window + dt.timedelta(minutes=c_idx * cycle_min)
            te = tb + dt.timedelta(minutes=cycle_min)
            end_hours_from_anchor = (te - anchor_start_dt).total_seconds() / 3600.0
            cname = f"c{c_idx + 1}"
            wdir = obs_dir / f"w{cycle_min}_{tb:%H%M}_{te:%H%M}Z"
            cdir = shm_run / f"{cname}_{tb:%H%M}_{te:%H%M}"
            cdir.mkdir(parents=True, exist_ok=True)

            write_status_files(
                out_dir, cycle_id, t0_dt, f"{cname}_analysis", stage_timings, obs_counts,
                start_source_desc, done=False, public_label=public_label,
            )
            t_da = time.time()

            win_sec = cycle_min * 60.0
            n_st = int(round(win_sec / dt_4d))
            n_slots = int(sa_cfg["n_slots"])
            slot_step_idx = [int(round(s * n_st / (n_slots - 1))) for s in range(n_slots)]
            slot_epochs = [tb.timestamp() + s * win_sec / (n_slots - 1) for s in range(n_slots)]
            half_slot = min(float(sa_cfg["half_slot_max_s"]), max(float(sa_cfg["half_slot_min_s"]), win_sec / (2.0 * (n_slots - 1))))

            _FILE_TRACKER.record(wdir / "radar_z.nc4", "analysis")
            _FILE_TRACKER.record(wdir / "radar_vr.nc4", "analysis")
            active_sites_max = max(active_sites_max, count_radar_sites(wdir / "radar_vr.nc4"))

            last = c_idx == n_cycles - 1                                   # the T0 analysis follows and reads the last sweeps itself
            z_slots, vr_slots = load_nexrad_window_slots(
                wdir, geom, tree, slot_epochs, half_slot_sec=half_slot,
                sigma_z_echo=float(sa_cfg["sigma_z_echo"]),
                sigma_z_clear=float(sa_cfg["sigma_z_clear"]),
                sigma_vr=float(sa_cfg["sigma_vr"]),
                w_z=float(sb_cfg["w_nexrad_z"]),
                w_vr=float(sa_cfg["w_nexrad_vr"]),
                start_nc=cur_init,
            )
            read_before = c_idx > 0 or (warm_state is not None and bool(warm_state.get("radar_used_at_t0", True)))
            off = slots_read_elsewhere(n_slots, read_before, last)
            for s in off:
                z_slots[s] = vr_slots[s] = None
            # The wind part takes from the end grid where the upward flow may move; its other terms are the T0 analysis's own
            # when that follows. The water part does not get it (grid_if_weighed).
            nexrad_grid_end = load_nexrad_3d_as_mrms_grid(wdir, geom, tree, te.timestamp(), lookback_sec=lookback_s)
            spans = [(slot_epochs[s] - half_slot, slot_epochs[s] + half_slot) for s in range(n_slots) if s not in off]
            at_t0 = lambda back, after: [(te.timestamp() - back, te.timestamp() + after)] if last else []
            obs_counts["radar_z"] += reports_used(wdir, geom, tree, "radar_z", spans + at_t0(lookback_s, 60.0))
            obs_counts["radar_vr"] += reports_used(wdir, geom, tree, "radar_vr", spans + at_t0(*[float(p2a_cfg["half_slot_sec"])] * 2))
            obs_counts["radar_sites_active"] = active_sites_max

            bg_gpu = load_bg_state_gpu(cur_init, geom)
            cfg_a = NL4DVarConfig(
                n_steps=n_st, dt_sec=dt_4d,
                max_iters=int(sa_cfg["max_iters"]), lbfgs_m=int(sa_cfg["lbfgs_m"]),
                sigma_u=float(sa_cfg["sigma_u"]), sigma_v=float(sa_cfg["sigma_v"]),
                sigma_w=float(sa_cfg["sigma_w"]), sigma_th=float(sa_cfg["sigma_th"]),
                sigma_qv=float(sa_cfg["sigma_qv"]),
                sigma_sr=0.0, sigma_ss=0.0, sigma_sg=0.0,
                cont_scale=float(sa_cfg["cont_scale"]),
                c_lh_th=float(sa_cfg["c_lh_th"]), c_lh_w=float(sa_cfg["c_lh_w"]),
                scales_dyn=sa_scales_dyn, scales_hyd=sa_scales_hyd,
                w_nexrad_z=float(sa_cfg["w_nexrad_z"]), w_nexrad_vr=float(sa_cfg["w_nexrad_vr"]),
                w_mrms_z=float(sa_cfg["w_mrms_z"]), w_mrms_comp=float(sa_cfg["w_mrms_comp"]),
                w_cloud_rh=0.0 if last else float(sa_cfg["w_cloud_rh"]), w_core_dyn=0.0 if last else float(sa_cfg["w_core_dyn"]),
                w_up_scale=float(sa_cfg["w_up_scale"]), th_buoy_scale=float(sa_cfg["th_buoy_scale"]),
                w_asos=float(sa_cfg["w_asos"]),
                huber_vr=float(sa_cfg["huber_vr"]),
                jb_weight=float(sa_cfg["jb_weight"]),
                freeze_dyn=False, freeze_hyd=True, nexrad_only_grid=True,
            )
            an_a, diag_a = solve_nl4dvar_window(geom, bg_gpu, [None] * n_slots, vr_slots, slot_step_idx, nexrad_grid_end, None, cfg_a, verify_grad=False)
            an_mid = cdir / f"an_{tb:%H%M}_stageA.nc"
            write_nl4dvar_analysis_to_init(cur_init, an_mid, an_a, bg_gpu, geom, stamp_mpas=tb.strftime("%Y-%m-%d_%H:%M:%S"), limits=write_limits)

            bg_b = load_bg_state_gpu(an_mid, geom)
            cfg_b = NL4DVarConfig(
                n_steps=n_st, dt_sec=dt_4d,
                max_iters=int(sb_cfg["max_iters"]), lbfgs_m=int(sb_cfg["lbfgs_m"]),
                sigma_u=0.0, sigma_v=0.0, sigma_w=0.0, sigma_th=0.0, sigma_qv=0.0,
                sigma_sr=float(sb_cfg["sigma_sr"]), sigma_ss=float(sb_cfg["sigma_ss"]), sigma_sg=float(sb_cfg["sigma_sg"]),
                cont_scale=float(sb_cfg["cont_scale"]),
                c_lh_th=float(sb_cfg["c_lh_th"]), c_lh_w=float(sb_cfg["c_lh_w"]),
                scales_dyn=sb_scales_dyn, scales_hyd=sb_scales_hyd,
                w_nexrad_z=float(sb_cfg["w_nexrad_z"]), w_nexrad_vr=float(sb_cfg["w_nexrad_vr"]),
                w_mrms_z=float(sb_cfg["w_gridded_nexrad_z"]), w_mrms_comp=float(sb_cfg["w_gridded_nexrad_comp"]),
                w_cloud_rh=float(sb_cfg["w_cloud_rh"]), w_core_dyn=float(sb_cfg["w_core_dyn"]),
                w_asos=float(sb_cfg["w_asos"]),
                sigma_z_echo=float(sb_cfg["sigma_z_echo"]), sigma_z_clear=float(sb_cfg["sigma_z_clear"]),
                huber_z=float(sb_cfg["huber_z"]),
                jb_weight=float(sb_cfg["jb_weight"]),
                freeze_dyn=True, freeze_hyd=False, nexrad_only_grid=True,
            )
            grid_b = grid_if_weighed(nexrad_grid_end, cfg_b.w_mrms_z, cfg_b.w_mrms_comp)
            an_b, diag_b = solve_nl4dvar_window(geom, bg_b, z_slots, [None] * n_slots, slot_step_idx, grid_b, None, cfg_b, verify_grad=False)
            an_beg = cdir / f"an_{tb:%H%M}_full.nc"
            write_nl4dvar_analysis_to_init(an_mid, an_beg, an_b, bg_b, geom, stamp_mpas=tb.strftime("%Y-%m-%d_%H:%M:%S"), limits=write_limits)
            da_wall = record_stage(f"{cname}_da", t_da)

            del bg_gpu, an_a, bg_b, an_b, z_slots, vr_slots, nexrad_grid_end
            cp.get_default_memory_pool().free_all_blocks()

            # Advance RRTMG-clean checkpoint forecast across cycle window
            write_status_files(
                out_dir, cycle_id, t0_dt, f"{cname}_forecast", stage_timings, obs_counts,
                start_source_desc, done=False, public_label=public_label,
            )
            t_fc = time.time()
            fc_dir = cdir / f"fc_{tb:%H%M}_{te:%H%M}"
            if prev_ckpt is None:
                orig_init_for_ckpt = an_beg
                fc_wall = run_hrrrv5_gpu(
                    da_gpu, mesh_info, cfg, orig_init_for_ckpt, orig_start_mpas, end_hours_from_anchor,
                    common_hist_min, fc_dir, f"fast_{cname}", dt_4d, checkpoint_hours=end_hours_from_anchor,
                )
            else:
                fc_wall = run_hrrrv5_gpu(
                    da_gpu, mesh_info, cfg, orig_init_for_ckpt, orig_start_mpas, end_hours_from_anchor,
                    common_hist_min, fc_dir, f"fast_{cname}", dt_4d, checkpoint_hours=end_hours_from_anchor,
                    restart_from=prev_ckpt, da_analysis=an_beg,
                )
            record_stage(f"{cname}_fc", t_fc)
            cks = sorted(fc_dir.glob("checkpoint.*.pkl"))
            if not cks:
                raise RuntimeError(f"Missing checkpoint .pkl in {fc_dir}")
            new_ckpt = cdir / f"ckpt_{te:%H%M}.pkl"
            shutil.move(str(cks[0]), str(new_ckpt))
            if cks[0].with_suffix(".pkl.json").is_file():
                shutil.move(str(cks[0].with_suffix(".pkl.json")), str(new_ckpt.with_suffix(".pkl.json")))
            # Only unlink intermediate scratch checkpoints created inside shm_run (never delete prev warm-start cycle's file)
            if prev_ckpt is not None and shm_run in prev_ckpt.parents and prev_ckpt.is_file():
                prev_ckpt.unlink(missing_ok=True)
            prev_ckpt = new_ckpt

            hist_end = fc_dir / f"history.{te:%Y-%m-%d_%H.%M.%S}.nc"
            assert_file_exists(hist_end, f"{cname}.history_end")
            next_init = cdir / f"nl_hrrrv5_{te:%H%M}.nc"
            merge_history_into_init(anchor_init_nc, hist_end, next_init, te.strftime("%Y-%m-%d_%H:%M:%S"))
            shutil.rmtree(fc_dir, ignore_errors=True)
            cycle_diags.append({"cycle": cname, "window": f"{tb:%H:%M}->{te:%H:%MZ}", "da_wall_s": da_wall, "fc_wall_s": fc_wall, "stage_a": diag_a, "stage_b": diag_b})
            cur_init = next_init
            print(f"[fast] {cname} ({tb:%H:%M}->{te:%H:%MZ}) done: da={da_wall}s fc={fc_wall}s | Jo_mrms_z={diag_b['J_end_breakdown']['Jo_mrms_z']}", flush=True)

        # 8. Stage 4: last radar volume in -> Outer-2 3-Stage T0 Polish -> +120m Forecast -> Fields & Site PNGs.
        t_last_radar_in = time.time()
        t_pol = time.time()
        write_status_files(
            out_dir, cycle_id, t0_dt, "t0_polish", stage_timings, obs_counts,
            start_source_desc, done=False, public_label=public_label,
        )
        pdir = shm_run / "polish_t0"
        pdir.mkdir(parents=True, exist_ok=True)
        last_wdir = obs_dir / f"w15_{(t0_dt - dt.timedelta(minutes=15)):%H%M}_{t0_dt:%H%M}Z"
        if not last_wdir.is_dir():
            last_wdir = obs_dir / f"w{cycle_min}_{(t0_dt - dt.timedelta(minutes=cycle_min)):%H%M}_{t0_dt:%H%M}Z"
        _FILE_TRACKER.record(last_wdir / "radar_z.nc4", "analysis")
        _FILE_TRACKER.record(last_wdir / "radar_vr.nc4", "analysis")

        nexrad_grid_t0 = load_nexrad_3d_as_mrms_grid(last_wdir, geom, tree, t0_dt.timestamp(), lookback_sec=lookback_s)
        _, vr_t0 = load_nexrad_window_slots(
            last_wdir, geom, tree, [t0_dt.timestamp()],
            half_slot_sec=float(p2a_cfg["half_slot_sec"]),
            sigma_z_echo=float(p2a_cfg["sigma_z_echo"]),
            sigma_z_clear=float(p2a_cfg["sigma_z_clear"]),
            sigma_vr=float(p2a_cfg["sigma_vr"]),
            w_z=float(p2a_cfg["w_nexrad_z"]),
            w_vr=float(p2a_cfg["w_nexrad_vr"]),
            start_nc=cur_init,
        )
        radar_at_t0 = nexrad_grid_t0 is not None or vr_t0[0] is not None
        p2a_scales_dyn = tuple(tuple(x) for x in p2a_cfg["scales_dyn"])
        p2a_scales_hyd = tuple(tuple(x) for x in p2a_cfg["scales_hyd"])
        bg_2a = load_bg_state_gpu(cur_init, geom)
        cfg_2a = NL4DVarConfig(
            n_steps=0, dt_sec=dt_4d,
            max_iters=int(p2a_cfg["max_iters"]), lbfgs_m=int(p2a_cfg["lbfgs_m"]),
            sigma_u=float(p2a_cfg["sigma_u"]), sigma_v=float(p2a_cfg["sigma_v"]),
            sigma_w=float(p2a_cfg["sigma_w"]), sigma_th=float(p2a_cfg["sigma_th"]),
            sigma_qv=float(p2a_cfg["sigma_qv"]),
            sigma_sr=0.0, sigma_ss=0.0, sigma_sg=0.0,
            cont_scale=float(p2a_cfg["cont_scale"]),
            c_lh_th=float(p2a_cfg["c_lh_th"]), c_lh_w=float(p2a_cfg["c_lh_w"]),
            scales_dyn=p2a_scales_dyn, scales_hyd=p2a_scales_hyd,
            w_nexrad_z=float(p2a_cfg["w_nexrad_z"]), w_nexrad_vr=float(p2a_cfg["w_nexrad_vr"]),
            w_mrms_z=float(p2a_cfg["w_mrms_z"]), w_mrms_comp=float(p2a_cfg["w_mrms_comp"]),
            w_cloud_rh=float(p2a_cfg["w_cloud_rh"]), w_core_dyn=float(p2a_cfg["w_core_dyn"]),
            w_up_scale=float(p2a_cfg["w_up_scale"]), th_buoy_scale=float(p2a_cfg["th_buoy_scale"]),
            w_asos=float(p2a_cfg["w_asos"]),
            huber_vr=float(p2a_cfg["huber_vr"]),
            jb_weight=float(p2a_cfg["jb_weight"]),
            freeze_dyn=False, freeze_hyd=True, nexrad_only_grid=True,
        )
        an_2a, diag_2a = solve_nl4dvar_window(geom, bg_2a, [None], vr_t0, [0], nexrad_grid_t0, None, cfg_2a, verify_grad=False)
        an_2a_nc = pdir / "an_t0_2a.nc"
        write_nl4dvar_analysis_to_init(cur_init, an_2a_nc, an_2a, bg_2a, geom, stamp_mpas=t0_dt.strftime("%Y-%m-%d_%H:%M:%S"), limits=write_limits)

        an_2c_nc = pdir / "an_t0_2c.nc"
        diag_2c = apply_meso_asos_dual_3dvar(
            an_2a_nc, an_2c_nc, asos_train_p, geom, tree, t0_dt.timestamp(),
            half_win_sec=float(p2c_cfg["half_win_sec"]),
            L_t_km=float(p2c_cfg["L_t_km"]), rb_t=float(p2c_cfg["rb_t"]),
            L_q_km=float(p2c_cfg["L_q_km"]), rb_q=float(p2c_cfg["rb_q"]),
            L_w_km=float(p2c_cfg["L_w_km"]), rb_w=float(p2c_cfg["rb_w"]),
            stamp_mpas=t0_dt.strftime("%Y-%m-%d_%H:%M:%S"),
        )
        obs_counts["asos"] = int(diag_2c.get("n_train_T", 0) + diag_2c.get("n_train_W", 0))
        notes = no_station_notes(obs_counts, asos_train_p)
        if want_ctrl and control_init_nc is None:
            notes.append(control_note)
        for line in notes:
            print(f"[fast] note: {line}", flush=True)

        p2b_scales_dyn = tuple(tuple(x) for x in p2b_cfg["scales_dyn"])
        p2b_scales_hyd = tuple(tuple(x) for x in p2b_cfg["scales_hyd"])
        bg_2b = load_bg_state_gpu(an_2c_nc, geom)
        cfg_2b = NL4DVarConfig(
            n_steps=0, dt_sec=dt_4d,
            max_iters=int(p2b_cfg["max_iters"]), lbfgs_m=int(p2b_cfg["lbfgs_m"]),
            sigma_u=0.0, sigma_v=0.0, sigma_w=0.0, sigma_th=0.0, sigma_qv=0.0,
            sigma_sr=float(p2b_cfg["sigma_sr"]), sigma_ss=float(p2b_cfg["sigma_ss"]), sigma_sg=float(p2b_cfg["sigma_sg"]),
            cont_scale=float(p2b_cfg["cont_scale"]),
            c_lh_th=float(p2b_cfg["c_lh_th"]), c_lh_w=float(p2b_cfg["c_lh_w"]),
            scales_dyn=p2b_scales_dyn, scales_hyd=p2b_scales_hyd,
            w_nexrad_z=float(p2b_cfg["w_nexrad_z"]), w_nexrad_vr=float(p2b_cfg["w_nexrad_vr"]),
            w_mrms_z=float(p2b_cfg["w_gridded_nexrad_z"]), w_mrms_comp=float(p2b_cfg["w_gridded_nexrad_comp"]),
            w_cloud_rh=0.0, w_core_dyn=float(p2b_cfg["w_core_dyn"]), w_asos=float(p2b_cfg["w_asos"]),
            sigma_z_echo=float(p2b_cfg["sigma_z_echo"]), sigma_z_clear=float(p2b_cfg["sigma_z_clear"]),
            huber_z=float(p2b_cfg["huber_z"]),
            jb_weight=float(p2b_cfg["jb_weight"]),
            freeze_dyn=True, freeze_hyd=False, nexrad_only_grid=True,
        )
        an_2b, diag_2b = solve_nl4dvar_window(geom, bg_2b, [None], [None], [0], nexrad_grid_t0, None, cfg_2b, verify_grad=False)
        save_ckpt = (args.checkpoint_mode == "warm")
        final_an_nc = (cycle_dir / "analysis_t0.nc") if save_ckpt else (shm_run / "analysis_t0.nc")
        ins_2b = write_nl4dvar_analysis_to_init(an_2c_nc, final_an_nc, an_2b, bg_2b, geom, stamp_mpas=t0_dt.strftime("%Y-%m-%d_%H:%M:%S"), limits=write_limits)
        polish_s = record_stage("polish", t_pol)
        del bg_2a, an_2a, bg_2b, an_2b, nexrad_grid_t0, vr_t0
        cp.get_default_memory_pool().free_all_blocks()

        # Verify zero MRMS invariant across every solver stage + dynamically tracked analysis file opens.
        for label_st, dg in (
            [(f"{c['cycle']}_a", c["stage_a"]) for c in cycle_diags]
            + [(f"{c['cycle']}_b", c["stage_b"]) for c in cycle_diags]
            + [("polish_2a", diag_2a), ("polish_2b", diag_2b)]
        ):
            if dg["J0_breakdown"]["Jo_mrms_z"] != 0.0 or dg["J_end_breakdown"]["Jo_mrms_z"] != 0.0:
                raise RefusedInputError(f"NONZERO Jo_mrms_z in {label_st}")
        mrms_opened_analysis = _FILE_TRACKER.mrms_files_analysis()
        if mrms_opened_analysis:
            raise RefusedInputError(f"MRMS OPENED DURING ANALYSIS: {mrms_opened_analysis}")

        # 9. Stage 5: +120m hrrrv5 Free Forecast (RRTMG-clean checkpoint continuation)
        write_status_files(
            out_dir, cycle_id, t0_dt, "forecast_120m", stage_timings, obs_counts,
            start_source_desc, done=False, public_label=public_label,
        )
        t_fc120 = time.time()
        da_fc_dir = shm_run / "da_fc_120m"
        fc_120m_s = run_hrrrv5_gpu(
            da_gpu, mesh_info, cfg, orig_init_for_ckpt, orig_start_mpas, total_hours_from_anchor,
            common_hist_min, da_fc_dir, f"fast_fc120m_{args.profile}", dt_4d,
            checkpoint_hours=None, restart_from=prev_ckpt, da_analysis=final_an_nc,
        )
        h_t0 = da_fc_dir / f"history.{t0_dt:%Y-%m-%d_%H.%M.%S}.nc"
        if not h_t0.is_file():
            shutil.copy2(final_an_nc, h_t0)
        else:
            with _NC_LOCK, nc.Dataset(str(h_t0), "r+") as dh, nc.Dataset(str(final_an_nc), "r") as da:
                if "refl10cm" in dh.variables and "refl10cm" in da.variables and float(np.nanmax(dh["refl10cm"][0])) < 1.0:
                    dh["refl10cm"][0] = da["refl10cm"][0]
        record_stage("fc_120m", t_fc120)

        ctrl_wall_s = None
        if ctrl_fut is not None:
            ctrl_wall_s = ctrl_fut.result()
            if ctrl_exec is not None:
                ctrl_exec.shutdown(wait=True)
                ctrl_exec = None
            stage_timings["ctrl_parallel_gpu2"] = {"wall_s": ctrl_wall_s, "gpu": ctrl_gpu}

        # Switch file tracker phase before post-forecast verification packing & observed panel rendering.
        _FILE_TRACKER.set_phase("verif_panel")

        # 10. Stage 6: Compact c2-layout 2D Fields + Site-Compliant Native Rust PNGs (forecast + control).
        write_status_files(
            out_dir, cycle_id, t0_dt, "pack_and_render", stage_timings, obs_counts,
            start_source_desc, done=False, public_label=public_label,
        )
        t_pr = time.time()
        w_s, e_s, s_s, n_s = bounds_tuple
        verif_dx_km = float(cfg["cycling"].get("verification_grid_dx_km", 3.0))
        dlat = verif_dx_km / 111.32
        dlon = verif_dx_km / (111.32 * math.cos(math.radians(0.5 * (s_s + n_s))))
        glats = np.arange(s_s + 0.05, n_s - 0.05, dlat)
        glons = np.arange(w_s + 0.05, e_s - 0.05, dlon)
        la2, lo2 = np.meshgrid(glats, glons, indexing="ij")
        clat_r = np.radians(geom.lat_deg.astype(np.float64))
        clon_r = np.radians(geom.lon_deg.astype(np.float64))
        tree_3d = cKDTree(np.column_stack([np.cos(clat_r) * np.cos(clon_r), np.cos(clat_r) * np.sin(clon_r), np.sin(clat_r)]))
        xyz_g = np.column_stack([
            np.cos(np.radians(la2.ravel())) * np.cos(np.radians(lo2.ravel())),
            np.cos(np.radians(la2.ravel())) * np.sin(np.radians(lo2.ravel())),
            np.sin(np.radians(la2.ravel())),
        ])
        _, grid_idx = tree_3d.query(xyz_g, workers=-1)
        c2_leads = [int(x) for x in cfg["cycling"]["c2_leads_minutes"]]

        fields_dir = cycle_dir / "fields"
        da_field_nc = pack_c2_fields_nc(
            fields_dir / "da_ctrl_2d.nc", "da_ctrl", t0_dt, da_fc_dir, c2_leads,
            glats, glons, grid_idx, args.bounds, obs_dir, args.profile, grid_dx_km=verif_dx_km,
        )
        ctrl_field_nc = None
        if ctrl_fc_dir.is_dir():
            ctrl_field_nc = pack_c2_fields_nc(
                fields_dir / "ctrl_2d.nc", "ctrl", t0_dt, ctrl_fc_dir, c2_leads,
                glats, glons, grid_idx, args.bounds, obs_dir, args.profile, grid_dx_km=verif_dx_km,
            )

        site_leads = [int(x) for x in cfg["site_output"]["leads_minutes"]]
        site_products = cfg["site_output"]["products"]
        if args.skip_render:
            site_render_info = {"products": [], "observed_vs_forecast_sheets": []}
        else:
            site_render_info = render_site_products_parallel(
                da_fc_dir, Path(mesh_info["grid_nc"]), cycle_dir, t0_dt, args.bounds,
                site_leads, site_products, obs_dir,
                public_label=public_label, out_subdir="forecast",
                render_observed_sheets=bool(cfg["site_output"].get("observed_radar_sheet", True)),
                also_drawn=(ctrl_fc_dir,),
            )

        # Control forecast maps (rendered if control ran and --no-control-maps not set, else explicitly null)
        control_maps_entries: Optional[List[Dict[str, Any]]] = None
        if (not args.skip_render) and ctrl_fc_dir.is_dir() and not args.no_control_maps and bool(cfg["site_output"].get("control_maps_enabled", True)):
            ctrl_render_info = render_site_products_parallel(
                ctrl_fc_dir, Path(mesh_info["grid_nc"]), cycle_dir, t0_dt, args.bounds,
                site_leads, site_products, None,
                public_label=f"{public_label} Baseline", out_subdir="control",
                render_observed_sheets=False,
                also_drawn=(da_fc_dir,),
            )
            control_maps_entries = ctrl_render_info["products"]

        pack_render_s = record_stage("pack_render", t_pr)

        last_radar_to_f120_s = round(time.time() - t_last_radar_in, 2)
        total_wall_s = round(time.time() - t_wall_all, 2)
        forecast_ready_iso = utc_now_iso()
        peak_vram = vram_mon.stop()
        vram_mon = None

        # Persist warm checkpoint only when --checkpoint-mode warm (avoid wasting 4.5 GB in cold/none mode)
        ckpt_persist: Optional[Path] = None
        warm_state_path: Optional[Path] = None
        if save_ckpt and prev_ckpt is not None and prev_ckpt.is_file():
            ckpt_persist = cycle_dir / "restart_checkpoint.pkl"
            shutil.copy2(prev_ckpt, ckpt_persist)
            if prev_ckpt.with_suffix(".pkl.json").is_file():
                shutil.copy2(prev_ckpt.with_suffix(".pkl.json"), ckpt_persist.with_suffix(".pkl.json"))
            # Persist the exact --init file that generated restart_checkpoint.pkl (required by the hex engine's checkpoint guard)
            if shm_run in orig_init_for_ckpt.parents:
                anchor_persist = cycle_dir / "anchor_init.nc"
                shutil.copy2(orig_init_for_ckpt, anchor_persist)
            else:
                anchor_persist = orig_init_for_ckpt
            warm_state_doc = {
                "schema": "woof-nowcast-warm-state/2",
                "cycle_id": cycle_id,
                "valid_time_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "anchor_start_utc": anchor_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "anchor_init_nc": str(anchor_persist),
                "control_init_nc": str(control_init_nc.resolve()) if control_init_nc is not None else None,
                "analysis_t0_nc": str(final_an_nc),
                "restart_checkpoint_pkl": str(ckpt_persist),
                "radar_used_at_t0": bool(radar_at_t0),
                "ctrl_restart_checkpoint_pkl": str(ctrl_ckpt_save) if (ctrl_ckpt_save and ctrl_ckpt_save.is_file()) else None,
                "profile": args.profile,
                "dt_s": dt_4d,
            }
            warm_state_path = cycle_dir / "warm_state.json"
            warm_state_path.write_text(json.dumps(warm_state_doc, indent=2) + "\n", encoding="utf-8")

        # 11. Provenance hashes + full resolved YAML
        provenance = {
            "driver_file": str(Path(__file__).resolve()),
            "driver_sha256": sha256_file(Path(__file__).resolve()),
            "yaml_file": str(args.config.resolve()),
            "yaml_sha256": sha256_file(args.config.resolve()),
            "solver_sha256": sha256_file(PKG_ROOT / "nl4dvar_solver_gpu.py"),
            "obs_gpu_sha256": sha256_file(PKG_ROOT / "multi_radar_obs_gpu.py"),
            "obs_builder_sha256": sha256_file(PKG_ROOT.parent.parent / "obs" / "build_cycle_obs.py") if (PKG_ROOT.parent.parent / "obs" / "build_cycle_obs.py").is_file() else None,
            **hexcore_info,
        }

        mrms_opened_analysis = _FILE_TRACKER.mrms_files_analysis()
        mrms_opened_verif = _FILE_TRACKER.mrms_files_verif_panel()

        # 12. Write public/manifest.json, owner/obs_fit/obs_accounting.json, checkpoint.json, done.json, status.json
        pub_manifest = {
            "schema": "rapid-update-forecast-manifest/2",
            "product": public_label,
            "cycle_id": cycle_id,
            "init_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast_ready_utc": forecast_ready_iso,
            "bounds_wesn": args.bounds,
            "products": site_render_info["products"],
            "control_maps": control_maps_entries,
            "observed_vs_forecast_sheets": site_render_info["observed_vs_forecast_sheets"],
        }
        pm_txt = json.dumps(pub_manifest, indent=2) + "\n"
        check_site_word_guard(pm_txt, "public/manifest.json")
        (cycle_dir / "public").mkdir(parents=True, exist_ok=True)
        (cycle_dir / "public" / "manifest.json").write_text(pm_txt, encoding="utf-8")

        obs_fit_dir = cycle_dir / "owner" / "obs_fit"
        obs_fit_dir.mkdir(parents=True, exist_ok=True)
        obs_accounting = {
            "cycle_id": cycle_id,
            "method": METHOD_LABEL,
            "warm_start": is_warm,
            "nexrad_only": True,
            "mrms_files_opened_analysis": mrms_opened_analysis,
            "mrms_files_opened_verif_panel": mrms_opened_verif,
            "Jo_mrms_z_all_stages": 0.0,
            "obs_counts": obs_counts,
            "surface_obs_path": str(asos_train_p) if asos_train_p is not None else None,
            "notes": notes,
            "cycles": cycle_diags,
            "polish": {"stage2a": diag_2a, "stage2c_asos": diag_2c, "stage2b": diag_2b, "insertion_2b": ins_2b},
            "config_sha256": provenance["yaml_sha256"],
            "provenance": provenance,
            "resolved_config": cfg,
        }
        (obs_fit_dir / "obs_accounting.json").write_text(json.dumps(obs_accounting, indent=2) + "\n", encoding="utf-8")

        checkpoint_doc: Dict[str, Any] = {
            "schema": "woof-nowcast-checkpoint/2",
            "updated_utc": forecast_ready_iso,
            "checkpoint_mode": args.checkpoint_mode,
            "checkpoint_saved": bool(ckpt_persist is not None),
            "last_cycle_id": cycle_id,
            "last_cycle_dir": str(cycle_dir),
            "last_valid_time": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_warm_state_path": str(warm_state_path) if warm_state_path else None,
            "last_analysis_path": str(final_an_nc) if save_ckpt else None,
            "last_checkpoint_pkl": str(ckpt_persist) if ckpt_persist else None,
            "required_resume_files": (
                [
                    str(warm_state_path),
                    str(final_an_nc),
                    str(ckpt_persist),
                    str(ckpt_persist.with_suffix(".pkl.json")),
                    mesh_info["grid_nc"],
                    mesh_info["static_nc"],
                    mesh_info["mesh_rows_json"],
                ]
                if (save_ckpt and ckpt_persist is not None and warm_state_path is not None)
                else []
            ),
        }
        (out_dir / "checkpoint.json").write_text(json.dumps(checkpoint_doc, indent=2) + "\n", encoding="utf-8")

        done_doc = {
            "cycle_id": cycle_id,
            "status": "done",
            "warm_start": is_warm,
            "forecast_ready_utc": forecast_ready_iso,
            "cycle_wall_s": total_wall_s,
            "last_radar_volume_in_to_f120_out_s": last_radar_to_f120_s,
            "driver_sha256": provenance["driver_sha256"],
            "yaml_sha256": provenance["yaml_sha256"],
            "notes": notes,
        }
        (cycle_dir / "done.json").write_text(json.dumps(done_doc, indent=2) + "\n", encoding="utf-8")
        pruned_old_cycles = prune_old_warm_states(out_dir, int(args.keep_warm_states))

        write_status_files(
            out_dir, cycle_id, t0_dt, "complete", stage_timings, obs_counts,
            start_source_desc, done=True, public_label=public_label,
            forecast_ready_utc=forecast_ready_iso, measured_cycle_s=total_wall_s, notes=notes,
        )

        timing_receipt = {
            "notes": notes,
            "schema": "woof-rda-fast-cycle-receipt/1",
            "pruned_old_warm_cycles": pruned_old_cycles,
            "config_id": cfg["config_id"],
            "method": METHOD_LABEL,
            "public_label": public_label,
            "profile": args.profile,
            "cycle_id": cycle_id,
            "init_utc": t0_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "warm_start": is_warm,
            "warm_start_from": str(args.warm_start) if args.warm_start else None,
            "checkpoint_mode": args.checkpoint_mode,
            "gpus_used": gpu_list,
            "n_cards": len(gpu_list),
            "free_vram_before_gib": {f"gpu{k}": round(v, 3) for k, v in free_vram_init.items()},
            "nexrad_only": True,
            "mrms_files_opened_analysis": mrms_opened_analysis,
            "mrms_files_opened_verif_panel": mrms_opened_verif,
            "Jo_mrms_z_verified_zero": True,
            "site_word_guard_passed": True,
            "last_radar_volume_in_to_f120_out_s": last_radar_to_f120_s,
            "total_end_to_end_wall_s": total_wall_s,
            "stage_wall_table_s": {
                "radar_ingest_s": radar_ingest_s,
                "prep_s": prep_s,
                **{f"{c['cycle']}_da_s": c["da_wall_s"] for c in cycle_diags},
                **{f"{c['cycle']}_fc_s": c["fc_wall_s"] for c in cycle_diags},
                "polish_s": polish_s,
                "fc_120m_s": fc_120m_s,
                "pack_render_s": pack_render_s,
                "ctrl_parallel_gpu2_s": ctrl_wall_s,
            },
            "peak_vram_gib": peak_vram,
            "bandwidth_mb": live_bandwidth_mb,
            "live_probe": live_probe_summary,
            "obs_counts": obs_counts,
            "compact_fields": {
                "da_ctrl_2d_nc": str(da_field_nc),
                "da_ctrl_2d_mb": round(da_field_nc.stat().st_size / 1e6, 2),
                "ctrl_2d_nc": str(ctrl_field_nc) if ctrl_field_nc else None,
                "ctrl_2d_mb": round(ctrl_field_nc.stat().st_size / 1e6, 2) if ctrl_field_nc else None,
            },
            "site_png_count": len(site_render_info["products"]),
            "control_png_count": len(control_maps_entries) if control_maps_entries is not None else 0,
            "observed_sheet_count": len(site_render_info["observed_vs_forecast_sheets"]),
            "provenance": provenance,
            "resolved_config": cfg,
        }
        (cycle_dir / "cycle_receipt.json").write_text(json.dumps(timing_receipt, indent=2) + "\n", encoding="utf-8")
        (out_dir / "live_2card_timing_receipt.json").write_text(json.dumps(timing_receipt, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n=== fast engine cycle complete ({cycle_id} | warm={is_warm} | {total_wall_s}s total | "
            f"last_radar_in->f120_out={last_radar_to_f120_s}s) ===",
            flush=True,
        )
        print(json.dumps(timing_receipt["stage_wall_table_s"], indent=2), flush=True)
        print("PEAK VRAM:", peak_vram, flush=True)
        return EXIT_OK

    except Exception as exc:
        reason = " ".join(str(exc).splitlines()).strip() or exc.__class__.__name__
        try:
            write_status_files(
                out_dir, cycle_id, t0_dt, "failed", stage_timings, obs_counts,
                start_source_desc, done=False, public_label=public_label,
                failure_reason=reason,
            )
        except Exception:
            pass
        raise
    finally:
        if vram_mon is not None:
            try:
                vram_mon.stop()
            except Exception:
                pass
        _terminate_active_subprocs()
        if ctrl_exec is not None:
            try:
                ctrl_exec.shutdown(wait=True, cancel_futures=True)
            except Exception:
                pass
        shutil.rmtree(shm_run, ignore_errors=True)
        lock.release()


def main(argv: Optional[Sequence[str]] = None) -> int:
    install_term_handlers()
    ap = build_arg_parser()
    try:
        args = ap.parse_args(argv)
    except RefusedInputError as exc:
        one_line = " ".join(str(exc).splitlines()).strip()
        print(f"REFUSED (rc={exc.exit_code}): {one_line}", file=sys.stderr, flush=True)
        return int(exc.exit_code)
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 3
        return 0 if code == 0 else EXIT_REFUSED_INPUT
    try:
        return run_cycle(args)
    except (RefusedInputError, MissingDataError, InsufficientVramError) as exc:
        one_line = " ".join(str(exc).splitlines()).strip()
        print(f"REFUSED (rc={exc.exit_code}): {one_line}", file=sys.stderr, flush=True)
        return int(exc.exit_code)
    except Exception as exc:
        one_line = " ".join(str(exc).splitlines()).strip()
        print(f"ERROR (rc=1): {exc.__class__.__name__}: {one_line}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
