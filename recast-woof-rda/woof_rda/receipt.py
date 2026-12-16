"""Canonical radar verification metrics and cycle receipt verification for WOOF-RDA."""
from __future__ import annotations

import json
import math
import re

_HEX64_RE = re.compile(r'^[0-9a-fA-F]{64}$')
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .errors import MissingDataError, RefusedInputError

DEFAULT_THRESHOLDS_DBZ: Tuple[float, ...] = (20.0, 35.0, 45.0)
DEFAULT_RADII_KM: Tuple[float, ...] = (9.0, 27.0)


def _box_mean_2d(field: np.ndarray, radius_cells: int) -> np.ndarray:
    """Fast exact 2D box-filter mean via summed-area table."""
    f = np.asarray(field, dtype=np.float64)
    if radius_cells <= 0:
        return f.copy()
    ny, nx = f.shape
    r = int(radius_cells)
    pad = np.pad(f, ((r, r), (r, r)), mode="edge")
    csum = np.zeros((pad.shape[0] + 1, pad.shape[1] + 1), dtype=np.float64)
    csum[1:, 1:] = np.cumsum(np.cumsum(pad, axis=0), axis=1)
    w = 2 * r + 1
    total = (
        csum[w : w + ny, w : w + nx]
        - csum[0:ny, w : w + nx]
        - csum[w : w + ny, 0:nx]
        + csum[0:ny, 0:nx]
    )
    return total / float(w * w)


def fractions_skill_score(
    fcst_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    threshold_dbz: float,
    radius_km: float,
    dx_km: float = 3.0,
    valid_mask: Optional[np.ndarray] = None,
) -> float:
    """Roberts & Lean (2008) Fractions Skill Score (FSS) at neighborhood radius_km."""
    f = np.asarray(fcst_dbz, dtype=np.float64)
    o = np.asarray(obs_dbz, dtype=np.float64)
    if f.shape != o.shape:
        raise ValueError(f"Shape mismatch: fcst {f.shape} vs obs {o.shape}")
    mask = np.isfinite(f) & np.isfinite(o)
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)
    if not np.any(mask):
        return float("nan")

    fb = np.where(mask, (f >= threshold_dbz).astype(np.float64), 0.0)
    ob = np.where(mask, (o >= threshold_dbz).astype(np.float64), 0.0)
    radius_cells = max(0, int(round(radius_km / max(0.25, dx_km))))
    ff = _box_mean_2d(fb, radius_cells)
    of = _box_mean_2d(ob, radius_cells)

    ff_m = ff[mask]
    of_m = of[mask]
    denom = float(np.sum(ff_m * ff_m + of_m * of_m))
    if denom <= 0.0:
        return 1.0
    mse = float(np.sum((ff_m - of_m) ** 2))
    return float(max(0.0, min(1.0, 1.0 - mse / denom)))


def categorical_radar_scores(
    fcst_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    threshold_dbz: float,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Grid-point CSI, FAR, POD, and Frequency Bias Index (FBI; ideal 1.00)."""
    f = np.asarray(fcst_dbz, dtype=np.float64)
    o = np.asarray(obs_dbz, dtype=np.float64)
    mask = np.isfinite(f) & np.isfinite(o)
    if valid_mask is not None:
        mask &= np.asarray(valid_mask, dtype=bool)
    f_hit = (f >= threshold_dbz) & mask
    o_hit = (o >= threshold_dbz) & mask

    hits = int(np.sum(f_hit & o_hit))
    false_alarms = int(np.sum(f_hit & (~o_hit)))
    misses = int(np.sum((~f_hit) & o_hit))
    n_obs = hits + misses
    n_fcst = hits + false_alarms

    csi = hits / float(hits + false_alarms + misses) if (hits + false_alarms + misses) > 0 else float("nan")
    far = false_alarms / float(n_fcst) if n_fcst > 0 else (0.0 if n_obs == 0 else float("nan"))
    pod = hits / float(n_obs) if n_obs > 0 else float("nan")
    fbi = n_fcst / float(n_obs) if n_obs > 0 else (1.0 if n_fcst == 0 else float("inf"))
    return {
        "threshold_dbz": float(threshold_dbz),
        "hits": hits,
        "false_alarms": false_alarms,
        "misses": misses,
        "csi": round(csi, 4) if math.isfinite(csi) else csi,
        "far": round(far, 4) if math.isfinite(far) else far,
        "pod": round(pod, 4) if math.isfinite(pod) else pod,
        "fbi": round(fbi, 4) if math.isfinite(fbi) else fbi,
    }


def score_radar_field(
    fcst_dbz: np.ndarray,
    obs_dbz: np.ndarray,
    dx_km: float = 3.0,
    thresholds_dbz: Sequence[float] = DEFAULT_THRESHOLDS_DBZ,
    radii_km: Sequence[float] = DEFAULT_RADII_KM,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Score one forecast reflectivity field against paired radar observations."""
    by_thresh: Dict[str, Dict[str, Any]] = {}
    for thr in thresholds_dbz:
        key = f"{int(thr)}dBZ"
        cat = categorical_radar_scores(fcst_dbz, obs_dbz, thr, valid_mask=valid_mask)
        for rkm in radii_km:
            fss = fractions_skill_score(fcst_dbz, obs_dbz, thr, rkm, dx_km=dx_km, valid_mask=valid_mask)
            cat[f"fss_{int(rkm)}km"] = round(fss, 4) if math.isfinite(fss) else fss
        by_thresh[key] = cat
    return by_thresh


def compute_equal_area_fbi1(
    fcst_2d: np.ndarray,
    obs_2d: np.ndarray,
    thr_dbz: float = 35.0,
    dx_km: float = 3.0,
) -> Dict[str, float]:
    """Exact Equal-Area (FBI = 1.000) placement score by quantile-matching fcst area to obs area >= thr_dbz."""
    m = np.isfinite(fcst_2d) & np.isfinite(obs_2d)
    f = fcst_2d[m]
    o = obs_2d[m]
    n_obs = int(np.sum(o >= thr_dbz))
    if n_obs <= 0 or f.size <= n_obs:
        return {"eq_thr_dbz": thr_dbz, "eq_fss_9km": float("nan"), "eq_csi": float("nan"), "eq_fbi": float("nan")}
    kth = f.size - n_obs
    thr_eq = float(np.partition(f, kth)[kth])
    f_shifted = fcst_2d - thr_eq + thr_dbz
    sc = score_radar_field(f_shifted, obs_2d, dx_km=dx_km, thresholds_dbz=(thr_dbz,), radii_km=(9.0,), valid_mask=m)[
        f"{int(thr_dbz)}dBZ"
    ]
    return {
        "eq_thr_dbz": round(thr_eq, 3),
        "eq_fss_9km": sc["fss_9km"],
        "eq_csi": sc["csi"],
        "eq_fbi": sc["fbi"],
    }


def verify_cycle_receipt(receipt_path: Path) -> Dict[str, Any]:
    """Validate a WOOF-RDA cycle_receipt.json (4dvar or fast engine) for its scientific and operational invariants.

    Checks:
      - Valid JSON object
      - Zero MRMS files opened during analysis (mrms_files_opened / mrms_files_opened_analysis == [])
      - Zero MRMS cost contribution (Jo_mrms_z == 0.0 when present)
      - Non-degraded analysis (degraded == False when present)
      - 4dvar engine: subprocess isolation verified (da_process_exited_before_forecast == True),
        zero wengert_hits, a host_snap_spills count, inner_window_omitted_physics == [],
        recipe_sha256 present and 64-char hex.
      - fast engine: config_sha256 present and 64-char hex, mrms_used_in_da == False (when present).
    """
    if not receipt_path.is_file():
        raise MissingDataError(f"Receipt file not found: {receipt_path}")
    try:
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RefusedInputError(f"Invalid JSON in receipt {receipt_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise RefusedInputError(f"Receipt root must be a JSON object: {receipt_path}")

    failures: List[str] = []

    # Detect engine family
    is_fourdvar = (
        (doc.get("engine") == "4dvar")
        or ("inner_window_differentiated_physics" in doc)
        or str(doc.get("recipe_version", "")).startswith("4dvar_")
    )
    engine_detected = "4dvar" if is_fourdvar else "fast"

    # MRMS zero-analysis guard (accepts the field names of both engines)
    mrms_an = doc.get("mrms_files_opened_analysis", doc.get("mrms_files_opened"))
    if mrms_an is None:
        failures.append("missing mrms_files_opened / mrms_files_opened_analysis provenance field")
    elif mrms_an != []:
        failures.append(f"MRMS files opened during analysis: {mrms_an}")

    if "Jo_mrms_z" in doc:
        try:
            if float(doc["Jo_mrms_z"]) != 0.0:
                failures.append(f"Jo_mrms_z must be 0.0, got {doc['Jo_mrms_z']}")
        except (TypeError, ValueError):
            failures.append(f"malformed Jo_mrms_z: {doc['Jo_mrms_z']!r}")

    if doc.get("include_mrms") is True or doc.get("mrms_used_in_da") is True:
        failures.append("MRMS assimilation flag is True")

    if doc.get("degraded") is True:
        failures.append("cycle receipt reports degraded=True")

    if is_fourdvar:
        if doc.get("da_process_exited_before_forecast") is not True:
            failures.append("4dvar receipt missing da_process_exited_before_forecast=True")
        # A tape snapshot in host memory is the same analysis, only slower (the normal case on a 32 GB card), so its
        # count is recorded and not judged; a wengert hit is a missing derivative and is.
        for int_key, judged in (("wengert_hits", True), ("host_snap_spills", False)):
            try:
                n = int(doc.get(int_key, -1))
                if n < 0 or (judged and n != 0):
                    failures.append(f"{int_key} must be {'0' if judged else 'a count'}, got {doc.get(int_key)}")
            except (TypeError, ValueError):
                failures.append(f"malformed {int_key}: {doc.get(int_key)!r}")
        if doc.get("inner_window_omitted_physics") != []:
            failures.append(f"inner_window_omitted_physics must be [], got {doc.get('inner_window_omitted_physics')}")
        rsha = str(doc.get("recipe_sha256", ""))
        if not _HEX64_RE.fullmatch(rsha):
            failures.append("missing or invalid 64-hex recipe_sha256")
    else:
        prov = doc.get("provenance") if isinstance(doc.get("provenance"), dict) else {}
        csha = str(doc.get("config_sha256") or doc.get("frozen_config_sha256") or prov.get("yaml_sha256") or "")
        if not _HEX64_RE.fullmatch(csha):
            failures.append("missing or invalid 64-hex config_sha256")

    if failures:
        raise RefusedInputError(f"RECEIPT VERIFICATION FAILED ({engine_detected}): " + "; ".join(failures))

    return {
        "ok": True,
        "engine": engine_detected,
        "receipt_path": str(receipt_path.resolve()),
        "mrms_files_opened_analysis": [],
        "checks_passed": True,
    }
