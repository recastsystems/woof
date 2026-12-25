#!/usr/bin/env python3
"""Automatic observation-count normalization for WOOF-RDA 4D-Var windows.

Prevents extreme clear-air or radar gate-count variations across cycles/regions
from unbalancing Jo_clear vs Jo_z vs Jo_vr.
"""
from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

# Nominal reference gate counts across a 4-slot 15-min window
N_REF_Z_ECHO = 1_400_000.0
N_REF_Z_CLEAR = 40_000.0
N_REF_VR = 1_400_000.0
#: An echo report under this reflectivity only holds the model at or under it (z_clear_max_dbz) and is not counted for the weight.
ECHO_MIN_DBZ = 5.0


def compute_obs_count_norm_factors(
    z_slots: Sequence[Any],
    vr_slots: Sequence[Any],
    *,
    n_ref_echo: float = N_REF_Z_ECHO,
    n_ref_clear: float = N_REF_Z_CLEAR,
    n_ref_vr: float = N_REF_VR,
    clamp_min: float = 0.05,
    clamp_max: float = 4.0,
) -> Dict[str, Any]:
    """Compute cycle/region-invariant obs-count normalization factors (scale_z, scale_clear, scale_vr)."""
    n_echo = sum(int(s.n_echo) for s in z_slots if s is not None)
    n_clear = sum(int(s.n_clear) for s in z_slots if s is not None)
    n_vr = sum(int(s.interp.nObs) for s in vr_slots if s is not None)

    def _norm(n_ref: float, n_act: int) -> float:
        if n_act <= 0:
            return 1.0
        return float(max(clamp_min, min(clamp_max, n_ref / float(n_act))))

    return {
        "n_echo_total": n_echo,
        "n_clear_total": n_clear,
        "n_vr_total": n_vr,
        "n_ref_echo": int(n_ref_echo),
        "n_ref_clear": int(n_ref_clear),
        "n_ref_vr": int(n_ref_vr),
        "scale_z": round(_norm(n_ref_echo, n_echo), 4),
        "scale_clear": round(_norm(n_ref_clear, n_clear), 4),
        "scale_vr": round(_norm(n_ref_vr, n_vr), 4),
    }


def resolve_obs_norm_scales(obs_norm: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    """Read scale_z / scale_clear / scale_vr with legacy fallback to norm_z / norm_clear / norm_vr.

    Corrects the earlier defect where the norm_* lookup silently ignored the scale_* keys.
    """
    def _get(k1: str, k2: str) -> float:
        if not obs_norm:
            return 1.0
        if k1 in obs_norm:
            return float(obs_norm[k1])
        if k2 in obs_norm:
            return float(obs_norm[k2])
        return 1.0

    return {
        "scale_z": _get("scale_z", "norm_z"),
        "scale_clear": _get("scale_clear", "norm_clear"),
        "scale_vr": _get("scale_vr", "norm_vr"),
    }
