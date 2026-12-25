# SPDX-License-Identifier: Apache-2.0
"""Moist-physics adjoint stabilization policy, paired linear operators,
and FP64-safe gradient-norm telemetry for GFS v17 coupled TL/AD (strictly opt-in).

Default behavior (``WOOF_AD_STABILIZE`` unset or ``0``):
  - All damping and physics holds are OFF; exact unregularized derivatives run unchanged.

When opted in (``WOOF_AD_STABILIZE=1``):
  1. **Layer 1 (Scheme-native regularization):**
     - SAMF convection: ``held_massflux=True`` (``-DSAMF_TWIN_HELD_MF``) holds cloud-base
       mass flux ``xmb`` on the nonlinear trajectory in both TL and AD.
     - TEMPO microphysics: ``regularized=True`` (``held_precip=True``) on binary64 taped
       twins, plus exact paired increment damping ``L = B + W (J - B)`` on ``TempoPhase2``
       and ``MpTempo`` (works identically for pure-FP32 ``Tempo325AnalyticalF32Twin`` and
       binary64 ``TempoGfsTwin`` without modifying pinned forward/generated CUDA sources).
     - SATMEDMF PBL: ``held_massflux`` on binary64 taped twins, plus exact paired
       trajectory-only output damping on pure-FP32 S2S kernels.
  2. **Layer 2 (Trajectory-frozen paired linear damping: exact self-adjoint):**
     - All weights ``W(x_traj) in [w_min, 1]`` are computed strictly from the nonlinear
       forward trajectory (never from ``dx`` or ``xbar``, never from latitude), so the
       stabilized operator is strictly linear and satisfies exact discrete transpose
       ``<L(dx), y> == <dx, L^T(y)>`` to machine precision.
     - For pure tendency maps ``P``: ``L = W P``, ``L^T = P^T W``.
     - For in-place state updates ``y = x + (f(x) - x)`` with pass-through ``B``:
       ``L = B + W (J - B) = (I - W) B + W J``,
       ``L^T y = B^T (I - W) y + J^T (W y)``.
     - Zero-weight endpoints use explicit ``where(w == 0, 0, w * x)`` selection so
       a zero weight never produces ``0 * Inf = NaN``.
  3. **Layer 3 (Precision & FP64-safe telemetry):**
     - Defaults compiled-reverse gradient accumulation to ``grad_precision="f64"``.
     - Keeps high-cancellation ice/tracer arrays (including ``convective_transportable_tracers``
       in the Interstitial 3 -> Interstitial 4 ice-number path!) in FP64 inside ``DerivPool``.
     - Records overflow-proof FP64 scaled L2 norms, max-abs, nonfinite counts, first
       nonfinite location, and per-slot dispatch receipts.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

#: DerivPool base fields promoted to FP64 when ``pool_f64_tracers=True`` to prevent
#: catastrophic cancellation (specifically including ``convective_transportable_tracers``,
#: which Interstitial 3 writes on the way to ``ice_water_mixing_ratio_save`` before
#: Interstitial 4 applies ``K(T) ~ 1.51e11`` into ``Ni``!).
HIGH_CANCELLATION_F64_FIELDS: frozenset[str] = frozenset((
    "sea_ice_area_fraction_of_sea_area_fraction",
    "surface_skin_temperature",
    "tracer_concentration",
    "ice_water_mixing_ratio_save",
    "convective_transportable_tracers",
    "tendency_of_convective_transportable_tracers",
    "tendency_of_tracer_concentration",
    "tendency_of_vertically_diffused_tracer_concentration",
    "vertically_diffused_tracer_concentration",
))

#: Default physical tendency scales for Phase-1 smooth activity damping ``1 / (1 + r^2)``.
DEFAULT_PHASE1_SCALES: tuple[tuple[str, float], ...] = (
    ("dtheta", 1.0e-3),       # K / s  (3.6 K / h)
    ("du", 2.0e-3),           # m / s^2
    ("dv", 2.0e-3),           # m / s^2
    ("dqv", 1.0e-6),          # kg / kg / s
    ("dqc", 2.0e-7),          # kg / kg / s
    ("dqr", 2.0e-7),          # kg / kg / s
    ("dqi", 2.0e-7),          # kg / kg / s
    ("dqs", 2.0e-7),          # kg / kg / s
    ("dqg", 2.0e-7),          # kg / kg / s
    ("dni", 5.0e2),           # # / kg / s
    ("dnr", 5.0e2),           # # / kg / s
    ("dsgs_tke", 5.0e-3),     # m^2 / s^3
    ("do3mr", 1.0e-9),        # kg / kg / s
)

#: Coupled moist-thermal Phase-1 tendency keys that share one weight per (lev, col)
#: when ``coupled_moist_weight=True``.
COUPLED_MOIST_TEND_KEYS: frozenset[str] = frozenset((
    "dtheta", "dqv", "dqc", "dqr", "dqi", "dqs", "dqg", "dni", "dnr",
))

#: Momentum Phase-1 tendency keys that share one weight per (lev, col) when coupled.
COUPLED_MOMENTUM_TEND_KEYS: frozenset[str] = frozenset(("du", "dv"))

#: Default physical per-step increment scales for Phase-2 (TEMPO) activity damping.
DEFAULT_PHASE2_SCALES: tuple[tuple[str, float], ...] = (
    ("theta", 0.5),           # K per step
    ("qv", 3.0e-4),           # kg / kg per step
    ("qc", 1.0e-4),           # kg / kg per step
    ("qr", 1.0e-4),           # kg / kg per step
    ("qi", 1.0e-4),           # kg / kg per step
    ("qs", 1.0e-4),           # kg / kg per step
    ("qg", 1.0e-4),           # kg / kg per step
    ("ni", 1.0e5),            # # / kg per step
    ("nr", 1.0e5),            # # / kg per step
)

#: Default surface-forcing activity scales for SATMEDMF pure-FP32 trajectory damping.
DEFAULT_PBL_SCALES: tuple[tuple[str, float], ...] = (
    ("heat", 0.15),           # K m / s kinematic surface sensible heat flux
    ("evap", 1.5e-4),         # (kg/kg) m / s kinematic surface moisture flux
    ("neg_rbsoil", 2.0),      # unstable bulk Richardson number magnitude
)

#: Species whose damped microphysics derivative may carry an extra trajectory-independent gain ``g_k`` in [0, 1]:
#: the damping weight of species ``k`` becomes ``g_k * w`` (Phase-1 tendency ``d<k>``, Phase-2 and MpTempo species
#: ``k``).  ``g_k = 1`` is the plain damping; ``g_k = 0`` holds that species' microphysics derivative (Phase-2 and
#: MpTempo: the species' tangent passes through TEMPO unchanged; Phase-1: its tendency tangent is zero).
GAIN_SPECIES: tuple[str, ...] = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")
NUMBER_SPECIES: tuple[str, ...] = ("ni", "nr")
PRECIP_SPECIES: tuple[str, ...] = ("qr", "qs", "qg")

#: Opt-in presets (``WOOF_AD_STAB_PRESET``; woof hex's gfs_v17 derivative doors: ``--ad-preset``).  ``6h``: the
#: six-hour window setting (number gains 0, precipitation gains 0.25, every activity scale times 0.25, the lagged
#: microphysics heating's derivative times 0.25, Noah-MP's frozen-soil phase change held and the orographic drag
#: held), on top of the stabilisation's own defaults (held SAMF, SATMEDMF and TEMPO precipitation, binary64 gradient
#: accumulation, high-cancellation tracers in binary64).  Each part is overridden by its own setting.
STAB_PRESETS: dict[str, dict[str, float]] = {
    "default": {"number_gain": 1.0, "precip_gain": 1.0, "scale_mult": 1.0, "lagged_rate_scale": 1.0,
                "noahmp_held_phase_change": 0.0, "drag_held_orographic": 0.0},
    "6h": {"number_gain": 0.0, "precip_gain": 0.25, "scale_mult": 0.25, "lagged_rate_scale": 0.25,
           "noahmp_held_phase_change": 1.0, "drag_held_orographic": 1.0},
}


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        return bool(default)
    val = str(raw).strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean env var {key}={raw!r}")


def _env_float(env: Mapping[str, str], key: str, default: float, *, lo: float = 0.0, hi: float = 1.0) -> float:
    raw = env.get(key)
    if raw is None or not str(raw).strip():
        val = float(default)
    else:
        val = float(str(raw).strip())
    if not math.isfinite(val) or val < lo or val > hi:
        raise ValueError(f"Invalid float env var {key}={raw!r}; expected finite in [{lo}, {hi}]")
    return val


def _xp_of(arr: Any):
    """Return cupy if ``arr`` is a cupy ndarray, else numpy (without eagerly importing cupy)."""
    mod = type(arr).__module__
    if mod.startswith("cupy"):
        import cupy as cp
        return cp
    return np


def _safe_mul(w: Any, x: Any, xp: Any):
    """Multiply ``w * x`` while ensuring exact ``0.0`` wherever ``w == 0.0`` (warning-free under ``invalid='raise'``)."""
    mask = (w == 0.0)
    x_safe = xp.where(mask, 0.0, x)
    return xp.where(mask, 0.0, w * x_safe)


def _validate_scales(name: str, scales: tuple[tuple[str, float], ...]) -> None:
    for k, v in scales:
        fv = float(v)
        if not math.isfinite(fv) or fv <= 0.0:
            raise ValueError(f"AdStabilizationPolicy.{name}[{k!r}]={v!r} must be finite and > 0")


def _scaled(scales: tuple[tuple[str, float], ...], mult: float) -> tuple[tuple[str, float], ...]:
    if mult == 1.0:
        return scales
    return tuple((k, float(v) * float(mult)) for k, v in scales)


def _gain_of(policy: "AdStabilizationPolicy", species: str) -> float:
    for k, g in policy.species_gains:
        if k == species:
            return float(g)
    return 1.0


@dataclass(frozen=True)
class AdStabilizationPolicy:
    """Immutable stabilization policy bound once per coupled window / operator."""

    enabled: bool = False
    samf_held_massflux: bool = False
    tempo_held_precip: bool = False
    tempo_increment_damping: bool = False
    phase1_tendency_damping: bool = False
    satmedmf_held_massflux: bool = False
    satmedmf_damping: bool = False
    coupled_moist_weight: bool = True
    lagged_rate_scale: float = 1.0
    grad_precision: str | None = None
    pool_f64_tracers: bool = False
    w_min: float = 0.0
    telemetry: bool = False
    phase1_scales: tuple[tuple[str, float], ...] = DEFAULT_PHASE1_SCALES
    phase2_scales: tuple[tuple[str, float], ...] = DEFAULT_PHASE2_SCALES
    pbl_scales: tuple[tuple[str, float], ...] = DEFAULT_PBL_SCALES
    # Opt-in (experimental) held switches of two slot twins, off unless asked for by name:
    #  - Noah-MP: the phase-change term of frozen soil held on the trajectory (NoahmpGFSTwin held_phase_change;
    #    warm snow-free columns keep the exact derivative word for word);
    #  - GSL drag: the orographic (large-scale, blocking, TOFD) tangent held at zero, the non-orographic gravity
    #    wave drag exact (GfsV17DragTwin / UgwpAdFastTwin held_orographic).
    noahmp_held_phase_change: bool = False
    drag_held_orographic: bool = False
    # Per-species gains g_k in [0, 1] on the microphysics damping weight (see GAIN_SPECIES); empty = all 1.
    species_gains: tuple[tuple[str, float], ...] = ()
    preset: str = "default"

    def __post_init__(self) -> None:
        if not math.isfinite(self.w_min) or self.w_min < 0.0 or self.w_min > 1.0:
            raise ValueError(f"w_min={self.w_min!r} must be finite in [0.0, 1.0]")
        if not math.isfinite(self.lagged_rate_scale) or self.lagged_rate_scale < 0.0 or self.lagged_rate_scale > 1.0:
            raise ValueError(f"lagged_rate_scale={self.lagged_rate_scale!r} must be finite in [0.0, 1.0]")
        if self.grad_precision is not None and self.grad_precision not in ("f64", "f32", "auto"):
            raise ValueError(f"grad_precision={self.grad_precision!r} must be None, 'f64', 'f32', or 'auto'")
        _validate_scales("phase1_scales", self.phase1_scales)
        _validate_scales("phase2_scales", self.phase2_scales)
        _validate_scales("pbl_scales", self.pbl_scales)
        if self.preset not in STAB_PRESETS:
            raise ValueError(f"preset={self.preset!r} must be one of {sorted(STAB_PRESETS)}")
        seen = set()
        for k, g in self.species_gains:
            if k not in GAIN_SPECIES:
                raise ValueError(f"species_gains[{k!r}]: not a damped species {GAIN_SPECIES}")
            if k in seen:
                raise ValueError(f"species_gains[{k!r}] given twice")
            seen.add(k)
            fg = float(g)
            if not math.isfinite(fg) or fg < 0.0 or fg > 1.0:
                raise ValueError(f"species_gains[{k!r}]={g!r} must be finite in [0.0, 1.0]")
        if not self.enabled:
            active = [
                nm for nm in (
                    "samf_held_massflux",
                    "tempo_held_precip",
                    "tempo_increment_damping",
                    "phase1_tendency_damping",
                    "satmedmf_held_massflux",
                    "satmedmf_damping",
                    "pool_f64_tracers",
                    "noahmp_held_phase_change",
                    "drag_held_orographic",
                )
                if getattr(self, nm)
            ]
            if self.species_gains:
                active.append("species_gains")
            if self.preset != "default":
                active.append(f"preset={self.preset}")
            if active or self.lagged_rate_scale != 1.0:
                raise ValueError(
                    "AdStabilizationPolicy(enabled=False) cannot set active stabilization flags: "
                    + ", ".join(active + (["lagged_rate_scale!=1.0"] if self.lagged_rate_scale != 1.0 else []))
                )

    def gain(self, species: str) -> float:
        """The trajectory-independent gain ``g_k`` on species ``k``'s damping weight (1.0 when none is set)."""
        return _gain_of(self, species)

    @classmethod
    def from_preset(cls, name: str, env: Mapping[str, str] | None = None) -> "AdStabilizationPolicy":
        """A named preset (``STAB_PRESETS``) as a policy, as ``WOOF_AD_STAB_PRESET=<name>`` gives it; ``env``
        (default empty, not the process's) may override its parts.  ``AdStabilizationPolicy.from_preset("6h")``."""
        if name not in STAB_PRESETS or name == "default":
            raise ValueError(f"no stabilisation preset {name!r}; the presets are "
                             + ", ".join(sorted(k for k in STAB_PRESETS if k != "default")))
        return cls.from_env({**dict(env or {}), "WOOF_AD_STAB_PRESET": name})

    @classmethod
    def disabled(cls, *, telemetry: bool = False) -> "AdStabilizationPolicy":
        return cls(enabled=False, telemetry=bool(telemetry))

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "AdStabilizationPolicy":
        e = os.environ if env is None else env
        pr_raw = e.get("WOOF_AD_STAB_PRESET")
        preset = str(pr_raw).strip().lower() if pr_raw is not None and str(pr_raw).strip() else "default"
        if preset not in STAB_PRESETS:
            raise ValueError(f"Invalid WOOF_AD_STAB_PRESET={pr_raw!r}; expected one of {sorted(STAB_PRESETS)}")
        st_raw = e.get("WOOF_AD_STABILIZE")
        st_set = st_raw is not None and bool(str(st_raw).strip())
        enabled = _env_bool(e, "WOOF_AD_STABILIZE", False)
        if preset != "default":
            # THE BREAKAGE THIS PREVENTS: a preset asked for beside an explicit WOOF_AD_STABILIZE=0 would be
            # dropped without a word, and the run would report a 6 h setting it never used.
            if st_set and not enabled:
                raise ValueError(
                    f"WOOF_AD_STAB_PRESET={preset} needs the stabilization on; WOOF_AD_STABILIZE={st_raw!r} "
                    "turns it off (unset it or set it to 1)")
            enabled = True
        telemetry = _env_bool(e, "WOOF_AD_TELEMETRY", enabled)
        if not enabled:
            # THE BREAKAGE THIS PREVENTS: a held switch set without the stabilization would be ignored, and the
            # run's derivative would be the exact one the user asked to replace.
            for key in ("WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE", "WOOF_AD_STAB_DRAG_HELD_ORO"):
                if _env_bool(e, key, False):
                    raise ValueError(f"{key}=1 needs WOOF_AD_STABILIZE=1 (or WOOF_AD_STAB_PRESET=6h)")
            return cls(enabled=False, telemetry=telemetry)
        gp_raw = e.get("WOOF_AD_STAB_GRAD_PREC", "f64")
        gp = str(gp_raw).strip().lower() if gp_raw is not None and str(gp_raw).strip() else "f64"
        if gp not in ("f64", "f32", "auto"):
            raise ValueError(f"Invalid WOOF_AD_STAB_GRAD_PREC={gp_raw!r}; expected 'f64', 'f32', or 'auto'")
        base = STAB_PRESETS[preset]
        number_gain = _env_float(e, "WOOF_AD_STAB_NUMBER_GAIN", base["number_gain"], lo=0.0, hi=1.0)
        precip_gain = _env_float(e, "WOOF_AD_STAB_PRECIP_GAIN", base["precip_gain"], lo=0.0, hi=1.0)
        scale_mult = _env_float(e, "WOOF_AD_STAB_SCALE_MULT", base["scale_mult"], lo=1e-6, hi=1e6)
        gains = tuple((k, number_gain) for k in NUMBER_SPECIES if number_gain != 1.0) + tuple(
            (k, precip_gain) for k in PRECIP_SPECIES if precip_gain != 1.0)
        return cls(
            enabled=True,
            samf_held_massflux=_env_bool(e, "WOOF_AD_STAB_SAMF_HELD_MF", True),
            tempo_held_precip=_env_bool(e, "WOOF_AD_STAB_TEMPO_HELD_PRECIP", True),
            tempo_increment_damping=_env_bool(e, "WOOF_AD_STAB_TEMPO_DAMP", True),
            phase1_tendency_damping=_env_bool(e, "WOOF_AD_STAB_PHASE1_DAMP", True),
            satmedmf_held_massflux=_env_bool(e, "WOOF_AD_STAB_PBL_HELD_MF", True),
            satmedmf_damping=_env_bool(e, "WOOF_AD_STAB_PBL_DAMP", True),
            coupled_moist_weight=_env_bool(e, "WOOF_AD_STAB_COUPLED_MOIST", True),
            lagged_rate_scale=_env_float(e, "WOOF_AD_STAB_LAGGED_RATE_SCALE", base["lagged_rate_scale"],
                                         lo=0.0, hi=1.0),
            grad_precision=gp,
            pool_f64_tracers=_env_bool(e, "WOOF_AD_STAB_POOL_F64_TRACERS", True),
            w_min=_env_float(e, "WOOF_AD_STAB_W_MIN", 0.0, lo=0.0, hi=1.0),
            telemetry=telemetry,
            phase1_scales=_scaled(DEFAULT_PHASE1_SCALES, scale_mult),
            phase2_scales=_scaled(DEFAULT_PHASE2_SCALES, scale_mult),
            pbl_scales=_scaled(DEFAULT_PBL_SCALES, scale_mult),
            noahmp_held_phase_change=_env_bool(e, "WOOF_AD_STAB_NOAHMP_HELD_PHASE_CHANGE",
                                               bool(base["noahmp_held_phase_change"])),
            drag_held_orographic=_env_bool(e, "WOOF_AD_STAB_DRAG_HELD_ORO", bool(base["drag_held_orographic"])),
            species_gains=gains,
            preset=preset,
        )

    def cache_key(self) -> tuple:
        """Deterministic hashable key covering every setting that changes twin behavior or kernels."""
        return (
            self.enabled,
            self.samf_held_massflux,
            self.tempo_held_precip,
            self.tempo_increment_damping,
            self.phase1_tendency_damping,
            self.satmedmf_held_massflux,
            self.satmedmf_damping,
            self.coupled_moist_weight,
            self.lagged_rate_scale,
            self.grad_precision,
            self.pool_f64_tracers,
            self.w_min,
            self.phase1_scales,
            self.phase2_scales,
            self.pbl_scales,
            self.noahmp_held_phase_change,
            self.drag_held_orographic,
            self.species_gains,
            self.preset,
        )

    def effective_modes(self, *, analytical_f32: bool) -> dict[str, str]:
        """Explicitly report the effective hold/damping mode for each scheme given backend precision."""
        if not self.enabled:
            return {
                "samf": "exact",
                "tempo": "exact",
                "satmedmf": "exact",
                "phase1": "exact",
                "lagged_rate": "exact",
                "noahmp": "exact",
                "drag": "exact",
                "species_gains": "none",
                "preset": "default",
            }
        return {
            "noahmp": "held_phase_change" if self.noahmp_held_phase_change else "exact",
            "drag": "held_orographic" if self.drag_held_orographic else "exact",
            "species_gains": (",".join(f"{k}={g:g}" for k, g in self.species_gains) or "none"),
            "preset": self.preset,
            "samf": "held_massflux" if self.samf_held_massflux else "exact",
            "tempo": (
                ("increment_damping" if self.tempo_increment_damping else "exact")
                if analytical_f32
                else (
                    "held_precip+increment_damping"
                    if (self.tempo_held_precip and self.tempo_increment_damping)
                    else ("held_precip" if self.tempo_held_precip else ("increment_damping" if self.tempo_increment_damping else "exact"))
                )
            ),
            "satmedmf": (
                ("output_damping" if self.satmedmf_damping else "exact")
                if analytical_f32
                else ("held_massflux" if self.satmedmf_held_massflux else "exact")
            ),
            "phase1": "tendency_damping" if self.phase1_tendency_damping else "exact",
            "lagged_rate": f"scale={self.lagged_rate_scale:g}" if self.lagged_rate_scale != 1.0 else "exact",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "samf_held_massflux": self.samf_held_massflux,
            "tempo_held_precip": self.tempo_held_precip,
            "tempo_increment_damping": self.tempo_increment_damping,
            "phase1_tendency_damping": self.phase1_tendency_damping,
            "satmedmf_held_massflux": self.satmedmf_held_massflux,
            "satmedmf_damping": self.satmedmf_damping,
            "coupled_moist_weight": self.coupled_moist_weight,
            "lagged_rate_scale": self.lagged_rate_scale,
            "grad_precision": self.grad_precision,
            "pool_f64_tracers": self.pool_f64_tracers,
            "w_min": self.w_min,
            "telemetry": self.telemetry,
            "phase1_scales": dict(self.phase1_scales),
            "phase2_scales": dict(self.phase2_scales),
            "pbl_scales": dict(self.pbl_scales),
            "noahmp_held_phase_change": self.noahmp_held_phase_change,
            "drag_held_orographic": self.drag_held_orographic,
            "species_gains": dict(self.species_gains),
            "preset": self.preset,
        }


def _smooth_weight(r2, w_min: float, xp):
    """Smooth bounded trajectory weight ``w = w_min + (1 - w_min) / (1 + r^2)`` in float64.

    Exact ``1.0`` where ``r^2 == 0``; monotone in ``[w_min, 1.0]``; non-finite ``r^2`` maps to ``w_min``.
    """
    r2_safe = xp.where(xp.isfinite(r2) & (r2 >= 0.0), r2, xp.inf)
    w = float(w_min) + (1.0 - float(w_min)) / (1.0 + r2_safe)
    return xp.where(xp.isfinite(w), w, float(w_min))


def compute_phase1_weights(
    tend_fwd: Mapping[str, Any],
    policy: AdStabilizationPolicy,
) -> dict[str, Any] | None:
    """Compute trajectory-frozen float64 diagonal weights ``W(x_traj)`` for Phase-1 tendencies."""
    if not (policy.enabled and policy.phase1_tendency_damping):
        return None
    if not tend_fwd:
        return {}
    scales = dict(policy.phase1_scales)
    sample = next(iter(tend_fwd.values()))
    xp = _xp_of(sample)
    weights: dict[str, Any] = {}

    if policy.coupled_moist_weight:
        moist_keys = [k for k in tend_fwd if k in COUPLED_MOIST_TEND_KEYS and k in scales]
        if moist_keys:
            r2_moist = None
            for k in moist_keys:
                s = float(scales[k])
                t64 = xp.asarray(tend_fwd[k], dtype=xp.float64)
                rk2 = (t64 / s) ** 2
                r2_moist = rk2 if r2_moist is None else xp.maximum(r2_moist, rk2)
            if r2_moist is not None:
                w_moist = _smooth_weight(r2_moist, policy.w_min, xp)
                for k in moist_keys:
                    weights[k] = w_moist

        mom_keys = [k for k in tend_fwd if k in COUPLED_MOMENTUM_TEND_KEYS and k in scales]
        if mom_keys:
            r2_mom = None
            for k in mom_keys:
                s = float(scales[k])
                t64 = xp.asarray(tend_fwd[k], dtype=xp.float64)
                rk2 = (t64 / s) ** 2
                r2_mom = rk2 if r2_mom is None else xp.maximum(r2_mom, rk2)
            if r2_mom is not None:
                w_mom = _smooth_weight(r2_mom, policy.w_min, xp)
                for k in mom_keys:
                    weights[k] = w_mom

    for k, arr in tend_fwd.items():
        if k in weights:
            continue
        s = scales.get(k)
        if s is None:
            continue
        t64 = xp.asarray(arr, dtype=xp.float64)
        weights[k] = _smooth_weight((t64 / float(s)) ** 2, policy.w_min, xp)

    # per-species gains: a new array per key (the coupled keys share one weight array, never scaled in place)
    for sp, g in policy.species_gains:
        key = "d" + sp
        if key in weights and float(g) != 1.0:
            weights[key] = float(g) * weights[key]

    return weights


def apply_phase1_damping(
    fields: Mapping[str, Any],
    weights: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Apply diagonal trajectory weight ``W`` symmetrically (identical in TL and AD)."""
    if not weights:
        return dict(fields)
    out: dict[str, Any] = {}
    for k, arr in fields.items():
        w = weights.get(k)
        if w is None:
            out[k] = arr
            continue
        xp = _xp_of(w) if type(w).__module__.startswith("cupy") else _xp_of(arr)
        w_dev = xp.asarray(w, dtype=xp.float64)
        a64 = xp.asarray(arr, dtype=xp.float64)
        if w_dev.shape != a64.shape:
            raise ValueError(f"Phase-1 damping weight shape mismatch for {k!r}: {w_dev.shape} vs {a64.shape}")
        scaled = _safe_mul(w_dev, a64, xp)
        orig_dtype = getattr(arr, "dtype", None)
        out[k] = scaled.astype(orig_dtype) if (orig_dtype is not None and orig_dtype != xp.float64) else scaled
    return out


def compute_phase2_weights(
    theta0: Any,
    theta_out: Any,
    species_in: Mapping[str, Any],
    species_out: Mapping[str, Any],
    policy: AdStabilizationPolicy,
) -> tuple[Any, Any] | tuple[None, None]:
    """Compute trajectory-frozen ``(w_mp, w_sfc)`` for Phase-2 (TEMPO) increment damping."""
    if not (policy.enabled and policy.tempo_increment_damping):
        return None, None
    xp = _xp_of(theta0)
    scales = dict(policy.phase2_scales)
    dth = xp.asarray(theta_out, dtype=xp.float64) - xp.asarray(theta0, dtype=xp.float64)
    s_th = float(scales.get("theta", 0.5))
    r2 = (dth / s_th) ** 2
    for name, q_in in species_in.items():
        if name not in species_out or name not in scales:
            continue
        s_q = float(scales[name])
        dq = xp.asarray(species_out[name], dtype=xp.float64) - xp.asarray(q_in, dtype=xp.float64)
        r2 = r2 + (dq / s_q) ** 2
    w_mp = _smooth_weight(r2, policy.w_min, xp)
    w_sfc = xp.min(w_mp, axis=0) if w_mp.ndim >= 2 else w_mp
    return w_mp, w_sfc


def apply_phase2_damping_tl(
    dtheta0: Any,
    dspecies0: Mapping[str, Any],
    raw_out: Mapping[str, Any],
    w_mp: Any,
    w_sfc: Any,
    gains: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Exact linear paired Phase-2 TL damping ``L = B + W (J - B)`` with safe zero endpoints; species ``k`` uses
    ``W_k = g_k W`` when ``gains`` names it (``g_k = 0``: the species' tangent passes through unchanged)."""
    if w_mp is None:
        return dict(raw_out)
    xp = _xp_of(w_mp) if type(w_mp).__module__.startswith("cupy") else _xp_of(raw_out["theta"])
    w = xp.asarray(w_mp, dtype=xp.float64)
    one_m = 1.0 - w
    dth0_64 = xp.asarray(dtheta0, dtype=xp.float64)
    dth_out = _safe_mul(one_m, dth0_64, xp) + _safe_mul(w, xp.asarray(raw_out["theta"], dtype=xp.float64), xp)
    dq_out = {}
    for k, v in raw_out["species"].items():
        dq0_64 = xp.asarray(dspecies0[k], dtype=xp.float64)
        g = float((gains or {}).get(k, 1.0))
        wk, one_mk = (w, one_m) if g == 1.0 else (g * w, 1.0 - g * w)
        dq_out[k] = _safe_mul(one_mk, dq0_64, xp) + _safe_mul(wk, xp.asarray(v, dtype=xp.float64), xp)
    ws = xp.asarray(w_sfc, dtype=xp.float64) if w_sfc is not None else xp.min(w, axis=0)
    dsfc_out = {k: _safe_mul(ws, xp.asarray(v, dtype=xp.float64), xp) for k, v in raw_out["surface"].items()}
    return {"theta": dth_out, "species": dq_out, "surface": dsfc_out}


def apply_phase2_damping_ad_split(
    atheta: Any,
    aspecies: Mapping[str, Any],
    asurface: Mapping[str, Any] | None,
    w_mp: Any,
    w_sfc: Any,
    gains: Mapping[str, float] | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any, dict[str, Any]]:
    """Exact algebraic transpose of :func:`apply_phase2_damping_tl` (same ``gains``) with host/device
    normalization."""
    xp = _xp_of(w_mp) if (w_mp is not None and type(w_mp).__module__.startswith("cupy")) else _xp_of(atheta)
    at64 = xp.asarray(atheta, dtype=xp.float64)
    aq64 = {k: xp.asarray(v, dtype=xp.float64) for k, v in aspecies.items()}
    asfc_in = asurface or {}
    if w_mp is None:
        return at64, aq64, {k: xp.asarray(v, dtype=xp.float64) for k, v in asfc_in.items()}, None, {}
    w = xp.asarray(w_mp, dtype=xp.float64)
    one_m = 1.0 - w
    ws = xp.asarray(w_sfc, dtype=xp.float64) if w_sfc is not None else xp.min(w, axis=0)
    at_j = _safe_mul(w, at64, xp)
    at_byp = _safe_mul(one_m, at64, xp)
    aq_j, aq_byp = {}, {}
    for k, v in aq64.items():
        g = float((gains or {}).get(k, 1.0))
        wk, one_mk = (w, one_m) if g == 1.0 else (g * w, 1.0 - g * w)
        aq_j[k] = _safe_mul(wk, v, xp)
        aq_byp[k] = _safe_mul(one_mk, v, xp)
    asfc_j = {k: _safe_mul(ws, xp.asarray(v, dtype=xp.float64), xp) for k, v in asfc_in.items()}
    return at_j, aq_j, asfc_j, at_byp, aq_byp


def compute_pbl_column_weight(
    f_snap: Mapping[str, Any],
    policy: AdStabilizationPolicy,
) -> Any | None:
    """Compute trajectory-frozen per-column weight ``w_pbl(col)`` for SATMEDMF pure-FP32 damping."""
    if not (policy.enabled and policy.satmedmf_damping):
        return None
    scales = dict(policy.pbl_scales)
    heat = f_snap.get("kinematic_surface_upward_sensible_heat_flux_reduced_by_surface_roughness_and_vegetation")
    evap = f_snap.get("surface_upward_specific_humidity_flux")
    rbsoil = f_snap.get("bulk_richardson_number_at_lowest_model_level")
    ref = heat if heat is not None else (evap if evap is not None else rbsoil)
    if ref is None:
        return None
    xp = _xp_of(ref)
    r2 = xp.zeros(ref.reshape(-1).shape, dtype=xp.float64)
    if heat is not None and "heat" in scales:
        r2 = r2 + (xp.asarray(heat, dtype=xp.float64).reshape(-1) / float(scales["heat"])) ** 2
    if evap is not None and "evap" in scales:
        r2 = r2 + (xp.asarray(evap, dtype=xp.float64).reshape(-1) / float(scales["evap"])) ** 2
    if rbsoil is not None and "neg_rbsoil" in scales:
        neg_rb = xp.maximum(0.0, -xp.asarray(rbsoil, dtype=xp.float64).reshape(-1))
        r2 = r2 + (neg_rb / float(scales["neg_rbsoil"])) ** 2
    return _smooth_weight(r2, policy.w_min, xp)


def field_norm_stats(arr: Any) -> dict[str, Any]:
    """Compute overflow-proof, strictly JSON-safe FP64 scaled L2 norm, max-abs, and nonfinite stats."""
    xp = _xp_of(arr)
    a64 = xp.asarray(arr, dtype=xp.float64)
    total = int(a64.size)
    if total == 0:
        return {
            "size": 0,
            "finite": 0,
            "nonfinite": 0,
            "max_abs": 0.0,
            "l2": 0.0,
            "rms": 0.0,
            "l2_overflow": False,
            "first_nonfinite_flat": None,
        }
    fin_mask = xp.isfinite(a64)
    n_fin = int(xp.count_nonzero(fin_mask))
    n_nonfin = total - n_fin
    first_nf: int | None = None
    if n_nonfin > 0:
        nf_idx = xp.flatnonzero(~fin_mask)
        first_nf = int(nf_idx[0])
    if n_fin == 0:
        return {
            "size": total,
            "finite": 0,
            "nonfinite": n_nonfin,
            "max_abs": None,
            "l2": None,
            "rms": None,
            "l2_overflow": False,
            "first_nonfinite_flat": first_nf,
        }
    fin_vals = a64[fin_mask] if n_nonfin > 0 else a64.ravel()
    abs_vals = xp.abs(fin_vals)
    max_abs = float(xp.max(abs_vals))
    l2_overflow = False
    if max_abs == 0.0:
        l2: float | None = 0.0
        rms: float | None = 0.0
    else:
        scaled = abs_vals / max_abs
        sum_sq = float(xp.sum(scaled * scaled))
        sqrt_ss = math.sqrt(sum_sq)
        if sqrt_ss > 0.0 and max_abs > (1.7976931348623157e308 / sqrt_ss):
            l2 = None
            l2_overflow = True
        else:
            l2 = max_abs * sqrt_ss
        rms = max_abs * math.sqrt(sum_sq / float(n_fin))
    return {
        "size": total,
        "finite": n_fin,
        "nonfinite": n_nonfin,
        "max_abs": max_abs,
        "l2": l2,
        "rms": rms,
        "l2_overflow": l2_overflow,
        "first_nonfinite_flat": first_nf,
    }


def state_telemetry_record(
    step: int,
    stage: str,
    state: Mapping[str, Any],
    *,
    scalar_names: Sequence[str] = (),
    slot_counts: Mapping[str, Mapping[str, int]] | None = None,
    lagged_rate: Any = None,
    pool: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a strictly JSON-serializable telemetry record for one step/stage of TL or AD."""
    fields: dict[str, Any] = {}
    total_nonfinite = 0
    for k, v in state.items():
        if v is None:
            continue
        st = field_norm_stats(v)
        fields[k] = st
        total_nonfinite += int(st["nonfinite"])
        if k == "scalars" and getattr(v, "ndim", 0) >= 2 and scalar_names:
            rows: dict[str, Any] = {}
            for idx, nm in enumerate(scalar_names):
                if idx < v.shape[0]:
                    rows[str(nm)] = field_norm_stats(v[idx])
            fields["scalars_by_species"] = rows
    if lagged_rate is not None:
        lr_st = field_norm_stats(lagged_rate)
        fields["lagged_rate"] = lr_st
        total_nonfinite += int(lr_st["nonfinite"])
    if pool is not None:
        pool_nonfin = 0
        pool_max = 0.0
        arrays_checked = 0
        first_nf_key: str | None = None
        first_nf_flat: int | None = None

        def _walk_pool_arrays(obj: Any, prefix: str = "") -> None:
            nonlocal pool_nonfin, pool_max, arrays_checked, first_nf_key, first_nf_flat
            if obj is None:
                return
            if hasattr(obj, "shape") and getattr(obj, "ndim", 0) > 0:
                arrays_checked += 1
                pst = field_norm_stats(obj)
                nf = int(pst["nonfinite"])
                pool_nonfin += nf
                if nf > 0 and first_nf_key is None:
                    first_nf_key = prefix or "<array>"
                    first_nf_flat = pst["first_nonfinite_flat"]
                if pst["max_abs"] is not None and pst["max_abs"] > pool_max:
                    pool_max = float(pst["max_abs"])
                return
            if isinstance(obj, Mapping):
                for pk, pv in obj.items():
                    sub = f"{prefix}.{pk}" if prefix else str(pk)
                    _walk_pool_arrays(pv, sub)
                return
            if isinstance(obj, (tuple, list)):
                # Host-staged DerivPool checkpoints are 4-tuples (layout, arrays_dict, dtype_name, f64_fields)
                # or legacy 2-tuples (layout, arrays_dict); skip layout/metadata dicts containing only shapes.
                if (
                    len(obj) in (2, 4)
                    and isinstance(obj[1], Mapping)
                    and (len(obj) == 2 or (obj[2] is None or isinstance(obj[2], str)))
                ):
                    _walk_pool_arrays(obj[1], prefix)
                    return
                for idx, item in enumerate(obj):
                    sub = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
                    _walk_pool_arrays(item, sub)

        _walk_pool_arrays(pool)
        fields["carried_pool"] = {
            "nonfinite": pool_nonfin,
            "max_abs": pool_max,
            "arrays_checked": arrays_checked,
            "first_nonfinite_key": first_nf_key,
            "first_nonfinite_flat": first_nf_flat,
        }
        total_nonfinite += pool_nonfin
    rec: dict[str, Any] = {
        "step": int(step),
        "stage": str(stage),
        "total_nonfinite": total_nonfinite,
        "fields": fields,
    }
    if slot_counts is not None:
        rec["slot_counts"] = {str(s): dict(c) for s, c in slot_counts.items()}
    return rec


def format_telemetry_line(rec: Mapping[str, Any]) -> str:
    """One-line human-readable telemetry summary for logs."""
    flds = rec.get("fields", {})
    parts = []
    for key in ("rho_theta", "rho_u", "rho", "rho_w", "scalars", "lagged_rate"):
        if key in flds:
            st = flds[key]
            l2_s = "OVF" if st.get("l2_overflow") else ("NONE" if st["l2"] is None else f"{st['l2']:.3e}")
            mx_s = "NONE" if st["max_abs"] is None else f"{st['max_abs']:.3e}"
            parts.append(f"{key}:l2={l2_s},max={mx_s}")
    return (
        f"[ad-telemetry] step={rec['step']} stage={rec['stage']} "
        f"nonfinite={rec['total_nonfinite']} " + " ".join(parts)
    )
