# SPDX-License-Identifier: Apache-2.0
"""The 100 m large-eddy (LES) configuration of the regional adjoint: its suite and its stabilisers.

Experimental and opt-in.  A configuration with ``km_opt=2`` (1.5-order TKE)
or ``km_opt=3`` (3-D Smagorinsky) is checked against :data:`LES_SUITE`
instead of the regional suite: Kessler or Thompson microphysics, no boundary
layer, surface layer, land or radiation scheme, constant surface fluxes
(``isfflx=0``), ``diff_opt=2``, periodic lateral boundaries.

The exact adjoint of a turbulent 100 m storm agrees with finite differences
of the engine only over short windows (about 30 s on the 100 m storm cases;
docs/adjoint.md, the window table).  The stabilisers below change the
linear model the adjoint is the transpose of, so the gradient is no longer
the derivative of the forward: each is **approximate**, off by default, and
named in ``Adjoint.info["approximate"]`` when on.  Each acts the same way on
the tangent-linear and on the adjoint, so the pair stays an exact transpose.

``sgs_k="exact"|"held"``
    ``"held"`` holds the eddy viscosity of the diffusion operators at its
    forward value (the derivative through the subgrid coefficient is left out).
``eddy_viscosity="exact"|<scale>``
    the diffusion operators' eddy viscosity multiplied by ``scale`` (>= 1).
``filter6="exact"|<scale>``
    the 6th-order filter's coefficient multiplied by ``scale`` (>= 1).
``lowpass="exact"|<gamma>``
    after each step, a self-adjoint 2-D spectral low-pass
    ``exp(-gamma (|k| / k_nyquist)^4)`` on every prognostic field's cotangent
    (periodic domains only).
``damping="exact"|<tau_s>``
    after each step, every prognostic field's cotangent multiplied by
    ``exp(-dt / tau_s)``.

No CuPy import at module level: the CPU tests read the tables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

__all__ = ["CLOUD_WATER", "CLOUD_WATER_REASON", "RAIN_WATER", "RAIN_WATER_REASON", "TKE", "TKE_REASON",
           "LES_SUITE", "is_les", "check_les_config",
           "refuse_les_seeds", "les_responses", "Stabilisers", "STABILISER_FIELDS", "lowpass_weights",
           "apply_lowpass"]

#: option -> (allowed values, what it is)
LES_SUITE = {
    "km_opt": ((2, 3), "1.5-order TKE or 3-D Smagorinsky closure"),
    "diff_opt": ((2,), "diffusion in physical space"),
    "mp_physics": ((1, 8), "Kessler or Thompson microphysics"),
    "bl_pbl_physics": ((0,), "no boundary-layer scheme (the closure mixes vertically)"),
    "sf_sfclay_physics": ((0,), "no surface-layer scheme"),
    "sf_surface_physics": ((0,), "no land surface"),
    "ra_lw_physics": ((0,), "no longwave radiation"),
    "ra_sw_physics": ((0,), "no shortwave radiation"),
    "cu_physics": ((0,), "no cumulus scheme"),
    "isfflx": ((0,), "constant surface fluxes (tke_heat_flux, tke_drag_coefficient)"),
    "diff_6th_opt": ((0, 2), "6th-order filter off, or monotonic"),
    "specified": ((False,), "periodic lateral boundaries"),
    "nested": ((False,), "a domain with no parent"),
    "moist": ((True,), "moist run"),
    "moist_adv_opt": ((1,), "positive-definite moist advection"),
    "scalar_adv_opt": ((0, 1), "ordinary or positive-definite advection of the number scalars"),
    "momentum_adv_opt": ((1,), "standard momentum advection"),
    "rk_ord": ((3,), "third-order Runge-Kutta"),
}


def is_les(cfg) -> bool:
    """True for a configuration the LES suite judges (``km_opt`` 2 or 3)."""
    return getattr(cfg, "km_opt", None) in (2, 3)


def check_les_config(cfg) -> None:
    """Raise ``RefusedOption`` naming the first option outside :data:`LES_SUITE`."""
    from woof.ad.regional.suite import RefusedOption, refuse_gfs_v17_words, refuse_horizontal_orders
    refuse_gfs_v17_words(cfg, "the regional adjoint's large-eddy configuration")
    refuse_horizontal_orders(cfg, "the regional adjoint's large-eddy configuration")
    for option, (allowed, what) in LES_SUITE.items():
        value = getattr(cfg, option, None)
        if option in ("ra_lw_physics", "ra_sw_physics"):
            from woof.config import radiation_scheme_ids
            value = radiation_scheme_ids(cfg)[0 if option == "ra_lw_physics" else 1]
            value = 0 if value in (-1, None) else value
        if value not in allowed:
            raise RefusedOption(
                f"{option}={value!r} is not supported by the regional adjoint's large-eddy configuration "
                f"(supported: {', '.join(repr(a) for a in allowed)}: {what})")
    if getattr(cfg, "open_x", False) or getattr(cfg, "open_y", False):
        raise RefusedOption("open lateral boundaries are not supported by the regional adjoint's large-eddy "
                            "configuration (supported: periodic boundaries)")


#: ``Adjoint(tke=...)``: allow (the default) or refuse a seed on, and the gradient with respect to, the TKE carrier.
TKE = ("refuse", "allow")

#: Why the TKE carrier is refused when opted out (the stop message and ``Adjoint.info["refused_responses"]``).
TKE_REASON = ("tke was explicitly refused by the caller (Adjoint(tke='refuse'))")

#: ``Adjoint(cloud_water=...)``: allow (the default) or refuse a seed on, and the gradient with respect to, cloud water.
CLOUD_WATER = ("refuse", "allow")

#: Why cloud water is refused when opted out.
CLOUD_WATER_REASON = ("cloud water (qc) was explicitly refused by the caller (Adjoint(cloud_water='refuse'))")

#: ``Adjoint(rain_water=...)``: allow (the default since 3.0.11, with one log line) or refuse a seed on, and the
#: gradient with respect to,
#: rain water in the large-eddy configuration with Kessler microphysics (``mp_physics=1``).
RAIN_WATER = ("refuse", "allow")

#: Why rain water with Kessler is refused.  Measured on feat/308-les's parents, sm_120 (RTX 5070 Ti), one step against
#: finite differences of the engine on columns where nothing switches and the 6th-order filter's limiter does not flip.
RAIN_WATER_REASON = (
    "with Kessler, one step of the rain-water (qr) gradient reads a steady 2 to 5 % off finite differences of the "
    "engine on columns where nothing switches (les48-tke-kessler +5.0 %, les48-tke-kessler-diff6off -2.2 %, "
    "les48-smag-kessler-diff6off -3.6 %), while every large-eddy kernel, kessler_column among them, is right by "
    "itself; the term is not yet traced. Over a window of more than one step rain water reaches the other fields "
    "through its weight in the buoyancy, so their gradients carry part of that error. Thompson's rain water is "
    "not refused")


#: The card pool one recorded large-eddy step takes: RECORD_POOL_FIXED + RECORD_POOL_PER_CELL x cells.  Fitted to
#: the two measured sizes on an RTX 5070 Ti: les48-tke-thompson (48 x 48 x 50) 2,149 MiB, les-tke-kessler
#: (128 x 128 x 50) 6,760 MiB.
RECORD_POOL_FIXED = 1.463e9
RECORD_POOL_PER_CELL = 6866.0
#: Beyond the pool the process holds about 51 MiB per multiprocessor (the compiled kernels' stacks) and 0.5 GB of
#: context (docs/adjoint.md, "What the checks show (large-eddy)").
PER_SM_BYTES = 51 * 2 ** 20
CONTEXT_BYTES = 2 ** 29


def checkpoint_memory(cells: int, state_bytes: int, slots: int, sms: int, slots_on_card: bool) -> dict:
    """Card and host bytes a checkpointed large-eddy window needs: one recorded step, the process's fixed part, and
    each stored slot (a copy of the state) on the card or, by default, in page-locked host memory.  Measured on
    les48-tke-thompson over 48 steps: the process held 4,994 MiB with 2, 8 and 24 slots kept on the host."""
    card = RECORD_POOL_FIXED + RECORD_POOL_PER_CELL * cells + PER_SM_BYTES * sms + CONTEXT_BYTES
    per_slot = int(state_bytes)
    return {"card": int(card + (per_slot * slots if slots_on_card else 0)),
            "host": int(0 if slots_on_card else per_slot * slots), "per_slot": per_slot,
            "card_fixed": int(card)}


def slots_that_fit(cells: int, state_bytes: int, sms: int, slots_on_card: bool, card_bytes: int,
                   host_bytes: int) -> int:
    """The most checkpoint slots a large-eddy window holds on this card (and host); 0 when even one does not fit."""
    need = checkpoint_memory(cells, state_bytes, 0, sms, slots_on_card)
    if need["card"] > card_bytes:
        return 0
    room = (card_bytes - need["card"]) if slots_on_card else host_bytes
    return int(room // max(need["per_slot"], 1))


def refuse_checkpoint_memory(cells, state_bytes, slots, sms, slots_on_card, card_bytes, host_bytes) -> None:
    """Raise ``RefusedOption`` before the run when ``slots`` checkpoint slots of this window cannot fit the card's
    memory (and, for slots kept on the host, the host's free memory), naming how many do.  Breakage it prevents:
    a long window that runs for minutes and then stops out of memory (a 600-step window with 40 slots ran out of
    card memory twice on a 16 GB card)."""
    from woof.ad.regional.suite import RefusedOption
    need = checkpoint_memory(cells, state_bytes, slots, sms, slots_on_card)
    gib = 2.0 ** 30
    if need["card"] <= card_bytes and need["host"] <= host_bytes:
        return
    fit = slots_that_fit(cells, state_bytes, sms, slots_on_card, card_bytes, host_bytes)
    where = "on the card" if slots_on_card else "in host memory"
    raise RefusedOption(
        f"a checkpointed large-eddy window with {slots} slots needs about {need['card'] / gib:.1f} GiB of card "
        f"memory (one recorded step and the process's fixed part{', and the slots' if slots_on_card else ''}; the "
        f"card has {card_bytes / gib:.1f} GiB) and {need['host'] / gib:.1f} GiB of host memory (free: "
        f"{host_bytes / gib:.1f} GiB), each slot {need['per_slot'] / gib:.2f} GiB {where}. "
        + (f"At most {fit} slots fit: pass slots={fit} or fewer." if fit > 0 else
           "No slot count fits: one recorded step of this domain does not fit this card."))


#: The large-eddy kernels only one closure launches (every other kernel of the family runs in both).
CLOSURE_KERNELS = {2: ("wrf_tke_km", "wrf_tke_rhs"), 3: ("wrf_smag3d_km",)}


def kernels_for(cfg) -> tuple:
    """The closure-specific kernels of the ``les`` family this configuration launches."""
    return CLOSURE_KERNELS.get(int(getattr(cfg, "km_opt", 0)), ())


_RAIN_NOTED: list[bool] = []


def note_rain_water() -> None:
    """One log line, once per process, for a rain-water seed in the large-eddy configuration with Kessler."""
    if _RAIN_NOTED:
        return
    _RAIN_NOTED.append(True)
    import sys
    print(f"woof adjoint: rain water (qr) with Kessler in the large-eddy configuration: {RAIN_WATER_REASON} "
          "(docs/adjoint.md)", file=sys.stderr, flush=True)


def refuse_les_seeds(seeds, *, tke: str = "refuse", cloud_water: str = "allow",
                     rain_water: str = "allow") -> None:
    """Raise ``RefusedOption`` for a seed on a field the large-eddy configuration refuses.

    ``tke`` and ``cloud_water`` are the ``Adjoint`` options (``cloud_water`` is
    ``"allow"`` outside the large-eddy configuration with Thompson).  Breakage it
    prevents: a measure on the TKE carrier, or on cloud water with Thompson,
    handed a gradient that disagrees with finite differences of the engine
    (``TKE_REASON``, ``CLOUD_WATER_REASON``).
    """
    from woof.ad.regional.suite import RefusedOption
    if rain_water == "refuse" and "qr" in seeds:
        raise RefusedOption(f"a seed on rain water (qr) is refused in the large-eddy configuration with Kessler: "
                            f"{RAIN_WATER_REASON}. Seed other fields, or pass rain_water='allow' to measure it")
    if cloud_water == "refuse" and "qc" in seeds:
        raise RefusedOption(f"a seed on cloud water (qc) is refused in the large-eddy configuration with Thompson: "
                            f"{CLOUD_WATER_REASON}. Seed other fields, or pass cloud_water='allow' to measure it")
    if tke == "refuse" and "tke" in seeds:
        raise RefusedOption(f"a seed on the TKE carrier (tke) is refused by the regional adjoint: {TKE_REASON}. "
                            "Seed other fields, or pass tke='allow' to measure it")


def les_responses(grads: dict, *, tke: str = "refuse", cloud_water: str = "allow", rain_water: str = "allow") -> dict:
    """Leave the refused fields out of ``grads`` (in place); returns {field: reason} for what was left out."""
    refused = {}
    if rain_water == "refuse" and "qr" in grads:
        grads.pop("qr")
        refused["qr"] = RAIN_WATER_REASON
    if cloud_water == "refuse" and "qc" in grads:
        grads.pop("qc")
        refused["qc"] = CLOUD_WATER_REASON
    if tke == "refuse" and "tke" in grads:
        grads.pop("tke")
        refused["tke"] = TKE_REASON
    return refused


#: the fields whose cotangent the step stabilisers act on (those the state has)
STABILISER_FIELDS = ("u", "v", "w", "thp", "mup", "php", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr",
                     "tke", "h_diabatic")


def _number(name: str, value, *, default: float, minimum: float) -> float:
    if value == "exact":
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be 'exact' or a number, not {value!r}")
    v = float(value)
    if v < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}, not {v:g}")
    return v


@dataclass(frozen=True)
class Stabilisers:
    """The stabilisers of one ``Adjoint`` (all "exact", i.e. off, by default)."""

    sgs_k: str = "exact"
    eddy_viscosity: float = 1.0
    filter6: float = 1.0
    lowpass: float = 0.0
    damping: float = 0.0

    @classmethod
    def from_options(cls, *, sgs_k="exact", eddy_viscosity="exact", filter6="exact", lowpass="exact",
                     damping="exact") -> "Stabilisers":
        if sgs_k not in ("exact", "held"):
            raise ValueError(f"sgs_k must be 'exact' or 'held', not {sgs_k!r}")
        return cls(sgs_k=sgs_k,
                   eddy_viscosity=_number("eddy_viscosity", eddy_viscosity, default=1.0, minimum=1.0),
                   filter6=_number("filter6", filter6, default=1.0, minimum=1.0),
                   lowpass=_number("lowpass", lowpass, default=0.0, minimum=0.0),
                   damping=_number("damping", damping, default=0.0, minimum=0.0))

    @property
    def kernel_wrapped(self) -> bool:
        return self.sgs_k == "held" or self.eddy_viscosity != 1.0 or self.filter6 != 1.0

    @property
    def step_filtered(self) -> bool:
        return self.lowpass > 0.0 or self.damping > 0.0

    def approximate(self) -> dict:
        """The stabilisers that are on (each makes the gradient approximate)."""
        out = {}
        if self.sgs_k == "held":
            out["sgs_k"] = "held"
        if self.eddy_viscosity != 1.0:
            out["eddy_viscosity"] = self.eddy_viscosity
        if self.filter6 != 1.0:
            out["filter6"] = self.filter6
        if self.lowpass > 0.0:
            out["lowpass"] = self.lowpass
        if self.damping > 0.0:
            out["damping"] = self.damping
        return out


@lru_cache(maxsize=32)
def _weights_np(ny: int, nx: int, gamma: float) -> np.ndarray:
    ky = np.fft.fftfreq(ny) * 2.0          # in [-1, 1): |k| / k_nyquist
    kx = np.fft.rfftfreq(nx) * 2.0         # in [0, 1]
    k2 = ky[:, None] ** 2 + kx[None, :] ** 2
    return np.exp(-float(gamma) * k2 ** 2)


def lowpass_weights(ny: int, nx: int, gamma: float):
    """exp(-gamma (|k|/k_nyquist)^4) on the rfft2 grid, float64 (NumPy)."""
    return _weights_np(int(ny), int(nx), float(gamma))


def apply_lowpass(arr, gamma: float, *, ny: int, nx: int):
    """The low-pass on the periodic core ``[..., :ny, :nx]`` of ``arr`` (CuPy, in a new array of the derivative's type).

    A staggered field's duplicate face (index ``nx`` of u, ``ny`` of v) is left
    as it is, so the operator on the whole array is the filter on the core and
    the identity on the face: symmetric, hence its own transpose.
    """
    import cupy as cp
    from woof.ad.regional.precision import W
    a = arr.astype(W.dtype, copy=True)
    if gamma <= 0.0:
        return a
    w = cp.asarray(lowpass_weights(ny, nx, gamma), dtype=W.dtype)
    core = a[..., :ny, :nx]
    a[..., :ny, :nx] = cp.fft.irfft2(cp.fft.rfft2(core, axes=(-2, -1)) * w, s=(ny, nx), axes=(-2, -1))
    return a
