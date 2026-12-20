"""WOOF_MYNN_W30=1: a rewritten MYNN vertical transport and plume (experimental, opt-in, off by default).

What it changes in the WRF 4.6.1 and GSD 4.1 MYNN (bl_mynn_version wrf_461, gsd_41):

* the column solves work in dry mixing ratios over dry-air mass, with every interface flux in both
  of its layers, the mass flux upwind and implicit, and the top layer in the solve.  Water going
  in is projected onto nonnegative vapour, liquid and ice of the same total, in place of the
  moisture repair; heat is solved as an enthalpy flux, so theta_l alone is not what it conserves;
* TKE: a negative production is taken implicitly, so the solve itself keeps TKE positive.  The
  result keeps the limits of the scheme it replaces: 0.001 to 150 m2 s-2 in wrf_461, a floor of
  0.0001 and no ceiling in gsd_41.  Cells held at each are counted (:func:`limits_record`);
* the plumes: w**2 is integrated exactly through each layer in place of the limited velocity step
  and the one-layer overshoot, entrainment is exponential, a stalled plume stops alone instead of
  stopping the rest, the surface heat-flux limiter is gone, condensate is an equilibrium liquid
  and ice mix at any height (WRF allows none below 100 m), and plume ice is transported as ice;
* GSD 4.1's decay limit on the carried cloud fraction is gone.

A column that cannot go on (a value that is not finite, or less water in a layer than its sinks
take) stops the run with its cause by name (:data:`STOPS`).

It is a different closure, not a port: no WRF or NOAA build has it and no skill has been measured.
The water budget defect of the default forms is fixed without it (correct-mode MY2,
woof/correct_mode.py).

The kernels are the ordinary unit with woof/core/kernels/w30/mynn_pbl.cu.diff applied in memory;
under WOOF_REGIONAL_FAST_LIBM=1 also the fast form's binary32 helpers, from mynn_pbl_fast.cu.diff.
Refused under strict numerics, WRF-exact and with an adjoint attached.
"""
from __future__ import annotations

import os
from pathlib import Path

ENV = "WOOF_MYNN_W30"
VERSIONS = ("wrf_461", "gsd_41")
#: The MYNN v6.1 edits (mynn_pbl_v61.py) whose text this form replaces: the
#: surface density and the dew limit of the tendency solve.
V61_REPLACED = ("A1", "A2")
_DIR = Path(__file__).with_name("kernels") / "w30"

#: Why a column stopped: the low bits of the NaN the kernels return (mynn_w30_stop in
#: kernels/w30/mynn_pbl.cu.diff).  0 is a NaN the kernels did not name.
STOPS = (
    "a value that is not a number came in from outside the boundary layer",
    "the turbulence energy solve gave a value that is not finite",
    "the water variance solve gave a value that is not finite",
    "a plume carries mass through the ground or the top of the column",
    "a diffusivity or a plume mass flux is negative or not finite",
    "a layer holds less water than its sinks and the plumes take in one step",
    "a plume's water, temperature or pressure is negative or not finite",
    "a plume's entrainment rate is negative or not finite",
    "a plume's kinetic energy is not finite",
)
#: TKE limits of the scheme each version replaces, m2 s-2 (q squared, as qke): floor, ceiling.
QKE_LIMITS = {"wrf_461": (1.0e-3, 150.0), "gsd_41": (1.0e-4, None)}
_REDUCE: dict[str, object] = {}
#: Per device: [cell-steps at the floor, cell-steps at the ceiling, cell-steps], uint64.
_HELD: dict[int, object] = {}


def enabled() -> bool:
    """True when ``WOOF_MYNN_W30=1``; refused where a run promises the source's own MYNN."""
    raw = os.environ.get(ENV, "").strip()
    if raw in ("", "0"):
        return False
    if raw != "1":
        raise ValueError(f"{ENV} takes 1 or 0, got {raw!r}")
    from woof.core import regional_speed
    if regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict":
        raise ValueError(f"{ENV}=1 is refused under strict numerics and WRF-exact: "
                         "those runs are the source MYNN word for word")
    if regional_speed._adjoint_attached():
        raise ValueError(f"{ENV}=1 is refused with an adjoint attached: the tape has no rules for it")
    return True


def check_version(bl_mynn_version: str) -> None:
    if bl_mynn_version not in VERSIONS:
        raise ValueError(f"{ENV}=1 rewrites the wrf_461 and gsd_41 MYNN; bl_mynn_version="
                         f"{bl_mynn_version!r} is another source and would run unchanged")


def _applied(source: str, *names: str) -> str:
    from woof.core.kernel_diffs import apply_in_order
    for name in names:
        source = apply_in_order((_DIR / f"{name}.diff").read_text(encoding="utf-8"), source,
                                label=name, switch=ENV)
    return source


def fast_source(source: str) -> str:
    """The fast ``mynn_pbl.cu`` text of this form, from the ordinary unit's."""
    return _applied(source, "mynn_pbl.cu", "mynn_pbl_fast.cu")


def unit_source(source: str) -> str:
    """What a process without fast libm compiles for ``mynn_pbl.cu``: ``source`` itself unless the switch is on."""
    return _applied(source, "mynn_pbl.cu") if enabled() else source


def check_step(tendencies, fields, bl_mynn_version: str) -> None:
    """After one step: stop the run on a named cause, and count the cells the TKE limits hold."""
    import cupy as cp
    from woof.core import health_ledger
    if not _REDUCE:
        _REDUCE["stop"] = cp.ReductionKernel(
            "float32 word", "uint32 bits",
            "isnan(word) ? 1u << min(__float_as_uint(word) & 4194303u, 31u) : 0u",
            "a | b", "bits = a", "0", "gpuwm_mynn_w30_stop")
        _REDUCE["held"] = cp.ReductionKernel(
            "float32 word, float32 limit", "uint64 n", "word == limit ? 1 : 0",
            "a + b", "n = a", "0", "gpuwm_mynn_w30_held")
    stop, held = _REDUCE["stop"], _REDUCE["held"]
    status = (stop(tendencies["du"][0]) | stop(fields["qke"]) | stop(fields["qsq"])).reshape(1)

    def describe(bits: int) -> None:
        causes = "; ".join(STOPS[i] if i < len(STOPS) else STOPS[0] for i in range(32) if bits >> i & 1)
        raise FloatingPointError(f"{ENV}=1 stopped: {causes}. Run without {ENV} for the released MYNN"
                                 + health_ledger.deferred_note())

    bits = health_ledger.read_status(status, site="mynn-w30", describe=describe)
    if bits:
        describe(bits)
    floor, ceiling = QKE_LIMITS[bl_mynn_version]
    qke = fields["qke"]
    device = int(cp.cuda.runtime.getDevice())
    count = _HELD.get(device)
    if count is None:
        count = _HELD[device] = cp.zeros(3, dtype=cp.uint64)
    count[0] += held(qke, floor)
    if ceiling is not None:
        count[1] += held(qke, ceiling)
    count[2] += qke.size


def limits_record() -> dict:
    """Share of cell-steps the TKE floor and ceiling held so far in this process; ``{}`` when the form never ran."""
    total = [0, 0, 0]
    for count in _HELD.values():
        total = [a + int(b) for a, b in zip(total, count.get())]
    if not total[2]:
        return {}
    return {"tke_floor_share": total[0] / total[2], "tke_ceiling_share": total[1] / total[2],
            "tke_ceiling_cell_steps": total[1], "cell_steps": total[2]}
