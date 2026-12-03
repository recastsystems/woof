"""Opt-in inner-step sub-cycling for Thompson microphysics on the WOOF-ArWen column route.

THE DEFECT THIS CLOSES (Item #14, LONG-STEP-FIX.md):
On long global steps (e.g. 360 s at 60 km, 600-720 s at 120 km), calling Thompson (mp_physics 8/28)
once over the whole model step overshoots precipitation/rain water just as TEMPO did before
woof.core.tempo_substep.  Because woof/core/microphysics.py is pinned by E1's generated Thompson
adjoint and existing suites must keep their exact default bytes, this sub-cycling lives here as an
opt-in helper (thompson_inner_seconds > 0; default 0.0 = single call, byte-identical).
"""
from __future__ import annotations

import math

LONG_STEP_IDENTITY = "thompson-arwen-column-long-step-v1"

#: Incremental surface precipitation fields summed across inner calls (mm over the model step).
_STEP_SUM_FIELDS = ("rainncv", "snowncv", "graupelncv", "hailncv", "cloudncv")


def substep_plan(dt: float, inner_seconds: float) -> tuple[int, float]:
    """Return ``(n_calls, dt_sub)`` for a model step ``dt`` and opt-in inner cap ``inner_seconds``.

    When ``inner_seconds <= 0`` or ``dt <= inner_seconds``, returns ``(1, float(dt))`` so the
    single-call path executes untouched.
    """
    dt_f = float(dt)
    inner_f = float(inner_seconds or 0.0)
    if not (dt_f > 0.0) or not math.isfinite(dt_f):
        raise ValueError(f"dt must be positive and finite, got {dt!r}")
    if inner_f < 0.0 or not math.isfinite(inner_f):
        raise ValueError(f"thompson_inner_seconds must be non-negative and finite, got {inner_seconds!r}")
    if inner_f == 0.0 or dt_f <= inner_f:
        return 1, dt_f
    n_calls = max(int(math.ceil(dt_f / inner_f)), 1)
    return n_calls, dt_f / float(n_calls)


def apply_substepped(step_fn, state, cfg, dt: float, *, inner_seconds: float = 0.0,
                     refl_10cm_due: bool = False):
    """Run ``step_fn(state, cfg, dt_sub, refl_10cm_due=...)`` across ``substep_plan(dt, inner_seconds)``.

    State stays on the device across inner calls with zero host sync.  Running-total buckets
    (rainnc, snownc, graupelnc, ...) are accumulated inside ``step_fn`` itself; incremental
    per-step amounts (rainncv, snowncv, graupelncv, ...) are summed across inner calls so the
    returned MicrophysicsDiagnostics reports the full model step's precipitation.  Reflectivity
    is requested only on the final inner call.
    """
    n_calls, dt_sub = substep_plan(dt, inner_seconds)
    if n_calls == 1:
        return step_fn(state, cfg, float(dt), refl_10cm_due=refl_10cm_due)

    summed = {}
    last = None
    for idx in range(n_calls):
        is_last = idx == n_calls - 1
        diag = step_fn(state, cfg, dt_sub, refl_10cm_due=(refl_10cm_due and is_last))
        for field in _STEP_SUM_FIELDS:
            val = getattr(diag, field, None)
            if val is None:
                continue
            if field not in summed:
                summed[field] = val.copy()
            else:
                summed[field] = summed[field] + val
        last = diag

    if not summed:
        return last
    # Return a diagnostics object of the same class with the summed per-step increments.
    from dataclasses import is_dataclass, replace
    if is_dataclass(last):
        return replace(last, **summed)
    for field, total in summed.items():
        setattr(last, field, total)
    return last
