# SPDX-License-Identifier: Apache-2.0
"""The door's words of ``--inner-physics simplified`` (EXPERIMENTAL, off by default): its refusals, metrics, blocks and
receipt lines. Importable without a card or CuPy; the model is :mod:`woof.hex.ad.compiled.simplified_model`."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from . import simplified_physics as SP

LAND_KEYS = ("tskin", "tsoil")
#: the --metric words the diagnostics give (means over the region's interior cells at the window end)
SURFACE_METRICS = ("t2m", "q2m", "u10", "v10")
INNER_PHYSICS_CHOICES = ("simplified",)
#: what --inner-physics simplified adds, for the door's line and the receipt
INNER_PHYSICS_COVERS = (
    "simplified linearised physics after TEMPO each step, for an inner loop: a grey broadband radiation (not RRTMG), "
    "a bulk Louis surface layer with a K-profile boundary layer and implicit vertical mixing of theta, qv and the "
    "edge wind (not MYNN-EDMF or the MYNN surface layer), and a two-layer force-restore skin and soil temperature on "
    "land (not the RUC land model); tskin and tsoil join the state; 2 m and 10 m diagnostics for --metric "
    "t2m, q2m, u10, v10; snow, soil moisture, sea-surface temperature and sea ice held")
#: the longest window its gradient has been checked over: adjoint-test on the 30,120-cell 3 km region, dt 20 s, 90 steps
#: (docs/differentiable/COMPILED-REVERSE.md). A longer window runs with one line saying so.
CHECKED_WINDOW_S = 1800.0

HELP = ("EXPERIMENTAL, off by default, with --compiled-model regional-moist: simplified adds, after TEMPO each step, "
        "SIMPLIFIED linearised physics for an inner loop (a grey broadband radiation, a bulk surface layer with a "
        "K-profile boundary layer, a two-layer force-restore land), with the skin and top-soil temperature in the "
        "state and --metric t2m, q2m, u10, v10. These are NOT adjoints of the hrrrv5 schemes (not RRTMG, not "
        "MYNN-EDMF or the MYNN surface layer, not the RUC land model): the forward that is differentiated is a "
        "different model from the forecast. Checked for windows up to 30 minutes "
        "(docs/differentiable/COMPILED-REVERSE.md)")
KEEP_HELP = ("with --inner-physics simplified: the pieces that run, a comma list of " + ", ".join(SP.PIECES)
             + " (default: all three); a piece left out is absent from the model; land without radiation is refused "
             "(its gradient leaves its finite difference within 15 minutes)")


class InnerPhysicsRefusal(Exception):
    """Refused by name before any card is taken."""


def refuse_words(args: Any, *, regional: bool) -> None:
    """--inner-physics and --inner-physics-keep, and the surface metrics, where they do not apply. ``regional``: the
    door is running --compiled-model regional-moist."""
    inner = getattr(args, "inner_physics", None)
    keep = getattr(args, "inner_physics_keep", None)
    metric = getattr(args, "metric", None)
    if not regional:
        if inner or keep is not None:
            raise InnerPhysicsRefusal("--inner-physics and --inner-physics-keep run only with --reverse compiled "
                                      "--compiled-model regional-moist (the physics is added to that model)")
        return
    if keep is not None and not inner:
        raise InnerPhysicsRefusal("--inner-physics-keep is a word of --inner-physics simplified")
    if inner:
        try:
            SP.keep_of(keep)
        except ValueError as error:
            raise InnerPhysicsRefusal(str(error)) from None
    if metric in SURFACE_METRICS and not inner:
        raise InnerPhysicsRefusal(f"--metric {metric} is a surface diagnostic of --inner-physics simplified; the "
                                  "regional moist model alone has no surface")


def metrics_of(args: Any, base: Sequence[str]) -> tuple[str, ...]:
    return tuple(base) + (SURFACE_METRICS if getattr(args, "inner_physics", None) else ())


def surface_metric_and_seed(model: Any, end: Mapping[str, Any], metric: str, cells) -> tuple[float, dict]:
    """J = the mean of a 2 m / 10 m diagnostic over the cells at the window end (binary64 from binary32) and its
    derivative as a cotangent of the end state (every state key, tskin and tsoil included)."""
    import cupy as cp
    import numpy as np
    diag, cache = model.diagnose_surface(end)
    cells = np.asarray(cells, dtype=np.int64)
    w = np.zeros((model.n_cells,), dtype=np.float32)
    w[cells] = 1.0 / float(cells.size)
    J = float(np.sum(w.astype(np.float64) * cp.asnumpy(diag[metric]).astype(np.float64)))
    seed = model.diagnose_surface_adjoint(cache, {metric: cp.asarray(w)})
    return J, seed


def land_blocks(model: Any) -> tuple[tuple[str, str, None], ...]:
    """The adjoint-test's extra state blocks of a model with the simplified land."""
    return tuple((k, k, None) for k in getattr(model, "land_keys", ()))


def state_keys(model: Any, base: Sequence[str]) -> tuple[str, ...]:
    return tuple(getattr(model, "state_keys", base))


def host_need_extra(cells: int, edges: int, levels: int, steps: int) -> int:
    """Host bytes of the physics' own step states (one more state a step, the skin and soil), binary32."""
    state = 4 * ((levels * (cells + 1)) * (2 + 8) + levels * (edges + 1) + 2 * (cells + 1))
    return int(steps * state)


def build(args: Any, grid: Path, init: Path, start: Path, *, dt: float, **kwargs: Any):
    """The model the door runs: the simplified-physics one when --inner-physics simplified, else None."""
    if not getattr(args, "inner_physics", None):
        return None
    from .simplified_model import SimplifiedPhysicsRegionalModel
    return SimplifiedPhysicsRegionalModel(grid, init, start, dt=dt, keep=SP.keep_of(getattr(args, "inner_physics_keep",
                                                                                            None)), **kwargs)


def receipt_words(model: Any) -> dict:
    if not getattr(model, "land_keys", None):
        return {"inner_physics": None}
    return {"inner_physics": {"name": "simplified", "keep": list(model.keep), "covers": INNER_PHYSICS_COVERS,
                              "not": "adjoints of RRTMG, MYNN-EDMF, the MYNN surface layer or the RUC land model",
                              "checked_window_s": CHECKED_WINDOW_S}}
