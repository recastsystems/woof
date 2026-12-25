# SPDX-License-Identifier: Apache-2.0
"""The door of ``--reverse compiled --compiled-model regional-moist`` (EXPERIMENTAL, off by default) on adjoint-test
and sensitivity. The model: :mod:`woof.hex.ad.compiled.regional` (what it is and is not is said there, in every line
the door prints and in every receipt).

adjoint-test on this model is a finite-difference check of the gradient: J (the --metric over the region and levels
at the window end) is differentiated by the reverse, and for each state block the gradient's directional derivative
along the block's own gradient direction is compared with centred differences of the model's forward at three
perturbation sizes. It also runs the repeat test (two reverses, byte for byte) and the zero test (the reverse of a
zero cotangent). The model has no tangent-linear, so there is no dot test on this route.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Sequence

#: the --metric words of this model: means over the region's interior cells and the levels at the window end
METRICS = ("theta_m", "rho_theta", "qv")
#: the state blocks the gradient is checked on: (name, the state key, the scalar indices or None)
BLOCKS = (("rho", "rho", None), ("rho_theta", "rho_theta", None), ("rho_u", "rho_u", None), ("rho_w", "rho_w", None),
          ("qv", "scalars", (0,)), ("condensate qc qr qi qs qg", "scalars", (1, 2, 3, 4, 5)),
          ("numbers ni nr", "scalars", (6, 7)))
#: the perturbation sizes of the finite-difference check: the largest change in a block is SIZE x 1e-3 of the block's
#: largest value (a scalar is changed by at most SIZE x 1e-3 of its own value, so it keeps its sign)
FD_SIZES = (0.1, 1.0, 10.0)
FD_UNIT = 1e-3
#: a block passes when, at one of the sizes, the ratio of the finite difference to the gradient's directional
#: derivative is within FD_BAR of 1. THE BREAKAGE IT CATCHES: a wrong or missing derivative in a block (a missing
#: rule, a dropped coupling term) puts every size's ratio off by more than the bar.
FD_BAR = 0.10
#: a block's finite differences are RESOLVED when at two neighbouring sizes they agree with each other within this
#: fraction (of the gradient's directional derivative where that is larger); a block with no size inside FD_BAR is "outside" (a FAIL) only when resolved, else "not resolved" (named,
#: not judged). THE BREAKAGE IT PREVENTS: a block whose differences are below the binary32 forward's noise (the
#: hydrometeor numbers under a theta_m measure: 20.3, 1.63 and 0.71 at the three sizes over 5 steps) failed the door
#: while every block it could judge agreed; a wrong derivative still fails, because its differences agree with each
#: other and not with it (rho_u at 15 minutes: 0.839, 0.855, 0.854).
FD_RESOLVED = 0.05
#: and only where both, or the gradient's own claim, change the measure by at least this many times its rounding (:func:`j_rounding`). THE BREAKAGE IT
#: PREVENTS (22 Dec 2026, 10,752-cell 3 km region, 5 steps, every option on): the condensate block changed J = 283.1 by
#: 8.8e-8, two runs of the same command part by 7e-8, and the door failed or passed by whether two such differences
#: happened to agree within FD_RESOLVED (4.39e-8 and 4.49e-8 in one run, 4.35e-8 and 3.91e-8 in the next).
FD_ROUNDINGS = 10.0


def j_rounding(j: float, values: int) -> float:
    """The rounding of a mean of ``values`` binary32 numbers of size ``j``, each off by half a last place at random."""
    return abs(j) * 2.0 ** -24 / max(int(values), 1) ** 0.5


def judge_block(ad: float, fds: Sequence[float], *, sizes: Sequence[float] = FD_SIZES, rounding: float = 0.0) -> str:
    """'passed' (one size within FD_BAR of the gradient's directional derivative), 'outside' (no size within it, and
    the finite differences resolved) or 'not resolved'. ``rounding`` is the measure's own (:func:`j_rounding`)."""
    import math
    if ad != 0.0 and any(math.isfinite(f) and abs(f / ad - 1.0) <= FD_BAR for f in fds):
        return "passed"
    # what the gradient claims counts as what the forward shows does: a gradient far too large on a block that hardly
    # moves the measure is outside, not unresolved
    seen = [2.0 * size * max(abs(f), abs(ad)) >= FD_ROUNDINGS * rounding for size, f in zip(sizes, fds)]
    for a, b, both in zip(fds, fds[1:], (x and y for x, y in zip(seen, seen[1:]))):
        largest = max(abs(a), abs(b), abs(ad))
        if both and math.isfinite(a) and math.isfinite(b) and largest > 0.0 and abs(a - b) <= FD_RESOLVED * largest:
            return "outside"
    return "not resolved"


#: the repeat test's bar on the relative L2 difference of two reverses of one forward. Accumulated in binary64
#: (--ad-grad-prec f64) the two are the same bytes; in binary32 (the default) the gather reverses' atomic additions
#: run in a different order each time and the two part at rounding level (measured on the 30,120-cell 3 km region:
#: 3.34e-05 over 5 steps, 3.95e-06 over 45). The bar is the compiled route's binary32 dot bar. THE BREAKAGE IT
#: CATCHES: a reverse that reads a stale or unwritten buffer gives answers that part far above rounding.
REPEAT_BAR_F32 = 1e-4
#: --ad-grad-prec of this model: f32 (the default, the faster) or f64
GRAD_PRECISION_DEFAULT = "f32"
#: the default timestep without a namelist.atmosphere in --case: 6 s per km of the mesh's smallest cell spacing (hex's
#: own rule; --dt sets it)
SECONDS_PER_KM = 6.0

_HISTORY = re.compile(r"^history\.(\d{4})-(\d{2})-(\d{2})_(\d{2})\.(\d{2})\.(\d{2})\.nc$")


class RegionalRefusal(Exception):
    """Refused by name before any card is taken."""


def _file_time(path: Path) -> float | None:
    """Seconds since 1970 of an MPAS file's xtime (its first record), or None."""
    import calendar
    import netCDF4
    try:
        with netCDF4.Dataset(str(path)) as d:
            if "xtime" not in d.variables:
                return None
            raw = d.variables["xtime"][0]
            text = b"".join(x for x in raw.tolist() if x).decode() if not isinstance(raw, str) else raw
    except (OSError, RuntimeError, ValueError, AttributeError):
        return None
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})_(\d{2}):(\d{2}):(\d{2})", text.strip())
    return float(calendar.timegm(tuple(int(g) for g in m.groups()))) if m else None


def driving_files(case: Path) -> list[tuple[float, Path]]:
    """[(seconds since 1970, file)] of the history files directly in ``case``, by their names."""
    import calendar
    out = []
    for p in sorted(Path(case).iterdir()):
        m = _HISTORY.match(p.name)
        if m and p.is_file():
            out.append((float(calendar.timegm(tuple(int(g) for g in m.groups()))), p))
    return out


def boundary_series(case: Path | None, start_seconds: float, window_seconds: float) -> list[tuple[float, Path]]:
    """The driving states that cover [start, start + window], as (seconds from the window start, file): every file
    inside the window and the nearest one on each side. Refused by name when the case does not cover the window."""
    if case is None:
        return []
    files = driving_files(case)
    if not files:
        raise RegionalRefusal(f"--case {case}: no history.YYYY-MM-DD_HH.MM.SS.nc files there (the driving states "
                              "the boundary zone is held at)")
    end = start_seconds + window_seconds
    before = [f for f in files if f[0] <= start_seconds]
    after = [f for f in files if f[0] >= end]
    if not before or not after:
        import datetime as dt
        say = lambda s: dt.datetime.fromtimestamp(s, dt.timezone.utc).strftime("%Y-%m-%d_%H:%M:%S")  # noqa: E731
        raise RegionalRefusal(f"--case {case}: its history files run {say(files[0][0])} to {say(files[-1][0])}, "
                              f"which does not cover the window {say(start_seconds)} to {say(end)}")
    chosen = [before[-1]] + [f for f in files if start_seconds < f[0] < end] + [after[0]]
    seen, out = set(), []
    for t, p in chosen:
        if t not in seen:
            seen.add(t)
            out.append((t - start_seconds, p))
    return out


def default_dt(grid: Path, case: Path | None = None) -> float:
    """The driving forecast's own step (config_dt in namelist.atmosphere of --case), else 6 s per km of the mesh's
    smallest cell spacing."""
    import numpy as np
    import netCDF4
    nml = Path(case) / "namelist.atmosphere" if case is not None else None
    if nml is not None and nml.is_file():
        m = re.search(r"config_dt\s*=\s*([0-9.eE+-]+)", nml.read_text(encoding="utf-8", errors="replace"))
        if m:
            return float(m.group(1))
    with netCDF4.Dataset(str(grid)) as d:
        dc = np.asarray(d.variables["dcEdge"][:], dtype=np.float64)
        radius = float(getattr(d, "sphere_radius", 6371229.0))
    if radius < 1000.0:
        dc = dc * 6371229.0
    return float(max(1.0, np.floor(SECONDS_PER_KM * float(dc.min()) / 1000.0)))


def refuse(args: argparse.Namespace, door: str) -> None:
    """Every word this model does not read, and every case it does not cover, refused by name. No card is taken."""
    from . import door as D
    if getattr(args, "dycore_only", False):
        raise RegionalRefusal("--dycore-only is the dry step of a global mesh; --compiled-model regional-moist is the "
                              "regional moist step: give one of them")
    reads = D._READS[door] | READS[door]
    defaults = D._defaults(door)
    for name, value in sorted(vars(args).items()):
        if name in reads or name not in defaults or value == defaults[name]:
            continue
        flag = "--" + name.replace("_", "-")
        why = WHY.get(name) or D._WHY.get(name, "a word of the window route, which the compiled route does not read")
        raise RegionalRefusal(f"{flag} is refused: {why}")
    for word, why in (("dycore_levels", "the levels are the init file's"),
                      ("spill_dir", "this model keeps one step's tape on the card and its step states in host "
                                    "memory; nothing spills to disk")):
        if getattr(args, word, None) is not None:
            raise RegionalRefusal(f"--{word.replace('_', '-')} is refused: {why}")
    if (getattr(args, "reverse_precision", None) or "f32") != "f32":
        raise RegionalRefusal("--reverse-precision f64 is refused: this model is binary32 throughout (the TEMPO twin "
                              "and the step tape are binary32)")
    if len(D.cards_of(args)) > 1:
        raise RegionalRefusal("--cards: this model runs on one card")
    if D.dycore_kernels_of(args) == "hoisted" and grad_precision_of(args) != "f32":
        # THE BREAKAGE THIS PREVENTS: the hoisted reverses add into binary32 gradients; with --ad-grad-prec f64 the
        # step engine would stop only after the whole forward window had run
        raise RegionalRefusal("--compiled-dycore-kernels hoisted needs a gradient type of f32 (--ad-grad-prec f32, "
                              "or no --ad-grad-prec): the hoisted reverses add into binary32 gradients")
    for word in ("seed", "dot_directions"):
        if getattr(args, word, None) is not None:
            raise RegionalRefusal(f"--{word.replace('_', '-')} is refused: this model has no tangent-linear, so there "
                                  "is no dot test; its adjoint-test is the finite-difference check along each "
                                  "block's gradient")
    from . import simplified_door as _sd
    if getattr(args, "metric", None) not in _sd.metrics_of(args, METRICS):
        raise RegionalRefusal(f"--metric {getattr(args, 'metric', None)}: this model offers "
                              f"{', '.join(_sd.metrics_of(args, METRICS))}"
                              + ("" if getattr(args, "inner_physics", None) else
                                 f" ({', '.join(_sd.SURFACE_METRICS)} with --inner-physics simplified)"))
    steps = getattr(args, "steps", None)
    if steps is not None and int(steps) < 1:
        raise RegionalRefusal(f"--steps {steps}: at least one step")
    for word in ("grid", "init"):
        path = getattr(args, word, None)
        if path is None:
            raise RegionalRefusal(f"needs --{word}: the limited-area mesh and its regional init file")
        if not Path(path).is_file():
            raise RegionalRefusal(f"--{word} {path}: no such file")
    start = getattr(args, "compiled_start", None)
    if start is not None and not Path(start).is_file():
        raise RegionalRefusal(f"--compiled-start {start}: no such file")
    case = getattr(args, "case", None)
    if case is not None and not Path(case).is_dir():
        raise RegionalRefusal(f"--case {case}: not a folder (the folder of the driving forecast's history files)")
    missing = [m for m in TWIN_MODULES if not _importable(m)]
    if missing:
        raise RegionalRefusal(f"the woof engine here has no {', '.join(missing)}: this model's TEMPO v3.2.5 twin "
                              f"lives there (measured with the engine at {ENGINE_MEASURED})")
    if D._limited_area(args.init) is None:
        raise RegionalRefusal(f"--init {args.init} is not a limited-area mesh (no lateral-boundary zone, no open "
                              "edge): this model is the regional step; a global mesh runs --dycore-only")


#: the engine modules of the TEMPO v3.2.5 twin this model runs and reverses, and the engine they were measured with
TWIN_MODULES = ("woof.ad.tempo_gfs.phase2", "woof.ad.gfs_v17.analytical.tempo325_ad_fast")
ENGINE_MEASURED = "woof source 925a052cac (int/3.0.13 line, version string 3.0.12)"


def _importable(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def engine_record() -> dict:
    """The engine version and the SHA-256 of the twin's module files, for the receipt."""
    import hashlib
    import importlib
    import importlib.util
    out = {"measured_with": ENGINE_MEASURED}
    try:
        out["gpuwm_version"] = importlib.import_module("woof").__version__
    except (ImportError, AttributeError):
        out["gpuwm_version"] = None
    for m in TWIN_MODULES + ("woof.ad.tempo_gfs.runtime",):
        spec = importlib.util.find_spec(m)
        if spec is not None and spec.origin:
            out[m] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    return out


#: the words this model reads besides the compiled route's own (_READS)
READS = {
    "adjoint-test": {"compiled_model", "compiled_start", "compiled_card_mib", "case", "metric", "box", "circle",
                     "levels", "inner_physics", "inner_physics_keep"},
    "sensitivity": {"compiled_model", "compiled_start", "compiled_card_mib", "case", "inner_physics",
                    "inner_physics_keep"},
}
#: why a word is refused on this model, where the compiled route's own sentence would be wrong here (it runs TEMPO)
WHY = {
    "tempo_image": "this model's microphysics is the woof engine's TEMPO v3.2.5 twin (GFS v17 settings), "
                   "differentiated live, not a taped image",
    "physics_mode": "this model differentiates its own forward (the dynamics and TEMPO v3.2.5), neither the exact "
                    "nor the correct forecast",
    "hrrrv5_rules": "the hrrrv5 rules are window rules; this model runs no hrrrv5 physics kernel but its TEMPO twin",
    "cumulus": "this model runs no convection scheme",
    "inner_model": "this model is the regional moist step itself, no other linear model",
}

#: card memory of the model and one step's tape, per cell and level, and the one margin over it. Measured 7 Dec 2026
#: on a 32 GB sm_120 card at 30,120 cells and 59 levels (dt 20 s): the door's process peaked at 23,860 MiB (nvidia-smi
#: per process, CUDA context included) and at 24,564 MiB on the card pool's whole-tree reading, also with the step
#: tape's budget cut to 16,000 MiB (the rest is the model, the TEMPO twin and the CUDA context). The larger is used.
#: A card with less free memory than the price is refused by name before the model is built. THE BREAKAGE IT
#: PREVENTS: on a 16 GB card (15,610 MiB free against 27,020 MiB asked at 30,120 cells and 59 levels) the run went on
#: and died 24 s later in a CuPy OutOfMemoryError traceback; a smaller tape budget or fewer --steps does not lower
#: the need (the card holds the model and one step's tape whatever the window).
CARD_BYTES_PER_CELL_LEVEL: float | None = 24_564 * 2**20 / (30120 * 59)
CARD_MARGIN = 0.10


def card_need(cells: int, levels: int) -> int | None:
    if CARD_BYTES_PER_CELL_LEVEL is None:
        return None
    return int(CARD_BYTES_PER_CELL_LEVEL * cells * levels * (1.0 + CARD_MARGIN))


def card_refusal(cells: int, levels: int, need: int, free: int, card: Any) -> str:
    """Why the card is refused: the price, the free memory and the measurement it is scaled from."""
    return (f"{cells:,} cells at {levels} levels need about {need / 2**20:,.0f} MiB of card memory and card {card} "
            f"has {free / 2**20:,.0f} MiB free. Measured on a 32 GB card: the 30,120-cell 3 km region at 59 levels "
            "peaked at 23,860 MiB (nvidia-smi, per process) and 24,564 MiB (the card pool's whole-tree reading); the "
            f"price is the larger, scaled by cells x levels, plus {CARD_MARGIN:.0%}. The card holds the model and one "
            "step's tape whatever the window, so fewer --steps does not lower it")


def host_need(cells: int, edges: int, levels: int, steps: int) -> int:
    """Host bytes of the stored step states: two states a step (before the dynamics, before TEMPO) and the lagged
    heating, binary32."""
    state = 4 * ((levels * (cells + 1)) * (2 + 8) + (levels + 1) * (cells + 1) + levels * (edges + 1))
    return int(steps * (2 * state + 4 * levels * (cells + 1)))


def grad_precision_of(args: argparse.Namespace) -> str:
    """--ad-grad-prec for this model: f32 unless f64 is asked; auto is f32 here (binary32 throughout)."""
    return "f64" if getattr(args, "ad_grad_prec", None) == "f64" else GRAD_PRECISION_DEFAULT


def _say(msg: str) -> None:
    print(msg, flush=True)


def _build(args: argparse.Namespace, door: str):
    """The model, its start and its window, after the memory check. Refusals name what is short."""
    import cupy as cp
    import netCDF4
    from . import door as D
    card = D._use_card(args)
    steps = int(args.steps or 1)
    case = Path(args.case) if getattr(args, "case", None) else None
    dt = float(args.dt) if getattr(args, "dt", None) else default_dt(Path(args.grid), case)
    start = Path(args.compiled_start) if getattr(args, "compiled_start", None) else Path(args.init)
    with netCDF4.Dataset(str(args.init)) as d:
        cells, edges = int(d.dimensions["nCells"].size), int(d.dimensions["nEdges"].size)
        levels = int(d.dimensions["nVertLevels"].size)
    free, _total = cp.cuda.runtime.memGetInfo()
    budget = int(free * 0.92)
    asked = getattr(args, "compiled_card_mib", None)
    if asked is not None:
        if int(asked) * 2**20 > free:
            raise RegionalRefusal(f"--compiled-card-mib {asked}: card {card} has {free / 2**20:,.0f} MiB free")
        budget = int(asked) * 2**20
    need = card_need(cells, levels)
    if need is not None and need > free:
        raise RegionalRefusal(card_refusal(cells, levels, need, free, card))
    from . import simplified_door as _sd
    host = host_need(cells, edges, levels, steps) + (_sd.host_need_extra(cells, edges, levels, steps)
                                                     if getattr(args, "inner_physics", None) else 0)
    avail = D._host_available()
    if avail is not None and host > 0.9 * avail:
        raise RegionalRefusal(f"{steps} steps keep about {host / 2**30:.1f} GiB of step states in host memory; "
                              f"{avail / 2**30:.1f} GiB is available. Fewer --steps")
    from .regional import COVERS, RegionalMoistCompiledModel   # after the memory checks: nothing of it before
    t0 = _file_time(start)
    if case is not None and t0 is None:
        raise RegionalRefusal(f"{start}: no xtime, so its time is not known and the driving states cannot be "
                              "placed in the window")
    series = boundary_series(case, t0 or 0.0, steps * dt)
    _say(f"woof hex {door} --reverse compiled --compiled-model regional-moist (EXPERIMENTAL): {COVERS}; card {card}; "
         f"{cells:,} cells, {levels} levels, dt {dt:g} s, {steps} step(s); start {start.name}; boundary zone held at "
         + (", ".join(f"{p.name} (+{t:g} s)" for t, p in series) if series else "the start state (no --case)"))
    if getattr(args, "inner_physics", None):
        _say(f"  --inner-physics simplified (EXPERIMENTAL): {_sd.INNER_PHYSICS_COVERS}; pieces "
             f"{', '.join(_sd.SP.keep_of(getattr(args, 'inner_physics_keep', None)))}")
        if steps * dt > _sd.CHECKED_WINDOW_S:
            _say(f"  --inner-physics simplified: a {steps * dt:g} s window is longer than the "
                 f"{_sd.CHECKED_WINDOW_S:g} s its gradient was checked over (docs/differentiable/COMPILED-REVERSE.md)")
    kernels = D.dycore_kernels_of(args)
    more = {"dycore_kernels": kernels} if kernels != "stock" else {}   # the default builds as before
    if more:
        _say(f"  --compiled-dycore-kernels {kernels} (EXPERIMENTAL): the level-hoisted binary32 reverses of ten "
             "dynamical-core kernels in place of their gather reverses (the same derivative; not bit-repeatable)")
    model = (_sd.build(args, Path(args.grid), Path(args.init), start, dt=dt, boundary_series=series or None,
                       max_vram_bytes=budget, grad_precision=grad_precision_of(args), **more)
             or RegionalMoistCompiledModel(Path(args.grid), Path(args.init), start, dt=dt,
                                           boundary_series=series or None, max_vram_bytes=budget,
                                           grad_precision=grad_precision_of(args), **more))
    from . import tempo_fast
    try:   # --compiled-tempo / --compiled-tempo-smooth (EXPERIMENTAL): swap the model's TEMPO phase two; the default
        # leaves it untouched
        model.tempo_receipt = tempo_fast.apply(model, tempo_fast.options_of(args))
    except Exception:
        model.close()
        raise
    if not tempo_fast.options_of(args).changes_nothing:
        _say(f"  --compiled-tempo {model.tempo_receipt['compiled_tempo']}"
             + (f", --compiled-tempo-smooth {model.tempo_receipt['compiled_tempo_smooth_q']:g}"
                if model.tempo_receipt["compiled_tempo_smooth_q"] is not None else "")
             + f" (EXPERIMENTAL): {model.tempo_receipt['compiled_tempo_phase2']}; the gradient of "
             + model.tempo_receipt["compiled_tempo_gradient_of"])
        if model.tempo_receipt["compiled_tempo_smooth_q"] is not None and steps * dt > SMOOTH_CHECKED_WINDOW_S:
            _say(f"  --compiled-tempo-smooth: a {steps * dt:g} s window is longer than the {SMOOTH_CHECKED_WINDOW_S:g} s "
                 "its gradient was checked to hold over; over 900 s on the 3 km check it failed on a theta_m measure "
                 "(docs/differentiable/COMPILED-REVERSE.md)")
    return model, card, steps, dt, start, series


#: the longest window --compiled-tempo-smooth's gradient was checked to hold over (8 Dec 2026, 30,120-cell 3 km case,
#: 15 steps of 20 s with --inner-physics simplified); over 45 steps it failed on a theta_m measure (rho 0.71)
SMOOTH_CHECKED_WINDOW_S = 300.0


def _region(model, args: argparse.Namespace):
    """(interior cells of the region, level indices, the region's words)."""
    import numpy as np
    from ... import ad_doors as d
    geometry = {"latCell": model.lat_cell, "lonCell": model.lon_cell}
    cells, where = d.select_cells(geometry, getattr(args, "box", None), getattr(args, "circle", None))
    cells = np.asarray([c for c in np.asarray(cells).tolist() if model.bdy_mask_cell[c] == 0], dtype=np.int64)
    if cells.size == 0:
        raise RegionalRefusal(f"the region ({where}) has no cell off the lateral-boundary zone")
    levs = d.parse_levels(getattr(args, "levels", None), model.nz)
    return cells, list(levs), where + " (interior cells only)"


def metric_and_seed(model, end: dict, metric: str, cells, levs) -> tuple[float, dict]:
    """J at the window end (binary64 from the binary32 state) and its derivative as a cotangent of the end state."""
    import cupy as cp
    import numpy as np
    from . import simplified_door as _sd
    if metric in _sd.SURFACE_METRICS:   # --inner-physics simplified: a 2 m / 10 m diagnostic
        return _sd.surface_metric_and_seed(model, end, metric, cells)
    shape = (model.nz, model.n_cells_pad)
    mask = np.zeros(shape, dtype=np.float64)
    mask[np.ix_(levs, cells)] = 1.0 / float(len(cells) * len(levs))
    seed = {}
    if metric == "rho_theta":
        J = float(np.sum(mask * cp.asnumpy(end["rho_theta"]).astype(np.float64)))
        seed["rho_theta"] = mask
    elif metric == "qv":
        J = float(np.sum(mask * cp.asnumpy(end["scalars"][0]).astype(np.float64)))
        sc = np.zeros((model.n_scalars,) + shape, dtype=np.float64)
        sc[0] = mask
        seed["scalars"] = sc
    else:   # theta_m = rho_theta / rho
        rho = cp.asnumpy(end["rho"]).astype(np.float64)
        rt = cp.asnumpy(end["rho_theta"]).astype(np.float64)
        J = float(np.sum(mask * rt / rho))
        seed["rho_theta"] = mask / rho
        seed["rho"] = -mask * rt / (rho * rho)
    return J, {k: cp.asarray(v, dtype=cp.float32) for k, v in seed.items()}


def _J(model, x0: dict, steps: int, metric: str, cells, levs) -> float:
    traj = model.forward_trajectory(x0, steps, store_for_adjoint=False)
    return metric_and_seed(model, traj["endpoint"], metric, cells, levs)[0]


def directions(model, x0: dict, grad: dict) -> dict[str, dict]:
    """Per block, the perturbation along the block's own gradient, sized as FD_SIZES / FD_UNIT say; and "whole
    state", their sum."""
    import cupy as cp
    from . import simplified_door as _sd
    out = {}
    for name, key, idx in BLOCKS + _sd.land_blocks(model):
        d = {k: cp.zeros_like(v) for k, v in x0.items()}
        g = grad[key]
        if idx is None:
            gmax = float(cp.max(cp.abs(g)))
            xmax = float(cp.max(cp.abs(x0[key] * (model.cell_keep_d if key != "rho_u" else model.edge_keep_d))))
            if gmax > 0.0:
                d[key] = g * cp.float32(FD_UNIT * xmax / gmax)
        else:
            for i in idx:
                gx = g[i] * x0[key][i]
                m = float(cp.max(cp.abs(gx)))
                if m > 0.0:
                    d[key][i] = gx / cp.float32(m) * x0[key][i] * cp.float32(FD_UNIT)
        out[name] = d
    whole = {k: sum(out[n][k] for n in out) for k in x0}
    out["whole state"] = whole
    return out


def _dot(a: dict, b: dict) -> float:
    import cupy as cp
    return float(sum(float(cp.sum(a[k].astype(cp.float64) * b[k].astype(cp.float64))) for k in a))


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, default=float) + "\n", encoding="utf-8")


def _receipt_head(door: str, args, model, card, steps, dt, start, series) -> dict:
    from .regional import COVERS, DYNAMICS
    return {"door": door, "reverse": "compiled", "compiled_model": "regional-moist", "experimental": True,
            "covers": COVERS, "grid": str(args.grid), "init": str(args.init), "start": str(start),
            "boundary_series": [{"seconds": t, "file": str(p)} for t, p in series] or "held at the start state",
            "cells": model.n_cells, "boundary_cells": model.metrics["boundary_cells"], "levels": model.nz,
            "dt_s": dt, "steps": steps, "window_s": steps * dt, "card": card, "precision": "f32",
            "dynamics": DYNAMICS, "tempo_twin": model.metrics["tempo_twin"], "engine": engine_record(),
            **_sd_receipt(model), **getattr(model, "tempo_receipt", {}),
            **({"dycore_kernels": model.dycore_kernels, "dycore_kernels_experimental": True}
               if getattr(model, "dycore_kernels", "stock") != "stock" else {})}


def _sd_receipt(model) -> dict:
    from . import simplified_door as _sd
    return _sd.receipt_words(model)


def _peak_mib(card: int) -> int | None:
    """The card's used memory now (nvidia-smi's figure, every process's), MiB."""
    import cupy as cp
    try:
        free, total = cp.cuda.runtime.memGetInfo()
        return int((total - free) / 2**20)
    except Exception:   # noqa: BLE001  (a figure for the receipt only)
        return None


def run_adjoint_test(args: argparse.Namespace) -> int:
    import cupy as cp
    import numpy as np
    from .regional import PROG_KEYS
    t_all = time.monotonic()
    out = Path(args.out)
    model, card, steps, dt, start, series = _build(args, "adjoint-test")
    from . import simplified_door as _sd
    PROG_KEYS = _sd.state_keys(model, PROG_KEYS)   # noqa: N806
    try:
        cells, levs, where = _region(model, args)
        metric = args.metric
        x0 = model.initial_state()
        t0 = time.perf_counter()
        traj = model.forward_trajectory(x0, steps)
        fwd_s = time.perf_counter() - t0
        J, seed = metric_and_seed(model, traj["endpoint"], metric, cells, levs)
        peak = [_peak_mib(card)]
        t0 = time.perf_counter()
        g1 = model.adjoint_trajectory(traj, {steps: seed})
        adj_s = time.perf_counter() - t0
        peak.append(_peak_mib(card))
        n_nan = int(sum(int(cp.isnan(g1[k]).sum()) for k in PROG_KEYS))
        g2 = model.adjoint_trajectory(traj, {steps: seed})
        repeat = int(sum(int(cp.count_nonzero(g1[k].view(cp.uint8) != g2[k].view(cp.uint8))) for k in PROG_KEYS))
        norm = sum(float(cp.sum(g1[k].astype(cp.float64) ** 2)) for k in PROG_KEYS) ** 0.5
        repeat_rel = (sum(float(cp.sum((g1[k].astype(cp.float64) - g2[k].astype(cp.float64)) ** 2))
                          for k in PROG_KEYS) ** 0.5 / norm) if norm > 0.0 else 0.0
        gprec = grad_precision_of(args)
        repeat_ok = repeat == 0 or (gprec == "f32" and repeat_rel <= REPEAT_BAR_F32)
        del g2
        gz = model.adjoint_trajectory(traj, {steps: {k: cp.zeros_like(v) for k, v in seed.items()}})
        zero = max(float(cp.max(cp.abs(gz[k]))) for k in PROG_KEYS)
        del gz, traj
        _say(f"  J = mean {metric} over {where}, {len(levs)} level(s), after {steps} step(s) = {J:.10e}; forward "
             f"{fwd_s:.1f} s, reverse {adj_s:.1f} s; repeat {repeat} B (relative {repeat_rel:.2e}, gradients "
             f"accumulated in {gprec}); zero {zero}; NaN {n_nan}")
        j_again = _J(model, x0, steps, metric, cells, levs)
        _say(f"  forward repeat: J again = {j_again:.10e} (difference {j_again - J:.3e})")
        rows, rounding = [], j_rounding(J, len(cells) * (1 if metric in _sd.SURFACE_METRICS else len(levs)))
        for name, d in directions(model, x0, g1).items():
            ad = _dot(g1, d)
            sizes = []
            for eps in FD_SIZES:
                xp = {k: x0[k] + cp.float32(eps) * d[k] for k in PROG_KEYS}
                xm = {k: x0[k] - cp.float32(eps) * d[k] for k in PROG_KEYS}
                jp = _J(model, xp, steps, metric, cells, levs)
                jm = _J(model, xm, steps, metric, cells, levs)
                fd = (jp - jm) / (2.0 * eps)
                ratio = fd / ad if ad != 0.0 else float("nan")
                sizes.append({"size": eps, "J_plus": jp, "J_minus": jm, "fd": fd, "ratio": ratio})
                _say(f"  {name:28s} size {eps:>5g}: FD {fd:+.6e}  AD {ad:+.6e}  ratio {ratio:.4f}")
            state = judge_block(ad, [s["fd"] for s in sizes], sizes=FD_SIZES, rounding=rounding)
            rows.append({"block": name, "ad": ad, "sizes": sizes, "judged": state, "passed": state == "passed"})
        failed = [r["block"] for r in rows if r["judged"] == "outside"]
        unresolved = [r["block"] for r in rows if r["judged"] == "not resolved"]
        judged = len(rows) - len(unresolved)
        passed = not failed and judged >= 2 and repeat_ok and zero == 0.0 and n_nan == 0
        verdict = "PASS" if passed else "FAIL"
        _say(f"woof hex adjoint-test --reverse compiled --compiled-model regional-moist: {verdict} (finite "
             f"differences within {FD_BAR:.0%} at one of the sizes {', '.join(f'{s:g}' for s in FD_SIZES)} in "
             f"{judged - len(failed)} of the {judged} blocks resolved" + (f"; outside: {', '.join(failed)}" if failed else "")
             + (f"; not resolved (differences below the forward's noise, not judged): {', '.join(unresolved)}"
                if unresolved else "")
             + f"; repeat {repeat} B, relative {repeat_rel:.2e} ({gprec}); zero {zero}; NaN {n_nan}; "
             f"{model.n_cells:,} cells, {model.nz} levels, dt "
             f"{dt:g} s, {steps} step(s)) -> {out / 'receipt.json'}")
        doc = _receipt_head("adjoint-test", args, model, card, steps, dt, start, series)
        doc.update({"metric": metric, "region": where, "metric_levels": [k + 1 for k in levs], "J": J,
                    "J_forward_repeat": j_again, "fd_unit": FD_UNIT, "fd_sizes": list(FD_SIZES), "fd_bar": FD_BAR,
                    "blocks": rows, "blocks_outside_bar": failed, "blocks_not_resolved": unresolved,
                    "fd_resolved": FD_RESOLVED, "fd_roundings": FD_ROUNDINGS, "j_rounding": rounding, "repeat_diff_bytes": repeat,
                    "repeat_rel_l2": repeat_rel, "repeat_bar_f32": REPEAT_BAR_F32, "grad_precision": gprec,
                    "zero_in_max_abs": zero, "n_nan": n_nan, "forward_s": round(fwd_s, 2),
                    "reverse_s": round(adj_s, 2), "card_used_mib": peak, "model_metrics": dict(model.metrics),
                    "passed": passed, "verdict": verdict, "wall_s": round(time.monotonic() - t_all, 2)})
        _write(out / "receipt.json", doc)
        return 0 if passed else 1
    finally:
        model.close()


def sensitivity(args: argparse.Namespace) -> dict:
    import cupy as cp
    import numpy as np
    from .regional import PROG_KEYS
    t_all = time.monotonic()
    out = Path(args.out)
    model, card, steps, dt, start, series = _build(args, "sensitivity")
    from . import simplified_door as _sd
    PROG_KEYS = _sd.state_keys(model, PROG_KEYS)   # noqa: N806
    try:
        cells, levs, where = _region(model, args)
        x0 = model.initial_state()
        traj = model.forward_trajectory(x0, steps)
        J, seed = metric_and_seed(model, traj["endpoint"], args.metric, cells, levs)
        g = model.adjoint_trajectory(traj, {steps: seed})
        n_nan = int(sum(int(cp.isnan(g[k]).sum()) for k in PROG_KEYS))
        fields = {f"dJ_d{k}": cp.asnumpy(g[k][..., :-1]).astype(np.float64) for k in PROG_KEYS}
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "sensitivity.npz", latCell=model.lat_cell, lonCell=model.lon_cell,
                 interior=model.interior_cell_mask(), **fields)
        passed = n_nan == 0
        rec = _receipt_head("sensitivity", args, model, card, steps, dt, start, series)
        rec.update({"metric": args.metric, "region": where, "metric_levels": [k + 1 for k in levs], "J": J,
                    "n_nan": n_nan, "fields": sorted(fields), "scalars": list(model.scalar_names),
                    "file": str(out / "sensitivity.npz"), "map": None, "valid": passed,
                    "model_metrics": dict(model.metrics), "wall_s": round(time.monotonic() - t_all, 2)})
        _write(out / "receipt.json", rec)
        _say(f"woof hex sensitivity --reverse compiled --compiled-model regional-moist (EXPERIMENTAL): J = mean "
             f"{args.metric} over {where}, {len(levs)} level(s), after {steps} step(s) = {J:.8e}; NaN {n_nan}; "
             f"no map on this route -> {out / 'sensitivity.npz'}")
        return {"fields": fields, "J": J, "receipt": rec, "out": out, "valid": passed, "passed": passed,
                "seconds": round(time.monotonic() - t_all, 3), "latCell": model.lat_cell, "lonCell": model.lon_cell}
    finally:
        model.close()
