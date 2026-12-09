# SPDX-License-Identifier: Apache-2.0
"""The front door of the EXPERIMENTAL compiled reverse: ``--reverse compiled --dycore-only`` on adjoint-test and
sensitivity, and ``SensitivitySession(..., reverse="compiled")``.

What it covers, and only that: the dry v841 dynamical core step (``CudaDryDycoreDriver.step_device``: dynamics and
scalar transport, no physics) of a global mesh, built from a real grid.nc and init.nc, on one card. Everything else asked of it is
refused by name before any card is taken (``refuse``).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

REVERSE_CHOICES = ("window", "compiled")
REVERSE_DEFAULT = "window"

COVERS = ("the dry v841 dynamical core step (dynamics and scalar transport, no physics) of a global mesh, built from "
          "a real grid.nc and init.nc, on one card")

#: --compiled-model: what the compiled route differentiates. Absent (the default): the dry dynamical core step of a
#: global mesh (--dycore-only), as before. regional-moist: EXPERIMENTAL, off by default, the regional moist step of
#: woof.hex.ad.compiled.regional (its door: regional_moist_door).
MODEL_CHOICES = ("regional-moist",)

#: Why --reverse compiled is not offered (None: offered, on the architectures and sizes below).
COMPILED_REFUSED: str | None = None  # noqa: E501  (None opens the route: one line)

#: the compute capabilities the compiled route has been measured on: sm_120 (RTX PRO 6000 Blackwell, 2026-11-26)
#: and sm_89 (RTX 4090, 3 Dec 2026: the door at 120 km x1.40962, 55 levels, in host offload: f64 worst dot
#: 1.604e-14, f32 1.104e-05, repeat 0 B, zero 0). A record, not a gate (0.7.3): the rules are compiled at run time
#: by NVRTC for the card in hand, and adjoint-test judges its own answer on every run (dot bar, repeat bytes, zero
#: test, NaN), so another architecture runs and its first adjoint-test is its check. Until 0.7.3 every other
#: architecture was refused.
ARCHS_CHECKED = ("12.0", "8.9")


def architecture_note(card: str, cc: str | None) -> str | None:
    """One line when the card's architecture is not among the measured ones; None when it is."""
    if cc in ARCHS_CHECKED:
        return None
    sm = f"sm_{cc.replace('.', '')}" if cc else "an architecture that could not be read"
    return (f"compiled reverse: {sm} (card {card}) is not among the measured architectures "
            f"({', '.join('sm_' + a.replace('.', '') for a in ARCHS_CHECKED)}); adjoint-test's dot check is its proof")


def refuse_architecture(card: str, cc: str | None) -> None:
    """Kept for callers: prints the architecture line and refuses nothing (0.7.3)."""
    line = architecture_note(card, cc)
    if line:
        print(f"woof hex: {line}", flush=True)


#: the meshes the compiled route has been checked on, as a cells limit: (largest cells, the mesh, the run that checked
#: it). THE BREAKAGE THIS PREVENTS: a mesh above the largest checked one runs rules whose agreement with the forward
#: at its size has not been seen. Adding a mesh is one row here plus its test.
SIZES_CHECKED: tuple[tuple[int, str, str], ...] = (
    (40962, "120 km x1.40962", "a whole-step door run on a home card (verify-1038)"),
    (163842, "60 km x1.163842", "a whole-step run of the door's engine call in card tape on a 96 GB sm_120 card "
                                "(55 levels, dt 360: f64 rel 7.21e-13 at 65.27 GiB, f32 rel "
                                "6.76e-5 at 64.65 GiB)"),
    (210178, "variable 60-15 km x1.210178", "a whole-step door run in card tape on a 96 GB sm_120 card (55 levels, "
                                             "dt 90: f64 worst dot 2.54e-15, card peak 61.4 GiB)"),
)
SIXTY_KM_CELLS = 163842
THIRTY_KM_CELLS = 655362


def refuse_size(cells: int, *, n_ranks: int = 1) -> None:
    """A mesh above the largest measured one runs, with one line; memory is priced against the card (choose_mode).

    Until 0.7.3 every mesh above 60 km was refused "until its whole-step run has checked it". What was measured stays
    in SIZES_CHECKED: above 60 km only the multi-rank halo transpose (``halo_ad``) has run, at 30 km (R=2, R=4) and
    15 km (R=4, R=8); the 30 km whole step stopped on a transport timeout (a multi-rank run, not this one-card door)
    and was not rerun. 15 km on one card is refused by choose_mode on its measured memory (100.26 GB allocated before
    the backward ran out at 55 levels), not here.
    """
    if n_ranks < 1:
        raise CompiledRefusal(f"n_ranks must be >= 1, got {n_ranks}. Nothing ran")
    limit, name, _how = max(SIZES_CHECKED)
    if cells <= limit:
        return
    print(f"woof hex: compiled reverse: a mesh of {cells:,} cells is above the largest measured ({name}, "
          f"{limit:,} cells); its memory is priced against the card, and adjoint-test's dot check judges it",
          flush=True)


#: --reverse-precision: the arithmetic of the compiled tangent and taped rules (f64: the true-double step)
PRECISION_CHOICES = ("f32", "f64")
PRECISION_DEFAULT = "f64"
GRAD_PRECISION_CHOICES = ("f64", "f32", "auto")
#: --compiled-dycore-kernels: the reverses of the dynamical core's kernels (engine.DYCORE_KERNELS). stock, the
#: default, is the gather reverses as before; hoisted (EXPERIMENTAL) the level-hoisted binary32 reverses of ten
#: kernels, and with host offload only the inputs those reverses read copied to the host.
DYCORE_KERNEL_CHOICES = ("stock", "hoisted")
#: hoisted: the reverse adds with atomics, so two runs of it differ in their last bits. THE BREAKAGE THE BAR CATCHES: a
#: reverse whose answer depends on more than the order of its additions (a race on a gradient, a read of an
#: uninitialised buffer). Its repeat test is the largest relative L2 difference over the state blocks between two runs,
#: held to the f32 dot bar, instead of 0 bytes.
HOISTED_REPEAT_BAR = 1e-4

#: relative whole-step dot bar of the compiled route. THE BREAKAGE IT CATCHES: a wrong derivative rule in any one of
#: the step's kernels (the tangent runs in single precision, so its rounding alone stays near 1e-5 at 60 km).
DOT_BAR = 1e-4
#: the bar by precision: f32 as above; f64, the release bar of a true-double whole step
DOT_BARS = {"f32": DOT_BAR, "f64": 1e-10}

#: the words each door's compiled route reads; any other word set away from its default is refused by name
_READS = {
    "adjoint-test": {"command", "handler", "reverse", "dycore_only", "grid", "init", "out", "card", "cards", "steps",
                     "dt", "dycore_levels", "spill_dir", "reverse_precision", "ad_grad_prec", "seed", "dot_directions",
                     "compiled_dycore_kernels", "compiled_tempo", "compiled_tempo_smooth"},
    "sensitivity": {"command", "handler", "reverse", "dycore_only", "grid", "init", "out", "card", "cards", "steps",
                    "dt", "dycore_levels", "spill_dir", "reverse_precision", "ad_grad_prec", "metric", "box", "circle", "levels",
                    "no_map", "compiled_dycore_kernels", "compiled_tempo", "compiled_tempo_smooth"},
}

#: why a word away from its default is refused on the compiled route (the rest: "a word of the window route")
_WHY = {
    "plan": "a plan package is a recording of the whole forecast with physics, which the compiled route does not cover",
    "row": "an operator row is a recorded whole-forecast plan with physics, which the compiled route does not cover",
    "mesh": "a made row records a whole forecast with physics, which the compiled route does not cover",
    "cumulus": "no physics scheme runs on the compiled route (it covers the dynamical core step only)",
    "hrrrv5_rules": "the hrrrv5 rules are window rules for physics kernels; the compiled route runs no physics",
    "tempo_image": "the TEMPO derivative image is physics; the compiled route runs no physics",
    "inner_model": "the compiled route runs the exact derivative of the dynamical core step, no other linear model",
    "physics_mode": "the compiled route runs no physics",
    "boundary_layer": "the compiled route runs no boundary layer",
    "radiation_seed": "the compiled route runs no radiation",
    "plant_error": "error planting is a window-runner feature; the compiled route has none",
    "rank_plans": "rank plans are recordings of the window route; the compiled door's ranks are --cards A,B,... (the "
                  "multi-rank halo adjoint, woof.hex.ad.compiled.halo_ad)",
    "record_ranks": "rank recordings are the window route's; the compiled door's ranks are --cards A,B,... (the "
                    "multi-rank halo adjoint, woof.hex.ad.compiled.halo_ad)",
    "gradient_mesh": "the compiled route takes its gradient on the given grid only",
    "gradient_plan": "the compiled route takes its gradient on the given grid only",
    "session": "the compiled route keeps no program loaded between gradients",
    "objectives": "the compiled route takes one metric a command",
}


class CompiledRefusal(Exception):
    """A configuration the compiled reverse does not cover, refused by name before any card is taken."""


def reverse_of(args: argparse.Namespace) -> str:
    return getattr(args, "reverse", None) or REVERSE_DEFAULT


def model_of(args: argparse.Namespace) -> str | None:
    """--compiled-model, or None: the dry global dynamical core step (--dycore-only), as before."""
    return getattr(args, "compiled_model", None)


def cards_of(args: argparse.Namespace) -> list[int]:
    """The cards of --cards A,B,... (one rank on each, in that order; a card may be named more than once: its ranks
    share it)."""
    return [int(c) for c in str(getattr(args, "cards", None) or "").split(",") if c.strip()]


def add_args(parser: argparse.ArgumentParser, door: str) -> None:
    if door == "param-grad":
        from .param_door import add_args as _param_args
        _param_args(parser)
        return
    g = parser.add_argument_group("the compiled reverse (EXPERIMENTAL: the dry dynamical-core step, one card or one rank per card with --cards; measured on sm_120 and sm_89, measured meshes up to "
                                  f"{max(SIZES_CHECKED)[1]}; another architecture or a larger mesh runs with one line, its memory priced against the card)")
    g.add_argument("--reverse", choices=REVERSE_CHOICES, default=REVERSE_DEFAULT,
                   help="EXPERIMENTAL: how the adjoint runs. window (default): the recorded window of the whole "
                        "forecast, unchanged. compiled: "
                        + ("REFUSED in this build (" + COMPILED_REFUSED + "). " if COMPILED_REFUSED else "")
                        + "the compiled reverse of " + COVERS + "; it needs "
                        "--dycore-only --grid G --init I, and refuses by name, before any card, anything it does not "
                        "cover (a plan or row with physics, any physics word). With --cards A,B,... the step runs as "
                        "one rank on each card (EXPERIMENTAL: the multi-rank halo adjoint; its scalar-transport "
                        "gradient is not the one-card gradient: they part by a relative 6.4e-3 at 120 km, 2 ranks)")
    g.add_argument("--dycore-only", action="store_true",
                   help="with --reverse compiled: run the dry dynamical core step only (dynamics and scalar transport, "
                        "no physics) started from --init on --grid")
    g.add_argument("--dycore-levels", type=int, default=None, metavar="N",
                   help="with --reverse compiled: model levels of the dynamical core (default 45, 30 km top)")
    g.add_argument("--reverse-precision", choices=PRECISION_CHOICES, default=None,
                   help="with --reverse compiled: the arithmetic of the compiled tangent and of the taped rules: f64 "
                        "(the default: the true-double step, tangent, taped rules and their tapes in double; dot bar "
                        "1e-10) or f32 (single; dot bar 1e-4); the gather reverses accumulate in double in both")
    g.add_argument("--ad-grad-prec", choices=GRAD_PRECISION_CHOICES, default=None,
                   help="EXPERIMENTAL, with --reverse compiled: the type the reverse accumulates its gradients in. f64 "
                        "(the default, also when the word is absent and HEX_AD_GRAD_PREC is unset), f32, or auto: f32 "
                        "when --reverse-precision f32 runs on a card whose double rate is 1/16 of its single rate or "
                        "less (compute capability 12.0), else f64. The dot bar is the one of "
                        "--reverse-precision")
    g.add_argument("--compiled-dycore-kernels", choices=DYCORE_KERNEL_CHOICES, default=None,
                   help="EXPERIMENTAL, off by default, with --reverse compiled: the reverses of the dynamical core's "
                        "kernels. stock (the default): the gather reverses, unchanged. hoisted: level-hoisted binary32 "
                        "reverses of ten of the step's kernels (each thread holds 4 or 8 levels; neighbours add "
                        "with atomics), and with host offload only the inputs those reverses read go to the host. The "
                        "same derivative, not byte-equal to stock and not bit-repeatable: adjoint-test judges its "
                        "repeat by relative difference. Needs --reverse-precision f32 and a gradient type of f32 "
                        "(--ad-grad-prec f32 is taken when the word is absent); refused with f64, and with --cards "
                        "of more than one card")
    g.add_argument("--spill-dir", type=Path, default=None, metavar="DIR",
                   help="with --reverse compiled on a mesh above 60,000 cells: write the recorded snapshots of 4 MiB "
                        "and up to a private folder under DIR (a fast local disk) instead of host memory; the folder "
                        "is removed when the adjoint ends (default: host memory)")
    g.add_argument("--compiled-model", choices=MODEL_CHOICES, default=None,
                   help="EXPERIMENTAL, off by default, with --reverse compiled in place of --dycore-only. "
                        "regional-moist: a limited-area mesh (--grid, its regional --init) with the v841 dynamical "
                        "core, the eight TEMPO scalars transported and TEMPO v3.2.5 with GFS v17 settings (the woof "
                        "engine's twin, not hrrrv5's RRFS-fork TEMPO) after each step, its heating lagged one step; "
                        "the whole lateral-boundary zone is HELD at the driving states of --case (history files, "
                        "interpolated in time; clamped, not MPAS's relaxation zone); no boundary layer, land, "
                        "radiation or convection (--inner-physics simplified adds simplified ones); binary32, one "
                        "card. adjoint-test checks the gradient against finite differences block by block "
                        "(docs/differentiable/COMPILED-REVERSE.md)")
    from . import simplified_door as _sd
    g.add_argument("--inner-physics", choices=_sd.INNER_PHYSICS_CHOICES, default=None, help=_sd.HELP)
    g.add_argument("--inner-physics-keep", default=None, metavar="PIECES", help=_sd.KEEP_HELP)
    g.add_argument("--compiled-start", type=Path, default=None, metavar="FILE",
                   help="with --compiled-model regional-moist: the state at the window start, a history (or init) "
                        "file of the same mesh (default: --init)")
    g.add_argument("--compiled-card-mib", type=int, default=None, metavar="MIB",
                   help="with --compiled-model regional-moist: the card memory the model and its step tape may hold "
                        "(default: 92%% of the card's free memory when it starts); a step that needs more stops by "
                        "name")
    from . import tempo_fast as _tempo
    _tempo.add_args(g)


def _defaults(door: str) -> dict:
    from ... import ad_doors as d
    parser = argparse.ArgumentParser(prog="woof hex")
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return vars(parser.parse_args([door, "--out", "_"]))


def refuse(args: argparse.Namespace, door: str) -> None:
    """Every configuration the compiled reverse does not cover, refused by name. Nothing ran when this raises."""
    compiled = reverse_of(args) == "compiled"
    from . import simplified_door as _sd   # --inner-physics: only on --compiled-model regional-moist
    try:
        _sd.refuse_words(args, regional=compiled and model_of(args) == "regional-moist" and door in _READS)
    except _sd.InnerPhysicsRefusal as error:
        raise CompiledRefusal(f"{door}: {error}. Nothing ran") from None
    if compiled and COMPILED_REFUSED:
        raise CompiledRefusal(f"{door}: {COMPILED_REFUSED}. Nothing ran")
    from . import tempo_fast as _tempo
    try:   # --compiled-tempo / --compiled-tempo-smooth: the regional moist model's TEMPO only
        _tempo.refuse(args, door)
    except _tempo.TempoOptionRefusal as error:
        raise CompiledRefusal(str(error)) from None
    if not compiled:
        if getattr(args, "compiled_dycore_kernels", None):
            raise CompiledRefusal(f"{door}: --compiled-dycore-kernels runs only with --reverse compiled: it chooses "
                                  "the compiled reverse's kernels, and the window route replays a recorded whole "
                                  "forecast with its own rules. Nothing ran")
        if (getattr(args, "dycore_only", False) or getattr(args, "dycore_levels", None) is not None
                or getattr(args, "spill_dir", None) is not None or getattr(args, "reverse_precision", None)
                or getattr(args, "ad_grad_prec", None) or getattr(args, "knobs", None)
                or getattr(args, "columns", None) is not None):
            raise CompiledRefusal(f"{door}: --dycore-only, --dycore-levels, --spill-dir, --reverse-precision, "
                                  "--ad-grad-prec, --knobs and --columns run only with --reverse compiled "
                                  "(the window route replays a recorded whole forecast). Nothing ran")
        if (getattr(args, "compiled_model", None) or getattr(args, "compiled_start", None) is not None
                or getattr(args, "compiled_card_mib", None) is not None):
            raise CompiledRefusal(f"{door}: --compiled-model, --compiled-start and --compiled-card-mib run only with "
                                  "--reverse compiled. Nothing ran")
        return
    if door == "param-grad":   # the compiled parameter gradients: their own words and refusals
        from .param_door import ParamDoorRefusal, refuse as _refuse_param
        try:
            _refuse_param(args)
        except ParamDoorRefusal as error:
            raise CompiledRefusal(str(error)) from None
        return
    if door not in _READS:
        raise CompiledRefusal(f"{door}: --reverse compiled is offered on adjoint-test and sensitivity only. "
                              "Nothing ran")
    if model_of(args) == "regional-moist":   # EXPERIMENTAL, opt-in: its own words and refusals
        from . import regional_moist_door as _regional
        from ... import ad_doors as _d
        try:
            _regional.refuse(args, door)
        except _regional.RegionalRefusal as error:
            raise CompiledRefusal(f"{door} --reverse compiled --compiled-model regional-moist: {error}. Nothing "
                                  "ran") from None
        card = _d.card_of(args)
        refuse_architecture(card, _d.compute_capability(card))   # nvidia-smi only: no card is taken
        return
    for word in ("compiled_start", "compiled_card_mib"):
        if getattr(args, word, None) is not None:
            raise CompiledRefusal(f"{door} --reverse compiled: --{word.replace('_', '-')} is a word of "
                                  "--compiled-model regional-moist. Nothing ran")
    if not getattr(args, "dycore_only", False):
        raise CompiledRefusal(
            f"{door} --reverse compiled: the compiled reverse covers {COVERS}; the door's rows and plans are the "
            "whole forecast with physics, which it does not cover. Add --dycore-only --grid GRID --init INIT, or run "
            "the default --reverse window. Nothing ran")
    defaults = _defaults(door)
    for name, value in sorted(vars(args).items()):
        if name in _READS[door] or name not in defaults or value == defaults[name]:
            continue
        flag = "--" + name.replace("_", "-")
        why = _WHY.get(name, "a word of the window route, which the compiled route does not read")
        raise CompiledRefusal(f"{door} --reverse compiled: {flag} is refused: {why}. Nothing ran")
    try:
        cards = cards_of(args)
    except ValueError:
        raise CompiledRefusal(f"{door} --reverse compiled: --cards {args.cards}: card indices A,B,... Nothing ran") \
            from None
    if len(cards) > 1 and getattr(args, "ad_grad_prec", None):
        # THE BREAKAGE THIS PREVENTS: the multi-rank reverse (halo_ad.run_multi_rank_dycore_adjoint) takes no gradient
        # type, so the word would be read on one card and dropped on several without a word.
        raise CompiledRefusal(f"{door} --reverse compiled: --ad-grad-prec runs on one card only: the multi-rank "
                              "reverse accumulates its gradients in double. Nothing ran")
    refuse_dycore_kernels(door, args, n_cards=len(cards))
    from ... import ad_doors as _d
    for card in (sorted(set(_d.cards_of(args))) if cards else [_d.card_of(args)]):
        refuse_architecture(card, _d.compute_capability(card))   # nvidia-smi only: no card is taken
    if getattr(args, "grid", None) is not None:   # the mesh's size, from the grid file's header: no card is taken
        try:
            cells = _grid_cells(args.grid)
        except (OSError, KeyError, RuntimeError) as error:
            raise CompiledRefusal(f"{door} --reverse compiled: --grid {args.grid}: not a readable MPAS grid file "
                                  f"({error}). Nothing ran") from None
        refuse_size(cells, n_ranks=max(1, len(cards)))
    for word in ("grid", "init"):
        path = getattr(args, word, None)
        if path is None:
            raise CompiledRefusal(f"{door} --reverse compiled --dycore-only needs --{word}: the dynamical core is "
                                  "started from a real grid.nc and init.nc. Nothing ran")
        if not Path(path).is_file():
            raise CompiledRefusal(f"{door} --reverse compiled: --{word} {path}: no such file. Nothing ran")
    refuse_limited_area(door, args)   # connectivity read from the files: no card is taken
    if door == "sensitivity" and getattr(args, "metric", None) not in METRICS:
        raise CompiledRefusal(f"sensitivity --reverse compiled: --metric {args.metric}: the compiled route offers "
                              f"{', '.join(METRICS)} (the dynamical core's own state). Nothing ran")
    steps = getattr(args, "steps", None)
    if steps is not None and int(steps) < 1:
        raise CompiledRefusal(f"{door} --reverse compiled: --steps {steps}: at least one step. Nothing ran")


def _limited_area(path) -> dict | None:
    """{"open_cells", "boundary_cells"} of a limited-area MPAS mesh file: cells with a neighbour index outside the mesh
    (an open lateral edge) and cells of its lateral-boundary zone (bdyMaskCell > 0). None for a mesh with neither, and
    for a file this cannot read (an unreadable grid is refused by name by the size check; an unreadable init by the
    build). Reads connectivity only: no card."""
    import numpy as np
    import netCDF4
    try:
        with netCDF4.Dataset(str(path)) as d:
            n = int(d.dimensions["nCells"].size)
            open_cells = 0
            if "cellsOnCell" in d.variables and "nEdgesOnCell" in d.variables:
                coc = np.asarray(d.variables["cellsOnCell"][:])
                used = np.arange(coc.shape[1])[None, :] < np.asarray(d.variables["nEdgesOnCell"][:])[:, None]
                open_cells = int((((coc < 1) | (coc > n)) & used).any(axis=1).sum())
            boundary = (int((np.asarray(d.variables["bdyMaskCell"][:]) > 0).sum())
                        if "bdyMaskCell" in d.variables else 0)
    except (OSError, KeyError, RuntimeError, ValueError):
        return None
    return {"open_cells": open_cells, "boundary_cells": boundary} if (open_cells or boundary) else None


def refuse_limited_area(door: str, args: argparse.Namespace) -> None:
    """A limited-area mesh (--grid or --init), refused by name before any card.

    THE BREAKAGE THIS PREVENTS: the compiled reverse builds the global dry dynamical core step from any grid.nc; it
    has no rule for the lateral-boundary driving, the specified and relaxation zones or the regional solve, so on a
    limited-area mesh it took the card and differentiated a model with open lateral edges that is not the regional
    forecast, and its receipt read as a check of that forecast."""
    for word in ("grid", "init"):
        found = _limited_area(getattr(args, word))
        if found:
            raise CompiledRefusal(
                f"{door} --reverse compiled: --{word} {getattr(args, word)} is a limited-area mesh "
                f"({found['open_cells']:,} cells with a neighbour outside the mesh, {found['boundary_cells']:,} cells "
                "in its lateral-boundary zone). The compiled reverse is the global dry dynamical core step: it has no "
                "rule for the lateral-boundary driving, the specified and relaxation zones or the regional solve, so "
                "it is refused on a limited-area mesh. A limited-area gradient runs on the default --reverse window "
                "with a limited-area row (its lateral-boundary driving data held, the relaxation zone differentiated). "
                "Nothing ran")


#: metrics of the compiled route's sensitivity: means over the region and levels of the dynamical core's state
METRICS = ("theta_m", "rho_theta")


def _use_card(args: argparse.Namespace) -> int:
    import cupy as cp
    cards = [c for c in str(getattr(args, "cards", None) or "").split(",") if c.strip()]
    card = int(cards[0]) if cards else (int(args.card) if getattr(args, "card", None) is not None else 0)
    cp.cuda.Device(card).use()
    return card


#: card bytes per cell and level the dry dycore's own forward holds (x1.2621442, 15 km, 55 levels: 86 GiB, a rented machine,
#: 2026-11-26) and the card tape adds per cell, level and step (x1.163842, 60 km, 55 levels: 72.9 GiB for 2 steps)
FORWARD_BYTES_PER_CELL_LEVEL = 86 * 2**30 / (2621442 * 55)
TAPE_BYTES_PER_CELL_LEVEL_STEP = 72.9 * 2**30 / (163842 * 55 * 2)
#: the card tape's whole card peak up to CARD_TAPE_MAX_CELLS, per cell and level for one step: the door at 120 km
#: (x1.40962, 45 levels, dt 60, RTX 5090, verify-1038) peaked at 17.1 GB on the card; each further step adds the
#: 60 km per-step growth (72.9 - 65.27 GiB at 163,842 cells, 55 levels). THE BREAKAGE THIS PREVENTS: the old estimate
#: (the forward plus TAPE_BYTES_PER_CELL_LEVEL_STEP) read about 10 GiB at 120 km, 55 levels, so on a 16 GB card the
#: door chose the card tape and the reverse ran out of card memory (RTX 5070 Ti, fold row F1, 28 Nov 2026).
CARD_TAPE_SMALL_BYTES_PER_CELL_LEVEL = 17.1e9 / (40962 * 45)
CARD_TAPE_STEP_BYTES_PER_CELL_LEVEL = (72.9 - 65.272) * 2**30 / (163842 * 55)
#: host bytes per cell, level and step the host offload held (x1.163842, 45 levels, 1 step: 41.1 GB peak, 2026-11-26)
HOST_BYTES_PER_CELL_LEVEL_STEP = 41.1e9 / (163842 * 45)
CARD_TAPE_MAX_CELLS = 60000
#: the whole-card peak of the one-card reverse at 60 km (x1.163842, 55 levels, dt 360, f64, one step) through this
#: door: 51,532 MiB (nvidia-smi memory.used every 2 s, CUDA context included; the 0.7.0 candidate wheel 791927450 on a
#: 96 GB sm_120 card, PASS, worst dot 8.980e-16, 2026-11-30, box V96A-1130 row H4). Each further step adds the growth
#: measured between one and two steps on an earlier build (65.27 GiB and 72.9 GiB, 2026-11-26 and 27).
#: THE BREAKAGE IT PREVENTS: priced from the earlier 65.27 GiB with its 0.9-of-free rule, the door asked about 73 GiB
#: free for a run whose card peak was 50.3 GiB, so a card with 56 to 72 GiB free was refused where the run fits.
CARD_TAPE_60KM_ONE_STEP = 51_532 * 2**20
CARD_TAPE_60KM_PER_STEP = (72.9 - 65.272) * 2**30
#: the one margin over a measured whole-card peak (card_fit.WHOLE_RUN_MARGIN): the price is never under the peak
CARD_TAPE_MARGIN = 0.10
#: THE BREAKAGE THIS PREVENTS: above CARD_TAPE_MAX_CELLS the host offload has not been seen to finish at the working
#: shape. At 60 km, 55 levels, dt 360 its recorded forward grew to 32.42 GB on a 32 GB RTX 5090 and ran out of card
#: memory after 7 minutes, with the snapshots already on disk (fold check B, 27 Nov 2026; the base does the same).
#: Above it the door runs the card tape where its measured need fits, and refuses by name where it does not.
OFFLOAD_MAX_CELLS = CARD_TAPE_MAX_CELLS
#: the host offload's card need at 60 km, 55 levels, dt 360: more than 32.42 GB (its recorded forward ran out of a
#: 32 GB card there; fold check B, 27 Nov 2026). Used, scaled, as the price of the offload above OFFLOAD_MAX_CELLS.
OFFLOAD_60KM_LOWER_BOUND_BYTES = 32.42e9
#: card bytes per cell and level the host-offload backward had allocated when it ran out of memory (x1.2621442, 15 km,
#: 55 levels, dt 90, a whole 97 GB card, 2026-11-26: 100,264,902,144 B allocated, 1,153,434,624 B more asked for);
#: host memory that run held: 759.8 GB (785.2 GB for the 2-step checkpointed reverse)
#: (a lower bound: the backward needed more than allocated + asked)
#: and a run at 45 levels, out of card memory at 94.35 GiB; the larger rate of the two is used
OFFLOAD_CARD_BYTES_PER_CELL_LEVEL = max((100_264_902_144 + 1_153_434_624) / (2621442 * 55),
                                        94.35 * 2**30 / (2621442 * 45))
FIFTEEN_KM_CELLS = 2621442


def _grid_cells(grid) -> int:
    import netCDF4
    with netCDF4.Dataset(str(grid)) as d:
        return int(d.dimensions["nCells"].size)


def _host_available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def choose_mode(cells: int, levels: int, steps: int, card_free: int, host_free: int | None,
                spill: bool, *, n_ranks: int = 1) -> tuple[bool, str]:
    """(host offload?, the sentence that says why). Refuses by name, with the measured need, what cannot fit.

    When ``n_ranks > 1`` (multi-rank halo adjoints via :mod:`woof.hex.ad.compiled.halo_ad`), memory
    is budgeted per rank using ``ceil(cells / n_ranks) * 1.15`` (including halo ring overhead).
    Up to 60,000 cells: the card tape where it fits in the card's free memory beside the forward, else the host
    offload of the recorded snapshots (with --spill-dir, large snapshots on disk). Above 60,000 cells: the card tape
    where its need, scaled from the 60 km measurement, fits; else refused by name (OFFLOAD_MAX_CELLS)."""
    gib = 2**30
    eff_cells = cells if n_ranks <= 1 else int((cells + n_ranks - 1) // n_ranks * 1.15)
    fwd = FORWARD_BYTES_PER_CELL_LEVEL * eff_cells * levels
    if fwd > card_free:
        raise CompiledRefusal(f"the dynamical core alone needs about {fwd / gib:.0f} GiB of card memory at {cells:,} "
                              f"cells and {levels} levels (scaled from 86 GiB measured at 15 km, 55 levels); this "
                              f"card has {card_free / gib:.0f} GiB free. Nothing ran")
    tape = ((CARD_TAPE_SMALL_BYTES_PER_CELL_LEVEL + CARD_TAPE_STEP_BYTES_PER_CELL_LEVEL * (steps - 1))
            * eff_cells * levels) - fwd   # the measured whole-card peak, less the forward counted above
    # the card tape is the default only up to CARD_TAPE_MAX_CELLS (the size it was run at) and where it fits
    if eff_cells <= CARD_TAPE_MAX_CELLS and fwd + tape <= 0.9 * card_free:
        return False, (f"card tape (needs about {(fwd + tape) / gib:.0f} GiB of the card's {card_free / gib:.0f} GiB "
                       "free)")
    if eff_cells > OFFLOAD_MAX_CELLS:
        big = ((CARD_TAPE_60KM_ONE_STEP + CARD_TAPE_60KM_PER_STEP * (steps - 1))
               * eff_cells * levels / (SIXTY_KM_CELLS * 55)) * (1.0 + CARD_TAPE_MARGIN)
        if big <= card_free:
            return False, (f"card tape (needs about {big / gib:.0f} GiB free, scaled from a 51,532 MiB card peak "
                           f"measured at 60 km, 55 levels, one step, plus {CARD_TAPE_MARGIN:.0%}; "
                           f"{card_free / gib:.0f} GiB free)")
        # 0.7.3: the host offload above OFFLOAD_MAX_CELLS is priced on the card in hand, not refused for every card.
        # Its measured lower bound: at 60 km, 55 levels, dt 360 the recorded forward grew past 32.42 GB and ran out of
        # a 32 GB card with the snapshots on disk; scaled by cells and levels, plus the one margin.
        offload_card = (OFFLOAD_60KM_LOWER_BOUND_BYTES * eff_cells * levels / (SIXTY_KM_CELLS * 55)
                        * (1.0 + CARD_TAPE_MARGIN))
        if offload_card <= card_free and not (cells == FIFTEEN_KM_CELLS and n_ranks <= 1):
            print(f"woof hex: compiled reverse: host offload above {OFFLOAD_MAX_CELLS:,} cells has not been measured "
                  f"to finish; its card need is priced at about {offload_card / gib:.0f} GiB (a lower bound scaled "
                  f"from 32.42 GB at 60 km), {card_free / gib:.0f} GiB free", flush=True)
            host = HOST_BYTES_PER_CELL_LEVEL_STEP * eff_cells * levels * steps
            where = "host memory, large snapshots on disk (--spill-dir)" if spill else "host memory"
            return True, (f"host offload (card tape would need about {big / gib:.0f} GiB; offload priced at about "
                          f"{offload_card / gib:.0f} GiB on the card; snapshots in {where}, about {host / gib:.0f} GiB)")
        if cells == FIFTEEN_KM_CELLS and n_ranks <= 1:
            head = "15 km does not fit one card: measured 100.26 GB allocated before the backward ran out at 55 levels"
        else:
            head = (f"{cells:,} cells at {levels} levels and {steps} step(s) need the card tape, about {big / gib:.0f} "
                    "GiB of card memory free (scaled from a 51,532 MiB card peak measured at 60 km, 55 levels, one "
                    f"step, plus {CARD_TAPE_MARGIN:.0%}); this card has {card_free / gib:.0f} GiB free")
        raise CompiledRefusal(f"{head}. The host offload needs about {offload_card / gib:.0f} GiB of card memory here "
                              "(scaled from its 60 km run, which ran out of a 32 GB card at 32.42 GB with the "
                              "snapshots on disk). Run it on a card with that much free memory. Nothing ran")
    need = OFFLOAD_CARD_BYTES_PER_CELL_LEVEL * eff_cells * levels
    if need > 0.9 * card_free:
        raise CompiledRefusal(f"{cells:,} cells at {levels} levels do not fit this card: the backward needs about "
                              f"{need / gib:.1f} GiB of card memory, scaled from 100.26 GB allocated before it ran out "
                              f"at 15 km and 55 levels; this card has {card_free / gib:.1f} GiB free, and the door "
                              "runs one rank on one card. Nothing ran")
    host = HOST_BYTES_PER_CELL_LEVEL_STEP * eff_cells * levels * steps
    if spill or host_free is None or host <= 0.9 * host_free:
        where = "host memory, large snapshots on disk (--spill-dir)" if spill else "host memory"
        return True, (f"host offload (the card tape would need about {(fwd + tape) / gib:.0f} GiB, "
                      f"{card_free / gib:.0f} GiB free; snapshots in {where}, about {host / gib:.0f} GiB)")
    raise CompiledRefusal(f"neither route fits: the card tape needs about {(fwd + tape) / gib:.0f} GiB "
                          f"({card_free / gib:.0f} GiB free on the card) and the host offload about "
                          f"{host / gib:.0f} GiB of host memory ({host_free / gib:.0f} GiB available); pass "
                          "--spill-dir DIR on a fast local disk, or fewer --steps. Nothing ran")


def _mode(args: argparse.Namespace, door: str, cards: list[int] | None = None) -> bool:
    import cupy as cp
    cells = _grid_cells(args.grid)
    levels = int(args.dycore_levels) if getattr(args, "dycore_levels", None) else 45
    steps = int(args.steps or 1)
    host = _host_available()
    n_ranks = len(cards) if cards and len(cards) > 1 else 1
    if n_ranks > 1:   # each rank's share: the free memory of its card over the ranks on that card; the host over all
        from collections import Counter
        shares = []
        for card, on in Counter(cards).items():
            with cp.cuda.Device(card):
                shares.append(int(cp.cuda.runtime.memGetInfo()[0]) // on)
        free = min(shares)
        host = None if host is None else host // n_ranks
    else:
        free, _total = cp.cuda.runtime.memGetInfo()
    try:
        offload, why = choose_mode(cells, levels, steps, int(free), host,
                                   bool(getattr(args, "spill_dir", None)), n_ranks=n_ranks)
    except CompiledRefusal as error:
        from ... import ad_doors as d
        raise d.AdDoorError(f"{door} --reverse compiled: {error}") from None
    print(f"woof hex {door} --reverse compiled: mode {why}"
          + (f", each of {n_ranks} ranks" if n_ranks > 1 else ""), flush=True)
    return offload


def _build(args: argparse.Namespace):
    import cupy as cp
    from .engine import ObservingKernelCache, snapshot_dycore_state
    from .dycore import build_dry_dycore
    cache = ObservingKernelCache(engine=None)
    dt = float(args.dt) if getattr(args, "dt", None) else 60.0
    levels = int(args.dycore_levels) if getattr(args, "dycore_levels", None) else 45
    dycore = build_dry_dycore(args.grid, args.init, n_levels=levels, dt=dt, kernel_cache=cache)
    res = dycore.step_device()   # one spin-up step: the tested state carries live tendencies and vertical wind
    dycore.atmosphere = res.atmosphere
    cp.cuda.Stream.null.synchronize()
    return dycore, cache, snapshot_dycore_state(dycore), dt, levels


def precision_of(args: argparse.Namespace) -> str:
    return getattr(args, "reverse_precision", None) or PRECISION_DEFAULT


def grad_precision_of(args: argparse.Namespace) -> str | None:
    return getattr(args, "ad_grad_prec", None)


def dycore_kernels_of(args: argparse.Namespace) -> str:
    return getattr(args, "compiled_dycore_kernels", None) or "stock"


def engine_grad_precision_of(args: argparse.Namespace) -> str | None:
    """The gradient type the engine is asked for: --ad-grad-prec as given; with --compiled-dycore-kernels hoisted and
    no --ad-grad-prec, f32 (the hoisted reverses add into binary32 gradients)."""
    word = grad_precision_of(args)
    if word is None and dycore_kernels_of(args) == "hoisted":
        return "f32"
    return word


def refuse_dycore_kernels(door: str, args: argparse.Namespace, *, n_cards: int = 1) -> None:
    """--compiled-dycore-kernels hoisted where it cannot run, refused by name before any card.

    THE BREAKAGE THIS PREVENTS: the hoisted reverses are binary32 kernels adding into binary32 gradients. With a
    binary64 step or gradient type they would decline every launch, and the multi-rank reverse takes no kernel choice,
    so the run would be the stock reverse while its receipt said hoisted."""
    if dycore_kernels_of(args) != "hoisted":
        return
    if precision_of(args) != "f32":
        raise CompiledRefusal(f"{door} --reverse compiled: --compiled-dycore-kernels hoisted needs --reverse-precision "
                              f"f32 (it is {precision_of(args)}): the hoisted reverses are binary32 kernels. Nothing ran")
    if grad_precision_of(args) == "f64":
        raise CompiledRefusal(f"{door} --reverse compiled: --compiled-dycore-kernels hoisted needs a gradient type of "
                              "f32 (--ad-grad-prec f32, or no --ad-grad-prec): the hoisted reverses add into binary32 "
                              "gradients. Nothing ran")
    if n_cards > 1:
        raise CompiledRefusal(f"{door} --reverse compiled: --compiled-dycore-kernels hoisted runs on one card only: "
                              "the multi-rank reverse (--cards) runs the stock reverses. Nothing ran")


def _resolve_dycore_kernels(args: argparse.Namespace, door: str) -> tuple[str, str | None]:
    """(kernels, the gradient type word for the engine), with --ad-grad-prec auto resolved on the card in hand:
    hoisted where auto picks f64 is refused by name before anything is built."""
    kernels = dycore_kernels_of(args)
    word = engine_grad_precision_of(args)
    if kernels == "hoisted":
        from .engine import resolve_grad_precision
        if resolve_grad_precision(word, precision=precision_of(args)) != "f32":
            from ... import ad_doors as d
            raise d.AdDoorError(f"{door} --reverse compiled: --compiled-dycore-kernels hoisted needs a gradient type "
                                f"of f32; --ad-grad-prec {word} picks f64 on this card (its double rate is above 1/16 "
                                "of its single rate). Pass --ad-grad-prec f32. Nothing ran")
    return kernels, word


def _write(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, default=float) + "\n", encoding="utf-8")


def run_adjoint_test(args: argparse.Namespace) -> int:
    """The dot test of the compiled tangent and adjoint of the dynamical core step, its repeat and zero tests."""
    import numpy as np
    from .dycore import PROG_KEYS
    from . import engine as E
    if model_of(args) == "regional-moist":
        return _regional_call("adjoint-test", "run_adjoint_test", args)
    if len(cards_of(args)) > 1:
        return run_multi_rank_adjoint_test(args, cards_of(args))
    t0 = time.monotonic()
    out = Path(args.out)
    card = _use_card(args)
    print(f"woof hex adjoint-test --reverse compiled (EXPERIMENTAL): {COVERS}; card {card}", flush=True)
    kernels, grad_word = _resolve_dycore_kernels(args, "adjoint-test")
    offload = _mode(args, "adjoint-test")   # refused by name, with the measured need, before anything is built
    if kernels != "stock":
        print(f"woof hex adjoint-test --reverse compiled: dynamical-core reverses {kernels} (EXPERIMENTAL; gradient "
              f"type f32; repeat judged by relative difference, bar {HOISTED_REPEAT_BAR:g})", flush=True)
    dycore, cache, base, dt, levels = _build(args)
    steps = int(args.steps or 1)
    ncells = int(dycore.ncells)
    seed = int(args.seed) if getattr(args, "seed", None) is not None else 1
    ndir = int(getattr(args, "dot_directions", None) or 1)
    rng = np.random.default_rng(20261126 + seed)
    cot, scale = {}, {}
    for k in PROG_KEYS:
        a = base[k].astype(np.float64)
        scale[k] = float(np.std(a)) if float(np.std(a)) >= 1e-8 else 1e-4
        cot[k] = rng.standard_normal(a.shape) / scale[k]
    spill = str(args.spill_dir) if getattr(args, "spill_dir", None) else None
    precision = precision_of(args)
    run = dict(registry=None, use_fast_gather=True, offload_intermediates=offload, offload_dir=spill,
               precision=precision, grad_precision=grad_word)
    if kernels != "stock":
        run["dycore_kernels"] = kernels
    g1, info1 = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, steps, cot, **run)
    g2, _ = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, steps, cot, **run)
    gz, _ = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, steps, {k: np.zeros_like(v) for k, v in cot.items()},
                                                **run)
    repeat_bytes = int(sum(np.count_nonzero(np.ascontiguousarray(g1[k]).view(np.uint8)
                                            != np.ascontiguousarray(g2[k]).view(np.uint8)) for k in PROG_KEYS))
    zero_max = max(float(np.max(np.abs(v))) for v in gz.values())
    hoisted_doc: dict[str, Any] = {}
    if kernels != "stock":
        # the repeat by relative difference, and the same adjoint by the stock (gather) reverses, block by block
        def _rel(a, b):
            return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-300))
        repeat_rel = {k: _rel(g2[k], g1[k]) for k in PROG_KEYS}
        gs, info_s = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, steps, cot,
                                                         **{**run, "dycore_kernels": "stock"})
        against_stock = {k: _rel(g1[k], gs[k]) for k in PROG_KEYS}
        hoisted_doc = {"dycore_kernels": kernels, "repeat_rel_by_block": repeat_rel,
                       "repeat_rel_max": max(repeat_rel.values()), "repeat_bar": HOISTED_REPEAT_BAR,
                       "against_stock_rel_by_block": against_stock, "stock_backward_ms": info_s["bwd_ms"],
                       "stock_n_nan": int(info_s["n_nan"])}
        hoisted_doc.update({k: info1[k] for k in ("hoisted_hits", "hoisted_hits_by_kernel", "snapshot_bytes",
                                                  "pruned_inputs", "pruned_bytes") if k in info1})
        print("  hoisted: repeat (relative, by block) "
              + ", ".join(f"{k} {v:.2e}" for k, v in repeat_rel.items())
              + "; against the stock reverse " + ", ".join(f"{k} {v:.2e}" for k, v in against_stock.items())
              + f"; {info1.get('hoisted_hits', 0)} hoisted launches; backward {info1['bwd_ms']} ms (stock "
              f"{info_s['bwd_ms']} ms)" + (f"; host copies {info1.get('snapshot_bytes', 0) / 1e9:.2f} GB, "
                                          f"{info1.get('pruned_inputs', 0)} inputs ({info1.get('pruned_bytes', 0) / 1e9:.2f}"
                                          " GB) not copied" if offload else ""), flush=True)
    dots, tl_unhandled = [], []
    for j in range(ndir):
        dx = {}
        for k in PROG_KEYS:
            a = base[k].astype(np.float64)
            if k == "scalars":   # strictly positive moisture only: the clamps at zero are kinks
                dx[k] = rng.standard_normal(a.shape) * np.maximum(a, 0.0) * (a > 1e-5)
            else:
                dx[k] = rng.standard_normal(a.shape) * scale[k]
        dy, info_tl = E.run_dycore_whole_step_tl(dycore, cache, base, dx, n_steps=steps, precision=precision)
        tl_unhandled += info_tl["unhandled_kernels"]
        lhs = sum(float(np.sum(dy[k] * cot[k])) for k in PROG_KEYS)
        rhs = sum(float(np.sum(g1[k] * dx[k])) for k in PROG_KEYS)
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        dots.append({"direction": j + 1, "tangent_dot": lhs, "adjoint_dot": rhs, "rel_err": rel})
        print(f"  dot {j + 1}/{ndir}: <TL dx, w> = {lhs:.10e}  <dx, AD w> = {rhs:.10e}  rel {rel:.3e}", flush=True)
    unhandled = sorted(set(info1["unhandled_kernels"]) | set(tl_unhandled))
    worst = max(d["rel_err"] for d in dots)
    bar = DOT_BARS[precision]
    repeat_ok = (repeat_bytes == 0 if kernels == "stock"
                 else hoisted_doc["repeat_rel_max"] <= HOISTED_REPEAT_BAR)
    passed = (worst <= bar and repeat_ok and zero_max == 0.0 and not unhandled
              and int(info1["n_nan"]) == 0)
    print(f"  repeat: {repeat_bytes} bytes differ between two adjoint runs; zero: max |adjoint of 0| = {zero_max}",
          flush=True)
    print(f"  kernels without a compiled rule: {len(unhandled)}{' (' + ', '.join(unhandled) + ')' if unhandled else ''}"
          f"; NaN in the adjoint: {info1['n_nan']}; recorded launches {info1['n_recorded_kernels']} "
          f"({info1['unique_kernels']} kinds); record {info1['rec_fwd_ms']} ms, backward {info1['bwd_ms']} ms",
          flush=True)
    verdict = "PASS" if passed else "FAIL"
    print(f"woof hex adjoint-test --reverse compiled: {verdict} (worst dot {worst:.3e}, bar {bar:g}, {precision}; repeat "
          f"{repeat_bytes} B; zero {zero_max}; {ncells} cells, {levels} levels, dt {dt:g} s, {steps} step(s)) -> "
          f"{out / 'receipt.json'}", flush=True)
    _write(out / "receipt.json", {
        "door": "adjoint-test", "reverse": "compiled", "experimental": True, "covers": COVERS,
        "grid": str(args.grid), "init": str(args.init), "cells": ncells, "levels": levels, "dt_s": dt,
        "steps": steps, "card": card, "seed": seed, "precision": precision, "dots": dots, "dot_bar": bar,
        "repeat_diff_bytes": repeat_bytes, "zero_in_max_abs": zero_max, "kernels_without_rule": unhandled,
        "n_nan": int(info1["n_nan"]), "recorded_launches": info1["n_recorded_kernels"],
        "fast_gather_hits": info1["fast_gather_hits"], "rule_hits": info1["wengert_hits"],
        "record_ms": info1["rec_fwd_ms"], "backward_ms": info1["bwd_ms"], "host_offload": offload,
        "grad_precision_word": grad_precision_of(args), "grad_precision": info1.get("grad_precision"),
        **({"hoisted": hoisted_doc} if hoisted_doc else {}),
        "passed": passed, "verdict": verdict, "wall_s": round(time.monotonic() - t0, 2),
    })
    return 0 if passed else 1


def _regional_call(door: str, fn: str, args: argparse.Namespace):
    """--compiled-model regional-moist (EXPERIMENTAL): its door's handler; its refusals as the door's, and a step that
    runs out of card memory (CuPy's OutOfMemoryError is a MemoryError, as is the card tape's own) as the door's named
    stop. THE BREAKAGE IT PREVENTS: such a run ended in a raw CuPy traceback."""
    from . import regional_moist_door as _regional
    from ... import ad_doors as d
    try:
        return getattr(_regional, fn)(args)
    except _regional.RegionalRefusal as error:
        raise d.AdDoorError(f"{door} --reverse compiled --compiled-model regional-moist: {error}. Nothing ran") \
            from None
    except MemoryError as error:
        on_card = type(error).__module__.startswith("cupy") or str(error).startswith("compiled reverse:")
        if not on_card:
            raise d.AdDoorError(f"{door} --reverse compiled --compiled-model regional-moist: stopped, host memory ran "
                                f"out ({type(error).__name__}: {error}). No receipt was written") from None
        raise d.CardMemoryError(
            f"{door} --reverse compiled --compiled-model regional-moist: stopped, the card ran out of memory "
            f"({type(error).__name__}: {error}). Measured on a 32 GB card, the 30,120-cell 3 km region at 59 levels "
            "peaked at 23,860 MiB; the card holds the model and one step's tape whatever the window, so fewer "
            "--steps does not lower it. No receipt was written") from None


def _geometry(dycore, grid: str | os.PathLike) -> dict:
    import numpy as np
    import netCDF4
    with netCDF4.Dataset(str(grid)) as d:
        lat = np.degrees(np.asarray(d.variables["latCell"][:], dtype=np.float64))
        lon = np.degrees(np.asarray(d.variables["lonCell"][:], dtype=np.float64))
    return {"latCell": lat, "lonCell": ((lon + 180.0) % 360.0) - 180.0}


def sensitivity(args: argparse.Namespace) -> dict:
    """dJ/d(initial dynamical core state) of the mean of --metric over the region and levels after --steps steps."""
    import numpy as np
    from ... import ad_doors as d
    from .dycore import PROG_KEYS
    from . import engine as E
    if model_of(args) == "regional-moist":
        return _regional_call("sensitivity", "sensitivity", args)
    if len(cards_of(args)) > 1:
        return multi_rank_sensitivity(args, cards_of(args))
    t0 = time.monotonic()
    out = Path(args.out)
    card = _use_card(args)
    kernels, grad_word = _resolve_dycore_kernels(args, "sensitivity")
    offload = _mode(args, "sensitivity")
    dycore, cache, base, dt, levels = _build(args)
    steps = int(args.steps or 1)
    ncells = int(dycore.ncells)
    geometry = _geometry(dycore, args.grid)
    cells, where = d.select_cells(geometry, getattr(args, "box", None), getattr(args, "circle", None))
    levs = d.parse_levels(getattr(args, "levels", None), levels)
    # the window end's state, for the metric's own derivative at the end
    E.restore_dycore_state(dycore, base)
    for _ in range(steps):
        res = dycore.step_device()
        dycore.atmosphere = res.atmosphere
    end = E.snapshot_dycore_state(dycore)
    n = float(len(cells) * len(levs))
    mask = np.zeros(end["rho"].shape, dtype=np.float64)   # [levels, cells]
    mask[np.ix_(levs, cells)] = 1.0 / n
    seed = {k: np.zeros(base[k].shape, dtype=np.float64) for k in PROG_KEYS}
    if args.metric == "rho_theta":
        J = float(np.sum(mask * end["rho_theta"]))
        seed["rho_theta"] = mask
    else:   # theta_m = rho_theta / rho
        rho = end["rho"].astype(np.float64)
        rt = end["rho_theta"].astype(np.float64)
        J = float(np.sum(mask * rt / rho))
        seed["rho_theta"] = mask / rho
        seed["rho"] = -mask * rt / (rho * rho)
    grads, info = E.run_dycore_uncheckpointed_adjoint(dycore, cache, base, steps, seed, registry=None,
                                                      precision=precision_of(args),
                                                      grad_precision=grad_word,
                                                      use_fast_gather=True, offload_intermediates=offload,
                                                      offload_dir=str(args.spill_dir) if getattr(args, "spill_dir", None)
                                                      else None,
                                                      **({"dycore_kernels": kernels} if kernels != "stock" else {}))
    unhandled = sorted(set(info["unhandled_kernels"]))
    fields = {f"dJ_d{k}": grads[k] for k in PROG_KEYS}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sensitivity.npz", latCell=geometry["latCell"], lonCell=geometry["lonCell"], **fields)
    passed = not unhandled and int(info["n_nan"]) == 0
    rec = {"door": "sensitivity", "reverse": "compiled", "experimental": True, "covers": COVERS,
           "grid": str(args.grid), "init": str(args.init), "cells": ncells, "levels": levels, "dt_s": dt,
           "steps": steps, "card": card, "precision": precision_of(args), "metric": args.metric, "region": where, "metric_levels": [k + 1 for k in levs],
           "J": J, "kernels_without_rule": unhandled, "n_nan": int(info["n_nan"]),
           "record_ms": info["rec_fwd_ms"], "backward_ms": info["bwd_ms"], "fields": sorted(fields),
           "grad_precision_word": grad_precision_of(args), "grad_precision": info.get("grad_precision"),
           **({"hoisted": {k: info[k] for k in ("dycore_kernels", "hoisted_hits", "hoisted_hits_by_kernel",
                                                 "snapshot_bytes", "pruned_inputs", "pruned_bytes") if k in info}}
              if kernels != "stock" else {}),
           "file": str(out / "sensitivity.npz"), "map": None, "valid": passed,
           "wall_s": round(time.monotonic() - t0, 2)}
    _write(out / "receipt.json", rec)
    print(f"woof hex sensitivity --reverse compiled (EXPERIMENTAL): J = mean {args.metric} over {where}, "
          f"{len(levs)} level(s), after {steps} step(s) = {J:.8e}; kernels without a compiled rule "
          f"{len(unhandled)}; NaN {info['n_nan']}; no map on this route -> {out / 'sensitivity.npz'}", flush=True)
    return {"fields": fields, "J": J, "receipt": rec, "out": out, "valid": passed, "passed": passed,
            "seconds": round(time.monotonic() - t0, 3), "latCell": geometry["latCell"],
            "lonCell": geometry["lonCell"]}


def run_sensitivity(args: argparse.Namespace) -> int:
    return 0 if sensitivity(args)["passed"] else 1


# ------------------------------------------------------------------------------------------------------------------
# --cards A,B,...: the multi-rank halo adjoint (woof.hex.ad.compiled.halo_ad), EXPERIMENTAL
# ------------------------------------------------------------------------------------------------------------------
#: THE LIMIT EVERY MULTI-RANK RECEIPT STATES: the two routes take some branch of the scalar step differently, each its
#: own exact transpose, so the scalar-transport gradient of a split run is not the one-card gradient (relative L2 6.4e-3
#: at 120 km, 2 ranks; the dynamics fields 1e-6 or less; fold check B, 27 Nov 2026).
MULTI_RANK_LIMIT = ("a split run's scalar-transport gradient is its own exact transpose, not the one-card gradient "
                    "(they part by a relative L2 of 6.4e-3 at 120 km, 2 ranks; the dynamics fields by 1e-6 or less)")


def _build_ranks(args: argparse.Namespace, cards: list[int]):
    """The partitioned dry dynamical core, one rank on each card, after one spin-up step on every rank (as _build)."""
    import cupy as cp
    from concurrent.futures import ThreadPoolExecutor
    from . import engine as E
    from . import halo_ad as H
    dt = float(args.dt) if getattr(args, "dt", None) else 60.0
    levels = int(args.dycore_levels) if getattr(args, "dycore_levels", None) else 45
    b = H.build_partitioned_dry_dycores(args.grid, args.init, len(cards), devices=cards, n_levels=levels, dt=dt)

    def spin(r: int) -> None:
        with cp.cuda.Device(b["devices"][r]), b["streams"][r]:
            dy = b["dycores"][r]
            dy.halo_exchanger_v841.begin_step(0)
            res = dy.step_device()
            dy.atmosphere = res.atmosphere
            dy.halo_exchanger_v841.end_step()
            cp.cuda.get_current_stream().synchronize()

    with ThreadPoolExecutor(max_workers=len(cards)) as pool:
        list(pool.map(spin, range(len(cards))))
    snaps = [E.snapshot_dycore_state(dy) for dy in b["dycores"]]
    return b, snaps, dt, levels


def _assemble(b, rank_maps):
    import numpy as np
    from . import halo_ad as H
    from .dycore import PROG_KEYS
    g = b["global_state"]
    template = {k: np.asarray(getattr(g, k)).astype(np.float64) for k in PROG_KEYS}
    return H._assemble_owned_dict_from_ranks([{k: m[k] for k in PROG_KEYS} for m in rank_maps], b["layouts"], template)


def run_multi_rank_adjoint_test(args: argparse.Namespace, cards: list[int]) -> int:
    """The dot, repeat and zero tests of the compiled multi-rank tangent and adjoint of the dynamical core step, with
    the exact halo transpose on every halo round; the same tests and test vectors as the one-card door."""
    import numpy as np
    from .dycore import PROG_KEYS
    from . import halo_ad as H
    t0 = time.monotonic()
    out = Path(args.out)
    R = len(cards)
    print(f"woof hex adjoint-test --reverse compiled --cards {','.join(map(str, cards))} (EXPERIMENTAL): {COVERS}, "
          f"as {R} ranks (the multi-rank halo adjoint); {MULTI_RANK_LIMIT}", flush=True)
    offload = _mode(args, "adjoint-test", cards)
    b, snaps, dt, levels = _build_ranks(args, cards)
    ht = H.run_multi_rank_halo_transpose_test(b["plan"], n_levels=levels)
    print(f"  halo transpose: worst {ht['max_rel_err']:.3e}, repeat {ht['max_repeat_diff_bytes']} B, zero "
          f"{ht['max_zero_in']} over {len(ht['rows'])} fields", flush=True)
    base = _assemble(b, snaps)
    steps = int(args.steps or 1)
    seed = int(args.seed) if getattr(args, "seed", None) is not None else 1
    ndir = int(getattr(args, "dot_directions", None) or 1)
    rng = np.random.default_rng(20261126 + seed)
    cot, scale = {}, {}
    for k in PROG_KEYS:
        a = base[k].astype(np.float64)
        scale[k] = float(np.std(a)) if float(np.std(a)) >= 1e-8 else 1e-4
        cot[k] = rng.standard_normal(a.shape) / scale[k]
    precision = precision_of(args)
    spill = str(args.spill_dir) if getattr(args, "spill_dir", None) else None
    run = dict(n_steps=steps, use_fast_gather=True, offload_intermediates=offload, precision=precision,
               offload_dir=spill)
    g1, info1 = H.run_multi_rank_dycore_adjoint(b, snaps, cot, **run)
    g2, _ = H.run_multi_rank_dycore_adjoint(b, snaps, cot, **run)
    gz, _ = H.run_multi_rank_dycore_adjoint(b, snaps, {k: np.zeros_like(v) for k, v in cot.items()}, **run)
    repeat_bytes = int(sum(np.count_nonzero(np.ascontiguousarray(g1[k]).view(np.uint8)
                                            != np.ascontiguousarray(g2[k]).view(np.uint8)) for k in PROG_KEYS))
    zero_max = max(float(np.max(np.abs(v))) for v in gz.values())
    dots, tl_unhandled = [], []
    for j in range(ndir):
        dx = {}
        for k in PROG_KEYS:
            a = base[k].astype(np.float64)
            if k == "scalars":   # strictly positive moisture only: the clamps at zero are kinks
                dx[k] = rng.standard_normal(a.shape) * np.maximum(a, 0.0) * (a > 1e-5)
            else:
                dx[k] = rng.standard_normal(a.shape) * scale[k]
        dy, info_tl = H.run_multi_rank_dycore_tl(b, snaps, dx, n_steps=steps, precision=precision)
        tl_unhandled += [u for r in info_tl["ranks"] for u in r.get("unhandled_kernels", [])]
        lhs = sum(float(np.sum(dy[k] * cot[k])) for k in PROG_KEYS)
        rhs = sum(float(np.sum(g1[k] * dx[k])) for k in PROG_KEYS)
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
        dots.append({"direction": j + 1, "tangent_dot": lhs, "adjoint_dot": rhs, "rel_err": rel})
        print(f"  dot {j + 1}/{ndir}: <TL dx, w> = {lhs:.10e}  <dx, AD w> = {rhs:.10e}  rel {rel:.3e}", flush=True)
    unhandled = sorted(set(u for r in info1["ranks"] for u in r["unhandled_kernels"]) | set(tl_unhandled))
    worst = max(d["rel_err"] for d in dots)
    bar = DOT_BARS[precision]
    n_nan = int(info1["total_n_nan"])
    passed = (worst <= bar and repeat_bytes == 0 and zero_max == 0.0 and not unhandled and n_nan == 0
              and bool(ht["all_passed"]))
    verdict = "PASS" if passed else "FAIL"
    ncells = int(sum(int(l.n_owned_cells) for l in b["layouts"]))
    print(f"  repeat: {repeat_bytes} bytes differ between two adjoint runs; zero: max |adjoint of 0| = {zero_max}; "
          f"kernels without a compiled rule: {len(unhandled)}; NaN in the adjoint: {n_nan}", flush=True)
    print(f"woof hex adjoint-test --reverse compiled --cards {','.join(map(str, cards))}: {verdict} (worst dot "
          f"{worst:.3e}, bar {bar:g}, {precision}; repeat {repeat_bytes} B; zero {zero_max}; halo transpose "
          f"{ht['max_rel_err']:.3e}; {ncells} cells as {R} ranks, {levels} levels, dt {dt:g} s, {steps} step(s)) -> "
          f"{out / 'receipt.json'}", flush=True)
    _write(out / "receipt.json", {
        "door": "adjoint-test", "reverse": "compiled", "experimental": True, "covers": COVERS,
        "ranks": R, "cards": cards, "limit": MULTI_RANK_LIMIT,
        "owned_cells": [int(l.n_owned_cells) for l in b["layouts"]],
        "local_cells": [int(l.n_local_cells) for l in b["layouts"]],
        "grid": str(args.grid), "init": str(args.init), "cells": ncells, "levels": levels, "dt_s": dt,
        "steps": steps, "seed": seed, "precision": precision, "dots": dots, "dot_bar": bar,
        "halo_transpose": {k: ht[k] for k in ("max_rel_err", "max_repeat_diff_bytes", "max_zero_in", "all_passed")},
        "repeat_diff_bytes": repeat_bytes, "zero_in_max_abs": zero_max, "kernels_without_rule": unhandled,
        "n_nan": n_nan, "halo_ad_rounds": info1["halo_ad_rounds"],
        "rank_runs": [{k: r[k] for k in ("rank", "rec_fwd_ms", "bwd_ms", "fast_gather_hits", "wengert_hits",
                                         "peak_pool_bytes")} for r in info1["ranks"]],
        "host_offload": offload, "passed": passed, "verdict": verdict, "wall_s": round(time.monotonic() - t0, 2),
    })
    return 0 if passed else 1


def multi_rank_sensitivity(args: argparse.Namespace, cards: list[int]) -> dict:
    """sensitivity --reverse compiled --cards A,B,...: the one-card door's gradient, run as one rank on each card."""
    import cupy as cp
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor
    from ... import ad_doors as d
    from .dycore import PROG_KEYS
    from . import engine as E
    from . import halo_ad as H
    t0 = time.monotonic()
    out = Path(args.out)
    R = len(cards)
    print(f"woof hex sensitivity --reverse compiled --cards {','.join(map(str, cards))} (EXPERIMENTAL): as {R} "
          f"ranks; {MULTI_RANK_LIMIT}", flush=True)
    offload = _mode(args, "sensitivity", cards)
    b, snaps, dt, levels = _build_ranks(args, cards)
    steps = int(args.steps or 1)
    geometry = _geometry(None, args.grid)
    cells, where = d.select_cells(geometry, getattr(args, "box", None), getattr(args, "circle", None))
    levs = d.parse_levels(getattr(args, "levels", None), levels)
    ends: list[dict] = [{} for _ in range(R)]

    def forward(r: int) -> None:   # the window end's state on every rank, for the metric's own derivative at the end
        with cp.cuda.Device(b["devices"][r]), b["streams"][r]:
            dy = b["dycores"][r]
            E.restore_dycore_state(dy, snaps[r], rebuild_saved=True)
            dy.atmosphere.saved = dy._rebuild_saved_diagnostics()
            for step in range(steps):
                dy.halo_exchanger_v841.begin_step(step)
                res = dy.step_device()
                dy.atmosphere = res.atmosphere
                dy.halo_exchanger_v841.end_step()
            cp.cuda.get_current_stream().synchronize()
            ends[r] = E.snapshot_dycore_state(dy)

    with ThreadPoolExecutor(max_workers=R) as pool:
        list(pool.map(forward, range(R)))
    end = _assemble(b, ends)
    n = float(len(cells) * len(levs))
    mask = np.zeros(end["rho"].shape, dtype=np.float64)
    mask[np.ix_(levs, cells)] = 1.0 / n
    seed = {k: np.zeros(end[k].shape, dtype=np.float64) for k in PROG_KEYS}
    if args.metric == "rho_theta":
        J = float(np.sum(mask * end["rho_theta"]))
        seed["rho_theta"] = mask
    else:   # theta_m = rho_theta / rho
        rho = end["rho"].astype(np.float64)
        rt = end["rho_theta"].astype(np.float64)
        J = float(np.sum(mask * rt / rho))
        seed["rho_theta"] = mask / rho
        seed["rho"] = -mask * rt / (rho * rho)
    grads, info = H.run_multi_rank_dycore_adjoint(
        b, snaps, seed, n_steps=steps, use_fast_gather=True, offload_intermediates=offload,
        precision=precision_of(args), offload_dir=str(args.spill_dir) if getattr(args, "spill_dir", None) else None)
    unhandled = sorted(set(u for r in info["ranks"] for u in r["unhandled_kernels"]))
    fields = {f"dJ_d{k}": grads[k] for k in PROG_KEYS}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "sensitivity.npz", latCell=geometry["latCell"], lonCell=geometry["lonCell"], **fields)
    passed = not unhandled and int(info["total_n_nan"]) == 0
    ncells = int(sum(int(l.n_owned_cells) for l in b["layouts"]))
    rec = {"door": "sensitivity", "reverse": "compiled", "experimental": True, "covers": COVERS, "ranks": R,
           "cards": cards, "limit": MULTI_RANK_LIMIT, "grid": str(args.grid), "init": str(args.init), "cells": ncells,
           "levels": levels, "dt_s": dt, "steps": steps, "precision": precision_of(args), "metric": args.metric,
           "region": where, "metric_levels": [k + 1 for k in levs], "J": J, "kernels_without_rule": unhandled,
           "n_nan": int(info["total_n_nan"]), "halo_ad_rounds": info["halo_ad_rounds"],
           "rank_runs": [{k: r[k] for k in ("rank", "rec_fwd_ms", "bwd_ms", "peak_pool_bytes")} for r in info["ranks"]],
           "fields": sorted(fields), "file": str(out / "sensitivity.npz"), "map": None, "valid": passed,
           "wall_s": round(time.monotonic() - t0, 2)}
    _write(out / "receipt.json", rec)
    print(f"woof hex sensitivity --reverse compiled --cards {','.join(map(str, cards))} (EXPERIMENTAL): J = mean "
          f"{args.metric} over {where}, {len(levs)} level(s), after {steps} step(s) = {J:.8e}; kernels without a "
          f"compiled rule {len(unhandled)}; NaN {info['total_n_nan']}; no map on this route -> "
          f"{out / 'sensitivity.npz'}", flush=True)
    return {"fields": fields, "J": J, "receipt": rec, "out": out, "valid": passed, "passed": passed,
            "seconds": round(time.monotonic() - t0, 3), "latCell": geometry["latCell"],
            "lonCell": geometry["lonCell"]}
