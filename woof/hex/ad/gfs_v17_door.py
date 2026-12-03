# SPDX-License-Identifier: Apache-2.0
"""The derivative doors on the gfs_v17 suite: tangent, adjoint-test, sensitivity and param-grad.

``woof hex <door> --suite gfs_v17 --mesh MESH --init INIT ...`` runs the coupled gfs_v17 step
(:mod:`woof.hex.ad.gfs_v17_coupled`: MPAS dynamics with the GFS v17 physics group's generated tangent-linear and
adjoint, :mod:`woof.ad.gfs_v17`) over a window of several steps (:mod:`woof.hex.ad.gfs_v17_window`: checkpointed,
the physics in column chunks), from the user's own start.  The suite is chosen as the forecast chooses it, by name.

Every door ends with its built-in check, printed PASS, AGREES TO FIRST ORDER, FAIL or NOT JUDGEABLE and kept in
``receipt.json``
(:mod:`woof.hex.ad.gfs_v17_verdict`): the derivative is compared with the window's own forward run again from
x0 + h d and x0 - h d on a centred ladder judged by the engine's house Taylor test (woof.ad.gates.taylor_test: a
PASS needs the remainder falling at second order over two decades above the state's noise floor), the tangent and
the adjoint are compared with each other (the dot test, in single-precision roundings), and a zero direction must
give zero. AGREES TO FIRST ORDER (the centred difference is steady and inside the bar of the derivative over a
decade or more, with no second-order range above the noise floor) is offered with that stated agreement and exits 0;
with --proof a result is offered only on PASS. NOT JUDGEABLE (the ladder cannot tell a right derivative from a wrong
one) is not offered: the files are kept as NAME.NOT-JUDGEABLE.ext and the door exits 4; FAIL exits 3.

THE BREAKAGE THIS PREVENTS: the four doors refused gfs_v17 (the row with backend gfs_v17_coupled existed and no
door ran it), so a user with a gfs_v17 forecast had no gradient, sensitivity or check of it from any front door.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from . import gfs_v17_verdict as V

SUITE = "gfs_v17"
DOORS = ("tangent", "adjoint-test", "sensitivity", "param-grad")

#: Window steps when --steps is not given (each door's default): a short window, as the plan route's rows have.
DEFAULT_STEPS = {"tangent": 2, "adjoint-test": 2, "sensitivity": 4, "param-grad": 4}

#: The metrics this door offers, from the window-end state: name -> (what, units).
METRICS = {
    "theta_m": ("mean modified potential temperature", "K"),
    "theta": ("mean potential temperature", "K"),
    "qv": ("mean water vapour mixing ratio", "kg kg-1"),
    "ps": ("mean column-mass surface pressure (the weight of the dry air and water between the ground and the model "
           "top per unit area: the surface pressure less the pressure at the model top)", "Pa"),
}

#: Metrics of the whole column: --levels is not a word of theirs.
COLUMN_METRICS = frozenset({"ps"})
#: The scalars that are water mass (their mixing ratios add to the column's weight in ps); number concentrations,
#: ozone and turbulence energy are not.
WATER_MASS = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
GRAVITY = 9.80616   # MPAS's gravity (m s-2)

#: The parameters of param-grad on gfs_v17: one multiplier on each tendency the physics hands the dynamics (1 at
#: the forecast). dJ/d(alpha_f) = sum over the window's steps of the adjoint of that tendency times the tendency.
PARAMS = ("theta", "u", "v", "qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr", "sgs_tke", "o3mr")

#: Card memory of the window (MiB), from the door's own runs (MEASURED_FROM), read as this process's memory:
#:   fixed_mib               the suite's tables on the card whatever the mesh (TEMPO's, RRTMGP's, the aerosol
#:                           climatology): 9,414 MiB in use between the window's stages at 120 km and at 60 km
#:   physics_mib_per_column  one column chunk of the binary64 physics with its twins' tapes (the tangent's peak at
#:                           120 km, 19,564 MiB, is this term)
#:   tape / offload          the dynamics per (cells + edges) x levels: its reverse with the step's tape on the
#:                           card (25,039 MiB in use after the taped forward at 120 km; 76,418 MiB at 60 km), or
#:                           with the step kept on the host and in files. Kept on the host, the reverse still makes
#:                           one work area of the taped rules on the card, 20 bytes x 1,296 a mesh edge (12.7 GB at
#:                           60 km) beside 20.5 GB in use: 33.2 GB at 60 km, which a 32 GB card does not hold (the
#:                           run stopped there, 1 December 2026), so the price refuses that card at 60 km
#:   tangent                 the dynamics' tangent-linear run per (cells + edges) x levels: it keeps a tangent for
#:                           every array of the step on the card and has no host offload (32,610 MiB at 60 km on a
#:                           96 GB card); only the doors that run a tangent (tangent, adjoint-test) pay it
MEMORY = {"fixed_mib": 9500.0, "physics_mib_per_column": 4.9, "tape_mib_per_cell_level": 0.00205,
          "offload_mib_per_cell_level": 0.00064, "tangent_mib_per_cell_level": 0.00064, "margin": 1.05}
#: Host memory (MiB): what the process holds before any step, and one step's checkpoint a mesh cell.
HOST = {"fixed_mib": 15600.0, "mib_per_cell_step": 0.0555}
#: Disk the host offload writes under OUT/spill for one step (MiB per (cells + edges) x levels); removed after each.
SPILL_MIB_PER_CELL_LEVEL = 0.0012
MEASURED_FROM = ("gfs_v17 windows of 2 steps from GFS 2024-05-21 00Z, physics chunks of 2,048 columns, strict physics: "
                 "x1.40962 (120 km) and x1.163842 (60 km), 55 levels, on a 32 GB and a 96 GB card (1 December 2026)")
#: the share of the card's free memory the dynamics' reverse tape may hold on the card
TAPE_SHARE = 0.15
#: The doors that take --check-all: each exported sensitivity field, or each multiplier with a gradient, checked
#: alone against its own forward ladder (without it: the largest, and the rest are not offered).
CHECK_ALL_DOORS = ("sensitivity", "param-grad")
#: The size of a sensitivity field's own check direction at its peak at h = 1, as a share of the field's
#: root-mean-square at the start: the theta check's 1 K at its peak is about 1/300 of theta_m.
FIELD_STEP = 1.0 / 300.0
#: Columns in a physics chunk when --chunk-cols is not given: the size the measured rows ran.
DEFAULT_CHUNK = 2048
#: WOOF_HEX_GFS_V17_OFFLOAD: 1 keeps the dynamics' reverse on the host and in files whatever the card, 0 never does.
OFFLOAD_ENV = "WOOF_HEX_GFS_V17_OFFLOAD"

#: Words of the plan route that gfs_v17's window does not take, with the reason the door prints.
NOT_HERE = (
    ("row", None, "--row: gfs_v17 is made for the mesh (--mesh); the door table's rows are the hrrrv5 plan route's"),
    ("plan", None, "--plan: gfs_v17's window records its own forward from --init; a recorded plan package is the "
                   "hrrrv5 plan route's"),
    ("hrrrv5_rules", "shipped", "--hrrrv5-rules: hrrrv5's window rules"),
    ("record_route", None, "--record-route: the hrrrv5 recorder's kernel forms"),
    ("cumulus", None, "--cumulus: gfs_v17 runs its own convection (SAMF deep and shallow)"),
    ("tempo_image", "shipped", "--tempo-image: hrrrv5's taped TEMPO image"),
    ("inner_model", "full", "--inner-model: the hrrrv5 plan route's reduced and simple linear models"),
    ("inner_model_keep", None, "--inner-model-keep: the hrrrv5 plan route's reduced linear model"),
    ("case", None, "--case: a limited-area case; gfs_v17's window is global"),
    ("rank_plans", None, "--rank-plans: rank plans of the hrrrv5 plan route"),
    ("gradient_plan", None, "--gradient-plan: a companion mesh's hrrrv5 plan"),
    ("radiation_seed", None, "--radiation-seed: hrrrv5's radiation seeding"),
    ("boundary_layer", None, "--boundary-layer: the hrrrv5 rows' boundary-layer routes"),
    ("objectives", None, "--objectives: one objective a command on gfs_v17"),
    ("checked_forward", False, "--checked-forward: the plan route's recorded-forward comparison"),
    ("keep_forward", None, "--keep-forward: the plan route's loaded program"),
    ("cloud_derivative", None, "--cloud-derivative: the 3 km storm row's cloud derivative routes"),
    ("first_gradient", None, "--first-gradient: the plan route's recording"),
    ("plant_error", None, "--plant-error: the plan route's planted backward code"),
    ("directions", None, "--directions: the plan route's direction table (gfs_v17 checks the bump direction)"),
    ("strict_from", None, "--strict-from: the plan route's kept strict check"),
    ("rank_plans", None, "--rank-plans: rank plans of the hrrrv5 plan route"),
)


class GfsV17DoorError(RuntimeError):
    """A gfs_v17 derivative door refused, with the reason named; nothing ran on a card."""


def wants(args: argparse.Namespace) -> bool:
    """True when the command asks for the gfs_v17 suite on the default back end (the window of the coupled step)."""
    return (getattr(args, "suite", None) == SUITE and getattr(args, "ad_backend", "plan") == "plan"
            and (getattr(args, "reverse", None) in (None, "window")))


def refuse_words(args: argparse.Namespace, door: str) -> None:
    for name, default, why in NOT_HERE:
        value = getattr(args, name, default)
        if value not in (default, None, False) and value != default:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: {why}; not a word of the gfs_v17 window. Nothing ran")
    if getattr(args, "record_ranks", 1) not in (None, 1):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --record-ranks: the gfs_v17 window runs on one card")
    gm = getattr(args, "gradient_mesh", None)
    if gm not in (None, "auto", "native"):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --gradient-mesh {gm}: the gradient is taken on the mesh "
                              "itself (native)")
    if getattr(args, "physics_mode", None) not in (None, "exact"):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --physics-mode {args.physics_mode}: the window is of the "
                              "strict (binary64) GFS physics and the recorded forward")
    cards = getattr(args, "cards", None)
    if cards and len([c for c in str(cards).split(",") if c.strip()]) > 1:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --cards {cards}: the gfs_v17 window runs on one card (the "
                              "physics runs in column chunks to fit it); pass --card N")
    if door == "param-grad" and getattr(args, "params", None):
        raise GfsV17DoorError("param-grad --suite gfs_v17: --params: gfs_v17's parameters are the multipliers of "
                              "the physics tendencies (" + ", ".join(PARAMS) + "), all reported; no table is read")
    # THE BREAKAGE THIS PREVENTS: --dot-directions -1 ran no whole-state pair and --proof printed PASS over zero
    # pairs on an adjoint whose vertical momentum was 3 per cent off (0 read as 1 by the 'or 1' below it).
    given_dirs = getattr(args, "dot_directions", None)
    if given_dirs is not None and int(given_dirs) < 1:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --dot-directions {given_dirs}: the whole-state transpose "
                              "reads at least one random direction. Nothing ran")
    if getattr(args, "check_all", False) and door not in CHECK_ALL_DOORS:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --check-all is a word of " + " and ".join(CHECK_ALL_DOORS)
                              + f"; {door} " + ("checks every field it writes already" if door == "tangent"
                                                else "writes no field") + ". Nothing ran")
    if getattr(args, "dot_redraw", False):
        from .. import ad_doors as _doors
        from .. import dot_bar as _dot_bar
        need = int((_dot_bar.bar_of(_doors.load_table()).get("drift") or {}).get("min_directions") or 8)
        given = int(getattr(args, "dot_directions", None) or 1)
        if given < need:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --dot-redraw judges {need} or more random pairs, each "
                                  f"read at two sizes: give --dot-directions {need} or more (given {given}). "
                                  "Nothing ran")
        if getattr(args, "proof", False):
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --proof holds every random pair to the bar and "
                                  "--dot-redraw judges them on the window's measured rounding: give one. Nothing ran")
    metric = getattr(args, "metric", None)
    if metric is not None and metric not in METRICS:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --metric {metric!r}: the gfs_v17 window offers "
                              + ", ".join(sorted(METRICS)) + ". Nothing ran")
    if metric in COLUMN_METRICS and getattr(args, "levels", None):
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --levels with --metric {metric}: {metric} is the weight of "
                              "the whole column; drop --levels. Nothing ran")


# ----------------------------------------------------------------------------------------------------- the case
def find_start(init: Path, explicit: Path | None) -> Path | None:
    """The gfs_v17 start's surface and land file (``<physics-init>.gfs_v17.nc``) for ``init``."""
    if explicit is not None:
        return Path(explicit)
    init = Path(init)
    folder = init if init.is_dir() else init.parent
    near = [init.with_name(init.name + ".gfs_v17.nc")] if init.is_file() else []
    for root in (folder, folder.parent):
        near += sorted(root.glob("*.gfs_v17.nc"))
    return next((p for p in near if p.is_file()), None)


def resolve_case(args: argparse.Namespace, door: str) -> dict:
    """--init: a woof hex global run folder holding init/init.nc (or that init file); the start file beside it
    (or --gfs-start), the start time from the init.  The run folder's plan names the forecast whose start the
    window steps (Run.build refuses an init with no plan beside it)."""
    from .. import ad_doors as D
    raw = getattr(args, "init", None)
    if raw is None:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --init INIT is needed: the window steps your forecast's "
                              "own start, so INIT is the run folder of a woof hex global run with "
                              "--forecast-arg=--physics-suite=gfs_v17 (or the init.nc inside it). Nothing ran")
    init = Path(raw).expanduser()
    if init.is_dir():
        for cand in (init / "init" / "init.nc", init / "init.nc"):
            if cand.is_file():
                init = cand
                break
    if not init.is_file():
        raise GfsV17DoorError(f"{door} --suite gfs_v17: --init {raw}: no init file there. Nothing ran")
    start = find_start(init, getattr(args, "gfs_start", None))
    when = D._init_xtime(str(init))
    if when is None:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: {init} carries no xtime (the start time). Nothing ran")
    return {"init": init, "start": start, "start_time": when}


def ensure_start(case: dict, out: Path) -> Path:
    """The gfs_v17 start file, made by the start door when none lies beside the init."""
    if case["start"] is not None and Path(case["start"]).is_file():
        return Path(case["start"])
    from .. import gfs_v17_start as S
    dest = out / "start" / "physics-init.nc"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for p in dest.parent.glob("physics-init.nc*"):
        p.unlink()
    print(f"woof hex: gfs_v17: no start file beside {case['init']}: making it with the gfs_v17 start door "
          f"({S.companion_path(dest).name})", flush=True)
    S.prepare_gfs_v17_init(case["init"], dest, None, case["start_time"].strftime("%Y-%m-%d_%H:%M:%S"))
    case["start"] = S.companion_path(dest)
    return case["start"]


def forecast_step(mesh_name: str, facts: dict) -> tuple[float, str]:
    """The step the forecast runs gfs_v17 at on this mesh: the global door's (data/global-runs.v1.json: the mesh's
    nominal spacing, MPAS's 6 s per km dividing the radiation interval, under the arm's cap if it has one); a mesh
    the table does not hold takes hex's rule on the grid's own spacing. THE BREAKAGE THIS PREVENTS: the row rule on
    the grid's nominalMinDc gave 450 s at 120 km, where the gfs_v17 forecast steps 720 s, so the window was of a
    different step than the forecast's."""
    from . import rows as R
    try:
        from .. import global_door as G
        from ..mpas_defaults import default_dt_seconds
        mesh = (G.load_table().get("meshes") or {}).get(mesh_name)
        if mesh is not None:   # gfs_v17 calls radiation every 3600 s (fhswr), the interval the step divides
            step = default_dt_seconds(float(mesh["nominal_dx_m"]), radiation_seconds=RADIATION_S)
            return float(step["dt_seconds"]), (f"the forecast's step for {mesh_name}: 6 s per km of "
                                               f"{float(mesh['nominal_dx_m']) / 1000:g} km, dividing gfs_v17's "
                                               f"{RADIATION_S:g} s radiation interval")
    except (ImportError, KeyError, ValueError, TypeError):
        pass
    return R.default_dt(facts.get("nominal_dc_m"), RADIATION_S), "hex's rule on the grid's nominalMinDc"


RADIATION_S = 3600.0


def whole_mesh_cell_area(area) -> bool:
    """Hand the engine the whole mesh's cell areas, so every column chunk's GSL drag takes the GFS resolution row the
    forecast takes (woof.core.gfs_v17_whole_mesh: the row is chosen from the mean cell area of the columns the
    drag is built on). THE BREAKAGE THIS PREVENTS: the window builds the drag once per column chunk, so on a mesh
    whose cells vary in size (a variable-resolution or regionally refined global mesh) a chunk of small cells chose
    another resolution row than the forecast did, and the window was of a different drag than the forecast's.
    False on an engine without the module (its drag reads the chunk's own cells)."""
    try:
        from woof.core import gfs_v17_whole_mesh as whole
    except ImportError:
        return False
    whole.clear()
    whole.register(cell_area=np.asarray(area, np.float64))
    return True


# ----------------------------------------------------------------------------------------------------- memory
def need_card_mib(cells: int, edges: int, levels: int, chunk_cols: int, offload: bool = False,
                  tangent: bool = False) -> int:
    """The card memory the window's reverse needs (MiB): the suite's tables and the larger of its two phases, which
    never hold the card together: one physics chunk with its twins, or the dynamics' reverse of one step with its
    tape on the card, or kept on the host and in files (``offload``)."""
    m = MEMORY
    size = (cells + edges) * levels
    dyn = m["offload_mib_per_cell_level" if offload else "tape_mib_per_cell_level"] * size
    if tangent:   # the tangent-linear run of the dynamics, which has no host offload
        dyn = max(dyn, m["tangent_mib_per_cell_level"] * size)
    phys = m["physics_mib_per_column"] * min(chunk_cols, cells)
    return int(math.ceil((m["fixed_mib"] + max(dyn, phys)) * m["margin"]))


def choose_chunk(cells: int, edges: int, levels: int, free_mib: int | None, asked: int | None) -> int:
    """Columns per physics chunk: --chunk-cols, else DEFAULT_CHUNK (the size the door's price was measured at),
    halved while even the host-offload window would not fit the card's free memory, never under 512.
    THE BREAKAGE THIS PREVENTS: the chunk was sized from a price nobody had measured, and on a large card the
    whole mesh became one chunk, whose twins' tapes do not fit any card (120 km as one chunk ran out of 32 GB)."""
    if asked:
        return min(int(asked), cells)
    chunk = min(cells, DEFAULT_CHUNK)
    # a smaller chunk only while it lowers the price: where the dynamics' reverse is the larger term it does not
    # (60 km on a 32 GB card went down to 512 columns, four times the physics time, for the same refusal)
    while (free_mib is not None and chunk > 512 and need_card_mib(cells, edges, levels, chunk, True) > free_mib
           and need_card_mib(cells, edges, levels, chunk // 2, True) < need_card_mib(cells, edges, levels, chunk, True)):
        chunk //= 2
    return chunk


def plan_card(cells: int, edges: int, levels: int, free_mib: int | None, asked_chunk: int | None,
              word: str | None = None, tangent: bool = False) -> dict:
    """How the window runs on the card: the physics chunk, whether the dynamics' reverse keeps its step on the host
    and in files (host offload), and the card memory that takes. The tape stays on the card when it fits what is
    free; else host offload; ``word`` (WOOF_HEX_GFS_V17_OFFLOAD) 1 or 0 decides it whatever the card."""
    chunk = choose_chunk(cells, edges, levels, free_mib, asked_chunk)
    on_card = need_card_mib(cells, edges, levels, chunk, False, tangent)
    on_host = need_card_mib(cells, edges, levels, chunk, True, tangent)
    if word in ("0", "1"):
        offload, why = word == "1", f"{OFFLOAD_ENV}={word}"
    elif free_mib is not None and on_card > free_mib:
        offload, why = True, (f"the step's tape on the card would take about {on_card:,} MiB and {free_mib:,} MiB "
                              "is free")
    else:
        offload, why = False, "the step's tape fits the card"
    return {"chunk_cols": chunk, "offload": offload, "why": why, "need_mib": on_host if offload else on_card,
            "need_tape_on_card_mib": on_card, "need_host_offload_mib": on_host}


def spill_need_mib(cells: int, edges: int, levels: int) -> int:
    """Disk the host offload writes under OUT/spill for one step (it is removed after each step)."""
    return int(math.ceil(SPILL_MIB_PER_CELL_LEVEL * (cells + edges) * levels))


def host_need_mib(cells: int, edges: int, levels: int, steps: int, pool_bytes_per_column: float = 0.0) -> int:
    """Host memory of the window (MiB): what the process holds before any step and a checkpoint a step (the dycore
    state, the tendency table, the column state and the carried GFS pool), as the door's runs measured them."""
    return int(math.ceil(HOST["fixed_mib"] + HOST["mib_per_cell_step"] * cells * (steps + 1)))


def card_free_mib(card: str) -> int | None:
    from .. import ad_doors as D
    return D.free_mib(card)


# ----------------------------------------------------------------------------------------------------- state
def bump(geometry: dict, nz: int, at: str, level: int, amplitude: float, radius_km: float, width: float):
    from .. import ad_doors as D
    la, lo = (float(x) for x in at.split(","))
    r = D.great_circle_km(la, lo, geometry["latCell"], geometry["lonCell"])
    horiz = np.exp(-0.5 * (r / radius_km) ** 2)
    k = np.arange(nz, dtype=np.float64)
    vert = np.exp(-0.5 * ((k - (level - 1)) / width) ** 2)
    return amplitude * vert[:, None] * horiz[None, :]   # (nz, nc) K


def theta_m(x: dict) -> np.ndarray:
    return np.asarray(x["rho_theta"], np.float64) / np.asarray(x["rho"], np.float64)


RVORD = 461.6 / 287.0


def column_of(dzeta, scalar_names) -> dict:
    """What a column metric needs beyond the state: each layer's thickness in the dycore's height coordinate
    (1/rdzw; rho is the dycore's rho_zz, so rho_zz dzeta is the dry mass of the layer per unit area) and the scalar
    indices that are water mass."""
    names = list(scalar_names)
    return {"dzeta": np.asarray(dzeta, np.float64).reshape(-1),
            "water": [i for i, n in enumerate(names) if n in WATER_MASS]}


def _water_total(x: dict, column: dict) -> np.ndarray:
    s = np.asarray(x["scalars"], np.float64)
    return np.sum(s[column["water"]], axis=0) if column["water"] else np.zeros(s.shape[1:])


def _need_column(name: str, column: dict | None) -> dict:
    if column is None:
        raise GfsV17DoorError(f"--metric {name}: the column's layer thicknesses are needed (column_of)")
    return column


def metric_value(x: dict, name: str, w: np.ndarray, levels: list[int], column: dict | None = None) -> float:
    if name == "ps":
        col = _need_column(name, column)
        rho = np.asarray(x["rho"], np.float64)
        ps = GRAVITY * np.sum(col["dzeta"][:, None] * rho * (1.0 + _water_total(x, col)), axis=0)
        return float(np.sum(ps * w) / np.sum(w))
    if name == "qv":
        f = np.asarray(x["scalars"][0], np.float64)
    else:
        f = theta_m(x)
        if name == "theta":
            f = f / (1.0 + RVORD * np.asarray(x["scalars"][0], np.float64))
    return float(np.sum(f[levels] * w[None, :]) / (len(levels) * np.sum(w)))


def metric_seed(x: dict, name: str, w: np.ndarray, levels: list[int], column: dict | None = None) -> dict:
    """dJ/dx at the window end, in the dycore's prognostic variables (rho, rho_theta, rho_u, rho_w, scalars)."""
    rho = np.asarray(x["rho"], np.float64)
    rt = np.asarray(x["rho_theta"], np.float64)
    qv = np.asarray(x["scalars"][0], np.float64)
    norm = len(levels) * float(np.sum(w))
    g = {k: np.zeros(np.asarray(x[k]).shape, np.float64) for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    if name == "ps":
        col = _need_column(name, column)
        wz = GRAVITY * col["dzeta"][:, None] * (w / float(np.sum(w)))[None, :]
        g["rho"] = wz * (1.0 + _water_total(x, col))
        for i in col["water"]:
            g["scalars"][i] = wz * rho
        return g
    wl = np.zeros(rho.shape)
    wl[levels] = w[None, :] / norm
    if name == "qv":
        g["scalars"][0] = wl
    elif name == "theta_m":
        g["rho_theta"] = wl / rho
        g["rho"] = -wl * rt / rho**2
    else:
        fac = 1.0 / (1.0 + RVORD * qv)
        g["rho_theta"] = wl * fac / rho
        g["rho"] = -wl * fac * rt / rho**2
        g["scalars"][0] = -wl * (rt / rho) * RVORD * fac**2
    return g


def vdot(a: dict, b: dict) -> float:
    return float(sum(np.sum(np.asarray(a[k], np.float64) * np.asarray(b[k], np.float64)) for k in a if k in b))


def axpy(x: dict, h: float, d: dict) -> dict:
    out = dict(x)
    for k, v in d.items():
        out[k] = (np.asarray(x[k], np.float64) + h * np.asarray(v, np.float64)).astype(np.asarray(x[k]).dtype)
    return out


def axpy_f64(x: dict, h: float, d: dict) -> dict:
    out = dict(x)
    for k, v in d.items():
        out[k] = np.asarray(x[k], np.float64) + float(h) * np.asarray(v, np.float64)
    return out


def tendency_dot(adjoint, tendency) -> float:
    """sum(adjoint * tendency) in binary64, each array on the host or on the card. THE BREAKAGE THIS PREVENTS:
    param-grad multiplied the window's adjoint of a tendency (kept on the host between reverses) by the tendency
    table moved to the card, and stopped on "Unsupported type numpy.ndarray" after the first dynamics reverse."""
    host = lambda a: np.asarray(a.get() if hasattr(a, "get") else a, np.float64)
    return float(np.sum(host(adjoint) * host(tendency)))


def to_host(tree: dict) -> dict:
    import cupy as cp
    return {k: (cp.asnumpy(v) if isinstance(v, cp.ndarray) else np.asarray(v)) for k, v in tree.items()}


# ----------------------------------------------------------------------------------------------------- build
class Run:
    """One door's window: mesh, start, dycore and physics built, timings and card memory read as it goes."""

    def __init__(self, args: argparse.Namespace, door: str):
        from .. import ad_doors as D
        from . import rows as R
        self.args, self.door = args, door
        self.t0 = time.monotonic()
        self.stages: list[dict] = []
        refuse_words(args, door)
        if getattr(args, "mesh", None) is None:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --mesh MESH is needed (x1.40962 for 120 km, x1.163842 "
                                  "for 60 km, or a grid file). Nothing ran")
        # a mesh name with no grid file, or a grid the row helpers cannot read, is a refusal in one line.
        # THE BREAKAGE THIS PREVENTS: `--mesh x1.40962` on a machine without that mesh ended in a Python traceback
        # (woof.hex.ad.rows.AdRowError passed through the door) instead of the line that says where to put the grid.
        try:
            self.mesh = R.find_mesh(args.mesh, Path(args.grid) if getattr(args, "grid", None) else None, None)
            self.case = resolve_case(args, door)
            facts = R.mesh_facts(Path(self.mesh["grid"]), self.case["init"])
        except R.AdRowError as error:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: {error}. Nothing ran") from None
        self.cells, self.edges = int(facts["cells"]), int(facts["edges"])
        self.levels = int(facts.get("levels") or 55)
        self.dt, self.dt_rule = ((float(args.dt), "given (--dt)") if getattr(args, "dt", None)
                                 else forecast_step(self.mesh["mesh"], facts))
        self.steps = int(args.steps) if getattr(args, "steps", None) else DEFAULT_STEPS[door]
        if self.steps < 1:
            raise GfsV17DoorError(f"{door} --suite gfs_v17: --steps {self.steps}: at least one step")
        self.out = Path(args.out)
        self.out.mkdir(parents=True, exist_ok=True)
        D.refuse_no_local_gpu()
        self.card = D.card_of(args)
        free = card_free_mib(self.card)
        total = D.total_mib(self.card)
        lease = os.environ.get("WOOF_HEX_CARD_SHARE_MIB", "")   # a card scheduler's share of a shared card, when it says
        if lease.isdigit() and int(lease) > 0:
            free = int(lease) if free is None else min(free, int(lease))
        plan = plan_card(self.cells, self.edges, self.levels, free, getattr(args, "chunk_cols", None),
                         os.environ.get(OFFLOAD_ENV), tangent=door in ("tangent", "adjoint-test"))
        self.chunk, self.offload, self.need_mib = plan["chunk_cols"], plan["offload"], plan["need_mib"]
        self.host_need = host_need_mib(self.cells, self.edges, self.levels, self.steps)
        self.spill_need = spill_need_mib(self.cells, self.edges, self.levels) if self.offload else 0
        self.price = {"card_need_mib": self.need_mib, "card_total_mib": total, "card_free_mib": free,
                      "chunk_cols": self.chunk, "host_need_mib": self.host_need, "host_offload": self.offload,
                      "host_offload_why": plan["why"], "need_tape_on_card_mib": plan["need_tape_on_card_mib"],
                      "need_host_offload_mib": plan["need_host_offload_mib"], "spill_need_mib": self.spill_need,
                      "rule": {**MEMORY, "host": dict(HOST), "spill_mib_per_cell_level": SPILL_MIB_PER_CELL_LEVEL},
                      "measured_from": MEASURED_FROM}
        how = (f"; the dynamics' reverse keeps its step on the host and in files under {self.out / 'spill'} (about "
               f"{self.spill_need:,} MiB of disk a step: {plan['why']})" if self.offload else "")
        print(f"woof hex {door}: gfs_v17 window on {self.mesh['mesh']} ({self.cells:,} cells, {self.levels} levels), "
              f"{self.steps} steps of {self.dt:g} s from {self.case['start_time']:%Y-%m-%d %H:%M} UTC; physics in "
              f"chunks of {self.chunk:,} columns; card {self.card}: needs about {self.need_mib:,} MiB "
              f"({'free ' + format(free, ',') + ' MiB' if free is not None else 'free memory not readable'}), "
              f"host about {self.host_need:,} MiB{how}", flush=True)
        if total is not None and self.need_mib > total:
            raise D.CardMemoryError(f"{door} --suite gfs_v17 on {self.mesh['mesh']}: the window needs about "
                                    f"{self.need_mib:,} MiB of card memory even with the physics in chunks of "
                                    f"{self.chunk:,} columns and the dynamics' reverse kept on the host"
                                    + (" (the tangent-linear run, which this door makes, keeps a tangent of the "
                                       "whole step on the card)" if door in ("tangent", "adjoint-test") else "")
                                    + f"; card {self.card} has {total:,} MiB. A card with more memory takes this "
                                    "mesh; a coarser mesh fits this card. Nothing ran")
        if self.offload:
            import shutil
            disk = shutil.disk_usage(self.out).free // 2**20
            if self.spill_need > disk:
                raise D.DiskSpaceError(f"{door} --suite gfs_v17 on {self.mesh['mesh']}: the dynamics' reverse writes "
                                       f"about {self.spill_need:,} MiB a step under {self.out / 'spill'} (the step's "
                                       f"tape does not fit this card) and {disk:,} MiB is free there. Another --out, "
                                       "or a card with more memory. Nothing ran")
        if free is not None and self.need_mib > free:
            waited = D.admit_card(self.card, self.need_mib, float(getattr(args, "wait_card", 0.0) or 0.0))
            self.price["admitted"] = waited
        avail = D.host_available_mib()
        if avail is not None and self.host_need > avail:
            raise D.HostMemoryError(f"{door} --suite gfs_v17: the window keeps {self.steps} steps of checkpoints on "
                                    f"the host, about {self.host_need:,} MiB; {avail:,} MiB is available. Fewer "
                                    "--steps, or a host with more memory. Nothing ran")

    def watch_card(self) -> None:
        """This process's own card memory, read every 2 s by nvidia-smi (other processes on a shared card are not
        counted): the peak goes in the receipt and the door's price is checked against it."""
        import threading
        from .. import ad_doors as D
        self.card_peak_mib = 0
        self._watching = True

        def loop():
            while self._watching:
                held = sum(D.process_card_mib(os.getpid()).values())
                self.card_peak_mib = max(self.card_peak_mib, held)
                time.sleep(2.0)
        threading.Thread(target=loop, daemon=True).start()

    def stage(self, what: str, t0: float) -> None:
        self.stages.append({"stage": what, "seconds": round(time.monotonic() - t0, 3),
                            "card_peak_mib_so_far": int(getattr(self, "card_peak_mib", 0))})
        print(f"woof hex {self.door}: {what}: {time.monotonic() - t0:.1f} s (card peak so far "
              f"{int(getattr(self, 'card_peak_mib', 0)):,} MiB)", flush=True)

    def build(self) -> None:
        t0 = time.monotonic()
        self.watch_card()
        start = ensure_start(self.case, self.out)
        # the radiation twins read RRTMGP's tables from WOOF_GFS_RADIATION_DATA or the packaged folder, which the
        # fetched tier leaves empty: point them where the forecast's host finds them (fetched, size and sha256
        # checked). THE BREAKAGE THIS PREVENTS: the window's tangent stopped at its first dcyc2t3 on
        # "rrtmgp-data-lw-g128-210809.nc has no unique physics table pin" (120 km, 1 Dec).
        if not os.environ.get("WOOF_GFS_RADIATION_DATA"):
            from woof.core.gfs_radiation_fix import ensure_radiation_data_dir
            os.environ["WOOF_GFS_RADIATION_DATA"] = str(ensure_radiation_data_dir(
                None, year=self.case["start_time"].year))
        from . import gfs_v17_coupled as C
        from . import gfs_v17_window as W
        from .. import ad_doors as D
        # The window steps the forecast's own start: the dycore the forecast door prepares for this run folder
        # (woof.hex.ad.gfs_v17_forecast_start), not one assembled here.
        from . import gfs_v17_forecast_start as FS
        plan = FS.find_plan(Path(self.case["init"]))
        if plan is None:
            raise GfsV17DoorError(f"{self.door} --suite gfs_v17: --init {self.case['init']} is not inside a "
                                  "woof hex global run folder (no global-plan.json beside it). The window "
                                  "steps the forecast's own start, which that plan names: pass the run folder "
                                  "of woof hex global --forecast-arg=--physics-suite=gfs_v17. Nothing ran")
        try:
            handed = FS.hand_over(FS.forecast_command(plan, grid=Path(self.mesh["grid"]), init=Path(self.case["init"]),
                                                      out=self.out / "forecast-start",
                                                      seconds=self.steps * self.dt),
                                  FS.door_environment(plan, Path(self.mesh["grid"])))
            dycore, mesh, pg, prg, names = FS.build_dycore(handed)
        except FS.ForecastStartError as error:
            raise GfsV17DoorError(f"{self.door} --suite gfs_v17: {error}. Nothing ran") from None
        step = float(dycore.config.config_dt)
        if step != float(self.dt):
            if getattr(self.args, "dt", None):
                raise GfsV17DoorError(f"{self.door} --suite gfs_v17: --dt {self.dt:g} is not the forecast's step "
                                      f"on this mesh ({step:g} s); the window steps the forecast. Nothing ran")
            self.dt, self.dt_rule = step, "the forecast door's step for this run folder"
        self.forecast_start = {"plan": str(plan), "scalar_names": list(names), "dt_seconds": step,
                               "config_type": type(dycore.config).__name__}
        from woof.core import gfs_v17_host as _host_module
        if _host_module.registered_start_file():
            start = Path(_host_module.registered_start_file())   # the start file the forecast's host reads
        self.geometry = D.mesh_geometry(Path(self.mesh["grid"]), self.cells, self.edges)
        # the columns' latitude, longitude, terrain and area as the forecast's column seam hands them to its GFS
        # host (the driver's constructor values; the mesh's cell area)
        values = handed["host"]["constructor_values"]
        lat = np.asarray(values["latitude_deg"], np.float64).reshape(-1)
        lon = np.asarray(values["longitude_deg"], np.float64).reshape(-1)
        seam_terrain = np.asarray(values["terrain_height_m"], np.float64).reshape(-1)
        from ..drivers import run_cuda_v841_full_physics_x4 as _proof
        area = np.asarray(_proof._mesh_value(mesh, "areaCell"), np.float64).reshape(-1)
        del handed
        from woof.netcdf_bridge import open_dataset
        with open_dataset(Path(self.case["init"])) as ds:
            ter = seam_terrain
            # GFS's land mask for TEMPO's radii, as the forecast forms it: xland < 1.5 and sea ice under 0.15
            xland = np.asarray(ds.variables["xland"][:], np.float64).reshape(-1)[:self.cells]
            xice = (np.asarray(ds.variables["xice"][:], np.float64).reshape(-1)[:self.cells]
                    if "xice" in ds.variables else np.zeros(self.cells))
        land = ((xland < 1.5) & (xice < 0.15)).astype(np.float32)
        whole_mesh_cell_area(area)
        nlev, dt, when, ncell = self.levels, self.dt, self.case["start_time"], self.cells

        def pool_for_columns(cols):
            from woof.core.gfs_v17_host import GfsV17Host
            host = GfsV17Host(ncol=len(cols), nlev=nlev, dt=dt, start_time=when, latitude_deg=lat[cols],
                              longitude_deg=lon[cols], cell_area_m2=area[cols], terrain_height_m=ter[cols],
                              start_file=str(start), numerics="strict", cells=np.asarray(cols), nmesh=ncell)
            host._clock(0.0)
            host._reset()
            return dict(host.f)

        self.physics = W.WindowPhysics(pool_for_columns=pool_for_columns, chunk_cols=self.chunk, start_time=when,
                                       land=land)
        prec = "f32"   # the dynamics and its derivative are binary32 (the dycore's); the GFS physics twins binary64
        self.window = W.Window(dycore, pg, prg, names, self.physics, dt=self.dt, prec=prec)
        # the window's first step reads the diagnostics the start was loaded with, as the forecast's does
        self.window.use_start_diagnostics()
        # the dynamics' reverse tape: on the card up to a share of what was free when the door started, the rest on
        # the host (a 24 GB card has no room for the coupled step's fixed 24 GiB beside the dycore)
        free = self.price.get("card_free_mib")
        if free:
            self.window.ad_tape_bytes = max(2048, int(TAPE_SHARE * free)) * 2**20
            self.price["ad_tape_on_card_mib"] = int(self.window.ad_tape_bytes / 2**20)
        # host offload (plan_card: the step's tape does not fit the card, or WOOF_HEX_GFS_V17_OFFLOAD=1): the
        # dynamics' reverse keeps its intermediates on the host and in files under OUT/spill
        if self.offload:
            self.window.ad_offload_dir = str(self.out / "spill")
            self.window.ad_offload_prep = True
            self.price["ad_intermediates"] = f"host and files under {self.out / 'spill'} (removed after each step)"
        self.precision = prec
        self.check_precision = str(getattr(self.args, "check_precision", None) or "f32")
        self._f64_shadow = None
        self._f64_xN = None
        self.f64_parity = None
        self.x0 = {k: self.window.x0[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
        if self.check_precision == "f64":
            # the binary64 comparison forward is cloned from the window as built, before any forward is recorded.
            # THE BREAKAGE THIS PREVENTS: cloned after the recorded forward it stepped every word to NaN at its
            # first or second step (120 km, 2 Dec 2026), so no door gave a verdict with --check-precision f64
            self.f64_shadow()
        import cupy as cp
        rdzw = dycore.atmosphere.vertical.rdzw
        rdzw = cp.asnumpy(rdzw) if isinstance(rdzw, cp.ndarray) else np.asarray(rdzw)
        self.column = column_of(1.0 / np.asarray(rdzw, np.float64), names)
        self.stage("build (mesh, start, dycore, physics)", t0)

    def forward(self) -> dict:
        t0 = time.monotonic()
        from .compiled import engine as E
        self.window.record_forward(self.steps)
        xN = E.snapshot_dycore_state(self.window.dycore)
        self.xN = {k: xN[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
        self.stage(f"forward, {self.steps} steps recorded", t0)
        return self.xN

    def start_of(self, d: dict, h: float) -> dict:
        """The start the window runs from x0 + h d (exact binary64 under --check-precision f64)."""
        return axpy_f64(self.x0, h, d) if self.check_precision == "f64" else axpy(self.x0, h, d)

    def f64_shadow(self):
        if self._f64_shadow is None:
            from .f64_comparison import F64ComparisonShadow
            t0 = time.monotonic()
            self._f64_shadow = F64ComparisonShadow(self.window)
            self.stage("binary64 comparison shadow", t0)
        return self._f64_shadow

    def check_base(self, jf, j0_f32: float, xN_f32: dict, *, cache_step0_phase1: bool = False) -> tuple[float, dict]:
        """Base (j0, xN) of the comparison forward: unchanged for f32, binary64 base + parity for f64."""
        if self.check_precision != "f64":
            return j0_f32, xN_f32
        if self._f64_xN is None:
            from .f64_comparison import same_model_parity
            t0 = time.monotonic()
            cand_xN = self.f64_shadow().forward_from(
                self.window.x0, self.steps, cache_step0_phase1=cache_step0_phase1,
            )
            self.stage(f"binary64 base forward, {self.steps} steps", t0)
            j0_64 = jf(cand_xN)
            parity = same_model_parity(xN_f32, cand_xN, j0_f32, j0_64)
            self._f64_xN = cand_xN
            self.f64_parity = judge_parity(parity)
            p = self.f64_parity
            print(f"woof hex {self.door}: gfs_v17 binary64 same-model parity: J0_f32={p['J0_f32']:.10f}, "
                  f"J0_f64={p['J0_f64']:.10f} (|diff|={p['abs_diff_J0']:.3e}, rel={p['rel_diff_J0']:.2e}, "
                  f"{p['roundings']:.3g} binary32 roundings of J0, bar {p['bar_roundings']:g}: "
                  f"{'within' if p['within'] else 'NOT WITHIN: the comparison forward is not the window model, so the check is NOT JUDGEABLE'}); "
                  + ", ".join(f"{k} rel_L2={v['rel_l2']:.2e}" for k, v in p["fields"].items()), flush=True)
        return jf(self._f64_xN), self._f64_xN

    def nudged(self, d: dict, h: float) -> dict:
        t0 = time.monotonic()
        x = dict(self.window.x0)
        x.update(self.start_of(d, h))
        if self.check_precision == "f64":
            end = self.f64_shadow().forward_from(x, self.steps)
            self.stage(f"nudged forward [f64] h={h:g}", t0)
        else:
            end = self.window.forward_from(x, self.steps)
            self.stage(f"nudged forward h={h:g}", t0)
        return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}

    def tangent(self, d: dict) -> dict:
        t0 = time.monotonic()
        out = to_host(self.window.run_tl(d))
        self.stage("tangent-linear", t0)
        return out

    def adjoint(self, seed: dict) -> dict:
        t0 = time.monotonic()
        out = to_host(self.window.run_ad(seed))
        self.stage("adjoint", t0)
        return out

    def receipt(self, extra: dict) -> Path:
        from .. import ad_doors as D
        import cupy as cp
        doc = {
            "schema": "gpuwm-hex.ad-gfs-v17/v1", "door": self.door, "suite": SUITE,
            "what": ("the coupled gfs_v17 step (MPAS dynamics and the GFS v17 physics group, generated tangent-linear "
                     "and adjoint) over a checkpointed window; physics in column chunks"),
            "mesh": self.mesh["mesh"], "grid": str(self.mesh["grid"]), "cells": self.cells, "levels": self.levels,
            "init": str(self.case["init"]), "gfs_start": str(self.case["start"]),
            "start_time": self.case["start_time"].strftime("%Y-%m-%dT%H:%M:%S"),
            "steps": self.steps, "dt_s": self.dt, "dt_rule": self.dt_rule, "window_s": self.steps * self.dt, "precision": self.precision,
            "card": self.card, "card_name": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
            "memory": {**self.price, "card_peak_mib": int(getattr(self, "card_peak_mib", 0)),
                       "card_peak_how": "this process, nvidia-smi every 2 s",
                       "physics_carried_bytes": int(getattr(self.physics, "peak_carried_bytes", 0)),
                       "host_checkpoint_bytes": int(getattr(self.physics, "checkpoint_bytes", 0)),
                       "host_peak_rss_mib": _rss_peak_mib()},
            "physics_seconds": {k: round(v, 3) for k, v in self.physics.seconds.items()},
            "stages": self.stages, "seconds": round(time.monotonic() - self.t0, 3),
            "coverage": _coverage(),
            **({"check_precision": self.check_precision, "binary64_parity": self.f64_parity}
               if self.check_precision == "f64" else {}),
            "not_carried": not_carried(self.window),
            **extra,
        }
        for line in not_carried_lines(self.door, doc["not_carried"]):
            print(line, flush=True)
        path = self.out / "receipt.json"
        D._write_json(path, doc)
        return path


#: Kernels the window launches that have no derivative rule and need none: a check that writes a flag, and the
#: hand-over's sounding for the hrrrv5 land model (dz8w, qv_curr, t_phy, u_phy, v_phy, p8w), which the gfs_v17
#: physics never reads (its land model takes the GFS pool's own fields).
NO_DERIVATIVE_BY_DESIGN = frozenset({"validate_prep_v841_f32", "prep_noahmp_sounding_v841_f32"})


def not_carried(window) -> dict:
    """What the window's derivative engines did not carry, by name: kernels launched with no derivative rule (but
    the checks of NO_DERIVATIVE_BY_DESIGN) and pointer-table arguments not followed to their rows."""
    kernels = sorted(set(getattr(window, "unruled_kernels", ()) or ()) - NO_DERIVATIVE_BY_DESIGN)
    tables = sorted(f"{k} argument {i}" for k, i in (getattr(window, "unfollowed_tables", ()) or ()))
    return {"kernels_without_a_rule": kernels, "pointer_tables_not_followed": tables}


def not_carried_lines(door: str, found: dict) -> list[str]:
    out = []
    if found.get("kernels_without_a_rule"):
        out.append(f"woof hex {door}: gfs_v17: kernels of the step with no derivative rule (their part of the "
                   "derivative is not in this result): " + ", ".join(found["kernels_without_a_rule"]))
    if found.get("pointer_tables_not_followed"):
        out.append(f"woof hex {door}: gfs_v17: pointer tables the derivative did not follow to their rows (what the "
                   "rows carry is not in this result): " + ", ".join(found["pointer_tables_not_followed"]))
    return out


def _rss_peak_mib() -> int | None:
    try:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except (ImportError, OSError):
        return None


def _coverage() -> dict:
    try:
        from woof.ad.gfs_v17 import step as S
        cov = S.coverage()
        return {"have": len(cov["have"]), "missing": cov["missing"], "stale": cov["stale"]}
    except Exception as error:   # the receipt says why it could not read the engine's account
        return {"error": f"{type(error).__name__}: {error}"}


# ----------------------------------------------------------------------------------------------------- checks
def bars() -> dict:
    from .. import ad_doors as D
    table = D.load_table()
    t = table["thresholds"]
    h = table["doors"]["adjoint-test"].get("taylor_h") or [1.0, 0.3, 0.1, 0.03, 0.01]
    return {"dot_rel": float(t["dot_rel"]), "taylor_best_err": float(t["taylor_best_err"]),
            "zero_nonzero_words": int(t["zero_nonzero_words"]), "taylor_h": [float(x) for x in h],
            "dot_roundings": float(t["self_dot_bar"]["each_within_roundings"]), "table": table,
            "source": "the door table's thresholds (data/ad-doors.v1.json), the bars of the hrrrv5 window; the "
                      "dot in single-precision roundings (thresholds.self_dot_bar); the ladder judged by "
                      "woof.ad.gates.taylor_test"}


def _bars_doc(b: dict) -> dict:
    """The bars for a receipt (without the door table they were read from)."""
    return {k: v for k, v in b.items() if k != "table"}


def judge_parity(parity: dict) -> dict:
    """The binary64 comparison forward's base against the window's binary32 base, judged before any check uses it.

    The documented parity: the measure J0 of the binary64 base within the house's single-precision bar
    (thresholds.self_dot_bar.each_within_roundings, 4) of binary32 roundings of J0 from the binary32 base. Read on
    the forecast's window (120 km, 2 steps of 720 s, theta_m in a 1,500 km circle): 5.6e-9 to 5.9e-9 relative, 0.05
    roundings. The fields' rel_L2 are recorded and not judged: the scalars read 1.9e-2 there (microphysics species
    crossing switches), with every field finite. A base outside the bar makes every comparison of the door NOT
    JUDGEABLE (:func:`parity_refusal`).

    THE BREAKAGE THIS PREVENTS: the parity was printed and recorded only, so a comparison forward whose theta map was
    3 per cent off (J0 3 per cent off) checked its own 3 per cent wrong tangent and printed PASS under --proof."""
    from .. import dot_bar as DB
    bar = float(bars()["dot_roundings"])
    roundings = float(parity["abs_diff_J0"]) / (DB.EPS32 * max(abs(float(parity["J0_f32"])), 1e-300))
    return {**parity, "roundings": roundings, "bar_roundings": bar, "within": roundings <= bar,
            "rule": "|J0_f64 - J0_f32| within thresholds.self_dot_bar.each_within_roundings binary32 roundings of "
                    "J0_f32; fields recorded, not judged"}


def parity_refusal(run) -> str | None:
    """Why the door's comparisons cannot be judged under --check-precision f64 (None when they can, or under f32)."""
    if getattr(run, "check_precision", "f32") != "f64":
        return None
    p = getattr(run, "f64_parity", None)
    if not p:
        return "the binary64 comparison forward's base was not compared with the window's binary32 base"
    if not p.get("within"):
        return (f"the binary64 comparison forward's base J0 {p['J0_f64']:.10g} is {p['roundings']:.3g} binary32 "
                f"roundings from the window's binary32 base {p['J0_f32']:.10g} (bar {p['bar_roundings']:g}): it is "
                "not the window's model, so no comparison against it judges the window's derivative")
    return None


def load_fd_bar() -> float:
    from .. import ad_doors as D
    return float(D.load_table()["thresholds"]["fd_tangent_err"])


def realised_change(run: Run, d: dict, g: dict):
    """<g, x(h) - x0> for the start the window really runs from at step h (x0 + h d rounded to the state's words):
    the gradient's first-order change along the step actually taken, for the ladder's per-size derivatives."""
    keys = [k for k in d if k in g and np.any(np.asarray(d[k]))]

    def change(h: float) -> float:
        x = run.start_of(d, h)
        return float(sum(np.sum(np.asarray(g[k], np.float64)
                                * (np.asarray(x[k], np.float64) - np.asarray(run.x0[k], np.float64))) for k in keys))
    return change


def ladder(run: Run, args, j_at, j0: float, slope: float, seed: dict, xN: dict, bar: float, top: float,
           realised=None) -> dict:
    """The door's centred ladder (woof.hex.ad.gfs_v17_verdict): sizes from --taylor, or from ``top`` down to the
    window state's noise floor; judged by the house Taylor test."""
    refusal = parity_refusal(run)
    if refusal:   # no forward is run against a comparison model that is not the window's
        print(f"woof hex {run.door}: gfs_v17 check: NOT JUDGEABLE: {refusal}", flush=True)
        return {"verdict": V.NOT_JUDGEABLE, "reason": refusal, "outcome": None, "rows": [], "derivative": slope,
                "bar": bar, "ladder": {"not_run": refusal}}
    # the comparison forwards run in the window state's own precision unless --check-precision f64 is given
    cprec = "f64" if run.check_precision == "f64" else run.precision
    floor = V.noise_floor(seed, xN, cprec)
    given = V.sizes_given(getattr(args, "taylor", None))
    if given:
        sizes, how = given, {"given": "--taylor", "noise_floor": floor}
    else:
        sizes, how = V.ladder_sizes(top, slope, floor)
    suffix = f" ({cprec} comparison state)" if run.check_precision == "f64" else f" ({run.precision} state)"
    print(f"woof hex {run.door}: gfs_v17 check: centred ladder of {len(sizes)} sizes, h {sizes[0]:g} to "
          f"{sizes[-1]:g} ({2 * len(sizes)} forward runs of the window); noise floor of the measure {floor:.3e}"
          f"{suffix}", flush=True)
    out = V.centred_ladder(j_at, j0, slope, sizes, floor, bar,
                           realised=realised,
                           proof=bool(getattr(args, "proof", False)))
    out["ladder"] = how
    return out


def zero_check(run: Run) -> dict:
    zero = {k: np.zeros_like(np.asarray(v, np.float64)) for k, v in run.x0.items()}
    tl = run.tangent(zero)
    ad = run.adjoint(zero)
    words = int(sum(np.count_nonzero(v) for v in tl.values()) + sum(np.count_nonzero(v) for v in ad.values()))
    return {"nonzero_words": words}


#: what a field file is renamed to when the door's own check of it failed
FAILED_MARK = V.MARK[V.FAIL]


def withhold(door: str, ok, paths: list) -> list[str]:
    """A derivative that did not pass its check is not left under the name a passing one has: each file of ``paths``
    is renamed NAME.FAILED-CHECK.ext (a FAIL, or ``ok`` False) or NAME.NOT-JUDGEABLE.ext (the check could not
    judge) and the door says so; with ``ok`` True, PASS or AGREES TO FIRST ORDER (whose stated agreement is in the
    door's line and its receipt) nothing moves. Returns the names the files have now.
    THE BREAKAGE THIS PREVENTS: sensitivity printed FAIL, returned 3 and left sensitivity.nc and its map where a
    script that never read the exit code would take them for a checked gradient."""
    verdict = ok if isinstance(ok, str) else (V.PASS if ok else V.FAIL)
    out = []
    for p in paths:
        p = Path(p)
        if verdict in V.OFFERED or not p.is_file():
            out.append(str(p))
            continue
        q = p.with_name(f"{p.stem}.{V.MARK[verdict]}{p.suffix}")
        p.replace(q)
        out.append(str(q))
        what = "FAILED" if verdict == V.FAIL else "could not judge it (NOT JUDGEABLE)"
        print(f"woof hex {door}: gfs_v17: the check {what}, so {p.name} is kept as {q.name}: it is not a checked "
              "derivative", flush=True)
    return out


def random_pair(x0: dict, xN: dict, seed: int) -> tuple[dict, dict]:
    """A random start direction and a random end weight over EVERY prognostic field of the window state (dry
    density, rho theta_m, both momenta, every scalar), for the transpose check: the direction 1e-3 of each field's
    root-mean-square a word, the weight one over that of the end field, so every field weighs alike on both sides.
    A field that is zero everywhere takes neither."""
    rng = np.random.default_rng(int(seed))
    d, w = {}, {}
    for key in sorted(x0):
        a0, aN = np.asarray(x0[key], np.float64), np.asarray(xN[key], np.float64)
        if a0.ndim == aN.ndim == 3:   # the scalars: each species by its own size
            s0 = np.sqrt(np.mean(a0 * a0, axis=(1, 2), keepdims=True))
            sN = np.sqrt(np.mean(aN * aN, axis=(1, 2), keepdims=True))
        else:
            s0, sN = np.sqrt(np.mean(a0 * a0)), np.sqrt(np.mean(aN * aN))
        d[key] = 1e-3 * s0 * rng.standard_normal(a0.shape)
        w[key] = np.where(sN > 0, 1.0 / np.where(sN > 0, sN, 1.0), 0.0) * rng.standard_normal(aN.shape)
    return d, w


#: the gap of the random pair may be this many times the size a random weight of its kind reads from the tangent's
#: own linearity residual (tangent of 3 d over 3 against tangent of d) and still be that rounding
RANDOM_PAIR_FLOORS = 3.0
#: the direction's multiple in the linearity residual: not a power of two, so every word rounds anew
LINEARITY_FACTOR = 3.0


def end_scales(xN: dict) -> dict:
    """One over the root-mean-square of each end field (each species of the scalars by its own), zero for a field
    that is zero everywhere: the sizes :func:`random_pair` gives its end weight."""
    out = {}
    for key in sorted(xN):
        a = np.asarray(xN[key], np.float64)
        s = np.sqrt(np.mean(a * a, axis=(1, 2), keepdims=True)) if a.ndim == 3 else np.sqrt(np.mean(a * a))
        out[key] = np.where(s > 0, 1.0 / np.where(s > 0, s, 1.0), 0.0)
    return out


def whole_state_transpose(run, d: dict, w: dict, xN: dict, bar: float, proof: bool = False,
                          by_field: bool = True, redraw: bool = False) -> dict:
    """The transpose over the whole window state for one random direction ``d`` and random weight ``w``.

    THE SQUARES PAIRS, the judge: y = M d is the tangent's own output, and for each end field the tangent reaches
    the weight is y on that field alone over the square of its end size (zero elsewhere). <M d, W M d> is then a sum
    of squares, with no cancellation, and it is read against <d, M* (W M d)> at the door's bar in single-precision
    roundings: one adjoint a field, so a fault in the way ONE field's weight is carried back is read whole, from one
    bar. This is the door's default (and always with --proof; --dot-fields, the word that asked for it, is kept for
    older command lines). ``by_field`` False (no door word gives it) reads ONE pair with every field at the same
    share, one adjoint, which reads a one-field fault only from five bars.

    THE BREAKAGE THE DEFAULT PREVENTS: with the single equal-share pair the door's default passed an adjoint off by
    one part in a million in one field of five (it read 1.7 roundings, bar 4), a fault the field's own pair reads
    at 8.4.

    THE RANDOM PAIR, read beside them: <M d, w> against <d, M* w> as before. Inside the bar it is exact. Over the
    bar (and without --proof) the tangent's own linearity is read on the same pair: the tangent of 3 d over 3 against
    the tangent of d, a difference that is rounding alone, as the root-mean-square a random weight of w's kind reads
    from it. A gap within RANDOM_PAIR_FLOORS of that floor is the tangent's rounding on this pair and is said so,
    never as an exact transpose; a gap beyond it fails. With --proof the random pair must be inside the bar.

    ``redraw`` (the door's --dot-redraw, with 8 or more directions): the random pair is ALSO read a second time with
    the direction AND the weight resized by woof.hex.dot_bar.REDRAW_FACTOR (one more adjoint; the tangent of the
    resized direction is the one the linearity residual reads). The pair is judged here exactly as without the word;
    the door hands the two readings of every direction to woof.hex.dot_bar.judge_redraw, the plan route's
    measured-rounding judge, as a DIAGNOSTIC beside that verdict: it can add a FAIL (a reading kept across sizes, a
    drift) and never clears a pair this rule fails. THE BREAKAGE THIS PREVENTS: a verdict taken from the redraw
    readings alone passes a transpose error that changes its reading between the two sizes (an error in a part that
    is not linear in the direction), which the linearity residual and the bar do not.

    THE BREAKAGE THIS PREVENTS: on the forecast's own window the random pair's terms sum, in absolute value, to
    several hundred times the dot. The binary32 tangent's rounding on such a pair (120 km, 2 Dec 2026: the tangent
    of 3 d over 3 differed from the tangent of d by 148 roundings of the dot, the adjoint's by 1.08) was larger than
    the 96 to 107 roundings the door read between the two sides, so the door called a transpose that holds a FAIL
    and could not have told it from one that does not."""
    from .. import dot_bar as DB
    scale = end_scales(xN)
    keys = [k for k in sorted(w) if k in d]
    y = {k: np.asarray(v, np.float64) for k, v in run.tangent(d).items() if k in w}
    reached = [k for k in keys if k in y and np.any(y[k])]      # a field the tangent does not reach holds no pair
    part = {k: float(np.sum((y[k] * scale[k]) ** 2)) for k in reached}
    zero = lambda k: np.zeros_like(y[k])

    def pair(wq, fields):
        lq = vdot(y, wq)
        rq = vdot(d, run.adjoint(wq))
        got = DB.roundings(lq, rq)
        return {"lhs": lq, "rhs": rq, "rel": abs(lq - rq) / max(abs(lq), abs(rq), 1e-300), "roundings": got,
                "fields": fields, "pass": got is not None and abs(got) <= bar * (1.0 + 1e-12),
                "one_field_fault_read_from": bar * DB.EPS32 * len(fields)}

    squares = {}
    if by_field or proof:
        for key in reached:
            squares[key] = pair({k: (y[k] * scale[k] * scale[k] if k == key else zero(k)) for k in y}, [key])
    elif reached:
        squares["every end field"] = pair({k: (y[k] * scale[k] * scale[k] / part[k] if k in part else zero(k))
                                           for k in y}, reached)
    g = run.adjoint(w)
    lhs, rhs = vdot(y, w), vdot(d, g)
    reading = DB.roundings(lhs, rhs)
    exact = reading is not None and abs(reading) <= bar * (1.0 + 1e-12)
    out = {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300), "roundings": reading,
           "exact": exact, "squares": squares, "squares_pass": bool(squares) and all(q["pass"] for q in squares.values()),
           "tangent_linearity": None, "redraw": None}
    consistent = False
    y3 = None
    if redraw and reading is not None:
        f = float(LINEARITY_FACTOR)      # one resized tangent serves the second reading and the linearity residual
        if f != float(DB.REDRAW_FACTOR):
            raise GfsV17DoorError("adjoint-test --suite gfs_v17: --dot-redraw: the redraw factor and the linearity "
                                  "factor differ; the second reading would need a tangent of its own")
        d3 = {k: f * np.asarray(v, np.float64) for k, v in d.items()}
        w3 = {k: f * np.asarray(v, np.float64) for k, v in w.items()}
        y3 = run.tangent(d3)
        y3w = {k: np.asarray(v, np.float64) for k, v in y3.items() if k in w}
        l3, r3 = vdot(y3w, w3), vdot(d3, run.adjoint(w3))
        out["redraw"] = {"factor": f, "lhs": l3, "rhs": r3, "rel": abs(l3 - r3) / max(abs(l3), abs(r3), 1e-300),
                         "roundings": DB.roundings(l3, r3)}
    if not exact and not proof and reading is not None:
        if y3 is None:
            y3 = run.tangent({k: LINEARITY_FACTOR * np.asarray(v, np.float64) for k, v in d.items()})
        floor = float(math.sqrt(sum(np.sum(((np.asarray(y3[k], np.float64) / LINEARITY_FACTOR - y[k]) * scale[k]) ** 2)
                                    for k in y)))
        size = max(abs(lhs), abs(rhs), 1e-300)
        ratio = abs(lhs - rhs) / floor if floor > 0.0 else math.inf
        consistent = ratio <= RANDOM_PAIR_FLOORS
        out["tangent_linearity"] = {"factor": LINEARITY_FACTOR, "floor": floor, "gap": lhs - rhs,
                                    "floor_roundings": floor / size / DB.EPS32, "gap_over_floor": ratio,
                                    "allowed": RANDOM_PAIR_FLOORS, "consistent": consistent}
    out["consistent_with_tangent_rounding"] = consistent
    # the second reading (redraw) changes nothing here: the pair is judged as without the word
    out["pass"] = out["squares_pass"] and (exact or consistent)
    return out


def region_weights(run: Run, args, door: str) -> tuple[np.ndarray, str, list[int]]:
    from .. import ad_doors as D
    at = D.resolve_at(getattr(args, "at", None), run.geometry)
    box, circle = getattr(args, "box", None), getattr(args, "circle", None)
    if door == "adjoint-test" and not box and not circle:
        la, lo = at.split(",")
        circle = f"{la},{lo},{1.25 * float(getattr(args, 'radius_km', None) or 1200.0)}"
    cells, where = D.select_cells(run.geometry, box, circle)
    w = np.zeros(run.cells)
    w[cells] = np.asarray(run.geometry["areaCell"], np.float64)[cells]
    levels = D.parse_levels(getattr(args, "levels", None), run.levels)
    return w, where, levels


def direction_bump(run: Run, args) -> tuple[dict, dict]:
    from .. import ad_doors as D
    at = D.resolve_at(getattr(args, "at", None), run.geometry)
    amp = float(getattr(args, "amplitude", None) or 1.0)
    rad = float(getattr(args, "radius_km", None) or 1200.0)
    width = float(getattr(args, "level_width", None) or 4.0)
    level = int(getattr(args, "level", None) or 32)
    level = min(level, run.levels)
    th = bump(run.geometry, run.levels, at, level, amp, rad, width)
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in run.x0.items()}
    d["rho_theta"] = np.asarray(run.x0["rho"], np.float64) * th
    return d, {"at": at, "level": level, "amplitude_K": amp, "radius_km": rad, "level_width": width,
               "field": "theta_m (rho held)"}


# ----------------------------------------------------------------------------------------------------- doors
STRICT_ENV = "GPUWM_NUMERICS"            # the engine's
HEX_STRICT_ENV = "WOOF_HEX_NUMERICS"    # hex's: its command line sets the engine's from it
REEXEC_ENV = "WOOF_HEX_GFS_V17_RESTARTED"


def strict_process(door: str) -> None:
    """The window's GFS physics twins are of the binary64 strict forward, which the engine builds only in a process
    started in strict mode (GPUWM_NUMERICS=strict before woof loads): the door starts itself again so, saying so.
    THE BREAKAGE THIS PREVENTS: a plain shell ran the window in fast mode and SAMF's strict build refused at the
    window's first step, after the dycore was built (a minute of card time for a refusal)."""
    if os.environ.get(STRICT_ENV) == "strict" and os.environ.get(HEX_STRICT_ENV) == "strict":
        return
    if os.environ.get(REEXEC_ENV):
        # hex's --numerics (or WOOF_HEX_NUMERICS) chose fast after the restart: refused, not restarted again
        raise GfsV17DoorError(f"{door} --suite gfs_v17: the window needs strict numerics and this command chose fast "
                              "(--numerics fast or WOOF_HEX_NUMERICS=fast); drop it. Nothing ran on a card")
    import sys
    print(f"woof hex {door}: gfs_v17: the window runs the GFS physics in strict (binary64) numerics; starting again "
          f"with {HEX_STRICT_ENV}=strict and {STRICT_ENV}=strict", flush=True)
    env = dict(os.environ, **{STRICT_ENV: "strict", HEX_STRICT_ENV: "strict", REEXEC_ENV: "1"})
    argv = list(getattr(sys, "orig_argv", None) or [sys.executable] + sys.argv)
    os.execve(sys.executable, [sys.executable] + argv[1:], env)


def refuse_uncovered(door: str) -> None:
    """Refuse, naming each piece, when the installed engine's gfs_v17 step lacks a twin or has one on a stale forward
    pin (the reason the row table gives). THE BREAKAGE THIS PREVENTS: the window ran a step with a piece missing
    from its derivative, or a twin of a forward that has since changed, and printed a gradient of another model."""
    from . import rows as R
    why = R.no_derivative_reason(SUITE)
    if why:
        raise GfsV17DoorError(f"{door} --suite gfs_v17: no derivative: {why}. Nothing ran on a card")


def run(door: str, args: argparse.Namespace) -> int:
    if door not in DOORS:
        raise GfsV17DoorError(f"{door}: no gfs_v17 window door")
    refuse_words(args, door)   # a wrong word is refused before the process restarts
    strict_process(door)
    refuse_uncovered(door)
    r = Run(args, door)
    r.build()
    return {"tangent": _tangent, "adjoint-test": _adjoint_test, "sensitivity": _sensitivity,
            "param-grad": _param_grad}[door](r, args)


def _jfun(name, w, levels, column=None):
    return lambda x: metric_value(x, name, w, levels, column)


def _levels_meta(name: str, levels: list[int]):
    return "the whole column" if name in COLUMN_METRICS else [k + 1 for k in levels]


def _adjoint_test(r: Run, args) -> int:
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "adjoint-test")
    d, dmeta = direction_bump(r, args)
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    seed = metric_seed(xN, metric, w, levels, r.column)
    tl = r.tangent(d)
    g = r.adjoint(seed)
    lhs, rhs = vdot(tl, seed), vdot(d, g)
    dot_rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-300)
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN)
    tay = ladder(r, args, lambda h: jf(r.nudged(d, h)), j0_cmp, rhs, seed, xN_cmp, b["taylor_best_err"], b["taylor_h"][0],
                 realised=realised_change(r, d, g))
    zero = zero_check(r)
    # the transpose over the whole window state (--dot-directions N random directions from --seed, one by default):
    # pairs with no cancellation, one end field at a time, at the bar; and the random pair, read against the
    # tangent's own linearity (whole_state_transpose). THE BREAKAGE THIS PREVENTS: the one pair above is a theta bump
    # against a box mean, which reaches one corner of the transpose; a part of the step missing from one side only
    # would not show in it.
    whole = []
    first = int(getattr(args, "seed", None) or 1)
    proof = bool(getattr(args, "proof", False))
    redraw = bool(getattr(args, "dot_redraw", False))
    read = lambda r_: "not finite" if r_ is None else f"{r_:+.2f}"
    dot = V.dot_verdict([(lhs, rhs)], b["table"])
    for n in range(int(getattr(args, "dot_directions", None) or 1)):
        d2, w2 = random_pair(r.x0, xN, first + n)
        x = {"seed": first + n, **whole_state_transpose(r, d2, w2, xN, dot["each_within_roundings"], proof,
                                                        by_field=True,
                                                        redraw=redraw)}
        whole.append(x)
        lin, two = x["tangent_linearity"], x["redraw"]
        print(f"woof hex adjoint-test: whole-state transpose, direction {first + n}: squares pair, roundings: "
              + ", ".join(f"{k} {read(q['roundings'])}" for k, q in x["squares"].items())
              + f"; random pair <M d, w> = {x['lhs']:.9e}, <d, M* w> = {x['rhs']:.9e}, relative difference "
              f"{x['rel']:.2e} ({read(x['roundings'])} roundings"
              + ("" if lin is None else f"; the tangent's own linearity residual on this pair reads "
                 f"{lin['floor_roundings']:.2f} roundings, the gap is {lin['gap_over_floor']:.2f} of it")
              + ("" if two is None else f"; read again with the direction and the weight resized by "
                 f"{two['factor']:g}: {read(two['roundings'])} roundings") + ")",
              flush=True)
    # --dot-redraw (opt-in, experimental): the random pairs, each read at two sizes, are ALSO read by the plan
    # route's measured-rounding judge (woof.hex.dot_bar.judge_redraw: each direction's mean within the bar of the
    # measured rounding, no one-signed drift, no reading kept across sizes), a diagnostic beside the door's own rule:
    # a judged FAIL fails the dot part, a PASS clears nothing. THE BREAKAGE THIS PREVENTS: the word as an override.
    # Judged on the two readings alone, a transpose error that changes its reading between the sizes reads as
    # rounding and passes; the door's own rule (inside the bar, or inside the tangent's linearity residual on that
    # pair, with the squares pairs at the bar) does not use the second reading and still fails it.
    rd = None
    if redraw:
        from .. import dot_bar as DB
        rd = DB.judge_redraw([x["roundings"] for x in whole],
                             [None if x["redraw"] is None else x["redraw"]["roundings"] for x in whole],
                             DB.bar_of(b["table"]))
        print("woof hex adjoint-test: whole-state transpose, the random pairs read at two sizes (--dot-redraw, "
              "experimental; a diagnostic beside the verdict, it clears nothing the door's own rule fails): "
              + (f"{rd['words']}: {'PASS' if rd['pass'] else 'FAIL'}" if rd.get("judged")
                 else f"not judged, not a pass: {rd['why']}"), flush=True)
    # the dot test in single-precision roundings of the dot, the bar of the hrrrv5 doors (woof.hex.dot_bar): the
    # bump against the measure, the squares pairs, and the random pairs (their drift over several directions is
    # judged only when every one is inside the bar: a reading that is the tangent's rounding carries no drift)
    # zero whole-state pairs are not a check (dot_verdict fails an empty list; the refusal of --dot-directions under 1
    # keeps it from running)
    dots = V.dot_verdict([(x["lhs"], x["rhs"]) for x in whole], b["table"])
    all_exact = bool(whole) and all(x["exact"] for x in whole)
    whole_ok = bool(whole) and all(x["pass"] for x in whole) and (dots["pass"] if all_exact else True)
    if rd is not None and rd.get("judged") and not rd["pass"]:   # the diagnostic can add a FAIL, never clear one
        whole_ok = False
    ok_zero = zero["nonzero_words"] <= b["zero_nonzero_words"]
    verdicts = {"dot": V.PASS if dot["pass"] and whole_ok else V.FAIL, "taylor": tay["verdict"],
                "zero": V.PASS if ok_zero else V.FAIL}
    verdict = V.overall(verdicts)
    worst = max((abs(x) for x in dots["readings"] if x is not None), default=0.0)
    sq = [q for x in whole for q in x["squares"].values()]
    worst_sq = max((abs(q["roundings"]) for q in sq if q["roundings"] is not None), default=0.0)
    sq_ok = bool(whole) and all(x["squares_pass"] for x in whole)
    floors = [x["tangent_linearity"] for x in whole if x["tangent_linearity"] is not None]
    if not whole:
        said = " (no random direction was read: zero comparisons are not a check)"
    elif all_exact:
        said = "" if dots["pass"] else " (drifting)"
    elif all(x["exact"] or x["consistent_with_tangent_rounding"] for x in whole):
        said = (f" (over the bar; at most {max(f['gap_over_floor'] for f in floors):.2f} of the binary32 tangent's own "
                f"linearity residual on that pair, which reads up to {max(f['floor_roundings'] for f in floors):.2f} "
                "roundings: the tangent's rounding, not resolved to the bar)")
    else:
        said = (" (over the bar: --proof holds the random pair to it)" if proof else
                " (over the bar and beyond the tangent's own linearity residual)")
    parts = [f"dot {read(dot['readings'][0])} roundings (bar {dot['each_within_roundings']:g}; relative "
             f"{dot_rel:.2e})",
             f"whole-state transpose over {len(whole)} random direction{'s' if len(whole) != 1 else ''}: squares "
             f"pair{'s' if len(sq) != 1 else ''} worst {worst_sq:.2f} roundings over {len(sq)}"
             + ("" if sq_ok else " (over the bar)")
             + f"; random pair worst {worst:.2f} roundings" + said
             + ("" if rd is None else
                (f"; --dot-redraw (diagnostic): {'PASS' if rd['pass'] else 'FAIL'} on this window's measured rounding, "
                 f"{rd['sigma']:.2f} roundings a reading" if rd.get("judged")
                 else f"; --dot-redraw (diagnostic): not judged: {rd['why']}")),
             f"gradient against the forward from x0 +/- h d: {tay['verdict']}: {tay['reason']}",
             f"zero direction: {zero['nonzero_words']} nonzero words"]
    V.print_rows("adjoint-test", tay)
    line = V.line("adjoint-test", verdict, parts)
    print(line, flush=True)
    r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": j0},
               "direction": dmeta, "check": {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "parts": verdicts,
               "line": line, "bars": _bars_doc(b), "dot": {"lhs": lhs, "rhs": rhs, "rel": dot_rel, **dot},
               "whole_state_transpose": {"directions": whole, **dots, "pass": whole_ok,
                                                           "squares_pass": sq_ok, "random_pairs_exact": all_exact,
                                                           "random_pair_floors": RANDOM_PAIR_FLOORS,
                                                           "redraw": rd}, "taylor": tay,
               "zero": {**zero, "pass": ok_zero}}, "exit": V.EXIT[verdict]})
    return V.EXIT[verdict]


def _tangent(r: Run, args) -> int:
    from .. import ad_doors as D
    b = bars()
    d, dmeta = direction_bump(r, args)
    xN = r.forward()
    tl = r.tangent(d)
    # the built-in check (the table's FD check): the tangent's prediction of a measure, <w, M d>, against the forward
    # run again from x0 + h d; the measure is the adjoint-test's (theta_m in a circle 1.25 bump radii round the bump)
    metric = "theta_m"
    w, where, levels = region_weights(r, args, "adjoint-test")
    jf = _jfun(metric, w, levels)
    seed = metric_seed(xN, metric, w, levels)
    slope = vdot(tl, seed)
    # no gradient here, so each size's derivative is the tangent's along the nominal step h d
    j0_cmp, xN_cmp = r.check_base(jf, jf(xN), xN)
    zero = {"run": False, "why": "adjoint-test runs the zero direction"}
    fields = _tangent_fields(xN, tl)
    # every field the door writes is checked itself, on the same forwards as the measure (tangent_field_probes), in
    # binary64; the file holds it rounded to binary32 (2**-24 of each word, far under any bar)
    probes = tangent_field_probes(_tangent_fields(xN, tl, np.float64), xN_cmp)
    seen = {name: {} for name, p in probes.items() if p.get("J")}

    def j_at(h):
        x = r.nudged(d, h)
        for name in seen:
            seen[name][h] = probes[name]["J"](x)
        return jf(x)
    fd_bar = float(load_fd_bar())
    tay = ladder(r, args, j_at, j0_cmp, slope, seed, xN_cmp, fd_bar, b["taylor_h"][0])
    checks = field_checks(r, args, tay, probes, seen, xN_cmp, fd_bar)
    fields_verdict, offered, _ = V.multipliers_overall({f: c for f, c in checks.items() if c.get("verdict")})
    verdict = V.overall({"taylor": tay["verdict"], "fields": fields_verdict})
    keep = {f: fields[f] for f in kept_fields(checks, offered, verdict)}
    out_of = {f: fields[f] for f in fields if f not in keep}
    if keep:
        D.write_mesh_fields(r.out / "tangent.nc", keep, {"suite": SUITE, "mesh": r.mesh["mesh"], "steps": r.steps},
                            coords=D.mesh_coordinates(r.geometry))
    unchecked = write_unchecked(r, "tangent", out_of, checks, {"suite": SUITE, "mesh": r.mesh["mesh"],
                                                               "steps": r.steps})
    V.print_rows("tangent", tay)
    line = V.line("tangent", verdict, [f"the tangent's prediction of {metric} ({where}) against the forward from "
                                       f"x0 +/- h d: {tay['reason']}", fields_said(checks)])
    print(line, flush=True)
    kept = withhold("tangent", verdict, [r.out / "tangent.nc"])
    r.receipt({"direction": dmeta, "outputs": {"tangent": kept[0] if keep else None, "fields": list(keep),
                                               "unchecked": unchecked},
               "check": {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "line": line,
                         "taylor": tay, "fields": checks, "zero": zero, "bars": _bars_doc(b)},
               "exit": V.EXIT[verdict]})
    return V.EXIT[verdict]


def kept_fields(checks: dict, offered: list, verdict: str) -> list:
    """The fields that go in the door's own file: when the door's verdict offers it, the fields whose own check
    offered them; when it does not (the file is then renamed NAME.FAILED-CHECK / NAME.NOT-JUDGEABLE by withhold),
    every field that was checked. A field not checked is never in it."""
    if verdict in V.OFFERED:
        return [f for f in checks if f in offered]
    return [f for f, c in checks.items() if c.get("verdict")]


def _tangent_fields(xN: dict, tl: dict, dtype=np.float32) -> dict:
    rho = np.asarray(xN["rho"], np.float64)
    dth = (np.asarray(tl["rho_theta"], np.float64) - theta_m(xN) * np.asarray(tl["rho"], np.float64)) / rho
    fields = {"theta_m_tl": (dth.astype(dtype), "K", "tangent of modified potential temperature at the window "
                             "end", "cell"),
              "qv_tl": (np.asarray(tl["scalars"][0], dtype), "kg kg-1", "tangent of water vapour at the window "
                        "end", "cell"),
              "rho_tl": (np.asarray(tl["rho"], dtype), "kg m-3", "tangent of dry density", "cell"),
              "rho_u_tl": (np.asarray(tl["rho_u"], dtype), "kg m-2 s-1", "tangent of edge-normal momentum",
                           "edge"),
              "rho_w_tl": (np.asarray(tl["rho_w"], dtype), "kg m-2 s-1", "tangent of vertical momentum",
                           "interface")}
    return fields


#: what each exported field is of the window state: (the state key, the scalar index or None, or "theta_m")
FIELD_OF = {"theta_m_tl": "theta_m", "qv_tl": ("scalars", 0), "rho_tl": ("rho", None), "rho_u_tl": ("rho_u", None),
            "rho_w_tl": ("rho_w", None), "dJ_dtheta_m": "theta_m", "dJ_dqv": ("scalars", 0),
            "dJ_drho": ("rho", None), "dJ_drho_u": ("rho_u", None), "dJ_drho_w": ("rho_w", None)}


def _part(x: dict, where) -> np.ndarray:
    if where == "theta_m":
        return theta_m(x)
    key, i = where
    a = np.asarray(x[key], np.float64)
    return a[i] if i is not None else a


def _seed_on(x: dict, where, s: np.ndarray) -> dict:
    """d<s, part(x)>/dx at x, in the state's keys (for the noise floor of that measure)."""
    if where == "theta_m":
        rho = np.asarray(x["rho"], np.float64)
        return {"rho_theta": s / rho, "rho": -s * np.asarray(x["rho_theta"], np.float64) / rho ** 2}
    key, i = where
    if i is None:
        return {key: s}
    full = np.zeros(np.asarray(x[key]).shape, np.float64)
    full[i] = s
    return {key: full}


def tangent_field_probes(fields: dict, xN: dict) -> dict:
    """For each field the tangent door writes, the measure that checks it: J_f(x) = <s, F_f(x)> over the window-end
    state, s = T / <T, T> with T the field in binary64 (the file holds it rounded to binary32), so the tangent predicts dJ_f = <s, T> = 1 along the
    door's direction and a field off by a fraction reads that fraction in its own ladder. A field that is zero
    everywhere has nothing to project on and is not checked.

    THE BREAKAGE THIS PREVENTS: the door checked one theta measure and wrote five fields under its verdict; a vapour
    tangent 3 per cent off was written to tangent.nc under --proof PASS."""
    out = {}
    for name, (arr, *_rest) in fields.items():
        where = FIELD_OF[name]
        t = np.asarray(arr, np.float64)
        norm = float(np.sum(t * t))
        if not norm or not math.isfinite(norm):
            out[name] = {"why": "the tangent is zero on this field (or not finite): nothing to check it along"}
            continue
        s = t / norm
        out[name] = {"J": (lambda x, s=s, where=where: float(np.sum(s * _part(x, where)))),
                     "slope": float(np.sum(s * t)), "seed": _seed_on(xN, where, s)}
    return out


def field_checks(r, args, main: dict, probes: dict, seen: dict, xN_cmp: dict, bar: float) -> dict:
    """Each exported field's own centred ladder, on the sizes and forwards of the door's ``main`` ladder (``seen``:
    each field's measure at every x0 +/- h d the main ladder ran), judged by the same verdict. A field with no probe,
    or whose ladder did not run, is not checked and says why."""
    sizes = [row["h"] for row in main.get("rows", [])]
    proof = bool(getattr(args, "proof", False))
    cprec = "f64" if r.check_precision == "f64" else r.precision
    out = {}
    for name, p in probes.items():
        if not p.get("J"):
            out[name] = {"verdict": None, "checked": False, "reason": p["why"]}
            continue
        if not sizes or any(h not in seen[name] or -h not in seen[name] for h in sizes):
            out[name] = {"verdict": V.NOT_JUDGEABLE, "checked": False,
                         "reason": f"its ladder did not run ({main.get('reason')})"}
            continue
        floor = V.noise_floor(p["seed"], xN_cmp, cprec)
        doc = V.centred_ladder(lambda h, m=seen[name]: m[h], p["J"](xN_cmp), p["slope"], sizes, floor, bar,
                               proof=proof)
        out[name] = {"verdict": doc["verdict"], "checked": True, "reason": doc["reason"], "ladder": doc}
        print(f"woof hex {r.door}: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}", flush=True)
    return out


def fields_said(checks: dict) -> str:
    return "each field written checked itself: " + ", ".join(
        f"{f} {c['verdict'] or 'NOT CHECKED'}" for f, c in checks.items())


def write_unchecked(r, door: str, fields: dict, checks: dict, attrs: dict) -> str | None:
    """The fields whose own check did not offer them are written apart, as NAME.UNCHECKED.nc, never under the
    door's verified name; the door names each and why."""
    from .. import ad_doors as D
    if not fields:
        return None
    path = r.out / f"{door}.UNCHECKED.nc"
    D.write_mesh_fields(path, fields, {**attrs, "checked": "no: these fields are not a checked derivative"},
                        coords=D.mesh_coordinates(r.geometry))
    for f in fields:
        c = checks.get(f) or {}
        print(f"woof hex {door}: gfs_v17: {f} is NOT a checked derivative ({c.get('verdict') or 'not checked'}: "
              f"{c.get('reason', 'not checked')}); written to {path.name}, not to {door}.nc", flush=True)
    return str(path)


def _sensitivity_fields(r: Run, x0: dict, g: dict) -> dict:
    rho = np.asarray(x0["rho"], np.float64)
    return {
        "dJ_dtheta_m": ((np.asarray(g["rho_theta"]) * rho).astype(np.float32), "J K-1",
                        "sensitivity to modified potential temperature at the start (rho held)", "cell"),
        "dJ_dqv": (np.asarray(g["scalars"][0], np.float32), "J (kg kg-1)-1",
                   "sensitivity to the water vapour mixing ratio at the start", "cell"),
        "dJ_drho": (np.asarray(g["rho"], np.float32), "J (kg m-3)-1", "sensitivity to dry density (rho_theta held)",
                    "cell"),
        "dJ_drho_u": (np.asarray(g["rho_u"], np.float32), "J (kg m-2 s-1)-1",
                      "sensitivity to edge-normal momentum at the start", "edge"),
        "dJ_drho_w": (np.asarray(g["rho_w"], np.float32), "J (kg m-2 s-1)-1",
                      "sensitivity to vertical momentum at the start", "interface"),
    }


def sensitivity_field_checks(r, args, fields: dict, g: dict, jf, j0_cmp: float, seed: dict, xN_cmp: dict,
                             b: dict) -> dict:
    """Every sensitivity field but dJ_dtheta_m: with --check-all, its own centred ladder along a direction that is
    the field itself (binary64; the file holds it rounded to binary32) on its own state variable, FIELD_STEP of that variable's root-mean-square
    at its peak at h = 1, judged as the theta field is; without it, not checked (and so written apart). A field that
    is zero everywhere has no direction and is not checked.

    THE BREAKAGE THIS PREVENTS: the door checked the theta part and wrote five fields under its verdict; a dJ/drho 3
    per cent off was written to sensitivity.nc under --proof PASS."""
    out = {}
    check_all = bool(getattr(args, "check_all", False))
    for name in fields:
        if name == "dJ_dtheta_m":
            continue
        if not check_all:
            out[name] = {"verdict": None, "checked": False,
                         "reason": "not checked (the door's check is along dJ_dtheta_m; --check-all checks each field "
                                   "along itself, one ladder of forwards a field)"}
            continue
        where = FIELD_OF[name]
        t = _part(g, where)      # the field in binary64; the file holds it rounded to binary32
        peak = float(np.max(np.abs(t))) if t.size else 0.0
        if not peak or not math.isfinite(peak):
            out[name] = {"verdict": None, "checked": False,
                         "reason": "the field is zero everywhere (or not finite): no direction to check it along"}
            continue
        size = float(np.sqrt(np.mean(_part(r.x0, where) ** 2))) or 1.0
        part = t / peak * (FIELD_STEP * size)
        d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
        d.update(_seed_on(r.x0, where, part))
        gf = _seed_on(r.x0, where, t)                  # the field alone, on its state variable
        slope = vdot(d, gf)
        print(f"woof hex sensitivity: gfs_v17 check of {name} itself (--check-all): along the field, "
              f"{FIELD_STEP * size:.3e} at its peak at h 1", flush=True)
        doc = ladder(r, args, lambda h, d=d: jf(r.nudged(d, h)), j0_cmp, slope, seed, xN_cmp, b["taylor_best_err"],
                     b["taylor_h"][0], realised=realised_change(r, d, gf))
        out[name] = {"verdict": doc["verdict"], "checked": True, "reason": doc["reason"], "ladder": doc,
                     "direction": f"the field itself, {FIELD_STEP:.4g} of the variable's rms at its peak"}
        print(f"woof hex sensitivity: gfs_v17 check of {name} itself: {doc['verdict']}: {doc['reason']}",
              flush=True)
    return out


def _sensitivity(r: Run, args) -> int:
    from .. import ad_doors as D
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "sensitivity")
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    seed = metric_seed(xN, metric, w, levels, r.column)
    g = r.adjoint(seed)
    fields = _sensitivity_fields(r, r.x0, g)
    maps = None
    if not getattr(args, "no_map", False):
        th = fields["dJ_dtheta_m"][0]
        lev = (int(args.map_level) - 1) if getattr(args, "map_level", None) else int(np.argmax(np.abs(th).sum(axis=1)))
        valid = (r.case["start_time"]).strftime("%Y-%m-%dT%H:%M:%S")
        try:
            maps = D.render_cell_map(r.out, r.geometry, th[lev], variable="dJ_dtheta_m",
                                     title=f"gfs_v17 dJ/dtheta_m, level {lev + 1} ({metric}, {where})",
                                     units="J K-1", valid=valid)
        except Exception as error:   # the fields are written; the map's failure is named in the receipt
            maps = {"error": f"{type(error).__name__}: {error}"}
    # the built-in check: the gradient against the forward run again from x0 + h d, d along the gradient's own
    # theta part (rho held), scaled to 1 K at its peak
    th0 = np.asarray(g["rho_theta"]) * np.asarray(r.x0["rho"], np.float64)
    peak = float(np.max(np.abs(th0))) or 1.0
    d = {k: np.zeros(np.asarray(v).shape, np.float64) for k, v in r.x0.items()}
    d["rho_theta"] = np.asarray(r.x0["rho"], np.float64) * (th0 / peak)
    slope = vdot(d, g)
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN)
    tay = ladder(r, args, lambda h: jf(r.nudged(d, h)), j0_cmp, slope, seed, xN_cmp, b["taylor_best_err"],
                 b["taylor_h"][0], realised=realised_change(r, d, g))
    # the theta ladder checks dJ_dtheta_m (the direction is that field itself); every other field written is checked
    # along its own direction with --check-all, else written apart as not checked (sensitivity_field_checks)
    checks = {"dJ_dtheta_m": {"verdict": tay["verdict"], "checked": True, "reason": tay["reason"],
                              "direction": "the field itself, 1 K at its peak (the door's check)"}}
    checks.update(sensitivity_field_checks(r, args, fields, g, jf, j0_cmp, seed, xN_cmp, b))
    fields_verdict, offered, _ = V.multipliers_overall({f: c for f, c in checks.items() if c.get("verdict")})
    verdict = V.overall({"taylor": tay["verdict"], "fields": fields_verdict})
    attrs = {"suite": SUITE, "mesh": r.mesh["mesh"], "metric": metric, "region": where, "steps": r.steps,
             "dt_s": r.dt}
    keep = {f: fields[f] for f in kept_fields(checks, offered, verdict)}
    if keep:
        D.write_mesh_fields(r.out / "sensitivity.nc", keep, attrs, coords=D.mesh_coordinates(r.geometry))
    unchecked = write_unchecked(r, "sensitivity", {f: fields[f] for f in fields if f not in keep}, checks, attrs)
    V.print_rows("sensitivity", tay, " K")
    line = V.line("sensitivity", verdict, [f"gradient against the forward from x0 +/- h d: {tay['reason']}",
                                           fields_said(checks)])
    print(line, flush=True)
    kept = withhold("sensitivity", verdict, [r.out / "sensitivity.nc"] + sorted(r.out.glob("map-*/**/*.png")))
    r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": j0},
               "outputs": {"sensitivity": kept[0] if keep else None, "fields": list(keep), "unchecked": unchecked,
                           "map": maps, "map_files": kept[1:]},
               "check": {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "line": line, "taylor": tay,
                         "fields": checks, "bars": _bars_doc(b),
                         "direction": "the gradient's own theta part, 1 K at its peak"},
               "exit": V.EXIT[verdict]})
    print(f"woof hex sensitivity: J = {j0:.6f} {METRICS[metric][1]} ({METRICS[metric][0]}, {where}); fields "
          f"{kept[0]}", flush=True)
    return V.EXIT[verdict]


def _param_grad(r: Run, args) -> int:
    """dJ/d(alpha_f) for one multiplier alpha_f on each tendency the physics hands the dynamics (alpha = 1 is the
    forecast): sum over steps of the adjoint of that tendency (the dynamics' reverse) times the tendency."""
    b = bars()
    metric = getattr(args, "metric", None) or "theta_m"
    w, where, levels = region_weights(r, args, "param-grad")
    xN = r.forward()
    jf = _jfun(metric, w, levels, r.column)
    j0 = jf(xN)
    grads = {f: 0.0 for f in PARAMS}
    win = r.window
    orig = win.physics_op.ad_step

    def ad_step(k, atend, a_pool, dt):
        for f in PARAMS:
            key = "d" + f
            if key in atend and f in win.ext_tables[k]:
                grads[f] += tendency_dot(atend[key], win.ext_tables[k][f])
        return orig(k, atend, a_pool, dt)

    seed = metric_seed(xN, metric, w, levels, r.column)
    win.physics_op.ad_step = ad_step
    try:
        r.adjoint(seed)
    finally:
        win.physics_op.ad_step = orig
    for f in PARAMS:
        print(f"woof hex param-grad: dJ/d(alpha_{f}) = {grads[f]: .6e} {METRICS[metric][1]}", flush=True)
    # the built-in check always runs. First each multiplier that carries a share of the gradient, alone (the largest
    # four), centred at three sizes (the table's 0.3, 0.1 and 0.03; with --proof at 0.03 alone, the rule before):
    # woof.hex.ad.gfs_v17_verdict.multiplier_verdict. THE BREAKAGE THIS PREVENTS: the check moved every multiplier
    # together, so a failure named nothing; and one size could not tell a forward whose own difference moves with
    # the size (the vapour multiplier over two steps: 0.946 at 0.1, 0.906 at 0.03, the gradient right outside 30
    # columns) from a gradient off by a fraction, and printed FAIL for both.
    proof = bool(getattr(args, "proof", False))
    bar = b["taylor_best_err"]
    hs = [b["taylor_h"][3]] if proof else [b["taylor_h"][1], b["taylor_h"][2], b["taylor_h"][3]]
    if r.check_precision == "f64":   # the binary64 comparison forward resolves steps under the binary32 state's
        hs = [1e-4] if proof else [1e-3, 1e-4, 1e-5]
    j0_cmp, xN_cmp = r.check_base(jf, j0, xN, cache_step0_phase1=True)
    refusal = parity_refusal(r)
    check_all = bool(getattr(args, "check_all", False))
    alone = {}
    for f in (parameters_to_check_alone(grads, most=len(PARAMS), share=0.0) if check_all
              else parameters_to_check_alone(grads)):
        if refusal:   # no forward against a comparison model that is not the window's
            alone[f] = {"predicted": grads[f], "pass": False, "verdict": V.NOT_JUDGEABLE, "reason": refusal,
                        "rows": []}
            continue
        rows = []
        for h in hs:
            jp = jf(_forward_scaled(r, 1.0 + h, only=f))
            jm = jf(_forward_scaled(r, 1.0 - h, only=f))
            ratio = (jp - jm) / (2.0 * h * grads[f])
            rows.append({"h": h, "dJ_plus": jp - j0_cmp, "dJ_minus": jm - j0_cmp,
                         "centred": (jp - jm) / (2.0 * h), "ratio": ratio})
            print(f"woof hex param-grad: check alpha_{f} alone at 1+/-{h:g}: dJ(+h)={jp - j0_cmp:.6e} "
                  f"dJ(-h)={jm - j0_cmp:.6e} predicted/h={grads[f]:.6e} centred ratio={ratio:.6f}", flush=True)
        doc = V.multiplier_verdict(rows, bar, proof=proof)
        alone[f] = {**rows[-1], "predicted": grads[f], "pass": doc["verdict"] in V.OFFERED, **doc}
        print(f"woof hex param-grad: alpha_{f} alone: {doc['verdict']}: {doc['reason']}", flush=True)
    alone_verdict, offered, withheld = V.multipliers_overall(alone)
    failing = [f for f in alone if alone[f]["verdict"] == V.FAIL]
    # a multiplier not checked alone is not offered: its share of the gradient is not checked by the together
    # ladder, where errors of two multipliers cancel. THE BREAKAGE THIS PREVENTS: the four largest were checked
    # alone and every other one was offered; qc 3 per cent too large and qr 3 per cent too small cancelled in the
    # together ladder and the door printed --proof PASS over both.
    unchecked = [f for f in PARAMS if f not in alone]
    why_unchecked = {f: ("not checked alone: its gradient is zero, so no ratio checks it" if not grads[f] else
                         "not checked alone: param-grad checks the four largest, at least 2 % of the largest, alone "
                         "(--check-all checks every multiplier with a gradient alone, one forward run a size)")
                     for f in unchecked}
    # then the offered multipliers moved together (alpha = 1 +/- h) on the centred ladder, from the table's third
    # size (0.1: a multiplier of 0 or 2 is another model, not a step along this one)
    moved = [f for f in PARAMS if f in offered]
    slope = sum(grads[f] for f in moved)
    if moved:
        together = ladder(r, args, lambda h: jf(_forward_scaled(r, 1.0 + h, only=moved if set(moved) != set(PARAMS)
                                                                else None)),
                          j0_cmp, slope, seed, xN_cmp, bar, b["taylor_h"][2])
    else:
        together = {"verdict": V.NOT_JUDGEABLE, "rows": [], "reason": "no multiplier was checked alone and offered: "
                    "zero comparisons are not a check"}
    verdicts = {"together": together["verdict"], "alone": alone_verdict}
    verdict = V.overall(verdicts)
    V.print_rows("param-grad", together)
    parts = [f"gradient against the forward run with the offered multipliers at 1 +/- h: {together['verdict']}: "
             f"{together['reason']}"]
    if alone:
        parts.append("alone: " + ", ".join(f"alpha_{f} {alone[f]['verdict']} (centred ratio "
                                           + ", ".join(f"{row['ratio']:.4f}" for row in alone[f]["rows"]) + ")"
                                           for f in alone))
    if withheld:
        parts.append("not offered: " + ", ".join(f"alpha_{f}" for f in withheld))
    if unchecked:
        parts.append("not checked alone, not offered: " + ", ".join(f"alpha_{f}" for f in unchecked))
    line = V.line("param-grad", verdict, parts)
    print(line, flush=True)
    for f in withheld:
        print(f"woof hex param-grad: gfs_v17: dJ/d(alpha_{f}) is NOT OFFERED: {alone[f]['reason']}", flush=True)
    for f in unchecked:
        print(f"woof hex param-grad: gfs_v17: dJ/d(alpha_{f}) is NOT OFFERED: {why_unchecked[f]}", flush=True)
    not_offered = [f for f in PARAMS if f not in offered]
    check = {"verdict": verdict, "pass": verdict == V.PASS, "offered": verdict in V.OFFERED, "parts": verdicts,
             "taylor": together, "alone": alone, "failing": failing, "not_offered": withheld,
             "not_checked_alone": unchecked, "moved_together": moved, "line": line, "bars": _bars_doc(b)}
    why = {**why_unchecked, **{f: alone[f]["reason"] for f in alone}}
    r.receipt({"metric": {"name": metric, "region": where, "levels": _levels_meta(metric, levels), "J": j0},
               "params": {"what": "one multiplier on each tendency the GFS v17 physics hands the dynamics; 1 is the "
                                  "forecast; offered only when checked alone",
                          "gradient": {f: grads[f] for f in PARAMS if f in offered},
                          "not_offered": {f: {"value": grads[f], "why": why[f]} for f in not_offered}},
               "check": check, "exit": V.EXIT[verdict]})
    return V.EXIT[verdict]


def parameters_to_check_alone(grads: dict, most: int = 4, share: float = 0.02) -> list[str]:
    """The multipliers param-grad checks one at a time: those whose gradient is at least ``share`` of the largest
    one's, largest first, at most ``most`` (each costs one forward run of the window)."""
    top = max((abs(g) for g in grads.values()), default=0.0)
    if top == 0.0:
        return []
    names = sorted((f for f in grads if grads[f] and abs(grads[f]) >= share * top), key=lambda f: -abs(grads[f]))
    return names[:most]


def scale_tendencies(tend: dict, alpha: float, only=None) -> dict:
    """The physics tendencies times ``alpha``: every one, or the tendency of ``only`` alone (a name of PARAMS, or
    several names)."""
    keys = None if only is None else {"d" + name for name in ([only] if isinstance(only, str) else only)}
    return {key: (v * alpha if keys is None or key in keys else v) for key, v in tend.items()}


def _forward_scaled(r: Run, alpha: float, only=None) -> dict:
    """The window's forward with every physics tendency times ``alpha`` (or the tendencies named by ``only``)."""
    if r.check_precision == "f64":
        end = r.f64_shadow().forward_from(
            r.window.x0,
            r.steps,
            tendency_transform=lambda tend: scale_tendencies(tend, alpha, only),
            cache_step0_phase1=True,
        )
        return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    op = r.physics
    orig = op.forward_step

    def scaled(k, atm, scal, dt):
        return scale_tendencies(orig(k, atm, scal, dt), alpha, only)

    op.forward_step = scaled
    try:
        end = r.window.forward_from(r.window.x0, r.steps)
    finally:
        op.forward_step = orig
    return {k: end[k] for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
