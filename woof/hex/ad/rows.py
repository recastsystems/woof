# SPDX-License-Identifier: Apache-2.0
"""Operator rows on demand: any mesh, any card class.

The door table (``data/ad-doors.v1.json``) ships the rows that were proven, as a seed. A door asked for another mesh
(``--mesh NAME|PATH``) or run on another card class makes the row it needs and keeps it in the row cache, so the
table is a cache, not a whitelist. A row has two parts that are made separately and cached separately:

* the mesh part, per suite and mesh: the mesh files (grid, GSL-drag orography), cells, edges and levels read from the
  files, the timestep from hex's own rule (6 s per km of ``nominalMinDc``, dividing the radiation interval), the window
  memory need from the suite's measured cost per cell, and the derivative kernel set re-pinned to the mesh's derived
  topology tables (made from the recorded plan by the kernel-set re-pin step);
* the card part, per image set and ``sm_XY``: the physics derivative images (L2 scheme bundle, parameter bundle, TEMPO
  images) for the card present, built from their recipes by the image builder and assembled beside the shipped
  bundle (same rows, same tiles, images for this card).

    WOOF_HEX_AD_ROWS            the row cache (default ``<hex cache>/ad/rows``)
    WOOF_HEX_AD_MESH_PATH       colon list of directories holding ``<mesh>/<mesh>.grid.nc`` or ``<mesh>.grid.nc``
    WOOF_HEX_AD_IMAGE_BUILDER   command building one image set for one arch; ``{arch}``, ``{out}`` and
                                 ``{build_set}`` are filled in
    WOOF_HEX_AD_KSET_REPIN      command re-pinning a kernel set to a plan's mesh; ``{kset}``, ``{plan}``, ``{out}``

A step that cannot be made (no image builder for this card, no re-pin for this mesh) is a named refusal; nothing
falls back to the CPU or to another mesh's tables.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path

ROWS_ENV = "WOOF_HEX_AD_ROWS"
MESH_PATH_ENV = "WOOF_HEX_AD_MESH_PATH"
IMAGE_BUILDER_ENV = "WOOF_HEX_AD_IMAGE_BUILDER"
KSET_REPIN_ENV = "WOOF_HEX_AD_KSET_REPIN"

#: Suites a forecast can run that have no tangent-linear or adjoint, each with the reason the door prints. THE BREAKAGE
#: THIS PREVENTS: the doors refused these as "the table makes rows for hrrrv5, ...", which names no reason, and a row
#: made by hand for one of them would replay a derivative of another forward. gfs_v17 (opt-in, 1 Dec 2026) adds schemes
#: that may lack a derivative (the engine's coverage names each slot); the ArWen-route column suites run the engine's TEMPO
#: (one call a step; its semi-Lagrangian sedimentation and inner step are opt-in words of the engine):
#: the taped TEMPO image here differentiates hex's MPAS-route TEMPO (hrrrv5), a different source, and no image
#: differentiates the engine's. A suite leaves this table when its derivative rows are added to data/ad-doors.v1.json.
NO_DERIVATIVE_SUITES = {
    "gfs_v17": ("the installed woof has no GFS v17 derivative package (woof.ad.gfs_v17), or it cannot be imported "
                "here (it needs CuPy and a card); gfs_v17's derivative doors run its coupled step's window "
                "(--suite gfs_v17 --mesh MESH --init INIT) with woof 3.0.8 or newer"),
}
#: The reason for every ArWen-route column suite (woof.hex.physics_suites.suite_names()).
#: THE BREAKAGE ITS WORDING PREVENTS (0.7.0 candidate, 1 Dec 2026): it said the engine's TEMPO is "sub-cycled inside a
#: step longer than 150 s by default". gpuwm 3.0.8 does not: the default step is capped at 150 s with one TEMPO call,
#: an explicit longer step is refused by name, and the engine's inner step and semi-Lagrangian sedimentation are
#: opt-in (tests/test_tempo_substep_door.py holds the sentence to the door).
COLUMN_SUITE_REASON = ("a WOOF-ArWen-route column suite, whose whole step has no tangent-linear or adjoint: its TEMPO is "
                       "the engine's (one explicit call a step to 150 s, its semi-Lagrangian sedimentation above), "
                       "and no derivative image is of that TEMPO (the taped TEMPO here "
                       "is hex's MPAS-route TEMPO of hrrrv5); SA-TKE-EDMF's kernels alone are checked by "
                       "--ad-backend livetape on tempo_edmf")


def gfs_v17_coverage() -> dict | None:
    """The engine's account of the gfs_v17 step's twins (woof.ad.gfs_v17.coverage), or None when the installed engine
    has no gfs_v17 derivative package."""
    try:
        from woof.ad.gfs_v17 import step as _gfs_ad
        return _gfs_ad.coverage()
    except ImportError:   # an engine without the package, or without the card's libraries: the static reason stands
        return None


def _gfs_v17_reason() -> str | None:
    """THE BREAKAGE THIS PREVENTS: the refusal must say exactly how far the gfs_v17 twins go, so a twin that lands
    is seen at the door the same day and nothing missing is passed over: the slots with a twin, and every slot with
    none, naming each scheme and what is missing (the engine's coverage); when none is missing and the dynamics coupling
    exists, returns None so the gfs_v17 refusal lifts."""
    cov = gfs_v17_coverage()
    if cov is None:
        return NO_DERIVATIVE_SUITES["gfs_v17"]
    if not cov["missing"]:
        return None
    from woof.ad.gfs_v17.step import refusal_text
    total = len(cov["have"]) + len(cov["missing"])
    return (f"GFS v17 physics has no whole-step tangent-linear or adjoint yet: the engine's twins cover "
            f"{len(cov['have'])} of {total} pieces of the step ({', '.join(cov['have']) or 'none'}); no derivative "
            f"yet for: {refusal_text(cov)} (NSST is sfc_nst_pre/sfc_nst/sfc_nst_post). The existing twins' gates "
            "run on real columns: woof adjoint-test --suite gfs_v17 --columns POOL")


def no_derivative_reason(suite_name: str) -> str | None:
    """Why ``suite_name`` has no derivative rows, or None when this table does not know the suite."""
    if suite_name == "gfs_v17":
        return _gfs_v17_reason()
    if suite_name in NO_DERIVATIVE_SUITES:
        return NO_DERIVATIVE_SUITES[suite_name]
    try:
        from ..physics_suites import mpas_suite_names, suite_names
        columns, mpas = suite_names(), mpas_suite_names()
    except Exception:   # the suite table is not readable here: the plain refusal below still names the suite
        return None
    if suite_name in columns:
        return COLUMN_SUITE_REASON
    if suite_name in mpas:
        return (f"MPAS-A suite {suite_name} has no derivative rows: only NOAA's hrrrv5 deck (--suite hrrrv5) is "
                "differentiated")
    return None
ROW_SCHEMA = "gpuwm-hex.ad-row/v1"
IMAGES_SCHEMA = "gpuwm-hex.ad-row-images/v1"


class AdRowError(RuntimeError):
    """A row for this mesh or card cannot be made, with the reason named."""


# ------------------------------------------------------------------------------------------------------ cache
def rows_cache() -> Path:
    declared = os.environ.get(ROWS_ENV)
    if declared:
        return Path(declared).expanduser().absolute()
    from .. import assets as _assets
    return _assets.cache_root() / "ad" / "rows"


def arch_of(compute_capability: str) -> str:
    """'8.9' -> 'sm_89', '12.0' -> 'sm_120'."""
    major, _, minor = str(compute_capability).strip().partition(".")
    if not major.isdigit() or not (minor or "0").isdigit():
        raise AdRowError(f"compute capability {compute_capability!r} is not MAJOR.MINOR")
    return f"sm_{int(major)}{int(minor or 0)}"


#: NVIDIA card families by compute architecture, for refusals in plain words (the family and its compute capability,
#: never a product name).
#: THE BREAKAGE THIS PREVENTS: on a compute capability 9.0 card the README's command said only "its derivative images
#: are built for sm_120 and the row names no image recipe for sm_90": compiler words that name neither the cards that
#: run the row nor what to do (two 0.6.0 builds).
CARD_FAMILIES = {
    "sm_70": "Volta",
    "sm_72": "Volta (embedded)",
    "sm_75": "Turing",
    "sm_80": "Ampere",
    "sm_86": "Ampere",
    "sm_87": "Ampere (embedded)",
    "sm_89": "Ada Lovelace",
    "sm_90": "Hopper",
    "sm_100": "Blackwell data-centre",
    "sm_103": "Blackwell Ultra data-centre",
    "sm_110": "Blackwell (embedded)",
    "sm_120": "Blackwell",
    "sm_121": "Blackwell",
}

#: The card memory classes of a family the rows were measured on: memory in GB and the MiB the driver reports for the
#: whole card, to name one that holds a row. THE BREAKAGE THIS PREVENTS: a card was offered when its GB x 1000 covered
#: the need, so a row that needs 96,600 MiB (the 3 km default route's measured peak) named no card at all, though a
#: 96 GB card has 97,887 MiB.
MEASURED_CARDS = {"sm_120": ((32, 32607), (96, 97887))}


def _arch_parts(arch: str) -> tuple[int, int, str] | None:
    """'sm_120' -> (12, 0, ''), 'sm_90a' -> (9, 0, 'a'), '8.6' -> (8, 6, ''); None when it is neither form."""
    text = str(arch).strip()
    if "." in text and not text.startswith("sm_"):
        major, _, minor = text.partition(".")
        return (int(major), int(minor or 0), "") if major.isdigit() and (minor or "0").isdigit() else None
    body = text.removeprefix("sm_")
    suffix = body[-1] if body and body[-1] in "af" else ""
    digits = body[:-1] if suffix else body
    if len(digits) < 2 or not digits.isdigit():
        return None
    return int(digits[:-1]), int(digits[-1]), suffix


def cubin_loads(image_arch: str, card_arch: str) -> bool:
    """Whether a cubin built for ``image_arch`` loads on a card of ``card_arch`` (either 'sm_XY' or 'X.Y').

    CUDA runs a plain cubin built for X.y on any X.z card with z >= y; an 'a' or 'f' image (architecture-specific
    features) only on its own architecture. Until 0.7.3 the doors compared the strings, so cards where the image loads
    (a 12.1 GB10 for sm_120 images; an 8.9 or 8.6 card for sm_86 or sm_80 images) were refused."""
    image, card = _arch_parts(image_arch), _arch_parts(card_arch)
    if image is None or card is None:
        return str(image_arch) == str(card_arch)
    if image[2]:
        return image[:2] == card[:2] and not card[2] or image == card
    return image[0] == card[0] and card[1] >= image[1]


def capability_of(arch: str) -> str:
    """'sm_120' -> '12.0', 'sm_90' -> '9.0'."""
    digits = str(arch).removeprefix("sm_").rstrip("af")
    return f"{int(digits[:-1])}.{digits[-1]}" if len(digits) > 1 and digits.isdigit() else str(arch)


def family_words(arch: str) -> str:
    """'sm_90' -> 'a Hopper card (compute capability 9.0)'."""
    family = CARD_FAMILIES.get(arch)
    if family is None:
        return f"a card of compute capability {capability_of(arch)}"
    return f"a{'n' if family[0] in 'AEIOU' else ''} {family} card (compute capability {capability_of(arch)})"


def runs_on_words(name: str, shipped: list[str], need_mib: int | None, arch: str, card: str | None = None) -> str:
    """The plain words of a card the row has no images for: which cards run it, which this one is, what to do."""
    families = [f"{CARD_FAMILIES[a]} cards of compute capability {capability_of(a)}"
                if a in CARD_FAMILIES else f"cards of compute capability {capability_of(a)}" for a in shipped]
    this = f"card {card}" if card is not None else "this card"
    need = f" with at least {int(need_mib):,} MiB free" if need_mib else ""
    fits = [f"a {gb} GB card" for a in shipped for gb, mib in MEASURED_CARDS.get(a, ())
            if not need_mib or mib >= int(need_mib)]
    example = f", for example {' or '.join(fits)}" if fits else ""
    return (f"row {name} runs on NVIDIA {' or '.join(families)} only, and {this} is {family_words(arch)}. To run it, "
            f"use a compute capability {' or '.join(capability_of(a) for a in shipped)} card{need}{example}")


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def cached_rows() -> dict[str, dict]:
    """Every row the cache holds (row name -> row), for the door's --row lookup."""
    out: dict[str, dict] = {}
    root = rows_cache()
    if not root.is_dir():
        return out
    for path in sorted(root.glob("*/row.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if doc.get("schema") == ROW_SCHEMA and isinstance(doc.get("row"), dict):
            out[doc["name"]] = doc["row"]
    return out


# ------------------------------------------------------------------------------------------------------- mesh
_GRID_SUFFIXES = (".grid.nc", ".static.nc", ".init.nc")


def _mesh_name(path: Path) -> str:
    name = path.name
    for suffix in _GRID_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def mesh_search_dirs() -> list[Path]:
    dirs = [Path(p).expanduser() for p in os.environ.get(MESH_PATH_ENV, "").split(os.pathsep) if p]
    try:
        from ..global_door import cache_root as global_cache
        dirs.append(global_cache() / "meshes")
    except Exception:   # noqa: BLE001 - the global door is optional here
        pass
    return dirs


def find_mesh(spec: str, grid: Path | None = None, oro: Path | None = None) -> dict:
    """``--mesh`` (a mesh name, a grid file or a directory holding one) -> {mesh, grid, oro}."""
    path = Path(spec).expanduser()
    if grid is not None:
        grid = Path(grid).expanduser()
    elif path.is_file():
        grid = path
    elif path.is_dir():
        found = sorted(path.glob("*.grid.nc"))
        if len(found) != 1:
            raise AdRowError(f"--mesh {spec}: the directory holds {len(found)} *.grid.nc files; name one")
        grid = found[0]
    else:
        tried = []
        for root in mesh_search_dirs():
            for cand in (root / spec / f"{spec}.grid.nc", root / f"{spec}.grid.nc"):
                tried.append(str(cand))
                if cand.is_file():
                    grid = cand
                    break
            if grid is not None:
                break
        if grid is None:
            raise AdRowError(f"--mesh {spec}: no grid file found (looked in {', '.join(tried) or 'no directory'}); "
                             f"pass --mesh PATH/{spec}.grid.nc, or set {MESH_PATH_ENV}")
    if not grid.is_file():
        raise AdRowError(f"mesh grid {grid} is not a file")
    name = _mesh_name(grid) if (path.is_file() or path.is_dir() or not spec) else spec
    if oro is None:
        cand = grid.parent / f"{name}.ugwp_oro_data.nc"
        oro = cand if cand.is_file() else None
    return {"mesh": name, "grid": grid.absolute(), "oro": Path(oro).absolute() if oro else None}


EARTH_RADIUS_M = 6371229.0   # MPAS's sphere radius; pristine NCAR grid files are on the unit sphere


def _dims(ds) -> dict[str, int]:
    out = {}
    for k, v in ds.dimensions.items():
        size = v if isinstance(v, int) else getattr(v, "size", None)
        out[k] = int(size if size is not None else len(v))
    return out


def _attrs(ds) -> dict:
    try:
        return {k: ds.getncattr(k) for k in ds.ncattrs()}
    except Exception:   # noqa: BLE001 - attributes are optional here
        return {}


def _nominal_dc(ds) -> float | None:
    """nominalMinDc when the file names it, else the smallest dcEdge, scaled from a unit sphere to the Earth."""
    attrs = _attrs(ds)
    if attrs.get("nominalMinDc") is not None:
        return float(attrs["nominalMinDc"])
    if "dcEdge" not in ds.variables:
        return None
    import numpy as np
    dc = float(np.min(np.asarray(ds.variables["dcEdge"][:], np.float64)))
    radius = float(attrs.get("sphere_radius", EARTH_RADIUS_M if dc > 10.0 else 1.0))
    return dc * EARTH_RADIUS_M / radius


def mesh_facts(grid: Path, init: Path | None = None) -> dict:
    """cells, edges, levels and the nominal spacing of a mesh, read from its files (the init's levels win)."""
    from woof.netcdf_bridge import open_dataset
    facts: dict = {}
    with open_dataset(grid) as ds:
        dims = _dims(ds)
        facts["cells"], facts["edges"], facts["levels"] = dims.get("nCells"), dims.get("nEdges"), dims.get("nVertLevels")
        facts["nominal_dc_m"] = _nominal_dc(ds)
        # a limited-area mesh marks its boundary zone in bdyMaskCell (1..7); a global mesh has none or all zeros
        if "bdyMaskCell" in ds.variables:
            import numpy as np
            facts["limited_area"] = bool(np.any(np.asarray(ds.variables["bdyMaskCell"][:]) > 0))
    if init is not None:
        with open_dataset(init) as ds:
            dims = _dims(ds)
            if dims.get("nCells") not in (None, facts["cells"]):
                raise AdRowError(f"init {init} has {dims['nCells']} cells; mesh {grid} has {facts['cells']}")
            facts["levels"] = dims.get("nVertLevels", facts["levels"])
            if _attrs(ds).get("nominalMinDc") is not None:
                facts["nominal_dc_m"] = float(_attrs(ds)["nominalMinDc"])
    if not facts.get("cells") or not facts.get("edges"):
        raise AdRowError(f"{grid} names no nCells/nEdges dimension; it is not an MPAS mesh file")
    return facts


def default_dt(nominal_dc_m: float | None, radiation_s: float) -> float:
    if not nominal_dc_m:
        raise AdRowError("the mesh names no nominalMinDc or dcEdge; pass --dt")
    from ..mpas_defaults import default_dt_seconds
    # The window starts on a radiation call, so its step divides that interval too.
    return float(default_dt_seconds(nominal_dc_m, radiation_seconds=radiation_s, whole_radiation=True)["dt_seconds"])


def need_mib(suite: dict, cells: int, levels: int) -> int:
    """Window memory need from the suite's measured cost: fixed arenas plus a per-column-level cost, and the rule's
    stated margin (a factor on the per-column-level part, and margin_mib added on top)."""
    mem = suite if "fixed_mib" in suite else suite["memory"]   # a memory rule, or a suite that carries one
    per = float(mem["mib_per_column_level"]) * cells * max(levels, 1)
    return int(round(float(mem["fixed_mib"]) + per * float(mem.get("margin", 1.0)) + float(mem.get("margin_mib", 0))))


def window_class(suite: dict, cells: int, kind: str = "global", card_mib: int | None = None,
                 levels: int = 59) -> dict | None:
    """The suite's window class for a mesh of this size and kind: the sizes, environment and images of one measured
    recipe (table data). Classes are matched by kind first ("global", or "limited-area": a different kernel set and
    deck, never chosen by size alone), then by size. With ``card_mib`` (the whole memory of the card the window will
    run on) a class whose memory need is above that card is passed over for the next class of the same kind that
    holds the mesh and fits the card (a class with card words sizes itself to the card it is admitted on); with none
    that fits, the first class that holds the mesh is the answer and the card admission refuses it by its need.
    THE BREAKAGE THIS PREVENTS: the 135,318-cell Warn-on-Forecast-sized 3 km box and every limited-area mesh on a
    card smaller than 93,000 MiB were refused, though the runner's out-of-core budget runs them (2026-11-13).
    A mesh above the largest class of its kind takes that class, with one line (0.7.3)."""
    every = suite.get("window_classes")
    if not every:
        return None
    classes = [c for c in every if c.get("mesh_kind", "global") == kind]
    if not classes:
        raise AdRowError(f"a {kind} mesh has no window class in this suite: "
                         + suite.get("window_class_missing_limited_area", "no such window recipe is in the table"))
    holds = [c for c in classes if cells <= int(c["max_cells"])]
    if holds:
        if card_mib is not None:
            for entry in holds:
                if entry.get("memory") is None or need_mib(entry["memory"], cells, levels) <= int(card_mib):
                    return entry
        return holds[0]
    # 0.7.3: a mesh above the largest class of its kind takes that class, with one line; the card admission prices its
    # memory.  Until 0.7.3 it was refused with the table's reason ("measured only on", "not published yet").
    largest = max(classes, key=lambda c: int(c["max_cells"]))
    above = suite.get("window_class_above")
    if kind != "global":
        above = suite.get(f"window_class_above_{kind.replace('-', '_')}", above)
    print(f"woof hex: a mesh of {cells:,} cells is above this suite's largest measured {kind} window class "
          f"({int(largest['max_cells']):,} cells, {largest.get('from_recipe', 'unnamed')}); it takes that class"
          + (f" (the table says: {above})" if above else ""), flush=True)
    return largest


def _same_class(suite: dict, cached: dict, card_mib: int | None) -> bool:
    """Whether a cached row was made for the class this mesh takes on this card (a card of another size can take
    another class of the same kind; the cached row then answers with the other class's words)."""
    was = (cached.get("generated") or {}).get("window_class")
    if not was or not cached.get("cells"):
        return True
    try:
        now = window_class(suite, int(cached["cells"]), was.get("mesh_kind", "global"), card_mib,
                           int(cached.get("levels") or 59))
    except AdRowError:
        return False
    return (now is not None and now.get("from_recipe") == was.get("from_recipe")
            and int(now["max_cells"]) == int(was["max_cells"]))


def _word(spec: dict, value: float) -> str:
    return str(max(int(spec.get("min", 1)), int(value)))


def fill_mesh_words(argv: list[str], card_words: dict, cells: int, levels: int) -> list[str]:
    """A class's words that follow the mesh (``"from": "mesh"``), filled when the row is made: bytes per column level
    x cells x levels, in units, plus ``add`` (rounded up), never below ``min``."""
    import math
    fill = {token: _word(spec, math.ceil(float(spec["bytes_per_column_level"]) * cells * max(levels, 1)
                                         / float(spec["unit_bytes"])) + int(spec.get("add", 0)))
            for token, spec in card_words.items() if spec.get("from") == "mesh"}
    return [fill.get(a, a) for a in argv]


def _units(spec: dict, count: int) -> str:
    unit = int(float(spec["unit_mib"]))
    return f"{count} GiB" if unit == 1024 else f"{count} x {unit:,} MiB"


def fill_card_words(argv: list[str], card_words: dict, card_free_mib: int | None,
                    host_available_mib: int | None, *, card: str | None = None,
                    label: str | None = None) -> tuple[list[str], dict]:
    """A class's words that follow the card it is admitted on (``"from": "card_free_mib"``: the free card memory
    less ``less_mib``) and the host (``"from": "host_available_mib"``: ``fraction`` of the available host memory),
    filled at each admission, in units. Returns the words and what each was filled with. A card or host that gives
    less than the word's ``min`` is refused: the word is never rounded up to a budget the card or host does not have.
    THE BREAKAGE THIS PREVENTS: a row with too small a memory need (--need-mib, or a cached row edited by hand) was
    admitted on a card with 4,000 MiB free and handed the runner --vram-budget-gb 8 (door-row check, 2026-11-13)."""
    import math
    who = f"class {label}" if label else "this row's window class"
    filled: dict = {}
    for token, spec in card_words.items():
        source = spec.get("from")
        least = int(spec.get("min", 1))
        if source == "card_free_mib" and card_free_mib is not None:
            value = (int(card_free_mib) - int(spec.get("less_mib", 0))) / float(spec["unit_mib"])
            if value < least:
                need = least * int(float(spec["unit_mib"])) + int(spec.get("less_mib", 0))
                raise AdRowError(f"card {card if card is not None else '(the admitted card)'} has "
                                 f"{int(card_free_mib):,} MiB free; {who} needs at least {need:,} MiB free for its "
                                 f"smallest card budget ({_units(spec, least)}, word {token}, plus "
                                 f"{int(spec.get('less_mib', 0)):,} MiB the budget does not count); nothing was run")
            filled[token] = str(int(value))
        elif source == "host_available_mib" and host_available_mib is not None:
            fraction = float(spec.get("fraction", 1.0))
            value = int(host_available_mib) * fraction / float(spec["unit_mib"])
            if value < least:
                need = math.ceil(least * float(spec["unit_mib"]) / fraction)
                raise AdRowError(f"this host has {int(host_available_mib):,} MiB available; {who} needs at least "
                                 f"{need:,} MiB available for its smallest host budget ({_units(spec, least)}, word "
                                 f"{token}, {fraction:g} of what is available); nothing was run")
            filled[token] = str(int(value))
        elif source in ("card_free_mib", "host_available_mib"):
            raise AdRowError(f"the window's word {token} follows {source}, which this machine does not report")
    return [filled.get(a, a) for a in argv], filled


def class_floor_mib(table: dict, row: dict) -> int | None:
    """The free card memory the table's class needs for a row made on demand (its ``generated`` suite and window
    class, looked up in the table, not in the row), or None for a shipped row or one whose class the table no longer
    holds. A row's own ``need_free_mib`` is a copy of this when the row is made."""
    made = row.get("generated") or {}
    if not isinstance(made, dict):   # a hand-made row with "generated": true names no class
        return None
    suite = (table.get("suites") or {}).get(made.get("suite") or "")
    if not suite or not row.get("cells"):
        return None
    was = made.get("window_class")
    memory = suite.get("memory")
    if was:
        hit = [c for c in suite.get("window_classes") or [] if c.get("from_recipe") == was.get("from_recipe")
               and int(c.get("max_cells") or -1) == int(was.get("max_cells") or -2)]
        if not hit:
            return None
        memory = hit[0].get("memory") or memory
    if not memory:
        return None
    cells = int((row.get("record_ranks") or {}).get("cells_per_rank") or row["cells"])   # one rank's card
    return need_mib(memory, cells, int(row.get("levels") or 59))


def with_class_floor(table: dict, row: dict) -> dict:
    """The row with ``need_free_mib`` the larger of its own value and its class's floor (``class_floor_mib``), so a
    row loaded from the cache never asks less of the card than its class does. THE BREAKAGE THIS PREVENTS: a cached
    w900 row edited to need_free_mib 1000 was admitted on a card with 4,000 MiB free (door-row check, 2026-11-13)."""
    floor = class_floor_mib(table, row)
    if floor is None or int(row.get("need_free_mib") or 0) >= floor:
        return row
    return {**row, "need_free_mib": int(floor)}


# -------------------------------------------------------------------------------------------- mesh rows
#: the halo copies a rank holds beside its own cells, as a share of them (a 4-way cut of a 362,280-cell mesh holds
#: about 4 % more; 10 % covers 2 to 8 ranks of a compact region)
RANK_HALO_MARGIN = 1.10


def rank_cells(cells: int, ranks: int = 1) -> int:
    """The cells one rank's card holds: the mesh for one rank, else cells / ranks with its halo margin."""
    ranks = max(int(ranks or 1), 1)
    if ranks == 1:
        return int(cells)
    return int(-(-int(cells) * RANK_HALO_MARGIN // ranks))


def row_name(suite: str, mesh: str) -> str:
    return f"{suite}-{mesh}"


def make_row(table: dict, suite_name: str, mesh: dict, *, init: Path | None = None, dt: float | None = None,
             own_case: bool = False, door: str | None = None, card_mib: int | None = None,
             ranks: int = 1) -> tuple[str, dict]:
    """The row for (suite, mesh): from the row cache, else made from the suite's template row and the mesh files.
    ``card_mib`` is the whole memory of the card the window will run on (None: not known); it picks among the
    classes that hold the mesh (``window_class``), and a cached row made for another class is made again.

    A shipped row of the same name (hex 0.5.0 shipped a pinned x1.2562 row; 0.6.0 ships none) answers when the user brings no case of their own (its
    example plan is then the only plan there is) or asks a door only it runs (param-grad). When the user brings their
    own case (--init or --plan) and the template follows a published set the shipped row does not, the row is made
    from the template like any other mesh's. THE BREAKAGE THIS PREVENTS: --mesh x1.2562 --init USER_INIT ran the
    derivative of hex 0.5.0's pinned row (its own kernel set and bundle) while every other mesh ran the published set's,
    so the 480 km door answered with an older derivative than the 240 km one (2026-11-10).
    """
    suites = table.get("suites") or {}
    if suite_name not in suites:
        why = no_derivative_reason(suite_name)
        if why is None and suite_name == "gfs_v17":
            name = row_name(suite_name, mesh["mesh"])
            return name, {
                "schema": ROW_SCHEMA,
                "suite": "gfs_v17",
                "backend": "gfs_v17_coupled",
                "mesh": mesh["mesh"],
                "grid": mesh.get("grid"),
                "oro": mesh.get("oro"),
                # the doors run this suite in woof.hex.ad.gfs_v17_door (the coupled step's window), not on a row of
                # the plan route; the row only names it. A dict, as every reader of "generated" expects.
                "generated": {"suite": "gfs_v17", "backend": "gfs_v17_coupled", "door": "hexcore.ad.gfs_v17_door"},
            }
        raise AdRowError(f"--suite {suite_name!r}: " + (f"no derivative: {why}. " if why else "")
                         + f"the table makes rows for {', '.join(sorted(suites)) or 'no suite'}")
    suite = suites[suite_name]
    name = row_name(suite_name, mesh["mesh"])
    template = table["rows"][suite["template_row"]]
    shipped = table["rows"].get(name)
    # a row the door made earlier comes back through the cache below (and is made again once its template or suite
    # rule changed), never as a shipped row: the door puts the cached rows into table["rows"] before it calls this.
    # THE BREAKAGE THIS PREVENTS: the 30 km made row cached at 22:01Z on a 96 GB card kept kernel set storm-h after the made
    # 3 km class took storm-bs5-lean2-astra2-dynE5-sp74-ddr (about twice as fast a reverse), because the cached row
    # answered here as a shipped one and the template check below never ran (an adjoint-test, 19 Nov 2026)
    if shipped is not None and dt is None and not shipped.get("generated"):
        newer = bool(template.get("latest_id")) and not shipped.get("latest_id") and not shipped.get("generated")
        if not (own_case and newer and (door is None or door in template.get("doors", ()))):
            return name, shipped
    stamp = hashlib.sha256(json.dumps([template, suite], sort_keys=True).encode()).hexdigest()
    cached = cached_rows().get(name)
    # a cached row is reused only while its template and suite rule are the ones it was made from
    if (cached is not None and (cached.get("generated") or {}).get("template_sha256") == stamp
            and (dt is None or float(cached["dt_s"]) == float(dt)) and _same_class(suite, cached, card_mib)):
        return name, with_class_floor(table, cached)   # never less than the class asks of the card
    facts = mesh_facts(mesh["grid"], init)
    levels = facts.get("levels") or template["levels"]
    step = float(dt) if dt is not None else default_dt(facts["nominal_dc_m"], float(suite["radiation_s"]))
    if mesh["oro"] is None and suite.get("needs_oro", True):
        raise AdRowError(f"mesh {mesh['mesh']}: no {mesh['mesh']}.ugwp_oro_data.nc beside {mesh['grid']} (the GSL "
                         "drag orography); pass --oro")
    kind = "limited-area" if facts.get("limited_area") else "global"
    # A plan split over N ranks (--record-ranks N) runs one rank a card: each card holds its own cells and their halo,
    # so the class is the one that holds a rank (cells / N, and RANK_HALO_MARGIN for the halo copies), not the whole
    # mesh. THE BREAKAGE THIS PREVENTS: 12 km CONUS (362,280 cells) was refused above the largest class (200,000)
    # although four ranks of it (about 100,000 cells each) sit inside the one-card class with spill.
    class_cells = rank_cells(facts["cells"], ranks)
    cls = window_class(suite, class_cells, kind, card_mib, levels)
    memory = (cls or {}).get("memory") or suite["memory"]
    row = copy.deepcopy(template)
    row.pop("example_plan", None)
    row.pop("template_only", None)
    row["what"] = (f"{suite_name} suite on {mesh['mesh']} ({facts['cells']:,} cells, {levels} levels), dt "
                   f"{step:g} s, made on demand from row {suite['template_row']}: " + template["what"].split(":", 1)[-1].strip())
    row.update({"mesh": mesh["mesh"], "cells": facts["cells"], "edges": facts["edges"], "levels": levels,
                "dt_s": step, "need_free_mib": need_mib(memory, class_cells, levels)})
    if ranks > 1:
        row["record_ranks"] = {"ranks": int(ranks), "cells_per_rank": class_cells,
                               "rule": f"cells / ranks x {RANK_HALO_MARGIN:g} (halo copies)"}
    assets = dict(row["assets"])
    if cls and cls.get("whole"):   # a whole class (limited area): its recipe's files, flags, variables replace the template's
        row["window_args"] = list(cls["window_args"])
        row["window_env"] = dict(cls["window_env"])
        assets = {**{k: v for k, v in assets.items() if k in ("params", "bundle_params")}, **cls["assets"]}
        row["asset_args"], row["asset_env"] = dict(cls["asset_args"]), dict(cls["asset_env"])
        row["mesh_kind"] = kind
        # the template's words ("radiation is held ...") do not describe a whole class: it runs its own recipe
        row["what"] = (f"{suite_name} suite on {mesh['mesh']} ({facts['cells']:,} cells, {levels} levels), dt "
                       f"{step:g} s, made on demand as the {kind} class from the published recipe "
                       f"{cls.get('from_recipe')}: " + (cls.get("what") or "(the recipe names no description)"))
        # a class that sizes itself to the mesh and the card: the mesh's words now, the card's at each admission
        if cls.get("card_words"):
            row["card_words"] = copy.deepcopy(cls["card_words"])
            row["window_args"] = fill_mesh_words(row["window_args"], cls["card_words"], facts["cells"], levels)
        if cls.get("cards_max"):   # one card, or more when the user names them (--cards A,B): physics on the others
            row["cards_max"] = int(cls["cards_max"])
            row["shard_env"] = dict(cls.get("shard_env") or {})
            row["need_free_mib_shard"] = int(cls.get("need_free_mib_shard") or 0)
    elif cls:   # the class adds its sizes and environment to the template's, and its own images
        row["window_args"] = list(row["window_args"]) + list(cls.get("window_args", []))
        row["window_env"] = {**row.get("window_env", {}), **cls.get("window_env", {})}
        assets.update(cls.get("assets", {}))
        row["asset_env"] = {**row.get("asset_env", {}), **cls.get("asset_env", {})}
        if cls.get("what"):   # the class swaps images the template's words describe: its own words replace them
            row["what"] = (f"{suite_name} suite on {mesh['mesh']} ({facts['cells']:,} cells, {levels} levels), dt "
                           f"{step:g} s, made on demand from row {suite['template_row']} with the window class of "
                           f"recipe {cls.get('from_recipe')}: " + cls["what"])
        if int(cls.get("cards") or 1) > 1:   # a multi-card class: the door takes that many cards (--cards)
            row["cards"] = int(cls["cards"])
            row["need_free_mib_shard"] = int(cls.get("need_free_mib_shard") or 0)
    # the class's measured host memory (the door refuses before any download on a host with less available)
    for key in ("need_host_mib", "need_host_mib_by_door"):
        if (cls or {}).get(key):
            row[key] = int(cls[key]) if key == "need_host_mib" else {k: int(v) for k, v in cls[key].items()}
        else:
            row.pop(key, None)
    # the class's left-out memory for the strict self dot (a list of scratch ranges, under the asset root): the
    # adjoint-test door uses it on its self-dot window only, and proves it on its own plan with a NaN-poison window
    if (cls or {}).get("self_dot_dead"):
        row["self_dot_dead"] = dict(cls["self_dot_dead"])
    else:
        row.pop("self_dot_dead", None)
    if (cls or {}).get("boundary_layer_default") and row.get("boundary_layer"):
        # the class names the route its windows run by default (the limited-area classes: guarded)
        row["boundary_layer"] = {**row["boundary_layer"], "default": cls["boundary_layer_default"]}
    assets["grid"] = str(mesh["grid"])
    if mesh["oro"] is not None:
        assets["oro"] = str(mesh["oro"])
    row["assets"] = assets
    # the template's kernel set pins the template mesh's derived topology tables; it is re-pinned once a plan exists
    row["kset_mesh"] = template.get("kset_mesh") or template["mesh"]
    row["generated"] = {"from_row": suite["template_row"], "suite": suite_name, "template_sha256": stamp, "nominal_dc_m": facts["nominal_dc_m"],
                        "dt_rule": "given (--dt)" if dt is not None else
                        f"woof.hex.mpas_defaults.default_dt_seconds (radiation {suite['radiation_s']:g} s)",
                        "need_rule": memory,
                        "window_class": ({"max_cells": cls["max_cells"], "from_recipe": cls.get("from_recipe"),
                                          "mesh_kind": cls.get("mesh_kind", "global")}
                                         if cls else None), "made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _write_json(rows_cache() / name / "row.json", {"schema": ROW_SCHEMA, "name": name, "row": row})
    return name, row


def ensure_kset(table: dict, name: str, row: dict, plan: Path, asset_root: Path) -> dict:
    """A kernel set pinned to this row's mesh: the template's when the meshes agree, else the re-pinned one."""
    if row.get("kset_mesh", row["mesh"]) in (row["mesh"], "any"):
        return {}   # pinned to this mesh, or the runner builds the topology tables from the run's own mesh
    out = rows_cache() / name / "kset"
    if (out / "kernels.json").is_file() and (out / ".complete.json").is_file():
        return {"kernels": out / "kernels.json", "cubins": out / "cubins"}
    command = os.environ.get(KSET_REPIN_ENV) or (table.get("suites", {}).get(row.get("suite", ""), {}) or {}).get("kset_repin")
    if not command:
        raise AdRowError(f"row {name}: the kernel set pins the {row['kset_mesh']} mesh's derived topology tables and "
                         f"no re-pin step is installed for {row['mesh']} (set {KSET_REPIN_ENV} to the re-pin command, "
                         "'{kset}' '{plan}' '{out}' filled in)")
    base = Path(row["assets"]["kernels"])
    base = base if base.is_absolute() else asset_root / base
    _run(command, {"kset": str(base.parent), "plan": str(plan), "out": str(out)}, out.parent / "kset-repin.log",
         f"kernel-set re-pin for {row['mesh']}")
    if not (out / "kernels.json").is_file():
        raise AdRowError(f"kernel-set re-pin for {row['mesh']} exited 0 but wrote no {out / 'kernels.json'}")
    _write_json(out / ".complete.json", {"plan": str(plan), "base": str(base.parent)})
    return {"kernels": out / "kernels.json", "cubins": out / "cubins"}


def _run(command: str, fill: dict, log: Path, what: str) -> None:
    argv = [part.format(**fill) for part in shlex.split(command)]
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "wb") as stream:
        rc = subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT).returncode
    if rc != 0:
        tail = log.read_text(errors="replace").strip().splitlines()[-1:] or [""]
        raise AdRowError(f"{what} failed (rc {rc}): {tail[0][:300]} (log {log})")


# -------------------------------------------------------------------------------------------- card images
def cubin_arch(image: bytes) -> str | None:
    """sm_XY of a CUDA ELF image (None for PTX, a fatbin or anything else): e_machine 190 (EM_CUDA); the SM is in
    e_flags bits 8-15 under the current ABI (OSABI 0x41) and bits 0-7 under the old one."""
    import struct
    if image[:4] != b"ELF" or len(image) < 52 or struct.unpack_from("<H", image, 18)[0] != 190:
        return None
    flags = struct.unpack_from("<I", image, 48)[0]
    sm = (flags >> 8) & 0xFF if image[7] == 0x41 else flags & 0xFF
    return f"sm_{sm}" if sm else None


_PLAN_DOCS: dict[tuple, dict] = {}


def plan_doc(plan: Path) -> dict:
    """plan.json of a plan package, parsed once per process for the file as it is now (path, size, change time).
    Read only: no caller writes into it. THE COST THIS REMOVES: the 3 km storm example's plan.json takes about 3 s to
    read and parse, and one sensitivity command parsed it four times before its runner started."""
    path = Path(plan) / "plan.json"
    st = path.stat()
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _PLAN_DOCS:
        _PLAN_DOCS.clear()   # one plan a command: an older plan's document is not kept in memory
        _PLAN_DOCS[key] = json.loads(path.read_text(encoding="utf-8"))
    return _PLAN_DOCS[key]


def forget_plan_docs() -> None:
    """Let the parsed plan go (a door calls this when its runner starts: the 3 km storm example's plan.json is 708 MB
    of text, and the door does not hold it through a window that needs the host's memory)."""
    _PLAN_DOCS.clear()


def plan_arch(plan: Path) -> str | None:
    """The arch the plan's recorded forward module images were built for (they replay only on that card class)."""
    import gzip
    try:
        doc = plan_doc(plan)
    except (OSError, ValueError):
        return None
    for module in doc.get("modules", [])[:8]:
        path = plan / module.get("path", "")
        if not path.is_file():
            continue
        data = gzip.open(path).read(64) if module.get("compression") == "gzip" else path.read_bytes()[:64]
        arch = cubin_arch(data)
        if arch:
            return arch
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def assemble_bundle(src: Path, built: Path, arch: str, out: Path, *, shipped_arch: str = "sm_120",
                    drop: tuple[str, ...] = (), shared: Path | None = None) -> dict:
    """A scheme bundle for ``arch``: the shipped bundle's rows, tiles and tables with every image replaced by the one
    built for ``arch`` (same relative path with the arch in its name, or the same path when the name carries none).

    An image with no build for ``arch`` is refused by name, except fat binaries that already hold ``arch`` code and the
    image keys in ``drop`` (removed from the bundle: the runner then has no module for them, and the row refuses those
    launches by name)."""
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out, symlinks=False)
    table = json.loads((out / "schemes.json").read_text(encoding="utf-8"))
    images = dict(table["images"])
    done, kept, dropped = {}, {}, []
    for key, rel in sorted(images.items()):
        if key in drop:
            dropped.append(key)
            images.pop(key)
            continue
        new_rel = rel.replace(shipped_arch, arch)
        for cand in [built / new_rel, built / rel] + ([shared / new_rel, shared / rel] if shared else []):
            if cand.is_file():
                (out / new_rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(cand, out / new_rel)
                if new_rel != rel and (out / rel).exists():
                    (out / rel).unlink()
                images[key] = new_rel
                done[key] = {"path": new_rel, "sha256": _sha256(out / new_rel), "from": str(cand)}
                break
        else:
            if rel.endswith((".fatbin", ".bin")):
                kept[key] = rel   # fat binaries carry every arch they were built for; tables are not code
                continue
            raise AdRowError(f"no {arch} build of bundle image {key} ({rel}) in {built}")
    table["images"] = images
    table.setdefault("arch_images", {})[arch] = {"built": str(built), "dropped": dropped}
    (out / "schemes.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    files = sorted(p for p in out.rglob("*") if p.is_file() and not p.name.startswith("SHA256SUMS"))
    (out / "SHA256SUMS").write_text("".join(f"{_sha256(p)}  ./{p.relative_to(out).as_posix()}\n" for p in files))
    return {"images": done, "kept_fatbins": kept, "dropped": dropped}


#: A row's files for another card family come from the table's ``arch_packs`` block: per compute architecture, the
#: pinned files that hold that family's derivative images (``pinned_in``), a map from the asset-root paths the rows
#: name to the paths of the same files built for that family (``paths``, longest prefix wins), and the rows proven on
#: a card of that family (``proven``: row name -> the doors run there and the receipt of each). THE BREAKAGE THIS
#: PREVENTS: every row named its images by path, so a set built and proven for compute capability 9.0 could only be
#: shipped by copying every row with new paths, and the door refused 9.0 by the row's one shipped family anyway.
#:
#: Three more words of a pack, each for a way the other family's files differ from the row's own:
#: ``pins`` (sha256 the row pins -> sha256 of that family's file: an image item's ``sha256`` and a parameter bundle's
#: ``sha256sums_sha256``), ``image_names`` (the name of an image inside a scheme bundle -> its name in that family's
#: bundle, where the bundle names its images by family), and per proven row ``steps_max`` (door -> the longest window
#: proven there, with ``steps_why`` saying what a longer one read). THE BREAKAGE THIS PREVENTS: a 9.0 card given the
#: mapped files was refused at the first pinned image ("is not the build the table pins": the pin was the sm_120
#: file's), a route's radiation images were laid over names the 9.0 bundle does not hold, and a window of two steps,
#: which read +355.9 roundings on the whole-state dot against a bar of 4 on such a card, ran under a one-step proof.
#: A proven row may also give ``card_peak_mib`` (door -> window length -> the card memory that proof run held):
#: the door then asks for that much free memory on such a card (door_card_need). A row gives the same key for the
#: family it ships images for, from that family's door receipts; on another family the pack's figures replace it.
#: ``stand_ins`` is a record, not read by the door: the paths where that family runs the build of another shipped
#: image than the path's own (tools/ad_arch_pack.py says when that is taken), each with both images' sha256 and why.
ARCH_PACKS_KEY = "arch_packs"


def _pack_path(paths: dict[str, str], value: str) -> str | None:
    """VALUE with its longest mapped prefix replaced (a prefix ending in '/' is a folder, named with or without its
    slash, as a row names its plan; any other prefix is a whole path)."""
    best = None
    for old in paths:
        if value == old or (old.endswith("/") and (value.startswith(old) or value + "/" == old)):
            if best is None or len(old) > len(best):
                best = old
    if best is None:
        return None
    return paths[best].rstrip("/") if value + "/" == best else paths[best] + value[len(best):]


def _rewrite(node, paths: dict[str, str], shipped: list[str], arch: str, names: dict[str, str] | None = None,
             pins: dict[str, str] | None = None):
    names, pins = names or {}, pins or {}
    if isinstance(node, str):
        return _pack_path(paths, node) or node
    if isinstance(node, list):
        return [_rewrite(v, paths, shipped, arch, names, pins) for v in node]
    if isinstance(node, dict):
        out = {names.get(k, k): _rewrite(v, paths, shipped, arch, names, pins) for k, v in node.items()}
        # a pin of the row's own file becomes the pin of this family's file; a pin the pack does not name stays, so a
        # file the pack holds without its pin is refused by name where it is read (never run unpinned)
        for key in ("sha256", "sha256sums_sha256"):
            if isinstance(node.get(key), str) and node[key] in pins:
                out[key] = pins[node[key]]
        # an image item ({path, arch}) whose file the pack holds is that family's file now; one it does not hold keeps
        # its family, so the route that needs it is refused by name on this card (refuse_route_card_family)
        if (isinstance(node.get("path"), str) and node.get("arch") in shipped
                and _pack_path(paths, node["path"]) is not None):
            out["arch"] = arch
        return out
    return node


def pack_kernel_sets(paths: dict) -> dict[str, str]:
    """The kernel sets a pack serves from ANOTHER set's folder: {the set a row or route names: the set whose images
    run on that family}."""
    out = {}
    for old, new in paths.items():
        a, b = old.split("/"), new.split("/")
        if len(a) > 2 and a[:2] == ["latest", "kset"] and "kset" in b[:-1]:
            served = b[b.index("kset") + 1]
            if served and served != a[2]:
                out[a[2]] = served
    return dict(sorted(out.items()))


def served_kernel_set_words(row: dict, text: str | None) -> str | None:
    """What a route's line must add on a card family whose pack serves the kernel set the line names from another
    set's folder; None when the line names no such set. THE BREAKAGE THIS PREVENTS: on a compute capability 9.0 card
    the 3 km row's default route printed 'this route runs the kernel set storm-bs5-lean2-astra2-dynE5-sp74-ddr (...,
    27 rewritten backward kernels ...)' while the pack handed that route storm-bs5-lean2-astra2-dyn6's images."""
    pack = row.get("arch_pack") or {}
    sets = pack.get("kernel_sets") or {}
    named = [a for a in sorted(sets) if re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", text or "")]
    if not named:
        return None
    served = sorted({sets[a] for a in named})
    return (f"on this card's family ({pack.get('arch')}) the release's images serve kernel set"
            f"{'s' if len(named) > 1 else ''} {', '.join(named)} from kernel set {', '.join(served)}: the route runs "
            f"{', '.join(served)} there, without the rewritten kernels the line above names")


def pack_card_need(peaks: dict | None, steps: int | None) -> dict | None:
    """The card memory a door's runs held on a card family, for a window of ``steps``: the run of that length, else
    the next longer one that was run (``{"mib", "steps"}``: that run's length, and the most any run of that length
    or a shorter one held, so a window is never priced under a shorter one that was measured); None when no run of
    that length or longer was measured.
    THE BREAKAGE THIS PREVENTS: on a 143,771 MiB card of compute capability 9.0 the 3 km row's adjoint-test held
    141,818 MiB over fifteen steps while the door admitted the card on the row's 12.0 figure, 96,600 MiB free; a
    96 GB card of that family would have been admitted and run out of memory inside the window. On a card of
    compute capability 12.0 the 12 km row's adjoint-test held 28,574 MiB over six steps and 27,194 MiB over fifteen:
    a window of seven priced at the fifteen-step run alone would have been priced under the six-step one."""
    if not peaks or steps is None:
        return None
    lengths = sorted(int(k) for k in peaks if int(k) >= int(steps))
    if not lengths:
        return None
    return {"mib": max(int(v) for k, v in peaks.items() if int(k) <= lengths[0]), "steps": lengths[0]}


def door_card_need(row: dict, door: str | None, steps: int | None) -> dict:
    """The row priced for a window of ``steps`` through ``door`` on the card family it runs on: its
    ``card_peak_mib`` (door -> window length -> the card memory a run of that length held on that family; on the
    family the row ships images for, the row's own, read from that family's door receipts; on another family the
    pack's proof figures, which arch_row puts in its place) gives the figure (pack_card_need), and the row asks for it
    where it is more than its own figure; the row's figure stands where no run of that length or longer was measured.
    The row comes back with ``card_held_mib`` ({"door", "steps", "mib"}) where a run was read, so the door's line can
    say what it held. A row with no such run is returned unchanged (the same object).
    THE BREAKAGE THIS PREVENTS: the door priced every door and window length of a row by one figure, so a window
    whose measured run held more than that figure was admitted on a card it could not run on."""
    held = pack_card_need((row.get("card_peak_mib") or {}).get(door) if door is not None else None, steps)
    if not held:
        return row
    out = dict(row)
    out["card_held_mib"] = {"door": door, **held}
    out["need_free_mib"] = max(int(row.get("need_free_mib") or 0), held["mib"])
    return out


def arch_row(table: dict, name: str, row: dict, compute_capability: str | None, door: str | None = None,
             steps: int | None = None, own_plan: bool = True, card: str | None = None) -> dict:
    """The row as it runs on a card of ``compute_capability``: unchanged on a family it ships images for or one the
    table carries no images for (the refusals below name that card), else its files mapped to the table's pack for
    that family. A pack is admitted only for a row proven on such a card (a row made on demand counts its template
    row's proof), only for the doors that proof ran, and only up to the window length each door was proven over
    (``steps_max``); any other row, door or longer window is refused by name, before any download. A command that
    brings no plan of its own (``own_plan`` false) is refused the same way when the pack holds no plan of the row
    recorded on such a card: the row's example plan replays only on the family it was recorded on.
    """
    if not compute_capability:
        return row
    arch = arch_of(compute_capability)
    shipped = row.get("image_archs") or [arch_of(cc) for cc in row.get("compute_capability", [])]
    if not shipped or arch in shipped:
        return row
    pack = (table.get(ARCH_PACKS_KEY) or {}).get(arch)
    if not isinstance(pack, dict) or not pack.get("paths"):
        return row
    proven = pack.get("proven") or {}
    key = name if name in proven else (row.get("generated") or {}).get("from_row")
    words = runs_on_words(name, shipped, row.get("need_free_mib"), arch, card)
    # 0.7.3: the pack's proven list is a record of what was measured on such a card, not a gate.  A row, door or
    # window length outside it runs, with one line; adjoint-test judges its own answer on every run.
    if key not in proven:
        print(f"woof hex: {words}. Row {name} is not among the rows measured with this release's {arch} derivative "
              f"images (measured: {', '.join(sorted(proven)) or 'none'})", flush=True)
        key = name
    proof = proven.get(key) or {}
    doors = proof.get("doors") or {}
    if door is not None and proof and door not in doors:
        print(f"woof hex: {words}. The {door} door is not among the doors measured for row {key} on such a card "
              f"({', '.join(sorted(doors)) or 'none'})", flush=True)
    limit = (proof.get("steps_max") or {}).get(door) if door is not None else None
    if limit is not None and steps is not None and int(steps) > int(limit):
        why = (proof.get("steps_why") or {}).get(door)
        if why and door != "adjoint-test":
            # Kept: a longer window was MEASURED failing on such a card (steps_why: e.g. two steps read +355.9 roundings
            # on the whole-state dot against a bar of 4), so a gradient door would hand out a gradient known to be off.
            # adjoint-test runs it (it is the check and hands out no gradient).
            raise AdRowError(f"{words}. A window of {int(steps)} steps was measured failing on {arch} for row {key} by "
                             f"{door} ({why}; up to {int(limit)} step{'' if int(limit) == 1 else 's'} passed). Run it "
                             f"with --steps {int(limit)}, or check the window with adjoint-test. Nothing was downloaded")
        print(f"woof hex: {words}. A window of {int(steps)} steps is not among the windows measured on {arch} for row "
              f"{key} by {door} (up to {int(limit)} step{'' if int(limit) == 1 else 's'}"
              + (f"; {why}" if why else "") + ")", flush=True)
    plan = row.get("example_plan")
    if not own_plan and plan and _pack_path(dict(pack["paths"]), plan) is None:
        case = row.get("example_case")
        start = (f" (this row's own start, under the asset root: --init {case.rsplit('/', 1)[0]}/init.nc --case {case})"
                 if case else "")
        raise AdRowError(f"{words}. This release's {arch} derivative images hold no plan of row {key} recorded on such "
                         f"a card, and the row's example plan ({plan}) replays only on the card family it was recorded "
                         f"on: record one on this card with --init{start}, or name one recorded on such a card with "
                         "--plan. Nothing was downloaded")
    out = _rewrite(copy.deepcopy(row), dict(pack["paths"]), list(shipped), arch, dict(pack.get("image_names") or {}),
                   dict(pack.get("pins") or {}))
    out["image_archs"] = list(shipped) + [arch]
    out["arch_pack"] = {"arch": arch, "proven_row": key, "pinned_in": list(pack.get("pinned_in") or []),
                        "doors": {d: doors[d] for d in sorted(doors)}, "card": proof.get("card"),
                        "steps_max": dict(proof.get("steps_max") or {}),
                        "kernel_sets": pack_kernel_sets(dict(pack["paths"]))}
    # the card memory this door's proof runs held on such a card (proven.<row>.card_peak_mib.<door>.<steps>) takes the
    # place of the shipped family's figures (the row's own card_peak_mib): the row asks for it where it is more than
    # the row's own figure, so a smaller card is refused before the window starts
    if proof.get("card_peak_mib"):   # a row measured on such a card takes that card's figures; else its own stay
        out["card_peak_mib"] = copy.deepcopy(proof.get("card_peak_mib") or {})
        out.pop("card_held_mib", None)
    out = door_card_need(out, door, steps)
    if out.get("card_held_mib"):
        out["arch_pack"]["card_held_mib"] = {"mib": out["card_held_mib"]["mib"], "steps": out["card_held_mib"]["steps"]}
    return out


def refuse_arch_without_images(name: str, row: dict, arch: str, needed: set[str] | None = None,
                               card: str | None = None, need_mib: int | None = None) -> None:
    """The refusals of ``ensure_arch_images`` that need no asset root: the row names no image recipe for this card
    class, or it names one and there are no built images, no cached ones and no image builder.

    THE BREAKAGE THIS PREVENTS: on a card of compute capability 8.9 a fresh install fetched the row and the example
    plan (942 MB) and only then refused, on the example plan's card class; with a plan recorded there it would have
    refused after the recording, because the wheel ships no image builder (2026-11-11). A door calls this before it
    resolves the asset root."""
    shipped = row.get("image_archs") or [arch_of(cc) for cc in row.get("compute_capability", [])]
    if not shipped or arch in shipped:
        return
    spec = row.get("arch_images")
    words = runs_on_words(name, shipped, need_mib or row.get("need_free_mib"), arch, card)
    if not spec:
        raise AdRowError(f"{words}. (Its derivative images are compiled for {', '.join(shipped)}, and the row names no "
                         f"image recipe for {arch}.) Nothing was downloaded")
    image_set = spec["image_set"]
    keys = [k for k in list(spec.get("bundles", [])) + list(spec.get("files") or {}) if needed is None or k in needed]
    root = rows_cache().parent / "images" / image_set / arch
    receipt = root / "images.json"
    if receipt.is_file():
        try:
            if all(k in json.loads(receipt.read_text(encoding="utf-8"))["assets"] for k in keys):
                return
        except (ValueError, KeyError, TypeError):
            pass
    build_root = rows_cache().parent / "images" / spec.get("build_set", image_set) / arch
    if (build_root / "built" / ".complete.json").is_file():
        return
    if not (os.environ.get(IMAGE_BUILDER_ENV) or spec.get("builder")):
        raise AdRowError(f"{words}, or build this card's images: there are no {arch} images of image set {image_set} "
                         f"in {root} and no image builder ({IMAGE_BUILDER_ENV}, '{{arch}}' '{{out}}' filled in). "
                         "Nothing was downloaded")


def ensure_arch_images(table: dict, name: str, row: dict, arch: str, asset_root: Path,
                       needed: set[str] | None = None) -> dict[str, Path]:
    """Asset overrides (key -> path) carrying this card's images; {} when the row's shipped images are for it."""
    shipped = row.get("image_archs") or [arch_of(cc) for cc in row.get("compute_capability", [])]
    if not shipped or arch in shipped:
        return {}
    refuse_arch_without_images(name, row, arch, needed)
    spec = row["arch_images"]
    image_set = spec["image_set"]
    keys = [k for k in list(spec.get("bundles", [])) + list(spec.get("files") or {}) if needed is None or k in needed]
    root = rows_cache().parent / "images" / image_set / arch
    receipt = root / "images.json"
    # the compiled images are shared by every image set built from the same recipes (build_set); the assembled
    # bundles belong to the image set (their tables differ, e.g. a mesh-generic schemes.json)
    build_root = rows_cache().parent / "images" / spec.get("build_set", image_set) / arch
    if receipt.is_file():
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        if all(k in doc["assets"] for k in keys):
            return {k: Path(doc["assets"][k]) for k in keys}
    built = build_root / "built"
    if not (built / ".complete.json").is_file():
        command = os.environ.get(IMAGE_BUILDER_ENV) or spec.get("builder")
        if not command:
            raise AdRowError(f"row {name}: no {arch} images of image set {image_set} in {root} and no image builder "
                             f"({IMAGE_BUILDER_ENV}, '{{arch}}' '{{out}}' filled in)")
        _run(command, {"arch": arch, "out": str(built), "build_set": spec.get("build_set", image_set),
                       "image_set": image_set}, build_root / "build.log", f"{arch} image build of {image_set}")
        _write_json(built / ".complete.json", {"arch": arch, "command": command})
    base = asset_root
    assets: dict[str, str] = {}
    report: dict = {}
    drop = tuple(spec.get("drop", ()))
    if receipt.is_file():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        assets.update(old.get("assets", {}))
        report.update(old.get("bundles", {}))
    for key in spec.get("bundles", []):
        if key not in keys or key in assets:
            continue
        src = Path(row["assets"][key])
        src = src if src.is_absolute() else base / src
        out = root / key
        # a bundle's own images (its P3 build, say) sit under built/<key>/ and win over the shared ones in built/
        own = built / key
        if key in spec.get("own_images", ()) and not own.is_dir():
            raise AdRowError(f"bundle {key} carries its own images (not the shared set) and the {arch} build has none "
                             f"({own}); its door refuses on this card until the image builder makes them")
        report[key] = assemble_bundle(src.resolve(), own if own.is_dir() else built, arch, out, drop=drop,
                                      shared=built if own.is_dir() else None)
        assets[key] = str(out)
    for key, rel in (spec.get("files") or {}).items():
        if key not in keys:
            continue
        cand = built / rel.replace("{arch}", arch)
        if not cand.is_file():
            raise AdRowError(f"no {arch} build of {key} ({cand})")
        assets[key] = str(cand)
    _write_json(receipt, {"schema": IMAGES_SCHEMA, "image_set": image_set, "arch": arch, "assets": assets,
                          "bundles": report})
    return {k: Path(assets[k]) for k in keys}
