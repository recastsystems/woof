"""WRF's moving-nest keys, as WOOF-ArWen's ``[relocation]`` table.

WRF moves a nest one of two ways, chosen when it is compiled.  *Specified
moves* (``num_moves``, ``move_id``, ``move_interval``, ``move_cd_x``,
``move_cd_y``) are a list of shifts in whole parent cells at given minutes;
that is ``[[relocation.move]]`` row for row.  *Vortex following*
(``vortex_interval``, ``max_vortex_speed``, ``track_level``,
``corral_dist``) finds the low of a pressure surface's height every few
minutes and keeps the innermost nest centred on it, one parent cell a step;
that is ``[relocation.follow]`` with ``field = "pressure"``.

Named breakage: every such namelist was refused with a paragraph about
donor tables, though WOOF-ArWen's own moving nests take all of these settings.

The rules are WRF v4.6.1 ``share/mediation_nest_move.F``
(``time_for_move``, ``time_for_move2``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import math

SPECIFIED_KEYS = ("num_moves", "move_id", "move_interval", "move_cd_x",
                  "move_cd_y")
VORTEX_KEYS = ("vortex_interval", "max_vortex_speed", "track_level")
#: Read by both kinds of moving nest.
SHARED_KEYS = ("corral_dist", "time_to_move")
MOVING_NEST_KEYS = SPECIFIED_KEYS + VORTEX_KEYS + SHARED_KEYS

#: Registry.EM_COMMON: ``max_moves`` and the "never" of move_interval.
MAX_MOVES = 50
NEVER = 999999999

#: WRF weighs every point within 100 km of the low by its depth
#: (``rsmooth``); a core this deep, in metres of height, is what
#: ``threshold`` counts as the vortex.
VORTEX_RADIUS_KM = 100.0
VORTEX_DEPTH_M = 60.0
#: Parent cells past the nest's own edge that the search may reach.
SEARCH_MARGIN_CELLS = 10


@dataclass
class MovingNests:
    #: The ``[relocation]`` tables, as TOML lines; empty when nothing moves.
    lines: list[str] = field(default_factory=list)
    #: key -> what it became.
    became: dict[str, object] = field(default_factory=dict)
    #: key -> why it has nothing to do.
    unused: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class MovingNestError(ValueError):
    """A move WOOF-ArWen cannot make; ``key`` is the namelist key at fault."""

    def __init__(self, key: str, message: str):
        super().__init__(message)
        self.key = key


def _padded(values, n: int, default):
    values = list(values or [])[:n]
    return values + [default] * (n - len(values))


def _number(key: str, value, *, whole: bool = True):
    if isinstance(value, bool) or not isinstance(value, int if whole else (int, float)):
        raise MovingNestError(key, f"{value!r} is not a number.")
    return value


def _on_a_root_step(seconds, root_dt: Fraction) -> float:
    """The first root step at or after ``seconds`` (WRF tests ``ct >= t``)."""
    steps = max(1, math.ceil(Fraction(str(seconds)) / root_dt))
    return float(steps * root_dt)


def translate_moving_nests(entries: dict[str, list], *, grid_ids, parent_ids,
                           ratios, nx, ny, dx_m, start_offsets_s, root_dt,
                           run_seconds: float) -> MovingNests:
    """``entries`` holds the namelist's own moving-nest keys, raw."""
    out = MovingNests()
    if not entries:
        return out
    max_dom = len(grid_ids)
    waits = [60.0 * float(_number("time_to_move", value, whole=False))
             for value in _padded(entries.get("time_to_move"), max_dom, 0.0)]
    count = _number("num_moves", (entries.get("num_moves") or [0])[0])
    vortex = any(key in entries for key in VORTEX_KEYS)
    if max_dom < 2:
        out.unused = {key: "this run has no nest" for key in entries}
    elif count > 0:
        _specified(out, entries, count, waits, grid_ids, start_offsets_s,
                   Fraction(root_dt), run_seconds)
    elif vortex:
        _vortex(out, entries, waits, grid_ids, parent_ids, ratios, nx, ny,
                dx_m, Fraction(root_dt))
    for key in entries:
        if key not in out.became and key not in out.unused:
            out.unused[key] = "read only by a nest that moves, and none does here"
    return out


def _specified(out, entries, count, waits, grid_ids, start_offsets_s, root_dt,
               run_seconds) -> None:
    if count > MAX_MOVES:
        raise MovingNestError(
            "num_moves", f"{count} is over the {MAX_MOVES} moves wrf.exe takes.")
    ids = _padded(entries.get("move_id"), count, 0)
    minutes = _padded(entries.get("move_interval"), count, NEVER)
    shift_x = _padded(entries.get("move_cd_x"), count, 0)
    shift_y = _padded(entries.get("move_cd_y"), count, 0)
    moves: dict[int, dict[float, list[int]]] = {}
    late = 0
    for row in range(count):
        for key, column in (("move_id", ids), ("move_interval", minutes),
                            ("move_cd_x", shift_x), ("move_cd_y", shift_y)):
            _number(key, column[row])
        if ids[row] not in grid_ids[1:] or minutes[row] >= NEVER:
            continue  # wrf.exe never reaches this row either
        n = list(grid_ids).index(ids[row])
        at = _on_a_root_step(max(start_offsets_s[n] + 60 * minutes[row], waits[n]),
                             root_dt)
        if at >= run_seconds:
            late += 1
            continue
        shift = moves.setdefault(ids[row], {}).setdefault(at, [0, 0])
        shift[0] += shift_x[row]
        shift[1] += shift_y[row]
    if late:
        out.warnings.append(f"{late} of the {count} moves fall after the end of "
                            "the run and are left out.")
    moves = {grid: rows for grid, rows in moves.items() if rows}
    if len(moves) > 1:
        names = ", ".join(f"d{grid:02d}" for grid in sorted(moves))
        raise MovingNestError(
            "move_id", f"it moves {names}, and one nest can follow a list of moves "
            "here.  Keep one nest's rows, or give each nest its own storm to "
            "follow (follow = {...} on its [[domain]]).")
    if not moves:
        out.unused = {key: "no move names a nest of this run at a time inside it"
                      for key in SPECIFIED_KEYS if key in entries}
        return
    (grid, rows), = moves.items()
    out.lines = ["", "[relocation]", "enabled = true", f"grid_id = {grid}"]
    for at in sorted(rows):
        out.lines += ["", "[[relocation.move]]", f"at_seconds = {at}",
                      f"di_parent_cells = {rows[at][0]}",
                      f"dj_parent_cells = {rows[at][1]}"]
    said = f"{len(rows)} [[relocation.move]] row(s) of d{grid:02d}"
    out.became = {key: said for key in SPECIFIED_KEYS if key in entries}
    if "time_to_move" in entries:
        out.became["time_to_move"] = "the earliest at_seconds of those rows"
    if "corral_dist" in entries:
        out.unused["corral_dist"] = (
            "a move too close to the parent's edge is held to WOOF-ArWen's own rule")
    for key in VORTEX_KEYS:
        if key in entries:
            out.unused[key] = ("read only by a wrf.exe compiled for vortex "
                               "following, which has no list of moves")


def _vortex(out, entries, waits, grid_ids, parent_ids, ratios, nx, ny, dx_m,
            root_dt) -> None:
    ids = list(grid_ids)
    children = {gid: [c for c, p in zip(ids, parent_ids) if p == gid] for gid in ids}
    branch = next((gid for gid in ids if len(children[gid]) > 1), None)
    if branch is not None:
        raise MovingNestError(
            "vortex_interval", f"d{branch:02d} has {len(children[branch])} nests, and "
            "wrf.exe follows a vortex only with one nest inside another "
            "(share/mediation_nest_move.F).  To follow a storm in each, remove "
            "the vortex keys and give each nest its own follow = {...}.")
    mover = len(ids) - 1          # the innermost nest finds the vortex
    grid, parent = ids[mover], ids.index(parent_ids[mover])
    minutes = _padded(entries.get("vortex_interval"), len(ids), 15)[mover]
    speed = _padded(entries.get("max_vortex_speed"), len(ids), 40)[mover]
    corral = _padded(entries.get("corral_dist"), len(ids), 8)[mover]
    level = _number("track_level", (entries.get("track_level") or [50000])[0])
    for key, value in (("vortex_interval", minutes), ("max_vortex_speed", speed)):
        if _number(key, value) <= 0:
            raise MovingNestError(key, f"{value} must be above zero.")
    _number("corral_dist", corral)
    cadence = _on_a_root_step(60 * minutes, root_dt)
    reach = max(1, math.ceil(speed * cadence / float(dx_m[parent])))
    out.lines = [
        "", "[relocation]", "enabled = true", f"grid_id = {grid}",
        f"cadence_seconds = {cadence}", f"reach_speed_m_s = {float(speed)}",
        "", "[relocation.follow]",
        "# WRF's vortex following: the low of the height of this surface.",
        'field = "pressure"', f"level_hpa = {level / 100.0}",
        f"threshold = {VORTEX_DEPTH_M}", f"radius_km = {VORTEX_RADIUS_KM}",
        f"search_margin_cells = {max(SEARCH_MARGIN_CELLS, reach)}",
        "min_shift_cells = 1", f"max_shift_cells = {reach}",
        "cooldown_seconds = 0.0"]
    out.became = {
        "vortex_interval": f"[relocation] cadence_seconds = {cadence:g}",
        "max_vortex_speed": f"[relocation] reach_speed_m_s = {speed}, and "
                            f"max_shift_cells = {reach} at a time",
        "track_level": f"[relocation.follow] level_hpa = {level / 100.0:g}"}
    out.became = {key: said for key, said in out.became.items() if key in entries}
    if parent != 0:
        # The mover's parent slides when the mover comes within corral_dist
        # cells of its edge; ArWen counts the same distance from the centre.
        margin = min((size[parent] - size[mover] // ratios[mover]) // 2
                     for size in (nx, ny))
        band = max(1, margin - corral)
        out.lines += ["", "[relocation.containment]",
                      f"grid_id = {ids[parent]}", f"deadband_cells = {band}"]
        if "corral_dist" in entries:
            out.became["corral_dist"] = (
                f"[relocation.containment] d{ids[parent]:02d} slides once "
                f"d{grid:02d} is {band} cells off its centre")
        still = [f"d{gid:02d}" for gid in ids[1:parent]]
        if still:
            out.warnings.append(
                f"{', '.join(still)} stays where it starts: WOOF-ArWen slides the "
                "nest that finds the vortex and the one around it, WRF every "
                "nest of the chain.")
    elif "corral_dist" in entries:
        out.unused["corral_dist"] = ("the nest stops at WOOF-ArWen's own distance from "
                                     "the edge of d01, which does not move")
    if any(wait > 0 for wait in waits):
        out.unused["time_to_move"] = "the nest follows from the start of the run"
        out.warnings.append(
            f"time_to_move = {max(waits) / 60:g}: the nest follows the vortex from "
            "the start of the run, not only after those minutes.")
    elif "time_to_move" in entries:
        # Named breakage: a storm-following nest's time_to_move = 0 was noted
        # as "read only by a nest that moves, and none does here".
        out.became["time_to_move"] = "the nest follows from the start of the run, as 0 asks"
    for key in SPECIFIED_KEYS:
        if key in entries:
            out.unused[key] = "num_moves is 0"
