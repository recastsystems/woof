"""The nests of a run that starts from an analysis: the outer domain's change, carried onto each nest's own start.

A bundle holds the analysis of one grid, the outer domain's. A nest started from its own ``wrfinput_d0N`` would begin
from the state before the analysis, and a two-way nest would feed that state back over the analysis within minutes. So
the change the analysis makes to ``wrfinput_d01`` is interpolated to each nest and added to that nest's own file, which
keeps the nest's finer terrain, soil and detail. The geopotential is worked out again on the nest's own columns, as
:func:`woof.io.analysis_bundle.balanced_geopotential` does for the outer one, and moisture is held at zero or above.
A nest without a file of its own is filled from the outer domain when it opens, so it has the analysis already.

That is a new start with the analysis put in at once, and it is done in the files (:func:`write_nest_starts`). A window
the increment enters over, and a restart, have no file to change: the run forces or adds the outer domain's increment in
every domain it holds. :class:`NestActs` does that for the nests, from the live tree, so a nest is served where it lies
now, also when the restart or a move has put it elsewhere than the namelist does.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def nest_places(namelist: Path) -> dict[int, dict[str, float]]:
    """Where each nest's cells lie on the outer domain: cell ``i`` (from 0) has its centre at ``x0 + i * step``."""

    from woof.fortran_namelist import parse_namelist

    values = parse_namelist(namelist).get("domains", {})
    count = int((values.get("max_dom") or [1])[0])

    def of(name, number):
        row = values.get(name) or []
        if len(row) < number:
            raise ValueError(f"{namelist} gives no {name} for domain {number}")
        return int(row[number - 1])

    places = {1: {"x0": 0.0, "y0": 0.0, "step": 1.0}}
    for number in range(2, count + 1):
        parent = places.get(of("parent_id", number))
        if parent is None:
            raise ValueError(f"{namelist}: domain {number} names a parent that is not listed before it")
        ratio = of("parent_grid_ratio", number)
        first = {axis: of(f"{axis}_parent_start", number) - 1 + 0.5 / ratio - 0.5 for axis in ("i", "j")}
        places[number] = {"x0": parent["x0"] + first["i"] * parent["step"],
                          "y0": parent["y0"] + first["j"] * parent["step"], "step": parent["step"] / ratio}
    return {number: place for number, place in places.items() if number > 1}


def _weights(first: float, step: float, count: int, size: int, staggered: bool):
    """Lower neighbours and weights of ``count`` nest points on an outer axis of ``size`` points."""
    import numpy as np

    centre = np.arange(count) - (0.5 if staggered else 0.0)
    at = np.clip(first + centre * step + (0.5 if staggered else 0.0), 0.0, size - 1)
    low = np.minimum(at.astype(np.int64), size - 2)
    return low, at - low


def onto_nest(values: Any, place: Mapping[str, float], shape: tuple[int, int], *, x_staggered: bool = False,
              y_staggered: bool = False) -> Any:
    """An outer-domain field, bilinear at the points of a nest whose last two dimensions are ``shape``."""
    import numpy as np

    values = np.asarray(values, dtype=np.float64)
    j, wy = _weights(place["y0"], place["step"], shape[0], values.shape[-2], y_staggered)
    i, wx = _weights(place["x0"], place["step"], shape[1], values.shape[-1], x_staggered)
    south, north = values[..., j, :], values[..., j + 1, :]
    rows = south + (north - south) * wy[:, None]
    return rows[..., i] + (rows[..., i + 1] - rows[..., i]) * wx


def _onto_levels(values: Any, source: Any, target: Any) -> Any:
    """``values`` (levels first) from the outer domain's eta levels to a nest's, straight lines between them."""
    import numpy as np

    source, target = np.asarray(source, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if source.shape == target.shape and np.allclose(source, target, atol=1e-6):
        return values
    at = np.interp(-target, -source, np.arange(source.size))
    low = np.minimum(at.astype(np.int64), source.size - 2)
    weight = (at - low).reshape((-1,) + (1,) * (values.ndim - 1))
    return values[low] * (1.0 - weight) + values[low + 1] * weight


def tree_places(nodes: Mapping[int, Any]) -> dict[int, dict[str, float]]:
    """:func:`nest_places` read off a live tree, each domain where it lies now."""

    places: dict[int, dict[str, float]] = {}

    def place(node):
        number = int(node.cfg.grid_id)
        if number not in places:
            if node.parent is None:
                places[number] = {"x0": 0.0, "y0": 0.0, "step": 1.0}
            else:
                above, ratio = place(node.parent), int(node.cfg.parent_grid_ratio)
                first = {axis: int(getattr(node.cfg, f"{axis}_parent_start")) - 1 + 0.5 / ratio - 0.5 for axis in ("i", "j")}
                places[number] = {"x0": above["x0"] + first["i"] * above["step"],
                                  "y0": above["y0"] + first["j"] * above["step"], "step": above["step"] / ratio}
        return places[number]

    return {number: dict(place(node)) for number, node in nodes.items() if node.parent is not None}


def _host(array):
    import numpy as np

    return np.asarray(array.get() if hasattr(array, "get") else array, dtype=np.float64)


def column_of(state):
    """A live domain's hydrostatic column with dry theta, as :func:`woof.io.analysis_bundle.column_from_file` reads one
    off a file."""
    from types import SimpleNamespace

    from woof.core.constants import RVOVRD
    from woof.da.hydrostatic import loading_masses

    column = SimpleNamespace(**{name: getattr(state, name) for name in (
        "p", "mub2d", "mup", "c1f", "c2f", "c1h", "c2h", "c3f", "c4f", "c3h", "c4h", "rdnw", "rdn", "dnw", "thb", "p_top")
        if hasattr(state, name)}, **{name: getattr(state, name) for name in loading_masses(state)})
    column.thp = state.thp.astype("float64")
    if getattr(state, "use_theta_m", 0):
        base = state.thb.astype("float64")
        base = base if base.ndim == 3 else base[:, None, None]
        column.thp = (base + column.thp) / (1.0 + RVOVRD * state.qv.astype("float64")) - base
    return column


def nest_split(root, node, place: Mapping[str, float], at_once: Mapping[str, Any], spread: Mapping[str, Any], *,
               hypsometric_opt: int) -> tuple[dict, dict]:
    """The outer domain's split of an increment on one nest: ``(at_once, spread)`` by WRF name.

    Every field but the geopotential is the outer domain's at the nest's points and levels. The geopotential is what the
    nest's own columns need for them, in the same two parts: what goes with the fields that enter at once, and the rest.
    """
    import numpy as np

    from woof.da.analysis_door import CORE_STATE
    from woof.da.hydrostatic import mass_aware_geopotential_change
    from woof.ingest.wrfinput import active_moisture_map

    state, moisture = node.state, dict(active_moisture_map(node.cfg.run))
    levels = {name: (_host(getattr(root.state, name)), _host(getattr(state, name))) for name in ("znu", "znw")}

    def on_nest(name, value):
        target = getattr(state, CORE_STATE.get(name) or moisture.get(name) or "", None)
        if target is None:
            return None  # this nest's physics does not carry it
        shape, value = np.shape(target), np.asarray(value, dtype=np.float64)
        if value.ndim == 3:
            value = _onto_levels(value, *levels["znw" if value.shape[0] == levels["znw"][0].size else "znu"])
        return onto_nest(value, place, shape[-2:], x_staggered=name == "U", y_staggered=name == "V")

    parts = [{}, {}]
    for part, values in zip(parts, (at_once, spread)):
        for name, value in values.items():
            if name != "PH" and (carried := on_nest(name, value)) is not None:
                part[name] = carried
    column = column_of(state)

    def balance(changes):
        after = {}
        if "T" in changes:
            after["thp"] = column.thp + _like(column.thp, changes["T"])
        if "MU" in changes and np.any(changes["MU"]):
            after["mup"] = column.mup.astype("float64") + _like(column.mup, changes["MU"])
        for name, target in moisture.items():
            if name in changes and target in _COLUMN_WATER and getattr(column, target, None) is not None:
                now = getattr(column, target).astype("float64")
                after[target] = (now + _like(now, changes[name])).clip(0.0, None)
        if not after:
            return np.zeros(np.shape(state.php))
        return _host(mass_aware_geopotential_change(column, after, hypsometric_opt=hypsometric_opt)[0])

    first, rest = parts
    share = balance(first) if first else 0.0
    if first:
        first["PH"] = share
    if rest or "PH" in spread:
        rest["PH"] = balance({**first, **rest}) - share
    return first, rest


#: What weighs on the column besides vapour's part in its density (:data:`woof.da.hydrostatic.LOADING_MASSES`).
_COLUMN_WATER = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")


def _like(array, value):
    if hasattr(array, "__cuda_array_interface__"):
        import cupy

        return cupy.asarray(value, dtype=cupy.float64)
    return value


class _NestAct:
    """One nest's part of a window: its forcing and its dry mass, with the names :class:`woof.da.analysis_door.
    _StreamedDoorSteps` reads, so a nest integrated in tiles is served by the same code as the outer domain."""

    _balance = None

    def __init__(self, node, place):
        self.node, self.place, self.state = node, dict(place), node.state
        self.forcing = self._mass = self._mass_state = self._mass_last = self._streamed = None


class NestActs:
    """An analysis's increment in every nest of a running tree: put in at once, or forced over the window.

    The outer domain is the door's own (:class:`woof.da.analysis_door.AnalysisInitialization`). Each nest takes the same
    fields the same way and at the same time, so what a two-way nest gives back to its parent has the same share of the
    increment in it as the parent does. A nest that moves inside the window is served at its new place with what is still
    to come.
    """

    def __init__(self, nodes: Mapping[int, Any], at_once: Mapping[str, Any], spread: Mapping[str, Any],
                 mass: Mapping[str, Any], *, start: float, window: float | None, provenance: Mapping[str, Any],
                 work: Path | None):
        self.tree, self.root = dict(nodes), nodes[min(nodes)]
        self.nodes = {number: node for number, node in nodes.items() if node.parent is not None}
        self.at_once, self.spread, self.mass = dict(at_once), dict(spread), dict(mass)
        self.start, self.window = float(start), window
        self.provenance, self.work = dict(provenance), work
        self.acts: dict[int, _NestAct] = {}
        self.receipts: dict[str, dict[str, Any]] = {f"d{number:02d}": {} for number in self.nodes}

    def _split(self, number: int, node, place, *, first: bool, keep: bool) -> tuple[dict, dict]:
        """This nest's part, from the file its first act wrote when the run is resumed: the geopotential is worked out on
        the columns before the analysis, and a resumed run has only those after part of it."""
        import numpy as np

        from woof.da.analysis_door import _write_split, read_split

        path = None if self.work is None else Path(self.work) / f"nest-split-d{number:02d}.npz"
        sealed = None if path is None else path.with_suffix(".json")
        if not first and sealed is not None and sealed.is_file():
            import json

            kept = json.loads(sealed.read_text(encoding="utf-8"))
            if kept["place"] == place:
                return read_split(path, kept["sha256"])
        at_once = self.at_once or self.mass
        parts = nest_split(self.root, node, place, at_once, self.spread,
                           hypsometric_opt=int(getattr(node.cfg.run, "hypsometric_opt", 2)))
        for part in parts:
            for name, value in part.items():
                if not np.all(np.isfinite(value)):
                    raise ValueError(f"the increment's {name} on nest d{number:02d} is not finite")
        if first and keep and path is not None:
            from woof.da.analysis_door import _atomic_json

            _atomic_json(sealed, {"place": place, "sha256": _write_split(path, *parts)})
        return parts

    def begin(self, *, first: bool, elapsed: float) -> None:
        """Every nest's act at the instant the run continues from."""
        places = tree_places(self.tree)
        for number, node in self.nodes.items():
            record = self.receipts[f"d{number:02d}"]
            if not getattr(node, "_started", True):
                record["start"] = "opens later, from its own start"
                continue
            self._attach(number, node, places[number], first=first, elapsed=elapsed)

    def _attach(self, number: int, node, place, *, first: bool, elapsed: float) -> None:
        import numpy as np

        from woof.da import iau
        from woof.da.analysis_door import _StreamedDoorSteps, carried_increments, state_increments

        state, cfg, record = node.state, node.cfg.run, self.receipts[f"d{number:02d}"]
        hopt = int(getattr(cfg, "hypsometric_opt", 2))
        end = None if self.window is None else self.start + self.window
        if not first and (end is None or elapsed >= end - 1e-9):
            record["start"] = "the increment is in the state already"
            return
        at_once, spread = self._split(number, node, place, first=first, keep=end is not None)
        if first and self.at_once and at_once:
            increments = carried_increments(state_increments(at_once, state, cfg), state)
            insert = iau.IncrementalUpdate(increments, start_seconds=self.start, window_seconds=1.0, hypsometric_opt=hopt)
            insert.apply_fraction(state, 1.0)
            record["at_once"] = {"fields": sorted(at_once), "non_negative_clips": dict(insert.clipped)}
        if end is None:
            return
        act = self.acts[number] = _NestAct(node, place)
        if spread:
            act.forcing = iau.IauForcing(
                state, [iau.IauNode(state_increments(spread, state, cfg), iau.box_density(self.start, self.window),
                                    label="analysis")], boundary_rows=1, dry_theta=True,
                provenance={**self.provenance, "domain": f"d{number:02d}", "boundary": "the nest's edge follows its parent"})
            for node_ in act.forcing.nodes:
                node_.applied = iau.integrate_density(node_.knots, -np.inf, elapsed)
            iau.attach(state, act.forcing)
        if self.mass and at_once:
            act._mass = iau.IncrementalUpdate(state_increments(at_once, state, cfg), start_seconds=self.start,
                                              window_seconds=self.window, hypsometric_opt=hopt)
            act._mass.applied_fraction = 0.0 if first else min(1.0, max(0.0, (elapsed - self.start) / self.window))
            act._mass_state, act._mass_last = state, elapsed
        act._streamed = _StreamedDoorSteps(act, clock=getattr(node, "clock", None), state=state)
        setattr(state, iau.IAU_AFTER_STEP_ATTRIBUTE, act._streamed)

    def follow(self, *, elapsed: float) -> None:
        """After the outer domain's step and before the nests': a nest that moved, or was made again, takes the rest of
        the increment where it is now."""
        if self.window is None or elapsed >= self.start + self.window - 1e-9:
            return
        places = tree_places(self.tree) if self.acts else {}
        for number, act in list(self.acts.items()):
            if act.node.state is act.state and places[number] == act.place:
                continue
            self.detach(number)
            self._attach(number, act.node, places[number], first=False, elapsed=float(act.node.state.elapsed_seconds))
            self.receipts[f"d{number:02d}"]["moves_followed"] = self.receipts[f"d{number:02d}"].get("moves_followed", 0) + 1

    def after_step(self, number: int, seconds: float) -> None:
        act = self.acts.get(int(number))
        if act is None or act._mass is None or act._streamed.used:
            return
        before, act._mass_last = float(act._mass_last), float(seconds)
        overlap = min(act._mass_last, act._mass.end_seconds) - max(before, float(act._mass.start_seconds))
        if overlap > 0 and act._mass.applied_fraction < 1.0:
            act._mass.apply_fraction(act._mass_state, min(overlap / float(act._mass.window_seconds),
                                                          1.0 - act._mass.applied_fraction))
            act._mass.steps += 1

    def detach(self, number: int) -> None:
        from woof.da import iau

        act = self.acts.pop(int(number))
        for state in {id(state): state for state in (act.state, act.node.state)}.values():
            if getattr(state, iau.IAU_STATE_ATTRIBUTE, None) is act.forcing and act.forcing is not None:
                iau.detach(state)
            if vars(state).get(iau.IAU_AFTER_STEP_ATTRIBUTE) is act._streamed:
                delattr(state, iau.IAU_AFTER_STEP_ATTRIBUTE)

    def report(self) -> dict[str, Any]:
        """The nests' block of the run receipt; a nest past the window without all of its increment fails the run."""
        from woof.da.iau import IauError

        for number, act in self.acts.items():
            record, reached = self.receipts[f"d{number:02d}"], float(act.node.state.elapsed_seconds)
            for name, part in (("iau_forcing", act.forcing), ("mass_iau", act._mass)):
                if part is None:
                    continue
                record[name] = part.receipt()
                if reached >= self.start + self.window - 1e-6 and abs(part.applied_fraction - 1.0) > 1e-9:
                    raise IauError(f"nest d{number:02d} reached {reached:g} s, past the end of the window at "
                                   f"{self.start + self.window:g} s, with {part.applied_fraction!r} of the increment applied")
        return self.receipts


def write_nest_starts(namelist: Path, directory: Path, analysis: Path, out: Path, *, valid_time: str,
                      hypsometric_opt: int) -> dict[str, Any]:
    """Every nest's ``wrfinput_d0N`` of ``directory`` with the analysis's change added, written to ``out``.

    Returns a record by domain. A nest that opens later than the analysis keeps its file as it is: the change is the
    one at the analysis time, and the outer domain carries it on from there.
    """
    import shutil

    from woof.io import analysis_bundle as ab
    from woof.da.host_analysis import binary

    directory, out = Path(directory), Path(out)
    before, after = ab._open(directory / "wrfinput_d01"), ab._open(analysis)
    names = [name for name in ab.candidate_prognostics(after) if name in before.variables and name != "PH"]
    changes = {}
    for name in names:
        delta, stats = binary(ab._first_record(after.variables[name]), ab._first_record(before.variables[name]),
                              subtract=True)
        if stats["nonzero"]:
            changes[name] = delta
    record: dict[str, Any] = {}
    for number, place in nest_places(namelist).items():
        source = directory / f"wrfinput_d{number:02d}"
        if not source.is_file():
            record[f"d{number:02d}"] = {"start": "filled from the outer domain when it opens"}
            continue
        target = out / source.name
        nest = ab._open(source)
        stamp = ab._times(nest)[0]
        carried = {name: delta for name, delta in changes.items() if name in nest.variables}
        if stamp != ab.wrf_time(valid_time) or not carried:
            shutil.copyfile(source, target)
            record[f"d{number:02d}"] = {"start": "its own file", "opens": stamp, "changed": []}
            continue
        increments = {}
        for name, delta in carried.items():
            variable = nest.variables[name]
            dims = ab._spatial_dims(variable)
            if len(dims) == 3:
                levels = "ZNW" if dims[0] == "bottom_top_stag" else "ZNU"
                delta = _onto_levels(delta, ab._first_record(after.variables[levels]),
                                     ab._first_record(nest.variables[levels]))
            shape = tuple(len(nest.dimensions[name_]) for name_ in dims[-2:])
            increments[name] = onto_nest(delta, place, shape, x_staggered=dims[-1] == "west_east_stag",
                                         y_staggered=dims[-2] == "south_north_stag")
        increments["PH"], _balance = ab.balanced_geopotential(source, increments, hypsometric_opt=hypsometric_opt)
        copy = target.with_name(target.name + ".classic")
        written = ab.write_analysis(ab.classic_copy(source, copy), increments, target)
        copy.unlink(missing_ok=True)
        record[f"d{number:02d}"] = {"start": "its own file with the analysis's change added",
                                    "changed": written["changed"], "clipped_negative": written["clipped_negative"]}
    return record
