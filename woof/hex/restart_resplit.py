"""A checkpoint of the default global physics' route, cut again for another number of cards.

THE BREAKAGE THIS PREVENTS (woof hex to 0.7.13): with the default global physics a checkpoint holds each card's own
columns, so a run that had stopped on two cards could go on only on two. A machine that had lost a card, or had only one
free, could not resume it at all, and one stopped on one card could not take the four it had been given.

Every rank's entry of a 0.7.15 checkpoint names its columns (:func:`columns`: the mesh number of each local cell and edge,
the owned ones first). An array has its column axis where its length is the rank's own count of cells or edges; the owned
part of every rank makes the whole mesh's array, and the new ranks (or the one card) take their columns from it, halos
included. Whatever has no such axis has to hold the same words on every rank. A leaf that is neither is refused by its
name: a resume that guesses would go on from other physics than it stopped with.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Sequence

import numpy as np

#: The key of a checkpoint that resumes on any count, ahead of its arrays (:func:`woof.hex.restart_ranks.any_count`).
KEY = "any_count"
#: The key a rank's columns are under.
COLUMNS = "columns"
#: The key of what a one-card checkpoint shares with the run that takes it on several.
HOST_IDENTITY = "host_identity"
#: Set on a physics payload that was cut again: its restore takes the new rank's own names for :data:`PER_RANK`.
CUT = "cut_again"

#: Identity fields a rank's own columns decide. Everything else in an identity has to match as before.
PER_RANK = frozenset({"constructor_identity_sha256", "n_columns", "gf_active_column"})
#: Counters a rank keeps of its own columns: the largest is carried.
_COUNTERS = frozenset({"ysu_nan_guard_fires"})
#: Receipts of a rank's own columns that nothing steps on: the first rank's is carried.
_RECEIPTS = frozenset({"aerosol_init"})
#: Longer than any axis of levels, soil layers, bands or species: an axis this long counts columns.
_TABLE = 1024
#: The hour's strongest wind so far (:mod:`woof.hex.wind_max`), an output that is let go where a card has none.
WIND_MAX = "wind_max"
_SPLIT_IDENTITY = ("layouts_sha256", "part_sha256")


class CannotCut(ValueError):
    """A leaf that is on no known axis and differs between the ranks."""


def host_identity(identity: Mapping[str, Any]) -> dict[str, Any]:
    """A checkpoint identity without the partition's own two digests."""

    return {name: value for name, value in identity.items() if name not in _SPLIT_IDENTITY}


def columns(layout: Any) -> dict[str, Any]:
    """The mesh numbers of one rank's cells and edges, owned first."""

    return {"cells": np.asarray(layout.cell_l2g, dtype=np.int32), "edges": np.asarray(layout.edge_l2g, dtype=np.int32),
            "owned_cells": int(layout.n_owned_cells), "owned_edges": int(layout.n_owned_edges)}


def _every(n_cells: int, n_edges: int) -> dict[str, Any]:
    return {"cells": np.arange(n_cells, dtype=np.int32), "edges": np.arange(n_edges, dtype=np.int32),
            "owned_cells": int(n_cells), "owned_edges": int(n_edges)}


class _Whole:
    """One array on the whole mesh: its column axis, and whether a limited area's garbage column follows."""

    def __init__(self, values: np.ndarray, axis: int, what: str, garbage: bool, owned_only: bool) -> None:
        self.values, self.axis, self.what, self.garbage, self.owned_only = values, axis, what, garbage, owned_only

    def cut(self, rank: Mapping[str, Any]) -> np.ndarray:
        index = np.asarray(rank[self.what], dtype=np.int64)
        if self.owned_only:
            index = index[: rank["owned_" + self.what]]
        if self.garbage:
            index = np.append(index, self.values.shape[self.axis] - 1)
        return np.ascontiguousarray(np.take(self.values, index, axis=self.axis))


class _Count:
    """A number that says how many columns there are."""

    def __init__(self, what: str, garbage: bool, owned_only: bool) -> None:
        self.what, self.garbage, self.owned_only = what, garbage, owned_only

    def cut(self, rank: Mapping[str, Any]) -> int:
        return int(rank["owned_" + self.what] if self.owned_only else len(rank[self.what])) + int(self.garbage)


def _kinds(ranks: Sequence[Mapping[str, Any]]) -> list[tuple[str, bool, bool, tuple[int, ...]]]:
    """(cells or edges, with the garbage column, owned only, the count on every rank)."""

    out = []
    for what in ("cells", "edges"):
        held = tuple(len(rank[what]) for rank in ranks)
        out += [(what, False, False, held), (what, True, False, tuple(count + 1 for count in held)),
                (what, False, True, tuple(int(rank["owned_" + what]) for rank in ranks))]
    return out


def _join(values: Sequence[Any], ranks: Sequence[Mapping[str, Any]], path: str) -> Any:
    """The ranks' copies of one leaf or tree, as one tree over the whole mesh."""

    first = values[0]
    if isinstance(first, Mapping):
        names = [set(value) for value in values]
        if any(each != names[0] for each in names):
            odd = sorted(set.union(*names) - set.intersection(*names), key=str)
            raise CannotCut(f"{path}: only some of the cards hold {', '.join(map(str, odd[:4]))}")
        return {name: _join([value[name] for value in values], ranks, f"{path}/{name}") for name in first}
    if isinstance(first, (list, tuple)):
        if any(len(value) != len(first) for value in values):
            raise CannotCut(f"{path}: the cards hold lists of different lengths")
        joined = [_join([value[i] for value in values], ranks, f"{path}/{i}") for i in range(len(first))]
        return tuple(joined) if isinstance(first, tuple) else joined
    if isinstance(first, np.ndarray) and first.ndim:
        return _join_arrays([np.asarray(value) for value in values], ranks, path)
    if isinstance(first, (int, np.integer)) and not isinstance(first, (bool, np.bool_)) and int(first) >= 256:
        for what, garbage, owned_only, counts in _kinds(ranks):
            if all(int(value) == count for value, count in zip(values, counts)):
                return _Count(what, garbage, owned_only)
    if all(_same(value, first) for value in values[1:]):
        return first
    name = path.rsplit("/", 1)[-1]
    if name in _COUNTERS:
        return max(values)
    if name in PER_RANK:      # the new rank's own name goes here (:func:`rebind`)
        return first
    raise CannotCut(f"{path}: the cards hold different values ({str(first)[:40]}, {str(values[1])[:40]})")


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
    return type(a) is type(b) and (a == b or a != a and b != b)


def _join_arrays(arrays: Sequence[np.ndarray], ranks: Sequence[Mapping[str, Any]], path: str) -> Any:
    first = arrays[0]
    if any(array.ndim != first.ndim or array.dtype != first.dtype for array in arrays):
        raise CannotCut(f"{path}: the cards hold arrays of different kinds")
    for axis in reversed(range(first.ndim)):
        rest = [array.shape[:axis] + array.shape[axis + 1:] for array in arrays]
        if any(shape != rest[0] for shape in rest):
            continue
        for what, garbage, owned_only, counts in _kinds(ranks):
            if any(array.shape[axis] != count for array, count in zip(arrays, counts)):
                continue
            total = sum(int(rank["owned_" + what]) for rank in ranks)
            shape = first.shape[:axis] + (total + int(garbage),) + first.shape[axis + 1:]
            whole = np.empty(shape, dtype=first.dtype)
            at = (slice(None),) * axis
            for array, rank in zip(arrays, ranks):
                owned = int(rank["owned_" + what])
                whole[at + (np.asarray(rank[what][:owned], dtype=np.int64),)] = array[at + (slice(0, owned),)]
            if garbage:
                whole[at + (total,)] = first[at + (first.shape[axis] - 1,)]
            return _Whole(whole, axis, what, garbage, owned_only)
    if len(arrays) == 1 and max(first.shape) >= _TABLE:
        # one card's checkpoint has no second copy to say that the words are everybody's
        raise CannotCut(f"{path}: shape {first.shape} is on neither cells nor edges, and is too long for a table")
    if all(_same(array, first) for array in arrays[1:]):
        return first
    raise CannotCut(f"{path}: shape {first.shape} is on neither cells nor edges, and the cards hold different words")


def _cut(tree: Any, rank: Mapping[str, Any]) -> Any:
    if isinstance(tree, (_Whole, _Count)):
        return tree.cut(rank)
    if isinstance(tree, Mapping):
        return {name: _cut(value, rank) for name, value in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_cut(value, rank) for value in tree)
    return tree.copy() if isinstance(tree, np.ndarray) else tree


def _check_cover(ranks: Sequence[Mapping[str, Any]]) -> None:
    for what in ("cells", "edges"):
        owned = np.concatenate([np.asarray(rank[what][: rank["owned_" + what]], dtype=np.int64) for rank in ranks])
        if not np.array_equal(np.sort(owned), np.arange(owned.size)):
            raise CannotCut(f"the checkpoint's cards do not own every one of the mesh's {what} once")


def _entries(checkpoint: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[Mapping[str, Any]]]:
    """(rank entries, their columns) of a checkpoint of either form."""

    if "ranks" in checkpoint:
        entries = [dict(entry) for entry in checkpoint["ranks"]]
        return entries, [entry.pop(COLUMNS) for entry in entries]
    from . import gfs_history
    from .drivers.fullstep_lts_restart_v841 import _SAVED
    state, saved = checkpoint["state"], checkpoint["saved_diagnostics"]
    entry = {"state": {"time_seconds": float(state.time_seconds),
                       **{name: getattr(state, name) for name in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")},
                       "saved": {name: getattr(saved, name) for name in _SAVED}},
             "backend_state": checkpoint["backend_state"], "forcing": checkpoint.get("gf_dynamics_tendencies"),
             "stochastic": checkpoint.get("stochastic"), "uh_layers": checkpoint.get("uh_layers") or {},
             WIND_MAX: checkpoint.get(WIND_MAX) or {},
             gfs_history.CHECKPOINT_KEY: checkpoint.get(gfs_history.CHECKPOINT_KEY)}
    return [entry], [_every(int(checkpoint["n_cells"]), int(checkpoint["n_edges"]))]


def cut(checkpoint: Mapping[str, Any], onto: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The checkpoint's rank entries for the columns of ``onto`` (:func:`columns` of every new rank)."""

    entries, held = _entries(checkpoint)
    _check_cover(held)
    if sum(int(rank["owned_cells"]) for rank in onto) != sum(int(rank["owned_cells"]) for rank in held):
        raise CannotCut("the checkpoint was written on another mesh")
    if any(not entry.get(WIND_MAX) for entry in entries):
        entries = [{**entry, WIND_MAX: {}} for entry in entries]
    whole = {name: _join([entry[name] for entry in entries], held, name) for name in entries[0]}
    out = []
    for rank in onto:
        entry = _cut(whole, rank)
        entry["backend_state"][CUT] = True
        entry[COLUMNS] = dict(rank)
        out.append(entry)
    return out


def for_ranks(checkpoint: Mapping[str, Any], layouts: Sequence[Any], expected: Mapping[str, Any]) -> Any:
    """The checkpoint on the ranks of ``layouts``: itself where the same partition wrote it (or it names no columns, which
    :func:`woof.hex.drivers.samehost_restart_v841.validate` refuses with the count to ask for)."""

    from .drivers import samehost_restart_v841 as restart
    if not isinstance(checkpoint, Mapping) or not checkpoint.get(KEY):
        return checkpoint
    held = checkpoint.get("identity") if "ranks" in checkpoint else checkpoint.get(HOST_IDENTITY)
    if held == expected or not isinstance(held, Mapping) or host_identity(held) != host_identity(expected):
        return checkpoint     # nothing to do, or another run's: validate names what differs
    written = len(checkpoint["ranks"]) if "ranks" in checkpoint else 1
    extra = {name: value for name, value in checkpoint.items() if name not in _OWN}
    result = {"schema": restart.SCHEMA, restart.RANK_COUNT: len(layouts), KEY: 1, "identity": dict(expected),
              "identity_detail": checkpoint.get("identity_detail"),
              "ranks": cut(checkpoint, [columns(layout) for layout in layouts]), "step": int(checkpoint["step"]),
              "valid_time": checkpoint["valid_time"], "dt_seconds": float(checkpoint["dt_seconds"]), **extra}
    print(f"woof hex: the checkpoint of {written} card{'s' if written > 1 else ''} was cut again for {len(layouts)}",
          flush=True)
    return result


#: Keys of either checkpoint form that the other does not carry; every other key (the IAU window) goes with it.
_OWN = frozenset({"schema", "rank_count", KEY, "identity", "identity_detail", "ranks", "step", "valid_time", "dt_seconds",
                  "label", "n_cells", "n_edges", "state", "saved_diagnostics", "backend_state", "stochastic",
                  "gf_dynamics_tendencies", "atmosphere_fingerprint", "backend_fingerprint", "uh_layers", WIND_MAX, HOST_IDENTITY,
                  "gfs_history"})


def for_one_card(checkpoint: Mapping[str, Any], *, schema: str, n_cells: int, n_edges: int,
                 expected: Mapping[str, Any]) -> Any:
    """A checkpoint of several cards as the one-card driver reads its own; anything else is handed back."""

    from . import gfs_history
    from .drivers import samehost_restart_v841 as restart
    from .drivers.fullstep_lts_restart_v841 import class_restart_state
    if not isinstance(checkpoint, Mapping) or checkpoint.get("schema") != restart.SCHEMA:
        return checkpoint
    if not checkpoint.get(KEY):
        from .restart_ranks import count_words
        raise ValueError(count_words(len(checkpoint.get("ranks", ())), 1))
    held = checkpoint.get("identity") or {}
    if host_identity(held) != host_identity(expected):
        differs = restart.identity_diff(host_identity(held), host_identity(expected), checkpoint.get("identity_detail"))
        raise ValueError("the checkpoint's mesh, configuration or species differ from this run's: " + "; ".join(differs))
    entry = cut(checkpoint, [_every(n_cells, n_edges)])[0]
    state, saved = class_restart_state(entry["state"])
    print(f"woof hex: the checkpoint of {len(checkpoint['ranks'])} cards was put together for one", flush=True)
    return {"schema": schema, KEY: 1, "step": int(checkpoint["step"]), "valid_time": checkpoint["valid_time"],
            "dt_seconds": float(checkpoint["dt_seconds"]), "n_cells": int(n_cells), "n_edges": int(n_edges),
            "state": state, "saved_diagnostics": saved, "backend_state": entry["backend_state"],
            "stochastic": entry.get("stochastic"), "gf_dynamics_tendencies": entry.get("forcing"),
            "uh_layers": entry.get("uh_layers") or {}, WIND_MAX: entry.get(WIND_MAX) or {},
            gfs_history.CHECKPOINT_KEY: entry.get(gfs_history.CHECKPOINT_KEY),
            **{name: value for name, value in checkpoint.items() if name not in _OWN}}


def rebind(written: Mapping[str, Any], live: Mapping[str, Any]) -> dict[str, Any]:
    """A cut payload's identity with the live rank's own values for :data:`PER_RANK`; the rest is compared as before."""

    return {name: (live[name] if name in PER_RANK and name in live else value) for name, value in written.items()}


__all__ = ["COLUMNS", "CUT", "HOST_IDENTITY", "KEY", "CannotCut", "columns", "cut", "for_one_card", "for_ranks",
           "host_identity", "rebind"]
