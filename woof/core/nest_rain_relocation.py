"""What two-way feedback replaces in the parent's precipitation totals when a nest moves.

WRF feeds a two-way nest's accumulated precipitation back onto its parent with the Registry "u" rule and its default
``copy_fcn``, the mean of the nest cells over each parent cell (Registry.EM_COMMON: RAINC, RAINNC "rh01du";
share/interp_fcn.F ``copy_fcn``), inside the nest's feedback window. WRF's own moving nest feeds back and then moves
(frame/module_integrate.F ``integrate``: ``med_nest_feedback``, then ``med_nest_move``), so at the first feedback after
a move the parent cells that were outside the old window (under the old rim, or outside the nest) and are inside the new
one have their own total replaced by the nest's. The counters stay exactly as WRF leaves them.

This module records, per move, the parent's own total minus the nest's on those cells at that feedback, the
``replaced_mm``. The ensemble door then tells this replacement from a reset (a decrease anywhere else, at any other
time, or larger than what was replaced is still refused), and the products add it back, so a run total or a 1 h / 3 h
window across a move is the rain that fell rather than the bookkeeping step.
"""
from __future__ import annotations

import json

import numpy as np

#: The precipitation accumulators the products sum (RAINNC + RAINC + RAINSH), by their feedback names.
RAIN_TOTAL_FIELDS = ("rainnc", "rainc", "rainsh")
#: The parent state's attribute holding this run's moves, in the order their feedback ran.
LEDGER_ATTR = "_rain_relocation_steps"
#: The global attribute a parent history frame carries once a move has replaced any of its totals: a short JSON head.
#: The per-cell amounts follow in CARRY_ATTRIBUTE + "_0001", "_0002", ... (CHUNK_RECORDS cells each, hex of
#: little-endian uint32 flat cell index then float32 mm). THE BREAKAGE THIS PREVENTS: one JSON attribute holding every
#: cell passed HDF5's 65,535-byte compact-message limit after three moves of a 1 km nest through heavy rain (2,265
#: cells), and the history writer stopped the run ("HDF5 compact message exceeds 65535 bytes", wet case, 12 Dec 2026).
CARRY_ATTRIBUTE = "GPUWM_RAIN_RELOCATION_CARRY"
CARRY_SCHEMA = "gpuwm.rain-relocation-carry.v2"
#: Cells per chunk attribute: 16 hex characters each, 48,000 characters, well under the 65,535-byte message.
CHUNK_RECORDS = 3000
_RECORD = np.dtype([("cell", "<u4"), ("mm", "<f4")])


def newly_inside(old, new):
    """0-based (j, i) parent cells inside the new inclusive window (ilo, ihi, jlo, jhi) and outside the old one."""
    ilo, ihi, jlo, jhi = (int(value) for value in new)
    oilo, oihi, ojlo, ojhi = (int(value) for value in old)
    j, i = np.mgrid[jlo:jhi + 1, ilo:ihi + 1]
    keep = ~((i >= oilo) & (i <= oihi) & (j >= ojlo) & (j <= ojhi))
    return j[keep].astype(np.int32), i[keep].astype(np.int32)


def _pick(value, jj, ii):
    if isinstance(value, np.ndarray):
        return np.asarray(value[jj, ii], dtype=np.float64)
    import cupy as cp
    return cp.asnumpy(value[cp.asarray(jj), cp.asarray(ii)]).astype(np.float64)


def _rain_totals(state, jj, ii):
    from woof.core.bucket_totals import size_of, whole
    from woof.core.nest_physics_feedback import _carriers, _scratch_of
    carriers = _carriers(state)
    picked = {}
    for name in RAIN_TOTAL_FIELDS:
        value = carriers.get(name)
        if value is not None and getattr(value, "ndim", 0) == 2:
            picked[name] = _pick(value, jj, ii)
            # A total counts what its cells emptied into their bucket counters.
            counts = _scratch_of(state, "i_" + name)
            if counts is not None:
                picked[name] = whole(picked[name], _pick(counts, jj, ii), size_of(state))
    return picked


def ledger(state):
    """The moves recorded on this parent state so far (an empty tuple when none)."""
    return tuple(getattr(state, LEDGER_ATTR, None) or ())


class MoveCapture:
    """Hold one move's feedback: the parent's own totals before it, then the replacement after it."""

    def __init__(self, coupler, node, old_window):
        from woof.core.nest_interp import feedback_parent_bounds
        self.coupler, self.node = coupler, node
        reg = coupler.registrations["m"]
        self.old_window = tuple(int(value) for value in old_window)
        self.new_window = tuple(int(value) for value in feedback_parent_bounds(reg, spec_zone=node.cfg.run.spec_zone))
        self.jj, self.ii = newly_inside(self.old_window, self.new_window)
        self.before = _rain_totals(node.parent.state, self.jj, self.ii) if self.jj.size else {}

    def commit(self):
        coupler, node = self.coupler, self.node
        coupler._rain_window_before_move = None
        if not self.before:
            return None
        after = _rain_totals(node.parent.state, self.jj, self.ii)
        names = tuple(name for name in RAIN_TOTAL_FIELDS if name in self.before and name in after)
        replaced = sum((self.before[name] - after[name] for name in names), np.zeros(self.jj.shape, np.float64))
        try:
            elapsed_us = int(round(float(node.clock.elapsed_seconds) * 1_000_000))
        except (AttributeError, TypeError, ValueError):
            elapsed_us = None
        generation = int(getattr(coupler, "placement_generation", 0))
        entry = {
            "serial": f"d{int(node.cfg.grid_id):02d}-g{generation}-t{elapsed_us}",
            "child_grid_id": int(node.cfg.grid_id), "parent_grid_id": int(node.parent.cfg.grid_id),
            "elapsed_us": elapsed_us, "placement_generation": generation,
            "i_parent_start": int(node.cfg.i_parent_start), "j_parent_start": int(node.cfg.j_parent_start),
            "feedback_window": list(self.new_window), "previous_feedback_window": list(self.old_window),
            "fields": [name.upper() for name in names],
            "j": self.jj, "i": self.ii, "replaced_mm": replaced.astype(np.float32)}
        state = node.parent.state
        entries = getattr(state, LEDGER_ATTR, None)
        if entries is None:
            entries = []
            setattr(state, LEDGER_ATTR, entries)
        entries.append(entry)
        return entry


def begin_move_capture(coupler, node):
    """A capture when this is the first feedback since the child moved; otherwise None (nothing is read)."""
    old = getattr(coupler, "_rain_window_before_move", None)
    if old is None:
        return None
    return MoveCapture(coupler, node, old)


def carry(state, shape):
    """(flat cells, mm): the replaced totals summed per parent cell over every move so far; None when there are none."""
    entries = ledger(state)
    if not entries:
        return None
    ny, nx = (int(value) for value in shape)
    total = np.zeros(ny * nx, np.float64)
    for entry in entries:
        np.add.at(total, np.asarray(entry["j"], np.int64) * nx + np.asarray(entry["i"], np.int64),
                  np.asarray(entry["replaced_mm"], np.float64))
    cells = np.flatnonzero(total)
    return cells, total[cells].astype(np.float32)


def carry_attributes(state, shape):
    """The parent history frame's carry attributes ({name: text}), or None when no move has replaced any total."""
    found = carry(state, shape)
    if found is None:
        return None
    cells, mm = found
    packed = np.empty(cells.size, _RECORD)
    packed["cell"], packed["mm"] = cells, mm
    raw = packed.tobytes()
    step = CHUNK_RECORDS * _RECORD.itemsize
    chunks = [raw[start:start + step].hex() for start in range(0, len(raw), step)]
    entries = ledger(state)
    last = entries[-1]
    head = {"schema": CARRY_SCHEMA, "ny": int(shape[0]), "nx": int(shape[1]),
            "fields": sorted({name for entry in entries for name in entry["fields"]}),
            "meaning": "mm of RAINNC+RAINC+RAINSH a nest move's first two-way feedback replaced in this frame's "
                       "totals (parent minus nest), summed over moves; add to the totals for the rain that fell",
            "encoding": f"{CARRY_ATTRIBUTE}_0001.. hex of little-endian (uint32 flat cell, float32 mm), "
                        f"{CHUNK_RECORDS} cells per attribute",
            "cells": int(cells.size), "chunks": len(chunks), "moves": len(entries),
            "last_move": {"child_grid_id": last["child_grid_id"], "elapsed_us": last["elapsed_us"],
                          "i_parent_start": last["i_parent_start"], "j_parent_start": last["j_parent_start"]}}
    attributes = {CARRY_ATTRIBUTE: json.dumps(head, separators=(",", ":"))}
    for number, text in enumerate(chunks, start=1):
        attributes[f"{CARRY_ATTRIBUTE}_{number:04d}"] = text
    return attributes


def decode_carry(attributes):
    """(head, flat cells, mm) from a frame's carry attributes ({name: text}); None when the frame carries none."""
    text = attributes.get(CARRY_ATTRIBUTE)
    if text is None:
        return None
    head = json.loads(text)
    if head.get("schema") != CARRY_SCHEMA:
        raise ValueError(f"{CARRY_ATTRIBUTE} schema {head.get('schema')!r} is not {CARRY_SCHEMA}")
    raw = b"".join(bytes.fromhex(attributes[f"{CARRY_ATTRIBUTE}_{number:04d}"])
                   for number in range(1, int(head["chunks"]) + 1))
    packed = np.frombuffer(raw, _RECORD)
    if packed.size != int(head["cells"]):
        raise ValueError(f"{CARRY_ATTRIBUTE} names {head['cells']} cells and carries {packed.size}")
    return head, packed["cell"].astype(np.int64), packed["mm"].astype(np.float32)


#: The restart header key carrying the moves, so a resumed run's frames carry the same totals as an uninterrupted one.
HEADER_KEY = "rain_relocation_moves"


def header_rows(state):
    """The moves as restart-header JSON, or None when there are none."""
    entries = ledger(state)
    if not entries:
        return None
    return [{**{name: value for name, value in entry.items() if name not in ("j", "i", "replaced_mm")},
             "j": [int(value) for value in np.asarray(entry["j"])],
             "i": [int(value) for value in np.asarray(entry["i"])],
             "replaced_mm": [float(value) for value in np.asarray(entry["replaced_mm"], np.float32)]}
            for entry in entries]


def restore_rows(state, rows):
    """Put a restart header's moves back on the restored state (none when the checkpoint carried none)."""
    if rows:
        setattr(state, LEDGER_ATTR, [{**row, "j": np.asarray(row["j"], np.int32), "i": np.asarray(row["i"], np.int32),
                                      "replaced_mm": np.asarray(row["replaced_mm"], np.float32)} for row in rows])
    elif getattr(state, LEDGER_ATTR, None):
        setattr(state, LEDGER_ATTR, [])


__all__ = ["CARRY_ATTRIBUTE", "CARRY_SCHEMA", "CHUNK_RECORDS", "HEADER_KEY", "LEDGER_ATTR", "RAIN_TOTAL_FIELDS",
           "MoveCapture", "begin_move_capture", "carry", "carry_attributes", "decode_carry", "header_rows", "ledger",
           "newly_inside", "restore_rows"]
