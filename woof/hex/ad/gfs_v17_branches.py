# SPDX-License-Identifier: Apache-2.0
"""Forward branch-record capture and diffing for the gfs_v17 derivative doors.

A column is set aside in a comparison check ONLY when the forward's own discrete branch records of the +h and -h
nudged runs differ in that column: never by gradient or finite-difference mismatch.

Captured forward records (all opt-in, active only during nudged comparison forwards so forecasts and default taped
recordings stay byte-identical):
  * samfdeepcnv / samfshalcnv (Phase 1): cloud top and base indices (vertical_index_at_cloud_top,
    vertical_index_at_cloud_base), deep convection trigger (flag_deep_convection), cloud work function positivity
    (cloud_work_function > 0), deep and shallow convective precipitation positivity, and per-level convective
    updraft / detrainment / downdraft mass-flux and cloud-cover activity masks;
  * satmedmfvdifq (Phase 1): PBL top index (vertical_index_at_top_of_atmosphere_boundary_layer) and interface TKE
    floor (vertical_turbulent_kinetic_energy_at_interface <= 1e-9);
  * surface / interstitials (Phase 1): iteration flag (flag_for_iteration), bulk Richardson stability sign (< 0),
    critical-RH lower (<= 0) and upper (>= 1) clamp masks kept distinct;
  * ugwpv1_gsldrag (Phase 1): nonorographic gravity-wave diffusivity activity (> 0);
  * cnvc90 (Phase 1): cumulative cloud-base min/max indices;
  * mpas_dycore (fct_finish): per-scalar zero-floor mask (scalars <= 0);
  * mp_tempo (Phase 2): TempoPhase2(log_branches=True) per-column branch/index logs (br, il recorded separately)
    across every inner substep and tile, plus the moist_physics_finish theta-tendency clamp mask (inside).
"""
from __future__ import annotations

from typing import Any

import numpy as np

#: Phase-1 integer pool fields -> (scheme, switch_name)
PHASE1_INT_SWITCHES: tuple[tuple[str, str, str], ...] = (
    ("vertical_index_at_cloud_top", "samfdeepcnv", "ktop"),
    ("vertical_index_at_cloud_base", "samfdeepcnv", "kbot"),
    ("flag_deep_convection", "samfdeepcnv", "flag_deep_convection"),
    ("vertical_index_at_top_of_atmosphere_boundary_layer", "satmedmfvdifq", "kpbl"),
    ("flag_for_iteration", "surface", "flag_for_iteration"),
    ("cumulative_max_vertical_index_at_cloud_base_between_sw_radiation_calls", "cnvc90", "cmax_kbot"),
    ("cumulative_min_vertical_index_at_cloud_base_between_sw_radiation_calls", "cnvc90", "cmin_kbot"),
)

#: Phase-1 threshold/activity pool fields -> (pool_name, scheme, switch_name, mode)
#: mode: "pos" (v > 0), "tkeh_floor" (v <= 1e-9), "le_zero" (v <= 0), "ge_one" (v >= 1)
PHASE1_MASK_SWITCHES: tuple[tuple[str, str, str, str], ...] = (
    ("cloud_work_function", "samfdeepcnv", "cloud_work_function_pos", "pos"),
    ("lwe_thickness_of_deep_convective_precipitation_amount", "samfdeepcnv", "deep_precip_pos", "pos"),
    ("lwe_thickness_of_shallow_convective_precipitation_amount", "samfshalcnv", "shallow_precip_pos", "pos"),
    ("instantaneous_atmosphere_updraft_convective_mass_flux", "samfshalcnv", "updraft_mass_flux_pos", "pos"),
    ("instantaneous_atmosphere_detrainment_convective_mass_flux", "samfshalcnv", "detrainment_mass_flux_pos", "pos"),
    ("instantaneous_atmosphere_downdraft_convective_mass_flux", "samfdeepcnv", "downdraft_mass_flux_pos", "pos"),
    ("convective_cloud_cover", "samfdeepcnv", "convective_cloud_cover_pos", "pos"),
    ("vertical_turbulent_kinetic_energy_at_interface", "satmedmfvdifq", "tkeh_floor", "tkeh_floor"),
    ("critical_relative_humidity", "surface", "crh_clamp_lo", "le_zero"),
    ("critical_relative_humidity", "surface", "crh_clamp_hi", "ge_one"),
    ("atmosphere_momentum_diffusivity_due_to_nonorographic_gravity_wave_drag", "ugwpv1_gsldrag", "gwd_kdis_pos", "pos"),
)

#: Exact SA-TKE-EDMF interface TKE floor (1e-9; never adds an arbitrary epsilon above the floor).
_TKEH_FLOOR = 1.0e-9
_FNV_OFFSET = np.uint64(0xCBF29CE484222325)
_FNV_PRIME = np.uint64(0x100000001B3)


def _to_host(arr) -> np.ndarray:
    if hasattr(arr, "get"):
        return arr.get()
    return np.asarray(arr)


def pack_level_mask(mask: np.ndarray) -> np.ndarray:
    """Pack a boolean mask of shape ``(..., ncol)`` along all leading axes into lossless ``uint64`` bitwords of
    shape ``(nwords, ncol)`` (or 1D ``(ncol,)`` when already 1D)."""
    m = np.asarray(mask, dtype=np.bool_)
    if m.ndim == 1:
        return m.copy()
    ncol = int(m.shape[-1])
    flat = m.reshape(-1, ncol)
    n_bits = int(flat.shape[0])
    n_words = (n_bits + 63) // 64
    out = np.zeros((n_words, ncol), dtype=np.uint64)
    for w in range(n_words):
        lo = w * 64
        hi = min(n_bits, lo + 64)
        chunk = flat[lo:hi].astype(np.uint64)
        shifts = np.arange(hi - lo, dtype=np.uint64)[:, None]
        out[w] = np.bitwise_or.reduce(chunk << shifts, axis=0)
    return out


def _hash_column_matrix(
    mat: np.ndarray,
    n_tile: int,
    *,
    col_axis: int = -1,
    col_counts: np.ndarray | None = None,
    bit_counts: bool = False,
) -> np.ndarray:
    """Vectorized 64-bit FNV-1a digest of each column in a TEMPO branch/index tile array.

    Columns are taken strictly along ``col_axis`` (default ``-1``, matching ``TempoGfsTwin.record``'s native
    ``(n_events, n_cols)`` layout); axis-0 is NEVER guessed when ``col_axis == -1``. When ``col_counts`` is
    provided (e.g. ``counts[:, 1]`` for branch bits or ``counts[:, 2]`` for integer events), the exact per-column
    event count is hashed together with ``events[:count]`` so an appended zero-valued event is never confused with
    zero padding while remaining invariant to tile height growth."""
    a = np.asarray(mat)
    if a.ndim == 1:
        if int(a.shape[0]) != n_tile:
            raise ValueError(f"TEMPO branch log 1D shape {a.shape} does not match tile width {n_tile}")
        rows = a.reshape(1, n_tile)
    else:
        ax = col_axis if col_axis >= 0 else a.ndim + col_axis
        if ax < 0 or ax >= a.ndim or int(a.shape[ax]) != n_tile:
            raise ValueError(f"TEMPO branch log shape {a.shape} axis {col_axis} does not match tile width {n_tile}")
        moved = np.moveaxis(a, ax, -1)
        rows = moved.reshape(-1, n_tile)
    if rows.dtype == np.uint64:
        words = rows
    elif rows.dtype.itemsize in (1, 2, 4):
        words = rows.astype(np.uint64, copy=False)
    else:
        words = np.frombuffer(np.ascontiguousarray(rows).tobytes(), dtype=np.uint64).reshape(-1, n_tile)
    h = np.full(n_tile, _FNV_OFFSET, dtype=np.uint64)
    if n_tile == 0:
        return h
    if col_counts is not None:
        cnt = np.asarray(col_counts, dtype=np.int64).reshape(-1)
        if cnt.size < n_tile:
            raise ValueError(f"TEMPO col_counts length {cnt.size} < tile width {n_tile}")
        cnt = np.maximum(cnt[:n_tile], 0)
        with np.errstate(over="ignore"):
            h = (h ^ cnt.astype(np.uint64)) * _FNV_PRIME
        if words.shape[0] == 0:
            return h
        if bit_counts:
            n_keep = np.minimum((cnt + 31) // 32, words.shape[0])
            rem_bits = cnt % 32
        else:
            n_keep = np.minimum(cnt, words.shape[0])
            rem_bits = None
        with np.errstate(over="ignore"):
            for r in range(words.shape[0]):
                active = r < n_keep
                if not np.any(active):
                    break
                w_r = words[r, active].copy()
                if rem_bits is not None:
                    last_word = (r == n_keep[active] - 1) & (rem_bits[active] != 0)
                    if np.any(last_word):
                        masks = (np.uint64(1) << rem_bits[active][last_word].astype(np.uint64)) - np.uint64(1)
                        w_r[last_word] &= masks
                h[active] = (h[active] ^ w_r) * _FNV_PRIME
        return h
    # Without per-column counts, hash the exact row count AND every raw row (NO trailing-zero trimming)
    # so an appended zero-valued event or tile height change is never silently missed.
    with np.errstate(over="ignore"):
        h = (h ^ np.uint64(words.shape[0])) * _FNV_PRIME
        for r in range(words.shape[0]):
            h = (h ^ words[r]) * _FNV_PRIME
    return h


class BranchRecord:
    """Discrete forward branch records collected across steps of one nudged window forward.

    Each entry is keyed by ``(step, scheme, switch)`` and stores a host NumPy array whose last axis has length
    ``ncol`` (either ``(ncol,)`` or ``(nwords, ncol)``). Two records are compared strictly by bitwise inequality.
    """

    def __init__(self, ncol: int | None = None):
        self.ncol: int | None = int(ncol) if ncol is not None else None
        self.entries: dict[tuple[int, str, str], np.ndarray] = {}
        self.recorded: dict[tuple[int, str, str], np.ndarray] = {}

    def set_array(self, step: int, scheme: str, switch: str, arr: np.ndarray) -> None:
        a = np.asarray(arr)
        if self.ncol is None:
            self.ncol = int(a.shape[-1])
        key = (int(step), str(scheme), str(switch))
        self.entries[key] = a.copy()
        self.recorded[key] = np.ones(int(a.shape[-1]), dtype=np.bool_)

    def _put_chunk(self, step: int, scheme: str, switch: str, sl: slice, ncol: int, chunk: np.ndarray) -> None:
        if self.ncol is None:
            self.ncol = int(ncol)
        key = (int(step), str(scheme), str(switch))
        a = np.asarray(chunk)
        if key not in self.entries:
            self.entries[key] = np.zeros(a.shape[:-1] + (int(ncol),), dtype=a.dtype)
            self.recorded[key] = np.zeros(int(ncol), dtype=np.bool_)
        self.entries[key][..., sl] = a
        self.recorded[key][sl] = True

    def record_phase1_chunk(self, step: int, sl: slice, ncol: int, fields: dict[str, Any]) -> None:
        """Capture Phase-1 discrete branch indicators from the GFS pool after one chunk's forward step."""
        width = int(sl.stop - sl.start)
        for pool_name, scheme, switch in PHASE1_INT_SWITCHES:
            if pool_name not in fields:
                continue
            fv = fields[pool_name]
            if not (hasattr(fv, "shape") and fv.ndim >= 1 and int(fv.shape[-1]) == width):
                continue
            arr = _to_host(fv)
            if arr.dtype.kind == "f":
                arr = np.rint(arr).astype(np.int32)
            else:
                arr = arr.astype(np.int32, copy=False)
            self._put_chunk(step, scheme, switch, sl, ncol, arr)

        for pool_name, scheme, switch, mode in PHASE1_MASK_SWITCHES:
            if pool_name not in fields:
                continue
            fv = fields[pool_name]
            if not (hasattr(fv, "shape") and fv.ndim >= 1 and int(fv.shape[-1]) == width):
                continue
            arr = _to_host(fv)
            if mode == "pos":
                mask = arr > 0.0
            elif mode == "tkeh_floor":
                mask = arr <= _TKEH_FLOOR
            elif mode == "le_zero":
                mask = arr <= 0.0
            elif mode == "ge_one":
                mask = arr >= 1.0
            else:
                continue
            self._put_chunk(step, scheme, switch, sl, ncol, pack_level_mask(mask))

        for pool_name, fv in fields.items():
            if "richardson" not in pool_name.lower():
                continue
            if hasattr(fv, "shape") and fv.ndim >= 1 and int(fv.shape[-1]) == width:
                mask = _to_host(fv) < 0.0
                self._put_chunk(step, "surface", f"rb_neg_{pool_name}", sl, ncol, pack_level_mask(mask))

    def record_dycore_step(self, step: int, scalars: Any, scalar_names: tuple[str, ...] | list[str]) -> None:
        """Capture fct_finish zero-floor hits (scalars <= 0) per transported species after one dynamics step."""
        sc = _to_host(scalars)
        if sc.ndim != 3:
            return
        for i, name in enumerate(scalar_names):
            if i < sc.shape[0]:
                self.set_array(step, "mpas_dycore", f"fct_floor_{name}", pack_level_mask(sc[i] <= 0.0))

    def set_array_masked(self, step: int, scheme: str, switch: str, arr: np.ndarray, recorded_mask: np.ndarray) -> None:
        a = np.asarray(arr)
        rec_m = np.asarray(recorded_mask, dtype=np.bool_).reshape(-1)
        if self.ncol is None:
            self.ncol = int(a.shape[-1])
        key = (int(step), str(scheme), str(switch))
        self.entries[key] = a.copy()
        self.recorded[key] = rec_m.copy()

    def copy_step_entries(self, step: int) -> dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]:
        st = int(step)
        return {
            k: (v.copy(), self.recorded[k].copy())
            for k, v in self.entries.items()
            if k[0] == st
        }

    def restore_step_entries(self, saved: dict[tuple[int, str, str], tuple[np.ndarray, np.ndarray]]) -> None:
        for k, (v, r) in saved.items():
            if self.ncol is None:
                self.ncol = int(v.shape[-1])
            self.entries[k] = v.copy()
            self.recorded[k] = r.copy()

    def record_tempo_step(self, step: int, rec: dict[str, Any], ncol: int, tile: int, *, col_axis: int = -1) -> None:
        """Capture TempoPhase2 forward branch logs (br, il) separately and moist_physics_finish clamp (inside)."""
        ncol_i = int(ncol)
        logs = rec.get("logs")
        if logs:
            n_sub = len(logs)
            dig_br = np.zeros((n_sub, ncol_i), dtype=np.uint64)
            dig_il = np.zeros((n_sub, ncol_i), dtype=np.uint64)
            rec_br = np.zeros((n_sub, ncol_i), dtype=np.bool_)
            rec_il = np.zeros((n_sub, ncol_i), dtype=np.bool_)
            for si, sub_logs in enumerate(logs):
                if not sub_logs:
                    continue
                for ti, tl in enumerate(sub_logs):
                    c0 = int(tl["col_start"]) if ("col_start" in tl and tl["col_start"] is not None) else (ti * int(tile))
                    if c0 < 0 or c0 >= ncol_i:
                        continue
                    br_raw = _to_host(tl["br"]) if "br" in tl and tl["br"] is not None else None
                    il_raw = _to_host(tl["il"]) if "il" in tl and tl["il"] is not None else None
                    tl_ax = int(tl.get("col_axis", col_axis))
                    n_step = min(int(tile), ncol_i - c0)
                    def _tw(arr):
                        if arr is None or arr.ndim == 0:
                            return 0
                        if arr.ndim == 1:
                            return min(int(arr.shape[0]), n_step)
                        ax = tl_ax if tl_ax >= 0 else arr.ndim + tl_ax
                        if ax < 0 or ax >= arr.ndim:
                            return 0
                        return min(int(arr.shape[ax]), n_step)
                    nb = _tw(br_raw)
                    ni = _tw(il_raw)
                    cnt_raw = _to_host(tl["counts"]) if ("counts" in tl and tl["counts"] is not None) else None
                    br_cnt = (_to_host(tl["n_br"]) if ("n_br" in tl and tl["n_br"] is not None)
                              else (cnt_raw[:, 1] if (cnt_raw is not None and cnt_raw.ndim == 2 and cnt_raw.shape[1] >= 3) else None))
                    il_cnt = (_to_host(tl["n_il"]) if ("n_il" in tl and tl["n_il"] is not None)
                              else (cnt_raw[:, 2] if (cnt_raw is not None and cnt_raw.ndim == 2 and cnt_raw.shape[1] >= 3) else None))
                    if br_raw is not None and nb > 0:
                        dig_br[si, c0:c0 + nb] = _hash_column_matrix(
                            br_raw, nb, col_axis=tl_ax, col_counts=br_cnt, bit_counts=(br_cnt is not None and "n_br" not in tl),
                        )
                        rec_br[si, c0:c0 + nb] = True
                    if il_raw is not None and ni > 0:
                        dig_il[si, c0:c0 + ni] = _hash_column_matrix(
                            il_raw, ni, col_axis=tl_ax, col_counts=il_cnt, bit_counts=False,
                        )
                        rec_il[si, c0:c0 + ni] = True
            # A column is recorded only if EVERY substep recorded it; omitted columns stay False -> marked changed
            self.set_array_masked(step, "mp_tempo", "branches_br", dig_br, np.all(rec_br, axis=0))
            self.set_array_masked(step, "mp_tempo", "indices_il", dig_il, np.all(rec_il, axis=0))
        inside = rec.get("inside")
        if inside is not None:
            ins_h = _to_host(inside)
            packed = pack_level_mask(ins_h)
            w_in = int(packed.shape[-1])
            if w_in == ncol_i:
                self.set_array(step, "mp_tempo", "theta_clamp", packed)
            else:
                buf = np.zeros(packed.shape[:-1] + (ncol_i,), dtype=packed.dtype)
                rec_m = np.zeros(ncol_i, dtype=np.bool_)
                n_copy = min(w_in, ncol_i)
                buf[..., :n_copy] = packed[..., :n_copy]
                rec_m[:n_copy] = True
                self.set_array_masked(step, "mp_tempo", "theta_clamp", buf, rec_m)


def incomplete_diff(region_cells: np.ndarray, switch: str = "missing_branch_record") -> dict[str, Any]:
    """Conservative diff when a forward failed to emit a branch record: every region column is marked changed
    (never silently returning 0 changed columns)."""
    cells = np.asarray(region_cells, dtype=np.int64).reshape(-1)
    m = int(cells.size)
    all_cells = [int(c) for c in cells]
    return {
        "total_columns": m,
        "smooth_count": 0,
        "changed_count": m,
        "changed_fraction": 1.0 if m else 0.0,
        "changed_local_mask": np.ones(m, dtype=np.bool_),
        "changed_cells": all_cells,
        "by_scheme": {
            "incomplete": {
                "count": m,
                "cells": all_cells,
                "by_switch": {
                    switch: {
                        "count": m,
                        "cells": all_cells,
                        "by_step": {"-1": m},
                        "by_step_cells": {"-1": all_cells},
                    }
                },
            }
        } if m else {},
    }


def diff_records(rec_plus: BranchRecord, rec_minus: BranchRecord, region_cells: np.ndarray) -> dict[str, Any]:
    """Compare the forward branch records of +h and -h strictly by discrete equality on ``region_cells``.

    Never inspects gradients, measures, or finite-difference mismatches. Keys present in only one record (disjoint
    or incomplete records) mark ALL region columns as changed rather than silently yielding 0 changes.
    """
    cells = np.asarray(region_cells, dtype=np.int64).reshape(-1)
    m = int(cells.size)
    if not rec_plus.entries or not rec_minus.entries:
        return incomplete_diff(cells, "empty_branch_record")

    union = np.zeros(m, dtype=np.bool_)
    by_scheme_masks: dict[str, np.ndarray] = {}
    by_switch_masks: dict[tuple[str, str], np.ndarray] = {}
    by_switch_steps: dict[tuple[str, str], dict[int, list[int]]] = {}

    all_keys = sorted(set(rec_plus.entries) | set(rec_minus.entries))
    for key in all_keys:
        step, scheme, switch = key
        in_p = key in rec_plus.entries
        in_m = key in rec_minus.entries
        if not (in_p and in_m):
            # Missing or disjoint key between +h and -h: conservative full-region change
            diff = np.ones(m, dtype=np.bool_)
            sw_name = f"{switch}_missing_record"
        else:
            ap_raw = rec_plus.entries[key]
            am_raw = rec_minus.entries[key]
            if ap_raw.shape != am_raw.shape:
                diff = np.ones(m, dtype=np.bool_)
                sw_name = f"{switch}_shape_mismatch"
            else:
                ap = ap_raw[..., cells]
                am = am_raw[..., cells]
                diff = ap != am
                if diff.ndim > 1:
                    diff = np.any(diff, axis=tuple(range(diff.ndim - 1)))
                rp_rec = rec_plus.recorded.get(key)
                rm_rec = rec_minus.recorded.get(key)
                if rp_rec is not None:
                    diff = diff | (~rp_rec[cells])
                if rm_rec is not None:
                    diff = diff | (~rm_rec[cells])
                sw_name = switch
        cnt = int(np.count_nonzero(diff))
        if cnt == 0:
            continue
        union |= diff
        if scheme not in by_scheme_masks:
            by_scheme_masks[scheme] = np.zeros(m, dtype=np.bool_)
        by_scheme_masks[scheme] |= diff
        sk = (scheme, sw_name)
        if sk not in by_switch_masks:
            by_switch_masks[sk] = np.zeros(m, dtype=np.bool_)
            by_switch_steps[sk] = {}
        by_switch_masks[sk] |= diff
        by_switch_steps[sk][int(step)] = [int(cells[i]) for i in np.flatnonzero(diff)]

    by_scheme: dict[str, Any] = {}
    for scheme in sorted(by_scheme_masks):
        smask = by_scheme_masks[scheme]
        switches: dict[str, Any] = {}
        for (sc, sw), wmask in sorted(by_switch_masks.items()):
            if sc != scheme:
                continue
            switches[sw] = {
                "count": int(np.count_nonzero(wmask)),
                "cells": [int(cells[i]) for i in np.flatnonzero(wmask)],
                "by_step": {str(st): len(c) for st, c in sorted(by_switch_steps[(sc, sw)].items())},
                "by_step_cells": {str(st): list(c) for st, c in sorted(by_switch_steps[(sc, sw)].items())},
            }
        by_scheme[scheme] = {
            "count": int(np.count_nonzero(smask)),
            "cells": [int(cells[i]) for i in np.flatnonzero(smask)],
            "by_switch": switches,
        }

    k_changed = int(np.count_nonzero(union))
    return {
        "total_columns": m,
        "smooth_count": m - k_changed,
        "changed_count": k_changed,
        "changed_fraction": float(k_changed / m) if m else 0.0,
        "changed_local_mask": union,
        "changed_cells": [int(cells[i]) for i in np.flatnonzero(union)],
        "by_scheme": by_scheme,
    }


def merge_diffs(diffs_by_size: list[tuple[float, dict[str, Any]]], region_cells: np.ndarray) -> dict[str, Any]:
    """Union per-size forward branch diffs across ALL ladder sizes, keeping per-size and per-scheme/switch breakdowns."""
    cells = np.asarray(region_cells, dtype=np.int64).reshape(-1)
    cell_to_local = {int(c): i for i, c in enumerate(cells)}
    m = int(cells.size)
    union = np.zeros(m, dtype=np.bool_)
    scheme_masks: dict[str, np.ndarray] = {}
    switch_masks: dict[tuple[str, str], np.ndarray] = {}
    switch_steps: dict[tuple[str, str], dict[str, set[int]]] = {}
    by_size = []

    for h, d in diffs_by_size:
        mask = np.asarray(d["changed_local_mask"], dtype=np.bool_)
        union |= mask
        by_size.append({
            "h": float(h),
            "changed_count": int(d["changed_count"]),
            "changed_fraction": float(d["changed_fraction"]),
            "changed_cells": list(d["changed_cells"]),
            "by_scheme": {sc: int(info["count"]) for sc, info in d["by_scheme"].items()},
        })
        for scheme, sinfo in d["by_scheme"].items():
            if scheme not in scheme_masks:
                scheme_masks[scheme] = np.zeros(m, dtype=np.bool_)
            for c in sinfo["cells"]:
                if c in cell_to_local:
                    scheme_masks[scheme][cell_to_local[c]] = True
            for sw, winfo in sinfo["by_switch"].items():
                sk = (scheme, sw)
                if sk not in switch_masks:
                    switch_masks[sk] = np.zeros(m, dtype=np.bool_)
                    switch_steps[sk] = {}
                for c in winfo["cells"]:
                    if c in cell_to_local:
                        switch_masks[sk][cell_to_local[c]] = True
                step_cells_map = winfo.get("by_step_cells")
                if step_cells_map:
                    for st_s, clist in step_cells_map.items():
                        if clist:
                            switch_steps[sk].setdefault(st_s, set()).update(clist)
                else:
                    for st_s, cnt in winfo.get("by_step", {}).items():
                        if cnt > 0:
                            switch_steps[sk].setdefault(st_s, set()).update(winfo["cells"])

    by_scheme: dict[str, Any] = {}
    for scheme in sorted(scheme_masks):
        smask = scheme_masks[scheme]
        switches = {}
        for (sc, sw), wmask in sorted(switch_masks.items()):
            if sc != scheme:
                continue
            switches[sw] = {
                "count": int(np.count_nonzero(wmask)),
                "cells": [int(cells[i]) for i in np.flatnonzero(wmask)],
                "by_step": {st_s: len(cset) for st_s, cset in sorted(switch_steps[(sc, sw)].items())},
            }
        by_scheme[scheme] = {
            "count": int(np.count_nonzero(smask)),
            "cells": [int(cells[i]) for i in np.flatnonzero(smask)],
            "by_switch": switches,
        }

    k_changed = int(np.count_nonzero(union))
    return {
        "total_columns": m,
        "smooth_count": m - k_changed,
        "changed_count": k_changed,
        "changed_fraction": float(k_changed / m) if m else 0.0,
        "changed_local_mask": union,
        "changed_cells": [int(cells[i]) for i in np.flatnonzero(union)],
        "by_scheme": by_scheme,
        "by_size": by_size,
    }
