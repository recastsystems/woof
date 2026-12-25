"""Global continuation decisions shared by resident and slab rebuilds."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RelocationContinuation:
    captured: dict
    plan: object
    statics_verdict: dict
    fill: object
    land: dict
    #: The parent land interpolator's receipt on a move with no overlap
    #: (``fill`` is then ``None``: there are no donor columns).
    parent_land_receipt: dict | None = None
    #: The parent's columns on the ground the nest reached (moved_ground.ParentGround), None where the route has none.
    ground: object = None
    #: The other per-column driver fields on the new footprint (moved_ground.MovedColumns).
    columns: object = None

    @property
    def new_placement(self) -> bool:
        return bool(getattr(self.plan, "disjoint", False))


#: The overlap-statics verdict of a move that shares no ground.  ``pass``
#: is ``None``: the equality is defined only on shared cells, so it was
#: not evaluated, and it must not read as a pass.
NEW_PLACEMENT_STATICS_VERDICT = {
    "fields": {}, "compared_cells": 0, "mismatched_fields": {},
    "within_one_ulp": {}, "pass": None,
    "reason": "no overlap: no shared ground to compare statics on",
}


def stage_relocation_continuation(captured, new_dc, static, *, plan=None, parent_node=None,
                                  parent_land=None, parent_ground=None):
    """Shift on the full domain; new ground takes the parent's columns of the same kind.

    ``parent_ground(new)`` builds the parent's side for the cells the nest
    did not hold before (woof.ingest.moved_ground).  Where the parent has
    no cell of the kind, or does not hold the field, the nearest old column
    of the same class stands in.

    The result may be sliced for bounded device construction afterwards.
    Choosing donors separately within slabs would change scientific fill at
    slab boundaries, so no window enters this operation.

    A plan with NO OVERLAP is a new placement of the nest: there is no
    shared ground to assert statics on and no donor column to fill from, so
    the land state comes from the live parent as it does for a newborn nest
    -- ``parent_land()``, the route's masked surface interpolator
    (:func:`woof.ingest.nest_spawn_init.spawn_land_state_from_parent`),
    which is also what WRF runs on every moving nest's leading edge -- and
    the ocean columns from the parent as on an overlap move's fresh strip.
    """
    from woof.core.nest_relocation import Placement, RelocationRefusal, plan_relocation
    from woof.ingest.relocation_init import (
        donor_fill_plan, overlap_mask_for_plan, overlap_statics_mismatches)

    if captured is None or captured["grid_id"] != int(new_dc.grid_id):
        raise RelocationRefusal(
            "RealRelocationChildPreparer.__call__ without a matching "
            "capture_outgoing: the runner drives both seams, and a "
            "rebuild that never saw the outgoing child has no land "
            "state to move")
    if static is None:
        raise RelocationRefusal(
            "the relocation initializer produced no static fields; "
            "the real-data route requires footprint-rebuilt statics")
    cfg = new_dc.run
    # Descendants can move in ground coordinates without changing their
    # placement relative to their parent. The route's override is authority.
    if plan is None:
        plan = plan_relocation(
            placement_from=Placement(
                grid_id=captured["grid_id"],
                i_parent_start=captured["i_parent_start"],
                j_parent_start=captured["j_parent_start"]),
            placement_to=Placement(
                grid_id=int(new_dc.grid_id),
                i_parent_start=int(new_dc.i_parent_start),
                j_parent_start=int(new_dc.j_parent_start), generation=1),
            parent_grid_ratio=int(new_dc.parent_grid_ratio),
            child_nx=int(cfg.nx), child_ny=int(cfg.ny))
    if plan.disjoint:
        return _stage_new_placement(captured, new_dc, static, plan,
                                    parent_node, parent_land, parent_ground)
    if captured["static_fields"] is None:
        raise RelocationRefusal(
            "the outgoing child's statics are not on record, so the "
            "overlap-statics equality cannot be asserted; a move "
            "whose essential claim cannot be checked is refused")
    verdict = overlap_statics_mismatches(captured["static_fields"], static, plan)
    if not verdict["pass"]:
        raise RelocationRefusal(
            "footprint-rebuilt statics differ from the outgoing "
            "child's on shared ground beyond one-ulp rounding; "
            "transplanting would combine the carried "
            "state with different land-surface statics: "
            f"{verdict['mismatched_fields'] or verdict}")
    # Resident forecasts already own a CUDA context. Keep nearest-donor
    # search there; the old pairwise CPU search stalled every ocean move.
    from woof.core.physics_continuation import _array_module
    new_cells = ~overlap_mask_for_plan(plan, (cfg.ny, cfg.nx))
    # The nest's own outermost cells are held to the parent's edge: their
    # ground saw another sky than the nest's.  Inside the new footprint they
    # take the parent's columns too, or a line of them stays behind.
    from woof.core.physics_continuation import _old_ring_inside, accumulation_ring
    edge = _old_ring_inside((cfg.ny, cfg.nx), plan.window((cfg.ny, cfg.nx)), accumulation_ring(cfg))
    ground = None if parent_ground is None else parent_ground(new_cells | edge)
    device = captured.get("device", False) or any(
        hasattr(value, "__cuda_array_interface__")
        for value in captured.get("continuation", {}).values())
    fill = donor_fill_plan(overlap_mask=~new_cells,
                           landmask=np.asarray(static["LANDMASK"]), device=device)
    # Ocean profiles on newly exposed water come from the live parent.
    # The overlap retains the outgoing child bit for bit, including its wake.
    parent_ocean = _parent_ocean(captured, new_dc, static, parent_node)
    moved = {}
    for name, old in captured["fields"].items():
        window = plan.window(old.shape)
        if window is None:
            continue
        (dst_j, src_j), (dst_i, src_i) = window
        xp = _array_module(old)
        if name in parent_ocean:
            staged = xp.asarray(parent_ocean[name], dtype=old.dtype).copy()
            if staged.shape != old.shape:
                raise RelocationRefusal("parent and child PWP must use the same ocean layers")
            staged[..., dst_j, dst_i] = old[..., src_j, src_i]
            moved[name] = staged
        else:
            staged = xp.zeros_like(old)
            staged[..., dst_j, dst_i] = old[..., src_j, src_i]
            moved[name] = fill.apply(staged)
            if ground is not None:
                ground.fill(name, moved[name])
    from woof.ingest.moved_ground import MovedColumns
    return RelocationContinuation(
        captured, plan, verdict, fill, moved, ground=ground,
        columns=MovedColumns(captured.get("columns") or {}, plan, fill, ground, new_cells))


def _parent_ocean(captured, new_dc, static, parent_node):
    """The live parent's ocean columns at the new footprint, or ``{}``."""
    from woof.core.nest_relocation import RelocationRefusal
    from woof.ingest.relocation_init import PWP_CONTINUATION_FIELDS

    ocean = set(captured["fields"]) & set(PWP_CONTINUATION_FIELDS)
    if not ocean:
        return {}
    if ocean != set(PWP_CONTINUATION_FIELDS):
        raise RelocationRefusal("moving PWP requires the outgoing child's complete ocean state")
    from woof.ocean.mixed_layer.nest import parent_columns
    driver = getattr(getattr(parent_node, "state", None), "physics", None)
    if driver is None or not ocean <= set(driver.fields):
        raise RelocationRefusal("moving PWP needs the live parent's complete ocean state")
    return parent_columns(driver.fields, new_dc, np.asarray(static["LANDMASK"]))


def _stage_new_placement(captured, new_dc, static, plan, parent_node,
                         parent_land, parent_ground=None):
    """The land state of a move with no overlap: all of it from the parent.

    Nothing of the outgoing child's land state is on the new ground, so
    nothing of it is used: the masked parent interpolation fills every
    column (the newborn-nest rule), the ocean columns come from the parent
    (the overlap move's fresh-strip rule, on the whole footprint), and a
    field the interpolator does not produce takes the rebuilt driver's
    cold-start value, as it does on a newborn.
    """
    from woof.core.nest_relocation import RelocationRefusal

    if parent_land is None:
        raise RelocationRefusal(
            "a move with no overlap fills the child's land state from its "
            "parent, and this route supplied no parent land interpolator "
            "(parent_land); a rebuild with neither the outgoing child's "
            "ground nor the parent's has no soil, snow or skin state")
    interpolated = parent_land()
    land = dict(interpolated["fields"])
    from woof.ingest.moved_ground import MovedColumns
    new_cells = np.ones((int(new_dc.run.ny), int(new_dc.run.nx)), bool)
    ground = None if parent_ground is None else parent_ground(new_cells)
    for name in land if ground is not None else ():
        land[name] = np.array(land[name])
        ground.fill(name, land[name])
    from woof.core.physics_continuation import _array_module
    for name, value in _parent_ocean(captured, new_dc, static, parent_node).items():
        old = captured["fields"][name]
        staged = _array_module(old).asarray(value, dtype=old.dtype).copy()
        if staged.shape != old.shape:
            raise RelocationRefusal("parent and child PWP must use the same ocean layers")
        land[name] = staged
    return RelocationContinuation(
        captured, plan, dict(NEW_PLACEMENT_STATICS_VERDICT), None, land,
        parent_land_receipt=interpolated.get("receipt"), ground=ground,
        columns=MovedColumns(captured.get("columns") or {}, plan, None, ground, new_cells))
