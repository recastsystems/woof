"""CPU contracts for the host-staged relocation transplant.

The claims, each tested in both directions where a direction exists:

1. EQUIVALENCE -- a relocation staged through host memory produces a
   child bitwise identical to the in-device transplant, field for field,
   because D2H and H2D are byte transports.  Checked for a real move and
   for the null move (the calibration point).
2. RESIDENCY ORDER -- under host staging the outgoing child's arrays are
   FREED before the incoming child's initializer runs, which is the
   structural half of the "peak stays at ~one child" claim (the measured
   half is the GPU test's pool samples).  Proved with weakrefs that must
   be dead inside the initializer, plus a negative control: the in-device
   staging keeps them alive at the same instant.
3. STATICS SURVIVE -- static fields are not in the transplant inventory,
   so an initializer that rebuilds footprint-parametric statics keeps
   them: after the move the child's statics are the initializer's,
   bitwise, and on the overlap they equal the outgoing child's (same
   source, same ground -- the 2026-08-06 statics-on-move requirement's
   overlap claim, asserted rather than assumed).
4. PROVENANCE -- every receipt names the initializer and its statics
   provenance; a custom initializer that states none refuses.
"""

from __future__ import annotations

import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import requires_gpu

from woof.core.nest_relocation import (
    PARENT_INTERPOLATED_STATICS_FALLBACK, HostStateSnapshot,
    RelocationRefusal, relocate_child, release_state_arrays,
    snapshot_state_to_host, transplant_overlap, plan_relocation, Placement)

NZ = 2

#: The state inventory the CPU fakes carry (a representative slice of the
#: serialized contract: every stagger, a 2-D field, a scalar tracer).
_FIELDS = ("u", "v", "w", "thp", "php", "mup", "qv")
_SEEDS = ("u0", "v0", "w0", "thp0", "php0", "mup0", "qv0")


def _scaffold():
    from woof.verify.cases.nest_ideal_r3 import load_scaffold

    return load_scaffold()


def _shapes(nx, ny):
    return {
        "u": (NZ, ny, nx + 1), "v": (NZ, ny + 1, nx), "w": (NZ + 1, ny, nx),
        "thp": (NZ, ny, nx), "php": (NZ + 1, ny, nx), "mup": (ny, nx),
        "qv": (NZ, ny, nx),
    }


def _ramp_state(nx, ny, *, offset=0.0, statics=None, with_seeds=False):
    state = SimpleNamespace()
    for index, (name, shape) in enumerate(_shapes(nx, ny).items()):
        count = int(np.prod(shape))
        base = np.arange(count, dtype=np.float32).reshape(shape)
        setattr(state, name,
                base + np.float32(offset) + np.float32(1000 * index))
    if with_seeds:
        for name in _SEEDS:
            shape = _shapes(nx, ny)[name[:-1]]
            setattr(state, name, np.zeros(shape, dtype=np.float32))
    if statics is not None:
        state.pb = statics
    return state


def _footprint_statics(parent_plane, dc):
    """Footprint-parametric statics: nearest-donor pickup off one source.

    The same absolute ground always samples the same source cell, which
    is exactly the property a real per-footprint static rebuild (30s
    baseline / [static.highres]) has, and the property the overlap claim
    rests on.
    """
    ratio = int(dc.parent_grid_ratio)
    nx, ny = int(dc.run.nx), int(dc.run.ny)
    ci = (dc.i_parent_start - 1) + np.arange(nx) // ratio
    cj = (dc.j_parent_start - 1) + np.arange(ny) // ratio
    return parent_plane[np.ix_(cj, ci)].astype(np.float32)


def _cpu_tree():
    exp = _scaffold()
    root_dc, child_dc = exp.domains
    pnx, pny = int(root_dc.run.nx), int(root_dc.run.ny)
    parent_plane = np.arange(pny * pnx, dtype=np.float32).reshape(pny, pnx)
    # The parent carries a (tiny) slice of the serialized contract so the
    # DEFAULT state digest (live_state_sha256) can witness it unchanged
    # when a caller does not inject one -- the runner tests rely on that.
    parent = SimpleNamespace(
        cfg=root_dc,
        state=SimpleNamespace(
            u=np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4),
            thp=np.ones((2, 3, 3), dtype=np.float32)),
        clock=SimpleNamespace(ticks=0), children=[])
    child_state = _ramp_state(
        child_dc.run.nx, child_dc.run.ny,
        statics=_footprint_statics(parent_plane, child_dc))
    child = SimpleNamespace(
        cfg=child_dc, state=child_state, grid="old-grid", parent=parent,
        coupler=SimpleNamespace(
            relocate=lambda: {"rolling_tables": "INVALID"}),
        clock=SimpleNamespace(ticks=0), children=[])
    return parent_plane, parent, child


def _initializer(parent_plane, *, on_call=None):
    """A deterministic CPU stand-in for the cold-start rebuild."""

    def initialize(new_dc, parent_node, **_kwargs):
        if on_call is not None:
            on_call()
        state = _ramp_state(
            new_dc.run.nx, new_dc.run.ny, offset=5.0e5,
            statics=_footprint_statics(parent_plane, new_dc),
            with_seeds=True)
        return SimpleNamespace(state=state, grid="new-grid")

    return initialize


def _relocate(child, parent_plane, *, staging, di=1, on_call=None,
              on_before_release=None):
    return relocate_child(
        child,
        i_parent_start=int(child.cfg.i_parent_start) + di,
        j_parent_start=int(child.cfg.j_parent_start),
        initializer=_initializer(parent_plane, on_call=on_call),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest",
        staging=staging, on_before_release=on_before_release)


# ---------------------------------------------------------------------------
# Snapshot semantics
# ---------------------------------------------------------------------------

def test_snapshot_is_bitwise_and_deep():
    state = _ramp_state(12, 12)
    snapshot = snapshot_state_to_host(state, _FIELDS)
    assert isinstance(snapshot, HostStateSnapshot)
    assert snapshot.field_names == tuple(sorted(_FIELDS))
    assert snapshot.nbytes == sum(
        getattr(state, name).nbytes for name in _FIELDS)
    for name in _FIELDS:
        assert np.array_equal(
            getattr(snapshot, name).view(np.uint32),
            getattr(state, name).view(np.uint32)), name
    # Deep: mutating the source cannot reach the snapshot.
    state.thp[...] = -1.0
    assert not np.array_equal(snapshot.thp, state.thp)
    # Absent fields are absent attributes, the transplant's skip contract.
    assert getattr(snapshot, "qh", None) is None


def test_release_drops_every_array_and_counts_them():
    state = _ramp_state(12, 12)
    state.physics = SimpleNamespace(name="driver")
    receipt = release_state_arrays(state)
    assert receipt["host_arrays"] == len(_FIELDS)
    assert receipt["owned_device_arrays"] == 0
    assert receipt["owned_device_bytes"] == 0
    assert all(getattr(state, name) is None for name in _FIELDS)
    assert state.physics is None


def test_transplant_from_snapshot_equals_transplant_from_live_source():
    exp = _scaffold()
    child_dc = exp.domains[1]
    plan = plan_relocation(
        placement_from=Placement(grid_id=2, i_parent_start=10,
                                 j_parent_start=10),
        placement_to=Placement(grid_id=2, i_parent_start=12,
                               j_parent_start=10, generation=1),
        parent_grid_ratio=child_dc.parent_grid_ratio,
        child_nx=24, child_ny=24)
    source = _ramp_state(24, 24)
    live_target = _ramp_state(24, 24, offset=7777.0)
    staged_target = _ramp_state(24, 24, offset=7777.0)
    transplant_overlap(source_state=source, target_state=live_target,
                       plan=plan, attrs=_FIELDS)
    snapshot = snapshot_state_to_host(source, _FIELDS)
    transplant_overlap(source_state=snapshot, target_state=staged_target,
                       plan=plan, attrs=_FIELDS)
    for name in _FIELDS:
        assert np.array_equal(
            getattr(live_target, name).view(np.uint32),
            getattr(staged_target, name).view(np.uint32)), name


# ---------------------------------------------------------------------------
# The full primitive, host-staged, on CPU
# ---------------------------------------------------------------------------

def test_host_and_device_staging_produce_bitwise_identical_children():
    results = {}
    for staging in ("device", "host"):
        parent_plane, _parent, child = _cpu_tree()
        receipt = _relocate(child, parent_plane, staging=staging, di=1)
        results[staging] = (child.state, receipt)
    device_state, device_receipt = results["device"]
    host_state, host_receipt = results["host"]
    for name in _FIELDS + ("pb",) + _SEEDS:
        assert np.array_equal(
            getattr(device_state, name).view(np.uint32),
            getattr(host_state, name).view(np.uint32)), name
    assert device_receipt["transplant"] == host_receipt["transplant"]
    assert device_receipt["plan"] == host_receipt["plan"]
    assert host_receipt["staging"]["mode"] == "host"
    assert host_receipt["staging"]["snapshot_bytes"] > 0
    assert host_receipt["staging"]["released"]["host_arrays"] > 0
    assert device_receipt["staging"]["mode"] == "device"


def test_null_move_is_the_identity_under_host_staging():
    parent_plane, _parent, child = _cpu_tree()
    before = {name: getattr(child.state, name).copy() for name in _FIELDS}
    receipt = _relocate(child, parent_plane, staging="host", di=0)
    assert receipt["plan"]["null_move"] is True
    for name in _FIELDS:
        assert np.array_equal(
            getattr(child.state, name).view(np.uint32),
            before[name].view(np.uint32)), name


def test_host_staging_frees_the_outgoing_child_before_the_rebuild():
    parent_plane, _parent, child = _cpu_tree()
    refs = [weakref.ref(getattr(child.state, name)) for name in _FIELDS]
    events = []

    def rebuild_probe():
        gc.collect()
        events.append(("rebuild", [ref() is None for ref in refs]))

    _relocate(child, parent_plane, staging="host", di=1,
              on_call=rebuild_probe,
              on_before_release=lambda: events.append(("before_release",)))
    assert events[0] == ("before_release",)
    kind, dead = events[1]
    assert kind == "rebuild"
    assert all(dead), (
        "outgoing child arrays were still alive when the incoming child "
        "allocated; peak residency would be two children")


def test_a_caller_that_names_no_staging_frees_the_outgoing_child_first():
    """The default is the host staging, not the doubled device one.

    A caller that took the default used to hold the outgoing and the
    incoming child on the card together, with nothing pricing the second
    one, so a tree that fit could run out of memory at a move.  Driven
    through relocate_child with no ``staging`` argument at all.
    """
    parent_plane, _parent, child = _cpu_tree()
    refs = [weakref.ref(getattr(child.state, name)) for name in _FIELDS]
    dead_at_rebuild = []

    def rebuild_probe():
        gc.collect()
        dead_at_rebuild.append(all(ref() is None for ref in refs))

    receipt = relocate_child(
        child,
        i_parent_start=int(child.cfg.i_parent_start) + 1,
        j_parent_start=int(child.cfg.j_parent_start),
        initializer=_initializer(parent_plane, on_call=rebuild_probe),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest")
    assert dead_at_rebuild == [True], (
        "the default staging kept the outgoing child alive while the "
        "incoming one allocated; peak residency would be two children")
    assert receipt["staging"]["mode"] == "host"
    # Every prognostic array plus the footprint statics (pb) fell.
    assert receipt["staging"]["released"]["host_arrays"] == len(_FIELDS) + 1


def test_device_staging_keeps_the_outgoing_child_alive_at_the_rebuild():
    """The negative control: the instrument can tell the stagings apart."""
    parent_plane, _parent, child = _cpu_tree()
    refs = [weakref.ref(getattr(child.state, name)) for name in _FIELDS]
    alive_at_rebuild = []

    def rebuild_probe():
        gc.collect()
        alive_at_rebuild.append(all(ref() is not None for ref in refs))

    _relocate(child, parent_plane, staging="device", di=1,
              on_call=rebuild_probe)
    assert alive_at_rebuild == [True]


def test_on_before_release_never_fires_on_the_device_path():
    parent_plane, _parent, child = _cpu_tree()
    fired = []
    _relocate(child, parent_plane, staging="device", di=1,
              on_before_release=lambda: fired.append(True))
    assert fired == []


def test_unknown_staging_refuses():
    parent_plane, _parent, child = _cpu_tree()
    with pytest.raises(RelocationRefusal, match="staging"):
        _relocate(child, parent_plane, staging="pinned", di=1)


def test_relocating_a_child_with_children_refuses_without_a_handler():
    """A mid-tree move needs the route's statics, so it needs the seam.

    The refusal is no longer "leaf domains only" -- the mechanism exists
    -- it is "you did not tell me how to re-ground the descendants".
    """
    parent_plane, _parent, child = _cpu_tree()
    child.children = [SimpleNamespace()]
    with pytest.raises(RelocationRefusal, match="reground_descendant"):
        _relocate(child, parent_plane, staging="host", di=1)


def _grandchild(child, *, ratio, nx, ny, ips=2, jps=2):
    """A leaf hanging off ``child``, with a coupler and a live state."""
    dc = replace(child.cfg, grid_id=int(child.cfg.grid_id) + 1,
                 parent_id=int(child.cfg.grid_id), parent_grid_ratio=ratio,
                 i_parent_start=ips, j_parent_start=jps,
                 run=replace(child.cfg.run, nx=nx, ny=ny))
    node = SimpleNamespace(
        cfg=dc, state=_ramp_state(nx, ny), grid="old-grandchild-grid",
        parent=child,
        coupler=SimpleNamespace(relocate=lambda: {"rolling_tables": "INVALID"}),
        clock=SimpleNamespace(ticks=0), children=[])
    child.children = [node]
    return node


def test_mid_tree_move_regrounds_every_descendant_by_the_exact_ratio():
    """The whole claim of a moving mid-tree domain, on the CPU tree.

    A move of ``di`` cells of the MOVER'S parent is ``di * r_mover`` of
    the mover's own cells and ``di * r_mover * r_grandchild`` of the
    grandchild's -- every factor an integer, so the grandchild's ground
    displacement is a whole number of ITS cells and the transplant stays
    a pure index-space copy.  If that arithmetic is wrong the shift below
    is wrong, and a wrong shift is exactly what silently corrupts a
    forecast, so it is asserted rather than assumed.
    """
    parent_plane, _parent, child = _cpu_tree()
    ratio_child = int(child.cfg.parent_grid_ratio)
    grand = _grandchild(child, ratio=3, nx=60, ny=60)

    seen = []

    def reground(*, node, plan, delta_parent_cells):
        seen.append((int(node.cfg.grid_id), plan.shift_i, plan.shift_j,
                     delta_parent_cells))
        return {"statics": "rebuilt (test)"}

    di = 2
    receipt = relocate_child(
        child,
        i_parent_start=int(child.cfg.i_parent_start) + di,
        j_parent_start=int(child.cfg.j_parent_start),
        initializer=_initializer(parent_plane),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest", staging="host",
        reground_descendant=reground)

    # The mover moved by di parent cells = di * ratio of its own cells.
    assert receipt["plan"]["shift_child_cells"] == [di * ratio_child, 0]
    # The grandchild's ground moved the same DISTANCE, which is that many
    # of ITS cells: di * r_child * r_grandchild.
    assert seen == [(int(grand.cfg.grid_id), di * ratio_child * 3, 0,
                     (di * ratio_child, 0))]
    # Its placement inside its parent is untouched -- it rode along.
    assert int(grand.cfg.i_parent_start) == 2
    # And the receipt carries the descendant, parent-first.
    assert [d["grid_id"] for d in receipt["descendants"]] == [
        int(grand.cfg.grid_id)]
    assert receipt["descendants"][0]["reground"] == {
        "statics": "rebuilt (test)"}


@pytest.mark.parametrize("staging", ["host", "device"])
def test_a_two_way_mid_tree_move_is_not_refused_for_its_nests_base(staging):
    """Two-way feedback puts the inner nest's base under its footprint.

    The mover then no longer holds the base it was prepared with there, and
    the donor check, which compares prepared bases, stopped the forecast at
    the mover's first move.
    """
    from woof.state_serialization_contract import retain_feedback_setup

    parent_plane, _parent, child = _cpu_tree()
    _grandchild(child, ratio=3, nx=30, ny=30, ips=6, jps=6)
    retain_feedback_setup(child.state, {"pb": child.state.pb})
    child.state.pb = child.state.pb.copy()
    child.state.pb[6:14, 6:14] += np.float32(37.0)
    receipt = relocate_child(
        child, i_parent_start=int(child.cfg.i_parent_start) + 1,
        j_parent_start=int(child.cfg.j_parent_start),
        initializer=_initializer(parent_plane),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest", staging=staging,
        reground_descendant=lambda **_kwargs: {"statics": "rebuilt (test)"})
    assert receipt["donor_alignment"]["pass"] is True
    assert receipt["donor_alignment"]["fields"]["pb"]["compared_cells"] > 0


def test_leaf_move_receipt_carries_no_descendants_key():
    """A leaf receipt is byte-identical to the pre-mid-tree shape."""
    parent_plane, _parent, child = _cpu_tree()
    receipt = _relocate(child, parent_plane, staging="host", di=1)
    assert "descendants" not in receipt


def test_mid_tree_move_reinitialises_a_descendant_it_strands(capsys):
    """The mover keeps overlap; a much finer descendant may not.

    The same physical step is a larger fraction of a finer domain, so the
    disjoint test is applied per descendant and not inherited from the
    mover's own plan.  A stranded descendant used to stop the forecast
    ("off its own old ground"); it is now a new placement of THAT
    descendant: its handler is handed the disjoint plan, re-initialises it
    from its parent, and the receipt and the run log say so.  The mover,
    which kept ground, is a plain move.
    """
    parent_plane, _parent, child = _cpu_tree()
    grand = _grandchild(child, ratio=3, nx=6, ny=6)
    seen = []

    def reground(*, node, plan, delta_parent_cells):
        seen.append((int(node.cfg.grid_id), plan.disjoint))
        return {"statics": "rebuilt (test)"}

    receipt = relocate_child(
        child,
        i_parent_start=int(child.cfg.i_parent_start) + 4,
        j_parent_start=int(child.cfg.j_parent_start),
        initializer=_initializer(parent_plane),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest", staging="host",
        reground_descendant=reground)
    assert seen == [(int(grand.cfg.grid_id), True)]
    assert "new_placement" not in receipt          # the mover kept ground
    assert receipt["donor_alignment"]["pass"] is True
    (row,) = receipt["descendants"]
    assert row["new_placement"] is True
    assert row["plan"]["overlap_cells"] == 0
    out = capsys.readouterr().out
    assert (f"nest d{int(grand.cfg.grid_id):02d} re-initialised from its "
            "parent at the new placement (no overlap)") in out
    assert f"nest d{int(child.cfg.grid_id):02d} re-initialised" not in out


# ---------------------------------------------------------------------------
# A move with no overlap: a new placement of the nest (ENGINE-LIST row 42)
# ---------------------------------------------------------------------------

def _no_overlap_target(child):
    """A placement on the parent that shares no cell with the child's."""
    width = int(child.cfg.run.nx) // int(child.cfg.parent_grid_ratio)
    return int(child.cfg.i_parent_start) - width - 1, int(child.cfg.j_parent_start)


@pytest.mark.parametrize("staging", ["host", "device"])
def test_a_move_with_no_overlap_reinitialises_the_child_from_its_parent(
        staging, capsys):
    """Nothing of the outgoing child survives, nothing refuses.

    The child after the move is BITWISE the cold start at the new
    placement (the initializer's output, i.e. the parent's): no transplant
    wrote it, because there is no ground to carry state on.  The parent is
    still witnessed unchanged, the coupler is rebuilt, and the receipt
    names the move as a re-initialisation with no overlap.
    """
    parent_plane, _parent, child = _cpu_tree()
    new_i, new_j = _no_overlap_target(child)
    old_u = child.state.u.copy()
    receipt = relocate_child(
        child, i_parent_start=new_i, j_parent_start=new_j,
        initializer=_initializer(parent_plane),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest", staging=staging)

    assert (child.cfg.i_parent_start, child.cfg.j_parent_start) == (new_i, new_j)
    assert child.grid == "new-grid"
    cold = _initializer(parent_plane)(child.cfg, None).state
    for name in _FIELDS:
        assert np.array_equal(getattr(child.state, name).view(np.uint32),
                              getattr(cold, name).view(np.uint32)), name
    assert not np.array_equal(child.state.u, old_u)

    assert receipt["new_placement"] is True
    assert receipt["plan"]["overlap_cells"] == 0
    assert receipt["plan"]["spin_up_cells"] == receipt["plan"]["child_cells"]
    assert receipt["transplant"]["stamped_field_count"] == 0
    assert receipt["transplant"]["new_placement"] is True
    assert receipt["donor_alignment"]["pass"] is None
    assert receipt["donor_alignment"]["new_placement"] is True
    assert receipt["parent_bitwise_unchanged"] is True
    assert receipt["coupler"] == {"rolling_tables": "INVALID"}
    block = receipt["reinitialization"]
    assert block["reason"] == "no overlap"
    assert block["overlap_cells"] == 0 and block["carried"] == []
    assert block["placement_to"]["i_parent_start"] == new_i
    # The segment chain still records the move, with overlap 0.
    record = receipt["segment"]["records"][-1]
    assert record["overlap_cells"] == 0
    assert record["donor_alignment"]["pass"] is None
    if staging == "host":
        assert receipt["staging"]["snapshot_fields"] == 0
    assert ("nest d02 re-initialised from its parent at the new placement "
            "(no overlap)") in capsys.readouterr().out


def test_a_move_with_no_overlap_uses_the_initializers_new_placement_form():
    """A move's build skips the t=0 column-mass correction (its columns are
    its own); a new placement's columns are all the parent's, so it asks
    for the nest-birth form, and a move that keeps ground never does."""
    parent_plane, _parent, child = _cpu_tree()
    used = []
    base = _initializer(parent_plane)

    def move_build(new_dc, parent_node, **kwargs):
        used.append("move")
        return base(new_dc, parent_node, **kwargs)

    def birth_build(new_dc, parent_node, **kwargs):
        used.append("birth")
        return base(new_dc, parent_node, **kwargs)

    move_build.new_placement = birth_build
    common = dict(initializer=move_build,
                  static_provenance="footprint-parametric synthetic statics (test)",
                  state_digest=lambda _s: "digest", staging="host")
    relocate_child(child, i_parent_start=int(child.cfg.i_parent_start) + 1,
                   j_parent_start=int(child.cfg.j_parent_start), **common)
    new_i, new_j = _no_overlap_target(child)
    relocate_child(child, i_parent_start=new_i, j_parent_start=new_j, **common)
    assert used == ["move", "birth"]


def test_a_mover_with_no_overlap_reinitialises_its_descendants_too(capsys):
    """The mover lost its ground, so every descendant riding along did:
    both are new placements, parent first, each named on the log."""
    parent_plane, _parent, child = _cpu_tree()
    grand = _grandchild(child, ratio=3, nx=60, ny=60)
    seen = []

    def reground(*, node, plan, delta_parent_cells):
        seen.append(plan.disjoint)
        return {"statics": "rebuilt (test)"}

    new_i, new_j = _no_overlap_target(child)
    receipt = relocate_child(
        child, i_parent_start=new_i, j_parent_start=new_j,
        initializer=_initializer(parent_plane),
        static_provenance="footprint-parametric synthetic statics (test)",
        state_digest=lambda _s: "digest", staging="host",
        reground_descendant=reground)
    assert seen == [True]
    assert receipt["new_placement"] is True
    assert receipt["descendants"][0]["new_placement"] is True
    lines = [line for line in capsys.readouterr().out.splitlines()
             if "re-initialised" in line]
    assert lines == [
        "nest d02 re-initialised from its parent at the new placement (no overlap)",
        f"nest d{int(grand.cfg.grid_id):02d} re-initialised from its parent "
        "at the new placement (no overlap)"]


def test_leg_boundary_initializer_cold_starts_a_placement_with_no_overlap(capsys):
    """The leg-boundary form (relocating_child_initializer) takes the same
    rule: no shared cell is the cold start itself, not a refusal."""
    from woof.core.nest_relocation import (placement_of,
                                            relocating_child_initializer)

    parent_plane, _parent, child = _cpu_tree()
    new_i, new_j = _no_overlap_target(child)
    initialize = relocating_child_initializer(
        child.state, placement_from=placement_of(child.cfg),
        initializer=_initializer(parent_plane))
    new_dc = replace(child.cfg, i_parent_start=new_i, j_parent_start=new_j)
    built = initialize(new_dc, None)
    cold = _initializer(parent_plane)(new_dc, None).state
    assert np.array_equal(built.state.thp, cold.thp)
    (receipt,) = initialize.receipts
    assert receipt["new_placement"] is True
    assert receipt["transplant"]["stamped_field_count"] == 0
    assert "re-initialised" in capsys.readouterr().out


def test_no_overlap_continuation_takes_its_land_from_the_parent():
    """The route preparer's staging: no shared ground means no statics
    equality to assert and no donor column -- the land state is the
    parent's masked interpolation, and a route that cannot supply one
    refuses by name instead of cold-defaulting the soil."""
    from woof.ingest.relocation_continuation import (
        stage_relocation_continuation)

    exp = _scaffold()
    child_dc = exp.domains[1]
    nx, ny = int(child_dc.run.nx), int(child_dc.run.ny)
    width = nx // int(child_dc.parent_grid_ratio)
    new_dc = replace(child_dc, i_parent_start=int(child_dc.i_parent_start) - width - 1)
    captured = {"grid_id": int(child_dc.grid_id),
                "i_parent_start": int(child_dc.i_parent_start),
                "j_parent_start": int(child_dc.j_parent_start),
                "fields": {"tsk": np.full((ny, nx), 290.0, np.float32)},
                "static_fields": None}
    static = {"LANDMASK": np.ones((ny, nx), np.float32)}
    calls = []

    def parent_land():
        calls.append(True)
        return {"fields": {"tsk": np.full((ny, nx), 301.0, np.float32)},
                "receipt": {"source": "parent (test)"}}

    staged = stage_relocation_continuation(captured, new_dc, static,
                                           parent_land=parent_land)
    assert calls == [True]
    assert staged.new_placement and staged.fill is None
    assert staged.statics_verdict["pass"] is None
    assert staged.statics_verdict["compared_cells"] == 0
    assert np.all(staged.land["tsk"] == 301.0)
    assert staged.parent_land_receipt == {"source": "parent (test)"}
    with pytest.raises(RelocationRefusal, match="parent land interpolator"):
        stage_relocation_continuation(captured, new_dc, static)


# ---------------------------------------------------------------------------
# Statics on relocation (the 2026-08-06 requirement's overlap claim)
# ---------------------------------------------------------------------------

def test_footprint_rebuilt_statics_survive_and_match_on_the_overlap():
    parent_plane, _parent, child = _cpu_tree()
    old_pb = child.state.pb.copy()
    old_dc = child.cfg
    receipt = _relocate(child, parent_plane, staging="host", di=2)
    new_dc = replace(old_dc, i_parent_start=old_dc.i_parent_start + 2)
    rebuilt = _footprint_statics(parent_plane, new_dc)
    # The transplant must not have written the statics: they are the
    # initializer's own, everywhere -- including the overlap.
    assert np.array_equal(child.state.pb.view(np.uint32),
                          rebuilt.view(np.uint32))
    # And on the overlap the rebuilt statics equal the OUTGOING child's:
    # same source, same ground.  This is the claim that makes a real
    # per-footprint static rebuild compatible with the bitwise transplant.
    shift = 2 * int(old_dc.parent_grid_ratio)
    keep = old_pb.shape[-1] - shift
    assert np.array_equal(
        child.state.pb[:, :keep].view(np.uint32),
        old_pb[:, shift:].view(np.uint32))
    assert receipt["donor_alignment"]["pass"]


def test_receipt_records_the_statics_provenance():
    parent_plane, _parent, child = _cpu_tree()
    receipt = _relocate(child, parent_plane, staging="host", di=1)
    rebuild = receipt["child_rebuild"]
    assert rebuild["static_fields"] == (
        "footprint-parametric synthetic statics (test)")
    assert "initialize" in rebuild["initializer"]


def test_custom_initializer_without_provenance_refuses():
    parent_plane, _parent, child = _cpu_tree()
    with pytest.raises(RelocationRefusal, match="static_provenance"):
        relocate_child(
            child,
            i_parent_start=int(child.cfg.i_parent_start) + 1,
            j_parent_start=int(child.cfg.j_parent_start),
            initializer=_initializer(parent_plane),
            state_digest=lambda _s: "digest", staging="host")


def test_default_initializer_records_the_named_fallback():
    """The default path's provenance is the explicit fallback text, so a
    receipt can never be silent about parent-interpolated statics.  Since
    leg 3 the text also points at the landed real-data initializer
    instead of naming a follow-up."""
    assert "parent-interpolated" in PARENT_INTERPOLATED_STATICS_FALLBACK
    assert "relocation_init" in PARENT_INTERPOLATED_STATICS_FALLBACK
    assert "follow-up" not in PARENT_INTERPOLATED_STATICS_FALLBACK


# ---------------------------------------------------------------------------
# On the card: the measured memory claim, and bitwise equivalence
# ---------------------------------------------------------------------------

def _integrated_tree(leg_seconds=30.0):
    from woof.core.model import execute_experiment
    from woof.static.lambert import grids_from_projection_config
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    from woof.verify.cases.nest_ideal_r3 import _build_root
    from woof.verify.cases.nest_relocate import short_scaffold

    exp = short_scaffold(run_seconds=float(leg_seconds))
    model = assemble_idealized_tree(
        exp, _build_root(exp), grids=grids_from_projection_config(exp))
    execute_experiment(model)
    return exp, model


def _gpu_relocate(exp, model, *, staging, move_cells=2):
    from woof.core.nest_relocation import relocatable_attrs
    from woof.verify.cases.nest_relocate import _child_preparer

    child = model.node(exp.domains[1].grid_id)
    receipt = relocate_child(
        child,
        i_parent_start=int(child.cfg.i_parent_start) + int(move_cells),
        j_parent_start=int(child.cfg.j_parent_start),
        on_child_built=_child_preparer(exp.start_time),
        staging=staging)
    fields = {}
    for name in relocatable_attrs():
        value = getattr(child.state, name, None)
        if value is not None:
            fields[name] = np.ascontiguousarray(value.get())
    return receipt, fields


@requires_gpu
def test_gpu_host_staging_is_bitwise_equivalent_and_keeps_peak_at_one_child():
    """The leg-2 claim, measured on the card.

    Two identical integrated trees; one relocation each, staged in-device
    and through pinned host memory.  (a) Every serialized field of the
    two relocated children is bitwise identical.  (b) The host-staged
    receipt's live-pool samples show the rebuild peaking within a small
    margin of steady state, while the in-device arm -- the negative
    control -- shows the transient second child.
    """
    pytest.importorskip("cupy")
    exp_a, model_a = _integrated_tree()
    receipt_a, fields_a = _gpu_relocate(exp_a, model_a, staging="device")
    del model_a
    import cupy as cp

    cp.get_default_memory_pool().free_all_blocks()
    exp_b, model_b = _integrated_tree()
    receipt_b, fields_b = _gpu_relocate(exp_b, model_b, staging="host")

    # (a) bitwise equivalence, field for field.
    assert sorted(fields_a) == sorted(fields_b)
    for name, expected in fields_a.items():
        actual = fields_b[name]
        assert actual.dtype == expected.dtype and (
            actual.shape == expected.shape), name
        assert np.array_equal(
            actual.view(np.uint8), expected.view(np.uint8)), name

    # (b) the measured memory claim.
    child_bytes = receipt_b["staging"]["released"]["owned_device_bytes"]
    assert child_bytes > 0
    samples_b = receipt_b["staging"]["device_pool_used_bytes"]
    steady = samples_b["steady_state_before"]
    released = samples_b["after_release"]
    rebuilt = samples_b["after_rebuild_and_transplant"]
    # The release really freed the outgoing child...
    assert steady - released >= 0.5 * child_bytes
    # ...and the rebuild peaked within a small margin of steady state.
    assert rebuilt - steady <= 0.25 * child_bytes, (
        f"host-staged rebuild grew the live pool by {rebuilt - steady} "
        f"bytes against a child of {child_bytes}")
    # Negative control: the in-device transplant holds two children.
    samples_a = receipt_a["staging"]["device_pool_used_bytes"]
    device_growth = (samples_a["after_rebuild_and_transplant"]
                     - samples_a["steady_state_before"])
    assert device_growth >= 0.5 * child_bytes, (
        "the in-device arm no longer doubles residency; the negative "
        "control lost its treatment")


@requires_gpu
def test_gpu_scheduled_move_executes_inside_a_run(tmp_path):
    """The runner end-to-end on the card: a [[relocation.move]] row fires
    at its cycle boundary inside execute_experiment, the SAME model keeps
    integrating on the rebuilt coupler tables, and the receipts land."""
    pytest.importorskip("cupy")
    import json

    from woof.core.model import execute_experiment
    from woof.core.relocation_runner import RelocationRunner
    from woof.experiment import RelocationConfig, ScheduledRelocationMove
    from woof.static.lambert import grids_from_projection_config
    from woof.verify.cases.nest_ideal_common import assemble_idealized_tree
    from woof.verify.cases.nest_ideal_r3 import _build_root
    from woof.verify.cases.nest_relocate import (_child_preparer,
                                                  short_scaffold)

    exp = short_scaffold(run_seconds=60.0)
    exp = replace(exp, relocation=RelocationConfig(
        enabled=True, grid_id=2, max_move_parent_cells=4,
        min_overlap_fraction=0.5,
        moves=(ScheduledRelocationMove(30.0, 2, 0),)))
    model = assemble_idealized_tree(
        exp, _build_root(exp), grids=grids_from_projection_config(exp))
    child = model.node(2)
    start_i = int(child.cfg.i_parent_start)
    fingerprint_before = model.experiment_fingerprint
    runner = RelocationRunner.from_experiment(
        exp, schedule=model.schedule,
        on_child_built=_child_preparer(exp.start_time),
        staging="host", receipts_path=tmp_path / "relocation.json")

    execution = execute_experiment(model, relocation_runner=runner)

    assert execution.steps > 0
    assert runner.moves_executed == 1
    assert child.cfg.i_parent_start == start_i + 2
    assert model.experiment_fingerprint != fingerprint_before
    document = json.loads(
        (tmp_path / "relocation.json").read_text(encoding="utf-8"))
    events = [row["event"] for row in document["receipts"]]
    assert events.count("relocated") == 1
    moved = next(row for row in document["receipts"]
                 if row["event"] == "relocated")
    assert moved["elapsed_seconds"] == 30.0
    assert moved["staging"]["mode"] == "host"
    assert moved["donor_alignment_pass"] is True
    assert moved["parent_bitwise_unchanged"] is True


def test_descendant_statics_window_tracks_its_corridor_crop_origin():
    """THE WINDOW AND THE CROP MUST MOVE TOGETHER, or the check is blind.

    A descendant's statics are cropped from a ROOT-ANCHORED corridor at
    ``origin_in_frame_cells``, which folds in every ancestor's placement;
    when the mover slides, that origin slides by the mover's displacement
    times the ratio product.  The equality assertion that compares the
    outgoing crop against the rebuilt one has to look through a window
    offset by exactly that much.

    Deriving the window from the descendant's own placement pair instead
    yields ZERO -- a descendant keeps its offset inside a parent that
    moved -- and the assertion then differences two crops of different
    ground with no offset at all.  Over uniform ocean that passes, which
    is why it survived seven relocations before the first Hawaiian
    coastal cell entered d03's footprint and it refused with
    ``{'HGT_M': 22, 'LANDMASK': 4, 'LU_INDEX': 4, ...}``.

    So this pins the relationship rather than the symptom: same tree, and
    the plan's shift must equal the crop origin's travel.
    """
    from woof.core.nest_relocation import plan_descendant_reground
    from woof.static.corridor import origin_in_frame_cells

    root = SimpleNamespace(grid_id=1, parent_id=0, parent_grid_ratio=1,
                           i_parent_start=1, j_parent_start=1)
    mover = SimpleNamespace(grid_id=2, parent_id=1, parent_grid_ratio=3,
                            i_parent_start=191, j_parent_start=71)
    grand_run = SimpleNamespace(nx=300, ny=300)
    grand = SimpleNamespace(grid_id=3, parent_id=2, parent_grid_ratio=3,
                            i_parent_start=70, j_parent_start=70,
                            run=grand_run)
    before = origin_in_frame_cells({1: root, 2: mover, 3: grand}, 3, 1)
    assert before == (1917, 837)

    # The mover slides one d01 cell west and one north; the descendant's
    # own placement does not change, and that is the whole trap.
    moved = replace_ns(mover, i_parent_start=190, j_parent_start=72)
    after = origin_in_frame_cells({1: root, 2: moved, 3: grand}, 3, 1)
    assert after == (1908, 846)

    # delta is carried down in the DESCENDANT'S PARENT'S cells.
    plan = plan_descendant_reground(grand, -1 * 3, 1 * 3)
    assert (plan.shift_i, plan.shift_j) == (after[0] - before[0],
                                            after[1] - before[1])

    # And the placement-derived spelling -- what the preparer computed
    # before the override -- is the zero that hid the mismatch.
    naive = plan_descendant_reground(grand, 0, 0)
    assert (naive.shift_i, naive.shift_j) == (0, 0)


def replace_ns(obj, **kw):
    return SimpleNamespace(**{**vars(obj), **kw})


def test_no_overlap_continuation_keeps_only_domain_clocks_and_accumulators():
    """Per-column driver state is not written over a new placement (the
    rebuilt driver's own initialization stands, as on a newborn); domain
    clocks and the precipitation accumulators, by the archive rule, are."""
    from woof.core.physics_continuation import (new_placement_continuation,
                                                 shift_continuation)

    exp = _scaffold()
    child_dc = exp.domains[1]
    nx, ny = int(child_dc.run.nx), int(child_dc.run.ny)
    width = nx // int(child_dc.parent_grid_ratio)
    plan = plan_relocation(
        placement_from=Placement(grid_id=2, i_parent_start=85, j_parent_start=45),
        placement_to=Placement(grid_id=2, i_parent_start=85 - width - 1,
                               j_parent_start=45, generation=1),
        parent_grid_ratio=3, child_nx=nx, child_ny=ny)
    assert plan.disjoint
    captured = {"mp_rainnc": np.full((ny, nx), 7.0, np.float32),
                "pbl/qke": np.full((3, ny, nx), 0.5, np.float32),
                "fields/nday": np.array(42.0)}
    strip = {"mp_rainnc": np.zeros((ny, nx), np.float32)}
    kept = new_placement_continuation(
        shift_continuation(captured, plan, strip=strip))
    assert set(kept) == {"mp_rainnc", "fields/nday"}
    assert np.all(kept["mp_rainnc"] == 0.0)        # unvisited ground
    assert float(kept["fields/nday"]) == 42.0      # the domain's calendar


def test_parent_land_reads_the_statics_a_moved_parent_stands_on(monkeypatch):
    """A descendant re-initialised in the same event as its parent's move
    must read the land-use categories of the parent's NEW footprint: the
    route's prepared-case record is refreshed only after the whole subtree
    is rebuilt, so the node's own record wins when it has one."""
    from woof import runtime
    from woof.ingest import nest_spawn_init

    seen = []

    def fake(child_dc, parent_node, *, static_fields, parent_static_fields,
             landuse_attrs, **_kwargs):
        seen.append(parent_static_fields)
        return {"fields": {}, "receipt": {}}

    monkeypatch.setattr(nest_spawn_init, "spawn_land_state_from_parent", fake)
    monkeypatch.setattr(runtime.PreparedTreeRelocationChildPreparer,
                        "_landuse_attrs", lambda self, dc, static: {})
    stale = {"LU_INDEX": np.zeros((2, 2))}
    standing = {"LU_INDEX": np.ones((2, 2))}
    model = SimpleNamespace(
        _prepared_by_grid_id={2: SimpleNamespace(static_fields=stale)})
    preparer = runtime.PreparedTreeRelocationChildPreparer(exp=None, model=model)
    parent = SimpleNamespace(cfg=SimpleNamespace(grid_id=2))
    child_dc = SimpleNamespace(grid_id=3)
    preparer._parent_land(child_dc, parent, {"LU_INDEX": np.ones((6, 6))})
    parent._footprint_static_fields = standing
    preparer._parent_land(child_dc, parent, {"LU_INDEX": np.ones((6, 6))})
    assert seen == [stale, standing]
    orphan = SimpleNamespace(cfg=SimpleNamespace(grid_id=9))
    with pytest.raises(RelocationRefusal, match="no statics on record"):
        preparer._parent_land(child_dc, orphan, {"LU_INDEX": np.ones((6, 6))})


class _CardArray:
    """A stand-in device array: only its size and ownership are read."""

    __cuda_array_interface__ = {}
    base = None

    def __init__(self, nbytes):
        self.nbytes = int(nbytes)


def test_a_move_stays_on_the_card_when_it_holds_a_second_copy():
    """Every move copied the child to the host and back, room or not (item 282)."""
    from woof.core.nest_relocation import (SECOND_COPY_HEADROOM_BYTES,
                                            choose_staging)

    state = SimpleNamespace(u=_CardArray(2**30), v=_CardArray(2**30),
                            physics=SimpleNamespace(work=_CardArray(2**29)),
                            host=np.zeros(4))
    need = int(2.5 * 2**30 * 1.5) + SECOND_COPY_HEADROOM_BYTES
    mode, price = choose_staging(state, free_bytes=need)
    assert (mode, price["second_copy_bytes"]) == ("device", need)
    assert choose_staging(state, free_bytes=need - 1)[0] == "host"


def test_auto_staging_moves_on_the_card_and_matches_the_host_road(monkeypatch):
    import woof.core.nest_relocation as relocation

    monkeypatch.setattr(relocation, "choose_staging",
                        lambda state, **_: ("device", {"chosen": "device"}))
    parent_plane, _parent, auto_child = _cpu_tree()
    auto = _relocate(auto_child, parent_plane, staging="auto", di=1)
    parent_plane, _parent, host_child = _cpu_tree()
    _relocate(host_child, parent_plane, staging="host", di=1)
    assert auto["staging"]["mode"] == "device"
    assert auto["staging"]["auto"] == {"chosen": "device"}
    assert "released_after_move" in auto["staging"]
    for name in _FIELDS + ("pb",) + _SEEDS:
        assert np.array_equal(getattr(auto_child.state, name).view(np.uint32),
                              getattr(host_child.state, name).view(np.uint32)), name
