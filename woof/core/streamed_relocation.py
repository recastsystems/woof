"""Bounded allocation lifecycle for the common child-relocation primitive.

This supplies construction/ownership operations. Placement admissibility,
alignment, overlap transplant, relocation records and subtree ordering remain
owned by nest_relocation.relocate_child.
"""
from copy import copy
from types import SimpleNamespace
import gc

import numpy as np


def mark_reconstruction_nodes(nodes, exp):
    """Give reporting and execution the same moving-subtree capacity scope.

    The moving-subtree ROOTS are not recomputed here.  They are the union
    :func:`woof.static.corridor.moving_grid_ids` already answers for the
    corridor authority -- per-domain ``[[domain]].follow`` movers, the
    tree-level ``[relocation]`` follower when it has a follow source, and
    the ``[relocation.containment]`` ancestor that slides to keep the
    mover inside.  ONE set: the capacity scope and the statics corridor
    must agree about which children move, and two unions that happen to
    match today are two unions that stop matching the first time one of
    them learns about a new kind of mover.
    """
    if exp is None:
        return
    from woof.static.corridor import moving_grid_ids

    roots = moving_grid_ids(exp)
    for node in nodes:
        ancestor = node
        while ancestor is not None:
            if int(ancestor.cfg.grid_id) in roots:
                node._streamed_reconstruction_required = True
                node._reconstruction_p_top = float(exp.vertical.p_top)
                break
            ancestor = getattr(ancestor, "parent", None)


def reconstruction_claim(node, decision, options):
    """The tile owner plus its one retained reconstruction slab, in bytes."""
    from woof.core.streaming import radiation_footprint
    cfg = node.cfg.run
    cells = (int(decision.tile_nx)+2*int(decision.halo)) * (int(decision.tile_ny)+2*int(decision.halo)) * int(cfg.nz)
    fp = radiation_footprint(cfg, options)
    transient = _radiation_transient(cfg, fp, cells//int(cfg.nz), node._reconstruction_p_top)
    # A slab contains no more horizontal cells than one compute window.
    # Its full inventory remains as metadata beside the live tile owner.
    cap = int(np.ceil((fp.marginal_bytes(cells, int(decision.nbuffers)+1)+transient)/512))*512
    decision.detail["reconstruction_default_allocator_bytes"] = cap
    decision.detail["reconstruction_radiation_call_bytes"] = transient
    return cap


def _radiation_transient(cfg, footprint, columns, p_top):
    """What one radiation call takes on top of a slab of that many columns."""
    from woof.config import radiation_scheme_ids
    from woof.physics_compat import rrtmg_variant, RRTMG_VARIANT_LEGACY
    lw, sw = radiation_scheme_ids(cfg)
    if 4 in (lw, sw) and rrtmg_variant(cfg) == RRTMG_VARIANT_LEGACY:
        from woof.core.rrtmg_legacy import legacy_radiation_vram_bytes
        return legacy_radiation_vram_bytes(ncol=columns, nz=cfg.nz, p_top=p_top, column_chunk=None,
                                           longwave=lw == 4, shortwave=sw == 4)
    return int(footprint.radiation_transient_bytes)


def wire_reconstruction_runner(runner):
    """Use the allocation reservation admitted with each live moving store."""
    def factory(node, *, initializer, preparer):
        from woof.core.streaming import StreamingRefused
        stream = getattr(node.state, "_streamed_domain", None)
        if getattr(stream, "ranked", False):
            return RankedChildReconstruction(stream, node, initializer=initializer, preparer=preparer)
        reservation = getattr(stream, "_reconstruction_reservation", None)
        if reservation is None:
            raise StreamingRefused("moving host store has no admitted reconstruction reservation")
        return StreamedChildReconstruction(
            stream, initializer=initializer, preparer=preparer,
            device_budget_bytes=reservation.budget_bytes,
            host_budget_bytes=int(stream._reconstruction_host_budget_bytes))
    runner.streamed_reconstruction_factory = factory
    reground = getattr(runner, "reground_descendant", None)
    if reground is not None:
        reground.streamed_reconstruction_factory = factory
    return runner


def canonical_parent_node(parent_node):
    """``parent_node`` as a nest may be interpolated from, streamed or resident.

    A resident parent is itself.  A streamed parent's live state is its host
    store, so a copy of the node carries a full-domain host view of it
    (:class:`woof.core.streamed_state.CanonicalStoreState`): the SINT stages
    only the donors a window reads.  A relocated nest and a met_em nest born
    mid-run both read their parent through this.
    """
    parent_stream = getattr(parent_node.state, "_streamed_domain", None)
    if parent_stream is None:
        return parent_node
    parent = copy(parent_node)
    template = parent_stream.template if parent_stream.template is not None else parent_node.state
    parent.state = StreamedChildReconstruction._facade(
        template, parent_node.cfg.run, parent_stream.read_store(),
        parent_stream._geography, parent_stream.scalars)
    return parent


class StreamedChildReconstruction:
    def __init__(self, stream, *, initializer, preparer, device_budget_bytes,
                 host_budget_bytes, rows_per_slab=None):
        from woof.core.streaming import StreamingRefused
        if not callable(getattr(initializer, "prepare_footprint", None)):
            raise StreamingRefused("streamed relocation requires footprint-aware real reconstruction")
        if not callable(getattr(preparer, "prepare_windows", None)):
            raise StreamingRefused("streamed relocation requires global continuation window preparation")
        if stream.decision.store != "host":
            raise StreamingRefused("bounded relocation requires a canonical host store")
        self.stream, self.initializer, self.preparer = stream, initializer, preparer
        self.device_budget_bytes = int(device_budget_bytes)
        self.host_budget_bytes = int(host_budget_bytes)
        self.rows_per_slab = rows_per_slab
        self.bundle = None
        self.reservation = getattr(stream, "_reconstruction_reservation", None)
        if self.reservation is not None and self.reservation.budget_bytes != self.device_budget_bytes:
            raise StreamingRefused("repeated relocation must reuse its admitted device reservation")
        self.rk_seeds = ()

    @staticmethod
    def state_digest(state):
        from woof.ensemble.state_sha import hash_state_arrays, live_state_sha256, serialized_state_attrs
        stream = getattr(state, "_streamed_domain", None)
        if stream is None:
            return live_state_sha256(state)
        store = stream.read_store()
        return hash_state_arrays((name, store[f"state/{name}"])
                                 for name in serialized_state_attrs() if f"state/{name}" in store)

    @staticmethod
    def _facade(template, cfg, store, geography, scalars, *, scratch_allocator=None):
        from woof.core.streamed_state import CanonicalStoreState
        from woof.core.streaming import streamed_store_inventory
        from tilestream.driver import geography_inventory
        return CanonicalStoreState(template, cfg, store=store, geography=geography,
            scalars=scalars, inventory=streamed_store_inventory()(template),
            geography_inventory=geography_inventory(template), scratch_allocator=scratch_allocator)

    def capture_source(self, node):
        from woof.core.nest_relocation import HostStateSnapshot, relocatable_attrs, _DONOR_ALIGNMENT_FIELDS
        template = self.stream.template if self.stream.template is not None else node.state
        facade = self._facade(template, node.cfg.run, self.stream.store,
                              self.stream._geography, self.stream.scalars)
        fields = {name: getattr(facade, name) for name in tuple(relocatable_attrs())+_DONOR_ALIGNMENT_FIELDS
                  if getattr(facade, name, None) is not None}
        # Borrow the immutable outgoing host arrays. This object outlives the
        # closed tile owner, and no operation writes its carrier store.
        return HostStateSnapshot(fields, pinned=True, prepared_base=getattr(
            node.state, "_setup_feedback_base", None))

    def release_outgoing(self, node):
        from woof.core.nest_relocation import release_state_arrays
        from woof.core.streamed_state import CanonicalStoreState
        self.stream.tiled_run.close()
        if isinstance(node.state, CanonicalStoreState):
            node.state._scratch.clear()
            node.state._view_cache.clear()
            node.state._template_metadata = None
            node.state._scratch_allocator = None
            released = {"canonical_host_state": True}
        else:
            released = release_state_arrays(node.state)
            node.state._scratch.clear()
        for name in ("_lateral_boundary_device", "_lateral_boundary_binding"):
            if name in vars(node.state):
                setattr(node.state, name, None)
        self.stream._template = None
        self.stream._frame = self.stream._setup = self.stream._statics_setup = None
        # Retire donor-device bindings as well as rolling tables. Geometry is
        # rebuilt by the common commit after the new placement is installed.
        node.coupler.registrations = node.coupler._build_registrations()
        node.coupler._geometry_bound = False
        node.coupler._last_tables = None
        node.coupler._prepared_feedback = None
        gc.collect()
        return {"tile_owner_closed": True, "state": released}

    def initialize(self, new_dc, parent_node, *, new_placement=False):
        import cupy as cp
        from woof.core.nest_relocation import new_placement_initializer
        from woof.ingest.reconstruction_store import ReconstructionReservation, store_from_reconstruction
        parent = canonical_parent_node(parent_node)
        footprint = self.initializer.prepare_footprint(new_dc, parent)
        prepare = self.preparer.prepare_windows(new_dc, parent, footprint)
        # A move with no overlap builds each slab by the initializer's
        # nest-birth form (relocate_child's new placement).
        build = (new_placement_initializer(self.initializer) if new_placement
                 else self.initializer)
        if self.reservation is None:
            self.reservation = ReconstructionReservation(self.device_budget_bytes)
        decision = self.stream.decision
        cells = int(decision.tile_nx+2*decision.halo)*int(decision.tile_ny+2*decision.halo)
        rows = (max(1, min(int(new_dc.run.ny), cells//int(new_dc.run.nx)))
                if self.rows_per_slab is None else int(self.rows_per_slab))
        self.bundle = store_from_reconstruction(
            lambda dc, node, **kw: build(dc, node, footprint=footprint, **kw),
            new_dc, parent, rows_per_slab=rows,
            device_budget_bytes=self.device_budget_bytes, host_budget_bytes=self.host_budget_bytes,
            prepare=prepare, reservation=self.reservation)
        from woof.core.nest_accumulation import install
        install(self.bundle.template, prepare.precipitation_archive)
        reservation = self.reservation
        def scratch(shape, slot, dtype=None):
            with reservation.activate():
                return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)
        state = self._facade(self.bundle.template, new_dc.run, self.bundle.store,
                             self.bundle.geography, self.bundle.scalars, scratch_allocator=scratch)
        self.new_dc = new_dc
        return SimpleNamespace(state=state, grid=footprint.grid, static_fields=footprint.static_fields,
                               preprocess_receipt=dict(self.bundle.receipt))

    def post_transplant(self, *, source_state, target_state, plan):
        from woof.ingest.reconstruction_store import rederive_reconstructed_store
        from woof.ingest.relocation_init import relocation_base_changed_cells
        changed = relocation_base_changed_cells(source_state, target_state, plan)
        cfg = self.new_dc.run
        tile_nx, tile_ny = self._rederive_tile(cfg)
        receipt = rederive_reconstructed_store(self.bundle, cfg, reservation=self.reservation,
                                               tile_nx=tile_nx, tile_ny=tile_ny)
        self.rk_seeds = tuple(receipt["rk_seeded"])
        target_state._relocation_held_physics_recoupled = True
        return {**receipt, "base_changed_cells": changed, "diagnostics_rederived": True,
                "perturbation_carry": "bitwise; totals resplit against the rebuilt base"}

    def _rederive_tile(self, cfg):
        decision = self.stream.decision
        return min(int(decision.tile_nx), cfg.nx-2), min(int(decision.tile_ny), cfg.ny-2)

    def commit(self, node):
        from woof.core.streaming import store_domain_builder
        with self.reservation.activate():
            replacement = store_domain_builder(self.bundle, node=node, clock=node.clock)(
                None, node.cfg.run, self.stream.decision)
        self.stream.rebind_after_reconstruction(replacement, state=node.state)
        self.stream._reconstruction_reservation = self.reservation
        self.bundle = None


def ranked_reconstruction_price(cfg, window_columns, p_top):
    """``(rows per slab, bytes)`` a split nest's move takes on the first card, and keeps until the next move.

    The nest is built again in row slabs of a quarter of one rank's window, and of no more than 65536 columns, so
    the arena stays small beside the ranks.  The last slab stays as the domain's template: the arena holds two, the
    template and the slab or the tile in work.
    """
    from woof.core.streaming import radiation_footprint
    nx, ny, nz = int(cfg.nx), int(cfg.ny), int(cfg.nz)
    rows = max(min(8, ny), min(ny, int(window_columns)//4//nx, 65536//nx))
    columns = (nx+2) * (rows+2)
    fp = radiation_footprint(cfg)
    needed = fp.marginal_bytes(columns*nz, 2) + _radiation_transient(cfg, fp, columns, p_top)
    return rows, int(np.ceil(needed/512))*512


class RankedChildReconstruction(StreamedChildReconstruction):
    """The move of a nest split over cards: its slabs are cut again from the store built at the new placement.

    BREAKAGE THIS PREVENTS: a move that rebuilt the nest and left its ranks alone kept them stepping the old
    position, so a split run refused every moving or following nest.
    """

    def __init__(self, stream, node, *, initializer, preparer):
        rows, budget = ranked_reconstruction_price(
            node.cfg.run, max(spec.cnx*spec.cny for spec in stream.tiled_run.specs), float(node.state.p_top))
        held = (*stream._planning_store().values(), *(stream._geography or {}).values())
        super().__init__(stream, initializer=initializer, preparer=preparer, device_budget_bytes=budget,
                         host_budget_bytes=2*sum(int(getattr(value, "nbytes", 0)) for value in held),
                         rows_per_slab=rows)
        run = stream.tiled_run
        self.options = run.options
        self.limits = dict(snapshot_limits=run._snapshot_limits, mynn_column_chunks=run._mynn_column_chunks)
        self.cards = tuple(dict.fromkeys(run.devices))

    def release_outgoing(self, node):
        released = super().release_outgoing(node)
        self.reservation = None
        self._free_cards()
        return released

    def _free_cards(self):
        """Hand each card's idle pool back: the arena here and the new ranks are allocated from the driver."""
        import cupy as cp
        gc.collect()
        for card in self.cards:
            with cp.cuda.Device(card):
                cp.cuda.runtime.deviceSynchronize()
                cp.get_default_memory_pool().free_all_blocks()

    def _rederive_tile(self, cfg):
        return min(int(self.stream.decision.tile_nx), cfg.nx-2), min(int(self.rows_per_slab), cfg.ny-2)

    def commit(self, node):
        from woof.core import streaming
        from woof.core.adaptive_clock import maximum_map_factor
        # The new ground has map factors of its own, and the halo follows them.
        decision = streaming.ranked_decision(
            node.cfg.run, self.options, max_map_factor=maximum_map_factor(geography=self.bundle.geography))
        replacement = streaming.ranked_domain_builder(
            self.bundle, node=node, clock=node.clock, options=self.options, **self.limits)(
                None, node.cfg.run, decision)
        self.stream.rebind_after_reconstruction(replacement, state=node.state)
        self.bundle = self.reservation = None
