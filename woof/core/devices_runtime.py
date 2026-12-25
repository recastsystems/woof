"""Ranked execution of a forecast initialized from declared case inputs."""
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np


def _map_factors(grid):
    return {"msfu": np.asarray(grid.mapfac_u(), dtype=np.float32),
            "msfv": np.asarray(grid.mapfac_v(), dtype=np.float32)}


class RuntimeRanks(ExitStack):
    """Own rank workers and their admission for the lifetime of a run."""

    def __init__(self, exp, outdir, restart=None):  # restart: read by nothing since 3.1
        super().__init__()
        from woof.core.devices import DevicesRefused, validate_tree_devices
        from woof.experiment import dormant_domain_ids

        self.options = exp.devices
        self.split_ids = validate_tree_devices(exp)
        # Split nests born mid-run (a time-triggered leaf named in
        # [devices] domains) are built on their cards at birth, as on the
        # prepared tree route (woof.ingest.ranked_spawn).
        self.spawn_split_ids = frozenset(
            int(gid) for gid in set(dormant_domain_ids(exp)).intersection(self.split_ids))
        self.spawn_preparer = None
        #: ``grid_id -> (options -> admission row)``, set by admit_tree.
        self.birth_row_at = lambda grid_id: None
        #: The run's progress callback, set before the leg walk: a split
        #: birth publishes a work-sized beat through it (see materialize).
        self.progress_callback = None
        for domain in exp.domains:
            if domain.grid_id in self.split_ids and domain.run.dfi_opt:
                raise DevicesRefused(
                    f"woof run grid d{domain.grid_id:02d} uses dfi_opt, which needs "
                    "a resident startup state. Disable [devices] for this grid.")
        self.outdir = outdir
        self.decisions = {}
        self.steppers = {}
        self.observers = {}
        self.histories = {}
        self.peaks = {}

    def __enter__(self):
        import cupy as cp
        from woof.core.devices import validate_device_count

        runtime = cp.cuda.runtime
        try:
            count = runtime.getDeviceCount()
        except RuntimeError as exc:
            if getattr(exc, "status", None) != 100:  # cudaErrorNoDevice
                raise
            count = 0
        validate_device_count(self.options, count)
        self.enter_context(cp.cuda.Device(self.options.device_ids()[0]))
        return self

    def decision(self, cfg, *, grid):
        from woof.core.adaptive_clock import maximum_map_factor
        from woof.core.streaming import ranked_decision

        return ranked_decision(
            cfg, self.options, max_map_factor=maximum_map_factor(
                geography=_map_factors(grid)))

    def admit_single(self, exp, cfg, grid, times):
        from woof.prepared_single_domain_forecast import _admit_devices_forecast

        self.admission = _admit_devices_forecast(
            exp, cfg, forcing_intervals=len(times) - 1,
            geography=_map_factors(grid))

    def build_single(self, exp, prepared, *, clock):
        from woof.prepared_domain_tree_forecast import _priced_external_boundary_source
        from woof.prepared_single_domain_forecast import (
            _admit_devices_forecast, _devices_stepper,
        )

        bundle = prepared.streamed_store
        cfg = prepared.cfg
        self.admission = _admit_devices_forecast(
            exp, cfg, geography=bundle.geography,
            forcing_intervals=len(prepared.forcing_times) - 1,
            inventory=bundle.store, template=bundle.template,
            boundaries=bundle.boundaries, static=prepared.static_fields,
            landuse=prepared.geog_selection.landuse_global_attrs(),
            source=(_priced_external_boundary_source(bundle.boundaries, None)
                    if bundle.boundaries is not None else None))
        node = SimpleNamespace(cfg=exp.root, state=prepared.initial_result.state, clock=clock)
        steppers = _devices_stepper(
            bundle, node, exp, self.decisions, admission=self.admission,
            door="woof run")
        stepper = steppers[exp.root.grid_id]
        self._track(node, stepper)
        return stepper

    def admit_tree(self, exp, forcing_times, lbc_interval_s):
        from woof.prepared_domain_tree_forecast import (
            _admit_devices_tree, _admitted_devices, _birth_repricer)

        pricing = dict(forcing_intervals=len(forcing_times) - 1,
                       forcing_interval_seconds=lbc_interval_s, source=None)
        self.admission = _admit_devices_tree(exp, self.split_ids, **pricing)
        # The split grids run at the cut the admission priced: a fitted cut
        # when [devices] names no shares and the even cut did not fit.
        self.options = _admitted_devices(self.options, self.admission)
        self.birth_row_at = lambda grid_id: _birth_repricer(
            exp, self.split_ids, grid_id, **pricing)

    def case_request(self, path, *, single_domain_pbl_cadence=False):
        from woof.core.streaming import OFF
        from woof.ingest.case_store import CaseStoreRequest, initialization_resources

        return CaseStoreRequest(
            path, resources=initialization_resources(OFF, device_id=self.options.device_ids()[0]),
            single_domain_pbl_cadence=single_domain_pbl_cadence)

    def restore_tree_case(self, prepared, valid_time):
        from dataclasses import replace
        import cupy as cp
        from woof.core.streamed_relocation import StreamedChildReconstruction
        from woof.core.streaming import OFF
        from woof.ingest.case_store import build_case_store

        prepared, bundle = build_case_store(
            prepared, valid_time=valid_time, options=OFF,
            decision=self.decision(prepared.cfg, grid=prepared.grid))
        def scratch(shape, slot, dtype=None):
            return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)

        state = StreamedChildReconstruction._facade(
            bundle.template, prepared.cfg, bundle.store, bundle.geography, bundle.scalars,
            scratch_allocator=scratch)
        state.lateral_boundaries = bundle.boundaries
        prepared.initial_result.state = state
        return replace(prepared, initialization_receipt={
            **prepared.initialization_receipt, "forcing_clock": "DomainClock"})

    def child_case(self, initialized, dc, *, exp, data, forcing_times, radiation_parent):
        """A split nest's host store, from the case built for it on the processors."""
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from woof.ingest.case_store import seal_child_case

        with TemporaryDirectory(prefix="initialization-", dir=self.outdir) as staging:
            prepared = seal_child_case(
                self.case_request(Path(staging) / f"d{dc.grid_id:02d}"), initialized, dc,
                exp=exp, data=data, forcing_times=forcing_times,
                radiation_parent=radiation_parent)
            return self.restore_tree_case(prepared, exp.domain_start_time(dc.grid_id))

    def release_tree_grid(self, grid_id):
        """Close the slabs a nest waited on, and let their store go, before it is built at its own start."""
        from woof.core.streaming import release_outgoing_store

        owner = self.steppers[int(grid_id)]
        owner.tiled_run.close()
        release_outgoing_store(owner)

    def start_tree_grid(self, node, prepared):
        """Cut a nest's slabs from the store built at its start; the run keeps the stepper it holds for the grid."""
        from woof.prepared_domain_tree_forecast import _ranked_tree_stream

        grid_id = int(node.cfg.grid_id)
        self.steppers[grid_id].rebind_after_reconstruction(
            _ranked_tree_stream(node, node.clock, prepared.streamed_store, self.options,
                                self.decisions[grid_id], self.admission), state=node.state)

    def attach_tree_grid(self, node, prepared):
        from woof.prepared_domain_tree_forecast import _attach_ranked_tree_stepper
        from woof.core.adaptive_clock import maximum_map_factor
        from woof.core.streaming import ranked_decision

        grid_id = int(node.cfg.grid_id)
        bundle = prepared.streamed_store
        decision = ranked_decision(
            node.cfg.run, self.options,
            max_map_factor=maximum_map_factor(geography=bundle.geography))
        self.decisions[grid_id] = decision
        stream = _attach_ranked_tree_stepper(node, bundle, self.options, decision, self.admission)
        self._track(node, stream)
        return stream

    def spawn_materializer(self, preparer):
        """The spawn runner's child materializer for split newborns, or None."""
        if not self.spawn_split_ids:
            return None
        self.spawn_preparer = preparer
        preparer.ranked_births = {}

        def materialize(child_dc, parent_node, **kwargs):
            gid = int(child_dc.grid_id)
            if gid not in self.spawn_split_ids:
                from woof.ingest.nest_spawn_init import spawn_child_from_parent
                return spawn_child_from_parent(child_dc, parent_node, **kwargs)
            from woof.ingest.ranked_spawn import materialize_ranked_spawn
            from woof.supervisor import writing_progress
            row = next(row for row in self.admission["grids"] if int(row["grid_id"]) == gid)
            # A split birth builds every slab and fills the pinned host
            # mirror between two parent steps: minutes at 200 m on a
            # 1505 x 1135 x 118 nest, past the supervisor's step bound
            # (120 s), which stopped the worker mid-birth.  Declared as a
            # write sized by the bytes it moves, it is timed like one.
            work = int(row.get("host_bytes", 0) or 0) + sum(
                int(card.get("total_bytes", 0) or 0) for card in row.get("cards", ()))
            with writing_progress(self.progress_callback, f"spawn-d{gid:02d}",
                                  work_bytes=work or None):
                return materialize_ranked_spawn(
                    child_dc, parent_node, static_fields=kwargs["static_fields"],
                    options=self.options, preparer=kwargs["on_child_built"],
                    blend_width=kwargs["blend_width"],
                    trigger_receipt=kwargs["trigger_receipt"],
                    vertical=kwargs["vertical"], admission=row,
                    reprice=self.birth_row_at(gid))
        return materialize

    def newborn_stepper(self, grid_id, node):
        """Attach the slabs a split newborn was built on; None for resident ones."""
        from woof.core import streaming

        grid_id = int(grid_id)
        if grid_id not in self.spawn_split_ids:
            return None
        bundle, decision, ready = self.spawn_preparer.ranked_births.pop(grid_id)
        bundle.scalars["elapsed_seconds"] = float(node.clock.elapsed_seconds)
        from woof.core.devices_memory import frame_snapshot_limits
        from woof.prepared_domain_tree_forecast import _birth_devices
        options = _birth_devices(bundle, grid_id, self.options, self.admission)
        stream = streaming.ranked_domain_builder(
            bundle, clock=node.clock, options=options, node=node, ready_ranks=ready,
            snapshot_limits=frame_snapshot_limits(options, bundle.short_cards))(
                node.state, node.cfg.run, decision)
        stream._state = node.state
        node.state._streamed_domain = stream
        setattr(node.state, streaming._STORE_ATTR, stream._run.raw_store)
        setattr(node.state, streaming.STREAMED_SCRATCH_ATTR, node.state._scratch)
        self.decisions[grid_id] = decision
        self._track(node, stream)
        return stream

    def _track(self, node, stepper):
        from woof.prepared_single_domain_forecast import _devices_step_observer

        grid_id = int(node.cfg.grid_id)
        # Whichever slabs the stepper holds at the end: a move or a late start cuts new ones.
        self.callback(lambda: stepper.tiled_run.close())
        self.steppers[grid_id] = stepper
        self.histories[grid_id] = []
        self.peaks[grid_id] = {}
        self.observers[grid_id] = _devices_step_observer(
            node, stepper, self.options, self.histories[grid_id], self.peaks[grid_id])

    def observe(self, observer):
        def on_step(**event):
            sample = self.observers.get(int(event["grid_id"]))
            if sample is not None:
                sample(**event)
            if observer is not None:
                observer(**event)
        return on_step

    def receipt(self, exp):
        from woof.prepared_single_domain_forecast import _devices_receipt

        if len(exp.domains) > 1:
            from woof.prepared_domain_tree_forecast import _devices_tree_receipt

            # A split nest whose birth time lies past the end of the run was
            # never built: it has no slabs to report.
            built = tuple(gid for gid in self.split_ids if gid in self.steppers)
            receipt = _devices_tree_receipt(
                exp, built, self.steppers, self.decisions, self.admission)
            for gid in built:
                row = receipt["grids"][f"d{gid:02d}"]
                row["dt_history"] = self.histories[gid]
                row["peak_memory_per_card"] = self.peaks[gid]
                row["ranked_peak_memory_per_card"] = self.steppers[gid].report.get(
                    "peak_memory_per_card")
            return receipt

        grid_id = int(exp.root.grid_id)
        return _devices_receipt(exp, self.steppers[grid_id],
                                self.decisions[grid_id], self.admission,
                                self.histories[grid_id], self.peaks[grid_id])
