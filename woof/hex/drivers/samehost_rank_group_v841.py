"""The ArWen-physics route on several cards: each rank's work as named operations, run by rank threads or by one
process per card (the default on Linux).

THE BREAKAGE THIS PREVENTS (woof.hex.rank_processes names the measurement): the ArWen-physics route ran every rank
as a thread of the forecast process, so on an ordinary CPython with the GIL every rank's kernel-launch work shared
one interpreter lock and more cards could be slower than fewer.  The MPAS-physics route moved to one process per
card on 2026-10-28 (8x RTX 5090: 8 cards about 7 s/step with threads, 0.145 s/step with processes); this module
gives the ArWen-physics route the same executor, so the two routes scale the same way on any Python.

How it is split.  ``samehost_forecast_v841._execute_samehost`` stays the one coordinator: it owns the clock, the
history and boundary writers, the receipts and every file.  Everything it used to do to ONE rank (build the stack,
step it, capture a history frame, read health, download a checkpoint) is an operation here, a function of that
rank's :class:`RankContext`.  The thread executor runs the operations on :class:`~woof.hex.partition_samehost_v841.SameHostRanks`
workers exactly as the coordinator's closures did; the process executor runs rank 0's in the forecast process and
ranks 1..N-1's in child processes (``woof.hex.rank_processes``), each child on its own card with its own
interpreter.  Both run the same operation code on the same inputs; halos move the same bytes in the same round
order (``partition_process_transport_v841``), so the words do not depend on the executor.

A child rebuilds the forecast's module state the way the forecast process built it (the door's mesh bind, the
driver's physics resolution) and then takes the forecast process's module constants (every upper-case data value
of the hexcore and woof modules), so a constant the host preparation rebound is the same in every rank.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from woof.hex import card_queue
from pathlib import Path
import socket
import sys
import time
import traceback
from types import MappingProxyType, SimpleNamespace

import numpy as np

MODULE = "woof.hex.drivers.samehost_rank_group_v841"

#: Host keys a child never needs: the global preparation (each child gets its own slices), the f000 humidity the
#: coordinator alone completes frames with, and the fingerprint seal (a thread of the forecast process).
_COORDINATOR_ONLY_HOST_KEYS = ("prepared", "constructor_values", "gwdo_host", "f000_surface_diagnostics",
                               "f000_start_humidity", "prepared_fingerprint_seal")
_SLICED_HOST_KEYS = ("prepared", "constructor_values", "gwdo_host", "f000_surface_diagnostics")


# --------------------------------------------------------------------------------------------------------------
# One rank's objects
# --------------------------------------------------------------------------------------------------------------

class RankContext:
    """One rank's resident objects and the per-rank state the coordinator's closures used to hold.

    ``device`` is the CUDA ordinal this process uses for the rank (0 in a rank process, which sees only its own
    card); ``card`` is the forecast's own device number for the rank, used in receipts and timeline events.
    """

    def __init__(self, *, rank, device, card, proof, forecast, host, schedule, output_root, layouts, tables,
                 stream, physics_scope, cp):
        self.rank, self.device, self.card = int(rank), int(device), int(card)
        self.proof, self.forecast, self.host = proof, forecast, host
        self.schedule, self.output_root = schedule, output_root
        self.layouts, self.tables = layouts, tables
        self.layout, self.table = layouts[self.rank], tables[self.rank]
        self.stream, self.physics_scope, self.cp = stream, physics_scope, cp
        self.stack = self.cache = self.exchanger = self.transport = None
        self.previous = None        # the surface updates the next step's physics reads
        self.forcing = None         # the dynamics tendencies carrier the next step's GF reads
        self.stochastic_sums = None  # the sums a perturbed member's ranks add (woof.hex.stochastic.RankSums)
        self.iau_forcing = None
        self.iau_index = self.rank  # index of this rank in its IAU forcing (0 in a rank process)
        self.active_interval = False
        self.gc = None

    def device_scope(self):
        """The rank's card and compute stream (the scope SameHostRanks gives every rank operation)."""
        cp = self.cp
        return cp.cuda.Device(self.device), (self.stream if self.stream is not None else nullcontext())


def local_host(host, layout):
    """The rank's host inputs: the global preparation sliced to the layout's local columns (construct_rank's
    own slicing, unchanged)."""
    from woof.hex.partition_local_mesh_v841 import slice_prepared_host
    from woof.hex.drivers.samehost_forecast_v841 import _prepared_attribute_view

    local = dict(host)
    for name in _SLICED_HOST_KEYS:
        # PreparedCudaInputs has init=False derived fields. Its legacy
        # dataclass slicer can mutate the source on replace() failure.
        # A plain attribute view leaves the global preparation intact.
        item = _prepared_attribute_view(host[name]) if name == "prepared" else host[name]
        local[name] = slice_prepared_host(item, layout)
    local["constructor_values"] = dict(local["constructor_values"])
    local["constructor_values"]["n_columns"] = layout.n_local_cells + int(host.get("regional") is not None)
    return local


def attach_view(host):
    """What ``arwen_surface_update.attach_host`` reads of the global host, without the global arrays."""
    mesh = host["prepared"].mesh
    arrays = {}
    order = mesh.arrays.get("cell_order_original")
    if order is not None:
        arrays["cell_order_original"] = np.asarray(order)
    view = SimpleNamespace(mesh=SimpleNamespace(dimensions=dict(mesh.dimensions), arrays=arrays,
                                                attrs=dict(getattr(mesh, "attrs", {}) or {})))
    return {"prepared": view, "surface_init_path": host["surface_init_path"], "physics_mode": host.get("physics_mode")}


def child_host(host, layout):
    """A rank process's host: its local slices plus every small global key, never a global array it does not
    read."""
    local = local_host(host, layout)
    for name in ("f000_start_humidity", "prepared_fingerprint_seal"):
        local.pop(name, None)
    return local


# --------------------------------------------------------------------------------------------------------------
# Operations: each runs on its rank's thread (thread executor) or in its rank's process (process executor)
# --------------------------------------------------------------------------------------------------------------

def op_construct(ctx, *, local, attach, arwen_checkout, stop_on_refusal, compile_cache_root, floor, admit_memory,
                 restart_entry, card_selection):
    """construct_rank: the rank's device stack on its card, in its own stream arena and physics scope."""
    from woof.hex.cuda_backend import KernelCache, require_cuda
    from woof.hex.drivers import samehost_restart_v841 as restart
    from woof.hex.drivers.samehost_forecast_v841 import rank_event

    cp, proof, forecast = ctx.cp, ctx.proof, ctx.forecast
    layout, device, rank = ctx.layout, ctx.device, ctx.rank
    rank_event(ctx.output_root, "prep.device_upload", "begin", rank, device,
               attrs={"local_cells": layout.n_local_cells, "card_selection": card_selection})
    memory = None
    with (cp.cuda.Device(device), ctx.stream if ctx.stream is not None else nullcontext(),
          ctx.physics_scope.rank(rank, device)):
        if device >= cp.cuda.runtime.getDeviceCount():
            raise ValueError(f"device {device} is not visible")
        # Share one verified CuPy image store across same-host ranks and prewarm so
        # identical non-shape-specialized modules compile once instead of N times.
        # CuPy keys entries by full source/options/compiler/arch (including baked shape
        # constants) and publishes via atomic temp-file replace.
        if (os.environ.get("WOOF_HEX_PER_RANK_CUPY_CACHE", "").strip().lower() in ("1", "true", "yes", "on")
                and os.environ.get("WOOF_HEX_RANK_PROCESS")):
            rank_cache = Path(compile_cache_root) / f"rank{rank}"
        else:
            rank_cache = Path(compile_cache_root)
        rank_cache.mkdir(parents=True, exist_ok=True)
        capability = require_cuda(device_id=device, min_compute=(12, 0), cache_dir=rank_cache)
        cache = KernelCache(capability=capability, cache_dir=rank_cache)
        # Same-card rank checks need the SUM of resident rank footprints.
        # A whole-mesh door estimate is a lower bound, not a per-rank cap.
        if admit_memory:
            memory = {"device": ctx.card, **proof.gpu_memory_admission(cp, minimum=int(floor))}
        if local is None:
            local = local_host(ctx.host, layout)
        elif isinstance(local, str) and local == "context":
            local = ctx.host   # a rank process's host is already its own slices (child_host)
        try:
            from woof.hex.cuda_suite_physics_v841 import bind_domain_ocean_ice
            bind_domain_ocean_ice(ctx.host.get("domain_ocean_ice", False))
            _gfs_ref = attach if attach is not None else ctx.host
            _gfs_init = _gfs_ref.get("surface_init_path")
            if _gfs_init is not None:
                _gfs_start = Path(str(_gfs_init) + ".gfs_v17.nc")
                if _gfs_start.exists():
                    from woof.core import gfs_v17_host as _gfs_v17_host
                    from woof.hex import turbo_controls as _tc_lift
                    _tc_lift.lift_engine_fwd_speed_shape_list()
                    from woof.hex import gfs_v17_class_memory
                    gfs_v17_class_memory.share_aerosol_months()
                    _gfs_mesh = _gfs_ref["prepared"].mesh
                    _gfs_total = int(_gfs_mesh.dimensions["nCells"])
                    _gfs_order = _gfs_mesh.arrays.get("cell_order_original")
                    _gfs_ids = np.asarray(layout.cell_l2g, dtype=np.int64)
                    _gfs_order = _gfs_ids if _gfs_order is None else np.asarray(_gfs_order, dtype=np.int64)[_gfs_ids]
                    if int(local["constructor_values"]["n_columns"]) == len(_gfs_order) + 1:
                        _donor = int(_gfs_mesh.attrs.get("regional_garbage_donor_cell", _gfs_total - 1))
                        _pos = np.flatnonzero(_gfs_ids == _donor)
                        if _pos.size == 1:
                            _gfs_order = np.append(_gfs_order, _gfs_order[_pos[0]])
                    _gfs_v17_host.register_start_file(_gfs_start, cells=_gfs_order, nmesh=_gfs_total)
            from woof.hex.stochastic import RankSums, StochasticConfig
            if len(ctx.layouts) > 1 and StochasticConfig.parse(ctx.host.get("stochastic")).enabled:
                ctx.stochastic_sums = RankSums(owned_cells=layout.n_owned_cells, owned_edges=layout.n_owned_edges,
                                               ranks=len(ctx.layouts))
                local = {**local, "stochastic_rank_sums": ctx.stochastic_sums}
            ctx.nudging_grid = (local["prepared"].mesh, local["prepared"].vertical)
            stack = proof._construct_device_stack(host=local, cache=cache, arwen_checkout=arwen_checkout,
                                                   backend_builder=forecast._backend_builder(ctx.host, arwen_checkout),
                                                   physics_rollback_snapshot=bool(stop_on_refusal),
                                                   **(restart.constructor_kwargs(restart_entry)
                                                      if restart_entry is not None else {}))
            from woof.hex import turbo_controls as _tc_rg
            if _tc_rg.fast_dycore_enabled():
                from woof.hex.cuda_driver_fast_v841 import install_fast_driver_methods
                from woof.hex.cuda_horizontal_fast_v841 import install_fast_horizontal_methods
                install_fast_driver_methods(stack["driver"])
                install_fast_horizontal_methods(stack["driver"].horizontal)
                if _tc_rg.fwd_speed_enabled():  # a region's boundary parts, as on one card (run_cuda_v841_forecast)
                    from woof.hex.cuda_regional_forecast_fast_v841 import install_fast_regional_methods
                    install_fast_regional_methods(stack["driver"])
            from woof.hex.arwen_surface_update import attach_host
            attach_host(stack["backend"], attach if attach is not None else ctx.host, ctx.schedule, ctx.output_root,
                        dt=float(forecast.DT_SECONDS), layout=layout, wave_ranks=(ctx.rank, ctx.layouts))
            stack["restart_forcing"] = (restart.restore_forcing(restart_entry, stack)
                                         if restart_entry is not None else None)
            from woof.hex.partition_overlap_v841 import interior_edges
            edge_mask = interior_edges(local["prepared"].mesh.arrays["cellsOnEdge"],
                                       n_owned_cells=layout.n_owned_cells,
                                       n_owned_edges=layout.n_owned_edges)
            edge_extent = stack["driver"].horizontal.nedges
            if edge_extent < edge_mask.size:
                raise ValueError("local device has fewer edges than the partition; prevents incomplete damping")
            edge_mask = np.pad(edge_mask, (0, edge_extent - edge_mask.size))
            stack["interior_edge_mask"] = cp.asarray(edge_mask)
            # Halo work is disposable. Native field widths do not refresh
            # every outer K3 value, and those discarded values can exceed
            # health limits while the owned forecast remains unchanged.
            # Every global cell and edge is checked by exactly one rank.
            stack["owned_health_extents"] = {
                stack["driver"].horizontal.ncells: layout.n_owned_cells,
                edge_extent: layout.n_owned_edges,
            }
            # The 2-5 km updraft-helicity maximum (and the 0-x km layers when asked for), as the one-card
            # ArWen driver writes it. THE BREAKAGE THIS PREVENTS (both-routes matrix, woof hex 0.4.14
            # candidate, 2026-11-06): the ranks never armed the layers, so a multi-card ArWen run rendered no
            # UH maps while the same run on one card did.
            from woof.hex.uh_layers import attach_rank
            stack["uh_layers_receipt"] = attach_rank(stack, local["prepared"].mesh, cp,
                                                     initial=restart_entry is None)
            if restart_entry is not None:
                from woof.hex.uh_layers import restore_words
                restore_words(stack.get("uh_layers"), restart_entry.get("uh_layers", {}))
            # The strongest 10 m wind of every step, on this rank's cells (woof.hex.wind_max).
            from woof.hex import wind_max
            wind_max.attach_rank(stack, cp, initial=restart_entry is None, physics=ctx.host.get("physics"))
            if restart_entry is not None:
                wind_max.restore_words(stack.get("wind_max"), restart_entry.get("wind_max", {}))
            # The GFS-format stream (WOOF_HEX_GFS_HISTORY, or a suite row that arms it) on this rank's owned cells;
            # the coordinator gathers every rank's rows at each frame and writes one gfs-sfcf file (gfs_history).
            # A resume continues the stream this rank's checkpoint entry carries.
            from woof.hex import gfs_history as _gfs_history
            from woof.hex.physics_suites import suite_gfs_history as _suite_gfs_history
            stack["gfs_history_receipt"] = _gfs_history.attach_rank(
                stack, cp, mesh=local["prepared"].mesh, n_owned=int(layout.n_owned_cells),
                suite_enabled=_suite_gfs_history(getattr(ctx.host.get("physics"), "suite", None)),
                initial=restart_entry is None,
                t_seconds=float(stack["driver"].atmosphere.state.time_seconds),
                dt_seconds=float(forecast.DT_SECONDS), restart=restart_entry)
        finally:
            # Construction also enqueues device-table uploads. Finish
            # them before a failed constructor releases scoped owners.
            cp.cuda.get_current_stream().synchronize()
    rank_event(ctx.output_root, "prep.device_upload", "end", rank, device)
    ctx.stack, ctx.cache = stack, cache
    ctx.forcing = stack["restart_forcing"]
    return memory


def op_initial_surface(ctx, *, surface_accumulators):
    """The rank's initial surface-accumulator snapshot (``_initial_rank_surface_updates`` for one rank)."""
    from woof.hex.drivers.samehost_forecast_v841 import _initial_rank_surface_updates
    values = _initial_rank_surface_updates(ctx.proof, [ctx.stack], [ctx.device], surface_accumulators, ctx.cp,
                                           streams=None if ctx.stream is None else [ctx.stream])[0]
    ctx.previous = values
    return None


def op_describe(ctx):
    """What the coordinator reads of a rank to build the halo schedule and check the configuration."""
    driver = ctx.stack["driver"]
    state = driver.atmosphere.state
    return {"configuration_sha256": driver.configuration_sha256,
            "n_species": int(state.scalars.shape[0]),
            "n_levels": int(state.rho.shape[0]), "cell_width": int(state.rho.shape[1]),
            "has_forcing": ctx.forcing is not None}


def op_setup_exchange(
    ctx,
    *,
    physics_rounds,
    regional,
    skip_d1: bool = False,
    skip_final_d: bool = False,
    trim_round_b: bool = False,
):
    """The rank's halo exchanger on its transport, bound to its driver.

    A limited-area rank exchanges its stage scalars before every scalar boundary adjust on EVERY rank
    (``_exchange_before_scalar_boundary_adjust``).  Before this was an operation the hook sat after the
    exchanger loop inside the IAU block, so it reached only the last rank and only with IAU: every other
    limited-area rank issued fewer D rounds than the regional round law requires.
    """
    from woof.hex.partition_samehost_v841 import SameHostHaloExchanger
    from woof.hex.drivers.samehost_forecast_v841 import _exchange_before_scalar_boundary_adjust

    exchanger = SameHostHaloExchanger(
        ctx.table,
        ctx.transport,
        expected_sequence=tuple(physics_rounds),
        skip_d1=bool(skip_d1),
        skip_final_d=bool(skip_final_d),
        trim_round_b=bool(trim_round_b),
    )
    driver = ctx.stack["driver"]
    exchanger.scalar_comm = getattr(ctx, "scalar_comm", None)
    if getattr(ctx, "stochastic_sums", None) is not None:
        ctx.stochastic_sums.communicator = exchanger.scalar_comm
    driver.halo_exchanger_v841 = exchanger
    exchanger.interior_edge_mask = ctx.stack["interior_edge_mask"]
    if regional:
        _exchange_before_scalar_boundary_adjust(driver.regional_v841, exchanger)
    elif exchanger.scalar_comm is not None:
        # The ordinary rank step is constructed independently of the single-card forecast.
        # Bind after the exchanger so the planner can check for rank agreement.
        from woof.hex import scalar_substep
        scalar_substep.install(driver)
    negotiate = getattr(ctx.transport, "negotiate_p2p", None)
    if negotiate is not None:
        negotiate()
    ctx.exchanger = exchanger
    # The replayed dynamics subcycle, by the one-card driver's rule on what this rank's card steps.
    from woof.hex.cuda_subcycle_graphs import attach_subcycle_graphs, graphs_enabled, why_no_graph
    cells = int(ctx.layout.n_local_cells)
    if graphs_enabled(cells):
        attach_subcycle_graphs(driver)
    else:
        from woof.hex.turbo_controls import fast_part_not_taken
        fast_part_not_taken("the replayed dynamics graph", why_no_graph(cells, False))
    return None


def op_iau(ctx, *, source, n_levels, cell_width):
    """A rank process's own IAU forcing: its local cells and edges of the increment the coordinator formed once."""
    from woof.hex.iau_native import iau_forcing_from_source
    forcing, receipt = iau_forcing_from_source(source, layouts=[ctx.layout], cp=ctx.cp, devices=[ctx.device],
                                               cell_widths=[int(cell_width)])
    ctx.iau_forcing, ctx.iau_index = forcing, 0
    return receipt


def op_collect_owned(ctx):
    from woof.hex.drivers.samehost_identity_v841 import collect_owned
    return collect_owned(ctx.layouts, ctx.rank, ctx.stack)


def op_capture(ctx, *, step, deferred):
    from woof.hex.drivers.samehost_forecast_v841 import _capture_rank
    return _capture_rank(ctx.proof, ctx.host, ctx.stack, step, ctx.schedule["labels"][step], deferred=deferred)


def op_release_preparation(ctx):
    from woof.hex.host_lifetime import release_preparation
    release_preparation(ctx.host)
    return None


def op_first_call(ctx):
    from woof.hex import f000_first_call
    # A limited-area seam is one column wider than the local cells (the garbage column); the first call's fields are
    # cut to the local cells, as the one-card driver cuts them (solve_cells), so the coordinator assembles them over the
    # owned union.  THE BREAKAGE THIS PREVENTS (bake 2, 11 Dec 2026, a 3 km region on arwen_mpas_column on two cards):
    # 'rank 0 cell: entity axis 78728 is not an expected extent (77377, 78727)' at the first step.
    return f000_first_call.read_arwen_first_call(ctx.stack["backend"], ctx.cp,
                                                 solve_cells=int(ctx.layout.n_local_cells))


def _nudging(ctx):
    """This rank's ``--nudge`` (woof.hex.nudging), formed at its first step, when the ranks can add their sums; or None."""
    if not hasattr(ctx, "nudging"):
        from types import SimpleNamespace

        from woof.hex import nudging

        ctx.nudging = None
        if os.environ.get(nudging.ENV):
            from woof.hex.stochastic import RankSums
            layout = ctx.layout
            sums = RankSums(owned_cells=layout.n_owned_cells, owned_edges=layout.n_owned_edges, ranks=len(ctx.layouts),
                            communicator=ctx.exchanger.scalar_comm)
            mesh, vertical = ctx.nudging_grid
            # Every local cell and edge is forced: this route's halo takes no tendencies from its owners.
            part = SimpleNamespace(rank=int(ctx.rank), allreduce=sums.allreduce, owned_cells=sums.owned_cells,
                                   owned_edges=sums.owned_edges, cells=np.asarray(layout.cell_l2g),
                                   edges=np.asarray(layout.edge_l2g), whole_cells=int(layout._global_cells),
                                   whole_edges=int(layout._global_edges))
            ctx.nudging = nudging.build(mesh=mesh, vertical=vertical, start=ctx.schedule["valid_times"][0],
                                        names=ctx.host["scalar_names"], cp=ctx.cp, part=part)
        ctx.nudging_grid = None
    return ctx.nudging


def op_advance(ctx, *, step, refl_due, first, card_selection, last=False, expected_time=None):
    """One composite step of this rank, with its halo rounds; the step body of the coordinator's ``advance``."""
    from woof.hex.drivers.samehost_forecast_v841 import rank_event
    from woof.hex.partition_executor_v841 import ExecutorError

    if expected_time is not None:
        # The process executor's half of SameHostRanks.step's clock check: every rank starts the step at the
        # coordinator's committed clock.
        before = float(ctx.stack["driver"].atmosphere.state.time_seconds)
        if before != float(expected_time):
            raise ExecutorError(f"rank {ctx.rank} clock {before} before step {step}, coordinator {expected_time}")
    if first:
        rank_event(ctx.output_root, "forecast.integrate", "begin", ctx.rank, ctx.device,
                   attrs={"step": step, "card_selection": card_selection})
        ctx.active_interval = True
    stack, exchanger = ctx.stack, ctx.exchanger
    from woof.hex.turbo_controls import set_step_context as _turbo_set_step
    _turbo_set_step(step, is_history=bool(refl_due or last))
    exchanger.begin_step(step)
    iau, index = ctx.iau_forcing, ctx.iau_index
    nudge = _nudging(ctx)

    def held_forcing(held, start, length, **context):
        if iau is not None:
            iau.add(index, held, start, length, **context)
        if nudge is not None:
            state = context["state"]
            nudge.apply(held, density=state.rho, theta_m=state.rho_theta / state.rho, scalars=state.scalars,
                        rho_edge=context["rho_edge"], normal_velocity=context["normal_velocity"], time_seconds=start)

    result = ctx.proof.execute_composite_step(driver=stack["driver"], backend=stack["backend"],
        scalar_names=ctx.host["scalar_names"], physics_geometry=stack["physics_geometry"],
        kernel_cache=stack["driver"].cache, previous_surface_updates=ctx.previous,
        dynamics_tendencies=ctx.forcing, refl_10cm_due=bool(refl_due),
        before_phase_two=exchanger.round_physics_candidate,
        **({} if iau is None and nudge is None else {"held_forcing": held_forcing}))
    atmosphere = stack["driver"].atmosphere
    exchanger.round_step_boundary(atmosphere.state, atmosphere.saved, result.dynamics_tendencies)
    exchanger.end_step()
    # After the boundary round: the halo edges around every owned cell's vertices hold this step's words.
    from woof.hex.uh_layers import rank_update
    rank_update(stack)
    from woof.hex import wind_max
    wind_max.rank_update(stack)
    if stack.get("gfs_history") is not None:
        from woof.hex import gfs_history as _gfs_history
        _gfs_history.rank_update(stack, t_seconds=float(step) * float(ctx.forecast.DT_SECONDS),
                                 dt_seconds=float(ctx.forecast.DT_SECONDS))
    ctx.previous = result.committed.surface_updates
    ctx.forcing = result.dynamics_tendencies
    return {"driver": asdict(result.committed.receipt),
            "backend": dict(result.backend_receipt), "clamp_d2h": result.clamp_d2h.as_dict(),
            "recovery": result.recovery.receipt()}


def after_advance(ctx, *, step, last, failed=False):
    """After the rank's stream fence: the step's timeline mark, and the interval's end on the last step."""
    from woof.hex.drivers.samehost_forecast_v841 import rank_event
    rank_event(ctx.output_root, "forecast.integrate", "mark", ctx.rank, ctx.device, attrs={"step": step})
    if last or failed:
        rank_event(ctx.output_root, "forecast.integrate", "end", ctx.rank, ctx.device, attrs={"step": step})
        ctx.active_interval = False


def op_clock(ctx):
    return float(ctx.stack["driver"].atmosphere.state.time_seconds)


def op_health(ctx, *, step):
    return ctx.forecast.step_health_gate(ctx.stack, step, ctx.cp)


def op_compile_manifest(ctx):
    return ctx.cache.compile_manifest()


def op_checkpoint(ctx):
    from woof.hex.drivers import samehost_restart_v841 as restart
    return restart.download_rank(ctx.stack, ctx.layout, ctx.forcing)


def op_collect_forcing(ctx, *, time_seconds):
    carrier = ctx.forcing
    if carrier is None:
        return None
    if float(carrier.time_seconds) != float(time_seconds):
        raise RuntimeError("final dynamics forcing does not share the committed clock")
    return {name: ctx.proof._host_array(getattr(carrier, name), ctx.cp) for name in ("rthdynten", "rqvdynten")}


def op_final(ctx):
    """The rank's receipts at the end of the run (compile timing, stochastic state, its halo rounds)."""
    out = {"compile_timing": ctx.cache.timing_receipt() if ctx.cache is not None else None,
           "exchange": ctx.exchanger.receipt() if ctx.exchanger is not None else None}
    driver = None if ctx.stack is None else ctx.stack["driver"]
    from woof.hex.turbo_controls import close_fast_parts
    out["fast_parts"] = close_fast_parts()
    if getattr(driver, "subcycle_graphs", None) is not None:
        out["fast_parts"]["dynamics_graph"] = driver.subcycle_graphs.receipt()
    if driver is not None and hasattr(driver, "stochastic"):
        out["stochastic"] = driver.stochastic.receipt()
    if ctx.iau_forcing is not None:
        out["iau"] = ctx.iau_forcing.receipt()
    if getattr(ctx, "nudging", None) is not None:
        out["nudging"] = ctx.nudging.record
    if ctx.rank == 0 and ctx.stack is not None:
        svc = getattr(ctx.stack.get("backend"), "_surface_updates", None)
        ocn = getattr(svc, "ocean", None) if svc is not None else None
        if ocn is not None and hasattr(ocn, "log_final_books"):
            ocn.log_final_books()
            out["coupled_ocean"] = ocn.receipt()
    return out


def op_wave_take(ctx):
    """A rank other than 0: its owned wave forcing of the step just ended (None elsewhere or with waves off)."""
    from woof.hex.waves import ArwenRankBinding
    binding = getattr(ctx.stack["backend"], "wave_binding", None)
    return binding.take() if isinstance(binding, ArwenRankBinding) else None


def op_wave_roughness(ctx, *, values=None):
    """A rank other than 0: its local columns' surface roughness from rank 0's wave service."""
    from woof.hex.waves import ArwenRankBinding
    binding = getattr(ctx.stack["backend"], "wave_binding", None)
    if isinstance(binding, ArwenRankBinding):
        binding.set_roughness(values)
    return None


def couple_waves(group, *, initial=False):
    """The coordinator's wave step for a rank group: rank 0's one service gets every rank's owned forcing.

    After every shared step (and once before step 1, ``initial``, for the first roughness), on rank 0's card and
    stream. THE BREAKAGE THIS PREVENTS: every rank process built its own whole-mesh wave model on its own cells'
    winds and they all wrote the same waves/ files (waves.attach_arwen). No-op with waves off or one rank.
    """
    from woof.hex import waves
    ctx0 = group.contexts[0]
    binding = getattr(ctx0.stack["backend"], "wave_binding", None)
    if binding is None or not getattr(binding, "peers", None):
        return
    pending = None if initial else group.call("wave_take")[1:]
    device, stream = ctx0.device_scope()
    with device, stream:
        values = waves.peer_roughness(binding) if initial else waves.couple_rank_group(binding, pending)
        ctx0.cp.cuda.get_current_stream().synchronize()
    if binding.service.options["roughness_feedback"]:
        group.call("wave_roughness", per_rank=[{"values": None}] + [{"values": value} for value in values])


def op_ocean_take(ctx):
    """A rank other than 0: its owned coupled-ocean flux accumulators for the coupling window just ended."""
    from woof.hex.ocean_coupled import CoupledOceanRankPeer
    svc = getattr(ctx.stack["backend"], "_surface_updates", None)
    ocn = getattr(svc, "ocean", None) if svc is not None else None
    return ocn.take_pending() if isinstance(ocn, CoupledOceanRankPeer) else None


def op_ocean_publish(ctx, *, payload=None, initial=False):
    """A rank other than 0: receive sliced ownership/SST/currents/ice from rank 0 and publish locally."""
    from woof.hex.ocean_coupled import CoupledOceanRankPeer
    if payload is None:
        return None
    svc = getattr(ctx.stack["backend"], "_surface_updates", None)
    ocn = getattr(svc, "ocean", None) if svc is not None else None
    if isinstance(ocn, CoupledOceanRankPeer):
        if initial:
            ocn.receive_initial(payload)
        else:
            ocn.receive_update(payload)
    return None


def couple_ocean(group, *, initial=False, restoring=False):
    """Coordinator's multi-rank coupled-ocean exchange: mirrors ``couple_waves``.

    On ``initial=True`` (once before capture(0) and step 1), rank 0 sends each peer rank its
    owned-cell ocean mask and initial ocean SST/currents/ice. After each step, if the coupling
    window has completed (``ocean._couple_due``), rank 0 gathers every peer's 2D owned flux
    accumulators, steps the single ocean once, and scatters updated sea-surface fields back.
    No-op with coupled ocean off or one rank.
    """
    from woof.hex.ocean_coupled import CoupledOcean
    ctx0 = group.contexts[0]
    svc = getattr(ctx0.stack["backend"], "_surface_updates", None)
    ocn = getattr(svc, "ocean", None) if svc is not None else None
    if not isinstance(ocn, CoupledOcean) or not getattr(ocn, "_multi_rank", False):
        return
    if initial:
        payloads = ocn.peer_initial_payloads(restoring=restoring)
        group.call("ocean_publish", initial=True,
                   per_rank=[{"payload": None}] + [{"payload": p} for p in payloads])
        return
    if not getattr(ocn, "_couple_due", False):
        return
    pending = group.call("ocean_take")[1:]
    device, stream = ctx0.device_scope()
    with device, stream:
        updates = ocn.couple_rank_group(pending)
        ctx0.cp.cuda.get_current_stream().synchronize()
    group.call("ocean_publish", initial=False,
               per_rank=[{"payload": None}] + [{"payload": u} for u in updates])


def wave_output(group, endpoint):
    """Rank 0 writes the run's wave frame at an output boundary (the one-card route's capture does the same)."""
    ctx0 = group.contexts[0]
    binding = getattr(ctx0.stack["backend"], "wave_binding", None)
    if binding is None:
        return
    device, stream = ctx0.device_scope()
    with device, stream:
        binding.service.output(float(endpoint))
        ctx0.cp.cuda.get_current_stream().synchronize()


def op_gfs_v17_interface_pressure(ctx, *, columns):
    """Whether this rank's seam runs the gfs_v17 group (None: it does not), with the owned columns of the interface
    pressure its host reads at step 1 when ``columns`` (``samehost_forecast_v841._gfs_v17_whole_mesh``)."""
    reader = getattr(ctx.stack["backend"], "gfs_v17_interface_pressure", None)
    if reader is None or not getattr(getattr(ctx.stack["backend"], "_seam", None), "_gfs_group", False):
        return None
    if not columns:
        return {"pressure": None}
    with ctx.cp.cuda.Device(ctx.device), (ctx.stream if ctx.stream is not None else nullcontext()):
        value = reader(ctx.stack["driver"].atmosphere, ctx.host["scalar_names"])
        owned = ctx.cp.asnumpy(value[:, : int(ctx.layout.n_owned_cells)])
    return {"pressure": owned}


def op_gfs_v17_whole_mesh(ctx, *, interface_pressure, cell_area):
    """Register the whole mesh's gfs_v17 set-up values for this rank's host (woof.core.gfs_v17_whole_mesh)."""
    from woof.core import gfs_v17_whole_mesh
    gfs_v17_whole_mesh.register(interface_pressure=interface_pressure, cell_area=cell_area)
    return None


def op_gfs_geometry(ctx):
    """This rank's owned latCell / lonCell / interface heights for the gfs-sfcf files (None: the stream is off)."""
    return ctx.stack.get("gfs_geometry") if ctx.stack.get("gfs_history") is not None else None


def op_gfs_take(ctx, *, step):
    """This rank's GFS-format rows at a history frame (gfs_history.rank_take; None: the stream is off)."""
    if ctx.stack.get("gfs_history") is None:
        return None
    from woof.hex import gfs_history as _gfs_history
    with ctx.cp.cuda.Device(ctx.device), (ctx.stream if ctx.stream is not None else nullcontext()):
        return _gfs_history.rank_take(ctx.stack, float(step) * float(ctx.forecast.DT_SECONDS))


OPS = {
    "wave_take": op_wave_take, "wave_roughness": op_wave_roughness,
    "ocean_take": op_ocean_take, "ocean_publish": op_ocean_publish,
    "release_preparation": op_release_preparation,
    "construct": op_construct, "initial_surface": op_initial_surface, "describe": op_describe,
    "setup_exchange": op_setup_exchange, "iau": op_iau, "collect_owned": op_collect_owned,
    "capture": op_capture, "first_call": op_first_call, "advance": op_advance, "clock": op_clock,
    "health": op_health, "compile_manifest": op_compile_manifest, "checkpoint": op_checkpoint,
    "collect_forcing": op_collect_forcing, "final": op_final,
    "gfs_v17_interface_pressure": op_gfs_v17_interface_pressure, "gfs_v17_whole_mesh": op_gfs_v17_whole_mesh,
    "gfs_geometry": op_gfs_geometry, "gfs_take": op_gfs_take,
}


# --------------------------------------------------------------------------------------------------------------
# Executor choice
# --------------------------------------------------------------------------------------------------------------

def executor_choice(requested, devices):
    """Which executor runs the ArWen-route ranks, and why (the MPAS route's rule, ``samehost_v842.executor_choice``).

    ``--samehost-ranks threads`` (or WOOF_HEX_SAMEHOST_RANKS=threads) keeps every rank a thread of this process.
    One process per card is the default wherever the host supports it.
    """
    from woof.hex.rank_processes import THREADS_ARE_SLOW, supported
    requested = (requested or os.environ.get("WOOF_HEX_SAMEHOST_RANKS") or "auto").strip().lower()
    if requested not in ("auto", "processes", "threads"):
        raise ValueError(f"unknown same-host rank executor {requested!r} (auto, processes or threads)")
    if len(tuple(devices)) < 2:
        return "threads", "one rank"
    if requested == "threads":
        return "threads", "requested"
    available, why = supported()
    if requested == "processes":
        if not available:
            raise ValueError(f"one process per card was requested but is not available here: {why}")
        return "processes", "requested"
    if available:
        return "processes", "default (one process per card)"
    print(f"woof hex: same-host ranks run as threads of one process: {why}. {THREADS_ARE_SLOW}", file=sys.stderr,
          flush=True)
    return "threads", why


def rank_host_parallelism(executor):
    if executor == "processes":
        return "one process per rank"
    gil = getattr(sys, "_is_gil_enabled", None)
    return "serialised (GIL)" if gil is None or gil() else "rank threads (free-threaded Python)"


def boundary_serial_enabled() -> bool:
    """Whether ``collect_owned`` runs rank by rank (``WOOF_HEX_BOUNDARY_SERIAL=1``) instead of all ranks at once."""
    value = os.environ.get("WOOF_HEX_BOUNDARY_SERIAL", "0").strip()
    if value not in ("0", "1"):
        raise ValueError("WOOF_HEX_BOUNDARY_SERIAL must be 0 or 1; prevents an ambiguous boundary collection mode")
    return value == "1"


# --------------------------------------------------------------------------------------------------------------
# The thread executor
# --------------------------------------------------------------------------------------------------------------

class ThreadRankGroup:
    """Every rank a thread of this process: the coordinator's closures, as operations on in-process contexts."""

    executor = "threads"

    def __init__(self, contexts, devices, *, cp, physics_scope, streams):
        self.contexts = list(contexts)
        self.devices = tuple(devices)
        self.cp, self.physics_scope, self.streams = cp, physics_scope, streams
        self.ranks = None
        self.time_seconds = None

    @property
    def failed(self):
        return self.ranks is not None and self.ranks.failed

    @property
    def sync_seconds(self):
        return list(self.ranks.sync_seconds) if self.ranks is not None else [0.0] * len(self.devices)

    @property
    def sync_calls(self):
        return list(self.ranks.sync_calls) if self.ranks is not None else [0] * len(self.devices)

    def construct(self, per_rank, setup_workers):
        from woof.hex.partition_samehost_v841 import SameHostRanks

        def construct_rank(rank):
            return OPS["construct"](self.contexts[rank], **per_rank[rank])
        # The existing workers already isolate CUDA device, stream and physics resources.
        # Same-card ranks retain serial admission of their summed resident footprint.
        if setup_workers > 1 and len(set(self.devices)) == len(self.devices):
            with SameHostRanks(self.devices, None, cp=self.cp, physics_scope=self.physics_scope,
                               streams=self.streams) as setup_ranks:
                return setup_ranks.call(construct_rank)
        return [construct_rank(rank) for rank in range(len(self.devices))]

    def initial_surface(self, surface_accumulators):
        from woof.hex.drivers.samehost_forecast_v841 import _initial_rank_surface_updates
        stacks = [ctx.stack for ctx in self.contexts]
        values = _initial_rank_surface_updates(self.contexts[0].proof, stacks, list(self.devices),
                                               surface_accumulators, self.cp, streams=self.streams)
        for ctx, value in zip(self.contexts, values):
            ctx.previous = value

    def local_call(self, name, **kwargs):
        """An operation that needs no rank worker (no device work), on every rank in order."""
        return [OPS[name](ctx, **kwargs) for ctx in self.contexts]

    def open(self, transport):
        from woof.hex.partition_samehost_v841 import SameHostRanks
        self.ranks = SameHostRanks(self.devices, transport, cp=self.cp, physics_scope=self.physics_scope,
                                   streams=self.streams)
        return self

    def call(self, name, *, per_rank=None, serial=None, **kwargs):
        operation = OPS[name]
        if serial is None:
            serial = boundary_serial_enabled() if name == "collect_owned" else False
        elif serial and name != "collect_owned":
            raise ValueError(f"serial execution is only supported for collect_owned, not {name!r}")
        runner = self.ranks._call_serial if serial else self.ranks.call
        values = runner(lambda rank: operation(self.contexts[rank], **kwargs,
                                               **({} if per_rank is None else per_rank[rank])))
        if name == "capture" and kwargs.get("deferred"):
            # The streamed-frame face (.result() and .field(name)) on every executor.
            from woof.hex.frame_transport import LocalFrame
            values = [LocalFrame(value, rank) if hasattr(value, "result") else value
                      for rank, value in enumerate(values)]
        return values

    def step(self, step, *, dt, last, **kwargs):
        def advance(rank):
            return OPS["advance"](self.contexts[rank], step=step, last=last, **kwargs)

        def completed(rank):
            after_advance(self.contexts[rank], step=step, last=last, failed=self.ranks.failed)
        advance.after_synchronize = completed
        results = self.ranks.step(advance, lambda rank: self.contexts[rank].stack["driver"].atmosphere.state.time_seconds,
                                  dt=dt)
        self.time_seconds = self.ranks.time_seconds
        return results

    def active_ranks(self):
        return [ctx.rank for ctx in self.contexts if ctx.active_interval]

    def end_intervals(self, step):
        from woof.hex.drivers.samehost_forecast_v841 import rank_event
        for ctx in self.contexts:
            # step() has drained every submitted worker. Include
            # ranks that completed before another rank failed.
            if ctx.active_interval:
                rank_event(ctx.output_root, "forecast.integrate", "end", ctx.rank, ctx.device,
                           attrs={"step": step, "failed": True})
                ctx.active_interval = False

    def final(self):
        return [OPS["final"](ctx) for ctx in self.contexts]

    def close(self):
        if self.ranks is not None:
            self.ranks.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, tb):
        try:
            self.close()
        except BaseException as close_error:
            if error is None:
                raise
            BaseException.add_note(error, f"same-host rank group close also failed: {type(close_error).__name__}: {close_error}")
        return False


# --------------------------------------------------------------------------------------------------------------
# The process executor
# --------------------------------------------------------------------------------------------------------------

class _Ready:
    """A rank process's captured frame, already on the host (the coordinator's PendingSnapshot interface)."""

    def __init__(self, arrays):
        self.arrays = arrays

    def result(self):
        return self.arrays

    def field(self, name):
        from concurrent.futures import Future
        future = Future()
        future.set_result(self.arrays[name])
        return future

    def release(self, name):
        self.arrays.pop(name, None)


def _attempt(function):
    try:
        return function(), None
    except Exception as error:
        return None, error


class _LocalBoundary:
    """Rank 0's own streamed boundary collection: its queued pinned copies and how each block is cut from them."""

    def __init__(self, header, hosts, transfer):
        self.header, self._hosts, self._transfer = header, hosts, transfer
        self.rank = 0
        self._done = False

    @property
    def names(self):
        return [entry["path"] for entry in self.header["entries"]]

    def field(self, name):
        from concurrent.futures import Future
        future = Future()
        try:
            if not self._done:
                self._transfer.wait()
                self._done = True
            future.set_result(self._hosts[name])
        except BaseException as error:
            future.set_exception(error)
        return future

    def release(self, name):
        self._hosts.pop(name, None)

    def stats(self):
        return dict(rank=0, transport="in process", kind="boundary", raw_bytes=None, wire_bytes=0, seconds=None)


class RankProcessFailed(RuntimeError):
    """A rank process raised in an operation; its traceback is in the forecast log and in this message."""


def _module_constants():
    """Every upper-case data value of the loaded hexcore and woof modules: what host preparation and the mesh bind
    may have rebound, for a rank process to take after its own bind."""
    allowed = (int, float, complex, str, bytes, bool, type(None), np.generic)

    def plain(value, depth=0):
        if isinstance(value, allowed):
            return True
        if depth > 6:
            return False
        if isinstance(value, np.ndarray):
            return value.dtype != object and value.nbytes <= (1 << 22)
        if isinstance(value, (tuple, list, frozenset)):
            return all(plain(item, depth + 1) for item in value)
        if isinstance(value, (dict, MappingProxyType)):
            return all(plain(key, depth + 1) and plain(item, depth + 1) for key, item in value.items())
        return False

    out = {}
    for name, module in list(sys.modules.items()):
        if module is None or not (name.startswith("woof.hex") or name.startswith("woof")):
            continue
        values = {}
        for key, value in list(vars(module).items()):
            # Public upper-case names only: an underscore name is a module's private cache (a preflight set, a
            # device table), and this process's would tell a rank process it had done work it has not.
            if key.isupper() and not key.startswith("_") and plain(value):
                values[key] = value
        if values:
            out[name] = values
    return out


def _apply_module_constants(constants):
    """Set the forecast process's module constants in this process (each module imported first if needed)."""
    import importlib
    applied, failed = 0, []
    for name, values in constants.items():
        module = sys.modules.get(name)
        if module is None:
            try:
                module = importlib.import_module(name)
            except BaseException as error:   # a module this rank never needs (a door-only tool)
                failed.append(f"{name}: {type(error).__name__}: {error}")
                continue
        for key, value in values.items():
            current = getattr(module, key, _MISSING)
            if current is _MISSING or not _same(current, value):
                setattr(module, key, value)
                applied += 1
    return {"constants_set": applied, "modules": len(constants), "modules_not_imported": failed}


_MISSING = object()


def _same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return left.shape == right.shape and left.dtype == right.dtype and bool(np.array_equal(left, right))
    try:
        return bool(left == right)
    except Exception:
        return False


def replay_spec(door_replay):
    """What a rank process needs to rebuild this process's module state: the door's request and driver argv
    (the mesh bind and the physics resolution are replayed), what the physics resolution registered here at run
    time, and every module constant as it is now."""
    from woof.hex import numerics, run_time_registry
    if door_replay is None:
        raise ValueError("one process per card on the WOOF-ArWen-physics route needs the door's request to rebuild "
                         "the forecast's module state in each rank process")
    return {"numerics": numerics.mode(), "repo": door_replay["repo"], "request": door_replay["request"],
            "driver_argv": list(door_replay["driver_argv"]), "constants": _module_constants(),
            "registrations": run_time_registry.snapshot(),
            "mesh_rows_text": mesh_rows_snapshot(),
            # The engine tree a run names is put on sys.path when it is first imported
            # (cuda_arwen_physics_v841); a rank process imports from the same places.
            "sys_path": list(sys.path)}


def mesh_rows_snapshot() -> list[str]:
    """The text of every runtime mesh-rows document this process reads ($WOOF_HEX_MESH_ROWS), for the rank requests."""
    from woof.hex import mesh_rows
    return [path.read_text() for path in mesh_rows.row_files() if path.is_file()]


def adopt_mesh_rows(texts) -> list[str]:
    """Make the forecast process's runtime mesh rows this rank process's own, when they are not on this host's disk.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.6, gfs_v17 15 km on 16 cards over two boxes, 9 Dec 2026): the door
    writes the own-mesh row (with the init's level count) beside --out on the lead host and names it in
    $WOOF_HEX_MESH_ROWS; a joined host's ranks found no such file, bound the mesh from its grid and static alone,
    and refused: "neither None nor ...native.static.nc declares nVertLevels".  The rows travel in the request and
    are written under this host's temporary directory, so every host binds the row the lead bound.
    """
    from woof.hex import mesh_rows
    if not texts or all(path.is_file() for path in mesh_rows.row_files()) and mesh_rows.row_files():
        return []
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix="gpuwm-hex-mesh-rows-"))
    paths = []
    for index, text in enumerate(texts):
        path = folder / f"rows-{index}.json"
        path.write_text(text)
        paths.append(str(path))
    os.environ[mesh_rows.MESH_ROWS_ENVIRONMENT] = os.pathsep.join(paths)
    return paths


def bootstrap(spec):
    """Rebuild the forecast process's module state here: numerics, the forecast process's run-time registrations,
    the door's mesh bind, the driver's physics resolution, then every module constant the forecast process holds.

    The registrations come first, as they did in the forecast process (the door resolves the physics before it
    binds): the bind admits the run's convection request against them (woof.hex.run_time_registry)."""
    for entry in reversed(spec.get("sys_path") or ()):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    from woof.hex import numerics, run_time_registry
    numerics.set_mode(spec["numerics"], source="same-host rank process request")
    registered = run_time_registry.replay(spec.get("registrations"))
    adopted = adopt_mesh_rows(spec.get("mesh_rows_text"))
    from woof.hex import forecast_door as door
    binding, driver = door._load_drivers(spec["repo"])
    if adopted:
        from woof.hex import mesh_rows as _mesh_rows
        for path in adopted:
            for name, row in _mesh_rows.apply_rows({}, binding.MeshBinding, rows=_mesh_rows.read_rows(path)).items():
                binding.MESH_BINDINGS.setdefault(name, row)
    door._bind(binding, driver, spec["request"])
    args = driver.parse_args(spec["driver_argv"])
    driver.resolve_driver_physics(args)
    driver.resolve_physics_backend_row(args)
    record = _apply_module_constants(spec["constants"])
    record["registrations_replayed"] = registered
    return driver, record


#: Bytes a time when the lead streams a file to a joined host.
FILE_CHUNK_BYTES = 64 * 2**20


def lead_only_files(host) -> list[str]:
    """Files a rank reads by path that only the lead host wrote: gfs_v17's start companion beside the physics init.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.6, gfs_v17 15 km on 16 cards over two boxes, 9 Dec 2026): every rank of
    the joined host refused at construct, "physics_order 'gfs_v17_group' runs GFS v17's physics group from the gfs_v17
    start door's companion file (<physics-init>.gfs_v17.nc); none was given": the lead writes
    ``<physics-init>.gfs_v17.nc`` on its own disk, and the joined host's ranks look for it by path on theirs.
    """
    init = (host or {}).get("surface_init_path")
    if init is None:
        return []
    base = Path(str(init))
    return sorted(str(path) for path in base.parent.glob(base.name + ".gfs_v17*") if path.is_file())


def send_files(link, paths) -> None:
    """Stream ``paths`` over ``link`` (chunks, then an empty chunk per file), in the order the plan names them."""
    for path in paths:
        with open(path, "rb") as handle:
            while True:
                chunk = handle.read(FILE_CHUNK_BYTES)
                link.send(chunk)
                if not chunk:
                    break


def receive_files(link, entries) -> list[str]:
    """Write the files the lead streams (``entries``: [{"path", "bytes"}]) at the same paths on this host."""
    written = []
    for entry in entries:
        target = Path(entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        size = 0
        with open(partial, "wb") as handle:
            while True:
                chunk = link.recv()
                if not chunk:
                    break
                handle.write(chunk)
                size += len(chunk)
        if size != int(entry["bytes"]):
            raise RuntimeError(f"{target}: received {size} bytes of {int(entry['bytes'])} from the lead host")
        os.replace(partial, target)
        written.append(str(target))
    return written


class ProcessRankGroup:
    """Rank 0 in this process, ranks 1..N-1 as child processes; one command at a time, replies in rank order."""

    executor = "processes"

    def __init__(self, contexts0, devices, tables, *, job, timeout, owner_paths=(), session=None, plan=None):
        from woof.hex.rank_processes import RankProcesses
        self.ctx = contexts0
        self.contexts = [contexts0]
        self.devices = tuple(int(device) for device in devices)
        self.size = len(self.devices)
        self.timeout = float(timeout)
        neighbours = {rank: [int(peer.peer) for peer in tables[rank].peers] for rank in range(self.size)}
        # Several hosts: rank 0 starts only its own host's ranks; the others are started by their host
        # (serve_joined_host) and link to rank 0 over TCP.  Halo socketpairs exist only between local ranks.
        self.session, self.plan = session, plan
        self.local = set(range(self.size)) if plan is None else set(plan.local_ranks(0))
        self.remote = sorted(set(range(self.size)) - self.local)
        neighbours = {rank: [peer for peer in peers if peer in self.local]
                      for rank, peers in neighbours.items() if rank in self.local}
        self.neighbours = neighbours
        self.group = RankProcesses(self.devices, neighbours, module=MODULE, timeout=self.timeout,
                                   job=str(job), owner_paths=owner_paths,
                                   ranks=sorted(self.local - {0}))
        import threading
        self._failure_lock = threading.Lock()
        self.failed = False
        self.failure = None
        self.time_seconds = None
        self.sync_seconds = [0.0] * self.size
        self.sync_calls = [0] * self.size
        self.records = []
        self.exit_codes = {}
        self.started = False

    # -- life cycle ----------------------------------------------------------------------------------------------

    def start(self, requests):
        """Start the children and hand each its request (module replay, layouts, tables, its rank's inputs)."""
        from woof.hex.rank_processes import SharedObjects
        sources = {}
        for request in requests[1:]:
            mesh = request["host"]["prepared"].mesh
            source = getattr(mesh, "partition_source_mesh", None)
            if source is not None and source is not mesh:
                sources.setdefault(id(source), source)
        # Each partition keeps its global mesh for mixing. Send those bytes once, as the MPAS route does,
        # instead of retaining a complete private copy in every child for the whole forecast.
        shared = (SharedObjects({f"partition-source-mesh-{index}": source
                                 for index, source in enumerate(sources.values())},
                                threads=max(1, min(os.cpu_count() or 1, 32))) if sources else None)
        if shared is not None:
            self.group.shared_fd = shared.fd
        if hasattr(self.group, "on_pre_kill"):
            self.group.on_pre_kill(self._pre_kill_quiesce)
        self.group.on_failure(self._child_failed)
        # A group made without __init__ (tests) is a one-host group.
        session, local_ranks = getattr(self, "session", None), getattr(self, "local", None)
        try:
            if session is not None:
                # A joined host that exits non-zero stops this host's ranks as a failed local rank would.
                if hasattr(session, "on_failure"):
                    session.on_failure(self._child_failed)
                # Each joined host learns its ranks and cards, then starts their processes; they link back here.
                files = lead_only_files(getattr(self.ctx, "host", None))
                plan = dict(host_of_rank=list(self.plan.host_of_rank), card_of_rank=list(self.plan.card_of_rank),
                            timeout=self.timeout,
                            files=[dict(path=path, bytes=os.path.getsize(path)) for path in files])
                for host in range(1, len(self.plan.hosts)):
                    session.host_link(host).send(plan)
                    send_files(session.host_link(host), files)
            self.group.start()
            self.started = True
            # This route has a separate frame channel. Use the idle local output sockets for
            # one integer collective, keeping it out of the command and asynchronous frame streams.
            if session is None and getattr(self.group, "output_links", None):
                from woof.hex.rank_processes import ProcessComm
                self.ctx.scalar_comm = ProcessComm(0, self.size, self.group.output_links)
                for request in requests[1:]:
                    request["scalar_ranks"] = self.size
            for rank in getattr(self, "remote", ()):
                self.group.step_links[rank] = session.rank_link("step", rank, self.timeout)
            self.halo_links = {peer: (self.group.halo_sockets[peer], self.group.halo_flags.pop(peer))
                               for peer in self.neighbours[0]}
            self._open_frame_links(session)

            def send(rank):
                # A rank on another host cannot map this host's shared objects: they travel in its request.
                local = (local_ranks is None or rank in local_ranks) and shared is not None
                self.group.step_links[rank].send(requests[rank], shared.persistent_id if local else None)
                requests[rank] = None
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=max(1, self.size - 1), thread_name_prefix="hex-rank-request") as pool:
                list(pool.map(send, range(1, self.size)))
        finally:
            # Children inherited their own descriptors before request delivery. Keep the parent's object IDs
            # alive until every sender has finished, then release both its descriptor and its references.
            if shared is not None:
                shared.close()
        return {"rank_processes": [dict(rank=rank, pid=process.pid) for rank, process in self.group.processes.items()],
                "rank_process_parent_pid": os.getpid()}

    def _open_frame_links(self, session):
        """Rank 0's receiver for every rank's frame data link (woof.hex.frame_transport): same-host ranks' shared
        segments, other hosts' streams (each host's ranks share one staging budget)."""
        from woof.hex.frame_transport import DataReceiver, StagingGroup
        self.receivers = {}
        self.frame_rows = []
        for rank, sock in sorted((getattr(self.group, "data_sockets", None) or {}).items()):
            self.receivers[rank] = DataReceiver(sock, rank=rank, shared=True, on_failure=self._data_failed)
        if hasattr(self.group, "data_sockets"):
            self.group.data_sockets = {}
        remote = list(getattr(self, "remote", ()))
        if remote and session is not None:
            hosts = {}
            for rank in remote:
                hosts.setdefault(int(self.plan.host_of_rank[rank]), []).append(rank)
            for host, ranks in sorted(hosts.items()):
                budget = StagingGroup(len(ranks))
                for rank in ranks:
                    link = session.rank_link("data", rank, self.timeout)
                    link.sock.settimeout(None)
                    self.receivers[rank] = DataReceiver(link.sock, rank=rank, shared=False,
                                                        on_failure=self._data_failed, budget_group=budget)

    def _latch_failure(self, reason):
        """Record the first originating failure atomically BEFORE publishing ``self.failed = True``."""
        lock = getattr(self, "_failure_lock", None)
        if lock is not None:
            with lock:
                if self.failure is None:
                    self.failure = str(reason)
                self.failed = True
        else:
            if self.failure is None:
                self.failure = str(reason)
            self.failed = True

    def _data_failed(self, reason):
        """A rank's frame data link broke: that frame has failed by name; the next command fails the run."""
        self._latch_failure(reason)

    def _streams(self, name, common):
        if not getattr(self, "receivers", None) or len(self.receivers) != self.size - 1:
            return False
        if os.environ.get("WOOF_HEX_FRAME_STREAM", "1").strip() == "0":
            return False
        return (name == "capture" and bool(common.get("deferred"))) or name == "collect_owned"

    def _local_collect(self):
        """Rank 0's own boundary collection: queued pinned copies, cut on the boundary writer's thread."""
        from woof.hex.drivers.samehost_identity_v841 import collect_owned_deferred
        from woof.hex.snapshot_transfer import SnapshotTransfer
        ctx = self.ctx
        cp = ctx.cp
        device, stream = ctx.device_scope()
        with device, stream, ctx.physics_scope.rank(ctx.rank, ctx.device):
            with SnapshotTransfer(cp) as transfer:
                header, hosts = collect_owned_deferred(ctx.layouts, ctx.rank, ctx.stack, transfer.download)
                transfer.seal()
            began = time.perf_counter()
            try:
                (ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()).synchronize()
            finally:
                self.sync_seconds[0] += time.perf_counter() - began
                self.sync_calls[0] += 1
        header["form"] = "local"
        return _LocalBoundary(header, hosts, transfer)

    def _pre_kill_quiesce(self, reason) -> bool:
        transport = self.ctx.transport
        quiesce = getattr(transport, "quiesce_p2p_before_kill", None)
        if quiesce is None:
            return True
        try:
            return bool(quiesce(reason))
        except Exception:
            return False

    def _child_failed(self, reason):
        self._latch_failure(reason)
        if getattr(self, "session", None) is not None:
            self.session.kill()   # every other host's process, and with it its ranks (parent-death signal)
        transport = self.ctx.transport
        if transport is not None:
            try:
                transport.abort(reason)
            except Exception:
                pass
        for link in self.group.step_links.values():
            link.shutdown()

    def abort(self, reason):
        """Rank 0's own abort point (the coordinator thread): a child's failure need not end this process."""
        self._aborted = True
        # Latch the initiating cause BEFORE tearing down children so induced child EOF cannot mask it.
        self._latch_failure(reason)
        if not self._pre_kill_quiesce(reason):
            # Rank 0 still holds un-drained P2P IPC imports: do NOT kill surviving child exporters
            # while this CUDA context remains alive! Raise so caller unwinds/terminates rank 0 first.
            from woof.hex.partition_samehost_transport_v841 import SameHostTransportError
            raise SameHostTransportError(
                f"rank 0 P2P IPC imports failed to drain/close during abort ({reason}); "
                "refusing to kill surviving exporters while imports remain live"
            )
        self.group.abort(reason)
        if self.ctx.transport is not None:
            try:
                self.ctx.transport.abort(reason)
            except Exception:
                pass

    # -- one command ---------------------------------------------------------------------------------------------

    def _send(self, name, common, per_rank, ranks=None):
        for rank in (range(1, self.size) if ranks is None else ranks):
            kwargs = dict(common)
            if per_rank is not None:
                kwargs.update(per_rank[rank])
            self.group.step_links[rank].send(("call", name, kwargs))

    def _receive(self, ranks=None):
        values, errors = {}, []
        ranks = list(range(1, self.size) if ranks is None else ranks)
        links = self.group.step_links
        remote = [rank for rank in ranks if getattr(links[rank], "inband", False)]
        replies = {}
        if len(remote) > 1:
            # Ranks on another host answer over TCP: each reply is read on its own thread (ProcessComm._gather0's
            # pattern), so one slow link does not hold the others; replies are still taken in rank order.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(32, len(remote)), thread_name_prefix="hex-rank-reply") as pool:
                pending = {rank: pool.submit(links[rank].recv) for rank in remote}
                for rank in ranks:
                    if rank not in pending:
                        replies[rank] = _attempt(links[rank].recv)
                for rank, future in pending.items():
                    replies[rank] = _attempt(future.result)
        else:
            for rank in ranks:
                replies[rank] = _attempt(links[rank].recv)
        for rank in ranks:
            reply, error = replies[rank]
            if error is not None:
                errors.append(f"rank {rank}: {type(error).__name__}: {error}")
                continue
            kind = reply[0]
            if kind == "ok":
                values[rank] = reply[1]
                seconds, calls = reply[2]
                self.sync_seconds[rank] = seconds
                self.sync_calls[rank] = calls
            else:
                errors.append(f"rank {rank}: {reply[1]}\n{reply[2]}")
        return values, errors

    def _local(self, name, kwargs, after=None):
        """Rank 0's operation in this process, in its card, stream and physics scope, then its stream fence."""
        ctx = self.ctx
        cp = ctx.cp
        device, stream = ctx.device_scope()
        scope = nullcontext() if name in _UNSCOPED else ctx.physics_scope.rank(ctx.rank, ctx.device)
        with device, stream, scope:
            result = OPS[name](ctx, **kwargs)
            began = time.perf_counter()
            try:
                if ctx.stream is not None:
                    ctx.stream.synchronize()
                else:
                    cp.cuda.get_current_stream().synchronize()
            finally:
                self.sync_seconds[0] += time.perf_counter() - began
                self.sync_calls[0] += 1
            if after is not None:
                after()
        return result

    def _call_serial(self, name, common, per_rank, after, stream, began):
        """Run ``collect_owned`` one rank at a time (rank 0, then ranks 1..size-1 sequentially)."""
        from woof.hex.frame_transport import FrameAck, LocalFrame
        kwargs0 = dict(common)
        if per_rank is not None:
            kwargs0.update(per_rank[0])
        try:
            if stream and name == "collect_owned":
                result0 = self._local_collect()
            else:
                result0 = self._local(name, kwargs0, after)
        except BaseException as error:
            self.abort(f"rank 0: {type(error).__name__}: {error}")
            raise
        send_common = dict(common, _frame_stream=True) if stream else common
        values = {}
        for rank in range(1, self.size):
            try:
                self._send(name, send_common, per_rank, ranks=(rank,))
            except BaseException as error:
                self.abort(f"rank {rank}: {type(error).__name__}: {error}")
                raise
            rank_values, errors = self._receive([rank])
            if errors:
                self.abort(errors[0])
                raise RankProcessFailed(f"{name} failed on a rank process: " + "\n".join(errors))
            value = rank_values[rank]
            if stream and isinstance(value, FrameAck):
                try:
                    value = self.receivers[rank].frame(value)
                except BaseException as error:
                    self.abort(f"rank frame: {type(error).__name__}: {error}")
                    raise
            values[rank] = value
        if stream:
            acknowledged = time.perf_counter() - began
            if name == "capture" and hasattr(result0, "result"):
                result0 = LocalFrame(result0, 0)
            self._frame_row(name, values, acknowledged)
        return [result0] + [values[rank] for rank in range(1, self.size)]

    def call(self, name, *, per_rank=None, after=None, serial=None, **common):
        from woof.hex.partition_executor_v841 import ExecutorError
        if self.failed:
            raise ExecutorError(f"a failed rank group cannot resume ({self.failure})")
        if serial is None:
            serial = boundary_serial_enabled() if name == "collect_owned" else False
        elif serial and name != "collect_owned":
            raise ValueError(f"serial execution is only supported for collect_owned, not {name!r}")
        stream = self._streams(name, common)
        began = time.perf_counter()
        if serial:
            return self._call_serial(name, common, per_rank, after, stream, began)
        self._send(name, dict(common, _frame_stream=True) if stream else common, per_rank)
        local_error = None
        result0 = None
        try:
            kwargs = dict(common)
            if per_rank is not None:
                kwargs.update(per_rank[0])
            if stream and name == "collect_owned":
                result0 = self._local_collect()
            else:
                result0 = self._local(name, kwargs, after)
        except BaseException as error:
            local_error = error
            self.abort(f"rank 0: {type(error).__name__}: {error}")
        values, errors = self._receive()
        if local_error is not None:
            for text in errors:
                BaseException.add_note(local_error, text)
            raise local_error
        if errors:
            self.abort(errors[0])
            raise RankProcessFailed(f"{name} failed on a rank process: " + "\n".join(errors))
        if stream:
            from woof.hex.frame_transport import FrameAck, LocalFrame
            try:
                for rank in range(1, self.size):
                    if isinstance(values[rank], FrameAck):
                        values[rank] = self.receivers[rank].frame(values[rank])
            except BaseException as error:
                self.abort(f"rank frame: {type(error).__name__}: {error}")
                raise
            acknowledged = time.perf_counter() - began
            if name == "capture" and hasattr(result0, "result"):
                result0 = LocalFrame(result0, 0)
            self._frame_row(name, values, acknowledged)
        return [result0] + [values[rank] for rank in range(1, self.size)]

    def _frame_row(self, name, values, acknowledged):
        """One receipt row per streamed frame: the forecast thread's wait, then (once every rank's words are here)
        each rank's bytes and seconds, same host against TCP (printed to the forecast log as one JSON line)."""
        import threading
        frames = [values[rank] for rank in range(1, self.size)]
        row = {"kind": "boundary" if name == "collect_owned" else "capture", "forecast_thread_seconds":
               round(acknowledged, 3), "ranks": None}
        self.frame_rows.append(row)
        del self.frame_rows[:-64]

        def watch():
            for frame in frames:
                for name_ in frame.names:
                    try:
                        frame.field(name_).exception()
                    except Exception:
                        pass
            row["ranks"] = [frame.stats() for frame in frames]
            tcp = [r for r in row["ranks"] if r["transport"] == "tcp"]
            row["last_field_seconds"] = max((r["seconds"] or 0.0 for r in row["ranks"]), default=0.0)
            row["tcp_raw_bytes"] = sum(r["raw_bytes"] for r in tcp)
            row["tcp_wire_bytes"] = sum(r["wire_bytes"] for r in tcp)
            print(json.dumps({"frame_transport": row}, default=str), flush=True)
        threading.Thread(target=watch, name="hex-frame-receipt", daemon=True).start()

    # -- the coordinator's calls -------------------------------------------------------------------------------

    def construct(self, per_rank, setup_workers):
        return self.call("construct", per_rank=per_rank)

    def initial_surface(self, surface_accumulators):
        self.call("initial_surface", surface_accumulators=surface_accumulators)

    def local_call(self, name, **kwargs):
        return self.call(name, **kwargs)

    def open(self, transport=None):
        """The step loop's scope: an error stops every rank; the children stay up for final() and close()."""
        return _StepScope(self)

    def step(self, step, *, dt, last, **kwargs):
        """One shared step: every rank starts at the committed clock and must end one dt later (the clock law of
        SameHostRanks.step); a rank process returns its clock with its receipts."""
        from woof.hex.partition_executor_v841 import ExecutorError
        expected = (self.time_seconds if self.time_seconds is not None
                    else float(OPS["clock"](self.ctx)))
        replies = self.call("advance", step=step, expected_time=expected, last=last, **kwargs,
                            after=lambda: after_advance(self.ctx, step=step, last=last))
        results = [replies[0]] + [reply[0] for reply in replies[1:]]
        after = [float(OPS["clock"](self.ctx))] + [float(reply[1]) for reply in replies[1:]]
        target = float(expected) + float(dt)
        if any(value != target for value in after):
            self.abort("rank clocks disagree after a step")
            raise ExecutorError(f"rank clocks after a step {after}, expected {target}")
        self.time_seconds = target
        return results

    def active_ranks(self):
        return [0] if self.ctx.active_interval else []

    def end_intervals(self, step):
        from woof.hex.drivers.samehost_forecast_v841 import rank_event
        ctx = self.ctx
        if ctx.active_interval:
            rank_event(ctx.output_root, "forecast.integrate", "end", ctx.rank, ctx.device,
                       attrs={"step": step, "failed": True})
            ctx.active_interval = False

    def final(self):
        """Every rank's end-of-run receipts; a rank process that has stopped is named instead."""
        out = [OPS["final"](self.ctx)]
        receivers = getattr(self, "receivers", None) or {}
        if receivers:
            out[0]["frame_transport"] = {
                "law": "woof.hex.frame_transport: same-host ranks' frames read in place from their shared segments; "
                       "other hosts' frames streamed on one TCP data link per rank, received in parallel",
                "receivers": [receiver.receipt() for _, receiver in sorted(receivers.items())],
                "frames": list(getattr(self, "frame_rows", []))}
        # A rank on another host has no process here; its link answers for it (a stopped one fails the receive).
        alive = [rank for rank in range(1, self.size)
                 if rank not in self.group.processes or self.group.processes[rank].poll() is None]
        for rank in alive:
            try:
                self.group.step_links[rank].send(("call", "final", {}))
            except Exception:
                pass
        values, errors = self._receive(alive)
        for rank in range(1, self.size):
            out.append(values.get(rank, {"rank_process": "stopped before its final receipts", "errors": errors}))
        return out

    def close(self, *, _suppress_failure: bool = False):
        if not self.started:
            return
        transport = self.ctx.transport
        receivers = list((getattr(self, "receivers", None) or {}).values())
        first_error = None
        collective_close_error = None
        collective_closed = False
        records = {}
        codes = {}
        try:
            try:
                self.group.rank0_responded()
            except BaseException as error:
                first_error = error
            for receiver in receivers:
                try:
                    receiver.begin_close()
                except Exception:
                    pass
            for rank in range(1, self.size):
                try:
                    self.group.step_links[rank].send(("close",))
                except Exception:
                    pass
            # NCCL/RCCL and P2P-IPC communicator destruction may rendezvous with peers.
            # Join it before waiting for the children's close acknowledgements, while
            # guaranteeing child reaping and supervisor teardown even if close raises.
            if transport is not None and getattr(transport, "collective_close", False):
                collective_closed = True
                try:
                    transport.close()
                except BaseException as error:
                    collective_close_error = error
                    self._latch_failure(f"rank 0 transport close failed: {type(error).__name__}: {error}")
                    if first_error is None:
                        first_error = error
            for rank in range(1, self.size):
                try:
                    reply = self.group.step_links[rank].recv()
                    if reply and reply[0] == "closed":
                        records[rank] = reply[1]
                except Exception:
                    pass
            try:
                codes = self.group.join(60.0 if not self.failed else 30.0)
                if any(code != 0 for code in codes.values()):
                    self.group.kill()
            except BaseException as error:
                if first_error is None:
                    first_error = error
                try:
                    self.group.kill()
                except Exception:
                    pass
        finally:
            for receiver in receivers:
                rrank = getattr(receiver, "rank", "?")
                try:
                    try:
                        drain = getattr(receiver, "drain", None)
                        if drain is not None and not self.failed and first_error is None:
                            drain(timeout=5.0)
                    finally:
                        receiver.close()
                except BaseException as error:
                    self._data_failed(f"data receiver for rank {rrank} close failed ({type(error).__name__}: {error})")
                    if not isinstance(error, Exception) and first_error is None:
                        first_error = error
                else:
                    if getattr(receiver, "failure", None) is not None:
                        self._data_failed(receiver.failure)
                    elif getattr(receiver, "closed_unfinished", 0) > 0:
                        self._data_failed(f"data receiver for rank {rrank} closed with "
                                          f"{receiver.closed_unfinished} unfinished frame(s)")
                    elif getattr(receiver, "_thread", None) is not None and receiver._thread.is_alive():
                        self._data_failed(f"data receiver thread for rank {rrank} did not stop on close")
                    elif getattr(receiver, "_return_thread", None) is not None and receiver._return_thread.is_alive():
                        self._data_failed(f"data receiver return thread for rank {rrank} did not stop on close")
            try:
                self.group.close()
            except Exception:
                pass
            if transport is not None and not collective_closed:
                try:
                    transport.close()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
            self.started = False
            session = getattr(self, "session", None)
            if session is not None:
                for rank in self.remote:
                    codes[rank] = records.get(rank, {}).get("exit_code")
                bad_any = {rank: code for rank, code in codes.items() if code != 0}
                try:
                    if bad_any or self.failed or first_error is not None:
                        session.kill()
                    else:
                        session.finish()
                except BaseException as error:
                    if first_error is None:
                        first_error = error
        suppress = _suppress_failure or getattr(self, "_aborted", False)
        try:
            from woof.hex.rank_processes import process_cpu_record
            rec0 = process_cpu_record(0)
        except BaseException as error:
            rec0 = {"rank": 0, "cpu_record_error": f"{type(error).__name__}: {error}"}
            if first_error is None:
                first_error = error
        self.records = [rec0] + [records.get(rank, dict(rank=rank, missing=True))
                                 for rank in range(1, self.size)]
        self.exit_codes = {str(rank): code for rank, code in codes.items()}
        self.close_error = first_error
        for rank, rec in sorted(records.items()):
            ft_fail = (rec.get("frame_transport") or {}).get("failure") if isinstance(rec, dict) else None
            if ft_fail:
                self._latch_failure(f"rank {rank}: {ft_fail}")
        child_close_errors = [
            f"rank {r}: {rec['transport_close_error']}"
            for r, rec in sorted(records.items())
            if isinstance(rec, dict) and rec.get("transport_close_error")
        ]
        bad = {rank: code for rank, code in codes.items() if code != 0}
        if not suppress:
            if first_error is not None:
                raise first_error
            if child_close_errors:
                raise RuntimeError("rank transport close failed: " + "; ".join(child_close_errors))
            if bad:
                raise RuntimeError(f"rank processes failed: {bad} ({self.failure or self.group.failure}); their "
                                   "tracebacks are in the forecast log")
            if self.failed:
                raise RuntimeError(f"rank group failed before close completed: {self.failure}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, tb):
        if error is not None:
            self.abort(f"coordinator: {type(error).__name__}: {error}")
        try:
            self.close(_suppress_failure=error is not None)
        except BaseException as close_error:
            if error is None:
                raise
            BaseException.add_note(error, f"rank processes close also failed: {type(close_error).__name__}: {close_error}")
        return False


class _StepScope:
    def __init__(self, group):
        self.group = group

    def __enter__(self):
        return self.group

    def __exit__(self, exc_type, error, tb):
        if error is not None:
            self.group.abort(f"coordinator: {type(error).__name__}: {error}")
        return False


# --------------------------------------------------------------------------------------------------------------
# A rank process
# --------------------------------------------------------------------------------------------------------------

def worker(job, rank, spec_text):
    """A rank process: rebuild the module state, build this rank's context, then serve the coordinator."""
    from woof.hex.rank_processes import (Link, SharedObjectsView, install_parent_kernel_store, process_cpu_record,
                                        set_parent_death_signal)
    set_parent_death_signal()
    # Before the request arrives: the forecast process's warm kernel store (rank_processes).
    install_parent_kernel_store()
    rank = int(rank)
    spec = json.loads(spec_text)
    idle = float(os.environ.get("WOOF_HEX_SAMEHOST_RANK_IDLE_SECONDS", "86400"))
    if "connect" in spec:
        # A rank on a host other than rank 0's (woof.hex.multihost): its step link is TCP to rank 0, which sends
        # its request there; the joined host's request socket carries nothing.
        from woof.hex.multihost import connect as _connect
        try:
            socket.socket(fileno=int(spec["request"])).close()
        except OSError:
            pass
        where = spec["connect"]
        wait = float(where.get("timeout", 3600))
        link = Link(_connect(where["address"], where["port"], where["token"], "step", rank, timeout=wait),
                    timeout=idle, name=f"step-{rank}-0")
        data = _connect(where["address"], where["port"], where["token"], "data", rank, timeout=wait)
        data_shared = False
    else:
        link = Link(socket.socket(fileno=int(spec["step"])), timeout=idle, name=f"step-{rank}-0")
        data = socket.socket(fileno=int(spec["data"])) if "data" in spec else None
        data_shared = True
    ctx = None
    code = 0
    sender = None
    try:
        if data is not None:
            from woof.hex.frame_transport import DataSender
            data.settimeout(None)
            sender = DataSender(data, rank=rank, shared=data_shared)
        shared = spec.get("shared")
        request = link.recv(None if shared is None else SharedObjectsView(int(shared)).resolve)
        ctx = _child_context(rank, spec, request)
        if "output" in spec:
            output = socket.socket(fileno=int(spec["output"]))
            if request.get("scalar_ranks"):
                from woof.hex.rank_processes import ProcessComm
                scalar = Link(output, timeout=idle, name=f"scalar-{rank}-0")
                ctx.scalar_comm = ProcessComm(rank, request["scalar_ranks"], {0: scalar})
            else:
                output.close()
        ctx.frame_sender = sender
        if sender is not None:
            from woof.hex.frame_transport import cuda_register, cuda_unregister
            sender.pool.unregister = cuda_unregister(ctx.cp)
            sender.pool.register = cuda_register(ctx.cp)
        while True:
            try:
                message = link.recv()
            except Exception:
                code = 1   # the forecast process closed this rank's link without a close: it stopped the run
                break
            if message[0] == "close":
                break
            _, name, kwargs = message
            try:
                result = _child_call(ctx, name, kwargs)
                link.send(("ok", result, (ctx.sync_seconds, ctx.sync_calls)))
                # The coordinator owns the delivered frame now. Do not keep
                # a second rank-sized history capture while waiting for RPC.
                result = None
            except BaseException as error:
                text = f"{type(error).__name__}: {error}"
                trace = traceback.format_exc()
                print(trace, file=sys.stderr, flush=True)
                if ctx.transport is not None:
                    try:
                        ctx.transport.abort(f"rank {rank}: {text}")
                    except Exception:
                        pass
                code = 1
                print(json.dumps(dict(rank=rank, pid=os.getpid(), failed=text)), file=sys.stderr, flush=True)
                try:
                    link.send(("error", text, trace))
                except Exception:
                    pass
                # The run cannot continue past a rank's failed command (ProcessRankGroup.call aborts the group on
                # any error), so this rank ends now, with code 1: its exit is what the supervisor watches
                # (RankProcesses._watch stops and reaps the other ranks, then releases rank 0's halo waits).
                # THE BREAKAGE THIS PREVENTS (global 10 km L127, 8 B300 ranks, 2026-11-27): rank 6 raised at
                # step 907, replied, and went back to wait for its next command; rank 0 was inside its own step
                # waiting on the halo rounds rank 6 would never send, so it never read the reply, and seven ranks
                # held their cards at full use until the run was killed by hand.
                break
    except BaseException as error:
        traceback.print_exc()
        print(json.dumps(dict(rank=rank, pid=os.getpid(), failed=f"{type(error).__name__}: {error}")),
              file=sys.stderr, flush=True)
        code = 1
    finally:
        close_error = None
        if getattr(ctx, "scalar_comm", None) is not None:
            ctx.scalar_comm.close()
        if sender is not None:
            # Another host's frames still on the wire are sent before this rank reports closed (rank 0's history
            # writer waits for them); a same-host rank's segments stay readable in rank 0 after it exits.
            try:
                sender.close(3600.0 if code == 0 else 5.0)
            except BaseException as error:
                close_error = f"{type(error).__name__}: {error}"
                if code == 0:
                    code = 1
            else:
                if code == 0 and (sender.failure is not None or sender.pool.unregister_failures > 0):
                    code = 1
        transport_close_error = None
        if ctx is not None:
            if ctx.gc is not None:
                try:
                    ctx.gc.exit()
                except Exception:
                    pass
            if ctx.transport is not None:
                try:
                    ctx.transport.close()
                except BaseException as error:
                    transport_close_error = f"{type(error).__name__}: {error}"
                    if code == 0:
                        code = 1
                    print(f"rank {rank}: transport close failed: {type(error).__name__}: {error}",
                          file=sys.stderr, flush=True)
        try:
            record = process_cpu_record(rank)
        except BaseException as error:
            record = {"rank": rank, "cpu_record_error": f"{type(error).__name__}: {error}"}
            if code == 0:
                code = 1
        record.update(exit_code=code)
        if transport_close_error is not None:
            record["transport_close_error"] = transport_close_error
        if sender is not None:
            try:
                ft_receipt = sender.receipt()
            except Exception as error:
                ft_receipt = {"rank": rank, "receipt_error": f"{type(error).__name__}: {error}"}
                if code == 0:
                    code = 1
                    record["exit_code"] = code
            if close_error is not None:
                ft_receipt["close_error"] = close_error
            record["frame_transport"] = ft_receipt
        try:
            link.send(("closed", record))
        except Exception:
            pass
        try:
            link.close()
        except Exception:
            pass
        sys.stdout.flush()
        sys.stderr.flush()
    return code


def _child_context(rank, spec, request):
    """This rank process's context: the forecast's modules rebuilt, its card, stream, physics scope and halo end."""
    grant = card_queue.granted()
    card = int(request["card"])
    if grant and 0 <= card < len(grant):
        # This process sees one card; the queue's grant list is narrowed to it (rank_event reads it).
        card_queue.put(os.environ, card_queue.CARDS, grant[card])
    driver, replay = bootstrap(request["replay"])
    import cupy as cp
    from woof.hex.drivers.samehost_forecast_v841 import _StepLoopGarbage
    from woof.hex.drivers.samehost_physics_scope_v841 import scoped_physics_resources
    from woof.hex.process_transport import process_halo_transport as ProcessHaloTransport

    cp.cuda.Device(0).use()
    stream = None
    if request["setup_stream"] == "rank":
        with cp.cuda.Device(0):
            stream = cp.cuda.Stream(non_blocking=True)
    scope_manager = scoped_physics_resources()
    scope = scope_manager.__enter__()
    ctx = RankContext(rank=rank, device=0, card=card, proof=driver.proof, forecast=driver, host=request["host"],
                      schedule=request["schedule"], output_root=request["output_root"], layouts=request["layouts"],
                      tables=request["tables"], stream=stream, physics_scope=scope, cp=cp)
    ctx.scope_manager = scope_manager
    ctx.replay_record = replay
    ctx.sync_seconds, ctx.sync_calls = 0.0, 0
    ctx.gc = _StepLoopGarbage()
    links = {int(peer): (socket.socket(fileno=int(sock_fd)), int(flag_fd))
             for peer, (sock_fd, flag_fd) in spec["halo"].items()}
    devices_here = [0] * len(request["tables"])
    with cp.cuda.Device(0):
        ctx.transport = ProcessHaloTransport(request["tables"], devices_here, rank, links, xp=cp,
                                             timeout=float(request["timeout"]),
                                             field_halo_indices=request["field_indices"],
                                             requested=request.get("process_transport"), nccl_uid=request.get("nccl_uid"),
                                             p2p_config=request.get("p2p_config"))
    return ctx


#: Operations that touch no physics resource: run without the rank's physics scope, as the thread executor runs
#: them (the initial surface snapshot ran on plain worker threads; describe/setup_exchange on the coordinator).
_UNSCOPED = frozenset({"initial_surface", "describe", "setup_exchange", "clock"})


def _child_streamed(ctx, name, kwargs):
    """A streamed frame (``capture`` with deferred copies, or ``collect_owned``): download into a lease of this
    rank's shared pool, fence, then reply with the frame's description only (woof.hex.frame_transport)."""
    from woof.hex.frame_transport import lease_scope
    cp, sender = ctx.cp, ctx.frame_sender
    lease = sender.pool.lease("capture" if name == "capture" else "boundary")
    lease.mark_dma_pending()
    dma_synced = False
    try:
        scope = ctx.physics_scope.rank(ctx.rank, ctx.device)
        with cp.cuda.Device(ctx.device), (ctx.stream if ctx.stream is not None else nullcontext()), scope, \
                lease_scope(lease):
            if name == "capture":
                result = OPS["capture"](ctx, **kwargs)
                transfer = None
            else:
                from woof.hex.drivers.samehost_identity_v841 import collect_owned_deferred
                from woof.hex.snapshot_transfer import SnapshotTransfer
                with SnapshotTransfer(cp) as transfer:
                    header, hosts = collect_owned_deferred(ctx.layouts, ctx.rank, ctx.stack, transfer.download)
                    transfer.seal()
            began = time.perf_counter()
            try:
                (ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()).synchronize()
            finally:
                ctx.sync_seconds += time.perf_counter() - began
                ctx.sync_calls += 1
        if name == "capture":
            arrays = result.result() if hasattr(result, "result") else result
            result = None
            dma_synced = True
            lease.mark_dma_done()
            return sender.publish("capture", arrays, lease)
        transfer.wait()
        dma_synced = True
        lease.mark_dma_done()
        derive = header["derive"]
        if sender.shared:
            header["form"] = "local"
            arrays = hosts
        else:
            # Another host: send each owned block (owned entities and its tail), not the halo.
            from woof.hex.drivers.samehost_identity_v841 import _derive_block
            header["form"] = "owned"
            arrays = {path: _derive_block(hosts[path], *derive[path], contiguous=False) for path in hosts}
        return sender.publish("boundary", arrays, lease, header=header)
    except BaseException:
        if not dma_synced:
            try:
                with cp.cuda.Device(ctx.device):
                    (ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()).synchronize()
                dma_synced = True
            except BaseException:
                pass
        if dma_synced:
            lease.release()
        else:
            lease.taint()
        raise


def _child_call(ctx, name, kwargs):
    cp = ctx.cp
    if kwargs.pop("_frame_stream", False) and getattr(ctx, "frame_sender", None) is not None:
        return _child_streamed(ctx, name, kwargs)
    if name == "advance" and ctx.gc is not None and not ctx.gc._active:
        ctx.gc.enter()
    if name in ("clock", "describe", "setup_exchange"):
        return OPS[name](ctx, **kwargs)
    if name == "final":
        out = OPS["final"](ctx)
        out["transport"] = ctx.transport.receipt() if ctx.transport is not None else None
        out["physics_resource_scope"] = ctx.physics_scope.receipt() if hasattr(ctx.physics_scope, "receipt") else None
        out["module_replay"] = ctx.replay_record
        return out
    scope = nullcontext() if name in _UNSCOPED else ctx.physics_scope.rank(ctx.rank, ctx.device)
    with cp.cuda.Device(ctx.device), (ctx.stream if ctx.stream is not None else nullcontext()), scope:
        result = OPS[name](ctx, **kwargs)
        began = time.perf_counter()
        try:
            (ctx.stream if ctx.stream is not None else cp.cuda.get_current_stream()).synchronize()
        finally:
            ctx.sync_seconds += time.perf_counter() - began
            ctx.sync_calls += 1
        if name == "advance":
            step = int(kwargs["step"])
            after_advance(ctx, step=step, last=bool(kwargs.get("last", False)))
            ctx.gc.after_step(step)
            result = (result, OPS["clock"](ctx))
    if name == "capture":
        # The coordinator assembles frames from host copies; a deferred capture is finished here, after the fence.
        result = result.result() if hasattr(result, "result") else result
    return result


if __name__ == "__main__":
    raise SystemExit(worker(sys.argv[1], sys.argv[2], sys.argv[3]))


def serve_joined_host(arguments) -> int:
    """A joined host of an engine-column ``--hosts`` run: start this host's ranks, wait for them, report.

    Rank 0's host sends the plan (each rank's host and card); this host starts its own ranks as processes, each
    linking to rank 0 over TCP and taking its whole request (module replay, registries, tables, its sliced inputs)
    from rank 0 there, so this host prepares nothing itself.  This process exits with the worst rank code; rank 0's
    host stopping stops it (the lifeline), and its rank processes die with it (parent-death signal).
    """
    from pathlib import Path as _Path
    from woof.hex import multihost
    from woof.hex.rank_processes import RankProcesses
    session = multihost.current()
    plan = session.host_link().recv()
    # Files only the lead wrote (gfs_v17's start companion), at the same paths here, before any rank starts.
    receive_files(session.host_link(), plan.get("files", []))
    host = int(session.host_index)
    local = [rank for rank, owner in enumerate(plan["host_of_rank"]) if int(owner) == host]
    os.environ["WOOF_HEX_PROCESS_TRANSPORT"] = "nccl"
    out = _Path(getattr(arguments, "out", None) or ".").resolve()
    out.mkdir(parents=True, exist_ok=True)
    connect = dict(session.connect_spec(), timeout=float(plan["timeout"]))
    group = RankProcesses(tuple(int(card) for card in plan["card_of_rank"]), {rank: [] for rank in local},
                          module=MODULE, timeout=float(plan["timeout"]), job=str(out), ranks=local, connect=connect)
    group.rank0_grace = None
    print(json.dumps({"joined_host": host, "ranks": local, "cards": [plan["card_of_rank"][r] for r in local]}),
          flush=True)
    group.start()
    for link in group.request_links.values():
        link.close()
    codes = group.join(30 * 24 * 3600.0)
    session.finish()
    worst = max((abs(int(code)) if code is not None else 1 for code in codes.values()), default=0)
    print(json.dumps({"joined_host": host, "exit_codes": {str(k): v for k, v in codes.items()}}), flush=True)
    return 0 if worst == 0 else 1
