"""CPU admission for permanently resident ranks, grouped by physical card."""
from __future__ import annotations

from dataclasses import replace
from math import ceil, prod
from types import SimpleNamespace

from woof.core.devices import (DEVICES_OFF, DeviceOptions, DevicesRefused,
                                refuse_unrouted_devices, validate_device_road)

GIB = 2**30
# Optional per-rank history storage. A rank whose complete conservative
# carrier census exceeds the cap always uses the producer-fenced direct
# copy, including when one requested field subset would fit by itself.
FRAME_SNAPSHOT_LIMIT_BYTES = 4 * GIB


def _span_bytes(spans):
    total = end = 0
    for left, right in sorted(spans):
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def priced_host_live_bytes(inventory, geography, boundaries=None):
    """Unique already allocated host bytes of the supplied prepared bundle.

    Store/geography arrays and materialized forcing intervals are counted;
    no lazy interval is loaded to earn admission credit. File-backed arrays
    are excluded because their reclaimable pages can already be included in
    the OS available-memory reading. Aliases across both terms count once.
    The caller caps each credit at the matching estimate term.
    """
    import numpy as np
    from woof.ingest.prepared_mmap import is_file_backed_array

    def spans(arrays):
        result = []
        for array in arrays:
            if not isinstance(array, np.ndarray) or not array.flags.c_contiguous:
                continue
            if is_file_backed_array(array):
                continue
            start = int(array.__array_interface__["data"][0])
            if array.nbytes:
                result.append((start, start + int(array.nbytes)))
        return result

    store = spans(list((inventory or {}).values()) + list((geography or {}).values()))
    fields = []
    intervals = getattr(boundaries, "intervals", ())
    if isinstance(intervals, (tuple, list)):
        for interval in intervals:
            for boundary in interval.fields.values():
                for side in (boundary.west, boundary.east,
                             boundary.south, boundary.north):
                    fields.extend(array for _, array in side.array_items())
    boundary = spans(fields)
    store_bytes = _span_bytes(store)
    return {"host_store_bytes": store_bytes,
            "host_boundary_bytes": _span_bytes(store + boundary) - store_bytes}


def inventory_shapes(cfg):
    """Conservative carrier census from the resident allocation inventories.

    Physics persistents include rebuilt operands, so this is an upper bound
    until a prepared bundle supplies its actual carrier inventory.
    """
    from woof.core import preflight as pf
    from woof.state_serialization_contract import serialized_state_attrs
    from woof.io.restart import (DRIVER_TENDENCY_ATTRS, SERIALIZED_SCRATCH_SLOTS,
                                  TENDENCY_REQUIRED_COMPONENTS)
    shapes = {"state/" + key: shape
              for key, shape in pf.state_array_shapes(cfg).items()
              if key in serialized_state_attrs(cfg)}
    if getattr(cfg, "chem_sets", ""):
        from woof.core.device_inventory import chem_state_array_shapes
        from woof.core.chem_history import history_schema
        from woof.chem_table import load
        from tilestream.sfire_smoke import OLD_MU_KEY, time_row_key
        chem = chem_state_array_shapes(cfg)
        shapes.update({"state/" + key: shape for key, shape in chem.items()
                       if key.startswith(("chem_", "chemdiag_"))})
        shapes[OLD_MU_KEY] = (cfg.ny, cfg.nx)
        shapes.update({time_row_key(row): (cfg.nz, cfg.ny, cfg.nx)
                       for row in load(cfg).transported})
        # Diagnostics can alias carriers; counting them separately bounds
        # snapshots and host stores even when a source adds an output row.
        shapes.update({"diag/chem/" + name: spec[0]
                       for name, spec in history_schema(cfg).items()})
    # Terrain drag is read-only geography, never a carrier exchanged at
    # every step or retained in an output snapshot.  Price it in geography
    # below, and in each rank's resident physics allocation.
    shapes.update({"driver/" + key: shape
                   for key, shape in pf.physics_array_shapes(cfg).items()
                   if not key.startswith("terrain_drag/")})
    # The resident inventory counts shared backing once. Seam copies and
    # snapshots operate on the logical fields, which have distinct grids.
    for stack in DRIVER_TENDENCY_ATTRS:
        entries = {component: f"driver/{stack}/{component}"
                   for component in TENDENCY_REQUIRED_COMPONENTS}
        if any(path in shapes for path in entries.values()):
            for component, path in entries.items():
                shapes.setdefault(path, (cfg.nz, cfg.ny + int(component == "rv"),
                                         cfg.nx + int(component == "ru")))
    shapes.update({"scratch/" + key: shape
                   for key, shape in pf.scratch_slot_registry(cfg).items()
                   if key in SERIALIZED_SCRATCH_SLOTS or key == "refl_10cm"})
    if int(cfg.bl_pbl_physics) == 17:
        # K-epsilon's fields name the transported scalars a second time, and
        # a store and a seam hold each name's copy.
        from woof.core.physics_inventory import pbl_advected_scalars
        shapes.update({f"driver/fields/{name}": (cfg.nz, cfg.ny, cfg.nx)
                       for name in pbl_advected_scalars(cfg)})
    from woof.config import radiation_scheme_ids
    if 3 in radiation_scheme_ids(cfg):
        # CAM keeps its absorptivities between longwave calls, 224 B/cell at
        # 49 levels, and its clock as two double planes (four words).
        from woof.core.cam3_memory import RETAINED_FIELDS, allocation_shapes
        held = allocation_shapes(cfg.nz, cfg.ny, cfg.nx)
        shapes.update({
            f"radiation/owned/0/{name}":
                (held[f"cam3/retained/{name}"][1][1], cfg.ny, cfg.nx)
            for name in sorted(RETAINED_FIELDS)})
        shapes["radiation/owned/0/absorption_clock"] = (4, cfg.ny, cfg.nx)
    return {key: shape for key, shape in shapes.items()
            if len(shape) >= 2 and shape[-2] in (cfg.ny, cfg.ny + 1)
            and shape[-1] in (cfg.nx, cfg.nx + 1)}


def _arrays(cfg):
    import numpy as np
    return {name: SimpleNamespace(shape=shape, ndim=len(shape),
                                 dtype=np.dtype("float32"),
                                 flags=SimpleNamespace(c_contiguous=True))
            for name, shape in inventory_shapes(cfg).items()}


def priced_template_live_bytes(template, cfg, *, device):
    """A lower bound on the template's already allocated, priced bytes.

    Only names in the resident inventories are eligible. Count overlapping
    contiguous device spans once, so aliases cannot buy room twice. Kernel
    tables, context memory, unpriced objects and other live allocations earn
    no credit. The admission also caps this at its template price.
    """
    from woof.core import preflight as pf

    arrays = [getattr(template, name, None) for name in pf.state_array_shapes(cfg)]
    scratch = getattr(template, "_scratch", {})
    arrays.extend(scratch.get(name) for name in pf.scratch_slot_registry(cfg)
                  if not name.startswith("lbc_"))
    driver = getattr(template, "physics", None)
    for path in pf.physics_array_shapes(cfg):
        value = driver
        for name in path.split("/"):
            value = value.get(name) if isinstance(value, dict) else getattr(value, name, None)
            if value is None:
                break
        arrays.append(value)
    spans = []
    for array in arrays:
        if (getattr(getattr(array, "device", None), "id", None) != device
                or not getattr(getattr(array, "flags", None), "c_contiguous", False)):
            continue
        start = getattr(getattr(array, "data", None), "ptr", None)
        size = getattr(array, "nbytes", 0)
        if start is not None and size > 0:
            spans.append((int(start), int(start) + int(size)))
    return _span_bytes(spans)


def frame_snapshot_budget(cfg) -> int:
    """Optional history-copy capacity shared by admission and the runtime.

    A small requested frame does not prove that later frames will remain
    small. Eligibility is fixed from the complete conservative carrier
    inventory, so a large rank never builds a growing partial snapshot
    cache. Its direct-copy fallback fences the next producer until DMA
    completes. Eligible ranks keep the existing overlap capacity.
    """
    full_inventory_bytes = sum(prod(shape) * 4
                               for shape in inventory_shapes(cfg).values())
    return (FRAME_SNAPSHOT_LIMIT_BYTES
            if full_inventory_bytes <= FRAME_SNAPSHOT_LIMIT_BYTES else 0)


def rank_lake_column_bounds(specs, lake_mask):
    """Per rank, the lake-eligible columns inside its compute window.

    THE BREAKAGE THIS PREVENTS (open-defects ledger A13, 2026-10-05): a
    rank's sparse CLM lake work arrays (``lake/columns``, ``lake/static``,
    ``lake/gather_work``, forcing, outputs, the arena) are allocated at the
    rank's own lake column count (``woof.core.lake.LakeModel``), but
    admission priced them at every column of the rank: 0.75 GiB of price
    per 2x2 rank of the HRRR grid, part of the refusal of full HRRR on four
    32 GB cards.  ``lake_mask`` is any 2-D array that is nonzero wherever
    the run's ``lakemask`` can be 1 (an upper bound is enough; a smaller
    count is never charged).  Windows wrap on periodic axes like a gather.
    """
    import numpy as np
    mask = np.asarray(lake_mask) != 0
    ny, nx = mask.shape
    counts = []
    for spec in specs:
        rows = np.arange(spec.cj0, spec.cj0 + spec.cny) % ny
        cols = np.arange(spec.ci0, spec.ci0 + spec.cnx) % nx
        counts.append(int(mask[np.ix_(rows, cols)].sum()))
    return counts


def cached_margin_bytes(estimate) -> int:
    """The part of a forecast price the allocator can give back.

    The pool margin covers blocks the pool keeps for reuse.  When a request
    does not fit, CuPy frees every cached block and asks again, so a card
    without room for the margin still runs.  A suite whose arrays the
    itemization is measured short on (``FORECAST_ITEMIZATION_GAP_ROWS``) needs
    its margin, and has none to give back.
    """
    from woof.core import preflight as pf
    if estimate.headroom > pf.FORECAST_POOL_HEADROOM:
        return 0
    return max(0, int(estimate.alloc_estimate_bytes) - int(estimate.subtotal_bytes))


def estimate_devices(exp, *, options=None, max_map_factor=1.0,
                     forcing_intervals=None, forcing_interval_seconds=3600.0,
                     vram_gib=None, profile=None, inventory=None,
                     geography=None, source=None, profiles=None, budgets=None,
                     streaming_boundaries=False, lake_mask=None, mynn_width=None):
    """Price rank resident envelopes, packed bands, template, and pinned host.

    The lazy rank APIs own halo and decomposition validation. No device is
    opened here. Repeated ids sum all resident ranks on that card. Optional
    frame snapshots use only the space left by the required allocations in
    ``budgets``; the returned rank limits also bound their runtime buffers.
    A preparation head uses one reusable device interval while retaining
    the complete host series as its segments arrive.  ``lake_mask`` (see
    :func:`rank_lake_column_bounds`) prices each rank's sparse lake arrays
    at its own lake columns instead of every column.  ``mynn_width`` prices
    every rank's MYNN workspace at that many columns (:func:`fit_tree_mynn_width`)
    instead of the narrowest.
    """
    from woof.core import preflight as pf
    from woof.core.streaming import ranked_halo, ranked_specs
    from woof.core.mynn_pbl_scratch import (
        mynn_pricing_rank_chunk, mynn_rank_chunk_candidates)
    from woof.ingest.prepared_store import default_slab_rows
    from tilestream.harness import tile_config
    from tilestream.multigpu import MultiGPUError, seam_plan, _bands
    if len(exp.domains) != 1:
        # A tree is priced grid by grid through estimate_devices_tree,
        # which calls this once per split grid as a one-grid experiment.
        refuse_unrouted_devices(exp, "rank memory admission for a nested tree "
                                "(estimate_devices_tree prices a tree)")
    options = exp.devices if options is None else options
    cfg = exp.root.run
    # The byte bound each device rank's pool margin carries (A13), or
    # None when the measured ratio must stand: this suite matches an
    # itemization-gap row, or has no rank-scale receipt
    # (pf.rank_pool_residue_cap_bytes, pf.RANK_POOL_RESIDUE_SUITES).
    rank_cap = pf.rank_pool_residue_cap_bytes([cfg])
    rank_basis = pf.rank_pool_residue_basis([cfg])
    if options.enabled:
        from woof.core.devices import validate_ranked_physics
        validate_ranked_physics(cfg)
    try:
        halo = ranked_halo(cfg, max_map_factor=max_map_factor)
        specs = ranked_specs(cfg, options, halo=halo)
    except (ValueError, RuntimeError) as error:
        raise DevicesRefused(f"[devices] split refused before allocation: {error}") from error
    active = max(int(cfg.spec_zone), int(cfg.relax_zone)) if cfg.specified else 0
    for rank, spec in enumerate(specs):
        if min(spec.interior_nx, spec.interior_ny) < max(halo + 1, 2 * active + 1):
            raise DevicesRefused(
                f"[devices] rank {rank} interior {spec.interior_ny}x{spec.interior_nx} "
                f"is narrower than halo + 1 = {halo + 1} or twice boundary "
                f"frame {active}; refused to prevent a seam reading a neighbor's "
                "halo or a boundary frame without a unique interior")
    ids = options.device_ids()
    # [devices] hosts: each host admits its own ranks on its own cards (the
    # other hosts admit theirs); without hosts every rank is local.
    local = set(options.local_ranks())
    first = ids[min(local)]
    cards = {ids[rank]: {"card": ids[rank], "ranks": [], "resident_bytes": 0,
                         "seam_bytes": 0, "template_bytes": 0,
                         "frame_snapshot_bytes": 0, "context_and_stack_bytes": 0,
                         "pool_margin_bytes": 0, "step_transient_bytes": 0}
             for rank in sorted(local)}
    lake_counts = (None if lake_mask is None
                   or int(getattr(cfg, "sf_lake_physics", 0) or 0) != 1
                   else rank_lake_column_bounds(specs, lake_mask))

    def resident(run, dev=None, *, tile_buffer=False, loader=False,
                 mynn_chunk=None, lake_columns=None):
        local = replace(exp, devices=DEVICES_OFF,
                        domains=(replace(exp.root, run=run),))
        from woof.boundary_fields import source_boundary_species
        with mynn_pricing_rank_chunk(mynn_chunk):
            estimate = pf.estimate_experiment(
                local, forcing_intervals=(1 if (tile_buffer or streaming_boundaries)
                                   else forcing_intervals),
                forcing_interval_seconds=forcing_interval_seconds,
                vram_gib=vram_gib, profile=(profile if profiles is None else profiles.get(dev)),
                boundary_species=source_boundary_species(source),
                tile_buffer=tile_buffer,
                lake_columns=(None if lake_columns is None
                              else {int(exp.root.grid_id): int(lake_columns)}),
                # A device rank's pool margin is bounded in bytes (A13):
                # the ratio was measured on 3.5-11 GiB single-card
                # subtotals, and on 25-28 GiB ranks every pool receipt
                # measured the residue it prices at 0.40-0.72 GiB.  The
                # loader slab and the retained template are small
                # resident domains and keep the ratio; so does a suite
                # an itemization-gap row raised the headroom for
                # (rank_cap is None: pf.rank_pool_residue_cap_bytes).
                pool_residue_cap_bytes=(None if loader else rank_cap))
        # A ranked frame never reaches the writer's device snapshot
        # (woof.io.wrfout _history_snapshot_budget): each rank copies its
        # history members into its own frame-snapshot buffers and gathers
        # them into the pinned host store (tilestream.ranks), and those
        # buffers are priced below as frame_snapshot_bytes, fitted to what
        # the card leaves.  The single-domain estimate's history snapshot
        # (pf.borrowed_history_snapshot_bytes, a whole frame where the
        # transient-block credit applies) is therefore not a rank's, and
        # priced here it was a second, unfitted copy of the frame: 4.15 GiB
        # on each rank of full HRRR split 1x4, which refused the run on four
        # 32 GB cards and kept the MYNN workspace at its narrowest width.
        if getattr(estimate, "history_snapshot_bytes", 0):
            estimate = replace(estimate, history_snapshot_bytes=0)
        if loader:
            # The store loader never attaches device lateral boundaries:
            # its slabs only restore and initialize the cached analysis.
            # The host series is attached to the ranks, not this template.
            # Keep the other scratch as an upper bound for initialization.
            estimate = replace(estimate, domains=tuple(
                replace(domain, items=tuple(item for item in domain.items
                                            if item.category != "lbc"))
                for domain in estimate.domains))
        return estimate
    arrays = []
    ranks = []
    rank_runs = []
    host_physics = 0
    mynn_candidates = (mynn_rank_chunk_candidates(int(cfg.nz))
                       if int(cfg.bl_pbl_physics) == 5 else ())
    initial_mynn_chunk = (max([mynn_candidates[0], *(width for width in mynn_candidates
                                                     if mynn_width is not None and width <= mynn_width)])
                          if mynn_candidates else None)
    for rank, (dev, spec) in enumerate(zip(ids, specs)):
        run = tile_config(cfg, spec.cnx, spec.cny)
        rank_runs.append(run)
        if int(run.sf_surface_physics) == 3:
            from woof.core.ruc_memory import ruc_pinned_host_bytes
            host_physics += ruc_pinned_host_bytes(
                int(run.nx) * int(run.ny), pf.soil_layer_count(run))
        # Start with the minimum rank workspace, or an exact operator
        # request. A wider resident-rank width is fitted below against all
        # required allocations on its physical card. Loader slabs retain
        # their existing resident policy.
        estimate = resident(run, dev, tile_buffer=True,
                            mynn_chunk=initial_mynn_chunk,
                            lake_columns=(None if lake_counts is None
                                          else lake_counts[rank]))
        if rank in local:
            cards[dev]["ranks"].append(rank)
            cards[dev]["resident_bytes"] += estimate.peak_envelope_bytes
            cards[dev]["pool_margin_bytes"] += cached_margin_bytes(estimate)
            cards[dev]["step_transient_bytes"] += int(estimate.transient_peak_bytes)
            cards[dev]["context_and_stack_bytes"] = max(
                cards[dev]["context_and_stack_bytes"],
                estimate.non_pool_device_bytes - estimate.column_workspace_bytes)
        if inventory is None:
            arrays.append(_arrays(run))
        else:
            import numpy as np
            arrays.append({key: SimpleNamespace(
                shape=tuple(array.shape[:-2]) +
                      (spec.cny + array.shape[-2] - cfg.ny,
                       spec.cnx + array.shape[-1] - cfg.nx),
                ndim=array.ndim, dtype=array.dtype,
                flags=SimpleNamespace(c_contiguous=True))
                for key, array in inventory.items() if array.ndim >= 2})
        ranks.append({"rank": rank, "card": dev, "compute_shape": [spec.cny, spec.cnx],
                      **({} if lake_counts is None
                         else {"lake_columns_bound": lake_counts[rank]}),
                      "interior_shape": [spec.interior_ny, spec.interior_nx],
                      "resident_bytes": estimate.peak_envelope_bytes})
        if initial_mynn_chunk is not None:
            ranks[-1]["mynn_column_chunk"] = min(
                initial_mynn_chunk, spec.cnx * spec.cny)
        # Runtime eligibility uses this same full-rank census, including
        # halos and staggered faces. Once eligible, the prepared inventory
        # bounds every member a frame can ask for. An ineligible rank uses
        # direct copies for all subsets and allocates no snapshots.
        snapshot_budget = frame_snapshot_budget(run)
        snapshot = min(snapshot_budget,
                       sum(prod(array.shape) * array.dtype.itemsize
                           for array in arrays[-1].values()))
        if rank in local:
            cards[dev]["frame_snapshot_bytes"] += snapshot
        ranks[-1]["frame_snapshot_bytes"] = snapshot
        ranks[-1]["frame_snapshot_budget_bytes"] = snapshot_budget
    staging = 0
    for seam in seam_plan(specs, halo, nx=cfg.nx, ny=cfg.ny):
        src_arrays, dst_arrays = arrays[seam.src_gpu], arrays[seam.dst_gpu]
        try:
            _, size = _bands(seam, src_arrays, dst_arrays, cfg.nz,
                             specs[seam.src_gpu], specs[seam.dst_gpu],
                             sorted(src_arrays))
        except (KeyError, MultiGPUError) as error:
            raise DevicesRefused(
                f"[devices] cannot price the seam from rank {seam.src_gpu} on "
                f"card {ids[seam.src_gpu]} to rank {seam.dst_gpu} on "
                f"card {ids[seam.dst_gpu]}: {error}") from error
        # A channel owns one source send buffer and one destination receive
        # buffer (on several hosts, each host holds the ends of its ranks).
        if seam.src_gpu in local:
            cards[ids[seam.src_gpu]]["seam_bytes"] += size
        if seam.dst_gpu in local:
            cards[ids[seam.dst_gpu]]["seam_bytes"] += size
        # Explicit host transport allocates one pinned band per channel.
        # CUDA's staged peer-copy path owns its staging internally; reserve
        # the same full-band upper bound for it, including auto before peer
        # topology is known. A peer-only request or a same-card seam needs
        # no host staging. Omitting auto hid staged transfers from host RAM
        # admission on cards without peer access.
        if (options.transport in ("host", "staged", "auto")
                and ids[seam.src_gpu] != ids[seam.dst_gpu]
                and seam.src_gpu in local and seam.dst_gpu in local):
            staging += size
    rows = default_slab_rows(cfg.nx, cfg.ny)
    last = cfg.ny % rows or rows
    template = resident(tile_config(cfg, cfg.nx, last), first, loader=True)
    # The retained template keeps resident arrays, not a second step envelope.
    cards[first]["template_bytes"] = template.domains[0].resident_bytes
    loader_estimate = resident(tile_config(cfg, cfg.nx, rows), first, loader=True)
    loader = loader_estimate.peak_envelope_bytes
    for row in cards.values():
        # WHAT THE CARD NEEDS, kept apart from what it is given (open-defects
        # ledger A3c, 2026-10-05).  Below, the MYNN workspace is widened into
        # whatever the budget leaves, which is a speed choice that never
        # changes a byte; the admitted total therefore tracks the card's size,
        # not the forecast's need.  Read as a need, it made the 1 km runs look
        # like 105 KB per column on 8 x RTX 5090 against 75.5 on 3 x RTX PRO
        # 6000, and that figure went into the CONUS box count.  The required
        # price is the narrowest MYNN width every run may fall back to, which
        # is also the only price that refuses a forecast.
        row["required_resident_bytes"] = row["resident_bytes"]
        required = sum(row[key] for key in
                       ("resident_bytes", "seam_bytes", "template_bytes"))
        row["required_bytes"] = (max(required, loader) if row["card"] == first
                                 else required)
        # What the card must hold: no frame copies, no widened workspace and
        # no blocks the pool can give back.  Only this refuses a run.
        row["minimum_bytes"] = required - row["pool_margin_bytes"]
        if row["card"] == first:
            row["minimum_bytes"] = max(
                row["minimum_bytes"], loader - cached_margin_bytes(loader_estimate))
        budget = None if budgets is None else budgets.get(row["card"])
        if budget is not None and len(mynn_candidates) > 1:
            # Rank threads spend the same Python dispatch and validation
            # work for every column chunk. Wider chunks reduce those gaps,
            # but every rank on a repeated device ID retains its workspace
            # concurrently. Fit their combined complete envelopes, including
            # allocator headroom, before giving optional frames any room.
            for candidate in reversed(mynn_candidates[1:]):
                proposed = {rank: resident(
                    rank_runs[rank], row["card"], tile_buffer=True,
                    mynn_chunk=candidate,
                    lake_columns=(None if lake_counts is None
                                  else lake_counts[rank])).peak_envelope_bytes
                    for rank in row["ranks"]}
                candidate_resident = sum(proposed.values())
                candidate_required = required - row["resident_bytes"] + candidate_resident
                if max(candidate_required,
                       loader if row["card"] == first else 0) > int(budget):
                    continue
                row["resident_bytes"] = candidate_resident
                required = candidate_required
                for rank, size in proposed.items():
                    ranks[rank]["resident_bytes"] = size
                    ranks[rank]["mynn_column_chunk"] = min(
                        candidate, rank_runs[rank].nx * rank_runs[rank].ny)
                break
        if budget is not None:
            # A large optional snapshot must not refuse a forecast whose
            # state fits. The existing direct copy fences its producer, so
            # reducing this allowance changes overlap, never frame bytes.
            remaining = max(0, int(budget) - required)
            for offset, rank in enumerate(row["ranks"]):
                fair_share = remaining // (len(row["ranks"]) - offset)
                limit = min(ranks[rank]["frame_snapshot_bytes"], fair_share)
                ranks[rank]["frame_snapshot_bytes"] = limit
                remaining -= limit
            row["frame_snapshot_bytes"] = sum(
                ranks[rank]["frame_snapshot_bytes"] for rank in row["ranks"])
        row["mynn_widening_bytes"] = (row["resident_bytes"]
                                      - row["required_resident_bytes"])
        row["total_bytes"] = sum(row[key] for key in
                                 ("resident_bytes", "seam_bytes", "template_bytes",
                                  "frame_snapshot_bytes"))
        if row["card"] == first:
            row["loader_peak_bytes"] = loader
            row["total_bytes"] = max(row["total_bytes"], loader)
            # Either loader or ranks may bind. Both phases include this
            # much of the process-wide context and local-memory backing.
            row["context_and_stack_bytes"] = min(
                row["context_and_stack_bytes"],
                loader_estimate.non_pool_device_bytes - loader_estimate.column_workspace_bytes)
    columns = int(cfg.nx) * int(cfg.ny)
    footprint = {
        "columns": columns,
        "required_bytes": sum(row["required_bytes"] for row in cards.values()),
        "admitted_bytes": sum(row["total_bytes"] for row in cards.values()),
        "mynn_widening_bytes": sum(row["mynn_widening_bytes"]
                                   for row in cards.values()),
        "basis": ("required = every card at the narrowest MYNN width "
                  "(what refuses a forecast and what capacity planning may "
                  "use); admitted = with the MYNN workspace widened into "
                  "free memory and frame snapshots, which change speed and "
                  "overlap, never bytes"),
    }
    footprint["required_kb_per_column"] = round(
        footprint["required_bytes"] / columns / 1000, 2)
    footprint["admitted_kb_per_column"] = round(
        footprint["admitted_bytes"] / columns / 1000, 2)
    # Same shape products used by prepared_store's allocation guard. With a
    # bundle this is its own exact manifest; before preparation use the census.
    if inventory is None:
        # Use the host store's FieldSpec products, also used by prepared_store.
        from tilestream.hoststore import FieldSpec, domain_bytes
        import numpy as np
        def manifest(shapes):
            return tuple(FieldSpec(
                key, np.dtype("float32"), len(shape) == 3 and shape[0] in (cfg.nz, cfg.nz + 1),
                len(shape) == 3 and shape[0] == cfg.nz + 1,
                shape[-2] == cfg.ny + 1, shape[-1] == cfg.nx + 1,
                layers=shape[0] if len(shape) == 3 and shape[0] not in (cfg.nz, cfg.nz + 1) else None)
                for key, shape in shapes.items())
        # Exact products include every leading chemistry species/process axis.
        store = sum(prod(shape) * 4 for shape in inventory_shapes(cfg).values())
        from woof.state_serialization_contract import STATE_SETUP_ARRAYS, STATE_DERIVED_SETUP_ARRAYS
        setup = {key: shape for key, shape in pf.state_array_shapes(cfg).items()
                 if key in STATE_SETUP_ARRAYS + STATE_DERIVED_SETUP_ARRAYS and len(shape) >= 2}
        from woof.core.physics_inventory import terrain_drag_array_shapes
        # These arrays are resident physics inputs on each card and also
        # live in the full-domain host geography gathered by every rank.
        setup.update(terrain_drag_array_shapes(cfg))
        geo = domain_bytes(manifest(setup), cfg.nz, cfg.ny, cfg.nx)
        # The geography owners are driver._SCHEME_GEOGRAPHY, including
        # independently selected radiation components. Scheme coordinates
        # can be float64; bound those operands at eight bytes, not four.
        from woof.config import radiation_scheme_ids
        lw, sw = radiation_scheme_ids(cfg)
        radiation_owners = int(bool(lw or sw)) + (2 if lw != sw and lw and sw else 0)
        coordinate_owners = (radiation_owners
                             + int(cfg.sf_surface_physics == 4)
                             + int(cfg.o3input == 2)
                             + int(int(getattr(cfg, "swint_opt", 0) or 0) in (1, 2)))
        geo += coordinate_owners * 2 * cfg.nx * cfg.ny * 8
        basis = "hoststore FieldSpec products over resident carrier/setup census upper bound"
    else:
        store = sum(int(array.nbytes) for array in inventory.values())
        geo = sum(int(array.nbytes) for array in (geography or {}).values()
                  if hasattr(array, "nbytes"))
        basis = "prepared store and geography allocation inventory"
    intervals = pf.lbc_intervals(exp.run_seconds, forcing_interval_seconds,
                                retained_intervals=forcing_intervals)
    host_boundary = pf.lbc_host_series_bytes(cfg, intervals, source=source)
    return {"options": options.to_json(), "grid": list(options.resolved_grid(cfg.nx, cfg.ny)),
            "halo": halo, "rank_shapes": ranks, "cards": list(cards.values()),
            "rank_pool_residue_bound_bytes": rank_cap,
            "rank_pool_headroom": pf.forecast_pool_headroom([cfg]),
            "rank_pool_basis": rank_basis,
            "host_store_bytes": store + geo, "host_staging_bytes": staging,
            "host_staging_basis": (
                "one pinned band per explicit host channel; full-band upper "
                "bound for CUDA staged or unresolved auto channels"),
            "host_boundary_bytes": host_boundary,
            "host_physics_bytes": host_physics,
            "host_bytes": store + geo + staging + host_boundary + host_physics,
            "host_basis": basis,
            "footprint": footprint}


def tree_grid_as_root(dc):
    """One grid of a tree priced as a single-domain root (memory only).

    A nest's own forcing is its coupler's rolling tables, not a tabulated
    series; pricing it as a specified root prices a boundary series in their
    place, an upper bound of the same order.
    """
    run = replace(dc.run, nested=False, specified=True)
    step = dc.time_step if dc.time_step is not None else max(1, int(dc.run.dt))
    return replace(dc, parent_id=0, i_parent_start=1, j_parent_start=1,
                   parent_grid_ratio=1, parent_time_step_ratio=1, run=run,
                   time_step=step, time_step_fract_num=0,
                   time_step_fract_den=1, start_time=None)


def estimate_devices_tree(exp, *, split_ids=None, forcing_intervals=None,
                          forcing_interval_seconds=3600.0, source=None,
                          vram_gib=None, profile=None, profiles=None,
                          streaming_boundaries=False, mynn_width=None):
    """Price a split TREE per card: the one pricing the door and the runner share.

    Each split grid is priced the way a split single domain is
    (:func:`estimate_devices`: every slab's resident envelope, its packed
    seam bands and the store-building template), each resident grid as a
    resident domain on the first card of ``ids``, and the pinned host
    stores of the split grids together.  ``woof check --devices``, the
    ``woof go`` gate before the download and the tree runner before its
    first restore all read these numbers, so the three cannot disagree
    about one card.  Every card row carries ``grids``: the bytes each grid
    puts on it.  ``split_ids`` defaults to the tree's own by-name
    validation (:func:`woof.core.devices.validate_tree_devices`), so a
    tree it refuses is refused here too, before anything is priced.
    """
    from woof.boundary_fields import source_boundary_species
    from woof.core import preflight as pf
    from woof.core.devices import validate_tree_devices
    if split_ids is None:
        split_ids = validate_tree_devices(exp)
    split = tuple(int(gid) for gid in split_ids)
    options = exp.devices
    ids = list(dict.fromkeys(options.device_ids()))
    first = ids[0]
    cards = {dev: {"card": dev, "ranks": [], "resident_bytes": 0,
                   "seam_bytes": 0, "template_bytes": 0, "total_bytes": 0,
                   "frame_snapshot_bytes": 0,
                   "grids": {}} for dev in ids}
    shared_floors = {dev: [] for dev in ids}
    # Per card, each grid's (steady, step transient) minimum.  The grids of a
    # tree step one after another, so one grid's step transients are gone when
    # the next one's are made, and a birth's workspace is gone before its
    # first step.
    minimum = {dev: [] for dev in ids}
    host = {"host_store_bytes": 0, "host_staging_bytes": 0,
            "host_boundary_bytes": 0, "host_physics_bytes": 0}
    # Each grid is priced as a one-grid experiment, so the split it carries
    # names no domains list: a list naming another grid of the tree would
    # be refused there as a grid that experiment does not have.
    split_options = replace(options, domains=None)
    grids, halos = [], {}
    resident_floors, split_floors = [], {}
    from woof.core.streamed_relocation import ranked_reconstruction_price
    from woof.static.corridor import relocating_subtree_grid_ids
    # A nest that moves is built again at each move, in an arena on the first
    # card beside its slabs, and beside its outgoing host store.  Nests are
    # rebuilt one after another, so the host holds one store twice.
    moving, twice = set(relocating_subtree_grid_ids(exp)), 0
    for dc in exp.domains:
        gid = int(dc.grid_id)
        local = replace(exp, domains=(tree_grid_as_root(dc),),
                        devices=split_options if gid in split else DEVICES_OFF)
        if gid in split:
            estimate = estimate_devices(
                local, forcing_intervals=forcing_intervals,
                forcing_interval_seconds=forcing_interval_seconds,
                source=source, vram_gib=vram_gib, profile=profile,
                profiles=profiles, streaming_boundaries=streaming_boundaries,
                mynn_width=mynn_width)
            spawn_workspace = {}
            if getattr(dc, "spawn", None) is not None:
                # SINT output, captured base geopotential and thermodynamic
                # adjustment temporaries are live during birth. Ranks on one
                # card reconstruct serially and can reuse that scratch.
                for rank in estimate["rank_shapes"]:
                    ny, nx = rank["compute_shape"]
                    size = 8 * 4 * (int(dc.run.nz) + 1) * (ny + 1) * (nx + 1)
                    card = rank["card"]
                    spawn_workspace[card] = max(spawn_workspace.get(card, 0), size)
            arena = 0
            if gid in moving:
                arena = ranked_reconstruction_price(
                    dc.run, max(rank["compute_shape"][0] * rank["compute_shape"][1]
                                for rank in estimate["rank_shapes"]), float(exp.vertical.p_top))[1]
                twice = max(twice, int(estimate["host_store_bytes"]))
            for row in estimate["cards"]:
                extra = spawn_workspace.get(row["card"], 0)
                kept = arena if row["card"] == first else 0
                target = cards[row["card"]]
                for key in ("resident_bytes", "seam_bytes", "template_bytes",
                            "frame_snapshot_bytes", "total_bytes"):
                    target[key] += int(row[key])
                target["total_bytes"] += extra + kept
                target["template_bytes"] += extra + kept
                target["ranks"].extend(f"d{gid:02d}:{rank}" for rank in row["ranks"])
                target["grids"][gid] = (target["grids"].get(gid, 0)
                                        + int(row["total_bytes"]) + extra + kept)
                transient = int(row["step_transient_bytes"])
                minimum[row["card"]].append(
                    (max(0, int(row["minimum_bytes"]) - transient) + kept, max(transient, extra)))
                shared_floors[row["card"]].append(row["context_and_stack_bytes"])
                split_floors.setdefault(gid, {})[row["card"]] = int(
                    row["context_and_stack_bytes"])
            for key in host:
                host[key] += int(estimate[key])
            halos[gid] = estimate["halo"]
            grids.append({"grid_id": gid, "road": "split", "halo": estimate["halo"],
                          "grid": estimate["grid"],
                          "cards": [{"card": r["card"],
                                     "total_bytes": int(r["total_bytes"])
                                     + spawn_workspace.get(r["card"], 0)
                                     + (arena if r["card"] == first else 0),
                                     "minimum_bytes": sum(minimum[r["card"]][-1])}
                                    for r in estimate["cards"]],
                          **({"spawn_workspace_bytes": spawn_workspace} if spawn_workspace else {}),
                          **({"move_arena_bytes": arena} if arena else {}),
                          "host_bytes": int(estimate["host_bytes"])})
        else:
            resident = pf.estimate_experiment(
                local, forcing_intervals=(1 if streaming_boundaries else forcing_intervals),
                forcing_interval_seconds=forcing_interval_seconds,
                vram_gib=vram_gib,
                profile=(profile if profiles is None else profiles.get(first)),
                boundary_species=source_boundary_species(source))
            size = int(resident.peak_envelope_bytes)
            cards[first]["resident_bytes"] += size
            cards[first]["total_bytes"] += size
            cards[first]["grids"][gid] = cards[first]["grids"].get(gid, 0) + size
            resident_floors.append(
                resident.non_pool_device_bytes - resident.column_workspace_bytes)
            resident_minimum = (
                size - cached_margin_bytes(resident) - int(resident.transient_peak_bytes),
                int(resident.transient_peak_bytes))
            if int(dc.run.sf_surface_physics) == 3:
                from woof.core.ruc_memory import ruc_pinned_host_bytes
                host["host_physics_bytes"] += ruc_pinned_host_bytes(
                    int(dc.run.nx) * int(dc.run.ny), pf.soil_layer_count(dc.run))
            grids.append({"grid_id": gid, "road": "resident", "card": first,
                          "total_bytes": size})
    host["host_store_bytes"] += twice
    resident_dcs = tuple(dc for dc in exp.domains if int(dc.grid_id) not in split)
    if len(resident_dcs) > 1:
        # THE RESIDENT GRIDS ARE ONE TREE ON THE FIRST CARD (i05, 18 Dec 2026).
        # The tree runner builds one scratch arena and one dycore workspace
        # for all of them (build_shared_scratch_arena and
        # build_shared_dycore_state_workspace over the resident domains), the
        # way the one-card tree does, so they are priced together as that
        # tree is.  Priced one by one, each kept its own arena, transients
        # and pool margin: d01-d03 of the 200 m Kentucky tree came to
        # 43.95 GiB against 25.21 GiB together, which refused every cut of
        # that tree on two 96 GB cards (the parents held 17.93 GiB live).
        together = pf.estimate_experiment(
            replace(exp, domains=resident_dcs, devices=DEVICES_OFF),
            forcing_intervals=(1 if streaming_boundaries else forcing_intervals),
            forcing_interval_seconds=forcing_interval_seconds,
            vram_gib=vram_gib,
            profile=(profile if profiles is None else profiles.get(first)),
            boundary_species=source_boundary_species(source))
        alone = sum(cards[first]["grids"][int(dc.grid_id)] for dc in resident_dcs)
        sharing = max(0, alone - int(together.peak_envelope_bytes))
        cards[first]["resident_tree_shared_credit_bytes"] = sharing
        cards[first]["resident_bytes"] -= sharing
        cards[first]["total_bytes"] -= sharing
        resident_floors = [together.non_pool_device_bytes - together.column_workspace_bytes]
        resident_minimum = (
            int(together.peak_envelope_bytes) - cached_margin_bytes(together)
            - int(together.transient_peak_bytes), int(together.transient_peak_bytes))
    if resident_dcs:
        minimum[first].append(resident_minimum)
    shared_floors[first].extend(resident_floors)
    for dev, floors in shared_floors.items():
        # The primary CUDA context and its largest kernel-local backing
        # are shared by every grid on the card. Charge one such floor and
        # retain all per-grid workspace, pool margins and other reserves.
        credit = sum(floors) - max(floors, default=0)
        cards[dev]["shared_context_and_stack_credit_bytes"] = credit
        cards[dev]["total_bytes"] -= credit
        cards[dev]["minimum_bytes"] = (
            sum(steady for steady, _ in minimum[dev])
            + max((transient for _, transient in minimum[dev]), default=0) - credit)
    # What of that floor a nest born mid-run finds on its card already: the
    # grids before it hold the context and backing, so the birth does not ask
    # for them again (birth_need_bytes).
    held = {dev: 0 for dev in ids}
    held[first] = max(resident_floors, default=0)
    born_at = {int(dc.grid_id): dc.spawn.at_s for dc in exp.domains
               if getattr(dc, "spawn", None) is not None}
    for gid in sorted(split_floors, key=lambda g: (g in born_at, born_at.get(g) or 0.0)):
        if gid in born_at:
            row = next(row for row in grids if row["grid_id"] == gid)
            for card in row["cards"]:
                shared = min(held[card["card"]], split_floors[gid][card["card"]])
                if shared:
                    card["held_floor_bytes"] = int(shared)
        for dev, floor in split_floors[gid].items():
            held[dev] = max(held[dev], floor)
    return {"options": options.to_json(), "split_grid_ids": list(split),
            "grids": grids, "halo": halos, "cards": list(cards.values()),
            **host, "host_bytes": sum(host.values()),
            "host_basis": "per split grid: " + ("hoststore FieldSpec products over "
                                                "resident carrier/setup census upper bound")}


def birth_need_bytes(row):
    """``{card: bytes}`` a split nest's birth asks of each card, from its admission row.

    The row's price less the CUDA context and kernel backing the card already
    holds for the grids before it, which the tree's total charges once.

    BREAKAGE PREVENTED: the birth compared the whole price with free memory
    that the parents' context had already reduced, so it counted that context
    twice (3.24 GiB on a 96 GB card) and could refuse, hours into the run, a
    cut the pre-run admission had accepted.
    """
    return {int(card["card"]): int(card["total_bytes"]) - int(card.get("held_floor_bytes", 0))
            for card in row["cards"]}


def birth_minimum_bytes(row):
    """``{card: bytes}`` below which a split nest cannot be born on a card."""
    return {int(card["card"]): int(card.get("minimum_bytes", card["total_bytes"]))
            - int(card.get("held_floor_bytes", 0)) for card in row["cards"]}


def frame_snapshot_limits(options, short_cards):
    """Per rank, the bytes its history-frame copy may take; ``None`` for the default.

    The copy lets the next step start while a frame leaves the card.  A card
    admitted below its full price has no room to give it: its ranks send
    their frames straight from the live fields."""
    if not short_cards:
        return None
    short = {int(card) for card in short_cards}
    return tuple(0 if int(card) in short else FRAME_SNAPSHOT_LIMIT_BYTES
                 for card in options.device_ids())


def birth_repricer(exp, split_ids, grid_id, **pricing):
    """``options -> admission row`` of one split nest, priced as the run was admitted."""
    def price(options):
        estimate = estimate_devices_tree(replace(exp, devices=options), split_ids=split_ids,
                                         **pricing)
        return next(row for row in estimate["grids"] if int(row["grid_id"]) == int(grid_id))
    return price


def fit_tree_cut(exp, estimate, budgets, **pricing):
    """``(experiment, estimate)`` at the cut a split tree runs at.

    THE BREAKAGE THIS PREVENTS (18 Dec 2026): the 200 m Kentucky tree (d04
    1505 x 1135 x 118 split on two 96 GB cards, d01-d03 resident on the
    first).  The even cut puts half of d04 beside the parents, so a plain
    ``woof run`` and ``woof check`` refused the tree ("needs 3 cards") while
    the second card had room to spare.  With no ``[devices] shares`` and a
    card of the even cut over its budget, the split grids are cut by the
    memory each card has left after the grids resident on it
    (:func:`woof.core.devices.fit_split_cut`, which the birth calls with live
    free memory) and the tree is priced again at that cut, with the same
    ``pricing`` keywords :func:`estimate_devices_tree` took.  The returned
    experiment carries the cut it was priced at; given shares, a cut that
    fits, a 2-D grid, an unmeasured card or a card too full for any slab keep
    the input.
    """
    from woof.core.devices import fit_split_cut
    options = exp.devices
    split = {int(gid) for gid in estimate.get("split_grid_ids", ())}
    if budgets is None or options.shares is not None or not split:
        return exp, estimate

    def on_split(priced):
        return {int(row["card"]): sum(int(size) for gid, size in row["grids"].items()
                                      if int(gid) in split) for row in priced["cards"]}

    def runs(priced):
        return all(int(row["minimum_bytes"]) <= int(budgets[int(row["card"])])
                   for row in priced["cards"] if "minimum_bytes" in row)

    def at(cut):
        return estimate_devices_tree(replace(exp, devices=cut), split_ids=sorted(split),
                                     **pricing)

    need = on_split(estimate)
    if any(budgets.get(card) is None for card in need):
        return exp, estimate
    free = {int(row["card"]): int(budgets[int(row["card"])])
            - (int(row["total_bytes"]) - need[int(row["card"])]) for row in estimate["cards"]}
    # One shares list cuts every split grid, so one grid split both ways keeps the cut.
    grid = max((row["grid"] for row in estimate["grids"] if row["road"] == "split"), key=min)
    fitted = fit_split_cut(options, need_bytes=need, free_bytes=free, grid=grid,
                           price=lambda cut: on_split(at(cut)))
    if fitted is options:
        return exp, estimate
    priced = at(fitted)
    if runs(estimate) and not runs(priced):
        return exp, estimate
    grids = ", ".join(f"d{gid:02d}" for gid in sorted(split))
    priced["fitted_cut"] = {
        "shares": list(fitted.shares),
        "even_cut_split_bytes": {str(card): need[card] for card in need},
        "left_for_split_bytes": {str(card): free[card] for card in free},
        "line": (f"[devices] {grids}: the even cut needs "
                 + ", ".join(f"{need[c]/GIB:.2f} GiB on card {c} ({max(0, free[c])/GIB:.2f} GiB "
                             "left after the resident grids)" for c in need)
                 + f"; cut by the memory left on each card: shares = {list(fitted.shares)}")}
    return replace(exp, devices=fitted), priced


def fit_tree_mynn_width(exp, split_ids, budgets, **pricing):
    """The widest MYNN column block every split grid of a tree can walk in the cards' free memory, else None.

    The single-domain door widens each rank's block the same way (:func:`estimate_devices` with ``budgets``).  A tree
    took no width, so its slabs walked the narrowest: a 900 x 840 nest on two cards ran 47 blocks a step, each some 40
    launches, and its cards waited for the host (measured: 395 ms a step split against 371 on one card).  The width
    never changes a byte of output.
    """
    from woof.core.mynn_pbl_scratch import mynn_rank_chunk_candidates
    runs = [dc.run for dc in exp.domains
            if int(dc.grid_id) in split_ids and int(getattr(dc.run, "bl_pbl_physics", 0) or 0) == 5]
    if not runs or budgets is None:
        return None
    widths = mynn_rank_chunk_candidates(int(runs[0].nz))
    if len(widths) < 2:
        return None
    for width in (98304, 65536, 49152, 32768, 24576, 16384):
        if width not in widths:
            continue
        priced = estimate_devices_tree(exp, split_ids=split_ids, mynn_width=width, **pricing)
        if all(budgets.get(row["card"]) is not None and int(row["total_bytes"]) <= int(budgets[row["card"]])
               for row in priced["cards"]):
            return width
    return None


def devices_gate(estimate, *, budgets=None, host_budget=None):
    from woof.core import preflight as pf
    lines = []
    if estimate.get("fitted_cut"):
        lines.append(estimate["fitted_cut"]["line"])
    refused = False
    for row in estimate["cards"]:
        budget = None if budgets is None else budgets.get(row["card"])
        minimum = int(row.get("minimum_bytes", row["total_bytes"]))
        over = budget is not None and minimum > budget
        short = budget is not None and not over and row["total_bytes"] > budget
        refused |= over
        verdict = "UNMEASURED" if budget is None else "REFUSED" if over else "ADMITTED"
        # Machine-readable admission per card for `woof check --json`: the
        # budget the card was admitted against and the verdict, beside the
        # per-grid prices already in row["grids"] (a tree) and the card's
        # total_bytes.  A planner that places grids on cards (the WOOF site's
        # area runs) reads these instead of parsing the verdict text.
        row["budget_bytes"] = None if budget is None else int(budget)
        row["admission"] = verdict
        subtotal = sum(row[key] for key in ("resident_bytes", "seam_bytes",
                                           "template_bytes", "frame_snapshot_bytes"))
        loader_binds = row.get("loader_peak_bytes", 0) > subtotal
        binding = ""
        if over:
            if loader_binds:
                term = "loader peak"
            else:
                terms = ([(f"d{gid:02d}", size) for gid, size in row["grids"].items()]
                         if "grids" in row else
                         [(label, row[key]) for key, label in (
                             ("resident_bytes", "resident"),
                             ("seam_bytes", "seams"),
                             ("template_bytes", "template"),
                             ("frame_snapshot_bytes", "frame snapshots"))])
                term = max(terms, key=lambda item: item[1])[0]
            binding = (f"; needs at least {minimum/GIB:.2f} GiB, over by "
                       f"{(minimum - budget)/GIB:.2f} GiB (largest term: {term})")
        elif short:
            binding = (f"; runs from {minimum/GIB:.2f} GiB, and what the allocator "
                       "keeps for reuse above that is given back when the card fills")
        if "grids" in row:
            # A split tree: show each grid and the shared allocation credit.
            terms = " + ".join(f"d{gid:02d} {size/GIB:.2f} GiB"
                               for gid, size in sorted(row["grids"].items()))
            credit = row.get("shared_context_and_stack_credit_bytes", 0)
            if credit:
                terms += f" - shared context and stack {credit/GIB:.2f} GiB"
            sharing = row.get("resident_tree_shared_credit_bytes", 0)
            if sharing:
                terms += f" - resident grids' shared arena and pool {sharing/GIB:.2f} GiB"
            lines.append(
                f"card {row['card']}: {verdict}: {terms or 'nothing'} "
                f"= {row['total_bytes']/GIB:.2f} GiB; budget "
                + ("unknown" if budget is None else f"{budget/GIB:.2f} GiB") + binding)
            continue
        widened = row.get("mynn_widening_bytes", 0)
        card_price = f"= {row['total_bytes']/GIB:.2f} GiB"
        if loader_binds:
            card_price = (f"= {subtotal/GIB:.2f} GiB; loader peak "
                          f"{row['loader_peak_bytes']/GIB:.2f} GiB binds")
        lines.append(
            f"card {row['card']}: {verdict}: resident {row['resident_bytes']/GIB:.2f} GiB "
            + (f"(of which {widened/GIB:.2f} GiB is MYNN workspace widened "
               "into free memory) " if widened else "")
            + f"+ seams {row['seam_bytes']/GIB:.2f} GiB "
            f"+ template {row['template_bytes']/GIB:.2f} GiB "
            f"+ frame snapshots {row['frame_snapshot_bytes']/GIB:.2f} GiB "
            f"{card_price}; budget "
            + ("unknown" if budget is None else f"{budget/GIB:.2f} GiB") + binding)
    if "rank_pool_residue_bound_bytes" in estimate:
        # The price above is traceable to its measurement: each rank's
        # pool margin is the measured ratio or the byte bound, whichever
        # is smaller, and the line names the receipts it rests on; a
        # suite an itemization-gap row raised the headroom for carries
        # no bound and the line says why.
        headroom = float(estimate.get("rank_pool_headroom",
                                      pf.FORECAST_POOL_HEADROOM))
        bound = estimate["rank_pool_residue_bound_bytes"]
        lines.append(
            (f"ranks: pool margin per rank is min(x{headroom:.2f} "
             f"of the itemized pool, {bound/GIB:.2f} GiB): "
             if bound is not None else
             f"ranks: pool margin per rank is x{headroom:.2f} of the "
             "itemized pool, no byte bound: ")
            + f"{estimate.get('rank_pool_basis', '')}")
    footprint = estimate.get("footprint")
    if footprint:
        # The capacity figure a reader may scale up, beside the admitted one
        # that fills each card (open-defects ledger A3c).
        lines.append(
            f"devices: {footprint['required_kb_per_column']:.1f} KB per column "
            f"required ({footprint['required_bytes']/GIB:.2f} GiB over "
            f"{footprint['columns']} columns), "
            f"{footprint['admitted_kb_per_column']:.1f} KB admitted; the "
            "difference is MYNN workspace and frame snapshots fitted to free "
            "memory, which change speed, never bytes")
    host_over = host_budget is not None and estimate["host_bytes"] > host_budget
    refused |= host_over
    lines.append(f"host: {'REFUSED' if host_over else 'PRICED'}: pinned store "
                 f"{estimate['host_store_bytes']/GIB:.2f} GiB + staging "
                 f"{estimate['host_staging_bytes']/GIB:.2f} GiB + boundary "
                 f"{estimate['host_boundary_bytes']/GIB:.2f} GiB + physics mirrors "
                 f"{estimate.get('host_physics_bytes', 0)/GIB:.2f} GiB")
    return {"verdict": "\n".join(lines), "refuse": bool(refused), "warn": False,
            "devices": estimate}


def include_preparation(gate, exp, *, source, budgets=None, host_budget=None,
                        forcing_intervals=None, forcing_interval_seconds=3600.0,
                        ingest_forcing_interval_seconds=None, vram_gib=None,
                        profile=None):
    """Keep the existing preparation gate beside the per-card forecast gate."""
    from woof.core import preflight as pf
    kwargs = dict(source=source, forcing_intervals=forcing_intervals,
                  forcing_interval_seconds=forcing_interval_seconds,
                  ingest_forcing_interval_seconds=ingest_forcing_interval_seconds,
                  vram_gib=vram_gib, profile=profile)
    phases = pf.estimate_phases(exp, **kwargs)
    first_budget = None if budgets is None else budgets.get(exp.devices.device_ids()[0])
    moved_to_cpu = False
    if (phases.ingest_priced and first_budget is not None
            and phases.ingest_envelope_bytes > first_budget):
        if getattr(phases, "preprocess_backend", "cuda") == "auto":
            phases = pf.estimate_phases(exp, preprocess_backend="cpu", **kwargs)
            moved_to_cpu = True
        else:
            first = exp.devices.device_ids()[0]
            gate["refuse"] = True
            gate["verdict"] += ("\npreparation: REFUSED: "
                                f"{phases.ingest_envelope_bytes/GIB:.2f} GiB exceeds "
                                f"card {first} budget {first_budget/GIB:.2f} GiB")
    host_refusal = phases.host_preparation_refusal(host_budget)
    if host_refusal:
        gate["refuse"] = True
        gate["verdict"] += "\npreparation: " + host_refusal
    gate["preparation"] = {"priced": phases.ingest_priced,
                           "backend": getattr(phases, "preprocess_backend", None),
                           "may_move_to_cpu": moved_to_cpu,
                           "device_bytes": phases.ingest_envelope_bytes,
                           "host_refusal": host_refusal}
    return gate


def devices_fit_advice(exp, *, budgets=None, measured=None, host_budget=None,
                       source=None, preparation_source=None, prepared=False,
                       forcing_intervals=None, forcing_interval_seconds=3600.0,
                       ingest_forcing_interval_seconds=None, vram_gib=None, profile=None,
                       profiles=None, streaming_boundaries=False, rank_inputs=None):
    """Price an alternate layout without changing the requested layout's verdict."""
    from woof.core import preflight as pf

    options = exp.devices
    selected = tuple(dict.fromkeys(options.device_ids()))
    measured_cards = {} if measured is None else {
        int(dev): row for dev, row in measured["cards"].items()}
    available = {dev: int(row["free_bytes"]) for dev, row in measured_cards.items()}
    available.update(budgets or {})
    if profiles is None:
        profiles = {dev: pf.profile_from_device_probe(row)
                    for dev, row in measured_cards.items()}
    pricing = dict(source=source, forcing_intervals=forcing_intervals,
                   forcing_interval_seconds=forcing_interval_seconds,
                   vram_gib=vram_gib, profile=profile,
                   streaming_boundaries=streaming_boundaries)

    def fitted_peak(candidate, candidate_budgets, candidate_profiles):
        try:
            validate_device_road(candidate.devices, candidate.tiles, candidate.domains)
            if len(candidate.domains) > 1:
                price = estimate_devices_tree(candidate, profiles=candidate_profiles, **pricing)
                # A layout with no shares runs at the cut that fits it.
                _, price = fit_tree_cut(candidate, price, candidate_budgets,
                                        profiles=candidate_profiles, **pricing)
            else:
                price = estimate_devices(candidate, budgets=candidate_budgets,
                                         profiles=candidate_profiles, **pricing,
                                         **(rank_inputs or {}))
            if host_budget is not None and price["host_bytes"] > host_budget:
                return None
            if any(row["total_bytes"] > candidate_budgets[row["card"]]
                   for row in price["cards"]):
                return None
            peak = max(row["total_bytes"] for row in price["cards"])
            if not prepared:
                gate = {"refuse": False, "verdict": ""}
                include_preparation(
                    gate, candidate, source=preparation_source, budgets=candidate_budgets,
                    host_budget=host_budget, forcing_intervals=forcing_intervals,
                    forcing_interval_seconds=forcing_interval_seconds,
                    ingest_forcing_interval_seconds=ingest_forcing_interval_seconds,
                    vram_gib=vram_gib, profile=profile)
                if gate["refuse"]:
                    return None
                peak = max(peak, gate["preparation"]["device_bytes"] or 0)
            return peak
        except DevicesRefused:
            # An alternate layout can hit the normal halo or route refusal.
            return None

    def split(count, ids=None):
        return replace(exp, devices=DeviceOptions(
            count=count, ids=ids, transport=options.transport, domains=options.domains))

    visible = (*selected, *sorted(available.keys() - set(selected)))
    explicit = (options.ids is not None or options.grid is not None
                or options.shares is not None)
    # The layouts priced here carry no shares, so named ones have to go too.
    named = "grid" if options.shares is None else "grid and shares"
    both = "grid and ids" if options.shares is None else "grid, ids and shares"

    # Try adding visible cards with their actual free budgets. Keep the
    # first named card first, since it retains the template and resident grids.
    for count in range(len(selected) + 1, len(visible) + 1):
        ids = visible[:count]
        if any(dev not in available for dev in ids):
            break
        proposed = split(count, ids if explicit else None)
        if all(dev in available for dev in proposed.devices.device_ids()) and fitted_peak(
                proposed, available, profiles or None):
            if not explicit:
                return f"fits on {count} cards: --devices {count}"
            return (f"fits on {count} cards: set [devices] count = {count}, "
                    f"ids = {list(ids)} and remove {named} for automatic placement")

    if any(available.get(dev) is None for dev in selected):
        return None
    # Report how many cards of the named size suffice after other processes
    # free VRAM. The alternative states its required free bytes explicitly.
    # Declared budgets also work without a local probe.
    def capacity(dev):
        return int(measured_cards.get(dev, {}).get("total_bytes", available[dev]))

    smallest = min(selected, key=capacity)
    uniform = capacity(smallest)
    first_count = (max(2, len(selected)) if measured_cards else
                   max(2, len(selected) + 1))
    for count in range(first_count, max(8, first_count) + 1):
        candidate_budgets = dict.fromkeys(range(count), uniform)
        same_profile = dict.fromkeys(range(count), profiles.get(smallest, profile))
        peak = fitted_peak(split(count), candidate_budgets, same_profile)
        if peak:
            needed = ceil(peak * 100 / GIB) / 100
            change = (f"set [devices] count = {count} and remove {both}"
                      if explicit else f"use --devices {count}")
            return (f"needs {count} cards with {needed:.2f} GiB free each "
                    f"(estimated): {change}")
    return None
