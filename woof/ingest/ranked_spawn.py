"""Birth of a prepared nest in the compute windows of its resident ranks."""

from dataclasses import replace
from types import SimpleNamespace
import time

import numpy as np

from woof.core import streaming
from woof.core.adaptive_clock import maximum_map_factor
from woof.core.streamed_state import CanonicalStoreState
from woof.ensemble.state_sha import live_state_sha256
from woof.ingest.nest_init import (
    POSITIVE_DEFINITE_MOMENTS, _child_grid, parent_only_init,
    positive_definite_clamp_tolerance, seed_rk_time_t_copies,
)
from woof.ingest.nest_spawn_init import (
    SPAWN_INIT_CONTRACT, SpawnInitRefusal, _adopt_own_terrain, card_free_bytes,
    size_text,
)
from tilestream import gather, hoststore
from tilestream.driver import geography_inventory
from tilestream.global_inventory import global_keys
from tilestream.harness import tile_config
from tilestream.physics_inventory import carrier_scalars


def _static_window(fields, cfg, window):
    sy, sx = window
    return {
        name: (value[..., sy.start:sy.stop + (value.shape[-2] == cfg.ny + 1),
                     sx.start:sx.stop + (value.shape[-1] == cfg.nx + 1)]
               if value.ndim >= 2 and value.shape[-2] in (cfg.ny, cfg.ny + 1)
               and value.shape[-1] in (cfg.nx, cfg.nx + 1) else value)
        for name, value in fields.items()
    }


def _clamp_moments(slabs, specs):
    """Use the whole field's rounding bound and count only owned cells."""
    report = {}
    for name in POSITIVE_DEFINITE_MOMENTS:
        fields = [getattr(slab.state, name, None) for slab in slabs]
        if fields[0] is None:
            continue
        minima, peaks = [], []
        for value in fields:
            with value.device:
                minima.append(float(value.min()))
                peaks.append(float(abs(value).max()))
        minimum, peak = min(minima), max(peaks)
        if minimum >= 0.0:
            continue
        tolerance = positive_definite_clamp_tolerance(peak)
        cells = 0
        for value, spec in zip(fields, specs):
            with value.device:
                mask = (value < 0.0) & (value >= -tolerance)
                owned = spec.interior_in_tile("mass")
                cells += int(mask[(...,) + owned].sum())
                value[mask] = 0.0
        if cells:
            report[name] = dict(cells=cells, tolerance=tolerance, peak=peak,
                                reference_peak=peak, most_negative=minimum)
    return report


def _allocate_stores(inventories, cfg, spec, host_budget):
    manifests = [hoststore.manifest_from_arrays(
        inventory, cfg.nz, spec.cny, spec.cnx, square_slab=True)
        for inventory in inventories]
    hoststore.check_allocatable(
        sum(entry.nbytes(cfg.nz, cfg.ny, cfg.nx)
            for entries in manifests for entry in entries),
        budget_bytes=host_budget)
    return tuple({
        entry.name: hoststore.alloc_pinned_array(
            entry.shape(cfg.nz, cfg.ny, cfg.nx), entry.dtype)
        for entry in entries
    } for entries in manifests)


def _scatter_birth(inventory, destination, cfg, spec, rank):
    if inventory.keys() != destination.keys():
        raise SpawnInitRefusal(
            f"spawn rank {rank} inventory differs from the birth store: "
            f"{sorted(inventory.keys() ^ destination.keys())}")
    owned_globals = global_keys(destination)
    for name in owned_globals:
        value = inventory[name]
        host = value.get() if hasattr(value, "get") else np.asarray(value)
        if rank == 0:
            destination[name][...] = host
        elif not np.array_equal(host, destination[name]):
            raise SpawnInitRefusal(f"spawn ranks disagree on global carrier {name}")
    source = {key: value for key, value in inventory.items() if key not in owned_globals}
    target = {key: destination[key] for key in source}
    gather.make_plan(source, target, spec, "scatter", nz=cfg.nz,
                     allow_pageable=True).execute(source, target)


def fit_birth_cut(cfg, gid, options, admission, reprice):
    """``(options, admission row)`` a split nest is born with.

    The cut the run was admitted at (the row's ``shares`` when
    :func:`woof.core.devices_memory.fit_tree_cut` fitted one, else the even
    cut) stays when it fits the cards as they stand after the parents.
    Otherwise :func:`woof.core.devices.fit_split_cut`, the function that
    admission used, cuts by the memory free on each card now, priced with
    ``reprice(options)``.  Shares named in ``[devices]`` are kept, and so is
    the configured cut when ``reprice`` is ``None``."""
    import cupy as cp

    from woof.core.devices import fit_split_cut
    from woof.core.devices_memory import birth_minimum_bytes, birth_need_bytes

    admitted = admission.get("shares")
    if reprice is None or (options.shares is not None and admitted is None):
        return options, admission
    need, free, least = birth_need_bytes(admission), {}, birth_minimum_bytes(admission)
    for card in need:
        with cp.cuda.Device(card):
            free[card] = int(card_free_bytes())
    fitted = fit_split_cut(
        replace(options, shares=None), need_bytes=need, free_bytes=free,
        grid=options.resolved_grid(cfg.nx, cfg.ny), start=admitted,
        price=lambda cut: birth_need_bytes(reprice(cut)))
    if fitted.shares == (None if admitted is None else tuple(admitted)):
        if admitted is not None:
            print(f"[devices] d{gid:02d} birth at the admitted cut: shares = "
                  f"{list(fitted.shares)} ("
                  + ", ".join(f"card {c} {size_text(need[c])} of {size_text(free[c])} free"
                              for c in need) + ")", flush=True)
        return fitted, admission
    row = {**reprice(fitted), "shares": list(fitted.shares)}
    if (all(least[card] <= free[card] for card in least)
            and any(size > free[card] for card, size in birth_minimum_bytes(row).items())):
        # The cut in hand runs here and the reweighted one does not.
        return (options if admitted is None
                else replace(options, shares=tuple(admitted))), admission
    print(f"[devices] d{gid:02d} birth: the "
          + ("even cut" if admitted is None else f"admitted cut {list(admitted)}") + " needs "
          + ", ".join(f"card {c} {size_text(need[c])} ({size_text(free[c])} free)" for c in need)
          + f"; cut by the memory left on each card: shares = {list(fitted.shares)} ("
          + ", ".join(f"card {c} {size_text(size)}" for c, size in birth_need_bytes(row).items())
          + ")", flush=True)
    return fitted, row


def materialize_ranked_spawn(child_dc, parent_node, *, static_fields,
                             options, preparer, blend_width, trigger_receipt,
                             vertical, admission, reprice=None):
    """Reconstruct on each rank and publish only the completed host mirror.

    ``reprice(options)`` (the caller's tree pricing for this grid) lets a
    birth with no ``[devices] shares`` take a cut that fits the cards after
    the parents (:func:`fit_birth_cut`); the slabs, the newborn's stepper
    (``bundle.devices``) and the receipt all use that cut."""
    import cupy as cp

    cfg = child_dc.run
    gid = int(child_dc.grid_id)
    options, admission = fit_birth_cut(cfg, gid, options, admission, reprice)
    grid = _child_grid(child_dc, parent_node)
    # The live halo must fit the allocation admitted before the forecast.
    map_factor = maximum_map_factor(geography={
        "msfu": grid.mapfac_u().astype(np.float32),
        "msfv": grid.mapfac_v().astype(np.float32),
    })
    decision = streaming.ranked_decision(cfg, options, max_map_factor=map_factor)
    if decision.halo > admission["halo"]:
        raise SpawnInitRefusal(
            f"d{gid:02d} spawn needs halo {decision.halo}, above the admitted "
            f"halo {admission['halo']}; leave this grid resident or lower its acoustic reach")
    card_admission, short_cards = [], []
    from woof.core.devices_memory import birth_minimum_bytes, birth_need_bytes
    full = birth_need_bytes(admission)
    for card, need in birth_minimum_bytes(admission).items():
        with cp.cuda.Device(card):
            free = card_free_bytes()
        if free < need:
            raise SpawnInitRefusal(
                f"d{gid:02d} spawn on card {card} needs {size_text(need)} "
                f"and only {size_text(free)} is free; choose cards with more "
                "available memory or reduce the spawned footprint")
        if free < full[card]:
            short_cards.append(card)
        card_admission.append(dict(card=card, need_bytes=full[card], minimum_bytes=need,
                                   free_bytes=free))
    specs = streaming.ranked_specs(cfg, options, halo=decision.halo)
    fields = static_fields["static_fields"]
    devices = options.device_ids()
    parent_sha = live_state_sha256(parent_node.state)
    slabs = []
    times = []
    for dev, spec in zip(devices, specs):
        with cp.cuda.Device(dev):
            started = time.perf_counter()
            window = (slice(spec.cj0, spec.cj0 + spec.cny),
                      slice(spec.ci0, spec.ci0 + spec.cnx))
            slab = parent_only_init(child_dc, parent_node, grid=grid, window=window,
                                    clamp_undershoot=False)
            slab.state._tile_buffer = True
            slabs.append(replace(slab, static_fields=_static_window(fields, cfg, window)))
            times.append(time.perf_counter() - started)
    clamped = _clamp_moments(slabs, specs)

    take_inventory = streaming.streamed_store_inventory()
    land_rows, terrain_rows = [], []
    mirror = reference = None
    for rank, (dev, spec, slab) in enumerate(zip(devices, specs, slabs)):
        with cp.cuda.Device(dev):
            started = time.perf_counter()
            window = (slice(spec.cj0, spec.cj0 + spec.cny),
                      slice(spec.ci0, spec.ci0 + spec.cnx))
            slab_dc = replace(child_dc, run=tile_config(cfg, spec.cnx, spec.cny))
            terrain_rows.append(_adopt_own_terrain(
                slab, child_dc, slab.static_fields, blend_width=blend_width,
                vertical=vertical, window=window))
            land_rows.append(preparer.prepare(
                slab, slab_dc, parent_node, full_domain=child_dc,
                full_statics=fields, window=window, center_lat=grid.cen_lat))
            seeded = seed_rk_time_t_copies(slab.state)
            streaming.prime_lazy_carriers(slab.state, slab_dc.run)
            if getattr(slab.state, "_wrf_mass_carriers_cold", False):
                slab.state._wrf_mass_carriers_ready = False
            scalars = carrier_scalars(slab.state)
            inventories = (take_inventory(slab.state), geography_inventory(slab.state))
            if mirror is None:
                mirror = _allocate_stores(inventories, cfg, spec, admission["host_bytes"])
                reference = (slab.state, scalars, inventories)
            elif scalars != reference[1]:
                raise SpawnInitRefusal(f"d{gid:02d} spawn rank {rank} has different scalar carriers")
            for inventory, destination in zip(inventories, mirror):
                _scatter_birth(inventory, destination, cfg, spec, rank)
            cp.cuda.runtime.deviceSynchronize()
            times[rank] += time.perf_counter() - started

    template, scalars, (inventory, geography_inventory_at_birth) = reference
    store, geography = mirror

    def scratch(shape, slot, dtype=None):
        with cp.cuda.Device(devices[0]):
            return cp.zeros(shape, dtype=np.float32 if dtype is None else dtype)

    with cp.cuda.Device(devices[0]):
        state = CanonicalStoreState(
            template, cfg, store=store, geography=geography, scalars=scalars,
            inventory=inventory, geography_inventory=geography_inventory_at_birth,
            scratch_allocator=scratch)
        state.lateral_boundaries = None
        child_sha = live_state_sha256(state)
        parent_after = live_state_sha256(parent_node.state)
    if parent_after != parent_sha:
        raise SpawnInitRefusal(f"d{gid:02d} spawn changed the live parent state")
    child = replace(slabs[0], state=state, grid=grid, domain=child_dc,
                    static_fields=fields, positive_definite_clamp=clamped)
    preparer.publish(child, child_dc, parent_node)
    bundle = SimpleNamespace(store=store, geography=geography, scalars=scalars,
                             template=template, boundaries=None, devices=options,
                             short_cards=tuple(short_cards))
    birth = (bundle, decision, tuple(slab.state for slab in slabs))
    births = getattr(preparer, "ranked_births", None)
    if births is not None:
        # The case-data route's prepared cases are frozen; it reads the
        # birth from the preparer's own table instead.
        births[gid] = birth
    else:
        prepared = preparer.prepared_by_grid_id[gid]
        prepared.ranked_birth = birth
    return {
        "contract": SPAWN_INIT_CONTRACT,
        "grid_id": gid,
        "parent_grid_id": int(parent_node.cfg.grid_id),
        "placement": [int(child_dc.i_parent_start), int(child_dc.j_parent_start)],
        "trigger": trigger_receipt,
        "device_admission": card_admission,
        # A cut the run fitted for itself; a configured one is in [devices].
        **({"devices": options.to_json()} if admission.get("shares") is not None else {}),
        "statics": static_fields.get("receipt"),
        "terrain_by_rank": terrain_rows,
        "land_surface_by_rank": land_rows,
        "atmosphere_source": {"kind": "parent-sint", "windowed": True,
                              "positive_definite_clamp": clamped},
        "rk_seeds_refreshed": list(seeded),
        "parent_state_sha256_before": parent_sha,
        "parent_state_sha256_after": parent_after,
        "parent_bitwise_unchanged": True,
        "child_state_sha256": child_sha,
        "ranks": [dict(card=int(dev), compute_shape=[spec.cny, spec.cnx],
                       initialization_seconds=seconds)
                  for dev, spec, seconds in zip(devices, specs, times)],
        "child_result": child,
    }
