"""Price the MPAS route before warm-up, pool decode or device upload."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import math
from types import SimpleNamespace

from dataclasses import dataclass

from ..device_admission import (MIB, ROUTE_RUN_MARGIN, model_for_card, mpas_rank_card_bytes,
                                route_required_free_bytes)
from .rank_ledger import margin_fraction, override_fraction, rank_ledger, with_margin, words as ledger_words


@dataclass(frozen=True)
class CoTenantRankRow:
    """Two whole runs of one mesh on one card, same tree: the mesh as one rank, and as ``ranks`` co-tenant ranks.

    Solved for the two terms of a co-tenant rank's price: a fixed cost per rank (its CUDA context, kernel images,
    pool arena and per-rank scratch) and a cost per local column (halos included).
    """

    route: str
    executor: str
    numerics: str
    levels: int
    ranks: int
    card_cells: int        # sum of the ranks' local columns, halos included
    card_peak_mib: float   # the whole card's peak over every rank process of the run (nvidia-smi rows)
    single_cells: int
    single_peak_mib: float
    receipt: str

    def terms_mib(self):
        """(fixed MiB per rank, MiB per local column)."""
        per_column = ((self.ranks * self.single_peak_mib - self.card_peak_mib)
                      / (self.ranks * self.single_cells - self.card_cells))
        return self.single_peak_mib - per_column * self.single_cells, per_column


#: Co-tenant ranks of the MPAS route: several same-host ranks on ONE card.
#:
#: THE BREAKAGE IT PREVENTS (INTAKE 2026-11-06T00:10Z, hex 0.4.13): rank_requirements charged every rank on a card
#: the whole one-member curve (route_required_free_bytes at its own ~5,900 columns, extrapolated below the curve's
#: smallest measured run, 40,962 columns, plus its margin), so 8 ranks of x1.40962 (59 levels) on one 32 GB card were
#: refused before start as needing 105,905,390,889 bytes; the measured run below peaks at a fraction of that.  A card
#: with two or more ranks is priced from these measured terms instead (never below one member of the card's combined
#: columns); one rank per card keeps the one-member price.  The rank-process row (the default executor: a CUDA
#: context and pool per rank) also prices the thread executor, which holds one per process: conservative there.
MPAS_COTENANT_RANK_ROWS: tuple[CoTenantRankRow, ...] = (
    CoTenantRankRow(
        route="mpas", executor="processes", numerics="fast", levels=59, ranks=8,
        card_cells=47_491, card_peak_mib=27_958.0,
        single_cells=40_962, single_peak_mib=13_228.0,
        receipt=("x1.40962 120 km, 59 levels, RRFS hrrrv5 (44c0849 pin), dt 720 s, 12 steps with radiation at steps "
                 "0, 5 and 10, fast numerics, one RTX 5090 (170 SM): 8 same-host rank processes (seed-841 part.8) "
                 "against the same mesh as one rank; whole-card peak over every process of each run, nvidia-smi rows "
                 "every 0.5 s; hex 0.4.14 release measurement, "
                 "2026-11-06")),
)


def cotenant_card_bytes(local_cells, levels, model, suite=None):
    """(bytes, basis) for two or more ranks sharing one card, from :data:`MPAS_COTENANT_RANK_ROWS`.

    ``suite`` prices the one-member bounds with that suite's own measured runs where it has them."""
    row = min(MPAS_COTENANT_RANK_ROWS, key=lambda r: abs(r.levels - int(levels)))
    fixed, per_column = row.terms_mib()
    # More levels than the measured row cost proportionally more, as on the one-member curve.
    scale = max(1.0, int(levels) / row.levels)
    ranks, columns = len(local_cells), int(sum(local_cells))
    priced = int(round((ranks * fixed + per_column * columns) * scale * (1.0 + ROUTE_RUN_MARGIN) * MIB))
    # Never above the ranks priced as that many whole one-member runs of their own columns: the row was measured
    # on the RRFS hrrrv5 suite, and on a lighter suite (convection_permitting, re-measured curve) two ranks of a
    # whole 120 km mesh priced from it came out above two whole members.
    priced = min(priced, sum(int(route_required_free_bytes(int(cells), model, route="mpas", suite=suite))
                             for cells in local_cells))
    floor = int(route_required_free_bytes(columns, model, route="mpas", suite=suite))
    basis = dict(method="co-tenant ranks from a measured row", ranks=ranks, local_cells=columns,
                 fixed_mib_per_rank=round(fixed, 1), mib_per_local_column=round(per_column, 5),
                 level_scale=round(scale, 4), margin=ROUTE_RUN_MARGIN, priced_bytes=priced,
                 one_member_floor_bytes=floor, row=row.receipt)
    return max(priced, floor), basis


#: Door options that change the footprint, so the measured compact rows (data/compact-memory.v1.json) do not price
#: the run.  Both MPAS-route gates read this one list (:func:`qualified_defaults`).  ``--physics`` is judged per key
#: (device_admission.physics_overrides_move_footprint): the memory-neutral ones keep the row.
FOOTPRINT_OPTION_KEYS = ('physics_profile', 'physics_namelist', 'physics_default_backend',
                         'local_timestep', 'fullstep_local_timestep')


def qualified_defaults(arguments) -> bool:
    """True when the run keeps the defaults the compact whole-run rows were measured with."""
    from ..device_admission import physics_overrides_move_footprint
    return not (physics_overrides_move_footprint(getattr(arguments, 'physics', None))
                or any(getattr(arguments, key, None) for key in FOOTPRINT_OPTION_KEYS))


def single_context_model(profile, levels, cells, *, configuration="global", suite=None, rollback_armed=False):
    """The qualified compact row for ONE context alone on ONE card, or None outside its measured shapes.

    The same row :func:`woof.hex.forecast_door.admit_native_device` prices the run with a moment earlier
    (``model_for_run``: card, route, suite, numerics, configuration and the measured column range)."""
    from ..compact_memory import compact_model
    return compact_model(profile, configuration, int(levels), route="mpas", suite=suite,
                         rollback_armed=bool(rollback_armed), cells=int(cells))


def rank_requirements(local_cells, devices, profiles, levels, *, basis=None, single_context=False,
                      configuration="global", suite=None, qualified=True, rollback_armed=False, owned_cells=None,
                      run_margin=None):
    """What every card needs for the ranks assigned to it, halos included.

    One member alone on one card is one member (route_required_free_bytes).  One rank per card of a member split
    over several cards is priced by the rank ledger (:mod:`woof.hex.mpasphys.rank_ledger`: the arrays that rank
    holds, from its real owned and local columns; ``owned_cells``, one per rank, where the partition is known).
    Two or more ranks on one card are priced as co-tenants from a measured row (:func:`cotenant_card_bytes`), not
    as that many whole members.  ``basis``, a dict, receives each card's pricing: for a ledger its entries and the
    rank's comfortable size beside what it needs.

    ``single_context`` (one context, one card, no --samehost-devices) prices that member with the qualified compact
    row the first MPAS gate used (:func:`single_context_model`), when ``qualified`` and a row covers the shape;
    otherwise the legacy per-card row as before.  THE BREAKAGE THIS PREVENTS (global16 hex-fit16, 2026-11-06,
    woof hex 0.4.13 and 0.4.14): this second gate priced the single-card run with the legacy row only, so the 60 km
    globe (x1.163842, MPAS physics) that the RTX 5070 Ti compact row prices at 15,623,782,400 bytes, and that peaks
    11.1 GiB live / 14,492 MiB on the card over 24 h, was refused on that 16 GB card as "card 0 needs 29,930,042,163
    bytes" after the first gate had admitted it.  Rank layouts keep their measured rank rows: the compact rows were
    measured one process per card.

    ``suite`` also selects the measured whole runs behind every legacy price (device_admission.route_peak_rows):
    the 30 km hrrrv5 globe was priced from the convection_permitting curve, 72.6 GB for a run that peaks 86.8 GB
    (hex 0.5.0, 2026-11-09).
    """
    if len(local_cells) != len(devices):
        raise ValueError("one local cell count is required per rank device")
    if owned_cells is not None and len(owned_cells) != len(local_cells):
        raise ValueError("one owned cell count is required per rank")
    by_card, owned_by_card = defaultdict(list), defaultdict(list)
    for index, (cells, device) in enumerate(zip(local_cells, devices)):
        by_card[device].append(int(cells))
        owned_by_card[device].append(None if owned_cells is None else int(owned_cells[index]))
    required = {}
    for device, cells in by_card.items():
        model = model_for_card(profiles[device], "global", levels=int(levels))
        if len(cells) == 1 and len(by_card) == 1:
            compact = (single_context_model(profiles[device], levels, cells[0], configuration=configuration,
                                            suite=suite, rollback_armed=rollback_armed)
                       if single_context and qualified else None)
            # ``run_margin``: the door's explicit --memory-margin, read by both one-card gates alike.
            required[device] = route_required_free_bytes(cells[0], compact or model, route="mpas", suite=suite,
                                                         run_margin=run_margin)
            card_basis = dict(method="one member", ranks=1, local_cells=cells[0], run_margin=run_margin,
                              row=("qualified compact row" if compact is not None else "legacy per-card row"))
        elif len(cells) == 1:
            # One rank alone on its card, of a member split over several cards: the rank ledger.  THE BREAKAGE IT
            # PREVENTS (2026-11-25): a curve through one-card members and one failed rank priced a 2-card rank of
            # the 15 km globe above the whole mesh on one card, and ranks under 655,362 columns up to 14 GiB low.
            card_basis = dict(rank_ledger(cells[0], int(levels), suite=suite, owned_cells=owned_by_card[device][0]),
                              ranks=1)
            required[device] = mpas_rank_card_bytes(cells[0], int(levels), model, suite=suite,
                                                    owned_cells=owned_by_card[device][0])
        else:
            required[device], card_basis = cotenant_card_bytes(cells, levels, model, suite)
        if basis is not None:
            basis[device] = card_basis
    return required


def amd_capacity_trial(local_cells, devices, *, global_cells, input_payload_bytes,
                       reserve_bytes=8 * 1024**3):
    """An experimental allocation trial, never a measured AMD capacity fit.

    CUDA local-frame and sampled whole-run fits do not describe ROCm. Until
    an AMD whole-run row exists, charge each context its halo-inclusive share
    of the actual input payload plus a declared 8 GiB startup reserve. This
    is a startup budget, NOT an upper bound on forecast memory. Normal HIP
    allocations still enforce physical free memory; no managed spill or
    allocator substitution is enabled. Whole-run telemetry measures the fit.
    """
    if global_cells <= 0 or input_payload_bytes < 0 or reserve_bytes < 0:
        raise ValueError('invalid AMD capacity-trial dimensions or reserve')
    if len(local_cells) != len(devices):
        raise ValueError('one local cell count is required per rank device')
    required = defaultdict(int)
    for cells, device in zip(local_cells, devices):
        if cells <= 0:
            raise ValueError('rank cell counts must be positive')
        required[device] += math.ceil(input_payload_bytes * int(cells) / global_cells) + reserve_bytes
    return dict(required)


def input_payload_bytes(path):
    """Metadata only: count the pinned init's numeric/S1 words, without decode."""
    from netCDF4 import Dataset
    import numpy as np
    with Dataset(path) as dataset:
        return sum(int(value.size) * np.dtype(value.dtype).itemsize
                   for value in dataset.variables.values()
                   if value.dtype is not str)



def _slice_multihost_admission(arguments, local_cells, devices):
    """Slice global rank lists to this host's local GPUs when --hosts spans multiple hosts.

    Without this slice, ``--hosts boxC:0-7,boxD:0-7`` passes 16 ranks onto card ordinals
    ``(0..7, 0..7)`` into :func:`rank_requirements`, pricing host 0's card 0 and host 1's
    card 0 as two co-tenant ranks on the same physical GPU.  Single-host runs return inputs
    untouched.
    """
    import json
    import os
    from ..multihost import ENV_HOSTS, ENV_HOST_INDEX, ENV_JOIN, parse_hosts

    hosts_text = getattr(arguments, "hosts", None) or os.environ.get(ENV_HOSTS)
    if not hosts_text:
        return local_cells, devices
    specs = parse_hosts(hosts_text)
    if len(specs) <= 1:
        return local_cells, devices
    host_index = 0
    raw_join = os.environ.get(ENV_JOIN)
    if raw_join:
        host_index = int(json.loads(raw_join).get("host_index", 0))
    elif os.environ.get(ENV_HOST_INDEX):
        host_index = int(os.environ[ENV_HOST_INDEX])
    if host_index < 0 or host_index >= len(specs):
        raise ValueError(f"multihost admission host_index {host_index} out of range for {len(specs)} hosts")
    start = sum(len(spec.cards) for spec in specs[:host_index])
    count = len(specs[host_index].cards)
    if len(local_cells) < start + count:
        return local_cells, devices
    return list(local_cells[start:start + count]), tuple(specs[host_index].cards)


def _several_hosts(arguments) -> bool:
    """True when --hosts (or the multihost environment) spans more than one host."""
    import os
    from ..multihost import ENV_HOSTS, parse_hosts
    hosts_text = getattr(arguments, "hosts", None) or os.environ.get(ENV_HOSTS)
    return bool(hosts_text) and len(parse_hosts(hosts_text)) > 1


def admit(arguments):
    """The MPAS rank gate.  A single context is priced with the suite the first gate priced
    (``arguments.native_admission_suite``, set by forecast_door.admit_native_device)."""
    from ..mesh_rows import _dimensions
    from ..drivers.samehost_forecast_v841 import device_list, request_options
    from ..forecast_door import measure_device_memory, read_card_profile

    shape = _dimensions(Path(arguments.init))
    cells, levels = shape["nCells"], shape["nVertLevels"]
    named = getattr(arguments, "samehost_devices", None)
    devices = device_list(named) if named else (0,)
    if named:
        request = SimpleNamespace(grid=Path(getattr(arguments, "grid", None) or arguments.init),
                                  scratch=Path(arguments.out), cells=cells)
        options = request_options(arguments, request)
        # The real partition: every rank's local columns (halo included) and the columns it owns.
        pairs = [(int(layout.n_local_cells), int(layout.n_owned_cells)) for layout in options["layouts"]]
        # Keep the exact proven layout for the run; do not build it twice.
        arguments.samehost_layouts = options["layouts_path"]
        arguments.samehost_part = options["part_path"]
        pairs, devices = _slice_multihost_admission(arguments, pairs, devices)
        local_cells, owned_cells = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    else:
        local_cells = owned_cells = [cells]
    import cupy as cp
    profiles, memory = {}, {}
    for device in sorted(set(devices)):
        with cp.cuda.Device(device):
            # These probes read the current device; no model arrays or kernels
            # have been allocated when a request is refused here.
            profiles[device] = read_card_profile(device)
            memory[device] = measure_device_memory()
    physical_amd = bool(cp.cuda.runtime.is_hip)
    payload = input_payload_bytes(arguments.init) if physical_amd else None
    pricing = {}
    required = (amd_capacity_trial(local_cells, devices, global_cells=cells,
                                  input_payload_bytes=payload)
                if physical_amd else rank_requirements(
                    local_cells, devices, profiles, levels, basis=pricing, single_context=not named,
                    configuration='limited-area' if getattr(arguments, 'lbc_dir', None) else 'global',
                    suite=(getattr(arguments, 'native_admission_suite', None)
                           or getattr(arguments, 'physics_suite', None)),
                    qualified=qualified_defaults(arguments),
                    rollback_armed=bool(getattr(arguments, 'stop_on_refusal', False)),
                    owned_cells=owned_cells,
                    run_margin=None if named else getattr(arguments, 'memory_margin', None)))
    record = {"route": "mpas", "levels": levels, "local_cells": local_cells, "owned_cells": owned_cells,
              "devices": list(devices), "required_bytes": required,
              "free_bytes": {device: value[0] for device, value in memory.items()},
              "card_pricing": pricing}
    if named:
        # The monotonic limiter's species a pass, chosen once here for every rank (speed_words.choose_limiter_width)
        # and handed to them through this record (samehost_v842 / process_ranks_v842: round_sequence(width=...)),
        # so every rank's round-E schedule agrees.  This route's prices do not follow the width: the rank ledger's
        # rows and the co-tenant row carry the limiter's scratch inside their measured lines, each at the width its
        # runs used, and no row was measured at two widths, so none says what a narrower pass saves.  The width
        # stays today's 7 (or the words), and a run the ledger cannot hold is refused by the price below.
        from ..speed_words import choose_limiter_width
        record["limiter"] = choose_limiter_width(
            [dict(device=device, free_bytes=memory[device][0], price=lambda width: None)
             for device in sorted(set(devices))],
            run_margin=getattr(arguments, 'memory_margin', None),
            several_hosts=_several_hosts(arguments))
    record.update(backend='amd' if physical_amd else 'cuda',
                  qualified_capacity=not physical_amd,
                  capacity_trial=physical_amd,
                  basis=('experimental startup budget: halo-inclusive init payload share + 8 GiB/context; '
                         'forecast peak is unmeasured; normal physical HIP allocator'
                         if physical_amd else 'existing CUDA route footprint model'),
                  input_payload_bytes=payload)
    Path(arguments.out).mkdir(parents=True, exist_ok=True)
    import json
    (Path(arguments.out) / 'device-memory-admission.json').write_text(json.dumps(record, indent=2)+'\n')
    arguments.native_memory_admission = record
    explicit = None if named else getattr(arguments, 'memory_margin', None)
    for device, need in required.items():
        free = memory[device][0]
        if need > free:
            raise ValueError(f"MPAS device admission: card {device} needs {need} bytes for its ranks "
                             f"(halos included){_pricing_words(pricing.get(device))}, but has {free} free; "
                             f"use more cards or a smaller mesh")
        refusal = rank_margin_refusal(device, need, free, pricing.get(device), explicit)
        if refusal:
            raise ValueError(refusal)
    record["memory_margin"] = margin_fraction(explicit)
    record["memory_margin_explicit"] = explicit is not None
    if explicit is not None and explicit < margin_fraction(None) and any(
            (how or {}).get("method") == "rank ledger" for how in pricing.values()):
        import sys
        print(f"woof hex: WARNING: --memory-margin {explicit:g} is under the default {margin_fraction(None):g}: the "
              "ranks may fill their cards to the top, returning cached blocks at every physics boundary; such a run "
              "can die on its first extra product pass, history frame or physics step. More cards give it room.",
              file=sys.stderr, flush=True)
    tight = {device: how["comfortable_bytes"] for device, how in pricing.items()
             if how.get("comfortable_bytes", 0) > memory[device][0]}
    if tight:
        # Admitted under its comfortable size: say so once, with the numbers.  The run does this by itself
        # (device_memory_release returns cached blocks when a card has under a tenth of its memory free).
        record["admitted_below_comfortable_bytes"] = tight
        (Path(arguments.out) / 'device-memory-admission.json').write_text(json.dumps(record, indent=2)+'\n')
        import sys
        print("woof hex: MPAS device admission: " + "; ".join(
            f"card {device} has {memory[device][0]} bytes free for a rank that would hold {comfortable} with room "
            f"to spare and needs {required[device]}" for device, comfortable in sorted(tight.items()))
            + ": the run returns cached work arrays at physics boundaries to fit", file=sys.stderr, flush=True)
    return record


def rank_margin_refusal(device, need, free, how, explicit):
    """The refusal of a rank priced by the rank ledger whose card lacks its price plus the door's margin, or None.

    The one-card door keeps ROUTE_RUN_MARGIN over a run's peak; a rank keeps the same share over its ledger price
    (rank_ledger.margin_fraction), and ``--memory-margin`` replaces it for both. Ranks priced as co-tenants of one
    card carry their own margin and are not read here."""
    if (how or {}).get("method") != "rank ledger":
        return None
    ask = with_margin(need, explicit)
    if ask <= free:
        return None
    fraction = override_fraction(need, free)
    words = (f"MPAS device admission: card {device}'s rank needs {need:,} bytes{_pricing_words(how)}, and the door "
             f"keeps {margin_fraction(explicit):.0%} over a rank's price, so it asks {ask:,} free; the card has "
             f"{free:,}. Use more cards (one rank a card)")
    if explicit is None and fraction is not None:
        words += (f", or pass the explicit override --memory-margin {fraction:g} (or less): the rank would fill its "
                  "card, returning cached blocks at every physics boundary, and can die on its first extra product "
                  "pass, history frame or physics step")
    return words + "."


def _pricing_words(how):
    """The co-tenant price or the rank ledger in words for a refusal ('' for one member alone on one card)."""
    if how and how.get("method") == "rank ledger":
        return f": {ledger_words(how)}"
    if not how or how.get("ranks", 1) < 2:
        return ""
    return (f" as {how['ranks']} co-tenant ranks on one card, {how['local_cells']:,} local columns: "
            f"{how['fixed_mib_per_rank']:,.0f} MiB per rank + {how['mib_per_local_column']:.4f} MiB per column"
            f" (x{how['level_scale']:.3f} for levels), +{how['margin']:.0%}, from a measured "
            f"{MPAS_COTENANT_RANK_ROWS[0].ranks}-rank run")
