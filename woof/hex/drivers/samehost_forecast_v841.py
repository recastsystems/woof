"""Resident same-host execution adapter for the existing forecast front door.

Uses the existing host preparation, composite transaction, diagnostic CUDA
prep and NetCDF writer. Only rank orchestration and byte movement are added.
Regional ranks retain the native garbage element and project the global LBC
pool through the same local entity maps used for initialized state.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from collections import defaultdict
from dataclasses import fields
import functools
import json
import os
from woof.hex import card_queue
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from woof.hex.netcdf_lock import NETCDF



def forecast_dry_mass_summary(health):
    """The rank runs' dry-air mass over the checked steps (run_cuda_v841_forecast.dry_mass_summary)."""
    from woof.hex.drivers.run_cuda_v841_forecast import dry_mass_summary
    try:
        return dry_mass_summary(health)
    except Exception as error:   # a receipt summary never stops a forecast's receipts
        return {"error": f"{type(error).__name__}: {error}"}

def _prepared_attribute_view(prepared):
    return SimpleNamespace(**{field.name: getattr(prepared, field.name) for field in fields(prepared)})


def _initial_rank_surface_updates(proof, stacks, devices, surface_accumulators, cp, streams=None):
    """Upload each rank's initial accumulator snapshot on its assigned card.

    Ranks on distinct cards take their snapshots at the same time, each on its
    own thread and its card's default stream, exactly as the coordinator took
    them one after another.  Breakage the serial loop caused: each snapshot
    exports the rank's whole physics state to the host (diagnostic_snapshot),
    7.7 s for four 20 km ranks on a rented box (2026-10-13) with every card idle.
    Ranks sharing a card keep the serial order.
    """
    if len(stacks) != len(devices):
        raise ValueError("initial surface snapshots need one device per rank")

    def snapshot(rank):
        stack, device = stacks[rank], devices[rank]
        with cp.cuda.Device(device), (streams[rank] if streams is not None else nullcontext()):
            values = proof._previous_surface_updates(stack, surface_accumulators)
            # Snapshot uploads use the default stream. Finish them before
            # nonblocking rank streams can consume their initial old values.
            cp.cuda.get_current_stream().synchronize()
            if values is not None:
                for name, value in values.items():
                    if isinstance(value, cp.ndarray) and int(value.device.id) != int(device):
                        raise RuntimeError(
                            f"rank {rank} previous surface accumulator {name!r} is on device "
                            f"{value.device.id}; assigned device is {device}"
                        )
        return values

    workers = len(stacks) if len(set(devices)) == len(devices) else 1
    return _parallel_map(snapshot, range(len(stacks)), workers)


#: What a gfs_v17 run on several ranks says about the GFS-format history stream (woof.hex.gfs_history).  Each rank
#: folds its owned cells and the coordinator writes one gfs-sfcf file per history frame from every rank's rows
#: (gfs_history.attach_rank / rank_take / ranks_frame_job).  THE BREAKAGE THIS PREVENTS (two ranks at 60 km and two
#: cards at 30 km, 1 Dec 2026): such a run wrote every model history frame and no gfs-sfcf file.
GFS_HISTORY_ON_RANKS = ("written: gfs-sfcf.<valid>.nc beside each history frame, gathered from every rank's owned "
                        "cells (a resumed run continues the averages and extremes its rank checkpoints carry)")
GFS_HISTORY_OFF_ON_RANKS = "not written: the GFS-format stream is off (WOOF_HEX_GFS_HISTORY, or the suite row)"
#: The stream armed on some ranks only (a rank's geometry failed): the forecast goes on, and its status line says so
#: instead of calling the stream "off".
GFS_HISTORY_PARTIAL_ON_RANKS = "not written: the GFS-format stream armed on ranks {armed} only (see the gfs_history line)"


def _whole_mesh_cell_area(mesh, proof, layouts):
    """The whole mesh's cell areas as an array the caller owns, for :func:`_gfs_v17_whole_mesh`; None on one rank
    (nothing is gathered there) and for a mesh that carries no ``areaCell``.

    Read while the prepared mesh is held. THE BREAKAGE THIS PREVENTS: the driver releases its preparation before the
    step scope opens (``host_lifetime.release_preparation`` leaves ``host["prepared"]`` without its mesh), and the areas
    were read from ``host["prepared"].mesh`` inside that scope, so every gfs_v17 run on more than one rank stopped
    before step 1 on "SimpleNamespace object has no attribute mesh"."""
    if len(layouts) <= 1:
        return None
    import numpy as np

    try:
        return np.array(proof._mesh_value(mesh, "areaCell"), dtype=np.float64, copy=True)
    except AttributeError:
        return None


def _hour0_heights(prepared, start_step):
    """The whole mesh's interface heights for the hour-0 frame's parcel fields (``woof.hex.parcel_fields.refresh``), as an
    array the caller owns; None for a resumed run, which writes no hour-0 frame.

    Read while the preparation is held. THE BREAKAGE THIS PREVENTS: the hour-0 frame is assembled on the history writer's
    thread after ``host_lifetime.release_preparation`` has left ``host["prepared"]`` without its vertical coordinate, and
    every forecast on more than one rank, on either physics route, stopped at its first frame on "SimpleNamespace object
    has no attribute vertical" (a 120 km gfs_v17 globe on two ranks, 21 Dec 2026)."""
    if int(start_step) != 0:
        return None
    import numpy as np

    return np.array(prepared.vertical.zgrid, copy=True)


def _gfs_v17_whole_mesh(group, layouts, cell_area, *, first_step, regional=False):
    """gfs_v17's set-up reductions over every column, for ranks that each hold only their own columns.

    The gfs_v17 host forms the drag's vertical coordinate from the first step's interface pressures averaged over
    its columns, and the drag's GFS resolution row from their mean cell area (``woof.core.gfs_v17_whole_mesh``).
    Every rank gets the whole mesh's values in one-card column order: the owned columns of the step-1 interface
    pressure gathered from the ranks (before step 1 only: a resumed run's coordinate comes from its checkpoint) and
    the mesh's cell areas (``cell_area``: :func:`_whole_mesh_cell_area`, read before the preparation is released).
    THE BREAKAGE THIS PREVENTS: each rank formed its own coordinate (55 of 56 values differ
    on two ranks), so a multi-rank gfs_v17 forecast was not the one-card forecast, and its boundary record stopped
    the run. Any other suite answers None and nothing is registered.
    """
    import numpy as np

    parts = group.call("gfs_v17_interface_pressure", columns=bool(first_step))
    if all(part is None for part in parts):
        return None
    if any(part is None for part in parts):
        raise RuntimeError("gfs_v17 runs on some ranks only; every rank runs one suite")
    if regional and first_step:
        # 0.7.3: runs, with one line.  One card's regional host also averages the garbage column (a copy of the donor
        # cell) into this domain-mean coordinate; the owned union has none, so the ranks' coordinate differs from the
        # one card's by one duplicated column in the mean.  Until 0.7.3 it was refused.
        print("woof hex: gfs_v17 on a limited-area mesh over several cards: the drag coordinate's domain mean leaves "
              "out the one-card host's garbage column (one duplicated column), so it is not byte-equal to one card",
              flush=True)
    whole = None
    if first_step:
        from woof.hex.drivers.samehost_identity_v841 import _assemble_blocks
        whole = _assemble_blocks(layouts, [np.ascontiguousarray(part["pressure"]) for part in parts],
                                 "cell", 1, owned_only=True)
    if cell_area is None:
        raise RuntimeError("gfs_v17 on several ranks needs the mesh's cell areas (areaCell), and the mesh has none")
    area = np.asarray(cell_area, dtype=np.float64)
    group.call("gfs_v17_whole_mesh", interface_pressure=whole, cell_area=area)
    return {"interface_pressure": None if whole is None else list(whole.shape), "cell_area": int(area.size)}


def _checked_boundary_comparison(candidate, reference, step):
    from woof.hex.drivers.samehost_checks_v841 import compare_boundary_records

    verdict = compare_boundary_records(candidate, reference)
    if not verdict["state_invariant"] or verdict["unexpected_metadata_diffs"]:
        raise RuntimeError(
            f"partition invariance failed at step {step}: "
            f"state={verdict['state_diffs'][:4]}, "
            f"metadata={verdict['unexpected_metadata_diffs'][:4]}"
        )
    return verdict


def device_list(text):
    try:
        tokens = str(text).split(",")
        devices = tuple(int(token) for token in tokens)
    except ValueError as error:
        raise ValueError("--samehost-devices needs comma-separated device ordinals") from error
    if not devices or any(device < 0 for device in devices):
        raise ValueError("--samehost-devices needs non-negative device ordinals")
    return devices


def refuse_rank_da_cycling(*, jedi_background=False) -> None:
    """One line, before the run takes a card: the WOOF-ArWen route's same-host ranks write no JEDI background.

    THE BREAKAGE THIS PREVENTS: the background is the global cycling contract (every physics field and the edge
    winds on the whole mesh); the ranks hold them only on their own columns and nothing assembles them, so the file
    would be written from no assembled state. Until 0.7.6 the same refusal came from the rank driver after the door's
    preparation; a run the door gave several ranks by itself (a mesh one card does not hold) learnt it only there.

    ``--da-analysis`` is not refused: the rank driver recouples the analysis on the whole mesh and scatters it to
    every rank's columns and halos (:func:`woof.hex.drivers.samehost_restart_v841.scatter_analysis`), the one-card
    DA-cycling restart's semantics."""
    if jedi_background:
        raise ValueError("--jedi-background on the ArWen physics route needs one rank: same-host ranks hold the "
                         "physics fields and edge winds only on their own columns and do not assemble them into "
                         "the global background file; write the background on one card, or on the MPAS physics "
                         "route")


def validate_partition_options(arguments):
    """An experimental cut needs an explicit rank count and ownership of layout generation."""
    method = getattr(arguments, "samehost_partition", None)
    costs = getattr(arguments, "samehost_column_costs", None)
    model = getattr(arguments, "samehost_column_cost_model", None)
    if method is None:
        if costs is not None:
            raise ValueError("--samehost-column-costs needs --samehost-partition balanced-halo")
        if model is not None:
            raise ValueError("--samehost-column-cost-model needs --samehost-partition balanced-halo")
        return
    if costs is not None and model is not None:
        raise ValueError("choose one of --samehost-column-costs and --samehost-column-cost-model")
    devices = getattr(arguments, "samehost_devices", None)
    if devices is None or len(device_list(devices)) < 2:
        raise ValueError("--samehost-partition balanced-halo needs at least two --samehost-devices")
    if (getattr(arguments, "samehost_layouts", None) is not None
            or getattr(arguments, "samehost_part", None) is not None):
        raise ValueError("--samehost-partition balanced-halo generates both assets; omit --samehost-layouts and --samehost-part")


def add_partition_arguments(parser):
    from woof.hex.drivers.samehost_column_costs import TEMPO_START

    parser.add_argument("--samehost-partition", choices=("balanced-halo",),
                        help="experimental cut that balances cells, fine-core cells and optional column costs, "
                             "then scores the actual three-ring halo")
    parser.add_argument("--samehost-column-costs", type=Path, metavar="FILE.npy",
                        help="one finite positive work estimate or measured time per cell, in global grid cell order")
    parser.add_argument("--samehost-column-cost-model", choices=(TEMPO_START,),
                        help="experimental HRRRv5 TEMPO work estimate from the initialized forecast state")


def resolved_fingerprint_every(arguments):
    """Boundary fingerprint interval of an explicit same-host request.

    An unset interval means every step only when a single-card reference is
    given, because the identity gate compares every recorded boundary.  With no
    reference it means zero (initial and final boundaries only).  Breakage the
    zero default prevents: a 438,918-cell two-card forecast started without the
    option hashed the whole committed state after every step, which took about
    7 s per 0.6 s model step and grew the host process until the box killed it
    at step 126 (agency demo, 2026-10-12).
    """
    every = getattr(arguments, "samehost_fingerprint_every", None)
    if every is None:
        return 1 if getattr(arguments, "samehost_reference", None) is not None else 0
    every = int(every)
    if every < 0:
        raise ValueError("--samehost-fingerprint-every must be non-negative")
    return every


#: Layouts loaded and halo tables built in this process, keyed by what they
#: were built from (see :func:`_layouts_and_tables`).
_LAYOUT_TABLES: dict[tuple, tuple] = {}


def _layouts_and_tables(path, *, mesh_sha256, part_sha256):
    """``load_layouts_npz`` and ``build_all`` once per process for the same files.

    Breakage it prevents: the door's ownership check, its rank placement, the
    driver's own load and the field-halo planner each loaded the same layouts
    and rebuilt the same halo tables -- four ``build_all`` passes of 2.4-3.9 s
    on the 20 km mesh (rented box, 2026-10-13) before the first step.  The tables are
    frozen dataclasses of read-only arrays, so one build serves every reader;
    the key binds the layouts file's own SHA-256 and the mesh and part digests
    the load verifies, so a changed file is loaded and built again.
    """
    from woof.hex.file_digest import sha256_file
    from woof.hex.partition_assets_v841 import load_layouts_npz
    from woof.hex.partition_samehost_tables_v841 import build_all

    path = Path(path).resolve()
    key = (str(path), sha256_file(path), str(mesh_sha256), str(part_sha256))
    held = _LAYOUT_TABLES.get(key)
    if held is None:
        layouts = load_layouts_npz(path, expect_mesh_sha256=mesh_sha256,
                                   expect_part_sha256=part_sha256, expect_halo_rings=3)
        held = (layouts, build_all(layouts))
        _LAYOUT_TABLES[key] = held
    return held


def request_options(arguments, request):
    """Check ownership and destinations before a same-host run touches CUDA."""
    # The file's real SHA-256, reused for the same file version (woof.hex.file_digest):
    # the 2 GB 20 km grid was hashed six times before the first step.
    from woof.hex.file_digest import sha256_file
    devices = device_list(arguments.samehost_devices)
    from woof.hex import turbo_controls as _tc_sh
    _tc_sh.refuse_fast_parts_if_strict()
    if _tc_sh.fwd_speed_enabled() or _tc_sh.fast_dycore_enabled():
        # The MPAS rank gates (mpasphys.memory_admission, launch_v842, samehost_v842) hand in a bare request
        # (grid, scratch, cells): the suite, the init and the boundary directory are on the arguments.  Reading
        # them only from the request classified every same-host regional hrrrv5 run as "suite=unspecified,
        # domain=global, levels=-1", so GPUWM_HEX_FAST_REGIONAL_SHAPES=1 could never admit a two-card shape.
        _sh_levels = None
        _sh_lbc = getattr(request, "lbc_dir", None) or getattr(arguments, "lbc_dir", None)
        _sh_regional = _sh_lbc is not None
        _sh_init = getattr(request, "init", None) or getattr(arguments, "init", None)
        if _sh_init is not None and Path(_sh_init).exists():
            try:
                import netCDF4 as _nc4
                import numpy as _np
                with NETCDF, _nc4.Dataset(str(_sh_init), "r") as _ds:
                    if "nVertLevels" in _ds.dimensions:
                        _sh_levels = int(len(_ds.dimensions["nVertLevels"]))
                    if "bdyMaskCell" in _ds.variables:
                        _bdy = _np.ma.asarray(_ds.variables["bdyMaskCell"][:]).compressed()
                        if _bdy.size > 0 and int(_np.max(_bdy)) > 0:
                            _sh_regional = True
            except Exception:
                pass
        _sh_suite = (getattr(request, "physics_suite", None) or getattr(arguments, "physics_suite", None)
                     or getattr(arguments, "native_admission_suite", None))
        _tc_sh.require_proven_fwd_speed_shape(
            suite=_sh_suite,
            n_cells=getattr(request, "cells", None),
            n_levels=_sh_levels,
            world_size=len(devices),
            is_regional=_sh_regional,
            local_timestep=bool(getattr(request, "local_timestep", False)),
            fullstep_local_timestep=bool(getattr(request, "fullstep_local_timestep", False)),
        )
    if arguments.samehost_layouts is None and arguments.samehost_part is None:
        # Neither given: build them from this grid with the verified builder automatic card selection
        # uses (cached per grid digest).  Breakage the old refusal caused: a moving region crosses many
        # member meshes, and layouts given once were built for one member's grid only.
        arguments = built_layout_arguments(arguments, request, len(devices))
    if arguments.samehost_layouts is None or arguments.samehost_part is None:
        raise ValueError("same-host ranks need both --samehost-layouts and --samehost-part (or neither, to "
                         "build them from the grid): the layouts' halo ownership is verified against the part "
                         "file and the grid together")
    fingerprint_every = resolved_fingerprint_every(arguments)
    layouts, tables = _layouts_and_tables(arguments.samehost_layouts, mesh_sha256=sha256_file(request.grid),
                                          part_sha256=sha256_file(arguments.samehost_part))
    if len(layouts) != len(devices) or layouts[0]._global_cells != request.cells:
        raise ValueError("device assignments and layout coverage must match this mesh and partition count")
    return {"devices": devices, "layouts_path": arguments.samehost_layouts, "part_path": arguments.samehost_part,
            "transport": arguments.samehost_transport, "reference": arguments.samehost_reference,
            "fingerprint_every": fingerprint_every, "layouts": layouts,
            # The halo tables _layouts_and_tables built from these layouts (frozen, read-only): a caller that
            # needs build_all(layouts) takes them here instead of building them a second time.
            "tables": tables,
            # --samehost-ranks: one process per card (default) or rank threads, on both physics routes.
            "rank_executor": getattr(arguments, "samehost_ranks", None)}


def built_layout_arguments(arguments, request, count):
    """``arguments`` with ``count``-rank layouts and part built for ``request.grid`` (the existing builder)."""
    from woof.hex.partition_assets_v841 import BUILDER_VERSION
    from woof.hex.file_digest import sha256_file
    from woof.hex.drivers.samehost_layouts_v841 import build_assets
    from woof.hex.static_cache import _lock
    from woof.hex import time_ledger

    # This is the existing source-tree tool, not a second partition algorithm.
    # A new cycle/work directory must reuse the mesh's verified partition.
    # The old scratch-parent default rebuilt a 2.6M-cell graph/layout in
    # 49.6 s on one core with both cards idle. Keep the existing content key
    # and receipt verification; only move its default lifetime to the mesh.
    # Mesh inputs may be installed read-only or shared between users. Keep
    # generated assets in the writable user cache, never beside the grid.
    from woof.hex.assets import hex_cache_root
    root = hex_cache_root()
    assets = root / "samehost-layouts" / sha256_file(request.grid) / BUILDER_VERSION.replace("/", "-") / f"ranks{count}"
    with time_ledger.stage("prep.partition"):
        # Several cycles can start together. The next caller verifies the
        # completed receipt under the same lock instead of racing METIS or
        # reading partially written layouts. Reuse the static-cache lock.
        with _lock(assets / ".build.lock"):
            method = getattr(arguments, "samehost_partition", None)
            if method is None:
                receipt = build_assets(request.grid, ranks=count, output_dir=assets)
            else:
                model = getattr(arguments, "samehost_column_cost_model", None)
                init = None
                if model is not None:
                    init = getattr(request, "init", None) or getattr(arguments, "init", None)
                receipt = build_assets(request.grid, ranks=count, output_dir=assets, partition_method=method,
                                       column_costs=getattr(arguments, "samehost_column_costs", None),
                                       column_cost_model=model, init=init)
    selected = SimpleNamespace(**vars(arguments))
    selected.samehost_layouts = Path(receipt["layouts"])
    selected.samehost_part = Path(receipt["part"])
    return selected


def mpas_suite_lease_vram_mib(grid, count, *, cells, levels=55, suite):
    """:func:`lease_vram_mib` for a member on a named MPAS suite.

    Two or more cards: every rank of the partition the door builds (the verified, cached layout builder) priced by
    the rank ledger the forecast door admits it with (:mod:`woof.hex.mpasphys.rank_ledger`), and the largest rank's
    ``comfortable_bytes``: what its card shows with room to spare, so a co-tenant leased beside it is never short.
    Before the mesh is built, the largest rank's columns estimated from the cell count
    (:func:`woof.hex.mpasphys.rank_ledger.largest_rank`).  One card: the one-member curve the forecast door prices
    one card with (``device_admission.route_required_free_bytes``, on this host's card).

    THE BREAKAGE IT PREVENTS (2026-11-25): a named MPAS suite returned no lease size at all ("a named MPAS suite
    route prices its own device memory"), so a box lease beside a 15 km rank was sized by hand."""
    import math
    from woof.hex.mpasphys.rank_ledger import MIB, largest_rank, rank_ledger

    count = int(count)
    if count == 1:
        from woof.hex.device_admission import model_for_card, route_required_free_bytes
        from woof.hex.forecast_door import read_card_profile

        card = read_card_profile()
        required = route_required_free_bytes(int(cells), model_for_card(card, "global", levels=int(levels)),
                                             route="mpas", suite=suite)
        return {"vram_mib_per_card": int(math.ceil(required / MIB)), "cards": 1, "local_columns": [int(cells)],
                "card": card.as_dict(), "suite": suite,
                "basis": "one member on one card: the MPAS route's one-card curve, its margin included"}
    if Path(grid).is_file():
        from types import SimpleNamespace
        from woof.hex.file_digest import sha256_file
        from woof.hex.partition_assets_v841 import load_layouts_npz

        selected = built_layout_arguments(SimpleNamespace(), SimpleNamespace(grid=Path(grid)), count)
        layouts = load_layouts_npz(selected.samehost_layouts, expect_mesh_sha256=sha256_file(grid),
                                   expect_part_sha256=sha256_file(selected.samehost_part), expect_halo_rings=3)
        ranks = [(int(layout.n_local_cells), int(layout.n_owned_cells)) for layout in layouts]
        partition = "the partition the forecast door builds"
    else:
        shape = largest_rank(int(cells), count)
        ranks = [(shape["local_cells"], shape["owned_cells"])]
        partition = shape["basis"]
    ledgers = [rank_ledger(local, int(levels), suite=suite, owned_cells=owned) for local, owned in ranks]
    largest = max(ledgers, key=lambda ledger: ledger["comfortable_bytes"])
    return {"vram_mib_per_card": int(math.ceil(largest["comfortable_bytes"] / MIB)), "cards": count,
            "local_columns": [local for local, _ in ranks], "owned_columns": [owned for _, owned in ranks],
            "required_mib_per_card": int(math.ceil(largest["required_bytes"] / MIB)), "suite": suite,
            "ledger_row": largest["row"],
            "basis": (f"the rank ledger's comfortable size of the largest rank ({partition}): what its card shows "
                      "with room to spare")}


def lease_vram_mib(grid, count, *, cells, levels=55, suite=None):
    """The per-card VRAM a box lease should declare for this mesh on ``count`` cards of this host.

    ``suite``: a named MPAS suite is priced as the MPAS route's forecast door prices it
    (:func:`mpas_suite_lease_vram_mib`); None is the WOOF-ArWen route's row below.

    THE BREAKAGE IT PREVENTS: box leases were declared by hand from an old
    receipt (the 30 km 2-card run declared 26,000 MiB and each card peaked at
    29,538 MiB), so the pool admitted other jobs against memory the run was
    already using.  This prices exactly what the forecast door's admission
    prices -- the same footprint row, through the measured same-host rank
    peaks, on this host's card, at the real local column count of the
    partition the door will build (the verified, cached layout builder) --
    and returns its required bytes (predicted peak plus the card margin).
    Reads the card's shape from the driver, so it needs a visible card.
    """
    import math
    from types import SimpleNamespace
    from woof.hex.device_admission import MIB, _through_measured_rank_peaks, model_for_card, samehost_rank_model
    from woof.hex.forecast_door import read_card_profile
    from woof.hex.file_digest import sha256_file
    from woof.hex.partition_assets_v841 import load_layouts_npz

    if suite is not None:
        return mpas_suite_lease_vram_mib(grid, count, cells=cells, levels=levels, suite=suite)
    count = int(count)
    card = read_card_profile()
    if count > 1:
        selected = built_layout_arguments(SimpleNamespace(), SimpleNamespace(grid=Path(grid)), count)
        layouts = load_layouts_npz(selected.samehost_layouts, expect_mesh_sha256=sha256_file(grid),
                                   expect_part_sha256=sha256_file(selected.samehost_part), expect_halo_rings=3)
        local = [int(layout.n_local_cells) for layout in layouts]
        from woof.hex.drivers.samehost_rank_group_v841 import executor_choice
        executor, _ = executor_choice(None, tuple(range(count)))
        model = samehost_rank_model(model_for_card(card, "global"), ranks=count,
                                    process_ranks=executor == "processes")
        basis = "same-host rank admission row at the largest rank's local columns"
    else:
        local = [int(cells)]
        model = _through_measured_rank_peaks(model_for_card(card, "global"), single_card=True)
        if int(levels) != model.levels:
            from dataclasses import replace
            scale = max(1.0, int(levels) / model.levels)
            model = replace(model, levels=int(levels), bytes_per_cell=model.bytes_per_cell * scale,
                            restated_bytes_per_cell=model.restated_bytes_per_cell * scale, stage_peak_fits=())
        basis = "single-card admission row, through the measured single-card peak where one exists"
    required = max(model.required_bytes(n) for n in local)
    return {"vram_mib_per_card": int(math.ceil(required / MIB)), "cards": count,
            "local_columns": local, "predicted_peak_mib": round(max(model.predict_bytes(n) for n in local) / MIB),
            "card": card.as_dict(), "basis": basis, "model": model.provenance}


def visible_card_memory():
    """Read only CUDA-visible cards, after the rental queue masks its grant."""
    for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        if os.environ.get(name, "") not in ("", "0"):
            raise ValueError(f"{name} is set; automatic card selection cannot query a local card")
    import cupy as cp
    count = int(cp.cuda.runtime.getDeviceCount())
    if count < 1:
        raise ValueError("automatic card selection needs a CUDA-visible card to avoid allocating a forecast on no device")
    return tuple(int(cp.cuda.runtime.getDeviceProperties(device)["totalGlobalMem"])
                 for device in range(count))


def card_free_memory(count):
    """Ordinal -> (free, total) bytes of the ``count`` visible cards before any CUDA context; {} where NVML does not say."""
    from woof.hex.samehost_admission import cuda_card_memory, within_pool_limits
    try:
        import cupy as cp
        return {device: (int(free), int(total))
                for device, (free, total) in within_pool_limits(cuda_card_memory(cp, tuple(range(count)))).items()}
    except Exception:  # no CuPy, no NVML answer or no device: the count rule goes on without the free memory
        return {}


def split_fits(request, levels, free):
    """``fits(count)`` for :func:`woof.hex.card_choice.choose` on this route: whether each of the ``count`` freest cards
    (``free``: bytes, freest first) holds the largest rank of the split, at the price :func:`admit_request` asks of a
    rank alone on its card (one card: what the forecast door asks of one member). The real partition is priced again
    before any card is used."""
    from woof.hex import forecast_door as door
    from woof.hex.device_admission import (admission_suite, arwen_shared_card_floor_bytes, model_for_card,
                                          samehost_rank_model)
    from woof.hex.mpasphys.rank_ledger import largest_rank

    card = door.read_card_profile()
    suite = admission_suite(getattr(request, "physics_suite", None))
    margin = getattr(request, "memory_margin", None)

    def fits(count):
        if len(free) < count:
            return False
        local = largest_rank(int(request.cells), count)["local_cells"]
        model = model_for_card(card, "global", levels=int(levels))
        if count > 1:
            model = samehost_rank_model(model, ranks=count, process_ranks=True)
        need = max(int(model.required_bytes(local)),
                   arwen_shared_card_floor_bytes([local], int(levels), suite, margin, card=card,
                                                 mesh_cells=int(request.cells)) or 0)
        return need <= free[count - 1]

    return fits


def start_levels(request):
    """The start's own level count (55 where no start says)."""
    from woof.hex.mesh_rows import _dimensions
    try:
        return int(_dimensions(Path(request.init))["nVertLevels"])
    except (AttributeError, TypeError, OSError, KeyError, ValueError):
        return 55


def choose_cards(request, memory):
    """(policy, devices): the count ``select_card_count`` gives this run and the cards it takes, the freest that nobody
    else uses (:func:`woof.hex.card_choice.free_cards`), every visible card where those do not hold it."""
    from woof.hex.card_choice import free_cards
    from woof.hex.device_admission import select_card_count
    from woof.hex.rank_processes import supported

    ok, why = supported()
    several = (ok, "" if ok else why)
    levels = start_levels(request)
    available = card_free_memory(len(memory))
    if not available:
        policy = select_card_count(request.cells, min(memory), len(memory), levels=levels, several=several)
        return policy, tuple(range(policy["selected_cards"]))
    everything = sorted(available, key=lambda card: (-available[card][0], card))
    for cards in (free_cards(available), everything):
        fits = split_fits(request, levels, [available[card][0] for card in cards])
        policy = select_card_count(request.cells, min(memory), len(cards), levels=levels, fits=fits, several=several)
        if policy["reason"] != "no count holds it":
            break
    policy["visible_cards"] = len(memory)
    return policy, tuple(sorted(cards[:policy["selected_cards"]]))


def resumed_cards(arguments, memory=None):
    """(policy, devices) of a run that resumes a checkpoint: the count that wrote it, on the freest cards nobody else
    uses (woof.hex.restart_ranks names the breakage). None without a checkpoint of this route."""
    checkpoint = getattr(arguments, "restart_from", None)
    if checkpoint is None or not Path(checkpoint).is_file():   # a missing file is refused by name further on
        return None
    from woof.hex import restart_ranks
    count = restart_ranks.written_on(checkpoint)
    if count is None:
        return None
    policy = {"selected_cards": max(count, 1), "reason": "restart",
              "basis": f"the checkpoint was written on {max(count, 1)} card{'s' if count > 1 else ''}"}
    if count == 0:
        return policy, ()
    memory = visible_card_memory() if memory is None else memory
    if len(memory) < count:
        if restart_ranks.any_count(checkpoint):   # cut again for the cards this machine has, chosen as for any run
            return None
        raise ValueError(restart_ranks.count_words(count, len(memory)))
    from woof.hex.card_choice import free_cards
    available = card_free_memory(len(memory))
    order = sorted(available, key=lambda card: (-available[card][0], card)) or list(range(len(memory)))
    idle = free_cards(available) if available else []
    policy["visible_cards"] = len(memory)
    return policy, tuple(sorted((idle if len(idle) >= count else order)[:count]))


def automatic_options(arguments, request):
    """Use capacity policy rows, then the existing verified layout builder."""
    from woof.hex.device_admission import select_card_count, single_card_rows
    from woof.hex import time_ledger

    # LTS is a one-card feature unless the caller explicitly names resident
    # ranks. Do this before the capacity census or layout construction: a
    # large mesh and extra visible cards must not turn LTS into multi-card.
    if (getattr(request, "fullstep_local_timestep", False)
            or getattr(request, "local_timestep", False)):
        time_ledger.emit("forecast.construct", attrs={"card_selection": {
            "selected_cards": 1,
            "basis": "local time stepping defaults to one card; multi-card needs --samehost-devices",
        }})
        return None

    resumed = resumed_cards(arguments)
    # No device query or step-loop replacement for rows that always select one.
    policy = select_card_count(request.cells, 0, 1)
    if resumed is not None and not resumed[1]:   # one card, no ranks
        time_ledger.emit("forecast.construct", attrs={"card_selection": resumed[0]})
        return None
    if resumed is None and single_card_rows(request.cells):
        grant = card_queue.granted()
        visible = grant or [token for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if token]
        policy.update(visible_cards=len(visible) if visible else None, card_memory_bytes=None,
                      basis="every memory tier for this mesh selects one card; no extra CUDA census")
        time_ledger.emit("forecast.construct", attrs={"card_selection": policy})
        return None
    memory = visible_card_memory() if resumed is None else ()
    policy, devices = choose_cards(request, memory) if resumed is None else resumed
    count = policy["selected_cards"]
    time_ledger.emit("forecast.construct", attrs={"card_selection": policy})
    if resumed is not None:
        print(f"woof hex: {policy['basis']}, so this run resumes on {count} (cards "
              f"{','.join(str(card) for card in devices)})", file=sys.stderr, flush=True)
    if len(memory) > 1:
        from woof.hex import card_choice
        card_choice.say(card_choice.words(policy, cells=request.cells))
    if count == 1 and resumed is None:
        return None
    from woof.hex.file_digest import sha256_file

    selected = built_layout_arguments(arguments, request, count)
    selected.samehost_devices = ",".join(str(device) for device in devices)
    selected.samehost_fingerprint_every = int(getattr(request, "fingerprint_every", 0))
    options = request_options(selected, request)
    from woof.hex.partition_topology_v841 import place_ranks
    _, tables = _layouts_and_tables(options["layouts_path"], mesh_sha256=sha256_file(request.grid),
                                    part_sha256=sha256_file(options["part_path"]))
    placement = place_ranks(tables, options["devices"])
    options["devices"] = tuple(placement["devices"])
    policy["topology_placement"] = placement
    options["card_selection"] = policy
    return options


def rank_event(output_root, stage, phase, rank, device, *, attrs=None):
    """Emit through the shared ledger with physical card and rank identity."""
    try:
        from woof.timeline.ledger import emit
    except ModuleNotFoundError:
        # gpuwm 2.8.7 and earlier carry no woof.timeline; a rank event is
        # telemetry and must not stop a same-host forecast.
        return
    grant = card_queue.granted()
    visible = grant or os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    token = visible[device] if device < len(visible) else ""
    card = int(token) if token.isdecimal() else (None if token else device)
    emit(stage, phase, path=os.environ.get("WOOF_TIME_LEDGER") or str(Path(output_root) / "timeline.jsonl"),
         product="hex", card=card, attrs={"rank": rank, "visible_device": device,
                                         "span_id": f"rank{rank}", **(attrs or {})})


@contextmanager
def output_span(stage, step):
    """Observe the existing coordinator capture and writer without replacing it."""
    from woof.hex import time_ledger
    time_ledger.emit(stage, "begin", attrs={"step": step, "scope": "samehost_coordinator"})
    try:
        yield
    finally:
        time_ledger.emit(stage, "end", attrs={"step": step, "scope": "samehost_coordinator"})


def _parallel_map(function, items, workers):
    """Run ``function`` over ``items`` on ``workers`` threads, results in item order.

    The interpreter runs with the GIL disabled, so numpy gathers and hashes on
    different arrays proceed in parallel.  The first exception is re-raised.
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [function(item) for item in items]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(workers, len(items)), thread_name_prefix="hex-gather") as pool:
        return list(pool.map(function, items))


def _lead_label(step, *, dt):
    """A frame's lead as the plain line names it: f004 at whole hours, else the lead in minutes."""
    seconds = float(step) * float(dt)
    return f"f{int(round(seconds / 3600)):03d}" if abs(seconds % 3600) < 1e-6 else f"+{seconds / 60:.0f} min"


def _writer_registry():
    """The species rows this run registered (run_time_registry), for the history writer process to register too.

    Only the species registries: the writer process imports no physics or card module."""
    from woof.hex import run_time_registry
    record = run_time_registry.snapshot()
    return {"species_rows": record.get("species_rows", []), "extended_rows": record.get("extended_rows", [])}


def _remote_hosts(group):
    """How many hosts other than this one send rank fields (each gets a wire share in the memory bound)."""
    for name in ("remote_hosts", "n_remote_hosts"):
        value = getattr(group, name, None)
        if isinstance(value, int):
            return value
        if isinstance(value, (list, tuple, set)):
            return len(value)
    hosts = getattr(group, "hosts", None)
    if isinstance(hosts, (list, tuple, set)) and hosts:
        return max(0, len(set(hosts)) - 1)
    return 0


def _history_kind(name):
    return "edge" if name == "normal_u" else "cell"


def _accepts(function, name):
    import inspect
    try:
        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def _assemble_into(layouts, arrays, kinds, pads, out):
    """``assemble_owned_arrays`` of the whole frame, straight into ``out`` (the frame map) when the assembly takes a
    target (identity contract 2), else into its own arrays (the frame map then copies them, field by field)."""
    from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays
    if out is not None and _accepts(assemble_owned_arrays, "out"):
        return assemble_owned_arrays(layouts, arrays, kinds=kinds, native_pads=pads, consume=True, out=out)
    return assemble_owned_arrays(layouts, arrays, kinds=kinds, native_pads=pads, consume=True)


def _streams_fields(pending):
    """Whether this frame can be assembled field by field as the ranks' fields arrive (identity contracts 2, 3)."""
    from woof.hex.drivers import samehost_identity_v841 as identity
    return (hasattr(identity, "assemble_owned_field") and bool(pending)
            and all(callable(getattr(rank, "field", None)) for rank in pending))


def _pending_names(rank):
    names = getattr(rank, "names", None)
    if names is not None:
        return tuple(names() if callable(names) else names)
    return tuple(rank.result())


def _assemble_streamed(layouts, pending, pads, frame, meta, static):
    """Assemble each field into the frame map as soon as every rank's slab of it is here, and hand it to the writer
    at once: the encoder starts on the first field while later ones are still on the wire."""
    if pads:
        # The streamed assembly (identity contract 2) has no native padding: a regional frame is assembled whole.
        arrays = [rank.result() for rank in pending]
        return _assemble_into(layouts, arrays, {name: _history_kind(name) for name in arrays[0]}, pads, frame.out)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from woof.hex.drivers import samehost_identity_v841 as identity
    from woof.hex.partition_executor_v841 import ExecutorError
    from woof.hex.partition_samehost_tables_v841 import build_all

    def _abort_all(error):
        for rank_frame in pending:
            abort = getattr(rank_frame, "abort", None)
            if callable(abort):
                try:
                    abort(f"streamed assembly failed: {type(error).__name__}: {error}")
                except Exception:
                    pass

    layouts = tuple(layouts)
    pool = None
    futures = []
    try:
        # Validate partition ownership ONCE per frame instead of re-running build_all(layouts) for every field (~50x/frame).
        build_all(layouts)
        first_names = set(_pending_names(pending[0]))
        for rank_frame in pending[1:]:
            if set(_pending_names(rank_frame)) != first_names:
                raise ExecutorError("history field paths diverge between ranks")
        names = sorted(first_names)
        frame.declare(names, meta=meta, static=static)

        def one(name):
            array = identity.assemble_owned_field(layouts, pending, name, _history_kind(name), out=frame.out,
                                                  _validated=True)
            frame.ready(name, {name: array})
            return name, array

        # Sorted order is the order the fields arrive in and the order the encoder reads them.
        pool = ThreadPoolExecutor(max_workers=min(len(names) or 1, 4), thread_name_prefix="hex-history-field")
        futures = [pool.submit(one, name) for name in names]
        assembled_unordered = {}
        for fut in as_completed(futures):
            name, array = fut.result()
            assembled_unordered[name] = array
    except BaseException as error:
        # Abort every participating receiver frame immediately so a failed validation/declare/scatter never
        # leaves TCP staging charged or sibling field workers deadlocked.
        for fut in futures:
            fut.cancel()
        _abort_all(error)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    # Require every rank frame's terminal wire/schema validation before declaring assembly complete.
    for rank_frame in pending:
        done_fn = getattr(rank_frame, "done_future", None)
        if callable(done_fn):
            done_fn().result()
    return {name: assembled_unordered[name] for name in names}


def _call_build(build, *args, frame=None):
    """``build(*args)``, with ``frame=`` when there is a frame map and ``build`` takes it (the old builds do not)."""
    if frame is not None:
        import inspect
        try:
            parameters = inspect.signature(build).parameters
        except (TypeError, ValueError):
            parameters = {}
        if "frame" in parameters or any(p.kind is p.VAR_KEYWORD for p in parameters.values()):
            return build(*args, frame=frame)
    return build(*args)


def _off_path_workers(name, default):
    text = os.environ.get(name, str(default))
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 1:
        raise ValueError(f"{name} must be a positive integer; prevents an ambiguous writer receipt")
    return value


class _AsyncHistoryWriter:
    """Build and write history frames on background threads, off the step path.

    Breakage it prevents: the coordinator wrote each 4.6 GB global-15 km
    frame inline (about 100 s per frame on the 8-card RTX PRO 6000 host, 2026-10-10 smoke), so every
    history time stalled all ranks for the whole NetCDF write; after that
    moved off the path (58373c1) the capture still held every rank for about
    27 s per frame (smoke timeline: 126.5 s capture, 96.6 s of it the write),
    because the owned-array assembly, the f000 overlay and the physical gate
    ran on the coordinator.  Now only the per-rank device gather stays on the
    step path; ``submit`` takes a ``build`` callable that assembles the
    snapshot from those host copies, runs the unchanged physical gate and
    returns ``(snapshot, static)`` on a writer thread. Array hashes run on
    a bounded thread pool and the NetCDF write runs in a CHILD PROCESS: the
    legacy netCDF4/HDF5 extension is not thread-safe and the free-threaded
    serial-I/O guard (samehost_serial_io_v841) refuses any extension call
    off the coordinator thread, so the child is a separate interpreter
    calling the unchanged ``write_snapshot_netcdf`` with the module constants
    this process bound for the mesh.

    Array buffers are spooled on up to four threads while their hashes run,
    then mapped privately by the child. Every hash must succeed before the
    child launches. This avoids reading a second multi-GB array copy into the
    child's heap; the bounded frame slots also bound the spool lifetime.

    ``WOOF_HEX_HISTORY_WRITERS`` (default 2) frames, including capture,
    are in flight at once (submission waits before gathering another frame),
    each in its own child: one writer took about 100 s per 15 km frame, longer
    than the interval between hourly frames at MPAS-A's dt.  Records, hashes
    and gates are re-keyed in step order on ``close``, so receipts do not
    depend on which frame finished first.  A failure (gate refusal, child
    error) is re-raised on the next ``submit`` and by ``close``, so a frame is
    never dropped silently.  When ``ready_path`` is given, one JSON line per
    finished frame (step, path, seconds, UTC) is appended there, which is how
    a renderer starts on a frame the moment it is complete.
    ``WOOF_HEX_ASYNC_HISTORY=0`` restores the inline writer.

    THE FRAME PIPELINE (default since 26 Nov 2026; ``WOOF_HEX_HISTORY_PIPELINE=off`` restores the per-frame child
    above). One writer process for the whole forecast reads each frame in place from a tmpfs frame map
    (:mod:`woof.hex.history_pipeline`): no spool copy (14 s and 37.8 GB a 15 km L127 frame), no interpreter start a
    frame, the run's species row bound for the writer (the 16-card frame's seven TEMPO species had empty units),
    the hashes and the gate beside the encoder, the durable mark before the file digest, and back-pressure that
    says which frame waits and for what. ``build`` may take ``frame=`` (a :class:`history_pipeline.FrameHandle`)
    to assemble straight into the map.
    """

    def __init__(self, write, array_sha256, frame_records, frame_hashes, *, workers=1,
                 ready_path=None, gates=None, species=None, registry=None, describe=None, remote_hosts=0,
                 pipeline=None):
        import queue
        import threading
        self._module = write.__module__
        module = __import__("sys").modules[self._module]
        # Mesh-bound constants (N_CELLS, N_LEVELS, SCALAR_NAMES ...) are module
        # globals rebound at run time; the child must see the same values.
        self._constants = {name: value for name, value in vars(module).items()
                           if name.isupper() and isinstance(value, (int, float, str, bool, tuple))}
        self._write, self._sha = write, array_sha256
        self._records, self._hashes = frame_records, frame_hashes
        self._gates = gates
        self._ready = Path(ready_path) if ready_path is not None else None
        self._queue = queue.Queue()
        self._slots = threading.BoundedSemaphore(int(workers))
        self._lock = threading.Lock()
        self._error = None
        self.write_seconds = 0.0
        self.frames = 0
        self.workers = int(workers)
        if self.workers < 1:
            raise ValueError("history writers must be positive")
        # Bound queued plus active frames, including each build closure's
        # captured host arrays. Queue(maxsize) alone excludes active frames.
        self._slots = threading.BoundedSemaphore(self.workers)
        self._closed = False
        self._admitting = 0
        self._admit_cond = threading.Condition(self._lock)
        self.slot_wait_seconds = 0.0
        from woof.hex import history_pipeline
        use_pipeline = history_pipeline.enabled() if pipeline is None else bool(pipeline)
        self._pipeline = None
        self._complete_queue = None
        self._complete_thread = None
        if use_pipeline:
            self._pipeline = history_pipeline.HistoryPipeline(
                write, array_sha256, frames_in_flight=self.workers, constants=self._constants,
                species=tuple(species) if species is not None else None, registry=registry,
                remote_hosts=remote_hosts, describe=describe,
                hash_workers=_off_path_workers("WOOF_HEX_GATHER_THREADS", 8))
            self._complete_queue = queue.Queue()
            self._complete_thread = threading.Thread(
                target=self._complete_loop, name="hex-history-complete", daemon=True
            )
            self._complete_thread.start()
        self._threads = [threading.Thread(target=self._run, name=f"hex-history-writer-{index}", daemon=True)
                         for index in range(self.workers)]
        for thread in self._threads:
            thread.start()

    def receipt(self):
        """The writer's own receipt block (the pipeline's bounds, waits and process), or None on the old path."""
        return self._pipeline.receipt() if self._pipeline is not None else None

    def _reserve(self):
        if self._closed:
            raise RuntimeError("history writer is closed")
        if not self._slots.acquire(blocking=False):
            began = time.perf_counter()
            print(f"history writer behind: step {getattr(self, '_next_step', '?')} waits; {self.workers} frames "
                  "writing; forecast paused until one is written", flush=True)
            self._slots.acquire()
            self.slot_wait_seconds += time.perf_counter() - began
        if self._error is not None:
            self._slots.release()
            raise RuntimeError(f"history writer failed earlier: {self._error!r}") from self._error

    class _SlotReservation:
        """Truthy reservation token for non-pipeline mode so close() tracks in-flight admissions identically."""

        __slots__ = ("_from_reserve",)

        def __init__(self):
            self._from_reserve = True

    def reserve(self, step, path):
        """Wait for room for one more frame (saying so when it waits); the token goes to ``capture``.

        A separate call so the forecast can account the wait apart (``wall_accounting.history_slot_wait``)."""
        import threading
        with self._admit_cond:
            if self._closed:
                raise RuntimeError("history writer is closed")
            if self._error is not None:
                raise RuntimeError(f"history writer failed earlier: {self._error!r}") from self._error
            self._admitting += 1
        handle = None
        slot_acquired = False
        try:
            if self._pipeline is not None:
                before = self._pipeline.slot_wait_seconds
                handle = self._pipeline.reserve(step, path)
                self.slot_wait_seconds += self._pipeline.slot_wait_seconds - before
                # Bind completion ticket at reservation time so strict reservation order is preserved even if
                # submit() calls arrive out of order, and close() waits for admission before posting sentinels.
                ticket = {
                    "step": step,
                    "path": path,
                    "frame": handle,
                    "future": None,
                    "ready": threading.Event(),
                    "hashes": None,
                    "began": None,
                    "build_error": None,
                    "cancelled": False,
                }
                handle._complete_ticket = ticket
                handle._from_reserve = True
                self._complete_queue.put(ticket)
                return handle
            self._next_step = step
            self._reserve()
            slot_acquired = True
            return self._SlotReservation()
        except BaseException as error:
            if handle is not None and not handle.verdict_sent:
                try:
                    handle.cancel(error)
                except BaseException:
                    pass
            elif slot_acquired:
                self._slots.release()
            with self._admit_cond:
                self._admitting = max(0, self._admitting - 1)
                self._admit_cond.notify_all()
            raise

    def _release_reservation(self, reservation, error):
        """A capture that failed before its frame existed gives its room back; the forecast raises the error."""
        was_reserved = bool(getattr(reservation, "_from_reserve", False))
        if was_reserved:
            reservation._from_reserve = False
        try:
            if self._pipeline is not None:
                ticket = getattr(reservation, "_complete_ticket", None)
                if ticket is not None:
                    ticket["cancelled"] = True
                    ticket["build_error"] = error
                    ticket["ready"].set()
                reservation.cancel(error)
            else:
                self._slots.release()
        finally:
            if was_reserved:
                with self._admit_cond:
                    self._admitting = max(0, self._admitting - 1)
                    self._admit_cond.notify_all()

    def _submit_reserved(self, step, path, build, reservation=None, *, _pre_reserved: bool = False):
        from concurrent.futures import Future
        import threading
        ticket = getattr(reservation, "_complete_ticket", None) if self._pipeline is not None else None
        try:
            if _pre_reserved and reservation is not None and getattr(reservation, "_from_reserve", False):
                reservation._from_reserve = False
            if self._pipeline is not None and reservation is not None:
                reservation.timings["handover_at"] = time.perf_counter()
            future = Future()
            with self._admit_cond:
                if self._closed:
                    raise RuntimeError("history writer is closed")
                if self._pipeline is not None:
                    if ticket is None:
                        # Direct reservation created outside reserve() (e.g. unit test calling _pipeline.reserve() directly).
                        ticket = {
                            "step": step,
                            "path": path,
                            "frame": reservation,
                            "future": future,
                            "ready": threading.Event(),
                            "hashes": None,
                            "began": None,
                            "build_error": None,
                            "cancelled": False,
                        }
                        reservation._complete_ticket = ticket
                        self._complete_queue.put(ticket)
                    else:
                        ticket["future"] = future
                self._queue.put((step, path, build, future, reservation, ticket))
        except BaseException as error:
            # Never leave a ticket unsignaled or reservation orphaned if Future()/handover/queue insertion or close fails!
            if ticket is not None:
                ticket["cancelled"] = True
                ticket["build_error"] = error
                ticket["ready"].set()
            if self._pipeline is not None and reservation is not None and not reservation.verdict_sent:
                try:
                    reservation.cancel(error)
                except BaseException:
                    pass
            elif self._pipeline is None and _pre_reserved:
                self._slots.release()
            raise
        finally:
            if _pre_reserved:
                with self._admit_cond:
                    self._admitting = max(0, self._admitting - 1)
                    self._admit_cond.notify_all()
        return future

    def submit(self, step, path, build, reservation=None):
        pre_reserved = bool(getattr(reservation, "_from_reserve", False))
        if reservation is None:
            reservation = self.reserve(step, path)
            pre_reserved = True
        try:
            wrapped = functools.partial(_call_build, build)
        except BaseException as error:
            if pre_reserved:
                self._release_reservation(reservation, error)
            raise
        return self._submit_reserved(step, path, wrapped, reservation, _pre_reserved=pre_reserved)

    def capture(self, step, path, gather, build, reservation=None):
        # Reserve BEFORE allocating another frame's pinned storage. A slow
        # disk or product consumer cannot grow the history buffer inventory.
        pre_reserved = bool(getattr(reservation, "_from_reserve", False))
        if reservation is None:
            reservation = self.reserve(step, path)
            pre_reserved = True
        try:
            arrays = gather()
            wrapped = functools.partial(_call_build, build, arrays)
        except BaseException as error:
            self._release_reservation(reservation, error)
            raise
        return self._submit_reserved(step, path, wrapped, reservation, _pre_reserved=pre_reserved)

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            if self._pipeline is not None:
                self._run_pipelined(*item)
                item = None   # an idle writer thread must not hold the last frame's build (and its arrays)
                continue
            step, path, build, future, _, _ = item
            began = time.perf_counter()
            try:
                if self._error is not None:
                    raise RuntimeError(f"history writer failed earlier: {self._error!r}") from self._error
                with output_span("forecast.output.history", step):
                    snapshot, static = build()
                    items = list(snapshot["arrays"].items())
                    from concurrent.futures import ThreadPoolExecutor
                    hash_workers = min(len(items) or 1,
                                       _off_path_workers("WOOF_HEX_GATHER_THREADS", 8))
                    # Both readers see the same captured arrays. Hash while
                    # the handoff copies them, then require every hash before
                    # launching a child that can publish a history file.
                    with ThreadPoolExecutor(max_workers=hash_workers,
                                            thread_name_prefix="hex-history-hash") as pool:
                        pending = [(name, pool.submit(self._sha, array)) for name, array in items]

                        def checked_hashes():
                            return {name: future.result() for name, future in pending}

                        record = self._write_in_child(step, path, snapshot, static,
                                                      before_launch=checked_hashes)
                        hashes = checked_hashes()
                seconds = time.perf_counter() - began
                with self._lock:
                    self._hashes[str(step)] = hashes
                    self._records[str(step)] = record
                    self.frames += 1
                    if self._ready is not None:
                        from datetime import datetime, timezone
                        with self._ready.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps({
                                "step": int(step), "path": str(path), "seconds": round(seconds, 3),
                                "utc": datetime.now(timezone.utc).isoformat()}) + "\n")
                future.set_result(record)  # file closed, hashes and ready manifest published
            except BaseException as error:  # re-raised on the coordinator by submit()/close()
                future.set_exception(error)
                with self._lock:
                    if self._error is None:
                        self._error = error
            finally:
                with self._lock:
                    self.write_seconds += time.perf_counter() - began
                # Do not retain the last frame while this worker waits idle.
                item = build = snapshot = static = items = pending = checked_hashes = None
                self._slots.release()

    @staticmethod
    def _set_future_result(future, value):
        from concurrent.futures import InvalidStateError
        if not future.done():
            try:
                future.set_result(value)
            except InvalidStateError:
                pass

    @staticmethod
    def _set_future_exception(future, error):
        from concurrent.futures import InvalidStateError
        if not future.done():
            try:
                future.set_exception(error)
            except InvalidStateError:
                pass

    def _run_pipelined(self, step, path, build, future, frame, ticket):
        """One frame on the pipeline: assemble into the map, publish, hash/gate, then release input leases immediately.

        Post-verdict completion (awaiting the writer process's durable/digest result and appending ``history-ready.jsonl``)
        runs on ``_complete_thread`` in strict reservation order so slow whole-file SHA-256 digests never starve
        build workers, never hold rank frame leases open, and never invert ready-manifest order.
        """
        began = time.perf_counter()
        snapshot = static = placed = None
        try:
            if self._error is not None:
                raise RuntimeError(f"history writer failed earlier: {self._error!r}") from self._error
            with output_span("forecast.output.history", step):
                mark = time.perf_counter()
                snapshot, static = build(frame=frame)
                frame.timings["build_seconds"] = round(time.perf_counter() - mark, 3)
                placed = frame.publish(snapshot, static)
                hashes = frame.finish()
                # Drop all assembled/input array references BEFORE awaiting the writer child's disk/SHA-256 completion,
                # so rank-transport leases return immediately and the next forecast hour never stalls on this worker.
                build = snapshot = static = placed = None
            ticket["hashes"] = hashes
            ticket["began"] = began
            ticket["ready"].set()
        except BaseException as error:  # noqa: BLE001 - re-raised on the coordinator by submit()/close()
            # ALWAYS give the writer child a terminal disposition (cancel or refusal verdict) so shutdown never hangs!
            if frame is not None and not frame.verdict_sent:
                try:
                    if frame.declared is None:
                        frame.cancel(error)
                    else:
                        frame.finish(error)
                except BaseException:  # noqa: BLE001 - preserve the originating error
                    pass
            with self._lock:
                if self._error is None:
                    self._error = error
            ticket["build_error"] = error
            ticket["began"] = began
            ticket["ready"].set()
        finally:
            build = snapshot = static = placed = frame = ticket = None

    def _complete_loop(self):
        """Wait for pipelined frames' durable+digest completion in strict reservation order off the build workers."""
        while True:
            ticket = self._complete_queue.get()
            if ticket is None:
                return
            step = ticket["step"]
            path = ticket["path"]
            frame = ticket["frame"]
            future = ticket["future"]
            began = time.perf_counter()
            record = hashes = None
            try:
                ticket["ready"].wait()
                future = ticket["future"]
                if ticket["began"] is not None:
                    began = ticket["began"]
                if ticket.get("cancelled"):
                    if future is not None and ticket["build_error"] is not None:
                        self._set_future_exception(future, ticket["build_error"])
                    continue
                build_error = ticket["build_error"]
                if build_error is not None:
                    if future is not None:
                        self._set_future_exception(future, build_error)
                    continue
                hashes = ticket["hashes"]
                record = frame.future.result()
                seconds = time.perf_counter() - began
                record = dict(record)
                timings = record.get("pipeline") or {}
                record["handoff"] = {"mode": "frame-map", "buffer_bytes": timings.get("map_bytes"),
                                     "seconds": timings.get("map_copy_seconds", 0.0),
                                     "hash_wait_seconds": timings.get("hash_wait_seconds"),
                                     "writer_process": "long-lived"}
                with self._lock:
                    if self._ready is not None:
                        from datetime import datetime, timezone
                        line = {"step": int(step), "path": str(path), "seconds": round(seconds, 3),
                                "utc": datetime.now(timezone.utc).isoformat()}
                        for key in ("handover_to_durable_seconds", "durable_after_last_byte_seconds", "sha256_seconds"):
                            if timings.get(key) is not None:
                                line[key] = timings[key]
                        with self._ready.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(line) + "\n")
                    self._hashes[str(step)] = hashes
                    self._records[str(step)] = record
                    self.frames += 1
                self._set_future_result(future, record)
            except BaseException as error:  # noqa: BLE001 - re-raised on the coordinator by submit()/close()
                with self._lock:
                    if self._error is None:
                        self._error = error
                self._set_future_exception(future, error)
            finally:
                with self._lock:
                    self.write_seconds += time.perf_counter() - began
                ticket = frame = hashes = future = record = None

    _CHILD = (
        "import importlib, json, sys\n"
        "from pathlib import Path\n"
        "from woof.hex.history_spool import load_payload\n"
        "payload = load_payload(Path(sys.argv[1]))\n"
        "module = importlib.import_module(payload['module'])\n"
        "for name, value in payload['constants'].items():\n"
        "    setattr(module, name, value)\n"
        "from pathlib import Path\n"
        "from woof.hex import history_deflate, history_writer\n"
        "history_deflate.prepare()\n"
        "target = module.write_snapshot_netcdf\n"
        "args = (Path(payload['path']), payload['snapshot'], payload['static'])\n"
        "with history_deflate.frame(target, args) as stats:\n"
        "    record = history_writer.atomic_write(target, *args)\n"
        "record['deflate'] = stats\n"
        "open(sys.argv[2], 'w').write(json.dumps(record))\n"
    )

    def _write_in_child(self, step, path, snapshot, static, *, before_launch=None):
        from woof.hex.history_spool import dump_payload
        import subprocess
        import sys
        import tempfile
        spool = Path(os.environ.get("WOOF_HEX_HISTORY_SPOOL", "/dev/shm"))
        with tempfile.TemporaryDirectory(prefix=f"hex-history-{step}-", dir=spool) as work:
            frame, out = Path(work) / "frame.pkl", Path(work) / "record.json"
            began = time.perf_counter()
            transport = dump_payload({"module": self._module, "constants": self._constants, "path": str(path),
                                      "snapshot": snapshot, "static": static}, frame)
            transport["seconds"] = time.perf_counter() - began
            if before_launch is not None:
                checked = time.perf_counter()
                before_launch()
                transport["hash_wait_seconds"] = time.perf_counter() - checked
            done = subprocess.run([sys.executable, "-c", self._CHILD, str(frame), str(out)],
                                  capture_output=True, text=True)
            if done.returncode != 0:
                raise RuntimeError(f"history child failed rc={done.returncode}: {done.stderr[-4000:]}")
            record = json.loads(out.read_text())
            record["handoff"] = transport
            return record

    def close(self):
        should_join = False
        with self._admit_cond:
            if not self._closed:
                self._closed = True
                self._admit_cond.notify_all()
                while self._admitting > 0:
                    self._admit_cond.wait()
                for _ in self._threads:
                    self._queue.put(None)
                should_join = True
        if should_join:
            for thread in self._threads:
                thread.join()
            try:
                if self._pipeline is not None:
                    self._pipeline.close()
            except BaseException as error:
                with self._lock:
                    if self._error is None:
                        self._error = error
            finally:
                if self._complete_thread is not None:
                    self._complete_queue.put(None)
                    self._complete_thread.join()
        for mapping in (self._records, self._hashes, self._gates):
            if mapping is not None:
                ordered = sorted(mapping.items(), key=lambda item: int(item[0]))
                mapping.clear()
                mapping.update(ordered)
        if self._error is not None:
            raise RuntimeError(f"history writer failed: {self._error!r}") from self._error


class _AsyncBoundaryWriter:
    """Reconstruct, hash and record boundary fingerprints on one background thread.

    Breakage it prevents: each boundary fingerprint held every rank while the
    coordinator assembled the full restart state of all ranks and hashed it
    (8-card RTX PRO 6000 host smoke, 2026-10-10: 76 s between the f000 capture and the end of
    forecast.construct, and again after the last step).  The device-to-host
    collection (``collect_owned`` on every rank) stays on the step path, so
    the bytes fingerprinted are the committed state at that step; the
    reconstruction, hashing, JSONL append and reference comparison run here,
    one boundary at a time in step order, so the file and the comparisons
    are the ones the inline path writes.  ``close`` joins and re-raises the
    first failure (a partition-invariance refusal included).
    ``WOOF_HEX_ASYNC_BOUNDARY=0`` restores the inline path.
    """

    def __init__(self, process, *, max_pending: int = 1):
        import queue
        import threading
        if int(max_pending) < 1:
            raise ValueError("boundary writer max_pending must be positive")
        self._process = process
        self._queue = queue.Queue()
        self._cond = threading.Condition()
        self._max_pending = int(max_pending)
        self._in_flight = 0
        self._admitting = 0
        self._error = None
        self._closed = False
        self.seconds = 0.0
        self.wait_seconds = 0.0
        self._thread = threading.Thread(target=self._run, name="hex-boundary-writer", daemon=True)
        self._thread.start()

    def reserve(self):
        """Wait for the previous boundary to finish and drop its leases BEFORE collecting another boundary."""
        began = time.perf_counter()
        with self._cond:
            while True:
                if self._error is not None:
                    raise RuntimeError(f"boundary writer failed earlier: {self._error!r}") from self._error
                if self._closed:
                    raise RuntimeError("boundary writer is closed")
                if self._in_flight < self._max_pending:
                    self._in_flight += 1
                    self._admitting += 1
                    self.wait_seconds += time.perf_counter() - began
                    return True
                self._cond.wait()

    def _cancel_reservation(self):
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._admitting = max(0, self._admitting - 1)
            self._cond.notify_all()

    def capture(self, step, collect):
        """Reserve bounded capacity BEFORE calling ``collect()``, releasing the slot if collection fails."""
        self.reserve()
        try:
            collected = collect()
        except BaseException:
            self._cancel_reservation()
            raise
        self.submit(step, collected, _reserved=True)

    def submit(self, step, collected, *, _reserved: bool = False):
        if not _reserved:
            self.reserve()
        with self._cond:
            if self._error is not None:
                self._in_flight = max(0, self._in_flight - 1)
                self._admitting = max(0, self._admitting - 1)
                self._cond.notify_all()
                raise RuntimeError(f"boundary writer failed earlier: {self._error!r}") from self._error
            if self._closed:
                self._in_flight = max(0, self._in_flight - 1)
                self._admitting = max(0, self._admitting - 1)
                self._cond.notify_all()
                raise RuntimeError("boundary writer is closed")
            try:
                self._queue.put((step, collected))
            except BaseException:
                self._in_flight = max(0, self._in_flight - 1)
                self._admitting = max(0, self._admitting - 1)
                self._cond.notify_all()
                raise
            self._admitting = max(0, self._admitting - 1)
            self._cond.notify_all()

    def _run(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            began = time.perf_counter()
            try:
                if self._error is None:
                    self._process(*item)
            except BaseException as error:
                with self._cond:
                    if self._error is None:
                        self._error = error
            finally:
                self.seconds += time.perf_counter() - began
                # Release all rank-frame references BEFORE waking the next boundary admission or blocking on get().
                item = None
                with self._cond:
                    self._in_flight = max(0, self._in_flight - 1)
                    self._cond.notify_all()

    def close(self):
        should_join = False
        with self._cond:
            if not self._closed:
                self._closed = True
                self._cond.notify_all()
                # Wait for any admitted producer still inside collect() before enqueuing the sentinel.
                while self._admitting > 0:
                    self._cond.wait()
                self._queue.put(None)
                should_join = True
        if should_join:
            self._thread.join()
        if self._error is not None:
            raise RuntimeError(f"boundary writer failed: {self._error!r}") from self._error


class _StepLoopGarbage:
    """Keep CPython's cyclic collector off the rank threads during stepping.

    Breakage it prevents: the free-threaded collector stops every thread of
    the process for each pass, and its automatic passes fire on allocation
    counts from eight rank threads launching thousands of kernels per step.
    A pass in the middle of a step leaves all eight cards idle until it ends.
    The policy freezes everything built during setup (gc.freeze), disables
    automatic passes while the step loop runs, and runs one explicit pass on
    the coordinator between steps every WOOF_HEX_GC_EVERY steps (default
    30), when no rank is launching.  Reference-counted frees are unchanged;
    only cycles wait for the next explicit pass.  WOOF_HEX_GC=python keeps
    the interpreter's automatic collector.
    """

    def __init__(self):
        import gc
        self._gc = gc
        self.mode = os.environ.get("WOOF_HEX_GC", "freeze")
        if self.mode not in ("freeze", "python"):
            raise ValueError("WOOF_HEX_GC must be freeze or python")
        self.every = int(os.environ.get("WOOF_HEX_GC_EVERY", "30"))
        if self.every < 1:
            raise ValueError("WOOF_HEX_GC_EVERY must be a positive step count")
        self.passes, self.seconds, self.max_seconds, self.collected = 0, 0.0, 0.0, 0
        self._was_enabled = gc.isenabled()
        self._active = False

    def enter(self):
        if self.mode != "freeze":
            return
        began = time.perf_counter()
        self.collected += self._gc.collect()
        self._gc.freeze()
        self._gc.disable()
        self._active = True
        self.setup_seconds = time.perf_counter() - began

    def after_step(self, step):
        if not self._active or step % self.every:
            return
        began = time.perf_counter()
        self.collected += self._gc.collect()
        elapsed = time.perf_counter() - began
        self.passes += 1
        self.seconds += elapsed
        self.max_seconds = max(self.max_seconds, elapsed)

    def exit(self):
        if not self._active:
            return
        self._active = False
        self._gc.unfreeze()
        if self._was_enabled:
            self._gc.enable()

    def receipt(self):
        return {"mode": self.mode, "every_steps": self.every, "explicit_passes": self.passes,
                "explicit_seconds": self.seconds, "max_pass_seconds": self.max_seconds,
                "collected_objects": self.collected,
                "setup_freeze_seconds": getattr(self, "setup_seconds", None)}


def _exchange_before_scalar_boundary_adjust(regional, exchanger):
    """Make a rank's stage scalars owner truth on its halo before the boundary adjust.

    MPAS atm_srk3 exchanges the 'dynamics:scalars' halo group after each stage's
    transport and before atm_bdy_adjust_scalars; the relaxation filter reads the
    stage output on neighbour cells. Without this round a relaxation-zone cell on a
    partition seam reads its halo neighbours' unexchanged transport output (public
    conus12km: N2, N4 and N8 differed from N1 and from each other from step 1, in the
    moisture species at seam cells with bdyMaskCell 1-5). One card has no exchanger
    and is unchanged; the kernels and cuda_driver.py are unchanged.
    """
    original = regional.bdy_adjust_scalars
    if getattr(original, "_samehost_exchange_first", False):
        return

    def adjust(scalars, rk_step, interior_work=None):
        exchanger.round_transport(scalars, **({} if interior_work is None else {"interior_work": interior_work}))
        return original(scalars, rk_step)

    adjust._samehost_exchange_first = True
    regional.bdy_adjust_scalars = adjust


def suite_floor_words(entry, request, required):
    """The refusal's words when the suite's measured runs set this card's price
    (device_admission.arwen_shared_card_floor_bytes), else empty."""

    floor = int(entry.get("suite_floor") or 0)
    if not floor or floor + int(entry.get("stochastic_bytes") or 0) < int(required):
        return ""
    from woof.hex.device_admission import (ARWEN_SHARED_CARD_PEAKS, admission_suite, arwen_suite_runs_words,
                                          gfs_v17_step_one_copy_price_words)
    suite = getattr(request, "physics_suite", None)
    levels = int(entry["model"].levels)
    ranks = len(entry["owned_ranks"])
    shared = "; ".join(f"{peak.ranks} rank processes of {peak.cells:,} columns at {peak.levels} levels on one card "
                       f"held {peak.peak_mib:,.0f} MiB" + (" with the drag" if peak.ngw else "")
                       for peak in ARWEN_SHARED_CARD_PEAKS if peak.suite == suite)
    # gfs_v17 on woof before 3.0.18: each rank process's whole-mesh copy of the drag coordinate at step 1.
    local = entry.get("local_cells")
    copy = "" if not local else gfs_v17_step_one_copy_price_words(int(request.cells), levels, admission_suite(suite),
                                                                  getattr(request, "memory_margin", None),
                                                                  local_cells=local)[1]
    return (f"; {ranks} rank process(es) of one {suite} member on this card are never priced under the suite's "
            f"measured runs, {floor / 2**20:,.0f} MiB with the margin (device_admission.arwen_shared_card_floor_bytes; "
            f"{arwen_suite_runs_words(int(request.cells), levels, suite, step_one_copy=False)}"
            + (f"; {shared}" if shared and ranks > 1 else "") + (f"; {copy}" if copy else "") + ")"
            + (": give each rank its own card, " if ranks > 1 else ": use more cards, ")
            + "a larger card or one with more free memory, or a smaller --memory-margin")


def rank_shape(request, options):
    """(levels, species, floor) for the ArWen-route rank gate: the init's level count, the physics backend's scalar
    count, and a function pricing one rank from the rank ledger (``rank_ledger.arwen_rank_ledger``; None where no
    row covers the suite) at a limiter width (admit_request prices every card at the one width
    speed_words.choose_limiter_width picks for all ranks; None: today's schedule law).

    THE BREAKAGE IT PREVENTS (a rented 8-card machine, 26 Nov 2026): tempo_edmf at 15 km and 127 levels on 8 process ranks was
    admitted from the one-card whole-mesh row at 55 levels (29,767 MiB) and ran out of memory at step 2 with the
    default 7 species a limiter pass; with one a pass its ranks filled their 96 GB cards.  Nothing priced what a
    process rank of that suite holds, nor followed the init's levels or the suite's species."""

    levels = species = None
    try:
        from woof.hex.mesh_rows import _dimensions
        levels = int(_dimensions(Path(request.init))["nVertLevels"])
    except Exception:  # no readable init: the model's own levels
        levels = None
    try:
        from woof.hex.physics_backend_admission import resolve_backend
        species = len(resolve_backend(getattr(request, "physics_backend", "wsm6_column")).model_scalar_names()) or None
    except Exception:
        species = None
    suite = getattr(request, "physics_suite", None)

    def floor(layout, width=None):
        """The rank's ledger at ``width`` species a limiter pass (None: today's schedule law)."""
        from woof.hex.mpasphys.rank_ledger import arwen_rank_ledger, arwen_rows
        if levels is None or not any(suite in row["suites"] for row in arwen_rows()):
            return None
        from woof.hex.speed_words import schedule_species_per_pass
        count = species or next(int(row["species"]) for row in arwen_rows() if suite in row["suites"])
        cells, edges = int(layout.n_local_cells), int(getattr(layout, "n_local_edges", 3 * int(layout.n_local_cells)))
        return arwen_rank_ledger(cells, edges, levels, suite=suite, species=count,
                                 species_per_pass=schedule_species_per_pass(count, width))

    from woof.hex.mpasphys.rank_ledger import arwen_rows
    # The species the limiter splits (the backend's scalars, else the row's), for the width chooser.
    floor.species = species or next((int(row["species"]) for row in arwen_rows() if suite in row["suites"]), None)

    return levels, species, floor


def _lead_host_card_of_rank(options):
    """``{rank: card}`` for the ranks the lead host (host 0) runs when ``--hosts`` spans several hosts, else None.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.6, two 8-card boxes, 9 Dec 2026): a card ordinal is a different card on
    each host, but admission grouped ranks by ordinal over every host, so host 0's card 0 was priced with rank 0 and
    host 1's rank 8 as two co-tenants: gfs_v17 15 km L127 on 16 cards refused at 124,250 MiB against 97,249 although
    each card holds one rank (about 48 GB measured).  The lead prices only its own cards, with the ranks the run's
    plan (:func:`woof.hex.multihost.plan_ranks`, least cross-host halo, not rank order) puts on each; the MPAS route
    slices the same way (mpasphys.memory_admission._slice_multihost_admission).  A joined host admits nothing here.
    """
    from ..multihost import ENV_HOSTS, current, parse_hosts, plan_ranks

    session = current()
    specs = list(session.hosts) if session is not None else []
    if len(specs) <= 1:
        text = os.environ.get(ENV_HOSTS)
        specs = list(parse_hosts(text)) if text else []
    if len(specs) <= 1:
        return None
    tables = options.get("tables")
    if tables is not None and len(tables) == sum(len(spec.cards) for spec in specs):
        plan = plan_ranks(specs, tables)
        return {int(rank): int(plan.card_of_rank[rank]) for rank in plan.local_ranks(0)}
    return {rank: int(card) for rank, card in enumerate(specs[0].cards)}


def admit_request(request, registry, options, door):
    """Price each resident rank, summing ranks that share a physical card.

    Per-partition application of the existing footprint row is derived until
    multi-card high-water receipts replace it. Every card's free bytes and
    shape are read now, with one card margin after its rank-footprint sum.
    """
    from woof.hex.device_admission import card_profile_from_attributes, model_for_card, samehost_rank_model
    from woof.hex.forecast_door import stochastic_array_ledger
    from woof.hex.stochastic import StochasticConfig
    from woof.hex.cuda_backend.arch_admission import PROVEN_COMPUTE, admitted_architecture, below_floor_refusal
    if (_lead_host_card_of_rank(options) is not None
            and StochasticConfig.parse(getattr(request, "stochastic", None)).enabled):
        # The ranks add their sums over the links of one machine (woof.hex.stochastic.RankSums); ranks of a second
        # machine have none, and would each normalise the perturbations on their own part of the mesh.
        raise ValueError("SPPT and SKEB run on the cards of one machine; this member is split over several. Name the "
                         "cards of one machine, or give --no-sppt --no-skeb")
    for name in ("WOOF_HEX_NO_LOCAL_GPU", "GPUWM_NO_LOCAL_GPU"):
        if os.environ.get(name, "") not in ("", "0"):
            raise ValueError(f"{name} is set; same-host admission cannot open a local card")
    import cupy as cp
    from woof.hex.drivers.samehost_rank_group_v841 import executor_choice
    from woof.hex.samehost_admission import cuda_card_memory, split_fit_words, within_pool_limits
    executor, _ = executor_choice(options.get("rank_executor"), options["devices"])
    devices = sorted(set(options["devices"]))
    lead_cards = _lead_host_card_of_rank(options)
    hip = getattr(cp.cuda.runtime, "is_hip", False)
    count = cp.cuda.runtime.getDeviceCount() if hip else None
    memory = {} if hip else within_pool_limits(cuda_card_memory(cp, devices),
                                               options["devices"] if executor == "processes" else ())
    records, verdicts, cards = [], [], []
    levels, species, ledger_floor = rank_shape(request, options)
    run_margin = getattr(request, "memory_margin", None)
    for device in devices:
        if hip and device >= count:
            raise ValueError(f"device {device} is outside the visible {count} cards")
        properties = cp.cuda.runtime.getDeviceProperties(device)
        compute = (int(properties["major"]), int(properties["minor"]))
        if compute < PROVEN_COMPUTE and admitted_architecture(compute) is None:
            raise ValueError(f"device {device}: " + below_floor_refusal(compute, PROVEN_COMPUTE))
        raw_name = properties["name"]
        name = raw_name.decode("utf-8", "replace") if isinstance(raw_name, bytes) else str(raw_name)
        from woof.hip_runtime import device_attribute
        threads_per_sm = device_attribute(cp, "MaxThreadsPerMultiProcessor", device)
        card = card_profile_from_attributes(name, {"MultiProcessorCount": properties["multiProcessorCount"],
                     "MaxThreadsPerMultiProcessor": threads_per_sm})
        configuration = door.request_configuration(request)
        # The init's own level count (THE BREAKAGE IT PREVENTS: a 127-level run was priced as 55 levels).
        model = (request.model.with_card(card, configuration) if isinstance(request.model, door._SuppliedRow)
                 else model_for_card(card, configuration, levels=levels or 55))
        if request.model is None:
            model = samehost_rank_model(model, ranks=len(options["devices"]),
                                        process_ranks=executor == "processes")
        owned_ranks = ([rank for rank, target in enumerate(options["devices"]) if target == device]
                       if lead_cards is None else
                       sorted(rank for rank, card in lead_cards.items() if card == device))
        if not owned_ranks:
            continue   # an ordinal only another host uses: that host's card, not one of ours
        predicted = sum(int(round(model.predict_bytes(options["layouts"][rank].n_local_cells))) for rank in owned_ranks)
        stochastic_arrays = {}
        for rank in owned_ranks:
            for key, size in stochastic_array_ledger(
                    options["layouts"][rank].n_local_cells,
                    getattr(request, "stochastic", None)).items():
                stochastic_arrays[key] = stochastic_arrays.get(key, 0) + size
        stochastic_basis = stochastic_arrays.get("harmonic_basis", 0)
        # The coupled ocean on this card (the first rank's, or the one named for it): woof.hex.ocean_memory.
        from woof.hex.ocean_memory import on_card
        ocean = on_card(device, first=options["devices"][0])
        if ocean:
            stochastic_arrays["coupled_ocean"] = ocean
        stochastic_bytes = sum(stochastic_arrays.values())
        predicted += stochastic_bytes
        # The opt-in non-orographic drag's local-memory store, once per rank process on this card (0 when off).
        from woof.hex.arwen_ngw import admission_bytes as ngw_admission_bytes, shared_card_floor_bytes
        ngw_bytes = ngw_admission_bytes(getattr(request, "physics_resolution", None), int(model.levels), card,
                                        ranks=len(owned_ranks))
        predicted += ngw_bytes
        # Several rank processes of one member with the drag on one card: never under the member's measured whole
        # run alone on a card plus one store per further process (0 when off or for one rank).
        ngw_floor = shared_card_floor_bytes(getattr(request, "physics_resolution", None), int(model.levels),
                                            int(request.cells), card, ranks=len(owned_ranks))
        # The rank processes of one member of a suite with measured runs on this card (drag off and on): never under
        # the one-card curve at their local columns plus what each further process was measured to add
        # (device_admission.arwen_shared_card_floor_bytes; None for a suite with no runs).
        from woof.hex.device_admission import admission_suite, arwen_shared_card_floor_bytes
        # A suite whose state a switch changes is priced from the runs under it (gfs_v17 with
        # WOOF_GFS_V17_FP32_POOL=1: device_admission.SUITE_STATE_SWITCHES).
        # gfs_v17 on woof before 3.0.18: every rank process copies the whole mesh's drag coordinate at step 1
        # (mesh_cells; device_admission.gfs_v17_step_one_copy_bytes).
        suite_floor = arwen_shared_card_floor_bytes(
            [options["layouts"][rank].n_local_cells for rank in owned_ranks], int(model.levels),
            admission_suite(getattr(request, "physics_suite", None)), run_margin,
            ngw_store_bytes=ngw_admission_bytes(getattr(request, "physics_resolution", None), int(model.levels),
                                                card), mesh_cells=int(request.cells)) or 0
        margin = model.margin_bytes() if request.headroom_bytes is None else int(request.headroom_bytes)
        if hip:
            with cp.cuda.Device(device):
                memory[device] = tuple(map(int, cp.cuda.runtime.memGetInfo()))
        free, total = memory[device]

        def priced(width, owned_ranks=owned_ranks, predicted=predicted, margin=margin,
                   stochastic_bytes=stochastic_bytes, ngw_bytes=ngw_bytes, ngw_floor=ngw_floor,
                   suite_floor=suite_floor):
            """(required, predicted, ledgers, ledger_need) for this card with the limiter at ``width``."""
            required = max(predicted + margin, ngw_floor, suite_floor + stochastic_bytes)
            ledgers = [ledger_floor(options["layouts"][rank], width) for rank in owned_ranks]
            ledgers = [ledger for ledger in ledgers if ledger is not None]
            ledger_need = None
            if ledgers and len(owned_ranks) == 1:
                # A rank alone on its card is never priced under what the rank ledger says such ranks hold, plus
                # the door's margin (rank_ledger.margin_fraction: the one-card door's 10 %, or --memory-margin).
                from ..mpasphys.rank_ledger import with_margin
                ledger_need = ledgers[0]["required_bytes"] + stochastic_bytes + ngw_bytes
                floor = with_margin(ledger_need, run_margin)
                if floor > required:
                    required = floor
            return required, required - margin, ledgers, ledger_need

        # A card whose price follows the width: one rank alone on it, priced by the rank ledger.
        layout = options["layouts"][owned_ranks[0]]
        follows = len(owned_ranks) == 1 and ledger_floor(layout, 1) is not None
        workspace = None
        if follows:
            from ..mpasphys.rank_ledger import limiter_scratch_bytes
            workspace = limiter_scratch_bytes(levels, int(layout.n_local_cells),
                                              int(getattr(layout, "n_local_edges", 3 * int(layout.n_local_cells))), 1)
        cards.append(dict(device=device, free_bytes=free, total=total, card=card, compute=compute, model=model,
                          owned_ranks=owned_ranks, margin=margin, stochastic_basis=stochastic_basis,
                          local_cells=[int(options["layouts"][rank].n_local_cells) for rank in owned_ranks],
                          stochastic_bytes=stochastic_bytes, stochastic_arrays=stochastic_arrays, priced=priced,
                          workspace_bytes=workspace, ngw_bytes=ngw_bytes, ngw_floor=ngw_floor,
                          suite_floor=suite_floor,
                          price=(lambda width, priced=priced: priced(width)[0]) if follows else (lambda width: None)))
    # The limiter's species a pass, once for every rank, before the run: the widest up to today's 7 at which every
    # card's price fits (speed_words.choose_limiter_width).  The ranks' round-E schedule is built from it
    # (execute_samehost), so every rank agrees, and every card here is priced at it.
    from ..speed_words import choose_limiter_width
    limiter = (choose_limiter_width(cards, species=getattr(ledger_floor, "species", species), run_margin=run_margin)
               if len(options["devices"]) > 1 else None)
    width = None if limiter is None else limiter["handed"]
    if limiter is not None:
        import sys
        print(json.dumps({"limiter_width": {key: value for key, value in limiter.items() if key != "cards"}}),
              file=sys.stderr, flush=True)
    prices = {entry["device"]: entry["priced"](width) for entry in cards}
    floors = {device: price[0] for device, price in prices.items()}
    for entry in cards:
        device, free, total, model, margin = (entry["device"], entry["free_bytes"], entry["total"], entry["model"],
                                              entry["margin"])
        owned_ranks = entry["owned_ranks"]
        required, predicted, ledgers, ledger_need = prices[device]
        records.append({"device": device, "ranks": owned_ranks, "card": entry["card"].as_dict(),
                        "compute_capability": list(entry["compute"]),
                        "predicted_peak_bytes": predicted, "required_free_bytes": required,
                        "stochastic_basis_bytes": entry["stochastic_basis"],
                        "stochastic_array_bytes": entry["stochastic_bytes"],
                        "stochastic_arrays": entry["stochastic_arrays"],
                        "measured_free_bytes": free, "measured_total_bytes": total,
                        "free_memory_source": "HIP runtime" if hip else "NVML before CUDA context",
                        "model": model.as_dict(), "levels": levels, "species": species,
                        "rank_ledger": ledgers[0] if ledgers else None,
                        "limiter": limiter,
                        **({"ngw_local_store_bytes": entry["ngw_bytes"],
                            "ngw_shared_card_floor_bytes": entry["ngw_floor"]} if entry["ngw_bytes"] else {}),
                        **({"suite_runs_floor_bytes": entry["suite_floor"]} if entry["suite_floor"] else {}),
                        "derivation": "sum of resident local-rank predictions plus one card margin; not a measured N-rank fit"})
        if free < required:
            from woof.hex.device_admission import (admission_suite, arwen_card_fit_words,
                                                  arwen_shared_card_switch_words)
            local = [options["layouts"][rank].n_local_cells for rank in owned_ranks]
            by_suite_runs = bool(entry["suite_floor"]) and required == entry["suite_floor"] + entry["stochastic_bytes"]
            raise ValueError(
                f"device memory admission refused {request.cells:,} mesh cells on device {device} "
                f"({entry['card'].name}): "
                f"ranks {owned_ranks} ({', '.join(f'{n:,}' for n in local)} local columns) need "
                f"{required} free bytes ({required / 2**20:,.0f} MiB), measured {free} "
                f"({free / 2**20:,.0f} MiB), short by {required - free} bytes "
                f"({(required - free) / 2**20:,.0f} MiB); one rank on this card admits at most "
                f"{model.max_cells(free, margin):,} local columns on the footprint row; "
                f"{split_fit_words(devices, floors, memory)}. This gate "
                "prevents out of memory while constructing or integrating the resident local ranks; "
                f"priced row: {model.provenance}" + limiter_words(limiter)
                + (arwen_card_fit_words(int(model.levels), admission_suite(getattr(request, "physics_suite", None)))
                   if by_suite_runs else "")
                # A suite with a state switch (gfs_v17's binary32 physics state): the word and its price here.
                + (arwen_shared_card_switch_words(local, int(model.levels), getattr(request, "physics_suite", None),
                                                  run_margin, mesh_cells=int(request.cells)) if by_suite_runs else "")
                + arwen_override_words(ledger_need, free, request)
                + (f"; the price includes the non-orographic drag's local-memory store, "
                   f"{entry['ngw_bytes'] / 2**20:,.0f} MiB for {len(owned_ranks)} rank process(es) on this card "
                   "(woof.hex.arwen_ngw.admission_bytes)"
                   + (f", and such ranks together are never priced under the member's measured run alone on a card "
                      f"plus one store per further process, {entry['ngw_floor'] / 2**20:,.0f} MiB "
                      "(woof.hex.arwen_ngw.shared_card_floor_bytes)" if entry["ngw_floor"] else "")
                   + (": give each rank its own card" if len(owned_ranks) > 1 else "")
                   if entry["ngw_bytes"] else "")
                + suite_floor_words(entry, request, required)
            )
        verdicts.append(door.AdmissionVerdict(free >= required, request.mesh, request.cells, predicted, margin,
            required, free, total, max(0, required - free), 0, (),
            "resident-rank sum on device " + str(device) + "; " + model.provenance, model,
            entry["stochastic_basis"], entry["stochastic_bytes"], entry["stochastic_arrays"]))
    options["memory_floor_by_device"] = floors
    # Every record carries the limiter receipt; the run reads the width from them (limiter_width_of).  Not a key of
    # its own: these options are passed whole to installed(), whose keywords are fixed.
    options["admission_records"] = records
    if len(options["devices"]) == 1 and records:
        # One rank holding the whole mesh is priced as the member alone, with the compact physics scratch.
        from woof.hex import physics_scratch
        from woof.hex.device_admission import admission_suite
        words = physics_scratch.settle(int(request.cells), int(levels or 55),
                                       admission_suite(getattr(request, "physics_suite", None)),
                                       required_bytes=records[0]["required_free_bytes"],
                                       free_bytes=records[0]["measured_free_bytes"])
        if words:
            physics_scratch.say(words)
    return max(verdicts, key=lambda verdict: verdict.required_bytes - verdict.free_bytes)


def limiter_words(limiter) -> str:
    """The limiter width a refusal was priced at ('' when the run is on one card)."""
    if not limiter:
        return ""
    return f"; priced at {limiter['species_per_pass']} species a limiter pass ({limiter['why']})"


def limiter_width_of(admission_records):
    """The limiter width the door handed the ranks (speed_words.choose_limiter_width), or None (today's law)."""
    from ..speed_words import handed_width
    for record in admission_records or ():
        if isinstance(record, dict) and record.get("limiter") is not None:
            return handed_width(record)
    return None



def arwen_override_words(ledger_need, free, request) -> str:
    """For a rank the WOOF-ArWen rank ledger priced: the explicit override that would admit it, and its risk ('' if none)."""
    from ..mpasphys.rank_ledger import margin_fraction, override_fraction
    if ledger_need is None or getattr(request, "memory_margin", None) is not None:
        return ""
    fraction = override_fraction(ledger_need, free)
    if fraction is None:
        return ("; fewer levels, or more cards than this host has (two hosts, once that route exists), would "
                "admit it")
    return (f"; the rank ledger prices the rank at {ledger_need:,} bytes and the door keeps "
            f"{margin_fraction(None):.0%} over it. The explicit override --memory-margin {fraction:g} (or less) "
            "admits it: the rank would fill its card and can die on its first extra product pass, history frame or "
            "physics step. Fewer levels, or more cards (two hosts, once that route exists), give it room")

@contextmanager
def installed(forecast, *, devices, layouts_path, part_path, transport="auto", reference=None, fingerprint_every=1,
              layouts=None, memory_floor_by_device=None, admission_records=None, card_selection=None,
              rank_executor=None, door_replay=None, tables=None):
    """Select rank orchestration for this invocation, restoring the door after.

    ``tables`` is the frozen halo tables :func:`request_options` hands with its layouts. THE BREAKAGE THIS PREVENTS:
    67f2ca020 added it to the options the forecast door passes here as keywords, and every --samehost-devices run
    stopped before its first step with "installed() got an unexpected keyword argument 'tables'" (rel/0.7.0-candidate
    c9aa96c2e, the RTX 5090 host, 26 Nov). execute_samehost reads the same tables from _layouts_and_tables' cache, so they are
    accepted and not built twice."""
    previous = forecast.execute_forecast
    def execute(**kwargs):
        # The driver always forwards the full-step option (None when off).
        options = kwargs.pop("fullstep_lts_options", None)
        kwargs["fingerprint_every"] = fingerprint_every

        def native(**native_kwargs):
            native_kwargs.pop("fullstep_lts_options", None)
            native_kwargs["fingerprint_every"] = fingerprint_every
            return execute_samehost(forecast, devices=devices, layouts_path=layouts_path,
                                    part_path=part_path, transport_policy=transport,
                                    reference=reference, memory_floor_by_device=memory_floor_by_device,
                                    admission_records=admission_records, card_selection=card_selection,
                                    rank_executor=rank_executor, door_replay=door_replay,
                                    **native_kwargs)

        if options is not None:
            # Active full-step LTS across these cards: every rate class cut
            # into blocks (woof.hex.drivers.fullstep_lts_forecast_v841).  A mesh
            # that classes entirely at rate one runs these same-host ranks,
            # unchanged, so on a uniform mesh "on" is "off".  The shadow has
            # no partitioned form (its donor census would count halo
            # duplicates), so it keeps its refusal.
            if options.get("fullstep_lts_mode") != "active":
                raise ValueError(
                    "the full-step shadow runs on one device: the partitioned shadow has no "
                    "owner-only donor reduction (halo duplicates would corrupt the rate census)")
            if int(options.get("fullstep_lts_max_rate", 8)) != 1:
                from woof.hex.drivers import fullstep_lts_forecast_v841 as fullstep_forecast

                # THE BREAKAGE THIS PREVENTS: the driver forwards tc_climate (None when off) on every run, and
                # the class executor takes no such keyword, so every local time stepping run on two or more
                # cards stopped before its first step with "execute_fullstep_lts() got an unexpected keyword
                # argument 'tc_climate'" (48 to 3 km mesh, two cards, 21 Dec 2026).  The one-card route refuses
                # an enabled recipe by the same words.
                if kwargs.pop("tc_climate", None) is not None:
                    raise ValueError("TC diagnostics are not wired to the active class executor")
                join = getattr(forecast, "join_prepared_fingerprint", None)
                if join is not None and "host" in kwargs:
                    join(kwargs["host"])

                return fullstep_forecast.execute_fullstep_lts(
                    forecast, native_execute=native, policy=dict(options), devices=tuple(devices),
                    memory_floor_by_device=memory_floor_by_device, **kwargs)
        return native(**kwargs)
    forecast.execute_forecast = execute
    # The prepared-input fingerprint (validation only: a same-host receipt
    # does not record it) keeps running while the ranks are built, and is
    # joined before the first step (_execute_samehost).  Breakage the early
    # join caused: 20.8 s of host preparation spent waiting on it with every
    # card idle (20 km, rented box, 2026-10-13).
    previous_defer = getattr(forecast, "DEFER_PREPARED_FINGERPRINT", False)
    forecast.DEFER_PREPARED_FINGERPRINT = True
    try:
        yield
    finally:
        forecast.execute_forecast = previous
        forecast.DEFER_PREPARED_FINGERPRINT = previous_defer


def _capture_rank(proof, host, stack, step, label, *, deferred=False):
    import cupy as cp
    from woof.hex.snapshot_transfer import SnapshotTransfer, PendingSnapshot

    if not deferred:
        return _capture_rank_arrays(proof, host, stack, step, label, proof._host_array, resident=False)
    with SnapshotTransfer(cp) as transfer:
        arrays = _capture_rank_arrays(proof, host, stack, step, label, transfer.download, resident=True)
        transfer.seal()
    # SameHostRanks.call retains its existing final stream fence. Batching
    # avoids per-field blocking copies; this does not remove that rank fence.
    return PendingSnapshot(transfer, lambda: arrays)


def _expected_noahmp_census(proof, backend, used):
    """The columns Noah-MP should have been handed, for a payload that does not say itself.

    The backend's own layout count, which follows carried and evolving ice: a suite backend's snapshot does not carry
    it, and the constructor's count is the new mesh's cold ice, not the ice a move carried. THE BREAKAGE THIS FIXES: a
    Thompson member of a storm roster stopped at its first frame after a move, "history NoahMP execution census differs
    from its local constructor" (two recorded runs).
    """
    routing = getattr(backend, "noahmp_routing_census", None)
    if routing is not None:
        return routing()
    census = {"land": used["sflx_land_columns"], "water": used["open_water_columns"],
              "sea_ice": used["sea_ice_columns"], "glacier": used["glacier_columns"]}
    if census["glacier"]:
        census["glacier_path"] = proof.ARWEN_GLACIER_CUDA_PROVENANCE
    return census


def _capture_rank_arrays(proof, host, stack, step, label, download, *, resident):
    import cupy as cp
    from woof.hex.cuda_physics_prep_v841 import prepare_mpas_to_phys_cuda_v841

    driver, backend = stack["driver"], stack["backend"]
    from woof.hex.dt_admission import clock_at_step
    if not clock_at_step(driver.atmosphere.state.time_seconds, step, host["config"].config_dt):
        raise RuntimeError("history capture is not at the shared clock")
    # The backend validates its own local constructor census. The sealed
    # proof's whole-mesh census is not a rank's column count.
    if proof._phase_from_receipt(backend) not in ("complete", "boundary", "restored"):
        raise RuntimeError("history requires a committed backend boundary")
    diagnostic_snapshot = (getattr(backend, "history_diagnostic_snapshot", backend.diagnostic_snapshot)
                           if resident else backend.diagnostic_snapshot)
    diagnostic = proof.backend_diagnostic_mapping(diagnostic_snapshot())
    service = getattr(backend, "_surface_updates", None)
    classification = (dict(stack["constructor"].expected_surface_classification())
                      if service is None else dict(service.classification))
    used = classification if service is None else service.physics_classification or classification
    # The Noah-MP execution census is Noah-MP's: a rank whose land surface is
    # another scheme (a column-suite or generic-seam selection) publishes its
    # own census, or none, and has no Noah-MP classes to compare.  A suite
    # backend carries the census as last_land_surface_census (it renames the
    # frozen backend's last_noahmp_census in its receipts).
    selection = getattr(stack["constructor"], "selection", None)
    noahmp = selection is None or selection.get("land_surface_scheme") == "noahmp"
    census = _expected_noahmp_census(proof, backend, used) if noahmp else None
    for payload in (backend.step_receipt(), diagnostic["metadata"], diagnostic["receipt"]):
        if dict(payload["surface_classification"]) != classification:
            raise RuntimeError("history backend census differs from its local constructor")
        expected_census = payload.get("noahmp_routing_census", census) if step else None
        executed = payload.get("last_noahmp_census")
        if executed is None:
            executed = payload.get("last_land_surface_census")
        _gfs_group_census = isinstance(executed, dict) and "gfs_physics_group" in executed
        if noahmp and not _gfs_group_census and executed != expected_census:
            raise RuntimeError(
                "history NoahMP execution census differs from its local constructor: "
                f"executed {executed}, constructor {expected_census}")
    prepared = prepare_mpas_to_phys_cuda_v841(driver.atmosphere,
        scalar_names=host["scalar_names"], geometry=stack["prep_geometry"], kernel_cache=driver.cache,
        post_rk_wsm6=False)
    state, saved = driver.atmosphere.state, driver.atmosphere.saved
    arrays = {name: download(state.scalars[index], cp) for index, name in enumerate(host["scalar_names"])}
    arrays.update({name: download(array, cp) for name, array in (
        ("u_zonal", prepared.u_p), ("v_meridional", prepared.v_p), ("normal_u", saved.normal_velocity),
        ("rho", prepared.rho_dry), ("theta", prepared.th_p), ("pressure", prepared.pres_p),
        ("surface_pressure", prepared.psfc_p), ("w", saved.vertical_velocity))})
    # The snapshot taken above, at this same committed boundary: nothing in
    # between touches the physics seam (the census checks read it, the prep
    # reads the dycore atmosphere), and a second diagnostic_snapshot exported
    # the whole physics state to the host again for every rank and frame.
    diagnostics, _ = proof._flatten_backend_diagnostics(diagnostic, cp, download)
    arrays.update(diagnostics)
    refl = backend.take_history_refl10cm()
    if refl is None and step == 0 and hasattr(backend, "initial_refl10cm"):
        # Hour 0: the scheme's own reflectivity of the initial hydrometeors
        # (declared divergence from native MPAS-A's allocated zero; see
        # PersistentTwoPhaseCudaPhysicsBackendV841.initial_refl10cm).
        refl, _ = backend.initial_refl10cm(atmosphere=driver.atmosphere, scalar_names=host["scalar_names"])
    if refl is None:
        # A selection with no microphysics forms no reflectivity, and a scheme
        # whose reflectivity the engine cannot separate from its step has none
        # before its first call; such a frame carries the allocated default.
        if step and getattr(backend, "computes_reflectivity", lambda: True)():
            raise RuntimeError("history step committed no reflectivity")
        refl = cp.zeros_like(state.rho)
    arrays["refl10cm"] = download(refl, cp)
    # This partition's running-max updraft helicity (woof.hex.uh_layers.attach_rank), on the host already; the
    # executors scatter its owned words to global cells with every other cell field.
    from woof.hex.uh_layers import rank_history_arrays
    arrays.update(rank_history_arrays(stack))
    # Sea-level pressure, 500 hPa height, CAPE and CIN (woof.hex.column_fields), of this partition's own columns.
    from woof.hex.column_fields import rank_fields
    arrays.update(rank_fields(driver, host["scalar_names"]))
    # A frame after the start of a run without a surface or boundary layer leaves out their fields, which hold the
    # engine's allocated zeros, and the parcels that would start from them, as one card does
    # (woof.hex.physics_suites.fields_left_out). THE BREAKAGE THIS PREVENTS (21 Dec 2026): a held_suarez run on several
    # cards wrote a 2 m temperature of 0 K and a calm 10 m wind after the start where the same run on one card wrote none.
    from woof.hex.physics_suites import fields_left_out
    left_out = fields_left_out(host.get("physics"), step)
    # The maps' surface, mixed-layer and most-unstable CAPE and cap (woof.hex.parcel_fields), of the same columns.
    if "t2" not in left_out:
        from woof.hex import parcel_fields
        leaves, _ = proof._flatten_backend_diagnostics(diagnostic, cp, lambda value, _: value)
        arrays.update(parcel_fields.rank_fields(cp, driver, host["scalar_names"], prepared, leaves))
    # Its strongest 10 m wind since the last whole-hour frame (woof.hex.wind_max).
    from woof.hex import wind_max
    arrays.update(wind_max.rank_history_arrays(stack, lead_seconds=float(state.time_seconds)))
    for name in left_out:
        arrays.pop(name, None)
    regional = getattr(driver, "regional_v841", None)
    if regional is not None:
        arrays = {name: value if name == "normal_u" else regional.history_slice(value)
                  for name, value in arrays.items()}
    # --history-field on this route (store_history.ARWEN_HISTORY_FIELDS): each asked-for field is in this rank's frame.
    from woof.hex.store_history import require_requested
    require_requested(arrays, f"the {label} history frame")
    return arrays


def execute_samehost(forecast, **kwargs):
    host = kwargs["host"]
    # The ordinary driver forwards this option even when diagnostics are off.
    # Partitioned ranks have no global TC tracker/history session; keep the
    # door's refusal here too rather than silently dropping an enabled recipe.
    if kwargs.pop("tc_climate", None) is not None:
        raise ValueError("--tc-climate is not wired to the partitioned same-host executor")
    if kwargs.get("balance_series"):
        # THE BREAKAGE THIS PREVENTS: the balance series is sampled by the one-card executors; the ranks
        # have no sampler, so the flag would be accepted and nothing written.
        raise ValueError("the balance series is sampled on one card; the same-host ranks have no balance-series "
                         "sampler.  Run it on one card (--samehost-devices with one ordinal, or none)")
    # Retired: the IAU refusal that stood here.  The ranks' step now carries the held-tendency hook
    # (each rank admits the increment on its own local cells and edges, halos included, through
    # woof.hex.iau_native.build_iau_forcing), so IAU runs on the same-host ranks and on the automatic
    # multi-card selection.  The balance-series keyword is still popped: the rank executor takes none.
    kwargs.pop("balance_series", None)
    # The backend row is judged once, below, by the batch its row binds
    # (the frozen batch and the column-suite module's seams); this first
    # check holds only what the ranks' schedule cannot carry.
    if (kwargs.get("park_physics_tier") or kwargs.get("local_timestep_classing_path") is not None
            or getattr(host["config"], "config_local_timestep", False)):
        raise ValueError("same-host execution uses resident physics on the native step schedule: "
                         "a parked physics tier or local time stepping would step ranks on different clocks")
    if kwargs.get("grid_path") is None:
        raise ValueError("same-host layouts need the grid path for their mesh hash")
    # Legacy radiation caches contain mutable workspaces and device tables.
    # Their normal single-stream scope cannot be shared by resident ranks.
    from woof.hex.drivers.samehost_physics_scope_v841 import scoped_physics_resources
    with scoped_physics_resources() as physics_scope:
        result = _execute_samehost(forecast, physics_scope=physics_scope, **kwargs)
    result["physics_resource_scope"] = physics_scope.receipt()
    (Path(kwargs["output_root"]) / "samehost-receipt.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n")
    return result


def domain_ocean_ice(values) -> bool:
    """The test woof.ocean.seaice.initialize makes, on the whole mesh's inputs (a lake's ice stays the lake's)."""
    import numpy as np

    xice = np.asarray(values["xice"])
    lake = values.get("lakemask")
    return bool(np.any((xice > 0) & (np.asarray(lake) < .5 if lake is not None else True)))


def _execute_samehost(forecast, *, physics_scope, devices, layouts_path, part_path, transport_policy, reference,
                     memory_floor_by_device=None, admission_records=None, card_selection=None,
                     host, schedule, cache_root, output_root, arwen_checkout,
                     source_receipt, authority_receipt, fingerprint_every,
                     stop_on_refusal=False, grid_path=None, park_physics_tier=False, required_free_bytes=None,
                     local_timestep_classing_path=None, cycling=None, iau=None,
                     on_history_ready=None, history_product_session=None,
                     history_product_max_pending=2, required_product_ids=(), rank_executor=None, door_replay=None):
    source_host = host
    if on_history_ready is not None and history_product_session is not None:
        raise ValueError("supply one history callback or one product session factory")
    if history_product_max_pending < 1:
        raise ValueError("history_product_max_pending must be positive")
    if required_product_ids and on_history_ready is None and history_product_session is None:
        raise ValueError("required products need a history consumer")
    from woof.hex.file_digest import sha256_file
    from woof.hex.partition_samehost_transport_v841 import SameHostTransport
    from woof.hex.partition_executor_v841 import expected_round_sequence
    from woof.hex.partition_samehost_compile_v841 import compare_samehost_compile_manifests
    from woof.hex.drivers.samehost_identity_v841 import reconstruct_boundary, assemble_owned_arrays
    from woof.hex.drivers.samehost_checks_v841 import read_boundary_jsonl
    from woof.hex.iau_native import IAU_WINDOW_KEY, window_record

    wall_categories = defaultdict(float)
    @contextmanager
    def measure_wall(category):
        began = time.perf_counter()
        try:
            yield
        finally:
            wall_categories[category] += time.perf_counter() - began
    proof = forecast.proof
    # Rank checkpoints persist local columns, halos, saved diagnostics,
    # backend accumulators and pending tendencies. A DA-cycling restart
    # (--da-analysis) replaces the dycore state and saved diagnostics of every
    # local column by the recoupled analysis and resumes the rest from the
    # checkpoint (samehost_restart_v841.scatter_analysis); the background is not
    # assembled from the ranks (refuse_rank_da_cycling names the breakage; the
    # forecast door gives the same line before the run takes a card).
    if cycling is not None:
        refuse_rank_da_cycling(jedi_background=bool(cycling.get("jedi_background")))
    # Resident frozen physics means the frozen engine batch, not the WSM6
    # row: a row binding woof.core.mpas_column_batch (thompson_aero_column)
    # is the same resident seam with another species row, and this driver
    # already sizes everything from host["scalar_names"] and builds each
    # rank's backend through the row's own builder.  Any other batch (the
    # column suite, a provider's sibling batch) is still refused.
    from woof.hex.physics_backend_admission import resolve_backend as _resolve_backend
    _row = _resolve_backend(str(host.get("physics_backend", "wsm6_column")))
    # 2026-10-11: the column-suite module's seams (the slot-named suite and
    # the generic entry that runs any selection of WOOF's registry) are the
    # same resident two-phase seam built per rank by the row's own builder,
    # so they are admitted beside the frozen batch.  A provider's sibling
    # batch is still refused: nothing here knows how to build it per rank.
    _resident = ("woof.core.mpas_column_batch", "woof.core.mpas_column_suite")
    if park_physics_tier or local_timestep_classing_path is not None or getattr(host["config"], "config_local_timestep", False):
        raise ValueError("same-host execution uses resident physics on the native step schedule: "
                         "a parked physics tier or local time stepping would step ranks on different clocks")
    if _row.batch_module not in _resident:
        raise ValueError(
            f"same-host execution builds each rank's physics from a resident column seam {_resident}; "
            f"backend row {_row.name} binds {_row.batch_module}, which no rank builder constructs")
    if grid_path is None:
        raise ValueError("same-host layouts need the grid path for their mesh hash")
    layouts, tables = _layouts_and_tables(layouts_path, mesh_sha256=sha256_file(grid_path),
                                          part_sha256=sha256_file(part_path))
    if len(layouts) != len(devices):
        raise ValueError(f"{len(layouts)} partitions need {len(layouts)} device assignments, got {len(devices)}")
    from woof.hex.drivers import samehost_restart_v841 as restart
    restart_detail = restart.identity_detail(host=host)   # names a differing field when a resume is refused
    restart_identity = restart.identity(host=host, grid_sha256=sha256_file(grid_path),
        layouts_sha256=sha256_file(layouts_path), part_sha256=sha256_file(part_path))
    checkpoint = None
    start_step = 0
    da_receipt = None
    if cycling is not None and cycling.get("restart_from") is not None:
        import pickle
        with Path(cycling["restart_from"]).open("rb") as stream:
            checkpoint = pickle.load(stream)
        from woof.hex import restart_resplit, restart_step
        checkpoint = restart_step.retimed(checkpoint, dt=float(host["config"].config_dt), expected=restart_identity,
                                          detail=restart_detail)                        # another time step wrote it
        checkpoint = restart_resplit.for_ranks(checkpoint, layouts, restart_identity)   # another count wrote it
        start_step = restart.validate(checkpoint, expected=restart_identity, detail=restart_detail,
                                      earlier=restart.identity(host=host, grid_sha256=sha256_file(grid_path),
                                          layouts_sha256=sha256_file(layouts_path), part_sha256=sha256_file(part_path),
                                          with_paths=True),
                                      schedule=schedule,
                                      rank_count=len(devices))
        if cycling.get("da_analysis") is not None:
            # The one-card DA-cycling restart (run_cuda_v841_forecast) on the whole mesh, then cut to every rank.
            from woof.hex import jedi_contract
            prepared = host["prepared"]
            clock = float(checkpoint["ranks"][0]["state"]["time_seconds"])
            analysis_state, analysis_saved, da_receipt = jedi_contract.recouple_da_cycling(
                Path(cycling["da_analysis"]),
                init_path=Path(cycling["init_path"]),
                mesh=prepared.mesh,
                vertical=prepared.vertical,
                terrain_metrics=prepared.terrain_metrics,
                expected_reference=prepared.reference,
                expected_valid_time=str(checkpoint["valid_time"]),
                scalar_names=host["scalar_names"],
                n_cells=int(prepared.mesh.dimensions["nCells"]),
                n_edges=int(prepared.mesh.dimensions["nEdges"]),
                n_levels=int(checkpoint["ranks"][0]["state"]["rho"].shape[0]),
                allow_regional_sentinels=host.get("regional") is not None,
                time_seconds=clock,
                work_dir=Path(output_root),
            )
            vapour = [entry["state"]["scalars"][list(host["scalar_names"]).index("qv"), 0].copy()
                      for entry in checkpoint["ranks"]]                 # the forecast's own, for RUC's skin
            restart.scatter_analysis(checkpoint, layouts, analysis_state, analysis_saved)
            del analysis_state, analysis_saved
            from woof.hex.cycle.analysed_ground import lay_backend_ground
            da_receipt["ground"] = lay_backend_ground(
                [(entry["backend_state"], layout.cell_l2g) for entry, layout in zip(checkpoint["ranks"], layouts)],
                cycling["da_analysis"], checkpoint["valid_time"], vapour)
            print(json.dumps({"samehost_da_cycling": {"analysis": str(cycling["da_analysis"]),
                                                      "ranks": len(layouts),
                                                      "valid_time": checkpoint["valid_time"]}}), flush=True)
        from woof.hex.iau_native import resolve_restart_window

        iau = resolve_restart_window(iau, carried=checkpoint.get(IAU_WINDOW_KEY),
                                     restart_seconds=float(start_step) * float(host["config"].config_dt))
        if host.get("regional") is not None:
            from datetime import datetime
            host = dict(host, regional=dict(host["regional"]))
            host["regional"]["start_time"] = datetime.strptime(checkpoint["valid_time"], "%Y-%m-%d_%H:%M:%S")
    from woof.hex.cuda_arwen_physics_v841 import pin_arwen_physics_v841
    arwen_pin = dict(forecast._pin_for_run(host, arwen_checkout, pin_arwen_physics_v841))
    import cupy as cp

    # Declare the alignment used by the existing local slicer before it runs.
    mesh = host["prepared"].mesh
    declarations = dict(getattr(mesh, "variable_dimensions", {}) or {})
    for name in ("defc_a", "defc_b"):
        if name in mesh.arrays:
            declarations.setdefault(name, ("nCells", "maxEdges"))
    mesh.variable_dimensions = declarations
    memory = []
    # One compute stream per rank, built before the ranks and kept for the
    # whole run: construction, the step-0 snapshots and every step use it, so
    # each rank's arrays live in one CuPy pool arena (a freed block returns
    # to the arena of the stream that allocated it). Breakage it prevents:
    # ranks built on the default stream (or the setup group's own streams)
    # left every construction-time block freed later in an arena the
    # stepping streams never reuse, 1.5 GB of free blocks held beside one
    # 120 km rank (x1.40962, io-halo census 2026-10-15).
    # WOOF_HEX_SAMEHOST_SETUP_STREAM=default builds on the default stream as before.
    setup_stream = os.environ.get("WOOF_HEX_SAMEHOST_SETUP_STREAM", "rank")
    if setup_stream not in ("rank", "default"):
        raise ValueError("WOOF_HEX_SAMEHOST_SETUP_STREAM must be rank or default; prevents an ambiguous memory receipt")
    # Threads (every rank in this process) or one process per card (the default on Linux):
    # woof.hex.drivers.samehost_rank_group_v841 names the breakage the processes prevent.
    from woof.hex.drivers import samehost_rank_group_v841 as rank_group
    executor, executor_reason = rank_group.executor_choice(rank_executor, devices)
    if executor == "processes" and door_replay is None:
        # A rank process rebuilds this process's module state from the door's request; a caller that is not
        # the forecast door (a tool driving the driver directly) has none to give, so its ranks stay threads.
        if executor_reason == "requested":
            raise ValueError("one process per card needs the forecast door's request to rebuild the forecast's "
                             "module state in each rank process; run it through the door or ask for "
                             "--samehost-ranks threads")
        executor, executor_reason = "threads", "called without the forecast door's request"
    processes = executor == "processes"
    # Several hosts (--hosts, woof.hex.multihost): rank r runs partition r on the host and card the plan gives it;
    # halos go over NCCL (host memory is not shared between hosts), with rank 0's id sent in every request.
    from woof.hex import multihost as _multihost
    hosts_session = _multihost.current()
    hosts_plan = None
    nccl_uid = None
    if hosts_session is not None:
        if not processes:
            raise ValueError("--hosts runs one process per card; rank threads cannot span hosts")
        hosts_plan = _multihost.plan_ranks(hosts_session.hosts, tables)
        hosts_session.plan = hosts_plan
        devices = tuple(hosts_plan.card_of_rank)
        os.environ["WOOF_HEX_PROCESS_TRANSPORT"] = "nccl"
        from woof.hex import nccl_runtime as _nccl_runtime
        nccl_uid = bytes(_nccl_runtime.unique_id())
    rank_streams = None
    if setup_stream == "rank":
        rank_streams = []
        # A rank process builds its own stream on its own card; this process holds rank 0's only.
        for device in (devices[:1] if processes else devices):
            with cp.cuda.Device(device):
                rank_streams.append(cp.cuda.Stream(non_blocking=True))
    # When a rank exchanges fields: "fence" (default with rank streams) drops
    # the transport's references once the rank's consumer fence is queued,
    # "completion" once every rank's receive event has completed, "step" at
    # end_step (the schedule-slot transport before 2026-10-15).
    field_release = os.environ.get("WOOF_HEX_HALO_FIELD_RELEASE", "fence")
    if field_release not in ("fence", "completion", "step"):
        raise ValueError("WOOF_HEX_HALO_FIELD_RELEASE must be fence, completion or step")
    if field_release == "fence" and rank_streams is None:
        # The fence argument needs every rank array in its compute stream's
        # arena; default-stream construction keeps the completion contract.
        field_release = "completion"
    from woof.hex.cuda_backend import cupy_cache as _cupy_cache
    compile_cache_root = Path(os.environ.get("MPAS_PORT_CUDA_CACHE_DIR")
                              or os.environ.get("CUPY_CACHE_DIR")
                              or _cupy_cache.forecast_directory(Path.home() / ".cache" / "woof hex" / "cuda"))
    setup_workers = int(os.environ.get("WOOF_HEX_SETUP_WORKERS", str(len(devices))))
    if setup_workers < 1 or setup_workers > len(devices):
        raise ValueError("WOOF_HEX_SETUP_WORKERS must be between one and the rank count")
    from woof.hex.partition_field_halos_v841 import build_field_indices, FIELD_WIDTHS
    field_indices = build_field_indices(layouts, mesh.arrays["cellsOnEdge"], tables=tables)
    first_on_device = {}
    for rank, device in enumerate(devices):
        first_on_device.setdefault(device, rank)

    # Each rank holds a part of the mesh; whether the engine's sea ice is on is a question for the whole of it.
    host["domain_ocean_ice"] = domain_ocean_ice(host["constructor_values"])

    def context(rank):
        return rank_group.RankContext(rank=rank, device=devices[rank], card=devices[rank], proof=proof,
            forecast=forecast, host=host, schedule=schedule, output_root=output_root, layouts=layouts,
            tables=tables, stream=None if rank_streams is None else rank_streams[rank],
            physics_scope=physics_scope, cp=cp)

    process_receipt = {}
    if processes:
        timeout = float(os.environ.get("WOOF_HEX_SAMEHOST_TIMEOUT")
                        or os.environ.get("WOOF_HEX_MPAS_SAMEHOST_TIMEOUT") or "1800")
        replay = rank_group.replay_spec(door_replay)
        group = rank_group.ProcessRankGroup(context(0), devices, tables, job=output_root, timeout=timeout,
                                            owner_paths=(cache_root,), session=hosts_session, plan=hosts_plan)
        contexts = group.contexts
    else:
        contexts = [context(rank) for rank in range(len(devices))]
        group = rank_group.ThreadRankGroup(contexts, devices, cp=cp, physics_scope=physics_scope,
                                           streams=rank_streams)
    try:
        if processes:
            # Each child's request: the module replay, the layouts and tables, and its own sliced host inputs
            # (large arrays travel through shared memory, never through a file).
            began = time.perf_counter()
            hosts = _parallel_map(lambda rank: rank_group.child_host(host, layouts[rank]), range(1, len(devices)),
                                  len(devices) - 1)
            requests = [None] + [dict(replay=replay, card=devices[rank], setup_stream=setup_stream,
                                      host=hosts[rank - 1], schedule=schedule, output_root=output_root,
                                      layouts=layouts, tables=tables, field_indices=field_indices, timeout=timeout,
                                      nccl_uid=nccl_uid)
                                 for rank in range(1, len(devices))]
            hosts = None
            # The halo transport every rank builds, chosen here once (woof.hex.samehost_auto: auto is NCCL on
            # peer-connected cards with NCCL installed; the MPAS route's halo_choice uses the same rule).
            from woof.hex.samehost_auto import process_transport_word
            process_word = process_transport_word(transport_policy, devices, hip=bool(cp.cuda.runtime.is_hip))
            if process_word in ("nccl", "rccl") and len(set(devices)) > 1 and not cp.cuda.runtime.is_hip:
                # The peer-copy self-test the MPAS route runs before NCCL starts: a pair that copies wrong bytes
                # sets NCCL_P2P_DISABLE=1, which the children inherit when they start below.
                from woof.hex.mpasphys.samehost_v842 import start_peer_gate
                process_receipt["nccl_peer_gate"] = start_peer_gate(sorted(set(devices))).result()
            process_receipt["process_transport"] = process_word
            p2p_rank_configs = {}
            if (process_word in ("auto", "shared") and nccl_uid is None and hosts_session is None
                    and not cp.cuda.runtime.is_hip):
                from woof.hex.turbo_controls import p2p_halo_enabled
                if p2p_halo_enabled():
                    from woof.hex.partition_p2p_ipc_v841 import build_p2p_launch_plan
                    p2p_plan = build_p2p_launch_plan(devices, group.neighbours)
                    group.group.peer_visibility = p2p_plan["peer_visibility"]
                    p2p_rank_configs = p2p_plan["rank_configs"]
                    process_receipt["p2p_halo_plan"] = p2p_plan["summary"]
            elif process_word in ("nccl", "rccl"):
                from woof.hex.turbo_controls import p2p_halo_passed_over
                p2p_halo_passed_over(process_word.upper())
            for rank_idx, request in enumerate(requests[1:], 1):
                request["process_transport"] = process_word
                if rank_idx in p2p_rank_configs:
                    request["p2p_config"] = p2p_rank_configs[rank_idx]
            process_receipt.update(group.start(requests))
            requests = None
            from woof.hex.process_transport import process_halo_transport as ProcessHaloTransport
            with cp.cuda.Device(devices[0]):
                group.ctx.transport = ProcessHaloTransport(tables, list(devices), 0, group.halo_links, xp=cp,
                                                           timeout=timeout, field_halo_indices=field_indices,
                                                           requested=process_word, nccl_uid=nccl_uid,
                                                           p2p_config=p2p_rank_configs.get(0))
            process_receipt["rank_request_seconds"] = time.perf_counter() - began
        view = rank_group.attach_view(host) if processes else None
        per_rank = []
        for rank, device in enumerate(devices):
            child = processes and rank > 0
            per_rank.append(dict(
                local="context" if child else None, attach=view if child else None,
                arwen_checkout=arwen_checkout, stop_on_refusal=stop_on_refusal,
                compile_cache_root=str(compile_cache_root),
                floor=(memory_floor_by_device or {}).get(device, required_free_bytes or proof.MIN_FREE_DEVICE_BYTES),
                admit_memory=first_on_device[device] == rank,
                restart_entry=None if checkpoint is None else checkpoint["ranks"][rank],
                card_selection=card_selection))
        setup_started = time.perf_counter()
        memory.extend(record for record in group.construct(per_rank, setup_workers) if record is not None)
        per_rank = view = None
        # The prepared-input validation ran beside the rank construction; it must
        # pass before any rank steps (run_cuda_v841_forecast.join_prepared_fingerprint).
        join = getattr(forecast, "join_prepared_fingerprint", None)
        if join is not None:
            join(host)
        memory.sort(key=lambda item: item["device"])
        parallel_setup = processes or (setup_workers > 1 and len(set(devices)) == len(devices))
        print(json.dumps({"rank_setup_seconds":time.perf_counter()-setup_started,
                          "rank_setup_workers":len(devices) if parallel_setup else 1,
                          "rank_executor": executor}), flush=True)
        described = group.local_call("describe")
        if len({row["configuration_sha256"] for row in described}) != 1:
            raise RuntimeError("rank configurations differ")
        # The round string follows the run's own schedule.  It used to assume the
        # default RK3 / 6-substep schedule (acoustic rounds 1, 3, 6 per split) and
        # no limiter on regional meshes, so RRFS v2 settings (RK2, 4 substeps:
        # 2, 2, 4; limiter on) aborted at step 1 round 1 with "expected B, got C"
        # on every N-rank run (rrfs-3km-proof, conus3km N4, 2026-10-05).  The
        # regional limiter now fires round E like the global one (cuda_driver).
        from woof.hex.integration import RKSchedule
        _config = host["config"]
        monotonic = bool(_config.config_monotonic or _config.config_positive_definite)
        _rk = RKSchedule.from_mpas(float(_config.config_dt), order=int(_config.config_time_integration_order),
                                   acoustic_substeps=int(_config.config_number_of_sub_steps),
                                   dynamics_splits=int(_config.config_dynamics_split_steps))
        round_schedule = {"dynamics_splits": int(_config.config_dynamics_split_steps),
                          "acoustic_steps": tuple(stage.acoustic_steps for stage in _rk.stages)}
        # Schedule-slot packets have their own storage and end_step drains them
        # before reuse. The byte exchange preserves the numerical operations,
        # while avoiding the second rendezvous at every halo round.
        pipeline = os.environ.get("WOOF_HEX_PIPELINED_EXCHANGE", "1")
        if pipeline not in ("0", "1"):
            raise ValueError("WOOF_HEX_PIPELINED_EXCHANGE must be 0 or 1")
        from woof.hex.partition_samehost_transport_v841 import exchange_timing_requested
        timing = "1" if exchange_timing_requested() else "0"
        if processes:
            # Each rank process owns its end of every round (partition_process_transport_v841): the same packets
            # and byte kernels, ordered on the cards by flags, so there is no schedule-slot rendezvous to pipeline.
            pipeline = "0"
            transport = group.ctx.transport
        else:
            transport_type = SameHostTransport
            from woof.hex import scalar_substep
            counts = None
            if scalar_substep.enabled():
                # Fixed step slots are reserved before dynamics knows the scalar count.
                # Use the per-round transport for a schedule that can grow at run time.
                from woof.hex.mpasphys.samehost_v842 import ThreadComm
                pipeline = "0"
                counts = ThreadComm.world(len(contexts))
            from woof.hex.stochastic import StochasticConfig
            if counts is None and StochasticConfig.parse(host.get("stochastic")).enabled:
                # The perturbations' normalisations are sums over every rank (woof.hex.stochastic.RankSums).
                from woof.hex.mpasphys.samehost_v842 import ThreadComm
                counts = ThreadComm.world(len(contexts))
            if pipeline == "1":
                from woof.hex.partition_samehost_pipeline_v841 import StepSlotTransport
                transport_type = StepSlotTransport
            transport = transport_type(tables, devices, xp=cp, copy_policy=transport_policy, timeout=120,
                                       field_halo_indices=field_indices, measure_gpu=timing == "1")
            transport.release_fields_after_fence = field_release == "fence"
            transport.release_fields_on_retire = field_release != "step"
            for ctx in contexts:
                ctx.transport = transport
                if counts is not None:
                    ctx.scalar_comm = counts[ctx.rank]
                    transport.scalar_barrier = counts[0]
        regional = host.get("regional") is not None
        # One round-E slot per monotonic-limiter species pass (hex memory census
        # item 4): the limiter splits its scale-factor exchange the same way.
        from woof.hex.cuda_transport_v841 import limiter_species_per_pass
        n_species = int(described[0]["n_species"])
        from ..speed_words import schedule_species_per_pass   # WOOF_HEX_LIMITER_BATCH; off: as before
        # The width the door chose once for every rank before the run (admit_request, choose_limiter_width), so
        # every rank's exchanger declares the same round-E parts; no door record: today's law.
        limiter_width = limiter_width_of(admission_records)
        fct_parts = -(-n_species // schedule_species_per_pass(n_species, limiter_width)) if n_species else 1
        print(json.dumps({"limiter_schedule": {"species": n_species, "handed_width": limiter_width,
                                               "round_e_parts": fct_parts,
                                               "species_per_pass": -(-n_species // fct_parts) if n_species else 0}}),
              flush=True)
        from woof.hex.partition_samehost_v841 import halo_opt_enabled as _halo_opt_on
        from woof.hex.turbo_controls import fast_dycore_enabled as _fast_dyc_sf
        _opt_active = (
            _halo_opt_on()
            and _fast_dyc_sf()
            and not regional
            and checkpoint is None
            and int(getattr(_config, "config_dynamics_split_steps", 3)) == 3
            and bool(getattr(_config, "config_scalar_advection", True))
            and n_species > 0
            and not bool(getattr(_config, "config_scalar_eddy_mix", False))
        )
        # ArWen GF reads halo scalars[0] between Final D and P, so skip_final_d stays False on ArWen.
        _skip_d1 = _opt_active
        _skip_final_d = False
        _trim_round_b = _opt_active
        native_rounds = expected_round_sequence(
            monotonic=monotonic, regional=regional, fct_parts=fct_parts,
            skip_d1=_skip_d1, skip_final_d=_skip_final_d, **round_schedule,
        )
        physics_rounds = native_rounds[:-1] + ("P", native_rounds[-1])
        # Every rank's exchanger, and on a limited-area mesh every rank's scalar exchange before its boundary
        # adjust (samehost_rank_group_v841.op_setup_exchange names the defect the old placement had).
        group.local_call(
            "setup_exchange",
            physics_rounds=physics_rounds,
            regional=regional,
            skip_d1=_skip_d1,
            skip_final_d=_skip_final_d,
            trim_round_b=_trim_round_b,
        )
        # IAU on the ranks: one class per rank, its local cells and edges (halos included, as each rank
        # steps them), the increment's copies on that rank's card.  The same forcing objects as one card.
        iau_forcing = iau_receipt = None
        if iau is not None:
            n_levels = int(described[0]["n_levels"])
            cell_widths = [int(row["cell_width"]) for row in described]
            if processes:
                # The increment is formed once here; every rank process makes its own rank's forcing from it.
                from woof.hex.iau_native import iau_increment_source
                source = iau_increment_source(
                    iau, prepared=host["prepared"], scalar_names=host["scalar_names"], work_dir=cache_root,
                    n_cells=int(layouts[0]._global_cells), n_edges=int(layouts[0]._global_edges), n_levels=n_levels)
                iau_receipt = group.call("iau", per_rank=[{"cell_width": width} for width in cell_widths],
                                         source=source, n_levels=n_levels)[0]
                source = None
            else:
                from woof.hex.iau_native import build_iau_forcing

                iau_forcing, iau_receipt = build_iau_forcing(
                    iau, prepared=host["prepared"], scalar_names=host["scalar_names"], layouts=layouts, cp=cp,
                    work_dir=cache_root, n_cells=int(layouts[0]._global_cells), n_edges=int(layouts[0]._global_edges),
                    n_levels=n_levels, devices=list(devices), cell_widths=cell_widths)
                for ctx in contexts:
                    ctx.iau_forcing, ctx.iau_index = iau_forcing, ctx.rank
            print(json.dumps({"iau": iau_receipt}, default=str), flush=True)
        reference_records = read_boundary_jsonl(reference) if reference else None
        compared = []
        writer = forecast.BoundaryFingerprintWriter(Path(output_root) / "boundary-fingerprints.jsonl")
        group.initial_surface(host["surface_accumulators"])
        checkpoint_files = {}
        from woof.hex.checkpoint_io import CheckpointWriter
        from woof.hex.forecast_resume import reached as leg_reached
        checkpoint_writer = CheckpointWriter(output_root, checkpoint_files,
                                             rolling_steps=(cycling or {}).get("rolling_steps") or ())
        step_rows, frame_records, frame_hashes = [], {}, {}
        health, physical_gates = [], {}
        refusal = None
        final_forcing_hashes = None
        compile_identity = None
        static = proof._static_output_fields(host)
        # All ranks have uploaded and IAU has consumed the global fields.
        # Mutate every shared host mapping so the caller cannot retain them.
        # local_call: no rank worker is open yet. THE BREAKAGE THIS PREVENTS: group.call here needs the step scope
        # (ThreadRankGroup.open), so every ArWen-route --samehost-ranks threads run stopped before step 1 with
        # "NoneType object has no attribute call" (since ec96043b). The process group runs it the same either way.
        # gfs_v17 on several ranks reads the whole mesh's cell areas inside the step scope: taken here, while the
        # mesh is still held (None on one rank).
        whole_cell_area = _whole_mesh_cell_area(mesh, proof, layouts)
        # The hour-0 frame's parcels are formed again on the writer's thread, inside the step scope: the heights are
        # taken here too, and dropped once that frame has them.
        hour0 = {"zgrid": _hour0_heights(host["prepared"], start_step)}
        group.local_call("release_preparation")
        from woof.hex.host_lifetime import release_preparation
        if source_host is not host:
            release_preparation(source_host)
        mesh = None
        captures = {step for step in schedule["capture_steps"] if step > start_step or step == start_step == 0}
        dt = float(host["config"].config_dt)
        async_history = os.environ.get("WOOF_HEX_ASYNC_HISTORY", "1")
        if async_history not in ("0", "1"):
            raise ValueError("WOOF_HEX_ASYNC_HISTORY must be 0 or 1; prevents an ambiguous history-writer receipt")
        serial_boundary = rank_group.boundary_serial_enabled()
        history_async = (_AsyncHistoryWriter(proof.write_snapshot_netcdf, proof.array_sha256, frame_records, frame_hashes,
                                             workers=_off_path_workers("WOOF_HEX_HISTORY_WRITERS", 2),
                                             ready_path=Path(output_root) / "history-ready.jsonl",
                                             gates=physical_gates,
                                             # The run's species row, for the writer's units and provenance (the
                                             # 16-card TEMPO frame of 26 Nov 2026 had seven species' units empty).
                                             species=tuple(host["scalar_names"]),
                                             registry=_writer_registry(),
                                             describe=functools.partial(_lead_label, dt=float(host["config"].config_dt)),
                                             remote_hosts=_remote_hosts(group))
                         if async_history == "1" else None)
        gc_policy = _StepLoopGarbage()
        async_boundary = os.environ.get("WOOF_HEX_ASYNC_BOUNDARY", "1")
        if async_boundary not in ("0", "1"):
            raise ValueError("WOOF_HEX_ASYNC_BOUNDARY must be 0 or 1; prevents an ambiguous fingerprint receipt")

        def record_boundary(step, collected):
            record = reconstruct_boundary(layouts, collected, proof=proof)
            writer.write(step, record)
            if reference_records is not None:
                if step not in reference_records:
                    raise RuntimeError(f"reference has no boundary at step {step}")
                verdict = _checked_boundary_comparison(record, reference_records[step], step)
                compared.append({"step": step, **verdict})

        boundary_async = _AsyncBoundaryWriter(record_boundary) if async_boundary == "1" else None
        started = time.perf_counter()
        product_ready = None
        last_step_clock = None
        if on_history_ready is not None or history_product_session is not None:
            from woof.hex.history_ready import HistoryReady
            product_ready = HistoryReady(on_history_ready, session_factory=history_product_session,
                                         max_pending=history_product_max_pending,
                                         required_product_ids=required_product_ids)
        # F000's surface-layer diagnostics come from the first physics call
        # (woof.hex.f000_first_call).  A run resumed mid-forecast (start_step > 0)
        # captures no f000; its checkpoints are taken in the step loop, at their
        # own boundaries, never from the held frame.
        from woof.hex import f000_first_call
        first_call = (f000_first_call.FirstCallHandoff()
                      if (0 in captures and start_step == 0 and int(schedule["steps"]) > 0)
                      else None)
        held_f000 = []
        # The GFS-format stream on the ranks (armed on every rank, or on none): the coordinator's writer and the
        # rows each frame's ranks handed over, until that frame's history is built.
        gfs_ranks_stream = gfs_ranks_writer = None
        gfs_ranks_receipts = {}
        gfs_rank_rows = {}
        try:
            with group.open(None if processes else transport):
                # One wave service on rank 0 (waves.attach_arwen): the other ranks' first roughness.
                rank_group.couple_waves(group, initial=True)
                rank_group.couple_ocean(group, initial=True, restoring=checkpoint is not None)
                gfs_rank_geometry = group.call("gfs_geometry")
                gfs_ranks_status = GFS_HISTORY_OFF_ON_RANKS
                if any(item is not None for item in gfs_rank_geometry):
                    from woof.hex import gfs_history as gfs_history_module
                    from woof.hex.drivers.samehost_identity_v841 import assemble_owned_arrays as _gfs_assemble
                    if any(item is None for item in gfs_rank_geometry):
                        armed = [r for r, g in enumerate(gfs_rank_geometry) if g is not None]
                        print(f"gfs_history: not written on several ranks: the stream is armed on ranks {armed} only",
                              file=sys.stderr, flush=True)
                        gfs_ranks_status = GFS_HISTORY_PARTIAL_ON_RANKS.format(armed=armed)
                    else:
                        gfs_ranks_status = GFS_HISTORY_ON_RANKS
                        gfs_ranks_stream = gfs_history_module.RanksStream()
                        gfs_ranks_writer = gfs_history_module.GfsWriter(
                            gfs_ranks_stream, gfs_ranks_receipts,
                            gfs_history_module.ranks_geometry(layouts, list(gfs_rank_geometry), _gfs_assemble),
                            Path(output_root))
                gfs_rank_geometry = None
                if len(layouts) > 1:
                    gfs_ranks = _gfs_v17_whole_mesh(group, layouts, whole_cell_area, first_step=start_step == 0,
                                                    regional=host.get("regional") is not None)
                    whole_cell_area = None
                    if gfs_ranks is not None:
                        print(json.dumps({"gfs_v17_ranks": {**gfs_ranks, "gfs_history_files": gfs_ranks_status}}),
                              flush=True)

                def boundary(step):
                    with measure_wall("fingerprints"):
                        if boundary_async is not None:
                            boundary_async.capture(step, lambda: group.call("collect_owned", serial=serial_boundary))
                            return
                        collected = group.call("collect_owned", serial=serial_boundary)
                        record_boundary(step, collected)
                def capture(step):
                    rank_group.wave_output(group, float(step) * dt)
                    if gfs_ranks_writer is not None:
                        # Every rank's rows at this frame (and its bucket resets), in step order, before the frame's
                        # history is built on a writer thread that reads them.
                        with measure_wall("gfs_history_rows"):
                            if gfs_ranks_stream.error is None:
                                try:
                                    gfs_rank_rows[step] = group.call("gfs_take", step=step)
                                except Exception as error:  # noqa: BLE001 - an optional stream never stops the forecast
                                    gfs_ranks_stream.fail("rank rows", error)
                    with measure_wall("capture_inclusive"):
                        with output_span("forecast.output.capture", step):
                            return capture_arrays(step)
                def assemble_snapshot(step, arrays, frame=None):
                    # Initial reflectivity is a per-rank zero allocation, sized to
                    # that rank, then assembled with every other published field.
                    pads = ("normal_u",) if host.get("regional") is not None else ()
                    receipt = {"step": step, "arwen_v2_surface_execution": {"last_noahmp_census": None}}
                    # The run's species row travels with the frame to the writer (c9aa96c2e): units, long
                    # names and refl10cm_provenance come from it, in the frame map's writer process too.
                    species = {"scalar_names": tuple(host["scalar_names"]),
                               "species_scheme": proof.species_scheme_of(host["scalar_names"])}
                    # The frame's own clock (xtime), as the one-card forecast writes it since 0.4.15. THE BREAKAGE
                    # THIS PREVENTS: the 2-card 20 km run of 25 Nov wrote 25 frames with no valid time, so a
                    # frame's hour could be read from its file name alone.
                    meta = {"receipt": receipt, **species, "valid_time": schedule["valid_times"][step],
                            # the run's start (config_start_time), as the one-card forecast writes it since 0.7.12
                            **({"start_time": schedule["start_time"]} if schedule.get("start_time") else {})}
                    began = time.perf_counter()
                    if frame is not None and step != 0 and hasattr(arrays[0], "result"):
                        # Field by field into the frame map, each handed to the writer as it lands (identity
                        # contract 2); a regional frame's padded edges take the whole-frame call.
                        assembled = _assemble_streamed(layouts, arrays, pads, frame, meta, static)
                    else:
                        kinds = {name: _history_kind(name) for name in arrays[0]}
                        assembled = _assemble_into(layouts, arrays, kinds, pads,
                                                   frame.out if frame is not None else None)
                    if frame is not None:
                        frame.timings["assemble_seconds"] = round(time.perf_counter() - began, 3)
                    snapshot = {"arrays": assembled, **meta}
                    began = time.perf_counter()
                    if step == 0:
                        proof.overlay_f000_initialized_surface_diagnostics(snapshot["arrays"], host["f000_surface_diagnostics"]["arrays"])
                        snapshot["receipt"]["f000_completed_surface_diagnostics"] = (
                            forecast.complete_f000_surface_diagnostics(snapshot, host["f000_start_humidity"]))
                        if first_call is not None:
                            snapshot["receipt"]["f000_first_call_diagnostics"] = (
                                forecast.complete_f000_from_first_call(snapshot, first_call.take(), host.get("surface_init_path")))
                        from woof.hex.parcel_fields import refresh
                        refresh(snapshot["arrays"], hour0.pop("zgrid"))   # of the completed 2 m fields
                    if frame is not None:
                        frame.timings["overlay_seconds"] = round(time.perf_counter() - began, 3)
                    began = time.perf_counter()
                    physical_gates[str(step)] = proof.physical_snapshot_gate(snapshot, allow_initial_negative_qv=(step == 0),
                        scalar_names=host["scalar_names"], surface_accumulators=host["surface_accumulators"],
                        surface_accumulator_declarations=host.get("surface_accumulator_declarations"))
                    if frame is not None:
                        frame.timings["gate_seconds"] = round(time.perf_counter() - began, 3)
                    per_rank_gfs = gfs_rank_rows.pop(step, None)
                    if gfs_ranks_writer is not None and per_rank_gfs is not None:
                        # The gfs-sfcf file of this frame, from every rank's rows and this frame's own arrays: the job is
                        # detached (it owns copies of the frame sources) and queued, so rank 0 does not wait for the file
                        # (gfs_history.detached_job); the writer's close at the end of the run waits for the last one.
                        with output_span("forecast.output.gfs", step):
                            try:
                                job = gfs_history_module.ranks_frame_job(
                                    gfs_ranks_stream, layouts, per_rank_gfs, _gfs_assemble, Path(output_root),
                                    schedule["labels"][step], step, dt, snapshot["arrays"])
                                if job is not None:
                                    gfs_ranks_writer.submit(gfs_history_module.detached_job(job))
                            except Exception as error:  # noqa: BLE001 - an optional stream never stops the forecast
                                gfs_ranks_stream.fail("gather", error)
                    return snapshot
                def capture_arrays(step):
                    deferred = history_async is not None

                    def gather():
                        values = group.call("capture", step=step, deferred=deferred)
                        # A rank process returns its frame on the host already; rank 0 (and every rank
                        # thread) returns its pending pinned copy, finished on the writer thread.
                        return [value if hasattr(value, "result") else rank_group._Ready(value)
                                for value in values] if deferred else values
                    history_path = Path(output_root) / f"cuda-history.{schedule['labels'][step]}.nc"
                    if history_async is not None:
                        def build(pending, frame=None):
                            if frame is not None and step != 0 and _streams_fields(pending):
                                # Rank downloads finish field by field as the assembly asks for them.
                                return assemble_snapshot(step, pending, frame=frame), static
                            arrays = [rank.result() for rank in pending]
                            return assemble_snapshot(step, arrays, frame=frame), static
                        # The wait for room (frames in flight, map bytes) is its own wall category, apart from
                        # the gather: a writer that falls behind shows there, with its plain line on the log.
                        reservation = None
                        try:
                            with measure_wall("history_slot_wait"):
                                reservation = history_async.reserve(step, history_path)
                            with measure_wall("history_submission_with_gather"):
                                res_handover, reservation = reservation, None
                                future = history_async.capture(step, history_path, gather, build,
                                                               reservation=res_handover)
                        except BaseException as error:
                            if reservation is not None:
                                history_async._release_reservation(reservation, error)
                            raise
                        if product_ready is not None:
                            product_ready.watch(future, step=step, label=schedule["labels"][step],
                                                valid_time=schedule["valid_times"][step])
                        return
                    arrays = gather()
                    if step == 0 and first_call is not None and not first_call.done:
                        held_f000.append(arrays)  # host copies; written once the first call has run
                        return
                    write_sync(step, arrays)
                def write_sync(step, arrays):
                    history_path = Path(output_root) / f"cuda-history.{schedule['labels'][step]}.nc"
                    snapshot = assemble_snapshot(step, arrays)
                    frame_hashes[str(step)] = {name: proof.array_sha256(array) for name, array in snapshot["arrays"].items()}
                    with measure_wall("history_nested_in_capture"), output_span("forecast.output.history", step):
                        frame_records[str(step)] = proof.write_snapshot_netcdf(history_path, snapshot, static)
                    if product_ready is not None:
                        product_ready.submit(frame_records[str(step)], step=step, label=schedule["labels"][step],
                                             valid_time=schedule["valid_times"][step])
                def hand_f000_first_call():
                    with measure_wall("f000_first_call"):
                        per_rank = group.call("first_call")
                        names = sorted(set.intersection(*(set(m) for m in per_rank))) if per_rank else []
                        first_call.put(assemble_owned_arrays(
                            layouts, [{n: m[n] for n in names} for m in per_rank],
                            kinds={n: "cell" for n in names}, native_pads=()) if names else {})
                    if held_f000:
                        write_sync(0, held_f000.pop())
                if 0 in captures:
                    capture(0)
                boundary(start_step)
                from woof.hex import time_ledger
                time_ledger.end_if_open("forecast.construct")
                gc_policy.enter()
                rank_receipts = None
                for step in range(start_step + 1, int(schedule["steps"]) + 1):
                    mark = time.perf_counter()
                    try:
                        if pipeline == "1":
                            transport.begin_step(step, len(physics_rounds))
                        if step == 1:
                            time_ledger.emit("forecast.first_step", "begin")
                        rank_receipts = group.step(step, dt=dt, last=step == int(schedule["steps"]),
                                                   refl_due=step in captures, first=step == 1,
                                                   card_selection=card_selection)
                        rank_group.couple_waves(group)
                        rank_group.couple_ocean(group)
                        if product_ready is not None:
                            last_step_clock = (time.monotonic(), time.time())
                        if pipeline == "1":
                            transport.end_step(step)
                    except Exception as error:
                        group.end_intervals(step)
                        first_failure = {"step": step, "last_committed_shared_step": step - 1,
                                         "exception": type(error).__name__, "message": str(error),
                                         "notes": list(getattr(error, "__notes__", ())),
                                         "traceback": traceback.format_exc(),
                                         "transport_abort_reason": str(getattr(transport, "_error", ""))}
                        # Persist the first visible failure before a sticky CUDA
                        # error can make shutdown fail at a later API call.
                        try:
                            Path(output_root, "samehost-first-failure.json").write_text(
                                json.dumps(first_failure, indent=2) + "\n")
                        except OSError as receipt_error:
                            error.add_note(f"first-failure receipt could not be written: {receipt_error}")
                            first_failure["notes"] = list(getattr(error, "__notes__", ()))
                        if not stop_on_refusal:
                            raise
                        refusal = {**first_failure,
                                   "final_state_retained": False,
                                   "reason": "a failed rank group stops; histories from completed shared boundaries remain"}
                        break
                    finally:
                        if step == 1:
                            time_ledger.end_if_open("forecast.first_step")
                    elapsed = time.perf_counter() - mark
                    step_rows.append({"step": step, "seconds": elapsed, "ranks": rank_receipts})
                    if step == 1 and first_call is not None:
                        hand_f000_first_call()
                    with measure_wall("health_with_sync"):
                        health.append(group.call("health", step=step))
                    if step == 1:
                        with measure_wall("compile_manifest_check"):
                            compile_identity = compare_samehost_compile_manifests(
                                dict(enumerate(group.local_call("compile_manifest"))))
                    if (fingerprint_every > 0 and step % fingerprint_every == 0) or step == int(schedule["steps"]):
                        boundary(step)
                    if step in captures:
                        capture(step)
                    if cycling is not None and step in cycling["checkpoint_steps"]:
                        label = restart.checkpoint_time(schedule, step).replace(":", ".")
                        target = Path(output_root) / f"checkpoint.{label}.pkl"
                        if checkpoint_writer.wanted(step, target):
                            checkpoint_writer.submit(step, target, restart.sealed(entries=group.call("checkpoint"),
                                expected=restart_identity, detail=restart_detail, step=step, schedule=schedule, dt=dt,
                                **({} if iau is None else {"extra": {IAU_WINDOW_KEY: window_record(iau)}})),
                                record=lambda _held, step=step: {"step": step})
                    if leg_reached(step * dt):
                        raise SystemExit(0)     # a recovery's shorter steps end here (woof.hex.forecast_resume)
                    with measure_wall("step_log"):
                        print(json.dumps({"step": step, "seconds": elapsed, "samehost_ranks": len(devices)}), flush=True)
                    gc_policy.after_step(step)
                if first_call is not None:
                    first_call.put(None)  # the loop ended before a first call (refused step 1)
                    if held_f000:
                        write_sync(0, held_f000.pop())
                if refusal is None:
                    carriers = group.call("collect_forcing", time_seconds=group.time_seconds)
                    if all(carrier is not None for carrier in carriers):
                        arrays = assemble_owned_arrays(layouts, carriers,
                                                       kinds={name: "cell" for name in ("rthdynten", "rqvdynten")},
                                                       native_pads=("rthdynten", "rqvdynten") if host.get("regional") is not None else ())
                        final_forcing_hashes = {name: {"dtype": value.dtype.str, "shape": list(value.shape),
                                                      "sha256": proof.array_sha256(value)} for name, value in arrays.items()}
                    carriers = None
        finally:
            if first_call is not None:
                first_call.put(None)  # no first call will come; never leave a writer waiting
            with measure_wall("checkpoint_drain"):
                checkpoint_writer.close()
            gc_policy.exit()
            if product_ready is not None and last_step_clock is not None:
                product_ready.forecast_ended(*last_step_clock)
            try:
                if boundary_async is not None:
                    with measure_wall("boundary_async_drain"):
                        boundary_async.close()
                    wall_categories["boundary_async_writer_thread"] = boundary_async.seconds
            finally:
                try:
                    writer.close()
                finally:
                    try:
                        if history_async is not None:
                            with measure_wall("history_async_drain"):
                                history_async.close()
                            wall_categories["history_async_writer_thread"] = history_async.write_seconds
                    finally:
                        try:
                            if gfs_ranks_writer is not None:
                                with measure_wall("gfs_history_drain"):
                                    gfs_receipt = gfs_ranks_writer.close()
                                print(json.dumps({"gfs_history_ranks": {
                                    "files": len(gfs_ranks_receipts), "error": gfs_ranks_stream.error,
                                    "writer": gfs_receipt.get("mode")}}), flush=True)
                        finally:
                            if product_ready is not None:
                                with measure_wall("history_product_drain"):
                                    product_ready.close()
        finals = group.final()
        iau_record = None
        if iau is not None:
            if processes:
                by_rank = [row.get("iau") for row in finals]
                complete = all(bool(row and row.get("complete")) for row in by_rank)
                iau_record = {**iau_receipt, **(by_rank[0] or {}), "complete": complete, "by_rank": by_rank}
            else:
                iau_record = {**iau_receipt, **iau_forcing.receipt()}
            if (refusal is None and float(group.time_seconds) >= float(iau.get("window_start_seconds") or 0.0)
                    + float(iau["window_seconds"]) and not iau_record.get("complete")):
                raise RuntimeError(f"IAU window not fully applied on the same-host ranks: {iau_record}")
        if processes:
            exchange = {"transport_version": "partition-process-transport-v841/1",
                        "ranks": [group.ctx.transport.receipt()] + [row.get("transport") for row in finals[1:]]}
        else:
            exchange = transport.receipt()
        result = {"compile_timing_by_rank": {str(rank): row.get("compile_timing") for rank, row in enumerate(finals)},
            "stochastic_by_rank": {str(rank): row["stochastic"] for rank, row in enumerate(finals)
                                   if row.get("stochastic") is not None},
            **({"iau": iau_record} if iau_record is not None else {}),
            **({"nudging": finals[0]["nudging"]} if finals and finals[0].get("nudging") is not None else {}),
            **({"coupled_ocean": finals[0]["coupled_ocean"]} if finals and finals[0].get("coupled_ocean") is not None else {}),
            **({"history_product_ready": product_ready.receipt()} if product_ready is not None else {}),
            "wall_accounting": {"seconds": dict(wall_categories),
                "rank_stream_sync_seconds": list(group.sync_seconds),
                "rank_stream_sync_calls": list(group.sync_calls),
                "scope": "host timers, no added CUDA fences; health and fingerprints include existing rank synchronization; "
                         "with WOOF_HEX_ASYNC_HISTORY=0 assembly, gate, hashes and the NetCDF write are nested in capture; "
                         "by default only the per-rank device gather is in capture_inclusive and assembly, gate, hashes and "
                         "the NetCDF write run on WOOF_HEX_HISTORY_WRITERS writer threads (history_async_writer_thread sums "
                         "their busy seconds, off the step path; history_async_drain is the end-of-run join); with "
                         "WOOF_HEX_ASYNC_BOUNDARY=1 (default) fingerprints holds only the device collection and "
                         "boundary_async_writer_thread the reconstruction and hashing; compile load/sync remain inside integration",
                "async_history": history_async is not None,
                "history_writers": history_async.workers if history_async is not None else 0,
                "history_max_pending_frames": history_async.workers if history_async is not None else 0,
                "history_capture": "owned pinned batch; existing rank fence retained" if history_async else "synchronous",
                "history_slot_wait_scope": "history_slot_wait is the forecast thread's wait for room for a frame "
                                           "(frames in flight, frame-map bytes); history_submission_with_gather no "
                                           "longer includes it",
                "history_pipeline": history_async.receipt() if history_async is not None else None,
                "async_boundary": boundary_async is not None,
                "boundary_serial": serial_boundary,
                "garbage_collection": gc_policy.receipt()},
            "schema": "mpas-port.samehost-forecast/v1", "devices": list(devices),
            "card_selection": card_selection,
            "rank_executor": {"executor": executor, "reason": executor_reason,
                              "host_parallelism": rank_group.rank_host_parallelism(executor),
                              **process_receipt},
            "restart": None if checkpoint is None else {"path": str(cycling["restart_from"]), "step": start_step,
                                                        "da_cycling": da_receipt},
            "checkpoint_files": checkpoint_files,
            "steps_executed": len(step_rows), "steps_requested": int(schedule["steps"]),
            "arwen_pin": arwen_pin, "memory": memory, "step_receipts": step_rows,
            "admission": admission_records,
            "compile_identity": compile_identity,
            "health": health, "dry_mass": forecast_dry_mass_summary(health),
            "physical_gates": physical_gates, "refusal": refusal,
            "final_gf_tendency_hashes": final_forcing_hashes,
            "walls": {"steps": len(step_rows), "loop_seconds": time.perf_counter() - started, "integration_seconds": sum(row["seconds"] for row in step_rows),
                      "step_seconds": [row["seconds"] for row in step_rows]},
            "snapshot_files": frame_records, "all_published_field_hashes": frame_hashes,
            "identity": {"reference": str(reference) if reference else None, "comparisons": compared,
                         "all_state_invariant": refusal is None and bool(compared)
                             and compared[-1]["step"] == int(schedule["steps"])
                             and all(row["state_invariant"] and not row["unexpected_metadata_diffs"]
                                     for row in compared)},
            "exchange": exchange, "field_halo_widths": FIELD_WIDTHS,
            "memory_policy": {"setup_stream": setup_stream, "halo_field_release": field_release},
            "rank_exchanges": [row.get("exchange") for row in finals],
            "rank_fast_parts": [row.get("fast_parts") for row in finals],
            "layouts_sha256": sha256_file(layouts_path), "part_sha256": sha256_file(part_path)}
    except BaseException as error:
        if processes:
            group.abort(f"coordinator: {type(error).__name__}: {error}")
        raise
    finally:
        if processes:
            group.close()
    if processes:
        result["rank_executor"].update(rank_process_records=group.records, rank_process_exit_codes=group.exit_codes)
    return result
