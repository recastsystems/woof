"""Resident ranked domain with one host store and one domain clock."""
from __future__ import annotations

from dataclasses import fields, replace
import os
import time
from queue import Queue
import sys
from threading import BrokenBarrierError, Thread
from time import perf_counter

from tilestream import driver, gather, harness, multigpu, radiation_halo, spec
from tilestream import physics_inventory as physics


def _clock_only_change(current, incoming) -> bool:
    """Whether a live config differs from the current one only in the clock.

    The clock's fields are the adaptive clock's own list
    (woof.core.adaptive_clock.ADAPTIVE_DERIVED_RUN_FIELDS: dt and
    time_step_sound).  An adaptive-step run hands every sweep a new dt, and
    draining every card before swapping the host config cost one device-wide
    wait per step, although the swap only rebinds host configs (replaced, not
    mutated, so a queued launch or a recorded health verdict keeps the config
    it was given) and no queued kernel reads them.  Any other change still
    drains first.
    """
    from woof.core.adaptive_clock import ADAPTIVE_DERIVED_RUN_FIELDS
    return all(getattr(current, f.name) == getattr(incoming, f.name)
               or f.name in ADAPTIVE_DERIVED_RUN_FIELDS for f in fields(current))


class RankedRunError(driver.TiledRunError):
    pass


def spans_numa_nodes(nodes):
    """True when the known NUMA nodes of a run's cards are not all one node."""
    return len({int(n) for n in (nodes or {}).values()
                if n is not None and int(n) >= 0}) > 1


#: The link type, per backend, that joins two cards without crossing PCIe or
#: the socket link: AMD xgmi (woof.hip_runtime.peer_links) and NVIDIA NVLink,
#: directly or through NVSwitch (tilestream.node_probe.nvlink_links).
DIRECT_LINK = {True: "xgmi", False: "nvlink"}


def choose_transports(devices, requested, peers, nodes=None, links=None, hip=False):
    """Resolve ordered card pairs without allocating or importing CUDA.

    ``auto`` takes peer copies when both directions can reach the other card,
    EXCEPT when the run's cards sit on more than one NUMA node: then every
    cross-card pair that no direct card-to-card link joins is staged.  THE
    BREAKAGE THIS PREVENTS, measured 2026-10-03 on a two-socket 4 x RTX PRO
    6000 box on PCIe with no NVLink (cards 0-2 on node 0, card 3 on node 2):
    the HRRR 2x2 exchange's eight concurrent 140 MiB peer copies took 245 ms,
    against 14.8 ms staged; peer copies inside one node or only across the
    link were each fast alone (17 and 8 ms), and it is the mix of in-socket
    and cross-socket PCIe peer copies that collapses.  The halo exchange sits
    between every two model steps, so four cards ran slower than two.

    A pair joined by a direct link (``links[pair]["type"]`` is
    ``DIRECT_LINK[hip]``: xgmi on HIP, NVLink or NVSwitch on CUDA) stays peer:
    its copies go card to link (to switch) to card and never touch a PCIe
    root complex or the socket link, so the measured collapse has no path to
    it, while staging it would route every one of its halo copies through
    host memory on every exchange.  Whether an NVSwitch machine's cards sit
    on more than one NUMA node depends on the machine and its settings (its
    socket count, and firmware settings that split a socket into several
    NUMA nodes); where they do, the per-step cost of staging is not yet
    measured.  Only the pairs with no direct link are staged, so no PCIe
    peer copy is ever mixed across sockets.  On CUDA the link must be named in
    both directions.  A pair whose link is unknown, and every pair when
    ``links`` is None, counts as having no direct link: the 2026-10-03
    behaviour.

    ``nodes`` maps card to its sysfs NUMA node (None or -1 when unknown,
    which never counts as a node).  ``hip`` is the backend fact: on HIP
    every pair that would be staged takes the explicit pinned two-leg host
    route instead, because HIP need not stage memcpyPeerAsync when peer
    access is unavailable.  It is keyed on the backend, not on ``links``
    being given, so CUDA NVLink facts never send a CUDA pair to the host
    route.
    """
    if requested not in ("auto", "peer", "staged", "host"):
        raise RankedRunError(f"unknown ranked transport {requested!r}")
    cross_node = requested == "auto" and spans_numa_nodes(nodes)
    direct = DIRECT_LINK[bool(hip)]
    paths = {}
    for src in devices:
        for dst in devices:
            pair = (int(src), int(dst))
            both = peers.get(pair, False) and peers.get(pair[::-1], False)
            if src == dst:
                paths[pair] = "local"
            elif requested == "peer" and not both:
                raise RankedRunError(
                    f"peer transport refused for cards {src} and {dst}: both "
                    "directions must support peer access to prevent a staged "
                    "copy being reported as direct peer transport")
            else:
                direct_link = _direct_link(links, pair, direct, hip)
                paths[pair] = ("peer" if both and (not cross_node or direct_link) else "staged") \
                    if requested == "auto" else requested
                if hip and paths[pair] == "staged":
                    # HIP need not stage memcpyPeerAsync when peer access is
                    # unavailable. The explicit pinned two-leg route does.
                    paths[pair] = "host"
    return paths


def _direct_link(links, pair, direct, hip):
    """True when ``links`` names this backend's direct link for ``pair``.

    On CUDA both directions must say NVLink.  NVML answers each ordered
    pair on its own, so an NVML error in one direction alone would
    otherwise leave (a, b) staged and (b, a) peer: paths 3.0.11 never made
    on CUDA, and an untested pair of routes for one link.  HIP keeps its
    3.0.11 test, the one direction asked about.
    """
    rows = links or {}
    forward = rows.get(pair, {}).get("type") == direct
    return forward if hip else forward and rows.get(pair[::-1], {}).get("type") == direct


def link_facts(devices, requested, nodes, hip):
    """The ``links`` rows choose_transports reads, or None for no link facts.

    HIP always reads its link types (its host route needs them).  CUDA reads
    NVLink only where it can change a choice: ``auto`` on cards that span
    NUMA nodes.  Everywhere else, one card included, nothing is probed and
    the paths are those of 3.0.11.
    """
    if hip:
        from woof.hip_runtime import peer_links
        return peer_links(devices)
    if requested == "auto" and spans_numa_nodes(nodes):
        from tilestream.node_probe import nvlink_links
        return nvlink_links(devices)
    return None


def auto_reason(pair, path, peers, nodes, links, hip):
    """Why ``auto`` chose this cross-card pair's path, for the receipt."""
    src, dst = pair
    both = peers.get((src, dst), False) and peers.get((dst, src), False)
    known = sorted({int(n) for n in (nodes or {}).values()
                    if n is not None and int(n) >= 0})
    kind = (links or {}).get((src, dst), {}).get("type")
    name = {"xgmi": "an xgmi link", "nvlink": "NVLink (direct or through NVSwitch)"}
    host = "; HIP takes the pinned host route" if path == "host" else ""
    if not both:
        return f"peer access is missing in at least one direction{host}"
    if not spans_numa_nodes(nodes):
        return "peer access in both directions"
    if path == "peer":
        return (f"{name.get(kind, kind)} joins this pair, so it stays peer although "
                f"the cards span NUMA nodes {known}")
    return f"cards span NUMA nodes {known}{_no_link_reason(pair, links, hip)}{host}"


def _no_link_reason(pair, links, hip):
    """Why no direct link kept a staged pair peer: absent, unreadable, or one way.

    An NVML error comes back as type "unknown"; saying "no NVLink joins this
    pair" for it would state as a fact what was never read.
    """
    if links is None:
        return ""
    direct = DIRECT_LINK[bool(hip)]
    label = {"xgmi": "xgmi link", "nvlink": "NVLink"}[direct]
    kinds = [links.get(pair, {}).get("type")]
    if not hip:
        kinds.append(links.get(pair[::-1], {}).get("type"))
    if "unknown" in kinds:
        return f"; {label} state unreadable for this pair"
    if direct in kinds:
        return f"; {label} is read in one direction only"
    name = {"xgmi": "xgmi link", "nvlink": "NVLink (direct or through NVSwitch)"}[direct]
    return f"; no {name} joins this pair"


def _gil_enabled_now():
    from woof.free_threading import gil_enabled
    return gil_enabled()


def rank_placements(devices):
    """Per rank: the host CPUs its thread runs on, from the card's own locality.

    THE BREAKAGE THIS PREVENTS: on a two-socket box the rank threads and the
    pinned buffers they fill floated across sockets (measured on a 4 x RTX
    PRO 6000 box: rank threads seen on NUMA node 2 while cards 0-2 sit on
    node 0), so every launch, readback and pinned copy for a card crossed the
    socket link.  Each rank's thread is bound to the CPUs sysfs lists as local
    to its card, intersected with what this process may use.

    Nothing is bound on a one-node box or when the firmware reports no
    locality (``numa_node`` -1 is "unknown", never node 0); the receipt says
    which.  Binding changes where host code runs, never what it computes.
    """
    rows = [dict(card=int(dev), numa_node=None, cpus=None, applied=False,
                 reason=None) for dev in devices]
    if not sys.platform.startswith("linux") or not hasattr(os, "sched_setaffinity"):
        for row in rows:
            row["reason"] = "thread CPU affinity is unavailable on this platform"
        return rows
    from tilestream import node_probe
    try:
        local = {int(item["device"]): item for item in node_probe.gpu_affinity()}
        allowed = set(os.sched_getaffinity(0))
    except Exception as exc:  # locality is advice; an unreadable probe binds nothing
        for row in rows:
            row["reason"] = f"card locality could not be read: {exc}"
        return rows
    for row in rows:
        item = local.get(row["card"])
        if item is None:
            row["reason"] = "card absent from the locality probe; left unbound"
            continue
        row["numa_node"] = item["numa_node"]
        if not item["binding_required"]:
            row["reason"] = "one NUMA node, or no locality reported; left unbound"
            continue
        cpus = sorted(allowed.intersection(item["local_cpus"] or ()))
        if not cpus:
            row["reason"] = "no card-local CPU is allowed to this process; left unbound"
            continue
        row["cpus"] = cpus
    return rows


_GIL_NOTICE_GIVEN = False


def _gil_notice(ranks, report):
    """Say once per process that rank threads are taking turns."""
    global _GIL_NOTICE_GIVEN
    if ranks < 2 or not report["gil_enabled"] or _GIL_NOTICE_GIVEN:
        return
    _GIL_NOTICE_GIVEN = True
    if report["free_threaded_build"]:
        why = ("this free-threaded Python re-enabled its interpreter lock "
               "(PYTHON_GIL=%s); start it with PYTHON_GIL=0"
               % (report["python_gil_env"] or "unset, and an extension import"))
    else:
        why = ("Python %s is a GIL build; run under a free-threaded "
               "python3.14t to step the cards at once (install.sh and "
               "install.ps1 make .venv on it by default; woof doctor "
               "prints the steps)" % report["python"])
    print(f"[devices] {ranks} rank threads share one interpreter lock, so the "
          f"cards take turns on the host: {why}", file=sys.stderr, flush=True)


class _RankStepTiming:
    """Sample the normal asynchronous schedule with same-device clocks."""

    def __init__(self, step, ranks):
        self.step = step
        self.ranks = [{} for _ in range(ranks)]
        self.seams = []
        self.dispatch_seconds = self.wait_seconds = self.issue_seconds = 0.0

    @staticmethod
    def mark(stream):
        import cupy as cp

        event = cp.cuda.Event()
        event.record(stream)
        return event

    def report(self, devices):
        import cupy as cp

        ranks = []
        for device, row in zip(devices, self.ranks):
            with cp.cuda.Device(device):
                ready = row["halo_ready"]
                if not ready.done:
                    return None
                ranks.append({
                    "card": device,
                    "launch_ms": 1000 * row["launch_seconds"],
                    "launch_cpu_ms": 1000 * row["launch_cpu_seconds"],
                    "step_stream_ms": cp.cuda.get_elapsed_time(row["start"], row["end"]),
                    "halo_wait_ms": cp.cuda.get_elapsed_time(row["end"], ready),
                })
        seams = []
        for src, dst, transport, device, phase, start, end in self.seams:
            with cp.cuda.Device(device):
                seams.append({"src_dev": src, "dst_dev": dst, "actual": transport,
                              "phase": phase, "ms": cp.cuda.get_elapsed_time(start, end)})
        return {"step": self.step, "ranks": ranks, "seams": seams,
                "host_dispatch_ms": 1000 * self.dispatch_seconds,
                "host_wait_for_ranks_ms": 1000 * self.wait_seconds,
                "host_exchange_issue_ms": 1000 * self.issue_seconds}


class RankedRun(multigpu.MultiGPUDomain):
    """A rank stays resident; host transfers occur only at an exposed seam."""
    ranked = True
    #: [devices] hosts (EXPERIMENTAL) is off unless the constructor names
    #: several hosts. A run built without it (every one-machine run, and a run
    #: assembled field by field) reads these defaults, so the one-machine paths
    #: never touch host-only state. Without them, reading members on such a run
    #: raised AttributeError: 'RankedRun' object has no attribute 'hosts'.
    hosts = None
    _crosshost = None
    #: Set by :meth:`setup_changed`; the next sweep gathers the setup again.
    _setup_stale = False

    def __init__(self, store, cfg, *, options, scalars, geography, template,
                 clock=None, seam="zeros", boundaries=None,
                 check_geography=True, step_mode="threads", halo=None,
                 nest_hook=None, snapshot_limits=None, mynn_column_chunks=None,
                 _unsafe_short_halo=False, global_keys=(), ready_ranks=None):
        from woof.core.devices import validate_ranked_physics
        validate_ranked_physics(cfg)
        import cupy as cp
        from woof.core import streaming
        from woof.core.adaptive_clock import maximum_map_factor

        if step_mode not in ("threads", "sequential"):
            raise RankedRunError(f"unknown ranked step mode {step_mode!r}")
        self.cfg = cfg
        #: The split this run was cut by; a moved nest is cut by it again.
        self.options = options
        self.step_mode = step_mode
        self._step_timings = [] if os.environ.get("WOOF_RANK_TIMING") == "1" else None
        self.nz, self.ny, self.nx = int(cfg.nz), int(cfg.ny), int(cfg.nx)
        self.devices = list(options.device_ids())
        self.ngpu = self.nbuffers = len(self.devices)
        # [devices] hosts (EXPERIMENTAL): this process builds and steps only
        # its own host's ranks.  Everything below runs on LOCAL rank lists
        # (devices, specs, tiles, streams); ``global_ranks`` maps a local
        # rank to its domain rank, and the domain's slab plan and seam list
        # stay whole in ``all_specs`` and ``global_seams``.  Without hosts
        # the two numberings are the same and nothing below changes.
        self.hosts = getattr(options, "hosts", None) or None
        self.global_count = len(self.devices)
        self.global_ranks = list(range(self.global_count))
        self._crosshost = None
        if self.hosts:
            from woof.core import multihost
            if multihost.session() is None:
                raise RankedRunError(
                    "[devices] hosts names several machines, but this process "
                    "joined no multi-host session; the run must start from the "
                    "prepared forecast runner on the first host")
            self.global_ranks = list(options.local_ranks())
            every = self.devices
            self.devices = [every[g] for g in self.global_ranks]
            self.ngpu = self.nbuffers = len(self.devices)
            if step_mode != "threads":
                raise RankedRunError("[devices] hosts needs the threads step mode: the "
                                     "hosts meet inside each step")
            if nest_hook is not None or ready_ranks is not None:
                raise RankedRunError("[devices] hosts runs one domain; a nest on several "
                                     "hosts is not built")
            if int(getattr(cfg, "ifire", 0) or 0) or getattr(cfg, "chem_sets", ""):
                # The fire grid and the smoke ledger are joined through the
                # host store inside every step (_exchange_fire, the smoke
                # ledger), which only one host's ranks reach.
                raise RankedRunError("[devices] hosts: fire and chemistry join their "
                                     "fields through one host's store each step; not built "
                                     "across hosts")
            for name, values in (("snapshot_limits", snapshot_limits),
                                 ("mynn_column_chunks", mynn_column_chunks)):
                if values is not None and len(values) == self.global_count:
                    values = [values[g] for g in self.global_ranks]
                    if name == "snapshot_limits":
                        snapshot_limits = values
                    else:
                        mynn_column_chunks = values
        from woof.free_threading import host_threads_report
        self.host_threads = host_threads_report()
        _gil_notice(self.ngpu, self.host_threads)
        self.placements = rank_placements(self.devices)
        from woof.core.devices_memory import FRAME_SNAPSHOT_LIMIT_BYTES
        self._snapshot_limit = FRAME_SNAPSHOT_LIMIT_BYTES
        if snapshot_limits is None:
            snapshot_limits = [self._snapshot_limit] * self.ngpu
        if (len(snapshot_limits) != self.ngpu
                or any(isinstance(value, bool) or not isinstance(value, int)
                       or value < 0 for value in snapshot_limits)):
            raise RankedRunError(
                "frame snapshot limits must give one non-negative byte count "
                "per rank; otherwise output allocation could exceed admission")
        self._snapshot_limits = tuple(snapshot_limits)
        if mynn_column_chunks is None:
            mynn_column_chunks = (None,) * self.ngpu
        if (len(mynn_column_chunks) != self.ngpu
                or any(value is not None and (type(value) is not int or value < 1)
                       for value in mynn_column_chunks)):
            raise RankedRunError(
                "MYNN widths must give one positive column count or None per "
                "rank; otherwise scratch allocation could differ from admission")
        self._mynn_column_chunks = list(mynn_column_chunks)
        self.grid = options.resolved_grid(self.nx, self.ny)
        self.periodic_x, self.periodic_y = streaming._periodic_axes(cfg)
        self.periodic = self.periodic_x and self.periodic_y
        # The ranks refresh the halo between RK stages when they step on
        # their own threads (tilestream.stage_exchange), so the halo covers one
        # stage instead of the whole step; one thread stepping the ranks in
        # turn cannot meet between stages and keeps the whole-step halo.
        from tilestream import stage_exchange as _stage_exchange
        self._stage_exchange_on = (step_mode == "threads"
                                   and _stage_exchange.refusal(cfg) is None)
        self._stage = None
        self._stage_report = None
        need = streaming.ranked_halo(
            cfg, max_map_factor=maximum_map_factor(geography=geography),
            stage_exchange=self._stage_exchange_on)
        self.halo = need if halo is None else int(halo)
        if self.halo < need and not _unsafe_short_halo:
            raise RankedRunError(
                f"ranked halo {self.halo} is below required halo {need}; "
                "seam fiction would reach owned forecast cells")
        self.specs = streaming.ranked_specs(cfg, options, halo=self.halo)
        if ready_ranks is not None and (
                nest_hook is None or len(ready_ranks) != self.ngpu):
            raise RankedRunError("spawn must supply one initialized slab per nest rank")
        spec.validate_plan(self.specs, self.ny, self.nx)
        multigpu.validate_forced_plan(cfg, self.specs, self.halo, boundaries,
                                      enforce_halo=not _unsafe_short_halo,
                                      nest_forcing=nest_hook is not None,
                                      stage_exchange=self._stage_exchange_on)
        self.seams = multigpu.seam_plan(self.specs, self.halo)
        if self.hosts:
            # The domain's plan stays whole; this host keeps its own slabs and
            # the seams between them, renumbered to local ranks.
            local_of = {g: l for l, g in enumerate(self.global_ranks)}
            self.all_specs = list(self.specs)
            self.global_seams = list(self.seams)
            self.phase_ids = sorted({int(s.phase) for s in self.global_seams})
            self.specs = [self.all_specs[g] for g in self.global_ranks]
            self.seams = [replace(s, src_gpu=local_of[s.src_gpu], dst_gpu=local_of[s.dst_gpu])
                          for s in self.global_seams
                          if s.src_gpu in local_of and s.dst_gpu in local_of]
        self.boundaries = boundaries
        self._boundary_clock = clock
        # The caller owns source waits and clock changes. Resolve the first
        # interval before a rank constructor can wrap those exceptions.
        self._require_boundary_interval(float(scalars.get("elapsed_seconds", 0.0)))
        self.transport = options.transport
        available = cp.cuda.runtime.getDeviceCount()
        if any(d < 0 or d >= available for d in self.devices):
            raise RankedRunError(f"rank cards {self.devices} exceed {available} available cards")
        peers = multigpu.peer_access_matrix(self.devices)
        self._peers = peers
        self._card_nodes = {row["card"]: row["numa_node"] for row in self.placements}
        self._hip = bool(cp.cuda.runtime.is_hip)
        links = link_facts(self.devices, self.transport, self._card_nodes, self._hip)
        self._paths = choose_transports(self.devices, self.transport, peers,
                                        nodes=self._card_nodes, links=links,
                                        hip=self._hip)
        self._links = links
        original_inventory = streaming.streamed_store_inventory()
        self.global_keys = tuple(global_keys)
        if not self.global_keys:
            # The 0-d domain-owned carriers when the caller names none
            # (see tilestream.driver.TiledRun).
            from tilestream.global_inventory import global_keys as _owned
            self.global_keys = tuple(key for key in _owned(store)
                                     if getattr(store[key], "ndim", 1) == 0)
        if self.global_keys:
            from tilestream.global_inventory import global_keys as domain_global_keys
            if set(self.global_keys) != set(domain_global_keys(store)):
                raise RankedRunError("ranked global carriers must match their single domain owners")
        def rank_inventory(state, names=None):
            return {key: value for key, value in original_inventory(state, names).items()
                    if key not in self.global_keys}
        self.inventory_fn = rank_inventory
        self.volatile_inventory = True
        self._home = store
        self.scalars = scalars
        self._clock = dict(scalars)
        self.geography_fields = list(geography)
        self._window_geography = geography
        self.sub_cfgs = [harness.tile_config(cfg, s.cnx, s.cny) for s in self.specs]
        self.tile_cfg = self.sub_cfgs[0]
        self.tiles = self.states = []
        self.compute_streams, self.copy_streams, self.unpack_streams = [], [], []
        if nest_hook is not None and boundaries is not None:
            raise RankedRunError("a nested ranked domain takes its forcing from its "
                                 "parent each parent step; it cannot also carry "
                                 "tabulated lateral boundaries")
        tables = None if boundaries is None else streaming.tile_boundary_tables(
            boundaries, self.specs, seam=seam)
        hook = None if tables is None else streaming.make_tile_hook(
            tables, domain_state=None, external_clock=clock)
        # A NEST's slab forcing is windowed out of the rolling tables its
        # coupler's FORCE attaches to the nest's own state, and the first
        # FORCE comes after this constructor (the executor guarantees FORCE
        # before the nest's first STEP).  So the hook runs at each slab's
        # first step instead of here (``_step_rank``); after that the
        # launch-time reload keeps the slab current, as on the [tiles] road.
        self._nest_hook = nest_hook
        self._nest_attached = [False] * len(self.devices)
        flags = driver.geography_scalars(geography)
        # Where the time before step 1 goes, per rank: the buffer build and
        # the two gathers.  The startup profile had 84-92 s of
        # idle cards here on HRRR's lattice and could not say in what.
        self.build_report = []
        for rank, dev in enumerate(self.devices):
            try:
                with cp.cuda.Device(dev):
                    t_build = time.perf_counter()
                    if ready_ranks is None:
                        factory = streaming.prepared_tile_state_factory(
                            template, cfg, tables0=None if tables is None else tables[rank])
                        tile = factory(self.sub_cfgs[rank])
                    else:
                        tile = ready_ranks[rank]
                        expected = (self.nz, self.specs[rank].cny, self.specs[rank].cnx)
                        if tile.thp.shape != expected or tile.thp.device.id != dev:
                            raise RankedRunError(
                                f"spawn slab must have mass shape {expected} on card {dev}")
                    self.tiles.append(tile)
                    t_build = time.perf_counter() - t_build
                    if int(cfg.bl_pbl_physics) == 5:
                        from woof.core.mynn_pbl_scratch import (
                            bind_mynn_rank_chunk, resolve_mynn_tile_column_chunk)
                        chunk = self._mynn_column_chunks[rank]
                        if chunk is None:
                            chunk = resolve_mynn_tile_column_chunk(int(cfg.nz))
                        self._mynn_column_chunks[rank] = bind_mynn_rank_chunk(
                            tile, self.sub_cfgs[rank], chunk)
                    compute = cp.cuda.Stream(non_blocking=True)
                    self.compute_streams.append(compute)
                    self.copy_streams.append(cp.cuda.Stream(non_blocking=True))
                    self.unpack_streams.append(cp.cuda.Stream(non_blocking=True))
                    # Constructor setup uploads on the default stream.
                    cp.cuda.runtime.deviceSynchronize()
                    t_gather = time.perf_counter()
                    driver._pin_scheme_geography(tile)
                    with compute:
                        if ready_ranks is None:
                            gather.gather_tile(geography, tile, self.specs[rank], compute,
                                               inventory_fn=driver.geography_inventory, nz=self.nz)
                        for key, value in flags.items():
                            setattr(tile, key, value)
                        if check_geography and rank == 0:
                            driver.assert_geography_gathered(tile, keys=self.geography_fields)
                        if hook is not None:
                            hook(tile, self.specs[rank], rank, compute)
                        if ready_ranks is None:
                            gather.gather_tile(store, tile, self.specs[rank], compute,
                                               inventory_fn=self.inventory_fn, nz=self.nz)
                        from tilestream.sfire import configure_tile
                        configure_tile(tile, self.specs[rank])
                        physics.set_carrier_scalars(tile, self._clock)
                    compute.synchronize()
                    t_gather = time.perf_counter() - t_gather
                    self.build_report.append(dict(
                        rank=rank, card=int(dev), buffer_seconds=round(t_build, 2),
                        gather_seconds=round(t_gather, 2)))
                    print(f"[devices] rank {rank} card {dev}: buffer built in "
                          f"{t_build:.1f} s, gathered in {t_gather:.1f} s")
            except BaseException as exc:
                self._drain_after_error()
                raise RankedRunError(
                    f"rank {rank} card {dev} build failed: {exc}") from exc
        # Each rank's inventory is taken on that rank's card: an inventory
        # member may launch work (chem history diagnostics refresh their
        # buffers), and card 0 is current here.  Without this, fire smoke
        # on two cards with no peer path failed to build ("Peer access is
        # unavailable", MULTICARD-CHECK 2026-10-08).
        self.arrays = []
        for dev, tile in zip(self.devices, self.tiles):
            with cp.cuda.Device(dev):
                self.arrays.append(self.inventory_fn(tile))
        self.names = list(self.arrays[0])
        for rank, arrays in enumerate(self.arrays):
            expected_names = set(store) - set(self.global_keys)
            if set(arrays) != expected_names:
                raise RankedRunError(f"rank {rank} inventory differs from host store: "
                                     f"{sorted(set(arrays) ^ expected_names)}")
            if any(a.device.id != self.devices[rank] for a in arrays.values()):
                raise RankedRunError(f"rank {rank} allocated carriers on the wrong card")
        # Template vertical setup may use CuPy's cross-device copy path,
        # which can enable peer access. Resolve the measured seam transport
        # only after those construction copies have drained.
        for (src, dst), path in self._paths.items():
            if path == "staged":
                with cp.cuda.Device(src):
                    try:
                        cp.cuda.runtime.deviceDisablePeerAccess(dst)
                    except cp.cuda.runtime.CUDARuntimeError as exc:
                        if exc.status != 705:  # cudaErrorPeerAccessNotEnabled
                            raise
            if path == "peer":
                with cp.cuda.Device(src):
                    try:
                        cp.cuda.runtime.deviceEnablePeerAccess(dst)
                    except cp.cuda.runtime.CUDARuntimeError as exc:
                        if exc.status != 704:  # cudaErrorPeerAccessAlreadyEnabled
                            raise
        self.smoke_ledger = None
        from tilestream.sfire_smoke import accepts, ranked_accepts, RankedSmokeLedger
        if cfg.chem_sets and not accepts(cfg) and ranked_accepts(cfg):
            self.smoke_ledger = RankedSmokeLedger(self)
        self.fire_names = tuple(name for name in self.names
                               if name.startswith(("fire/", "driver/fire_tendencies/")))
        # diag/chem/... are output-only buffers (aliases of state carriers,
        # or per-column products a frame evaluates on each rank over its whole
        # window and reads interior-only), so no seam carries them.
        self.exchange_names = [name for name in self.names if name not in self.fire_names
                               and not name.startswith("diag/chem/")]
        # Carriers no rank reads in its halo before rewriting them there stay
        # off the seam (tilestream.seam_carriers says which, and why).
        from tilestream.seam_carriers import seam_carriers
        kept = seam_carriers(cfg, self.exchange_names)
        self._seam_left_out = len(self.exchange_names) - len(kept)
        self.exchange_names = kept
        self._build_channels()
        if self._stage_exchange_on:
            self._stage = _stage_exchange.StageExchange(self)
        self._streams = self.compute_streams
        self.observer = None
        self.post_step_hook = streaming.refl_handoff_hook(dry_history_temperature=True)
        self._closed = self._ahead = self._exposed = False
        # The output road (see download()): which store keys already hold
        # this generation, the in-flight frame download, the per-rank
        # streams it runs on, the callables that release borrowed views of
        # the store before anything writes it again, and the receipt.
        self._fresh = set(store) if ready_ranks is not None else set()
        # Members a frame download copied this generation.  The history
        # writer may still borrow their store views; nothing else can, once
        # this generation's first download has run the store guards.
        self._downloaded = set()
        self._downloads = []
        self._generation = 0
        self._guarded_generation = -1
        self._frame_streams = None
        self._frame_snapshots = [{} for _ in self.devices]
        self._snapshot_done = [None for _ in self.devices]
        from woof.core.devices_memory import (FRAME_SNAPSHOT_LIMIT_BYTES,
                                               frame_snapshot_budget)
        self._snapshot_limit = FRAME_SNAPSHOT_LIMIT_BYTES
        # Admission and allocation use the same whole-rank policy.  An
        # oversized carrier inventory takes direct DMA even when a frame
        # requests a small subset, so admission may safely price no snapshot.
        self._snapshot_budgets = [frame_snapshot_budget(cfg)
                                  for cfg in self.sub_cfgs]
        self._store_guards = []
        self.output_report = dict(full_drains=0, full_drain_seconds=0.0,
                                  window_reads=0, window_read_bytes=0,
                                  window_read_seconds=0.0,
                                  exact_force_round_trips=0,
                                  full_gathers=0, full_gather_issue_seconds=0.0,
                                  full_gather_device_seconds=0.0, frame_downloads=0,
                                  frame_download_bytes=0, frame_issue_seconds=[],
                                  frame_wait_seconds=[], scratch_zeroes=0,
                                  frame_snapshot_bytes=0, fallback_downloads=0)
        self._caller_events = {}
        self._gather_timing = []
        # Each rank's radiation call computes its owned columns and takes
        # the halo from its neighbours (tilestream.radiation_halo); None
        # where that does not apply (sequential steps, other adapters).
        self._radiation_halo = radiation_halo.for_run(self)
        self._jobs = [Queue() for _ in self.tiles]
        self._done = Queue()
        # id(caller's step ledger) -> (that ledger, one ledger per rank);
        # see _rank_health_ledgers.
        self._health = {}
        self._workers = [Thread(target=self._worker, args=(rank,),
                                name=f"rank-{rank}-card-{dev}", daemon=True)
                         for rank, dev in enumerate(self.devices)]
        try:
            for rank, worker in enumerate(self._workers):
                worker.start()
        except BaseException as exc:
            self._drain_after_error()
            for jobs, worker in zip(self._jobs, self._workers):
                if worker.is_alive():
                    jobs.put(None)
            for worker in self._workers:
                if worker.ident is not None:
                    worker.join()
            self._closed = True
            self._release_owners()
            raise RankedRunError(
                f"rank {rank} card {self.devices[rank]} worker startup failed: {exc}") from exc

    def _build_channels(self):
        self.channels = []
        for seam in self.seams:
            src, dst = seam.src_gpu, seam.dst_gpu
            bands, size = multigpu._bands(seam, self.arrays[src], self.arrays[dst],
                self.nz, self.specs[src], self.specs[dst], self.exchange_names)
            self.channels.append(multigpu._SeamChannel(seam, self.devices[src],
                self.devices[dst], bands, size, self._paths[(self.devices[src], self.devices[dst])]))
        # On several hosts the rounds are the domain's, so a host whose own
        # slabs share no seam still takes part in every round in order.
        phases = (self.phase_ids if self.hosts
                  else sorted({c.seam.phase for c in self.channels}))
        self.channel_phases = [[(k, ch) for k, ch in enumerate(self.channels)
                                if ch.seam.phase == phase]
                               for phase in phases]
        self._events = None
        self._seam_bytes = sum(ch.nbytes for ch in self.channels)
        self._transfers_per_exchange = sum(ch.n_transfers_packed for ch in self.channels)
        if self.hosts:
            from tilestream.crosshost import CrossHostSeams
            self._crosshost = CrossHostSeams(self, "step")
            self._crosshost.build(self.arrays, self.exchange_names, "ctl")
            self._seam_bytes += sum(h.nbytes for h in self._crosshost.halves
                                    if h.role == "send")

    def transport_report(self):
        across = self.transport == "auto" and spans_numa_nodes(self._card_nodes)
        nodes = sorted({int(n) for n in self._card_nodes.values()
                        if n is not None and int(n) >= 0})
        link_key = "hip_link" if self._hip else "nvml_link"
        # auto_staged_reason keeps its 3.0.11 text and key; auto_reason says
        # for every cross-card auto pair why its path was chosen.
        return [dict(src_dev=src, dst_dev=dst, requested=self.transport,
                     can_access_peer=bool(self._peers.get((src, dst), False)),
                     actual=path, transfer_legs=2 if path == "host" else 1,
                     host_legs=(2 if path == "host" else 1 if path == "staged" else 0),
                     **({link_key: self._links.get((src, dst))} if self._links is not None else {}),
                     **({"auto_staged_reason": f"cards span NUMA nodes {nodes}"}
                        if across and src != dst and path in ("staged", "host") else {}),
                     **({"auto_reason": auto_reason((src, dst), path, self._peers,
                                                    self._card_nodes, self._links, self._hip)}
                        if self.transport == "auto" and src != dst else {}))
                for (src, dst), path in sorted(self._paths.items())]

    def devices_report(self):
        return dict(ranks=self.ngpu, grid=list(self.grid), devices=list(self.devices),
                    halo=self.halo, rank_shapes=[[s.cny, s.cnx] for s in self.specs],
                    build=[dict(row) for row in getattr(self, "build_report", ())],
                    mynn_column_chunks=list(self._mynn_column_chunks),
                    host_threads=dict(self.host_threads,
                                      gil_enabled_now=_gil_enabled_now()),
                    rank_placements=[dict(row) for row in self.placements],
                    seam_bytes_per_exchange=self._seam_bytes,
                    transfers_per_exchange=self._transfers_per_exchange,
                    seam_carriers=len(self.exchange_names),
                    seam_carriers_left_out=self._seam_left_out,
                    stage_seam=(self._stage_report if self._stage is None
                                else self._stage.report()),
                    transport=self.transport_report(),
                    **({} if not self.hosts else {"hosts": self._hosts_report()}))

    def _hosts_report(self):
        """[devices] hosts: where this host's ranks are and what crossed hosts."""
        from woof.core import multihost
        session = multihost.session()
        return dict(experimental=True, global_ranks=list(self.global_ranks),
                    ranks=self.global_count,
                    post_step_seams=(None if self._crosshost is None
                                     else self._crosshost.report()),
                    session=None if session is None else session.receipt())

    def ranked_timing_report(self):
        """Read completed event clocks without draining or synchronizing ranks."""
        if self._step_timings is None:
            return None
        rows = [sample.report(self.devices) for sample in self._step_timings]
        return {"samples": [row for row in rows if row is not None],
                "pending": rows.count(None)}

    def _worker(self, rank):
        placement = self.placements[rank]
        if placement["cpus"]:
            try:
                os.sched_setaffinity(0, placement["cpus"])
                placement["applied"] = True
            except OSError as exc:
                placement["reason"] = f"binding refused by the kernel: {exc}"
        from woof.core import health_ledger
        from woof.core.radiation_columns import rank_halo
        from woof.ingest.lateral_bc import recording_hydrometeor_ring
        halos = getattr(self, "_radiation_halo", None)
        while True:
            job = self._jobs[rank].get()
            if job is None:
                return
            ledger, ring, job = job
            try:
                # The executor's ledger is a ContextVar set on ITS thread for
                # the step; this persistent thread never sees it, so the
                # rank's own ledger travels with each job.  So does the
                # forecast's record of what its edges served (ring).
                halo = None if halos is None else halos.ranks[rank]
                with health_ledger.deferring(ledger), rank_halo(halo), \
                        recording_hydrometeor_ring(ring):
                    self._step_rank(rank, *job)
            except BaseException as exc:
                if self._stage is not None:
                    # The other ranks may be waiting at a stage seam for this
                    # one; they raise instead of waiting forever.
                    self._stage.abort()
                if halos is not None:
                    # Ranks waiting at the radiation exchange would wait
                    # for this one forever.
                    halos.abort()
                self._done.put((rank, exc))
            else:
                self._done.put((rank, None))

    def _rank_health_ledgers(self):
        """The ledger each rank's scheme health sites record into this sweep.

        BREAKAGE PREVENTED: the forecast executor wraps the domain step in
        ``health_ledger.deferring(step_ledger)``, a ContextVar on the caller's
        thread.  The rank workers are persistent threads started in the
        constructor, so every scheme site on a rank found no ledger and took
        its immediate read: a blocking device-to-host copy that drains the
        rank's compute stream.  Measured on two ranks of a 3 km HRRR-route
        forecast, 8 of them per rank on an ordinary step and 35 on a
        radiation step, while the executor's drain found nothing recorded,
        and a rank's refusal reached the caller as a RankedRunError the
        nested health recovery does not answer.

        One ledger per rank, built on the rank's card and pinned to its
        compute stream, attached to the caller's ledger, which drains them
        with its own at the step drain and at every output, checkpoint and
        final boundary.  Kept on this run, not shared, so concurrent ensemble
        members (each with its own run and step ledger) stay apart.  No
        caller ledger (health debug mode, a harness outside the executor)
        keeps the immediate reads, as on one card.
        """
        from woof.core import health_ledger
        parent = health_ledger.active()
        if parent is None:
            return [None] * len(self.tiles)
        held = self._health.get(id(parent))
        if held is not None and held[0] is parent:
            return held[1]
        # A new caller ledger: a retried leg, or a later run stepping this
        # domain.  The forecast executor drains the previous one in its
        # final ``finally`` (woof/core/model.py), so the previous rank
        # ledgers hold no flag it was not offered.  Kept, they would hold
        # that ledger and, after a refusal, the refusing sites' describing
        # closures until close().
        self._forget_rank_health()
        import cupy as cp
        ledgers = []
        for rank, dev in enumerate(self.devices):
            stream = self.compute_streams[rank]
            # Zeroed on the compute stream the records will follow.
            with cp.cuda.Device(dev), stream:
                ledger = health_ledger.HealthLedger(
                    label=f"rank {rank} card {dev}", stream=stream)
            parent.attach(ledger)
            ledgers.append(ledger)
        self._health[id(parent)] = (parent, ledgers)
        return ledgers

    def _drain_rank_health(self):
        """Drain every attached rank health ledger before exposing host state."""
        if not self._health:
            return
        failure = None
        for _parent, ledgers in self._health.values():
            for ledger in ledgers:
                try:
                    ledger.drain()
                except BaseException as error:  # noqa: BLE001 - re-raised below
                    if failure is None:
                        failure = error
        if failure is not None:
            raise failure

    def _forget_rank_health(self):
        """Detach every rank ledger from its caller ledger and release it.

        Only this run's entries: an ensemble member's rank ledgers live on
        its own run, so another member's are never touched.
        """
        for parent, ledgers in self._health.values():
            for ledger in ledgers:
                parent.detach(ledger)
                ledger.discard()
        self._health = {}

    def _require_boundary_interval(self, elapsed):
        """Seal the current forcing interval before dispatching any rank.

        Later intervals stay lazy. A source failure or a clock change must
        reach the forecast controller unchanged, before any rank steps, so
        it can checkpoint or retry the sealed preparation as appropriate.
        """
        boundaries = self.boundaries
        if (boundaries is not None
                and getattr(boundaries.intervals, "bounds", None) is not None):
            clock = self._boundary_clock
            boundaries.interval_at(float(elapsed if clock is None
                                         else clock.elapsed_seconds))

    def _step_rank(self, rank, kwargs, control, step_function=None, timing=None):
        import cupy as cp
        from woof.core import dycore
        with cp.cuda.Device(self.devices[rank]), self.compute_streams[rank]:
            if timing is not None:
                started = perf_counter()
                cpu_started = time.thread_time()
                timing["start"] = _RankStepTiming.mark(self.compute_streams[rank])
            tile = self.tiles[rank]
            physics.set_carrier_scalars(tile, self._clock)
            if getattr(self.cfg, "diag_print", 0):
                from woof.core.misc_diag_print import begin_rank
                begin_rank(tile, self.specs[rank])
            if self._nest_hook is not None and not self._nest_attached[rank]:
                self._nest_hook(tile, self.specs[rank], rank, self.compute_streams[rank])
                self._nest_attached[rank] = True
            if control is not None:
                control.apply(tile)
            stochastic = getattr(self, "_ensemble_stochastic_lease", None)
            if stochastic is not None:
                stochastic.bind_window(tile, self.sub_cfgs[rank], self.specs[rank], rank,
                                       stream=self.compute_streams[rank])
            dycore.set_wrf_cfl_tile_window(self.cfg.grid_id, self.specs[rank])
            function = dycore.step if step_function is None else step_function
            if self._stage is None:
                function(tile, self.sub_cfgs[rank], **kwargs)
            else:
                stage = self._stage
                with dycore.stage_boundaries(lambda state, istage: stage.exchange(rank)):
                    function(tile, self.sub_cfgs[rank], **kwargs)
            dycore.finish_wrf_cfl_tile(self.cfg.grid_id)
            if self.observer is not None:
                # The domain rank: a fold's rows are the domain's, one per rank.
                self.observer(tile, self.specs[rank],
                              self.global_ranks[rank] if self.hosts else rank,
                              self.compute_streams[rank])
            self.post_step_hook(tile, self.specs[rank], rank, self.compute_streams[rank])
            if timing is not None:
                timing["end"] = _RankStepTiming.mark(self.compute_streams[rank])
                timing["launch_cpu_seconds"] = time.thread_time() - cpu_started
                timing["launch_seconds"] = perf_counter() - started

    def _require_open(self):
        if self._closed:
            raise RankedRunError("ranked run is closed; resident ranks were released")

    @property
    def closed(self):
        return self._closed

    @property
    def store(self):
        self._require_open()
        self.drain()
        return self._home

    def restart_only_members(self):
        """The domain's restart-only driver members, assembled from the slabs.

        One card writes ``radiation/o33d_grid`` (legacy RRTMG's retained
        ozone field, ``restart.RESTART_ONLY_DRIVER_SLOTS``) into every
        checkpoint.  No sweep carries it, because every radiation call
        rebuilds it, and each slab's adapter holds only its own window, so a
        split checkpoint had no such member and was not the one-card file.
        Each slab's owned window is copied here, on its compute stream after
        its last radiation call, into a page-locked domain array of its own
        (the checkpoint may publish after later steps).  A tree whose ozone
        owner is a swept device carrier already has the member in the store.
        """
        import cupy as cp
        import numpy as np
        from woof.io import restart
        key = "radiation/o33d_grid"
        if key in self._home:
            return {}
        # Read on the slab's own card and stream: a field just restored waits in
        # host memory and is uploaded here, and an upload on the default stream
        # can still be running when the compute stream copies it out.
        held = []
        for tile, dev, stream in zip(self.tiles, self.devices, self.compute_streams):
            with cp.cuda.Device(dev), stream:
                held.append(None if getattr(tile, "physics", None) is None
                            else restart.radiation_o33d_carrier(tile.physics))
        if all(field is None for field in held):
            return {}
        if any(field is None for field in held):
            raise RankedRunError(
                "only some slabs retain a legacy RRTMG ozone grid; a checkpoint "
                "would write part of the domain's radiation/o33d_grid from nothing")
        out = gather.pinned_empty((self.nz, self.ny, self.nx), np.float32)
        plans = []
        for rank, dev in enumerate(self.devices):
            stream = self.compute_streams[rank]
            with cp.cuda.Device(dev), stream:
                src = {key: cp.asarray(held[rank], dtype=cp.float32)}
                dst = {key: out}
                plan = gather.make_plan(src, dst, self.specs[rank], "scatter", nz=self.nz)
                plan.execute(src, dst, stream)
                plans.append(plan)
        self.sync_compute()
        if self.hosts:
            self._share_store(f"restart-only-{self._generation}", plans, [{key: out}])
        return {key: out}

    def restart_only_slots(self):
        """``{key: (shape, dtype)}`` of the restart-only members this run
        restores: legacy RRTMG's ozone grid when every slab's radiation keeps
        one and the store does not carry it.  Validation refuses a file member
        that is not named here, or not of this shape, before the store is
        written."""
        import numpy as np
        from woof.core.radiation_composition import legacy_radiation_adapter
        key = "radiation/o33d_grid"
        if key in self._home:
            return {}
        drivers = [getattr(tile, "physics", None) for tile in self.tiles]
        if not drivers or any(
                driver is None or getattr(driver, "o3rad", None) is not None
                or legacy_radiation_adapter(getattr(driver, "radiation_callable", None)) is None
                for driver in drivers):
            return {}
        return {key: ((self.nz, self.ny, self.nx), np.dtype(np.float32))}

    def install_restart_only_members(self, stored):
        """Give every slab its window of a checkpoint's restart-only members.

        The resident reader reattaches ``radiation/o33d_grid`` to the legacy
        RRTMG adapter as a host array; each slab's adapter takes its compute
        window of it the same way.  Without this a split run refused every
        one-card checkpoint of a legacy RRTMG run ("carries 1 members this
        store has no slot for"), and a checkpoint written after a resume and
        before the next radiation call would not carry the field it resumed.
        ``stored`` passed validation against :meth:`restart_only_slots`, so
        every slab keeps a legacy RRTMG adapter and the field has the
        domain's shape.
        """
        import cupy as cp
        import numpy as np
        key = "radiation/o33d_grid"
        if key not in stored:
            return
        source = gather.pinned_empty(np.shape(stored[key]), np.float32)
        np.copyto(source, np.asarray(stored[key], dtype=np.float32))
        for rank, (tile, dev) in enumerate(zip(self.tiles, self.devices)):
            adapter = tile.physics.radiation_callable
            sub = self.sub_cfgs[rank]
            stream = self.compute_streams[rank]
            with cp.cuda.Device(dev), stream:
                window = cp.empty((self.nz, sub.ny, sub.nx), dtype=cp.float32)
                src, dst = {key: source}, {key: window}
                gather.make_plan(src, dst, self.specs[rank], "gather",
                                 nz=self.nz).execute(src, dst, stream)
                host = cp.asnumpy(window, stream=stream)
                stream.synchronize()
            adapter._o33d_grid = np.ascontiguousarray(host)

    def checkpoint_store(self):
        """This generation's store, for a checkpoint that only READS it.

        :attr:`store` drains, and a drain first waits for every store guard,
        because it then hands the store out for WRITING.  At an hourly
        checkpoint the guard it waits for is the history frame of the same
        hour, still being written from borrowed store views: about 8 to 12 s
        of a 1 km run's checkpoint stall, measured on the 2026-10-04 CONUS
        run (8 x RTX 5090).  A checkpoint does not write the store, so when
        this generation's first frame download has already run the guards
        (the only views still borrowed are of members downloaded this
        generation) it needs no wait:

        * members already fresh this generation are in the store as is;
        * every other member is copied slab to store by the plan
          :meth:`drain` and :meth:`download` use, so the bytes are a drain's;
        * a downloaded member the slabs changed after its download (the
          history-interval ``UP_HELI_MAX`` reset) is borrowed by the frame
          and stale, so it is copied into a pinned array of its own and the
          store's copy is left to the frame.

        Returns ``{member: host array}``.  The slabs are not touched and the
        store is not handed out for writing, so the next sweep does not
        gather it back.  Every other case is :attr:`store`, unchanged.
        """
        import cupy as cp
        self._require_open()
        if (self._exposed or not self._ahead
                or self._guarded_generation != self._generation):
            return self.store
        self._await_download()
        self.sync_all()
        self._drain_rank_health()
        self.refresh_arrays()
        stale = [k for k in self._home if k in self._downloaded
                 and k not in self._fresh]
        rest = [k for k in self._home if k not in self._fresh
                and k not in self._downloaded]
        side = {k: gather.pinned_empty_like(self._home[k]) for k in stale}
        start = perf_counter()
        plans, store_of = [], []
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                for index, (names, dst_store) in enumerate(((rest, self._home), (stale, side))):
                    if not names:
                        continue
                    src = self.inventory_fn(self.tiles[rank], names)
                    dst = {name: dst_store[name] for name in names}
                    plan = gather.make_plan(src, dst, self.specs[rank],
                                            "scatter", nz=self.nz)
                    plan.execute(src, dst, self.compute_streams[rank])
                    plans.append(plan)
                    store_of.append(index)
        self.sync_compute()
        if self.hosts:
            self._share_store(f"checkpoint-{self._generation}", plans,
                              [self._home, side], store_of)
        self._fresh.update(rest)
        if not stale:
            self._ahead = False
        report = self.output_report
        report["checkpoint_snapshots"] = report.get("checkpoint_snapshots", 0) + 1
        report["checkpoint_snapshot_seconds"] = (
            report.get("checkpoint_snapshot_seconds", 0.0)
            + perf_counter() - start)
        return {**self._home, **side}

    def store_keys(self):
        """The host store's member names, WITHOUT draining it.

        ``key in run.store`` is a full drain on this road (every carrier of
        every slab copied to the host, and the whole store copied back before
        the next step), and the stepper asked it before every reflectivity
        step.  A membership question needs neither.
        """
        self._require_open()
        return self._home.keys()

    @property
    def raw_store(self):
        """The pinned host store as an object, for planning only.

        Nothing may read a member's VALUES through this: they are as fresh as
        the last :meth:`drain` or :meth:`download` that named them and no
        fresher.  It exists for what only needs keys, shapes and dtypes (the
        frame plan) and for the frame road, which reads the members it
        downloaded after waiting for that download.
        """
        self._require_open()
        return self._home

    def add_store_guard(self, guard):
        """Register a callable that must return before the store is written.

        The history writer borrows views of the store for the frame it is
        writing.  On this road the next sweep never writes the store, so the
        writer can keep them while the model steps on; the next write into
        the store (the next frame's download, a full drain) calls every guard
        first, which waits until the writer has released them.
        """
        if not any(g is guard or g == guard for g in self._store_guards):
            self._store_guards.append(guard)

    def _guard_store(self):
        for guard in list(self._store_guards):
            guard()

    def pending_downloads(self):
        """The frame downloads in flight now, as a value a reader can keep."""
        return tuple(self._downloads)

    def wait_downloads(self, downloads):
        """Block until ``downloads`` (from :meth:`pending_downloads`) land.

        Thread-safe: it touches only the events it was handed.  The frame's
        reader calls it on the writer thread, for the downloads its frame
        was issued behind and no others.
        """
        import cupy as cp
        start = perf_counter()
        for download in downloads:
            for dev, event in download["events"]:
                with cp.cuda.Device(dev):
                    event.synchronize()
            shared = download.get("shared")
            if shared is not None:
                # [devices] hosts: the other hosts' windows of this frame.
                shared.wait()
        waited = perf_counter() - start
        self.output_report["frame_wait_seconds"].append(round(waited, 6))
        return waited

    def _await_download(self):
        """Wait for every frame download in flight (stepping thread only)."""
        pending, self._downloads = self._downloads, []
        return self.wait_downloads(pending) if pending else 0.0

    def download(self, names):
        """Copy the named store members of every slab to the host, async.

        THE OUTPUT ROAD.  A history frame needs a few dozen members of a
        store that holds every carrier, and the store is only a mirror on
        this road: the slabs stay resident and the next step never reads it.
        So a frame does not :meth:`drain` (which copies every carrier of
        every slab to the host and marks the whole store to be copied back
        before the next step); it downloads the members it names:

        * each slab's owned interior of each member, by the same scatter
          plan :meth:`drain` uses, so the bytes that land are the bytes a
          drain would land;
        * into reusable device snapshots on the compute stream, after the
          step and halo exchange, so later kernels cannot change a frame;
        * from those snapshots on a frame stream per rank, while the next
          model step runs. Snapshot reuse waits for its previous host copy.

        Nothing here blocks the host.  :meth:`_await_download` (called by the
        frame's reader, on the writer thread, and before any other host use
        of the store) is the only wait.  Members already fresh this
        generation (an earlier download or a drain) are not copied again.
        Returns the list of members copied.
        """
        import cupy as cp
        self._require_open()
        start = perf_counter()
        names = [n for n in dict.fromkeys(names)
                 if n in self._home and n not in self.global_keys]
        if self._exposed or not self._ahead:
            # The store already holds this generation (a drain landed it, or
            # nothing stepped since), and an exposed store may carry a
            # consumer's write that the next sweep gathers: copying the
            # slabs over it would discard that write.
            return []
        names = [n for n in names if n not in self._fresh]
        if not names:
            return []
        if self._guarded_generation != self._generation:
            # The first download of a generation: any frame the writer still
            # holds views of must be written before these bytes land.  Later
            # downloads of the same generation write other members only.
            self._guard_store()
            self._guarded_generation = self._generation
        if self.hosts:
            # [devices] hosts: a frame share still sending this host's
            # windows of one of these members would send these bytes.
            self._await_frame_shares(names)
        # Event queries need the recording card current just like waits.
        # A caller can still be on card 0 while every rank uses other cards.
        pending = []
        for download in self._downloads:
            complete = True
            for dev, event in download["events"]:
                with cp.cuda.Device(dev):
                    if not event.done:
                        complete = False
                        break
            shared = download.get("shared")
            if complete and shared is not None and not shared.done:
                complete = False
            if not complete:
                pending.append(download)
        self._downloads = pending
        if self._frame_streams is None:
            self._frame_streams = []
            for dev in self.devices:
                with cp.cuda.Device(dev):
                    self._frame_streams.append(cp.cuda.Stream(non_blocking=True))
        events = []
        moved = 0
        captures = []
        plans = []
        # Queue every slab's capture before any host DMA. On one card,
        # pitched copies share a copy engine; a host transfer issued first
        # can otherwise delay a later slab's device capture and its step.
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                compute = self.compute_streams[rank]
                snapshot = self._frame_snapshots[rank]
                # A subsequent frame may reuse these device buffers only
                # after its previous DMA has stopped reading them. This is
                # distinct from the host store's writer-view guard.
                previous = self._snapshot_done[rank]
                if previous is not None:
                    compute.wait_event(previous)
                source = self.inventory_fn(self.tiles[rank], names)
                if any(not array.flags.c_contiguous for array in source.values()):
                    raise RankedRunError(
                        f"rank {rank} output source is not C-contiguous; a raw "
                        "snapshot copy would read different cells than the frame")
                needed = sum(array.nbytes for array in snapshot.values()) + sum(
                    array.nbytes for name, array in source.items() if name not in snapshot)
                limit = min(self._snapshot_limit, self._snapshot_limits[rank],
                            self._snapshot_budgets[rank])
                buffered = 0 < needed <= limit
                if buffered:
                    with compute:
                        for name, array in source.items():
                            if name not in snapshot:
                                snapshot[name] = cp.empty_like(array)
                            cp.cuda.runtime.memcpyAsync(
                                snapshot[name].data.ptr, array.data.ptr,
                                array.nbytes, cp.cuda.runtime.memcpyDeviceToDevice,
                                compute.ptr)
                ready = cp.cuda.Event(disable_timing=True)
                ready.record(compute)
                captures.append((source, buffered, ready))
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                source, buffered, ready = captures[rank]
                snapshot = self._frame_snapshots[rank]
                compute = self.compute_streams[rank]
                stream = self._frame_streams[rank]
                stream.wait_event(ready)
                src = {name: snapshot[name] for name in names} if buffered else source
                dst = {name: self._home[name] for name in names}
                plan = gather.make_plan(src, dst, self.specs[rank], "scatter", nz=self.nz)
                plan.execute(src, dst, stream)
                plans.append(plan)
                moved += int(plan.nbytes)
                done = cp.cuda.Event(disable_timing=True)
                done.record(stream)
                if not buffered:
                    # Ineligible ranks and oversized requests use direct
                    # DMA. It reads live arrays, so the next kernel must wait.
                    compute.wait_event(done)
                    self.output_report["fallback_downloads"] += 1
                self._snapshot_done[rank] = done
                events.append((dev, done))
        download = {"events": events, "names": tuple(names)}
        if self.hosts:
            # Every host's store takes every rank's windows of this frame
            # before anything reads it (the writer on each host, through
            # wait_downloads).  The stepping thread only queues the share:
            # the session's frame-share thread waits for these copies and
            # moves the windows while the model steps on
            # (multihost.FrameShares).
            download["shared"] = self._queue_frame_share(
                f"download-{self._generation}", events, plans)
        self._downloads.append(download)
        self._fresh.update(names)
        self._downloaded.update(names)
        report = self.output_report
        report["frame_downloads"] += 1
        report["frame_download_bytes"] += moved
        report["frame_snapshot_bytes"] = sum(
            array.nbytes for snapshots in self._frame_snapshots
            for array in snapshots.values())
        report["frame_issue_seconds"].append(round(perf_counter() - start, 6))
        return names

    def zero_scratch(self, key):
        """Zero one store member on every slab, on each slab's compute stream.

        For the running maxima the history route resets after each frame
        (``UP_HELI_MAX``).  Zeroing the HOST copy would need a drain first and
        a full gather after, and would race the frame download that is still
        reading the store; the slabs are where the domain is, so the reset
        goes there, every slab's whole compute window (halo included, so no
        exchange is needed for the halo to agree).  Queued on the compute
        stream, after the frame's device snapshot, so the frame keeps the
        pre-reset values while its download continues. The host copy
        is then stale and is marked so.
        """
        self.fill_scratch(key, 0)

    def fill_scratch(self, key, value, *, plane=None):
        """Fill a carrier (or one leading plane) after its frame snapshot."""
        import cupy as cp
        self._require_open()
        if self._exposed:
            # The store is the authority until the next sweep gathers it.
            self._await_download()
            self._guard_store()
            target = self._home[key]
            (target if plane is None else target[plane])[...] = value
            return
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                arrays = self.inventory_fn(self.tiles[rank], [key])
            if key not in arrays:
                raise RankedRunError(f"slab {rank} carries no {key!r} to fill")
            with cp.cuda.Device(dev), self.compute_streams[rank]:
                target = arrays[key]
                (target if plane is None else target[plane]).fill(value)
        self._fresh.discard(key)
        self._ahead = True
        self.output_report["scratch_zeroes"] += 1

    def canonical_store(self):
        """Joined carriers plus the resident digest's small forcing weights."""
        import cupy as cp
        arrays = dict(self.store)
        weights = []
        for dev, tile in zip(self.devices, self.tiles):
            value = getattr(tile, "_scratch", {}).get("lbc_weights_0")
            if value is not None:
                with cp.cuda.Device(dev):
                    weights.append(cp.asnumpy(value))
        if weights:
            if len(weights) != len(self.tiles) or any(
                    w.tobytes() != weights[0].tobytes() for w in weights[1:]):
                raise RankedRunError("rank Davies weights disagree; ranks consumed different forcing")
            arrays["scratch/lbc_weights_0"] = weights[0]
        return arrays

    def _order_after_caller(self):
        """Every slab's next kernel waits for what the caller queued since.

        The slabs step on non-blocking streams, which do not order against
        the caller's own stream (the legacy default stream on every card).
        Between two sweeps the caller writes what the slabs read: a nest
        parent's FORCE fills this domain's rolling boundary tables, which
        each slab's launch-time reload copies from.  Without this edge that
        copy could run before FORCE's kernels finish.  One event per card on
        the caller's current stream, waited on by every slab's compute
        stream; nothing blocks the host.
        """
        import cupy as cp
        events = []
        for dev in dict.fromkeys([int(cp.cuda.Device().id), *self.devices]):
            with cp.cuda.Device(dev):
                # One event per card for the run's life, re-recorded each
                # sweep; a per-sweep event is four creations and four
                # cudaEventDestroy calls on the stepping thread every step.
                event = self._caller_events.get(dev)
                if event is None:
                    event = self._caller_events[dev] = cp.cuda.Event(disable_timing=True)
                event.record(cp.cuda.get_current_stream())
                events.append(event)
        for dev, stream in zip(self.devices, self.compute_streams):
            with cp.cuda.Device(dev):
                for event in events:
                    stream.wait_event(event)

    def setup_changed(self):
        """A nest's feedback or a checkpoint wrote this domain's base state or geography."""
        self._setup_stale = True

    def _gather_setup(self):
        """Give every slab the domain's setup again, as its constructor did."""
        import cupy as cp
        if not self._setup_stale:
            return
        geography = self._window_geography
        flags = driver.geography_scalars(geography)
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev), self.compute_streams[rank]:
                tile = self.tiles[rank]
                gather.gather_tile(geography, tile, self.specs[rank],
                    self.compute_streams[rank],
                    inventory_fn=driver.geography_inventory, nz=self.nz)
                for key, value in flags.items():
                    setattr(tile, key, value)
        self._setup_stale = False

    def _gather_exposed(self):
        import cupy as cp
        self._gather_setup()
        if not self._exposed:
            return
        self._finish_gather_timing()
        issued = perf_counter()
        clocks = []
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev), self.compute_streams[rank]:
                from tilestream.sfire import configure_tile
                configure_tile(self.tiles[rank], self.specs[rank])
                stream = self.compute_streams[rank]
                start = _RankStepTiming.mark(stream) if self._step_timings is not None else None
                gather.gather_tile(self._home, self.tiles[rank], self.specs[rank],
                    stream, inventory_fn=self.inventory_fn, nz=self.nz)
                if start is not None:
                    clocks.append((dev, start, _RankStepTiming.mark(stream)))
        if clocks:
            self._gather_timing.append(clocks)
        self._exposed = False
        self.output_report["full_gathers"] += 1
        self.output_report["full_gather_issue_seconds"] += perf_counter() - issued

    def _finish_gather_timing(self):
        import cupy as cp

        remaining = []
        for clocks in self._gather_timing:
            durations = []
            for dev, start, end in clocks:
                with cp.cuda.Device(dev):
                    if end.done:
                        durations.append(cp.cuda.get_elapsed_time(start, end) / 1000)
            if len(durations) == len(clocks):
                self.output_report["full_gather_device_seconds"] += max(durations)
            else:
                remaining.append(clocks)
        self._gather_timing = remaining

    def _exchange_fire(self):
        """Join owned native fire cells, then refill physical refined windows.

        Fire refinement and its continuation cells have their own transfer
        geometry. Atmospheric seam bands cannot represent them or the
        terminal native wind faces. The pinned store joins these exact
        windows after all ranks finish, before another fire step reads them.
        """
        if not self.fire_names:
            return
        import cupy as cp
        self._await_download()
        self._guard_store()
        self.sync_compute()
        self.refresh_arrays()
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                gather.scatter_tile(self.tiles[rank], self._home, self.specs[rank],
                    self.compute_streams[rank], names=self.fire_names,
                    inventory_fn=self.inventory_fn, nz=self.nz)
        self.sync_compute()
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                gather.gather_tile(self._home, self.tiles[rank], self.specs[rank],
                    self.compute_streams[rank], names=self.fire_names,
                    inventory_fn=self.inventory_fn, nz=self.nz)
        self.sync_compute()

    def read_store(self):
        """Refresh a read-only snapshot without invalidating resident slabs.

        Preserve earlier writable exposure: a reader cannot cancel a
        pending host mutation that the next sweep must upload.
        """
        self._require_open()
        self.drain(read_only=True)
        return self._home

    def window_metadata(self, key):
        """Find a carrier's shape and dtype without reading a host mirror."""
        return self._window_geography.get(key) if key.startswith('setup/') else self.raw_store.get(key)

    def window_inventory(self, rank, keys):
        """Resolve live slab arrays and immutable setup for a window batch."""
        setup = [key for key in keys if key.startswith('setup/')]
        tile = self.tiles[rank]
        names = tuple(key for key in keys if key not in setup)
        reads = self.__dict__.get("_carrier_reads", {}).get(rank)
        if reads and self.__dict__.get("_carrier_read_checks", {}).get(rank, 1) <= 0:
            # Each key read where refresh_rank reads it, instead of a walk of every attribute for a few keys.
            table = dict(reads)
            live = {key: table[key](tile) for key in names if key in table}
        else:
            live = self.inventory_fn(tile, names)
        if setup:
            live.update(driver.geography_inventory(tile, setup))
        return live

    def read_windows(self, requests, *, report_host_bytes=None):
        """Read one FORCE transaction with exact owned slab windows."""
        from tilestream.window_batch import read_windows
        values, host_bytes = read_windows(self, requests)
        if report_host_bytes is not None:
            report_host_bytes(host_bytes)
        return values

    def couple_round_trip(self, *, has_msf):
        """Apply strict FORCE's state update on the cards that own it."""
        import cupy as cp
        from woof.core.nest_round_trip import couple_round_trip, round_trip_targets

        self._require_open()
        self._gather_exposed()
        changed = set()
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev), self.compute_streams[rank]:
                tile = self.tiles[rank]
                tile.has_msf = has_msf
                targets = round_trip_targets(tile, self.cfg)
                couple_round_trip(tile, self.cfg, targets)
                changed.update(f"state/{name}" for name in targets)
        # The formulas at a slab's outer staggered faces see a local edge.
        # Fill those halo faces from the rank where the faces are owned.
        self.exchange_events()
        self._fresh.difference_update(changed)
        self._ahead = True
        self.output_report["exact_force_round_trips"] += 1

    def read_window(self, key, window, *, report_host_bytes=None):
        """Read one independently owned window."""
        import cupy as cp
        from tilestream.window_batch import read_windows, token
        values, host_bytes = read_windows(self, ((key, window),), single=True)
        value = values.get(token(key, window))
        if value is None:
            return None
        if report_host_bytes is not None:
            report_host_bytes(host_bytes)
        # The next call can reuse the transaction arena.
        started = perf_counter()
        result = value.copy()
        cp.cuda.get_current_stream().synchronize()
        self.output_report['window_read_seconds'] += perf_counter() - started
        return result

    def drain(self, *, read_only=False, _drain_health=True):
        if self._closed:
            return
        self._await_download()
        # Before the store is written here or handed out for writing: a
        # frame the writer still holds views of keeps its bytes.
        self._guard_store()
        self.sync_all()
        if _drain_health:
            self._drain_rank_health()
        self._finish_gather_timing()
        if self._ahead:
            start = perf_counter()
            self.refresh_arrays()
            self._scatter_to_host()
            self._ahead = False
            self.output_report["full_drains"] += 1
            self.output_report["full_drain_seconds"] += perf_counter() - start
        self._exposed = self._exposed or not read_only

    def read_members(self, names):
        """Refresh selected host views without exposing the store for writes."""
        self._require_open()
        self._await_download()
        if self._exposed or not self._ahead:
            return
        names = [key for key in names
                 if key not in self._fresh and key not in self.global_keys]
        if not names:
            return
        started = perf_counter()
        self._guard_store()
        copied_bytes = self._scatter_to_host(names)
        self._fresh.update(names)
        report = self.output_report
        report["member_reads"] = report.get("member_reads", 0) + 1
        report["member_read_bytes"] = report.get("member_read_bytes", 0) + copied_bytes
        report["member_read_seconds"] = report.get("member_read_seconds", 0.) + perf_counter() - started

    def _scatter_to_host(self, names=None):
        import cupy as cp

        copied_bytes = 0
        plans = []
        for rank, dev in enumerate(self.devices):
            with cp.cuda.Device(dev):
                plan = gather.scatter_tile(self.tiles[rank], self._home, self.specs[rank],
                    self.compute_streams[rank], names=names,
                    inventory_fn=self.inventory_fn, nz=self.nz,
                    domain_shape=(self.ny, self.nx) if names is not None else None)
                plans.append(plan)
                copied_bytes += plan.nbytes
        self.sync_compute()
        if self.hosts:
            copied_bytes += self._share_store(
                f"scatter-{self._generation}", plans, [self._home])
        return copied_bytes

    def _queue_frame_share(self, tag, events, plans):
        """[devices] hosts: queue this frame's windows to cross hosts.

        Returns the :class:`woof.core.multihost.FrameShare` its readers
        wait for.  The share thread waits for ``events`` (this host's copies
        of the frame into the store), then moves the windows ``plans`` wrote."""
        import cupy as cp
        from woof.core import multihost
        writes = [(0, multihost.plan_regions(plan, None)) for plan in plans]

        def ready():
            for dev, event in events:
                with cp.cuda.Device(dev):
                    event.synchronize()
        return multihost.session().frame_shares().submit(tag, ready, writes, [self._home])

    def _await_frame_shares(self, names):
        """[devices] hosts: wait for the frame shares still crossing that
        carry any of ``names``."""
        names = set(names)
        for download in self._downloads:
            shared = download.get("shared")
            if shared is not None and names.intersection(download["names"]):
                shared.wait()

    def _share_store(self, tag, plans, stores, store_of=None):
        """[devices] hosts: every host's ``stores`` take every rank's windows.

        ``plans`` are this host's scatter plans (written and synchronized);
        ``store_of[i]`` names the store plan ``i`` wrote (default the first).
        The bytes each window holds are the bytes a one-host scatter lands."""
        from woof.core import multihost
        writes = [(0 if store_of is None else store_of[i], multihost.plan_regions(plan, None))
                  for i, plan in enumerate(plans)]
        received = multihost.share_store(multihost.session(), tag, writes, stores)
        report = self.output_report
        report["cross_host_store_bytes"] = report.get("cross_host_store_bytes", 0) + received
        return received

    def sync_compute(self):
        import cupy as cp
        for dev, stream in zip(self.devices, self.compute_streams):
            with cp.cuda.Device(dev):
                stream.synchronize()

    def reseed_clock(self, scalars):
        self._require_open()
        self.sync_all()
        self._clock = dict(scalars)
        self.scalars.clear()
        self.scalars.update(self._clock)

    def impose_domain_clock(self, seconds, *, start_offset=None, interval_origin=None):
        """Integer ticks are the domain authority between model operations.

        ``start_offset``: the model second the domain started at, which every
        slab numbers its physics steps from (StreamedDomain.impose_clock);
        ``interval_origin``: the one its hourly totals and means count from.
        """
        self._clock["elapsed_seconds"] = float(seconds)
        if start_offset is not None:
            self._clock["domain_start_offset"] = float(start_offset)
        if interval_origin is not None:
            self._clock["_interval_origin"] = float(interval_origin)

    def impose_nwp_itimestep(self, step):
        """The domain's NWP step counter (WRF ITIMESTEP) for the next sweep.

        The forecast controller writes it into the domain scalars before each
        step; the ranks step from their own copy of those scalars, so it is
        copied here.  Without it every rank derived the step from
        ``elapsed / dt``, which under an adaptive clock is not the step
        count, and divided the W_MEAN accumulation on other steps than one
        card does: on the 3 km HRRR-route case every W_MEAN word differed.
        """
        self._clock["_nwp_itimestep"] = int(step)

    def impose_history_window(self, window):
        """(seconds since the latest history frame, whether this step ends on one)."""
        self._clock["_history_window"] = window

    def _drain_after_error(self):
        import cupy as cp
        for dev in dict.fromkeys(self.devices):
            try:
                with cp.cuda.Device(dev):
                    cp.cuda.runtime.deviceSynchronize()
            except BaseException:
                # Preserve the worker exception, but still drain other cards.
                pass

    def _set_live_config(self, incoming):
        from woof.core.adaptive_clock import ADAPTIVE_DERIVED_RUN_FIELDS
        changed = {f.name for f in fields(self.cfg)
                   if getattr(self.cfg, f.name) != getattr(incoming, f.name)}
        structural = changed - ADAPTIVE_DERIVED_RUN_FIELDS
        if structural:
            raise RankedRunError(f"a ranked domain cannot change {sorted(structural)} "
                                 "between steps; rebuild its ranks to prevent stale setup")
        # The same seam fiction the constructor paid (streaming.ranked_halo):
        # a specified or nested slab's seam still writes the specified zone;
        # one stage's reach when the ranks exchange between stages.
        from tilestream.stage_exchange import required_halo
        required = required_halo(incoming, stage_exchange=self._stage is not None)
        if required > self.halo:
            raise RankedRunError(f"live time_step_sound={incoming.time_step_sound} needs "
                f"halo {required}, but ranks allocated halo {self.halo}; construct with "
                "the adaptive acoustic ceiling to keep seam fiction outside owned cells")
        self.cfg = incoming
        self.sub_cfgs = [replace(cfg, **{name: getattr(incoming, name) for name in changed})
                         for cfg in self.sub_cfgs]
        self.tile_cfg = self.sub_cfgs[0]

    def sweep(self, nsteps=1, *, step_kwargs=None, report=None, progress=None,
              live_config=None, physics_control=None, step_function=None):
        from woof.core import dycore, health_ledger
        from woof.ingest.lateral_bc import hydrometeor_ring_ledger
        self._require_open()
        kwargs = dict(step_kwargs or {})
        for name in ("mass_flux_observer", "mass_flux_accumulator"):
            if kwargs.get(name) is not None:
                raise RankedRunError(f"{name} is DOMAIN-scope; rank compute-window "
                                     "faces are not domain faces and would double-count seam flux")
        if live_config is not None and live_config != self.cfg:
            # No device sync before a clock-only change.  An adaptive clock
            # changes dt almost every step, and a sync here stopped every
            # card, its exchange included, before each such step was issued.
            # What a dt change touches does not need it: _set_live_config
            # replaces host config objects only; every rank thread has
            # returned (the last sweep waited for each); work already queued
            # carries its dt as launch arguments; and the new dt's Davies
            # weights go through pinned buffers that wait for their previous
            # copy (lateral_bc._upload_weights_pinned).  Any other change
            # drains first, and _set_live_config refuses it.
            if not _clock_only_change(self.cfg, live_config):
                self.sync_all()
            self._set_live_config(live_config)
        self._gather_exposed()
        self._order_after_caller()
        timing = report is not None and bool(report.get("timing", False))
        step_seconds = exchange_seconds = 0.0
        steps = []
        stochastic = getattr(self, "_ensemble_stochastic_lease", None)
        if stochastic is not None and self.hosts:
            raise RankedRunError("[devices] hosts: stochastic perturbation windows are "
                                 "drawn over one host's ranks; not built across hosts")
        for index in range(int(nsteps)):
            self._require_boundary_interval(self._clock.get("elapsed_seconds", 0.0))
            # After the interval is sealed: a source failure still reaches
            # the controller before anything is built for the ranks.
            ledgers = self._rank_health_ledgers()
            if stochastic is not None:
                stochastic.begin(self.cfg, windows=len(self.tiles))
            dycore.begin_wrf_cfl_domain_step(self.cfg, devices=self.devices)
            try:
                if timing:
                    self.sync_all()
                    start = perf_counter()
                schedule = None
                sample = None
                if self._stage is not None:
                    self._stage.reset()
                if self.step_mode == "threads":
                    if self._radiation_halo is not None:
                        self._radiation_halo.reset()
                    # A timed sweep keeps the whole exchange after the step
                    # so the two durations stay separable.  So does a run
                    # whose exchange_events was replaced on the instance: the
                    # rank gate's no-exchange and stale-exchange controls and
                    # the delayed-download test replace it, and a sweep that
                    # exchanged behind their back would pass a broken control.
                    replaced = "exchange_events" in vars(self)
                    if self._step_timings is not None and not timing and not replaced \
                            and len(self._step_timings) < 128:
                        sample = _RankStepTiming(self._generation + 1, self.ngpu)
                        dispatch_started = perf_counter()
                    ring = hydrometeor_ring_ledger()
                    if sample is None:
                        for jobs, ledger in zip(self._jobs, ledgers):
                            jobs.put((ledger, ring, (kwargs, physics_control, step_function)))
                    else:
                        for jobs, ledger, rank_timing in zip(self._jobs, ledgers, sample.ranks):
                            jobs.put((ledger, ring, (kwargs, physics_control, step_function,
                                                     rank_timing)))
                    schedule = None if timing or replaced else self.exchange_schedule()
                    if sample is not None:
                        schedule.timing = sample
                        sample.dispatch_seconds = perf_counter() - dispatch_started
                    errors = []
                    for _ in self.tiles:
                        if sample is not None:
                            wait_started = perf_counter()
                        rank, exc = self._done.get()
                        if sample is not None:
                            sample.wait_seconds += perf_counter() - wait_started
                            issue_started = perf_counter()
                        if exc is None and schedule is not None and not errors:
                            try:
                                # This slab's seams move while others still step.
                                schedule.rank_ready(rank)
                            except BaseException as failure:
                                exc = failure
                        if sample is not None:
                            sample.issue_seconds += perf_counter() - issue_started
                        if exc is not None:
                            errors.append((rank, exc))
                    # A rank released from a stage seam or the radiation
                    # exchange by another rank's failure reports a broken
                    # barrier; the failure is the other rank's, so that one
                    # is raised.
                    errors.sort(key=lambda row: (
                        isinstance(row[1], (BrokenBarrierError,
                                            radiation_halo.RadiationHaloAborted)),
                        row[0]))
                    if errors:
                        rank, exc = errors[0]
                        # DRAIN BEFORE ABORTING: queued work may retain arrays.
                        self._drain_after_error()
                        raise RankedRunError(f"rank {rank} card {self.devices[rank]} failed: {exc}") from exc
                else:
                    for rank in range(len(self.tiles)):
                        try:
                            # Each rank into its own card's ledger, as in
                            # threads mode, never the caller's one card.
                            with health_ledger.deferring(ledgers[rank]):
                                self._step_rank(rank, kwargs, physics_control, step_function)
                        except BaseException as exc:
                            self._drain_after_error()
                            raise RankedRunError(f"rank {rank} card {self.devices[rank]} failed: {exc}") from exc
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id)
                if getattr(self.cfg, "diag_print", 0):
                    from woof.core.misc_diag_print import finish_ranks
                    finish_ranks(self.tiles, self.cfg, self)
                if stochastic is not None:
                    self.sync_all()
                    stochastic.finish()
                if timing:
                    self.sync_all()
                    middle = perf_counter()
                    step_seconds += middle - start
                if schedule is None:
                    self.exchange_events()
                else:
                    if sample is not None:
                        issue_started = perf_counter()
                    schedule.finish()
                    if sample is not None:
                        sample.issue_seconds += perf_counter() - issue_started
                        self._step_timings.append(sample)
                self._exchange_fire()
                if self.smoke_ledger is not None:
                    self.smoke_ledger.end()
                if timing:
                    self.sync_all()
                    exchange_seconds += perf_counter() - middle
                from tilestream.sfire import GRID_DIAGNOSTICS
                fire_records = [{key: getattr(tile.physics.fire.grid, key) for key in GRID_DIAGNOSTICS}
                    for tile in self.tiles if getattr(getattr(tile, "physics", None), "fire", None) is not None]
                before = self._clock
                self._clock = driver._advance_clock(self._clock, self.tiles, len(self.tiles)-1,
                    physics, fire_records=fire_records)
                if self.hosts:
                    self._clock = self._hosts_clock(before, self._clock)
                self.scalars.clear()
                self.scalars.update(self._clock)
                self._ahead = True
                self._fresh.clear()
                self._downloaded.clear()
                self._fresh.update(self.fire_names)
                self._fresh.update(self.global_keys)
                self._generation += 1
                steps.append(dict(dt=float(self.cfg.dt), time_step_sound=int(self.cfg.time_step_sound)))
                if progress is not None:
                    for rank, window in enumerate(self.specs):
                        progress(index, rank, window)
            finally:
                dycore.finish_wrf_cfl_domain_step(self.cfg.grid_id, commit=False)
        if report is not None:
            report.update(self.devices_report(), steps=steps, dt=float(self.cfg.dt),
                          time_step_sound=int(self.cfg.time_step_sound))
            if stochastic is not None:
                report["ensemble_stochastic"] = stochastic.receipt()
            if timing:
                report.update(step_seconds=step_seconds, exchange_seconds=exchange_seconds,
                              wall_seconds=step_seconds + exchange_seconds)

    def _hosts_clock(self, before, after):
        """[devices] hosts: the domain's clock after a sweep, from every host.

        Every rank starts the sweep from the same clock and takes the same
        cadence branches (``driver._advance_clock`` checks that on this
        host's ranks); the hosts check it across hosts.  The YSU guard count
        is the domain's sum, as one host sums its ranks."""
        import hashlib
        import json
        from woof.core import multihost
        from tilestream.physics_inventory import SCHEME_STEP_COUNTERS
        keys = ("elapsed_seconds", "call_counts", "microphysics_updates",
                "wrf_mass_carriers_cold", "radiation_owned", "lightning_clock",
                *SCHEME_STEP_COUNTERS)
        digest = hashlib.sha256(json.dumps({k: after.get(k) for k in keys}, sort_keys=True,
                                           default=repr).encode()).hexdigest()
        fires = (int(after.get("ysu_nan_guard_fires", 0)) - int(before.get("ysu_nan_guard_fires", 0))
                 if "ysu_nan_guard_fires" in after else None)
        rows = multihost.session().agree("step", "clock", [digest, fires])
        if any(row[0] != digest for row in rows):
            raise RankedRunError(
                "[devices] hosts: the hosts' ranks ended a step on different clocks "
                f"or cadence counters ({[row[0][:12] for row in rows]}); they integrated "
                "different physics, so the run stops")
        if fires is not None:
            after = dict(after)
            after["ysu_nan_guard_fires"] = (int(before.get("ysu_nan_guard_fires", 0))
                                            + sum(int(row[1]) for row in rows))
        return after

    def _release_owners(self):
        if self._stage is not None:
            # The receipt keeps what the stage seam moved after its buffers go.
            self._stage_report = self._stage.report()
        self._stage = None
        self.tiles = self.states = []
        self.arrays = []
        self.channels = []
        self.channel_phases = []
        self._events = None
        self.compute_streams = self.copy_streams = self.unpack_streams = []
        self._streams = []
        self._caller_events = {}
        self._frame_snapshots = []
        self._snapshot_budgets = []
        self._snapshot_done = []
        self._frame_streams = None
        for _, batch in getattr(self, '_window_batches', {}).values():
            if batch.done is not None:
                import cupy as cp
                with cp.cuda.Device(batch.coordinator_device):
                    batch.done.synchronize()
        self._window_batches = {}
        self._home = None
        self.observer = self.post_step_hook = None
        self._radiation_halo = None
        import gc
        gc.collect()

    def close(self):
        if self._closed:
            return
        # A failed drain leaves the owner intact, as TiledRun.close does.
        # Never free a caller's pinned source while DMA can still reach it.
        # Health ledgers are drained below with unwinding-exception protection.
        self.drain(_drain_health=False)
        for jobs in self._jobs:
            jobs.put(None)
        for worker in self._workers:
            worker.join()
        self._closed = True
        self._release_owners()
        # The caller's ledgers stop holding this run's rank ledgers (a
        # rebuilt domain attaches its own), and a flag recorded since the
        # caller's last drain -- a step that failed before the caller drained
        # -- is raised here, after the ranks are released, not lost with them.
        failure = None
        for parent, ledgers in self._health.values():
            for ledger in ledgers:
                parent.detach(ledger)
                try:
                    ledger.drain()
                except BaseException as error:  # noqa: BLE001 - re-raised
                    failure = failure or error
        self._health = {}
        if failure is None:
            return
        unwinding = sys.exc_info()[1]
        if unwinding is None or unwinding is failure:
            raise failure
        # close() runs while another exception propagates (the devices
        # runtime's ExitStack callback, a caller's ``except``/``finally``).
        # Raising here would replace that exception -- the one that stopped
        # the run -- with this flag and leave it only as __context__.  The
        # flag is reported and kept on the propagating exception instead.
        note = (f"[devices] an undrained rank health flag was found while "
                f"closing the run: {type(failure).__name__}: {failure}")
        print(note, file=sys.stderr, flush=True)
        if hasattr(unwinding, "add_note"):
            unwinding.add_note(note)
