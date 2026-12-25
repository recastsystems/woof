"""Many small large-eddy domains of one shape on one card, in one process.

EXPERIMENTAL, opt-in: ``woof les-batch run PLAN.toml --out DIR``. Nothing else in
the engine calls this module, so every other run is unchanged.

Research datasets are built from many small large-eddy runs (for example
117 x 117 points at 120 m with 118 levels). Run as separate processes, each
one pays a fixed card cost (CUDA context, the driver's per-thread local
memory reservation for the deep column kernels, compiled kernels, lookup
tables). This door builds every member of one plan inside ONE process
and steps them together on one card, so that fixed part is paid once.

How members run. Each member is the engine's ordinary single-domain model
(``woof.core.dycore.step``, the idealized large-eddy case of
``woof.verify.cases.convective_boundary_layer``), advanced inside the
ensemble's existing member CUDA scope (``woof.ensemble.member_stream``:
one CUDA stream and one memory pool per member, the same scope the
ensemble's concurrent ordinary members use). No member operation is
changed, so a member's words are those of the same member run alone; the
``compare`` subcommand checks that byte for byte on the restart archives and
the history files.

What may differ between members: the seed of the initial perturbation, the
prescribed surface heat flux, the skin temperature, the land mask and soil
moisture, the latitude and longitude, and the start time (radiation clock).
The shape, spacing, levels, time step, closure and physics are one per plan.

Refused by name: terrain that differs between members (the idealized
builder is flat), km_opt other than 2 or 3, and the packed member-axis
kernels of ``woof.ensemble.prepared_batch`` (they bind only km_opt 1 and 4).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import tomllib

LES_BATCH_CONTRACT = "gpuwm-les-batch-v1"
PHYSICS = ("dry", "thompson", "full")
LATERAL = ("periodic", "specified")
EXPERIMENTAL_NOTE = ("EXPERIMENTAL: woof les-batch steps many identical-shape idealized "
                     "large-eddy domains in one process on one card; opt-in, nothing else "
                     "in the engine uses it")


class LesBatchRefused(ValueError):
    """A plan the batch cannot run, with the reason by name."""


@dataclasses.dataclass(frozen=True)
class LesShape:
    nx: int = 117
    ny: int = 117
    nz: int = 118
    dx: float = 120.0
    ztop: float = 4000.0
    dt: float = 0.6
    minutes: float = 60.0
    km_opt: int = 2
    lateral: str = "periodic"
    physics: str = "full"
    radt_minutes: float = 1.0
    history_interval_s: float = 600.0
    warm_steps: int = 15
    check_interval_steps: int = 100
    write_history: bool = True
    write_restart: bool = True

    def total_steps(self):
        steps = self.minutes * 60.0 / self.dt
        if abs(steps - round(steps)) > 1e-6:
            raise LesBatchRefused(f"minutes = {self.minutes} is not a whole number of dt = {self.dt} s steps")
        return int(round(steps))

    def history_steps(self):
        if not self.write_history or self.history_interval_s <= 0:
            return 0
        steps = self.history_interval_s / self.dt
        if abs(steps - round(steps)) > 1e-6:
            raise LesBatchRefused(f"history_interval_s = {self.history_interval_s} is not a whole number of steps")
        return int(round(steps))


@dataclasses.dataclass(frozen=True)
class LesMember:
    member_id: int
    seed: int = 0
    heat_flux: float = 0.24
    tsk: float = 300.0
    landmask: float = 1.0
    soil_moisture: float = 0.30
    lat: float = 37.7
    lon: float = -84.1
    start: _dt.datetime = _dt.datetime(2012, 6, 2, 18)
    terrain_m: float = 0.0


def _shape_from(table):
    known = {field.name for field in dataclasses.fields(LesShape)}
    unknown = sorted(set(table) - known)
    if unknown:
        raise LesBatchRefused(f"[les] has unknown keys {unknown}; known: {sorted(known)}")
    values = dict(table)
    if "ny" not in values and "nx" in values:
        values["ny"] = values["nx"]
    shape = LesShape(**values)
    if shape.km_opt not in (2, 3):
        raise LesBatchRefused(f"km_opt = {shape.km_opt}: this batch runs the large-eddy closures "
                              "km_opt 2 (1.5-order TKE) and 3 (3-D Smagorinsky) only")
    if shape.physics not in PHYSICS:
        raise LesBatchRefused(f"physics = {shape.physics!r}: one of {PHYSICS}")
    if shape.lateral not in LATERAL:
        raise LesBatchRefused(f"lateral = {shape.lateral!r}: one of {LATERAL}")
    if min(shape.nx, shape.ny) < 8 or shape.nz < 8:
        raise LesBatchRefused("nx, ny and nz must each be at least 8")
    shape.total_steps()
    shape.history_steps()
    return shape


def _member_from(row, index):
    known = {field.name for field in dataclasses.fields(LesMember)}
    values = dict(row)
    values.setdefault("member_id", index)
    if "id" in values:
        values["member_id"] = values.pop("id")
    unknown = sorted(set(values) - known)
    if unknown:
        raise LesBatchRefused(f"[[member]] {index} has unknown keys {unknown}; known: {sorted(known)}")
    start = values.get("start")
    if isinstance(start, str):
        values["start"] = _dt.datetime.fromisoformat(start)
    elif isinstance(start, _dt.datetime) and start.tzinfo is not None:
        values["start"] = start.replace(tzinfo=None)
    member = LesMember(**values)
    if member.terrain_m != 0.0:
        raise LesBatchRefused(f"member {member.member_id}: terrain_m = {member.terrain_m}: the idealized "
                              "large-eddy builder is flat; terrain that differs between members is not built")
    return member


@dataclasses.dataclass(frozen=True)
class LesPlan:
    shape: LesShape
    members: tuple

    def member(self, member_id):
        for member in self.members:
            if member.member_id == member_id:
                return member
        raise LesBatchRefused(f"member {member_id} is not in the plan")

    def receipt(self):
        return {"shape": dataclasses.asdict(self.shape),
                "members": [{**dataclasses.asdict(m), "start": m.start.isoformat()} for m in self.members]}


def load_plan(path):
    """Read a plan: one ``[les]`` table and ``[[member]]`` rows.

    ``[member_defaults]`` gives values every member shares; ``members = N``
    in ``[les_batch]`` repeats the defaults N times with seeds 0..N-1 when no
    rows are given.
    """
    document = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    shape = _shape_from(document.get("les", {}))
    defaults = dict(document.get("member_defaults", {}))
    rows = document.get("member", [])
    count = document.get("les_batch", {}).get("members")
    if not rows:
        if not count:
            raise LesBatchRefused("the plan has no [[member]] rows and no [les_batch] members = N")
        rows = [{"seed": index} for index in range(int(count))]
    elif count is not None and int(count) != len(rows):
        raise LesBatchRefused(f"[les_batch] members = {count} but {len(rows)} [[member]] rows are given")
    members = tuple(_member_from({**defaults, **row}, index) for index, row in enumerate(rows))
    ids = [member.member_id for member in members]
    if len(set(ids)) != len(ids):
        raise LesBatchRefused(f"member ids repeat: {ids}")
    return LesPlan(shape, members)


def member_config(shape, member):
    """The member's RunConfig: the idealized case at the plan's shape."""
    from woof.verify.cases import convective_boundary_layer as cbl
    surface = "prescribed" if shape.physics == "dry" else "most"
    cfg = cbl.make_config(nx=shape.nx, ny=shape.ny, nz=shape.nz, dx=shape.dx, ztop=shape.ztop,
                          dt=shape.dt, minutes=shape.minutes, km_opt=shape.km_opt, surface=surface,
                          heat_flux=member.heat_flux, lateral=shape.lateral)
    if shape.physics != "dry":
        cfg = dataclasses.replace(cfg, mp_physics=8)
    return cfg


def stepped_config(shape, member):
    """The RunConfig the member steps with: :func:`member_config`, plus radiation,
    surface layer and land surface under ``physics = "full"``."""
    cfg = member_config(shape, member)
    if shape.physics == "full":
        cfg = dataclasses.replace(cfg, ra_lw_physics=4, ra_sw_physics=4, radt=shape.radt_minutes,
                                  sf_sfclay_physics=1, sf_surface_physics=2, isfflx=1,
                                  tke_heat_flux=0.0, num_soil_layers=4)
    return cfg


#: What a member's pool holds over its itemized arrays, and what one more
#: member takes outside its pool (its stream, queue and kernel launch state).
#:
#: MEASURED, NVML memory of the whole process, RTX 4090, 15 Dec 2026, dx 120 m:
#:
#:   ==========================  =======  ========  ==========  =====
#:   shape                       members  itemized  pool holds  card
#:   ==========================  =======  ========  ==========  =====
#:   117 x 117 x 118 dry               1       391         422    938
#:   117 x 117 x 118 dry               8       391         422   4752
#:   117 x 117 x 118 thompson          1       916         966   3920
#:   117 x 117 x 118 thompson          6       916         966  10046
#:   117 x 117 x 118 full              1      2425        2907   5452
#:   117 x 117 x 118 full              2      2425        2907   8588
#:   117 x 117 x 118 full              3      2425        2907  11724
#:   200 x 200 x 60 full               1      2649        2642   4000
#:   200 x 200 x 60 full               2      2649        2759   6862
#:   ==========================  =======  ========  ==========  =====
#:
#: (MiB; "card" includes the 386 MiB CUDA context.) The itemized price is what a
#: member has in use at its peak: 2377 MiB measured at 117 x 117 x 118 full,
#: without the tables the batch shares, and within 4 % at twelve other shapes. Its
#: pool also keeps about 480 MiB of freed blocks while the card has room, 3136
#: MiB a member with what it takes outside. The price of 2850 MiB leaves those
#: out, because a member that runs short takes them back (:class:`_SharedRoom`).
MEMBER_POOL_MARGIN = 1.07
MEMBER_OUTSIDE_POOL_BYTES = {"dry": 128 * 2**20, "thompson": 256 * 2**20, "full": 256 * 2**20}


def batch_memory(shape, member, *, profile=None):
    """What a batch of this shape takes on the card: once for the batch, and per member.

    From the engine's own itemized price of the member's configuration
    (:func:`woof.core.preflight.estimate_experiment`), divided the way the
    batch holds it. Every member has its own pool with its arrays and its own
    radiation workspace. The process has one of the rest: the kernels' local
    memory, the radiation and Thompson tables, and the engine's margin for
    what the itemization leaves out. The CUDA context is not in it, because
    the free memory it is compared with is read with the context already made.
    """
    from woof.core import preflight
    experiment = _member_experiment(shape, member)
    price = preflight.estimate_experiment(experiment, profile=profile)
    domain = price.domains[0]
    itemized = domain.resident_bytes + domain.transient_bytes + price.workspace_bytes
    context = int(price.local_memory_profile.cuda_context_bytes)
    return {
        "shared_bytes": int(max(0, price.non_pool_device_bytes - context) + price.k_tables_bytes
                            + price.physics_tables_bytes + preflight.ENVELOPE_UNMODELLED_BYTES),
        "member_bytes": (int(math.ceil(itemized * MEMBER_POOL_MARGIN))
                         + MEMBER_OUTSIDE_POOL_BYTES[shape.physics]),
        "member_itemized_bytes": int(itemized),
    }


def _gib(nbytes):
    return f"{nbytes / 2**30:.1f} GiB"


def _read_card(device_id):
    """The card's kernel-memory profile and its free bytes, read now."""
    import cupy as cp
    from woof.core import preflight
    with cp.cuda.Device(device_id):
        return (preflight.local_memory_profile_from_device(cp, device_id=device_id),
                preflight.device_free_and_total_bytes(device_id)[0])


def admit_members(shape, members, *, device_id=0, free_bytes=None, profile=None):
    """Refuse a member count the card cannot hold, before any member is built.

    THE BREAKAGE THIS PREVENTS: every member builds at once, so a plan too big
    for the card ran all of them out of memory together and completed none (8
    members of 117 x 117 x 118 with full physics on a 24 GB card, 4 Dec 2026)
    where fewer would have run. Returns the price, for the manifest.
    """
    if free_bytes is None or profile is None:
        read_profile, read_free = _read_card(device_id)
        profile = read_profile if profile is None else profile
        free_bytes = read_free if free_bytes is None else free_bytes
    price = batch_memory(shape, members[0], profile=profile)
    count = len(members)
    shared, each = price["shared_bytes"], price["member_bytes"]
    need = shared + count * each
    fits = max(0, (int(free_bytes) - shared) // each)
    price.update(members=count, need_bytes=need, card=profile.name, card_free_bytes=int(free_bytes),
                 members_that_fit=int(fits))
    if count <= fits:
        return price
    size = f"{shape.nx} x {shape.ny} x {shape.nz} ({shape.physics} physics)"
    asked = f"{count} member{'s' if count != 1 else ''} of {size}"
    held = (f"need{'s' if count == 1 else ''} {_gib(need)} on the card ({_gib(shared)} held once for the batch and {_gib(each)} for each "
            f"member) and {profile.name} has {_gib(free_bytes)} free")
    if fits:
        advice = (f"{fits} member{'s fit' if fits != 1 else ' fits'}: put at most {fits} in one batch, or run the "
                  f"plan {fits} at a time with --members")
    else:
        advice = "not one member of this shape fits: free the card, or use fewer points or levels"
    raise LesBatchRefused(f"{asked} {held}. {advice[0].upper()}{advice[1:]}.")


def build_member(shape, member):
    """Build one member on the current device, stream and allocator.

    The same construction as ``tools/les_throughput.py`` (the probe behind the
    measured single-run and MPS rates), with the member's own values, and with
    full physics the radiation chunk workspace the member's price counts
    (:func:`member_radiation_workspace`).
    """
    import numpy as np
    from woof.verify.cases import convective_boundary_layer as cbl
    cfg = member_config(shape, member)
    state = cbl.build(cfg, seed=member.seed)
    if shape.physics == "full":
        import gc
        import cupy as cp
        from woof.core.physics import initialize_physics
        cfg = stepped_config(shape, member)
        state.physics = None
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        driver = initialize_physics(
            state, cfg, landmask=member.landmask, tsk=member.tsk,
            soil_moisture=member.soil_moisture,
            radiation_start_time=member.start,
            radiation_latitude=np.full((cfg.ny, cfg.nx), member.lat),
            radiation_longitude=np.full((cfg.ny, cfg.nx), member.lon))
        if state.physics is None:
            state.physics = driver
        workspace = member_radiation_workspace(shape, member)
        if workspace is not None:
            from woof.core.radiation_composition import attach_modern_workspace
            attach_modern_workspace(state.physics.radiation_callable, workspace)
    return cfg, state


def _member_experiment(shape, member):
    """The member's experiment as its price reads it, model top included."""
    from woof.core.grid import make_base_state, make_vertical_coord
    from woof.experiment import experiment_from_run_config
    from woof.verify.cases import convective_boundary_layer as cbl
    cfg = stepped_config(shape, member)
    experiment = experiment_from_run_config(cfg, member.start)
    # The radiation column goes on above the model top, so the workspace
    # depends on the pressure there.
    base = make_base_state(make_vertical_coord(cfg.nz), cbl._theta_profile, p_surf=cfg.p_surf, ztop=cfg.ztop)
    return dataclasses.replace(
        experiment, vertical=dataclasses.replace(experiment.vertical, p_top=float(base.p_top)))


def member_radiation_workspace(shape, member, *, array_module=None):
    """The RRTMGP chunk workspace a member's price counts, made on the current
    device, stream and allocator; None where the member's radiation has none.
    ``array_module`` (NumPy) makes it on the host, for a check without a card.

    THE BREAKAGE THIS PREVENTS: the member's price (:func:`batch_memory`) is
    the engine's itemized price, which runs radiation in column chunks over
    one workspace held for the run, as a forecast does. The member ran it
    without one: every call took the whole domain at once and allocated its
    own optical depths (653 MiB for 64 x 64 x 60), which the pool then split
    for the step's small arrays, so the next call allocated another. One
    member held 1,853 MiB at its second radiation call against the 1,331 MiB
    pool share its price counts, and two members fitted the room their price
    asks only when one's call ended before the other's began (a release
    gate's loaded GPU lane wrote one off).
    """
    if shape.physics != "full":
        return None
    from woof.core.model import SharedRRTMGPChunkWorkspace, uses_modern_rrtmgp_workspace
    experiment = _member_experiment(shape, member)
    if not uses_modern_rrtmgp_workspace(experiment):
        return None
    return SharedRRTMGPChunkWorkspace(nz=experiment.root.run.nz, column_chunk=experiment.column_chunk,
                                      p_top=experiment.vertical.p_top, _array_module=array_module)


def _stamp(start, seconds):
    valid = start + _dt.timedelta(seconds=seconds)
    return valid.strftime("%Y-%m-%d_%H:%M:%S")


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _history_frame(state):
    from woof.io.wrfout import state_frame
    return state_frame(state, include_diagnostic_pressure=True)


def _start_frame(state):
    """The first history frame: the start state, with its near-ground diagnostics.

    A real-data start seeds T2, Q2, TH2 and PSFC from its analysis before the
    first frame (``woof.runtime``). The idealized builder has no analysis and
    the surface layer first writes them in step 1, so the first frame carried
    the driver's allocation zeros (and PSFC its 100000 Pa seed). They are
    diagnosed here from the start state's own columns, the way the engine's
    idealized fire start does where no surface scheme has written them
    (``woof.core.sfire_ideal.diagnose_moisture_surface``: WRF's three-level
    extrapolation of temperature and theta to the ground, the lowest level's
    vapour, the ground interface pressure ``phy_prep`` gives the surface
    driver). They go into the frame only: the driver's fields are not
    touched, so every step, later frame and restart is unchanged.
    """
    frame = _history_frame(state)
    physics = getattr(state, "physics", None)
    if physics is None or not all(name in frame for name in ("T2", "TH2", "Q2")):
        return frame
    import cupy as cp
    from woof.core.physics import _prepare_atmosphere
    from woof.core.sfire_ideal import diagnose_moisture_surface
    surface = {name: cp.zeros(frame["T2"].shape, dtype=cp.float32) for name in ("t2", "th2", "q2", "psfc")}
    diagnose_moisture_surface(_prepare_atmosphere(state), state.cf1, state.cf2, state.cf3, surface)
    for name, array in surface.items():
        if name.upper() in frame:
            frame[name.upper()] = cp.asnumpy(array)
    return frame


def _radiation_calls(physics):
    return int(getattr(physics, "call_counts", {}).get("radiation", 0))


def _waits_for_first_radiation(frame, physics):
    """Does the first frame's OLR come from the first radiation call?"""
    return "OLR" in frame and physics is not None and getattr(physics, "olr", None) is not None


def _fill_start_radiation(frame, physics, calls_before):
    """Put the first radiation call's OLR into the first frame.

    The first step's radiation call radiates the start state (radiation runs
    first in the step's physics, on the state the step begins from), so its
    top-of-atmosphere longwave is the start state's OLR. Taken only when that
    call ran in the step just taken; otherwise the frame keeps the driver's
    value. Returns whether it was filled.
    """
    import numpy as np
    if not _waits_for_first_radiation(frame, physics) or _radiation_calls(physics) <= calls_before:
        return False
    olr = physics.olr
    if not isinstance(olr, np.ndarray):
        import cupy as cp
        olr = cp.asnumpy(olr)
    frame["OLR"] = np.array(olr, dtype=np.float32, copy=True, order="C")
    return True


def _write_history(state, cfg, member, outdir, seconds, frame=None):
    from woof.config import soil_layer_count
    from woof.io.wrfout import WrfoutWriter, wrf_physics_selector_attrs
    import numpy as np
    if frame is None:
        frame = _history_frame(state)
    valid = _stamp(member.start, seconds)
    attrs = {"MAP_PROJ": np.int32(0), "MAP_PROJ_CHAR": "Cartesian",
             "START_DATE": _stamp(member.start, 0), "SIMULATION_START_DATE": _stamp(member.start, 0),
             "DT": np.float32(cfg.dt), "GRID_ID": np.int32(1), "PARENT_ID": np.int32(0),
             "CEN_LAT": np.float32(member.lat), "CEN_LON": np.float32(member.lon),
             **wrf_physics_selector_attrs(cfg)}
    soil = soil_layer_count(cfg) if getattr(cfg, "sf_surface_physics", 0) else None
    path = Path(outdir) / f"wrfout_d01_{valid}"
    # The device copy above runs on the member's own stream; the file write
    # is one at a time per process: the writer's publication check reopens
    # the file through netCDF4/HDF5, which is not safe from two threads at
    # once ("NetCDF: HDF error" on a member's temp file, measured).
    with _HISTORY_LOCK, WrfoutWriter(path, nx=cfg.nx, ny=cfg.ny, nz=cfg.nz, dx=cfg.dx, dy=cfg.dy, global_attrs=attrs,
                      title="woof les-batch member", field_schema=frame, soil_layers=soil) as writer:
        writer.write_frame(valid, frame)
    return path


_HISTORY_LOCK = threading.Lock()


def _dycore_step(state, cfg):
    from woof.core.dycore import step
    step(state, cfg)


def _synchronize():
    import cupy as cp
    cp.cuda.get_current_stream().synchronize()


class MemberWrittenOff(RuntimeError):
    """One member stopped; the rest of the batch keeps going."""


class _SharedRoom:
    """Lets a member that runs short take back what the other pools only keep.

    Every member has its own pool, and a pool keeps its freed blocks for its
    next allocation. CuPy empties the pool that ran short and no other.
    THE BREAKAGE THIS PREVENTS: on a full card one member's radiation call
    found no room for its 830 MiB optical depths and was written off, with as
    much lying unused in its neighbours' pools: 2 members of 117 x 117 x 118
    in the memory their price asks completed 1.
    """

    #: A neighbour may take the released room first, for a call of its own.
    ATTEMPTS = 8

    def __init__(self):
        self._pools = []
        self._lock = threading.Lock()

    def allocator(self, pool, malloc):
        """``malloc`` on ``pool``, retried once the others have let go."""
        with self._lock:
            self._pools.append(pool)

        def allocate(size):
            from cupy.cuda.memory import OutOfMemoryError
            for attempt in range(self.ATTEMPTS):
                try:
                    return malloc(size)
                except OutOfMemoryError:
                    if attempt + 1 == self.ATTEMPTS:
                        raise
                    with self._lock:
                        pools = tuple(self._pools)
                    for other in pools:
                        # The driver frees a block after the queued kernels
                        # that use it, as when a pool empties itself.
                        other.free_all_blocks()
        return allocate


class StartGate:
    """Every member builds and warms up, then all start timed stepping together."""

    def __init__(self, members):
        self._pending = members
        self._lock = threading.Lock()
        self._open = threading.Event()
        self.opened_at = None

    def arrive(self):
        with self._lock:
            self._pending -= 1
            if self._pending <= 0 and not self._open.is_set():
                self.opened_at = time.perf_counter()
                self._open.set()

    def wait(self):
        self._open.wait()


def _member_dir(outdir, member):
    path = Path(outdir) / f"member{member.member_id:04d}"
    path.mkdir(parents=True, exist_ok=True)
    return path


class MemberRun:
    """One member's build, steps and files, in phases a scheduler can interleave.

    Every phase runs on the caller's current CUDA stream and allocator. A
    failure in any phase writes this member off and leaves the others alone.
    ``fail_at_step`` (tests only) poisons the state at that step so the
    write-off path is exercised on a real run.
    """

    def __init__(self, shape, member, outdir, *, log=print, fail_at_step=None):
        self.shape, self.member, self.log = shape, member, log
        self.fail_at_step = fail_at_step
        self.member_dir = _member_dir(outdir, member)
        self.receipt = {"member_id": member.member_id, "status": "running", "histories_sha256": {},
                        "pid": os.getpid(), "thread": threading.current_thread().name}
        self.cfg = self.state = None
        self.total = shape.total_steps()
        self.every = shape.history_steps()
        self.check = max(1, int(shape.check_interval_steps))
        self.warm = min(shape.warm_steps, self.total)
        self.done = 0
        self.t_go = self.t_end = None
        # The first frame, held through the first step when its OLR waits
        # for the first radiation call, with the call count before it.
        self._held_start_frame = None
        self._start_radiation_calls = 0

    @property
    def alive(self):
        return self.receipt["status"] == "running"

    def _history(self, seconds, frame=None):
        path = _write_history(self.state, self.cfg, self.member, self.member_dir, seconds, frame=frame)
        self.receipt["histories_sha256"][path.name] = _sha256(path)

    def _open_start_frame(self):
        frame = _start_frame(self.state)
        physics = getattr(self.state, "physics", None)
        if _waits_for_first_radiation(frame, physics):
            self._held_start_frame = frame
            self._start_radiation_calls = _radiation_calls(physics)
        else:
            self._history(0.0, frame)

    def _close_start_frame(self):
        frame, self._held_start_frame = self._held_start_frame, None
        if frame is not None:
            physics = getattr(self.state, "physics", None) if self.state is not None else None
            if physics is not None:
                _fill_start_radiation(frame, physics, self._start_radiation_calls)
            self._history(0.0, frame)

    def _step(self):
        _dycore_step(self.state, self.cfg)
        self.done += 1
        if self._held_start_frame is not None:
            self._close_start_frame()

    def build(self):
        t0 = time.perf_counter()
        self.cfg, self.state = build_member(self.shape, self.member)
        if self.shape.write_history:
            self._open_start_frame()
        for _ in range(self.warm):
            self._step()
        _synchronize()
        self.receipt["build_and_warm_s"] = round(time.perf_counter() - t0, 3)

    def start(self):
        self.t_go = time.perf_counter()

    def advance(self):
        """One step; at check and history points, the health check and files."""
        from woof.core.dycore import stability_report
        if self.fail_at_step is not None and self.done == self.fail_at_step:
            self.state.thp.fill(float("nan"))
        self._step()
        history_due = self.every and self.done % self.every == 0
        if not (self.done % self.check == 0 or history_due or self.done == self.total):
            return
        report = stability_report(self.state, self.cfg)
        seconds = self.done * self.cfg.dt
        if report["nan"] or (report["cfl"] is not None and not math.isfinite(float(report["cfl"]))):
            raise MemberWrittenOff(f"member {self.member.member_id}: non-finite state at model step "
                                   f"{self.done} ({seconds:.1f} s)")
        if self.shape.write_history and (history_due or self.done == self.total):
            self._history(seconds)
        self.log(f"les-batch member {self.member.member_id}: step {self.done}/{self.total} model "
                 f"{seconds:.1f} s wall {time.perf_counter() - self.t_go:.2f} s "
                 f"w_max {float(report['w_max']):.3f}")

    def finish(self):
        _synchronize()
        self.t_end = time.perf_counter()
        self._close_start_frame()
        if self.shape.write_restart:
            from woof.io.restart import write_restart
            with _HISTORY_LOCK:
                path = write_restart(self.member_dir / "gpuwmrst_final.npz", self.state, self.cfg)
            self.receipt["restart"] = Path(path).name
        self.receipt.update(status="completed", steps=self.done, model_seconds=self.done * self.cfg.dt,
                            timed_steps=self.done - self.warm,
                            timed_model_seconds=(self.done - self.warm) * self.cfg.dt,
                            timed_wall_s=round(self.t_end - self.t_go, 4))
        self.release()

    def write_off(self, error):
        text = str(error) if isinstance(error, MemberWrittenOff) else f"{type(error).__name__}: {error}"
        if self._held_start_frame is not None:
            # The first step failed: the start frame is still the start
            # state, written without the radiation call that did not finish.
            self._start_radiation_calls = float("inf")
            try:
                self._close_start_frame()
            except Exception as frame_error:
                self.receipt["start_frame_error"] = f"{type(frame_error).__name__}: {frame_error}"
        self.receipt.update(status="written_off", reason=text, steps=self.done)
        self.log(f"les-batch member {self.member.member_id}: WRITTEN OFF: {text}")
        self.release()

    def release(self):
        self.state = None
        (self.member_dir / "member-receipt.json").write_text(json.dumps(self.receipt, indent=2) + "\n")


def run_member(shape, member, outdir, *, gate=None, log=print, fail_at_step=None):
    """Build, warm, step and write one member on the current stream. Returns its receipt."""
    run = MemberRun(shape, member, outdir, log=log, fail_at_step=fail_at_step)
    arrived = False
    try:
        run.build()
        if gate is not None:
            gate.arrive()
            arrived = True
            gate.wait()
        run.start()
        while run.done < run.total:
            run.advance()
        run.finish()
    except Exception as error:  # one member's failure must not stop the others
        run.write_off(error)
    finally:
        if gate is not None and not arrived:
            gate.arrive()
    result = dict(run.receipt)
    result["_t"] = (run.t_go, run.t_end)
    return result


class _LockstepScope:
    """A member's own stream, pool and CFL owner, entered for each call."""

    def __init__(self, member_id, room):
        import contextvars
        import cupy as cp
        from woof.core.cfl_member import member_cfl_scope
        self.member_id = member_id
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.pool = cp.cuda.MemoryPool()
        self.malloc = room.allocator(self.pool, self.pool.malloc)
        self.context = contextvars.copy_context()
        self._cfl = member_cfl_scope()
        self.context.run(self._cfl.__enter__)

    def call(self, function):
        import cupy as cp

        def scoped():
            with self.stream, cp.cuda.using_allocator(self.malloc):
                return function()
        return self.context.run(scoped)

    def close(self):
        self.stream.synchronize()
        self.context.run(self._cfl.__exit__, None, None, None)
        self.pool.free_all_blocks()

    def receipt(self):
        return {"backend": "les_batch_lockstep_stream", "member_id": self.member_id,
                "stream_ptr": int(self.stream.ptr), "allocator": "member_owned_memory_pool",
                "pool_reserved_bytes": int(self.pool.total_bytes())}


def _write_off_in_scope(scope, run, error):
    """Release a failed member's arrays on its own stream and pool."""
    try:
        scope.call(lambda: run.write_off(error))
    except Exception:
        if run.alive:
            run.write_off(error)


def _run_lockstep(plan, members, outdir, *, log, fail_member, fail_at_step):
    """One host thread: build every member, then one step of each in turn.

    Each member's launches go to its own stream, so the card runs members
    side by side while the host queues the next ones; no thread contends
    for the interpreter lock.
    """
    runs, scopes, room = [], [], _SharedRoom()
    for member in members:
        scope = _LockstepScope(member.member_id, room)
        run = MemberRun(plan.shape, member, outdir, log=log,
                        fail_at_step=fail_at_step if member.member_id == fail_member else None)
        try:
            scope.call(run.build)
        except Exception as error:
            _write_off_in_scope(scope, run, error)
        runs.append(run)
        scopes.append(scope)
    opened = time.perf_counter()
    for run in runs:
        if run.alive:
            run.t_go = opened
    while any(run.alive and run.done < run.total for run in runs):
        for run, scope in zip(runs, scopes):
            if run.alive and run.done < run.total:
                try:
                    scope.call(run.advance)
                except Exception as error:
                    _write_off_in_scope(scope, run, error)
    results = []
    for run, scope in zip(runs, scopes):
        if run.alive:
            try:
                scope.call(run.finish)
            except Exception as error:
                _write_off_in_scope(scope, run, error)
        try:
            scope.close()
        except Exception as error:  # cleanup of a written-off member's queue
            run.receipt.setdefault("cleanup_error", f"{type(error).__name__}: {error}")
        result = dict(run.receipt)
        result["cuda_scope"] = scope.receipt()
        result["_t"] = (run.t_go, run.t_end)
        results.append(result)
    return results, opened


def _environment():
    import cupy as cp
    import woof
    from woof.wrf_exact import ENABLED
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return {"woof": woof.__version__, "gpuwm_file": woof.__file__, "python": sys.version.split()[0],
            "gil_enabled": bool(getattr(sys, "_is_gil_enabled", lambda: True)()),
            "device": props["name"].decode(), "strict_numerics": bool(ENABLED),
            "GPUWM_WRF_EXACT": os.environ.get("GPUWM_WRF_EXACT", ""),
            "GPUWM_FWD_SPEED": os.environ.get("GPUWM_FWD_SPEED", ""),
            "CUDA_DEVICE_MAX_CONNECTIONS": os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "")}


def _peak_sampler():
    import cupy as cp
    free0, total = cp.cuda.runtime.memGetInfo()
    peak = {"used": total - free0, "start": total - free0, "total": total}
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            free, whole = cp.cuda.runtime.memGetInfo()
            peak["used"] = max(peak["used"], whole - free)
            stop.wait(0.2)

    thread = threading.Thread(target=poll, daemon=True, name="les-batch-memory")
    thread.start()
    return peak, stop


def run_alone(plan, member_id, outdir, *, log=print):
    """The reference: one member, the ordinary default stream and pool."""
    member = plan.member(member_id)
    price = admit_members(plan.shape, (member,))
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    peak, stop = _peak_sampler()
    receipt = run_member(plan.shape, member, outdir, log=log)
    stop.set()
    manifest = {"contract": LES_BATCH_CONTRACT, "mode": "alone", "note": EXPERIMENTAL_NOTE,
                "environment": _environment(), "plan": plan.receipt(), "memory_price": price,
                "members": [receipt],
                "device_used_peak_mib": round(peak["used"] / 2**20, 1),
                "device_used_added_peak_mib": round((peak["used"] - peak["start"]) / 2**20, 1)}
    for item in manifest["members"]:
        item.pop("_t", None)
    (outdir / f"les-batch-manifest-alone-{member_id:04d}.json").write_text(
        json.dumps(manifest, indent=2, default=str) + "\n")
    return manifest


SCHEDULERS = ("threads", "lockstep")


def run_batch(plan, outdir, *, member_ids=None, device_id=0, log=print, fail_member=None, fail_at_step=None,
              scheduler="threads"):
    """All (or the chosen) members in one process on one card, stepped together.

    ``threads``: one host thread per member, each in the ensemble member CUDA
    scope. ``lockstep``: one host thread steps every member in turn, each on
    its own stream. Both run every member's ordinary operations unchanged.
    """
    if scheduler not in SCHEDULERS:
        raise LesBatchRefused(f"scheduler = {scheduler!r}: one of {SCHEDULERS}")
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context
    from woof.ensemble.member_stream import member_cuda_scope
    members = plan.members if member_ids is None else tuple(plan.member(i) for i in member_ids)
    price = admit_members(plan.shape, members, device_id=device_id)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    gate = StartGate(len(members))
    peak, stop = _peak_sampler()
    print_lock = threading.Lock()

    def locked_log(text):
        with print_lock:
            log(text)

    room = _SharedRoom()

    def work(member):
        import cupy as cp
        with member_cuda_scope(device_id=device_id, member_id=member.member_id) as owned, \
                cp.cuda.using_allocator(room.allocator(owned.pool, owned.malloc)):
            result = run_member(plan.shape, member, outdir, gate=gate, log=locked_log,
                                fail_at_step=fail_at_step if member.member_id == fail_member else None)
        result["cuda_scope"] = owned.receipt()
        return result

    t_start = time.perf_counter()
    if scheduler == "threads":
        with ThreadPoolExecutor(max_workers=len(members), thread_name_prefix="les-member") as pool:
            futures = [pool.submit(copy_context().run, work, member) for member in members]
            results = [future.result() for future in futures]
        opened = gate.opened_at
    else:
        import cupy as cp
        with cp.cuda.Device(device_id):
            results, opened = _run_lockstep(plan, members, outdir, log=locked_log,
                                            fail_member=fail_member, fail_at_step=fail_at_step)
    stop.set()
    completed = [r for r in results if r["status"] == "completed"]
    written_off = [r for r in results if r["status"] != "completed"]
    summary = {"members": len(members), "completed": len(completed), "written_off": len(written_off),
               "process_wall_s": round(time.perf_counter() - t_start, 3),
               "device_used_peak_mib": round(peak["used"] / 2**20, 1),
               "device_used_at_start_mib": round(peak["start"] / 2**20, 1),
               "device_used_added_peak_mib": round((peak["used"] - peak["start"]) / 2**20, 1),
               "device_total_mib": round(peak["total"] / 2**20, 1)}
    if completed and opened is not None:
        wall = max(r["_t"][1] for r in completed) - opened
        model = sum(r["timed_model_seconds"] for r in completed)
        summary.update(timed_wall_s=round(wall, 3), timed_model_seconds_total=round(model, 3),
                       model_hours_per_card_hour=round(model / wall, 4))
        locked_log(f"les-batch: {len(completed)} of {len(members)} members completed; timed stepping "
                   f"{wall:.2f} s wall for {model:.1f} model s in total: "
                   f"{model / wall:.3f} model hours per card-hour "
                   f"(peak card memory {summary['device_used_peak_mib']:.0f} MiB)")
    for item in results:
        item.pop("_t", None)
    manifest = {"contract": LES_BATCH_CONTRACT, "mode": "batch", "note": EXPERIMENTAL_NOTE,
                "scheduler": scheduler,
                "execution": "ordinary members, one CUDA stream and pool each, one process, one card",
                "environment": _environment(), "plan": plan.receipt(), "memory_price": price, "summary": summary,
                "members": results}
    (outdir / "les-batch-manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    return manifest


def _restart_words(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        return {key: np.ascontiguousarray(data[key]).tobytes() for key in data.files
                if key != "__gpuwm_restart_header__"}


def _history_words(path):
    import netCDF4
    import numpy as np
    from woof.io.netcdf_serialization import netcdf4_session
    words = {}
    with netcdf4_session(), netCDF4.Dataset(path) as ds:
        ds.set_auto_maskandscale(False)
        for name, variable in ds.variables.items():
            words[name] = np.ascontiguousarray(variable[...]).tobytes()
    return words


def compare_member_dirs(a, b):
    """Byte comparison of two runs of one member: restart arrays and history fields."""
    a, b = Path(a), Path(b)
    result = {"a": str(a), "b": str(b), "files": {}, "identical": True}
    pairs = [("gpuwmrst_final.npz", _restart_words)] + [
        (path.name, _history_words) for path in sorted(a.glob("wrfout_d01_*"))]
    names_b = {path.name for path in b.glob("wrfout_d01_*")}
    names_a = {path.name for path in a.glob("wrfout_d01_*")}
    if names_a != names_b:
        result["identical"] = False
        result["history_names_differ"] = sorted(names_a ^ names_b)
    for name, reader in pairs:
        if not (a / name).exists() or not (b / name).exists():
            result["files"][name] = "missing"
            result["identical"] = False
            continue
        wa, wb = reader(a / name), reader(b / name)
        differing = sorted(k for k in set(wa) | set(wb) if wa.get(k) != wb.get(k))
        result["files"][name] = {"arrays": len(wa), "differing": differing}
        if differing:
            result["identical"] = False
    return result


def _hardware_queues(count):
    """CUDA's hardware work queues per context (CUDA_DEVICE_MAX_CONNECTIONS,
    default 8). With more member streams than queues, launches from
    different members wait on each other in a shared queue. Read when the
    context is made, so it is set before the first CUDA call of the batch
    process; a value already in the environment is kept."""
    if count and "CUDA_DEVICE_MAX_CONNECTIONS" not in os.environ:
        os.environ["CUDA_DEVICE_MAX_CONNECTIONS"] = str(int(count))


def _cmd_run(args):
    plan = load_plan(args.plan)
    print(EXPERIMENTAL_NOTE, flush=True)
    if args.alone is not None:
        manifest = run_alone(plan, args.alone, args.out)
        ok = all(m["status"] == "completed" for m in manifest["members"])
    else:
        ids = None if not args.members else [int(x) for x in args.members.split(",")]
        _hardware_queues(args.max_connections)
        manifest = run_batch(plan, args.out, member_ids=ids, device_id=args.device,
                             fail_member=args.test_fail_member, fail_at_step=args.test_fail_step,
                             scheduler=args.scheduler)
        ok = manifest["summary"]["completed"] > 0
    name = ("les-batch-manifest.json" if args.alone is None
            else f"les-batch-manifest-alone-{args.alone:04d}.json")
    print(f"les-batch manifest: {Path(args.out) / name}", flush=True)
    if not ok:
        print("les-batch: no member completed; each member-receipt.json names the reason", file=sys.stderr)
    return 0 if ok else 1


def _cmd_compare(args):
    rows = []
    a_root, b_root = Path(args.a), Path(args.b)
    names = sorted(p.name for p in a_root.glob("member*") if (b_root / p.name).is_dir())
    for name in names:
        row = compare_member_dirs(a_root / name, b_root / name)
        row["member"] = name
        rows.append(row)
        print(f"{name}: {'IDENTICAL' if row['identical'] else 'DIFFERENT'} "
              + json.dumps({k: (v if isinstance(v, str) else v['differing']) for k, v in row['files'].items()}),
              flush=True)
    verdict = bool(rows) and all(row["identical"] for row in rows)
    print(f"les-batch compare: {len(rows)} members, {'all identical' if verdict else 'NOT identical'}", flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps({"identical": verdict, "members": rows}, indent=2) + "\n")
    return 0 if verdict else 1


def _refusals_named(command):
    def run(args):
        try:
            return command(args)
        except LesBatchRefused as error:
            print(f"les-batch refused: {error}", file=sys.stderr)
            return 2
    return run


def _arguments(parser):
    sub = parser.add_subparsers(dest="les_batch_command", required=True)
    run = sub.add_parser("run", help="run a plan's members together in one process on one card")
    run.add_argument("plan", type=Path, help="plan TOML: [les] shape, [member_defaults], [[member]] rows")
    run.add_argument("--out", type=Path, required=True, help="output folder; one member#### folder per member")
    run.add_argument("--alone", type=int, default=None, metavar="MEMBER_ID",
                     help="run only this member, alone, on the default stream (the identity reference)")
    run.add_argument("--members", default=None, help="comma-separated member ids to run (default: all)")
    run.add_argument("--device", type=int, default=0, help="card index inside CUDA_VISIBLE_DEVICES")
    run.add_argument("--max-connections", type=int, default=32,
                     help="CUDA hardware work queues for the batch process (CUDA_DEVICE_MAX_CONNECTIONS, "
                          "1-32; default 32; 0 leaves CUDA's default of 8)")
    run.add_argument("--scheduler", choices=SCHEDULERS, default="threads",
                     help="threads: one host thread per member (default); lockstep: one host thread "
                          "steps every member in turn, each on its own stream")
    run.add_argument("--test-fail-member", type=int, default=None, help=argparse.SUPPRESS)
    run.add_argument("--test-fail-step", type=int, default=None, help=argparse.SUPPRESS)
    run.set_defaults(func=_refusals_named(_cmd_run))
    compare = sub.add_parser("compare", help="byte comparison of two output folders, member by member")
    compare.add_argument("a", type=Path, help="the first les-batch output folder")
    compare.add_argument("b", type=Path,
                         help="the second les-batch output folder, compared byte for byte with the first, member by member")
    compare.add_argument("--json", type=Path, default=None,
                         help="also write the comparison, member by member, to this JSON file")
    compare.set_defaults(func=_refusals_named(_cmd_compare))


def register_cli(subparsers):
    parser = subparsers.add_parser(
        "les-batch", help="EXPERIMENTAL: many identical-shape idealized large-eddy domains in one process on one card")
    _arguments(parser)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="woof les-batch", description=__doc__.split("\n")[0])
    _arguments(parser)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except LesBatchRefused as error:
        print(f"les-batch refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
