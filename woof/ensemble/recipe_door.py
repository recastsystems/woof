"""The front door for source-trajectory and seeded surface-state ensemble members.

``woof ensemble CONFIG --recipe time-lagged`` (and ``go`` and ``run``, or
``[ensemble] recipe`` in the config) lands here.  The door owns no model
code and no preparation code:

* the member plan is :func:`woof.ensemble.recipes.build_recipe`, the same
  plan ``python -m woof.ensemble.recipes`` prints;
* each member's source trajectory is fetched and prepared by the ordinary
  preparation chain its source already has
  (:func:`woof.regional_preparation.preparation_chains`), from a copy of
  the config whose ``[fetch]`` table names that trajectory;
* the members run through the existing ensemble session
  (:class:`woof.ensemble.production.PreparedEnsembleSession`), which is
  handed each member's own prepared inputs.

Everything a request can be refused for is decided before the run folder
is claimed and before the first member is fetched: the member plan, every
member's own config and chain plan, and the gates the ordinary door asks
(the card, the memory envelope, the geography tree, the renderer, the
products and the disk).  ``--dry-run`` stops after the plan and the member
configs, and spends nothing.

A source recipe member is a real source trajectory. Surface-state recipes
share their unchanged source preparation and apply named, seeded GPU
perturbations independently after each member's ordinary initialization.
Named member rosters share each matching prepared authority and keep
different land selectors and soil layouts in separately bound banks.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from woof.stage_timing import ledger_main


#: Host bytes one member preparation is charged before any preparation of
#: this launch has finished and been measured.  Defect it guards (test host
#: 2026-10-18, AW36): the door started all 32 distinct HRRR preparations at
#: once on a 192-core box whose container cgroup allows 256 GiB, and the
#: kernel killed two producers (exit -9, cgroup oom_kill 2), which stopped
#: the whole ensemble.  After the first preparation ends, the measured peak
#: of the largest finished preparation process replaces this figure.
MEMBER_PREPARATION_HOST_BYTES = 16 * 1024**3
#: Share of the measured host headroom member preparations may hold at once.
MEMBER_PREPARATION_HOST_SHARE = 0.7


class _PreparationAdmission:
    """Admit member preparations against host headroom, not only CPU count.

    Each running preparation is charged ``estimate`` bytes: the configured
    figure until a preparation has finished, then the largest peak resident
    size of any finished preparation process (``RUSAGE_CHILDREN``) with a
    quarter of margin.  A preparation starts when the charges of the running
    ones plus its own fit ``MEMBER_PREPARATION_HOST_SHARE`` of the headroom
    measured when admission opened; one preparation always runs, so a small
    host is slower, never refused.  Unreadable host memory leaves the CPU
    bound alone, as before.

    Slots go in member (card) order: a freed slot goes to the lowest
    waiting member, so the members the forecast binds first (card 0's pair,
    then card 1's) finish first.  Before, any waiting thread took it, and on
    a host that admits fewer preparations than members a member late in the
    roster could hold the slot member 1 was waiting for while the runner
    sat waiting on member 1.
    """

    def __init__(self, cpu_workers):
        import threading
        from woof.ingest.preparation_workers import host_available_bytes
        try:
            headroom = host_available_bytes()
        except Exception:  # noqa: BLE001 - unreadable RAM is unknown, never a refusal
            headroom = None
        self.cpu_workers = max(1, int(cpu_workers))
        self.budget = (None if headroom is None
                       else int(headroom * MEMBER_PREPARATION_HOST_SHARE))
        self.running = 0
        self.peak_running = 0
        self.measured_peak = None
        self.condition = threading.Condition()
        self._waiting = set()

    def estimate(self):
        if self.measured_peak:
            return max(1, int(self.measured_peak * 1.25))
        return MEMBER_PREPARATION_HOST_BYTES

    def limit(self):
        if self.budget is None:
            return self.cpu_workers
        return max(1, min(self.cpu_workers, self.budget // self.estimate()))

    def _measure(self):
        try:
            import resource
            import sys
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            peak = int(peak) * (1 if sys.platform == "darwin" else 1024)
        except Exception:  # noqa: BLE001 - no reading keeps the current estimate
            return
        if peak > 0:
            self.measured_peak = peak

    def __enter__(self):
        return self.acquire()

    def acquire(self, order=None):
        """Wait for a slot; with ``order``, also for every lower waiting member to go first."""
        with self.condition:
            if order is not None:
                self._waiting.add(order)
            try:
                while self.running >= self.limit() or (
                        order is not None and order != min(self._waiting)):
                    self.condition.wait()
            finally:
                if order is not None:
                    self._waiting.discard(order)
            self.running += 1
            self.peak_running = max(self.peak_running, self.running)
            self.condition.notify_all()
        return self

    def __exit__(self, *exc):
        with self.condition:
            self.running -= 1
            self._measure()
            self.condition.notify_all()
        return False

    def receipt(self):
        return {"host_budget_bytes": self.budget, "estimate_bytes": self.estimate(),
                "measured_child_peak_bytes": self.measured_peak,
                "limit_now": self.limit(), "peak_concurrent": self.peak_running,
                "basis": "min of CPU workers and host headroom share / per-preparation peak"}


#: Box fetch sockets one source download needs to make headway; the most
#: downloads that run at once is the box's fetch connection cap over this.
DOWNLOAD_MIN_STREAMS = 4
#: Seconds a newly admitted download is given to lease its sockets before
#: the free-socket probe decides whether another one may start.
DOWNLOAD_SETTLE_SECONDS = 5.0


def _folder_bytes(root):
    total = 0
    for directory, _folders, files in os.walk(root):
        for name in files:
            try:
                total += os.stat(os.path.join(directory, name)).st_size
            except OSError:
                pass
    return total


#: The fewest box slots a member download is started on when the budget is
#: split over more downloads than fit at ``DOWNLOAD_MIN_STREAMS`` each.
DOWNLOAD_SHARE_FLOOR = 2


class _DownloadAdmission:
    """Source downloads run beside the host-RAM preparation slots, each on its own share of the box's sockets.

    A download holds no host-RAM preparation slot (:class:`_PreparationAdmission`):
    it is network work.  Its bound is the box's fetch sockets
    (:mod:`woof.fetch_connections`, shared with every woof process on the
    box).  The door's budget is the box cap less the slots kept for the other
    woof processes (``cap // RESERVE_FRACTION``); each admitted download is
    assigned an even share of what is unassigned, split over the downloads
    still to come (``expected`` less those admitted), and its fetch sizes its
    file pool and chunk streams from that share
    (``fetch_connections.ASSIGNED_SHARE``, set in the member's own thread by
    :class:`_MemberStages`), not from a probe of the sockets free at the
    instant it starts.  A pool is fixed for the life of its fetch, so the floor
    of a share is the even split of the whole budget over every expected
    download (``budget // expected``), held between ``DOWNLOAD_SHARE_FLOOR``
    and ``DOWNLOAD_MIN_STREAMS``: seven ICON members start together on 3-4
    slots each and end together, rather than six on 4 and the seventh alone on
    the 4 the first finisher freed.  A larger set (36 HRRR members) runs
    ``budget // floor`` downloads at once and the rest start in member order
    as shares free, so the earliest members' inputs arrive first.  One
    download always runs.  Every transfer still leases its own slots, so the
    box cap holds whatever is assigned.

    The concrete breakages it prevents: a cold 36-member HRRR ensemble (box J,
    2026-10-24, 3,286 s) ran each leader's download inside its host-RAM slot
    (10 at once), so 10 of 20 downloads queued behind decodes while the link
    sat idle.  And a recorded run (ICON-EU time-lagged x7, 26 Nov
    2026, 1,754 s of preparation, first map at 2,095 s): downloads started 5 s
    apart sized their pools from the sockets free at that instant less the
    reserve, so five of the seven members fetched their 879 DWD objects one at
    a time (one file worker, the serial transport) while the first members'
    sockets went idle as soon as they finished.
    """

    def __init__(self, *, clock=None, free_slots=None, cap=None, expected=None):
        import threading
        import time as _time
        from woof import fetch_connections
        self._clock = clock or _time.monotonic
        self._free_slots = free_slots or fetch_connections.free_slots
        self.cap = int(cap if cap is not None else fetch_connections.max_connections())
        self.reserve = self.cap // fetch_connections.RESERVE_FRACTION
        self.budget = max(1, self.cap - self.reserve)
        self.expected = None if expected is None else max(1, int(expected))
        even = DOWNLOAD_MIN_STREAMS if self.expected is None else self.budget // self.expected
        self.floor = max(1, min(self.budget, max(DOWNLOAD_SHARE_FLOOR, min(DOWNLOAD_MIN_STREAMS, even))))
        self.limit = max(1, self.budget // self.floor)
        self.running = 0
        self.peak_running = 0
        self.admitted = 0
        self.assigned = 0
        self.shares = []
        self._waiting = set()
        self._last_admit = None
        self._first_start = None
        self._last_end = None
        self.bytes = 0
        self.condition = threading.Condition()

    def _admissible(self):
        if self.running == 0:
            return True
        if self.running >= self.limit:
            return False
        return self.budget - self.assigned >= self.floor

    def _share(self):
        free = self.budget - self.assigned
        if self.expected is None:
            # No count of the downloads to come: the unassigned budget over the
            # downloads that are waiting now, this one among them.
            coming = max(1, len(self._waiting))
        else:
            coming = max(1, self.expected - self.admitted)
        return max(1, min(free, max(self.floor, free // coming)))

    def acquire(self, order):
        """Wait for this download's turn; returns the box slots it is assigned."""
        with self.condition:
            self._waiting.add(order)
            try:
                while not (order == min(self._waiting) and self._admissible()):
                    self.condition.wait(timeout=1.0)
                share = self._share()
            finally:
                self._waiting.discard(order)
            self.running += 1
            self.admitted += 1
            self.assigned += share
            self.shares.append(share)
            self.peak_running = max(self.peak_running, self.running)
            self._last_admit = self._clock()
            if self._first_start is None:
                self._first_start = self._last_admit
            self.condition.notify_all()
            return share

    def release(self, folder=None, share=0):
        moved = 0 if folder is None else _folder_bytes(folder)
        with self.condition:
            self.running -= 1
            self.assigned -= int(share or 0)
            self.bytes += moved
            self._last_end = self._clock()
            self.condition.notify_all()

    def receipt(self):
        span = (None if self._first_start is None or self._last_end is None
                else round(self._last_end - self._first_start, 3))
        return {"box_fetch_connection_cap": self.cap, "most_at_once": self.limit,
                "slots_kept_for_other_processes": self.reserve, "door_slot_budget": self.budget,
                "expected_downloads": self.expected, "assigned_shares": list(self.shares),
                "share_floor": self.floor,
                "downloads": self.admitted, "peak_concurrent": self.peak_running,
                "folder_bytes": self.bytes, "span_seconds": span,
                "mean_mib_per_second": (None if not span else round(self.bytes / span / 2**20, 2)),
                "basis": "outside the host-RAM preparation slots; each download sized from its assigned even share of the box budget"}


def _composes_companion(source) -> bool:
    """Does SOURCE's preparation compose a companion run with each member (REFS: the whole CONUS RRFS)?

    Read from the source's packaged composition (a binding that declares a
    ``companion``), never from its name.
    """
    from woof.mapped_direct import _companion_roles
    from woof.source_adapters import get_source_adapter
    from woof.source_authorities import packaged_authorities
    try:
        profile = get_source_adapter(str(source)).packaged_profile
        return profile is not None and bool(_companion_roles(packaged_authorities(profile)["composition"]))
    except (ValueError, KeyError, OSError):
        return False


def _companion_sharers(plans) -> int:
    """The most members that lay one companion run (a source at a cycle) over columns of their own."""
    from collections import Counter
    members = {(str(plan.member.trajectory.source), plan.member.trajectory.cycle, plan.member.trajectory.member)
               for plan in plans if _composes_companion(plan.member.trajectory.source)}
    return max(Counter((source, cycle) for source, cycle, _ in members).values(), default=0)


class _MemberStages:
    """Which bound one member preparation is under, from the stages it enters.

    Its fetch stage (a leader's download) runs under the download admission
    and outside the host-RAM slots; the first stage after it (the decode,
    whatever the chain calls it) takes a host-RAM slot, so a decode starts
    only once its inputs are on disk.  A follower's fetch only verifies its
    leader's folder, so it takes no download admission.  Leaving the
    download releases the folder's followers.
    """

    def __init__(self, *, admission, downloads, order, leader, folder, fetched):
        import threading
        import time as _time
        self._clock = _time.monotonic
        self._lock = threading.RLock()
        self.admission, self.downloads = admission, downloads
        self.order, self.leader, self.folder, self.fetched = order, leader, folder, fetched
        self.download_held = self.slot_held = False
        self.timings = {}
        self._download_began = None
        self._share = 0
        self._share_token = None

    def __call__(self, event, fields):
        if event != "stage_started":
            return
        with self._lock:
            if fields.get("stage") == "fetch":
                if self.leader and not (self.download_held or self.slot_held
                                        or "download_seconds" in self.timings):
                    waited = self._clock()
                    share = self.downloads.acquire(self.order)
                    self._download_began = self._clock()
                    self.timings["download_admission_wait_seconds"] = round(
                        self._download_began - waited, 3)
                    self.download_held = True
                    if isinstance(share, int) and not isinstance(share, bool) and share > 0:
                        # This thread's fetch sizes its pool from the assigned
                        # share (fetch_connections.process_share), not from the
                        # sockets free at the instant it starts.
                        from woof import fetch_connections
                        self._share = share
                        self._share_token = fetch_connections.ASSIGNED_SHARE.set(share)
                        self.timings["download_assigned_slots"] = share
                return
            self._enter_slot()

    def _leave_download(self):
        if self.download_held:
            self.download_held = False
            self.timings["download_seconds"] = round(self._clock() - self._download_began, 3)
            if self._share_token is not None:
                from woof import fetch_connections
                try:
                    fetch_connections.ASSIGNED_SHARE.reset(self._share_token)
                except ValueError:  # left from another context: this one must not keep the share
                    fetch_connections.ASSIGNED_SHARE.set(None)
                self._share_token = None
            self.downloads.release(self.folder, share=self._share)
            self._share = 0
        if self.fetched is not None:
            self.fetched.set()

    def _enter_slot(self):
        if self.slot_held:
            return
        self._leave_download()
        waited = self._clock()
        self.admission.acquire(self.order)
        self.slot_held = True
        self.timings["preparation_slot_wait_seconds"] = round(self._clock() - waited, 3)

    def close(self):
        with self._lock:
            self._leave_download()
            if self.slot_held:
                self.slot_held = False
                self.admission.__exit__(None, None, None)

#: The recipes a front door can select.  ``input-ensemble`` is the
#: automatic choice for a source with operational members and
#: ``recentered`` has no observation-calibrated amplitude, so neither is
#: a door option here.
RECIPES = ("wofs", "time-lagged", "multi-model", "surface-state", "member-roster")

RECEIPT_NAME = "ensemble-recipe.json"
RECEIPT_SCHEMA = "gpuwm-ensemble-recipe-door.v1"
#: Where the traceback of a failure that is not a stage's own exit goes,
#: beside the receipt that names it.
FAILURE_LOG_NAME = "ensemble-recipe-failure.log"


class RecipeRefusal(ValueError):
    """A recipe request this door will not run, in one sentence."""


def requested(args) -> bool:
    """Did the command line ask for a recipe?  The config is asked separately."""
    return getattr(args, "recipe", None) is not None or getattr(args, "trajectories", None) is not None


def configured(config) -> bool:
    """Does the config's own ``[ensemble]`` table select a recipe?"""
    import tomllib

    from woof.config_authority import CONFIG_SOURCE_ENV, read_config_authority

    path = Path(config)
    # Read through the config authority, as the run itself reads it.  A
    # multi-run child is bound to the bytes its supervisor captured; the
    # original file may have been edited since, and reading it here let
    # those later bytes decide whether the child runs as a recipe
    # ensemble or as one forecast.  Outside a capture the authority reads
    # the file itself.
    if not os.environ.get(CONFIG_SOURCE_ENV) and not path.is_file():
        return False
    try:
        payload = read_config_authority(path).payload
        table = tomllib.loads(payload.decode("utf-8-sig")).get("ensemble")
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return False
    return isinstance(table, dict) and (table.get("recipe") is not None
        or bool(table.get("trajectories")) or bool(table.get("member_variants")))


def refuse_continuation(command, config) -> None:
    """``woof resume`` and ``woof branch`` on a config that selects a recipe.

    Breakage it prevents: a checkpoint holds ONE prepared trajectory, so
    the continued run would be N copies of it under a config that asks
    for N different source trajectories.  The session refused that only
    at the forecast stage, after the card was locked and a worker started.
    """
    if config is None or not configured(config):
        return
    raise RecipeRefusal(
        f"woof {command} continues one prepared trajectory from its checkpoint, and "
        f"{Path(config).name} selects an ensemble recipe, whose members each come from "
        "their own source trajectory: every continued member would be a copy of the "
        "checkpointed one. "
        + ("The folder holds no ensemble-restart.json, which an ensemble writes beside its members' first "
           "checkpoints. Next: name the ensemble's own run folder with --outdir and every member continues, or "
           "start again with woof ensemble CONFIG" if command == "resume" else
           "Next: woof ensemble CONFIG --recipe time-lagged starts a "
           f"recipe ensemble; remove [ensemble] recipe and trajectories to {command} this run"))


def refuse_unsupervised(args) -> None:
    """Refuse the ``woof run`` supervision flags a recipe does not consume.

    A recipe ensemble under ``woof run`` runs in the calling process,
    ahead of the supervisor: no worker, no card lock, no fresh-process
    recovery and no checkpoint to continue.  Breakage it prevents: each of
    these flags was parsed and read by nothing, so the run exited 0
    without doing what its command line said, most visibly a ``--gpu-uuid``
    pin on a multi-card host whose members then ran on every visible card.
    """
    given = [(flag, why) for flag, stated, why in (
        ("--restart", getattr(args, "restart", None) is not None,
         "it continues one forecast from its checkpoint, and a recipe ensemble "
         "prepares and starts every member from its own source, so the run "
         "would be a fresh fetch and forecast in place of the continuation"),
        ("--gpu-uuid", getattr(args, "gpu_uuid", None) is not None,
         "it pins and locks one card for a supervised worker, and the members "
         "run in this process on every visible card with no lock, so they "
         "would land on cards the pin excludes (set CUDA_VISIBLE_DEVICES to "
         "the cards this ensemble may use)"),
        ("--supervisor-max-restarts", getattr(args, "supervisor_max_restarts", 3) != 3,
         "there is no supervised worker to restart, so a member that fails "
         "ends the run whatever the count"),
        ("--prep-timeout", getattr(args, "prep_timeout", None) is not None,
         "no supervisor watches a preparation heartbeat on this route, so "
         "the timeout would never fire"),
        ("--allow-shared-gpu", bool(getattr(args, "allow_shared_gpu", False)),
         "no exclusive-card check runs on this route for it to relax"),
        ("--health-debug", bool(getattr(args, "health_debug", False)),
         "the phase health hooks are not handed to the member forecasts, so "
         "the run would report no attribution as if none were needed"),
        ("--preprocess-backend", getattr(args, "preprocess_backend", None) is not None,
         "it pins a [case_data] config's preparation, and each member is "
         "prepared by its source's own chain, which does not read it"),
        ("--directory-input-hash", getattr(args, "directory_input_hash", None) is not None,
         "it sets how a supervised run binds its declared directory inputs, "
         "and this route starts no supervised run to bind them"),
    ) if stated]
    if given:
        raise RecipeRefusal(
            "An ensemble recipe under woof run runs in this process, unsupervised "
            "and with no checkpoint to resume, and does not use "
            + ", ".join(flag for flag, _ in given) + ": "
            + "; ".join(f"{flag}: {why}" for flag, why in given)
            + ". Next: omit " + ("it" if len(given) == 1 else "them") + ".")


def load_trajectories(path):
    """``--trajectories FILE``: a JSON or TOML list of ``{source, cycle[, member]}``.

    The reader is :func:`woof.ensemble.recipes.load_trajectories`, which
    the planning door shares; this door's refusals stay its own class.
    """
    from woof.ensemble.recipes import load_trajectories as load

    return load(path, refusal=RecipeRefusal)


def flag_overrides(args) -> dict:
    """The ``--recipe`` and ``--trajectories`` flags as request overrides."""
    listed = getattr(args, "trajectories", None)
    return {"recipe": getattr(args, "recipe", None),
            "family_weights": getattr(args, "family_weights", None),
            "trajectories": None if listed is None else load_trajectories(listed)}


def _utc(value):
    from woof.ensemble.recipes import trajectory_time

    return trajectory_time(value, refusal=RecipeRefusal)


def max_lag_hours_flag(args) -> int | None:
    """``--max-lag-hours`` as the recipe plan takes it, or None where the door has no such flag."""
    value = getattr(args, "max_lag_hours", None)
    return None if value is None else int(value)


def plan_recipe(request, payload, experiment, *, cycle=None, max_lag_hours=None):
    """The member plan for this config, without downloading or touching a card.

    ``cycle`` asks for the same plan at another base cycle, the window
    moved with it and nothing written: ``--cycle`` with ``--readiness``
    answers for that cycle's member windows without re-timing the config.

    ``max_lag_hours`` is ``--max-lag-hours``: the oldest earlier cycle a
    time-lagged roster may take (None: build_recipe's default, 24 h).
    Breakage it prevents: the flag was parsed and dropped on this route, so
    ``--recipe time-lagged --max-lag-hours 6`` took cycles up to 24 h old
    and the run did not do what its command line said.

    A plain member count (no recipe named) whose plan is refused leads with
    what the request would otherwise have been, N copies of one forecast
    (:func:`woof.ensemble.member_inputs.planned_refusal`).  Only the
    plan's own refusals take that lead.  The gates the door asks after the
    plan (the card, the memory envelope, the geography tree, the renderer,
    the disk) are not about where the members come from, and a card
    refusal that opened with "N copies of one forecast" right under a
    printed member plan said the opposite of what had happened.
    """
    try:
        return _member_plan(request, payload, experiment, cycle, max_lag_hours)
    except RecipeRefusal as refusal:
        from woof.ensemble.member_inputs import needs_member_sources, planned_refusal
        if not needs_member_sources(request):
            raise
        raise RecipeRefusal(planned_refusal(request, refusal)) from refusal


def _base_run(fetch, start_cycle):
    """The run the config's own source makes the edges from: the nominal cycle where the source runs one then, else
    the boundary run a paired start names (``boundary_cycle_offset_hours``).

    Breakage it prevents: an ensemble started from HRRR's 16Z analysis under GFS's 12Z edges named GFS's 16Z cycle
    as its base trajectory, which GFS does not run, so every ensemble with a paired start outside 00, 06, 12 and 18Z
    was refused ("gfs-pressure does not declare the selected initialization hour")."""
    from woof.source_cycles import cycle_grid_for
    if not fetch.get("boundary_cycle_offset_hours"):
        return start_cycle
    grid = cycle_grid_for(str(fetch["source"]))
    if grid is None or start_cycle.hour in grid.hours:
        return start_cycle
    from woof.initial_source import boundary_fetch_request
    try:
        resolved = boundary_fetch_request({**fetch, "cycle": start_cycle.strftime("%Y-%m-%dT%H")})
    except ValueError as error:
        raise RecipeRefusal(str(error)) from error
    return _utc(str(resolved["cycle"]))


def _member_plan(request, payload, experiment, cycle, max_lag_hours=None):
    from woof.ensemble.recipes import SourceTrajectory, build_recipe

    fetch = payload.get("fetch")
    if not isinstance(fetch, dict) or not {"source", "cycle"} <= fetch.keys():
        # Breakage it prevents: a [case_data] config names the local files
        # of ONE trajectory, so every member would run the same inputs and
        # the ensemble would report spread it does not have.
        raise RecipeRefusal(
            "an ensemble recipe fetches and prepares each member's own source "
            "trajectory, and this config has no [fetch] source and cycle. "
            "Next: woof domain --help")
    start = _utc(experiment.start_time)
    end = start + timedelta(seconds=float(experiment.run_seconds))
    lead = fetch.get("forecast_start_hour", 0)
    base_cycle = _utc(str(fetch["cycle"]))
    if base_cycle + timedelta(hours=int(lead)) != start:
        raise RecipeRefusal(
            "[fetch].cycle plus forecast_start_hour is not [experiment].start_time, "
            "so the base member's own window is ambiguous. Next: regenerate the "
            "config with woof domain")
    if cycle is not None:
        moved = _utc(cycle)
        start, end, base_cycle = start + (moved - base_cycle), end + (moved - base_cycle), moved
    # The config's own source member is the base trajectory's, and a
    # time-lagged roster keeps it at every lagged cycle.  A multi-model
    # roster runs the listed trajectories, each naming its own member.
    member = fetch.get("member") if request.recipe in ("time-lagged", "surface-state", "member-roster") else None
    try:
        trajectories = tuple(SourceTrajectory(str(item["source"]), _utc(item["cycle"]), item.get("member"))
                             for item in request.trajectories)
        # A plain member count (no recipe named) is the planner's automatic
        # choice: the operational ensemble the source's adapter row declares.
        variants = tuple(getattr(request, "member_variants", ()) or ())
        recipe = build_recipe(source=str(fetch["source"]), cycle=_base_run(fetch, base_cycle), start=start, end=end,
                            count=request.members, base_seed=request.base_seed,
                            kind=request.recipe or "auto", trajectories=trajectories,
                             member=None if member is None else str(member),
                             perturbation=request.perturbation, member_variants=variants,
                             **({} if max_lag_hours is None else {"max_lag_hours": max_lag_hours}))
        from dataclasses import replace
        return replace(recipe, selection_roster=tuple(request.trajectories))
    except RecipeRefusal:
        raise
    except ValueError as error:
        if request.recipe is None:
            from woof.ensemble.member_inputs import no_automatic_members
            raise RecipeRefusal(no_automatic_members(
                str(fetch["source"]), request.members, error)) from error
        raise RecipeRefusal(str(error)) from error


def _crop_box(raw, experiment, source):
    """The domain's own crop box for ``source``, or None when its fetch takes none.

    A member from another model does not inherit the config's ``area``:
    that box was bounded by the config's own source.  It is computed from
    the domain the way ``woof domain`` computes it, bounded by this
    source's coverage, so it exists whether or not the config's own
    ``[fetch]`` table carries one.
    """
    from woof import domain_wizard as wizard

    if not wizard.source_fetch_takes_a_crop_box(source):
        return None
    root = experiment.root.run
    return wizard.fetch_area_hint(raw["projection"], root.nx, root.ny,
                                  source=source, root_dx_m=root.dx)


def member_fetch(raw, experiment, recipe, member) -> dict:
    """The ``[fetch]`` table that acquires one member's trajectory.

    A member of the config's own source keeps the config's table and
    changes its cycle, its start lead and its source member.  A member
    from another model gets that model's own table: its forcing cadence
    and, where its fetch crops at the publisher, the domain's crop box.
    The config's product and provider hints do not carry over to another
    model: that model's own fetch route answers those.
    """
    from woof.source_adapters import get_source_adapter

    authored = (raw.get("ensemble") or {}).get("member_fetches")
    if authored:
        return dict(authored[member.index])
    trajectory = member.trajectory
    first, last = recipe.acquisition_window(trajectory)
    stamp = trajectory.cycle.strftime("%Y-%m-%dT%H")
    if trajectory.source == recipe.base.source:
        fetch = dict(raw["fetch"])
        fetch["cycle"] = stamp
        # Authored forcing can bracket a shorter forecast on its native clock.
        # Keep a covering cycle-start window instead of shrinking it off clock.
        if not (first == 0 and not fetch.get("forecast_start_hour", 0)
                and int(fetch.get("hours", 0)) >= last):
            fetch["hours"] = last - first
        fetch.pop("forecast_start_hour", None)
        if first:
            fetch["forecast_start_hour"] = first
    else:
        cadence = get_source_adapter(trajectory.source).forcing_interval_seconds
        fetch = {"source": trajectory.source, "cycle": stamp, "hours": last - first,
                 **({} if cadence is None or get_source_adapter(trajectory.source).acquisition_owner
                    else {"cadence": max(1, int(cadence) // 3600)}),
                 **({"forecast_start_hour": first} if first else {})}
        area = _crop_box(raw, experiment, trajectory.source)
        if area is not None:
            fetch["area"] = area
    fetch.pop("member", None)
    if trajectory.member is not None:
        fetch["member"] = trajectory.member
    selected = recipe.selection_roster[member.index] if recipe.selection_roster else {}
    if selected.get("fetch_root"):
        fetch["reuse_fetch"] = str(Path(selected["fetch_root"]).expanduser().resolve())
    return fetch


def member_label(member) -> str:
    trajectory = member.trajectory
    return (f"member {member.index} ({trajectory.source} {trajectory.cycle:%Y-%m-%dT%H}Z"
            + ("" if trajectory.member is None else f" member {trajectory.member}") + ")")


def _names_folder(experiment, directory) -> bool:
    """Whether a loaded member experiment carries its own folder's path.

    The loader anchors relative file paths to the config's folder; an
    experiment that names no part of its folder is the same object for the
    same document in any sibling folder, so its load can be shared.
    """
    text = repr(experiment)
    directory = Path(directory)
    return any(str(path) in text for path in {directory, directory.resolve()})


def member_configuration(raw, config, wps, recipe, member, directory, *, original=None,
                         loaded=None):
    """Write the config and WPS namelist that prepare one member's trajectory.

    The domain and clock remain the original document. Source recipes
    change only the ``[fetch]`` table (:func:`member_fetch`): it names this
    member's source and cycle and the lead at which that cycle reaches the
    shared start time.  A member from another model takes that model's own
    forcing cadence, and its WPS namelist is rewritten for it by the
    ordinary writer. A named member roster also sets that member's existing
    land selectors before the ordinary source preparation reads them.

    ``original`` is ``load_experiment(config)``, loaded once by a caller
    that configures every member of one recipe (:func:`review_members`,
    the run's own member loop).  ``config`` carries the whole roster in
    its ``[ensemble]`` table, so loading it again for each member made a
    1,000-member dry run spend about 10 min reading the same file.  A
    member with its own selected configuration always loads that file.

    ``loaded`` (document text -> loaded experiment) lets a review share
    one load among members whose written documents are byte-identical (a
    physics ladder of 1,000 members has a few dozen); a document whose
    load names its own folder is never shared (:func:`_names_folder`).
    """
    from woof.experiment import load_experiment
    from woof.toml_document import emit_experiment_toml

    trajectory = member.trajectory
    selected = recipe.selection_roster[member.index] if recipe.selection_roster else {}
    if selected.get("tracks") and not selected.get("configuration"):
        raise RecipeRefusal("track-selected trajectory needs its own cyclone-setup configuration; "
                            "using the shared config would seed every moving nest on the same track")
    if selected.get("configuration"):
        import tomllib
        chosen = Path(selected["configuration"])
        if not chosen.is_file() or hashlib.sha256(chosen.read_bytes()).hexdigest() != selected.get("configuration_sha256"):
            raise RecipeRefusal("member configuration differs from the selected cyclone-setup bytes")
        config = chosen
        raw = tomllib.loads(chosen.read_text(encoding="utf-8"))
        original = None
    if original is None:
        original = load_experiment(config)
    if selected.get("configuration"):
        from woof.ensemble.recipes import SourceTrajectory
        fetch = raw.get("fetch", {})
        actual = SourceTrajectory(fetch["source"], _utc(fetch["cycle"]), fetch.get("member"))
        if actual.identity != trajectory.identity:
            raise RecipeRefusal("member configuration belongs to another source trajectory")
        from datetime import timezone
        if (original.start_time.replace(tzinfo=timezone.utc) != recipe.start
                or original.run_seconds != (recipe.end-recipe.start).total_seconds()):
            raise RecipeRefusal("member configuration belongs to another forecast window")
    # The [ensemble] table (the whole roster) is dropped before the copy,
    # not after it: copying it once per member was quadratic in members.
    changed = deepcopy({key: value for key, value in raw.items() if key != "ensemble"})
    if recipe.member_variants:
        from woof.ensemble.member_variants import variant_configuration
        changed = variant_configuration(changed, recipe.member_variants[member.index])
    changed["fetch"] = member_fetch(raw, original, recipe, member)
    from woof.ensemble.wofs_recipe import per_member_route, selection_owner
    from woof.source_adapters import get_source_adapter
    adapter = get_source_adapter(trajectory.source)
    owner = selection_owner(adapter)
    if (not (raw.get("ensemble") or {}).get("member_fetches")
            and owner is not None and hasattr(owner, "batch_fetch_hints")
            and trajectory.member is not None):
        # Explicit source recipes share the same batch contract as the WoFS
        # ladder. Bind the complete family/cycle roster before the first fetch.
        peers = [peer for peer in recipe.members if (
            peer.trajectory.source == trajectory.source
            and peer.trajectory.cycle == trajectory.cycle)]
        family_key = hashlib.sha256(trajectory.source.encode()).hexdigest()[:12]
        root = (Path(config).resolve().parent / str(raw["fetch"].get("out", "data")) /
                family_key / trajectory.cycle.strftime("%Y%m%dT%H%M%S")).resolve()
        fetches = [owner.member_fetch_hints(member_fetch(raw, original, recipe, peer),
            peer.trajectory.member, window_seconds=(recipe.end - trajectory.cycle).total_seconds(),
            root=root) for peer in peers]
        bound = owner.batch_fetch_hints(fetches)
        if len(bound) != len(peers):
            raise RecipeRefusal("selection owner changed the planned member count")
        changed["fetch"] = bound[peers.index(member)]
    if per_member_route(trajectory.source) and not adapter.ensemble_preparation_owner:
        changed.pop("case_data", None)
    static = changed.get("static")
    if isinstance(static, dict) and isinstance(static.get("highres"), dict):
        # Only a declared [static.highres] has a cache_root to pin: a
        # [static] that names only a source parses to a disabled carrier
        # holding the default root, and writing that root alone made a
        # [static.highres] with no `enabled`, which refused every member
        # of a base that names a static source (what `woof domain`
        # emits for a source whose metadata declares one).
        from woof.static.highres_production import parse_static_table
        carrier = parse_static_table(changed["static"], source=str(config),
                                     base_dir=Path(config).resolve().parent)
        if carrier is not None and getattr(carrier, "cache_root", None) is not None:
            changed.setdefault("static", {}).setdefault("highres", {})["cache_root"] = str(
                carrier.cache_root.resolve())
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "experiment.toml"
    if adapter.ensemble_preparation_owner:
        from importlib import import_module
        import_module(adapter.ensemble_preparation_owner).configure_member(
            changed, target=target, original=Path(config))
    text = emit_experiment_toml(changed)
    target.write_text(text, encoding="utf-8")
    shareable = (loaded is not None and not adapter.ensemble_preparation_owner
                 and not selected.get("configuration"))
    experiment = loaded.get(text) if shareable else None
    if experiment is None:
        experiment = load_experiment(target)
        if shareable and not _names_folder(experiment, directory):
            loaded[text] = experiment
    namelist = directory / "experiment.namelist.wps"
    if selected.get("configuration"):
        from woof.companion_domains import configuration_wps_namelist
        namelist = configuration_wps_namelist(target, experiment, raw=changed, into=directory)
    elif trajectory.source == recipe.base.source:
        namelist.write_bytes(Path(wps).read_bytes())
    else:
        from woof.companion_domains import candidate_wps_text
        namelist.write_text(candidate_wps_text(changed, original, experiment, target,
                                               original_wps=Path(wps)), encoding="utf-8")
    return target, namelist, experiment


@dataclass(frozen=True)
class MemberPlan:
    """One member, reviewed: its trajectory, its fetch table and its chain."""

    member: object
    fetch: dict
    chain: str
    start_lead: int
    experiment: object
    #: The reviewed copy of the member's config, in the review's scratch
    #: folder: there while the gates are asked, gone before the run.
    config: Path
    preparation_key: str = ""
    variant_name: str | None = None
    memory_key: str = ""
    source_key: str = ""
    physics_tail: str = ""

    @property
    def line(self) -> str:
        trajectory = self.member.trajectory
        return (f"member {self.member.index}"
                + ("" if self.variant_name is None else f" ({self.variant_name})")
                + f": {trajectory.source} "
                f"{trajectory.cycle:%Y-%m-%dT%H}Z"
                + ("" if trajectory.member is None else f" member {trajectory.member}"))


def _posting(options) -> dict:
    """The host pin and posting rule a door carries into every member's fetch."""
    return {key: options[key] for key in ("transport", "as_posted", "late_after_minutes",
                                               "when_late")
            if options.get(key) is not None}


def review_members(raw, config, wps, recipe, *, scratch, options=None, original=None):
    """Build every member's config and ask its chain's own plan, before any fetch.

    Breakage it prevents: a member its chain cannot prepare (a table its
    fetch refuses, a host its source cannot pin, a domain outside its
    grid, a chain plan with a missing key) was found only when the loop
    reached it, after every earlier member had been downloaded and
    prepared.  The configs are written to ``scratch``, a folder outside
    the output folder that the caller discards; the run writes them again
    into its own folder.
    """
    import tomllib

    from woof import regional_preparation, runplan
    from woof.go_cli import pinned_transport
    from woof.source_coverage import config_source_coverage_refusal

    options = options or {}
    posting = _posting(options)
    chains = regional_preparation.preparation_chains()
    scratch = Path(scratch)
    plans = []
    # Members whose written documents are byte-identical (one physics arm on
    # one cycle, under many seeds) share one load, one chain review and one
    # binding: each is a function of the document alone once its load names
    # no member folder (member_configuration's ``loaded``).  Reviewing every
    # copy again made a 1,000-member dry run take minutes.
    loaded, reviewed, bindings = {}, set(), {}
    from woof.ensemble.member_variants import preparation_binding_key, preparation_binding_parts
    for member in recipe.members:
        source = member.trajectory.source
        try:
            if original is None:
                from woof.experiment import load_experiment
                original = load_experiment(config)
            target, namelist, experiment = member_configuration(
                raw, config, wps, recipe, member, scratch / f"member-{member.index:03d}",
                original=original, loaded=loaded)
            text = target.read_text(encoding="utf-8")
            shared = loaded.get(text) is experiment
            document = tomllib.loads(text)
            table = document["fetch"]
            chain = regional_preparation.member_preparation_chain(source)
            if chain not in chains:
                raise RecipeRefusal(f"its source's route ({chain}) has no prepare-only chain")
            pinned_transport(table, posting.get("transport"))
            seen = (chain, source, text, Path(namelist).read_bytes()) if shared else None
            if seen is None or seen not in reviewed:
                uncovered = config_source_coverage_refusal(experiment, source)
                if uncovered is not None:
                    raise RecipeRefusal(uncovered)
                # The chain's own review of the config, read from its row: for
                # the native chain its planner (the keys its stages need, the
                # preparation preconditions and the profile), for the hourly
                # chain the namelists it runs from.
                review = regional_preparation.preparation_chain_reviews().get(chain)
                if review is not None:
                    review(target, experiment, raw=document, scratch=scratch, posting=posting)
                if seen is not None:
                    reviewed.add(seen)
        except ValueError as error:
            raise RecipeRefusal(
                f"{member_label(member)} cannot be prepared: {error}") from error
        key = (member.trajectory.identity, source, text) if shared else None
        if key is None or key not in bindings:
            binding = preparation_binding_parts(member.trajectory.identity, document, experiment=experiment)
            memory_key = preparation_binding_key(source,
                {name: value for name, value in document.items() if name != "fetch"},
                experiment=experiment)
            if key is not None:
                bindings[key] = (binding, memory_key)
        else:
            binding, memory_key = bindings[key]
        variant_name = None
        if recipe.member_variants:
            variant = recipe.member_variants[member.index]
            variant_name = variant["name"]
        plans.append(MemberPlan(member, table, chain,
                                 recipe.acquisition_window(member.trajectory)[0],
                                 experiment, target, binding.key, variant_name,
                                 memory_key, binding.source_key, binding.physics_tail))
    if recipe.member_variants:
        from woof.ensemble.member_variants import require_distinct_variants
        try:
            require_distinct_variants(raw, recipe.member_variants,
                                     experiments=[plan.experiment for plan in plans],
                                     trajectories=tuple(member.trajectory for member in recipe.members),
                                     fetches=tuple(plan.fetch for plan in plans)
                                     if (raw.get("ensemble") or {}).get("member_fetches") else ())
        except ValueError as error:
            raise RecipeRefusal(str(error)) from error
    return tuple(plans)


class _MemberPreparationLedger:
    """One member's preparation spans in the ledger its siblings share.

    Members prepare concurrently in one process, so their same-named spans
    (fetch.inputs, prep.inputs, post.orchestration) pair by ``span_id``, the
    way :func:`woof.ensemble.timeline.member_timeline` tags each member's
    forecast steps.
    """

    def __init__(self, ledger, member_id):
        self._ledger, self._member_id = ledger, member_id

    def emit(self, stage, phase="mark", *, attrs=None, **clocks):
        return self._ledger.emit(stage, phase, attrs={
            **(attrs or {}), "member_id": self._member_id,
            "span_id": f"ensemble-prepare-{self._member_id}"}, **clocks)


def _fetch_seconds(directories, start_unix, end_unix):
    """Wall seconds of [start, end] in which at least one member was fetching.

    Read from each member preparation's own stage events, so the ensemble's
    fetch and prepare split is measured, not apportioned.
    """
    from woof.timeline.report import union_seconds

    spans = []
    for directory in directories:
        try:
            lines = (Path(directory) / "prepare-events.jsonl").read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        opened = None
        for line in lines:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get("stage") != "fetch" or not isinstance(event.get("emitted_unix_ms"), (int, float)):
                continue
            at = event["emitted_unix_ms"] / 1000.0
            if event.get("event") == "stage_started":
                opened = at
            elif event.get("event") == "stage_finished" and opened is not None:
                begin, end = max(opened, start_unix), min(at, end_unix)
                if end > begin:
                    spans.append((begin, end))
                opened = None
    return union_seconds(spans)


def member_download_request(config, experiment, options=None):
    """The request a member's chain fetch makes, and its cache key.

    Keyed on the request the chain's fetch stage makes: the model top this
    config's ladder needs and the host the door pins.
    """
    import tomllib

    from woof.go_cli import fetch_request, managed_download_key, pin_request, pinned_transport

    posting = _posting(options or {})
    hints = tomllib.loads(Path(config).read_text(encoding="utf-8"))["fetch"]
    pinned, _basis = pinned_transport(hints, posting.get("transport"))
    request = pin_request(fetch_request(hints, p_top=experiment.vertical.p_top), pinned)
    return request, managed_download_key(request)


class _SharedDownloads:
    """One download per shared source folder; its other members wait for it.

    Members whose preparations make the same fetch request (one earlier
    HRRR cycle under several physics tails, say) share one download
    folder.  The first preparation of a folder is its downloader; every
    other one waits here, before it takes a preparation slot, until the
    downloader has left its download (its first stage after the fetch, or
    the end of its preparation, whichever is first; :class:`_MemberStages`),
    and then runs its own chain, whose fetch finds the folder complete and
    only verifies it.  The concrete breakage it prevents: a
    36-member HRRR ensemble (2026-10-24) ran every such fetch at once; the
    losers sat in their CPU slots on the folder's writer lock, and member
    4 refused after 600 s while its sibling was still downloading.
    """

    def __init__(self):
        import threading
        self._guard = threading.Lock()
        self._folders = {}

    def claim(self, key, member_id, folder):
        """``(leader, row)`` for this request key; ``folder()`` names it once."""
        import threading
        with self._guard:
            row = self._folders.get(key)
            if row is not None:
                return False, row
            row = {"folder": folder(), "member_id": member_id, "fetched": threading.Event()}
            self._folders[key] = row
            return True, row


#: The preparation stages after which a chained head is on disk: the head
#: is published, then the remaining forcing times start.
_HEAD_STAGES = frozenset({("prepared_head", "finished"), ("root_boundaries", "started")})


class _HeadWatch:
    """Find a member preparation's chained head once it is published.

    Called with every event the preparation relays.  After the head stage
    it looks for ``boundary-stream/head.json`` under the member's
    ``prepare`` folder (downloads skipped), takes it only when this
    preparation wrote it (created at or after ``since``) and it is chained,
    and hands ``(prepared_root, head_sha256)`` to ``on_head`` once.  A head
    published at its seal, or none, leaves the door waiting for the seal as
    before.

    Only a published head is taken (:func:`woof.ingest.boundary_stream.
    published_heads`): never one still in the route's ``.tmp-*`` staging
    folder, which the route renames a moment later.  The watch also runs
    on other members' head events (the preparation relay is process-wide),
    so it can look while this member is between writing its head and that
    rename; a staging head bound then failed the run (3.0.16).  One lock
    keeps ``on_head`` to one call when several members' threads ask at once.
    """

    def __init__(self, folder, on_head, *, since):
        import threading
        self.folder, self.on_head, self.since = Path(folder), on_head, float(since)
        self.found = None
        self._lock = threading.Lock()

    def __call__(self, event, fields):
        if self.found is not None or event != "warning":
            return
        stage = fields.get("preparation") if fields.get("code") == "preparation_progress" else None
        if not isinstance(stage, dict) or (stage.get("stage"), stage.get("event")) not in _HEAD_STAGES:
            return
        from woof.ingest.boundary_stream import fresh_chained_head
        with self._lock:
            if self.found is not None:
                return
            for path in self._head_documents():
                root = path.parent.parent
                head = fresh_chained_head(root, since=self.since)
                if head is not None:
                    self.found = (root, str(head["head_sha256"]))
                    break
            else:
                return
        self.on_head(*self.found)

    def _head_documents(self):
        from woof.ingest.boundary_stream import published_heads
        if not self.folder.is_dir():
            return []
        return published_heads(self.folder, skip=("downloads",))


def prepare_member(config, experiment, *, source, directory, downloads, geog_root,
                   recipe_sha256, options=None, composition_bank=None,
                   composition_source_key=None, member_id=None, download_dir=None,
                   stage_gate=None, on_head=None):
    """Prepare every domain from one trajectory through its ordinary source chain.

    The chain consumes this member's complete experiment, including its
    nests.  Its prepare-only result names the sealed tree when there is
    more than one domain, so no child can inherit another member's inputs.
    ``download_dir`` is the folder the door chose for this request (see
    :class:`_SharedDownloads`); ``stage_gate(event, fields)`` sees every
    event before it is written and may block there (:class:`_MemberStages`
    holds a stage until its admission lets it start).  ``on_head(root,
    head_sha256)`` is called once, from this thread, when the preparation
    publishes a chained head (its start state; the boundary intervals are
    then written one by one until the seal), so the door can start the
    member's forecast on the head as plain ``woof go`` does.
    """
    import time

    from woof import regional_preparation, runplan
    from woof.go_cli import managed_download_dir

    posting = _posting(options or {})
    chain = regional_preparation.member_preparation_chain(source)
    owner = regional_preparation.preparation_chains()[chain]
    if download_dir is None:
        request, _key = member_download_request(config, experiment, options)
        download_dir = managed_download_dir(downloads, request)
    run_options = {"geog_root": str(geog_root), "supplement": [],
                   "data_dir": str(download_dir), **posting}
    plan = SimpleNamespace(run_options=run_options, config_intent={}, sha256=recipe_sha256)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext
    from woof.mapped_composition import shared_composition_source
    scope = (nullcontext() if composition_source_key is None else
             shared_composition_source(composition_source_key, composition_bank))
    canaries = (options or {}).get("_head_canaries")
    check, stop_watch = ((lambda: None), (lambda: None))
    if canaries is not None:
        check, stop_watch = canaries.watch(directory, source=source, config=config,
                                          namelist=(options or {}).get("_canary_namelist"))
    head_watch = (None if on_head is None else
                  _HeadWatch(directory / "prepare", on_head, since=time.time()))

    class _CanaryEvents(runplan.EventStream):
        def emit(self, event, **fields):
            # A deterministic canary refusal stops the producer at its next
            # progress event instead of paying for every remaining boundary.
            check()
            if stage_gate is not None:
                stage_gate(event, fields)
            written = super().emit(event, **fields)
            if head_watch is not None:
                head_watch(event, fields)
            return written
    events = _CanaryEvents(directory / "prepare-events.jsonl", mirror=None)
    observer = runplan.RunObserver(events)
    if member_id is not None:
        observer._timeline = _MemberPreparationLedger(observer._timeline, member_id)
    try:
        with scope:
            result = owner(plan, config_path=Path(config), exp=experiment,
                           observer=observer, run_dir=directory / "prepare",
                           prepare_only=True)
        # This member's timeline ends with its preparation.  Left to the
        # command's exit, its idle post.orchestration span ran through the
        # whole ensemble forecast and its products (450 s of a 6-member
        # HRRR run, 2026-10-20).
        observer.close()
    finally:
        stop_watch()
        events.close()
    if canaries is not None:
        check()
        # Sources that publish only a seal retain the same launch check.
        canaries.submit({"source": source, **{key: result[key] for key in
                         ("prepared_root", "experiment_config", "wps_namelist")}})
    return {key: result[key] for key in ("prepared_root", "experiment_config", "wps_namelist")}


def member_inputs(shared_inputs, prepared, *, runtime_run_overrides=None):
    """The ordinary preflight, applied to another member's prepared bundle.

    ``runtime_run_overrides``: the member's selectors no preparation reads
    (member_variants.start_overrides), applied to the shared prepared state
    by the forecast door's own validated route.
    """
    from woof import stage_cli

    root = Path(prepared["prepared_root"]).resolve()
    head = prepared.get("prepared_head_sha256")
    if head is not None:
        return _member_head_inputs(shared_inputs, prepared, root, head)
    bundle = stage_cli.resolve_bundle(root)
    arguments = dict(shared_inputs.preflight_arguments)
    config = Path(prepared["experiment_config"])
    if runtime_run_overrides:
        if bundle.get("layout") == "tree":
            raise ValueError("start overrides are applied on a single domain only")
        arguments["runtime_run_overrides"] = dict(runtime_run_overrides)
    if bundle.get("layout") == "tree":
        from woof.prepared_domain_tree_forecast import preflight_prepared_tree

        digests = stage_cli.tree_digests(bundle, config)
        arguments.update(prepared_root=root, experiment_config=config,
                         preparation_receipt_sha256=digests["preparation_receipt"],
                         experiment_config_sha256=digests["experiment_config"])
        # Recipe preparation is complete before forecasting.  A previous
        # member's streamed head must not bind this member's sealed tree.
        arguments.pop("prepared_head_sha256", None)
        return preflight_prepared_tree(**arguments)

    from woof.prepared_single_domain_forecast import preflight_prepared_forecast

    digests = stage_cli.single_domain_digests(bundle)
    arguments.update(source=bundle["source"], prepared_root=root,
                     proof_sha256=digests["proof"],
                     source_manifest_sha256=digests["source_manifest"],
                     prepared_content_sha256=digests["prepared_content"],
                     experiment_config=config,
                     wps_namelist=Path(prepared["wps_namelist"]))
    return preflight_prepared_forecast(**arguments)


def member_tiles(experiment, bundle):
    """The configuration's ``[tiles]`` for the members' forecast runner, or None.

    The single-run door hands a native preparation's forecast its ``[tiles]``
    as ``--tiles`` (runplan ``_staged_forecast_stage``): the preparation
    renders its own experiment document, which has no ``[tiles]`` table
    (:func:`woof.prepared_single_domain_forecast.preflight_prepared_forecast`).
    The base member's preflight applies it and every other member's preflight
    inherits it (:func:`member_inputs`), so each member streams as the single
    run would and is refused where the single run is.  Breakage it prevents:
    ``[tiles] mode = "on"`` in an ensemble configuration was priced at
    admission and then not used; every member stepped whole on the card, and a
    tile the single run refuses (tile plus two halos wider than the domain) was
    accepted.  A prepared tree reads ``[tiles]`` from its own experiment, as
    the single run's tree does.
    """
    tiles = getattr(experiment, "tiles", None)
    if tiles is None or not tiles.enabled or bundle.get("layout") != "single":
        return None
    return tiles


def _member_head_inputs(shared_inputs, prepared, root, head_sha256):
    """The ordinary preflight bound to a member's chained head, not its seal.

    The member's forecast then reads its boundary intervals as the
    preparation writes them and binds the seal at its end
    (:func:`woof.prepared_single_domain_forecast._seal_bound_inputs`), as a
    plain ``woof go`` forecast does.  Only single-domain members stream.
    """
    from woof import stage_cli
    from woof.prepared_single_domain_forecast import preflight_prepared_forecast

    bundle = stage_cli.resolve_head_bundle(root, head_sha256)
    if bundle.get("layout") == "tree":
        raise ValueError(f"{root} is a tree head; a recipe member streams only a single domain")
    arguments = dict(shared_inputs.preflight_arguments)
    arguments.update(source=bundle["source"], prepared_root=root,
                     prepared_head_sha256=head_sha256,
                     source_manifest_sha256=bundle["source_manifest_sha256"],
                     experiment_config=Path(prepared["experiment_config"]),
                     wps_namelist=Path(prepared["wps_namelist"]))
    return preflight_prepared_forecast(**arguments)


def _stop_streamed_preparations(prepared, seals, reason):
    """Ask every streamed member preparation that has not sealed to stop."""
    from woof.ingest.boundary_stream import request_stop
    for member_id, future in seals:
        row = prepared.get(member_id) or {}
        if not future.done() and "prepared_head_sha256" in row:
            request_stop(Path(row["prepared_root"]), reason)


def _say(text):
    print(f"ensemble: {text}", flush=True)


def _member_edge_notes(plans):
    """Summarize each distinct edge treatment after expanding the member configs."""
    from woof.boundary_fields import source_boundary_species
    from woof.ingest.lateral_bc import hydrometeor_ring_plan, ring_envelope_km

    groups = {}
    for plan in plans:
        source = plan.member.trajectory.source
        cfg = plan.experiment.root.run
        ring = hydrometeor_ring_plan(cfg, source_boundary_species(source))
        note = (ring["sentence"] if ring else
                f"boundary hydrometeor hold inactive ({ring_envelope_km(cfg):g} km requested, "
                "no specified mass tables declared)")
        groups.setdefault((source, note), []).append(str(plan.member.index))
    return [f"members {', '.join(ids)} ({source}) {note}"
            for (source, note), ids in groups.items()]


def _prepared_arrays(prepared_root):
    """``{array name: (sha256, bytes)}`` of a single-domain prepared cache, or None."""
    header = Path(prepared_root) / "prepared-cache" / "header.json"
    try:
        arrays = json.loads(header.read_text(encoding="utf-8"))["arrays"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return {name: (row.get("sha256"), int(row.get("nbytes") or 0)) for name, row in arrays.items()}


def _overlay(reference, arrays):
    """What a prepared set holds beyond its start's reference set, by array bytes."""
    differ = sorted(name for name, row in arrays.items() if reference.get(name) != row)
    groups = {}
    for name in differ:
        groups[name.split("/", 1)[0]] = groups.get(name.split("/", 1)[0], 0) + 1
    # The field names, without boundary times: what an overlay would carry.
    named = sorted({name.rsplit("/", 1)[-1] for name in differ if not name.startswith("lbc/")}
                   | {name.split("/")[-1] for name in differ if name.startswith("lbc/")})
    return {"arrays": len(differ), "bytes": sum(arrays[name][1] for name in differ),
            "of_arrays": len(arrays), "of_bytes": sum(row[1] for row in arrays.values()),
            "groups": groups, "fields": named[:200],
            "missing_from_reference": len([name for name in arrays if name not in reference])}


def _shared_preparation_receipt(members, horizontal_banks, decode_shared=frozenset()):
    """Per start: its preparations, what they share, and each set's overlay.

    A start is one source binding (the source half of
    member_variants.preparation_binding_parts): one download, one decode
    and, with more than one preparation, one horizontal step per forcing
    time.  Each further preparation of the start is listed with its
    overlay: the prepared arrays whose bytes differ from the start's first
    set (its own column stages: anomaly, physics-arm species), read off
    the two caches' headers.
    """
    starts = {}
    for row in members:
        start = starts.setdefault(row["source_binding_sha256"], {
            "members": [], "preparations": {}, "reference_member": None})
        start["members"].append(row["member_id"])
        if "preparation_reused_from_member" in row:
            continue
        start["preparations"][row["member_id"]] = row.get("prepared_root")
    report = {}
    for key, start in starts.items():
        entries = []
        reference = None
        for member_id, root in start["preparations"].items():
            arrays = None if root is None else _prepared_arrays(root)
            if reference is None:
                reference = (member_id, arrays)
                entries.append({"member_id": member_id, "role": "start"})
                continue
            entry = {"member_id": member_id, "role": "derived"}
            if arrays is not None and reference[1] is not None:
                entry["overlay"] = _overlay(reference[1], arrays)
            entries.append(entry)
        bank = horizontal_banks.get(key)
        report[key] = {"members": start["members"], "prepared_sets": len(start["preparations"]),
                       "reference_member": None if reference is None else reference[0],
                       "sets": entries,
                       "shared": ["download"] + (["decode"] if key in decode_shared else [])
                                 + (["horizontal"] if bank is not None else []),
                       **({} if bank is None else {"horizontal": bank.receipt()})}
    return {"policy": "one download and one decode per start (one horizontal step too with "
                      "WOOF_SHARED_HORIZONTAL=1); each member's own column stages (anomaly, "
                      "physics-arm selectors); selectors no preparation reads applied when the member "
                      "starts",
            "starts": len(report),
            "prepared_sets": sum(row["prepared_sets"] for row in report.values()),
            "by_start": report}


def disk_refusal(plans, *, case_root, request, options=None) -> str | None:
    """Why the disk cannot hold the ensemble's distinct source preparations.

    Breakage it prevents: distinct source members download their own
    windows and write their own bundles, so a disk with room for one run
    fills partway through the members. Each distinct trajectory is priced
    once from the single-run admission tables; seeded surface members
    share unchanged preparation. Matching cached downloads are subtracted.
    Member history is charged only when the request keeps member files;
    the aggregate products have no measured size and are left out.
    """
    from woof import disk_budget, runplan
    from woof.go_cli import fetch_request, managed_download_dir, pin_request, pinned_transport

    posting = _posting(options or {})
    rows, basis, distinct, preparation_banks, source_tails, source_streams = [], [], {}, {}, {}, {}
    for plan in plans:
        pinned, _basis = pinned_transport(plan.fetch, posting.get("transport"))
        fetch = pin_request(fetch_request(plan.fetch, p_top=plan.experiment.vertical.p_top), pinned)
        try:
            folder = managed_download_dir(case_root, fetch)
        except (OSError, ValueError):
            folder = None
        row = disk_budget.projected_run_bytes(
            plan.experiment, keep_checkpoints=None, fetch=fetch, chain=plan.chain,
            render=False, render_products="none",
            download_present_bytes=runplan._present_download_bytes(fetch, folder, True))
        rows.append(row)
        distinct.setdefault(plan.member.trajectory.identity, row)
        preparation_banks.setdefault(plan.preparation_key or plan.member.trajectory.identity, row)
        source_key = getattr(plan, "source_key", "") or plan.member.trajectory.identity
        source_tails.setdefault(source_key, set()).add(plan.preparation_key or plan.member.trajectory.identity)
        source_streams[source_key] = max(source_streams.get(source_key, 0),
                                       int(row.get("compose_scratch_min_bytes") or 0))
        basis.append(f"member {plan.member.index}: {row['download']['basis']}")
    stream = max(rows, key=lambda row: int(row.get("compose_scratch_min_bytes") or 0))
    members = len(rows)
    # The default-on hydro preparation (shared by every member) is priced
    # here and built only after this admission passes (woof.hydro.runtime
    # ADMISSION_PENDING), so a refusal spends nothing.
    from woof.hydro.runtime import hydro_disk_estimate
    hydro_config = getattr(plans[0], "config", None) if plans else None
    hydro_bytes, hydro_basis = hydro_disk_estimate(hydro_config) if hydro_config else (0, None)
    if hydro_basis:
        basis.append(hydro_basis)
    projection = {
        "download_bytes": sum(int(row["download_bytes"]) for row in distinct.values()),
        # Shared frame streams sit beside output, even if the caller's
        # ordinary scratch override is on another disk. Conservatively price
        # every multi-tail source, including streams released early below.
        "preparation_bytes": (sum(int(row["preparation_bytes"]) for row in preparation_banks.values()) +
                              sum(size for source, size in source_streams.items() if len(source_tails[source]) > 1)
                              + hydro_bytes),
        "history_bytes": (sum(int(row["history_bytes"]) for row in rows)
                          if request.keep_member_files else 0),
        "checkpoint_bytes": 0, "picture_bytes": 0,
        # Ordinary transient decode scratch is still one stream. Retained
        # source banks on output are accounted for in preparation_bytes.
        "compose_scratch_bytes": int(stream.get("compose_scratch_bytes") or 0),
        "compose_scratch_min_bytes": int(stream.get("compose_scratch_min_bytes") or 0),
        "compose_scratch": stream.get("compose_scratch") or {},
    }
    if (projection["compose_scratch"] or {}).get("composes"):
        from woof.ingest.source_coverage import compose_scratch_override_refusal
        absent = compose_scratch_override_refusal()
        if absent is not None:
            return absent + ". Refused before any download or preparation, so nothing was spent."
    scratch_folder = runplan._compose_scratch_folder(
        runplan._staged_prep_root(Path(case_root)), projection)
    scratch_free = (None if scratch_folder is None
                    or disk_budget.same_disk(scratch_folder, Path(case_root))
                    else disk_budget.free_bytes(scratch_folder))
    refusal = disk_budget.disk_refusal(
        projection, disk_budget.free_bytes(Path(case_root)), scratch_free=scratch_free,
        scratch_folder=scratch_folder, subject=f"this ensemble's {members} members",
        remedy="Free some disk, run fewer members, or name an --outdir on a disk with room")
    if refusal is None:
        return None
    return (refusal[0].upper() + refusal[1:] + ". Refused before the first download and before "
            "the hydro preparation, so nothing was spent. " + "; ".join(basis))


def admit(plans, *, config, geog_root, case_root, request, options=None,
          command="ensemble") -> None:
    """The gates the ordinary door asks before its fetch, asked before N fetches.

    Breakage each prevents is the ordinary door's own (see
    :func:`woof.go_cli._require_forecast_device`,
    :func:`woof.go_cli.memory_gate`,
    :func:`woof.go_cli.geography_refusal`): a card that cannot be opened,
    a config too large for it, a missing geography tree, a missing
    renderer or an unknown product was found on this door only after
    every member had been downloaded and prepared.
    """
    import sys

    from woof import capabilities, go_cli, rustwx

    options = options or {}
    def admit_geography():
        # Each member can select a different static source or land layout.
        # The generic installation inventory would demand unused datasets
        # and disagree with fetch-geog --config on complete published statics.
        configs = tuple(dict.fromkeys(getattr(plan, "config", config) for plan in plans)) or (config,)
        for member_config in configs:
            geography = go_cli.geography_refusal(geog_root, config=member_config)
            if geography is not None:
                raise RecipeRefusal(geography)
    if options.get("prepare_only"):
        # Preparation needs geography and disk space, but no forecast card
        # or renderer. Forecast admission still runs on the launch route.
        admit_geography()
        refusal = disk_refusal(plans, case_root=case_root, request=request, options=options)
        if refusal is not None:
            raise RecipeRefusal(refusal)
        return
    capabilities.require(
        f"woof {command}", capabilities.GPU_RUNTIME,
        before=("Refusing here, before the first member's fetch downloads its "
                "forcing data, rather than at the forecast stage after every "
                "member is prepared."))
    try:
        go_cli._require_forecast_device()
        if not options.get("no_memory_gate"):
            # Once per prepared authority: surface arms share a bank,
            # while different soil layouts retain their own inventory.
            seen = set()
            for plan in plans:
                source = plan.member.trajectory.source
                binding = plan.memory_key or source
                if binding in seen:
                    continue
                seen.add(binding)
                gate = go_cli.memory_gate(
                    {"config": plan.config, "source": source,
                     "cadence": plan.fetch.get("cadence")}, experiment=plan.experiment)
                _say(f"memory ({source}) -- {gate['verdict']}")
                if gate["refuse"]:
                    raise RecipeRefusal(go_cli.memory_refusal_text(gate))
                short = go_cli.short_memory_words(gate, config)
                if short is not None:
                    print(f"warning: {short}", file=sys.stderr, flush=True)
                if gate.get("preparation_warning"):
                    print(f"warning: {gate['preparation_warning']}.",
                          file=sys.stderr, flush=True)
        admit_geography()
        try:
            renderer = rustwx.find_renderer()
        except FileNotFoundError as error:
            raise RecipeRefusal(str(error)) from None
        if renderer is None:
            # The ensemble session draws its aggregate maps through the
            # Rust renderer whatever --products says, and refused its
            # absence only when the forecast started.
            raise RecipeRefusal(
                "the ensemble's aggregate maps are drawn by the Rust renderer, and "
                "this install has none.\n" + rustwx.renderer_remedy())
        go_cli.admit_render_products(options.get("render_products"), section=None)
    except go_cli.GoRefusal as refusal:
        raise RecipeRefusal(str(refusal)) from None
    refusal = disk_refusal(plans, case_root=case_root, request=request, options=options)
    if refusal is not None:
        raise RecipeRefusal(refusal)


def _exit_code(error) -> int | None:
    """The exit code a stage's own failure is worth, or None for any other error.

    75 for a source lead later than its budget, 130 for a stop, and the
    stage's own code otherwise: the codes the ordinary door returns, so a
    scheduler reads a recipe launch the way it reads any other.
    """
    if isinstance(error, KeyboardInterrupt):
        return 130
    if isinstance(error, SystemExit):
        # A stop, as run control treats it (a SIGTERM handler raising
        # SystemExit(128 + N), offline_child_run.ChildStopped): the stop's
        # own code, and 130 when it carries none.
        code = error.code
        return code if isinstance(code, int) and not isinstance(code, bool) and code else 130
    if not isinstance(error, Exception):
        return None
    from woof.go_cli import GoStageFailed

    # ``exit_code`` is how a stage failure states its own code
    # (StageExitError, GoInterrupted, ChainInterrupted, SourceBehind);
    # GoStageFailed spells it ``code``.  Any other ``code`` attribute (an
    # HTTP status) is not a stage's exit.
    code = error.code if isinstance(error, GoStageFailed) else getattr(error, "exit_code", None)
    if isinstance(code, bool) or not isinstance(code, int):
        return None
    if code < 0:
        import signal
        return 130 if -code == int(signal.SIGINT) else 1
    return code or 1


def _member_ids(rows):
    """Every member the failing batches of a forecast name, in their order."""
    ids = []
    for row in rows:
        for member in row.get("member_ids") or ():
            if member not in ids:
                ids.append(member)
    return ids


def _forecast_record(forecast_dir):
    """The session's own run record, when the runner returned a code instead of raising.

    ``run/ensemble-run.json`` holds the real error class, its text and the
    failing members; an unreadable or absent record (a runner that refused
    before the session opened) is an empty one.
    """
    try:
        record = json.loads((Path(forecast_dir) / "ensemble-run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict) or record.get("status") not in ("failed", "interrupted"):
        return {}
    return record


def _notify(observer, event, **fields):
    from woof.go_cli import _notify as notify
    notify(observer, event, **fields)


def recipe_geog_root(args, raw, config):
    """The geography root a recipe or roster ensemble prepares with: ``--geog-root``, else the config's own saved
    ``[case_data]``/``[static]`` ``geog_root`` (as ``woof go`` without a recipe reads it), else the default.

    THE BREAKAGE THIS PREVENTS (rel/3.0.15 fold, 11 Dec 2026, ``woof go CONFIG --roster storm-scale-8`` on a config
    written by ``woof domain --geog-root DIR``): every member was refused for missing geography indexes under the
    default root, although the config named the staged tree; the plain door read it, the recipe door did not.
    """
    named = getattr(args, "geog_root", None)
    if named is not None:
        return Path(named).resolve()
    from woof.geog_assets import geog_root_from_tables
    return geog_root_from_tables(raw, base_dir=Path(config).resolve().parent)


def _preparation_context_sha256(wps, geog_root, options):
    """Bind relaunch reuse to the same preparation code, geography and fetch policy."""
    repo = Path(__file__).resolve().parents[2]
    digest = hashlib.sha256()
    roots = [repo / "woof" / name for name in
             ("ingest", "static", "mapped_direct.py", "regional_preparation.py",
              "go_cli.py", "runplan.py", "experiment.py", "companion_domains.py", "bridges.py")]
    roots += [repo / "tools" / name for name in
              ("grib1_bridge", "rw_wps", "region_global_dealias", "zarr_bridge")]
    for root in roots:
        files = []
        if root.is_dir():
            for directory, folders, names in os.walk(root):
                folders[:] = sorted(name for name in folders
                                    if name not in ("target", "vendor", "__pycache__", ".git"))
                files.extend(Path(directory) / name for name in names)
        else:
            files = [root]
        for path in sorted(files):
            relative = path.relative_to(repo)
            if (not path.is_file() or any(part in ("target", "vendor", "__pycache__", ".git")
                                         for part in relative.parts)
                    or path.suffix not in (".py", ".rs", ".toml", ".lock", ".h", ".c")):
                continue
            digest.update(relative.as_posix().encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    digest.update(Path(wps).read_bytes())
    digest.update(json.dumps({"geog_root": str(geog_root), "posting": _posting(options)},
                             sort_keys=True, default=str).encode())
    return digest.hexdigest()


def _relaunch_preparations(case_root, root, recipe, context):
    """Read ready members from this case's failed forecast, without mutating it.

    The ordinary forecast preflight still checks each reused bundle's full
    authority and content hashes. This receipt never bypasses those checks.
    """
    from woof import stage_cli
    candidates = [Path(root)] + sorted(Path(case_root).glob("run-*"), reverse=True)
    for directory in dict.fromkeys(candidates):
        try:
            prior = json.loads((directory / RECEIPT_NAME).read_text(encoding="utf-8"))
            if (prior.get("schema") != RECEIPT_SCHEMA or prior.get("recipe_sha256") != recipe.sha256
                    or prior.get("preparation_context_sha256") != context
                    or prior.get("preparation_status") != "ready"
                    or not (prior.get("status") == "prepared" or
                            prior.get("failure", {}).get("stage") == "forecast")):
                continue
            rows = prior["members"]
            if {row["member_id"] for row in rows} != {member.index for member in recipe.members}:
                continue
            reusable = {}
            for row in rows:
                bundle = {key: row[key] for key in ("prepared_root", "experiment_config", "wps_namelist")}
                stage_cli.resolve_bundle(Path(bundle["prepared_root"]))
                if not Path(bundle["experiment_config"]).is_file() or (
                        bundle["wps_namelist"] is not None and not Path(bundle["wps_namelist"]).is_file()):
                    raise ValueError("prepared member authorities are missing")
                reusable[row["preparation_binding_sha256"]] = (bundle, str(directory))
            return reusable
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {}


@ledger_main
def run_recipe_ensemble(args, request, *, observer=None, options=None) -> int:
    """Plan, review, prepare and run a time-lagged or multi-model ensemble.

    ``options`` is what the calling door carries into every member's
    fetch: ``transport``, ``as_posted``, ``late_after_minutes`` and ``when_late``.  The
    doors refuse, by name, the flags of theirs this door does not consume.
    The configuration's ``[tiles]`` is every member's forecast mode
    (:func:`member_tiles`).
    """
    import sys
    import tempfile
    import time
    import tomllib

    from woof import run_stamp, stage_cli
    from woof.ensemble.door import production_run_scope
    from woof.experiment import load_experiment
    from woof.explain import explain_enabled
    from woof.stage_timing import LedgerObserver, bind_ledger

    door_started = time.monotonic()
    options = dict(options or {})
    options["prepare_only"] = bool(getattr(args, "prepare_only", False))
    from woof.ensemble import prepared_store
    try:
        prepared_store.check_arguments(args)
    except prepared_store.StoreRefusal as refusal:
        raise RecipeRefusal(str(refusal)) from None
    options.setdefault("render_products", getattr(args, "render_products", None))
    options.setdefault("no_memory_gate", bool(getattr(args, "no_memory_gate", False)))
    command = getattr(args, "command", None) or "ensemble"
    config = Path(args.config).resolve()
    if not config.is_file():
        raise RecipeRefusal(f"{config} does not exist. Next: woof domain --help")
    raw = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    experiment = load_experiment(config)
    recipe = plan_recipe(request, raw, experiment, max_lag_hours=max_lag_hours_flag(args))
    # A selected trajectory roster requests the existing cyclone product path.
    # Retain the ordinary writer histories until maps and tracks consume them.
    from woof.ensemble.cyclone_products import roster_product_request
    cyclone_request = roster_product_request(request.trajectories,
        getattr(args, "cyclone_products", None))
    if cyclone_request is not None:
        from dataclasses import replace
        request = replace(request, cyclone_products=cyclone_request)
    named_wps = getattr(args, "wps_namelist", None)
    if named_wps is not None and not Path(named_wps).is_file():
        raise RecipeRefusal(
            f"--wps-namelist {named_wps} does not exist; each member is prepared "
            "from that WPS namelist. Next: name an existing file, or omit the flag")

    def companion_wps(into: Path) -> Path:
        # The namelist a door wrote beside the configuration, or the one
        # rendered from its own grid into ``into`` (a shipped recipe has
        # none beside it); the staged chain asks the same function.
        if named_wps is not None:
            return Path(named_wps)
        from woof.companion_domains import configuration_wps_namelist

        try:
            return configuration_wps_namelist(config, experiment, raw=raw, into=into)
        except ValueError as error:
            raise RecipeRefusal(str(error)) from None

    geog_root = recipe_geog_root(args, raw, config)
    case_root = Path(args.outdir) if getattr(args, "outdir", None) is not None else (
        config.parent / f"{config.stem}-go")
    with tempfile.TemporaryDirectory(prefix="gpuwm-recipe-") as scratch:
        wps = companion_wps(Path(scratch) / "route-inputs")
        plans = review_members(raw, config, wps, recipe, scratch=scratch, options=options,
                               original=experiment)
        _say(f"{recipe.kind} recipe, {len(recipe.members)} members, valid "
             f"{recipe.start:%Y-%m-%dT%H:%M}Z to {recipe.end:%Y-%m-%dT%H:%M}Z")
        for note in _member_edge_notes(plans):
            _say(note)
        for plan in plans:
            _say(plan.line)
            if recipe.selection_roster:
                row = recipe.selection_roster[plan.member.index]
                layout = "; ".join(f"d{d.grid_id:02d} {d.run.nx}x{d.run.ny}x{d.run.nz} dx={d.run.dx:g}m"
                                   for d in plan.experiment.domains)
                _say(f"  {layout}; weight={row.get('weight', 1/len(plans)):.12g}; "
                     f"stratum={row.get('stratum', 'unstratified')}")
                if row.get("fetch_root"):
                    _say(f"  forcing: {plan.fetch['hours']} h; verified reuse candidate {plan.fetch['reuse_fetch']}")
        if getattr(args, "dry_run", False):
            _say("dry run: nothing was fetched, prepared or run")
            return 0
        admit(plans, config=config, geog_root=geog_root, case_root=case_root,
              request=request, options=options, command=command)
        # Admitted: the hydro door now builds the covering fabric.
        from woof.hydro.runtime import rebind_launch
        rebind_launch(args, admitted=True)
    # The run folder is claimed: its receipt names this (expanded) config.
    from woof.ensemble.wofs_recipe import expansion_claimed
    expansion_claimed()
    root = run_stamp.resolve(case_root, init=str(raw["fetch"]["cycle"]),
                             enabled=run_stamp.run_stamp_enabled(args), create=True)
    root = Path(root)
    # The run root's own timeline, bound once the root is claimed, as a
    # single go run binds its own: the ensemble's prepare and forecast
    # stages, every member's preparation and every member's forecast steps
    # land in <run>/timeline.jsonl.  Breakage it prevents: an ensemble wrote
    # no run-level timeline at all; its stage notices reached no ledger, and
    # its forecast appeared only as each member preparation's idle span.
    hosted_observer = observer
    observer = LedgerObserver(observer, bind_ledger(root, product="ensemble"), root,
                              relay_forecast=False)
    wps = companion_wps(root / "route-inputs")
    context = _preparation_context_sha256(wps, geog_root, options)
    reusable = _relaunch_preparations(case_root, root, recipe, context)
    # EXPERIMENTAL --prepared-store: members prepared ahead (prepared_store.py).
    store = prepared_store.open_store(args, context, log=_say)
    receipt = {"schema": RECEIPT_SCHEMA, "status": "preparing", "config": str(config),
               "preparation_status": "preparing", "preparation_context_sha256": context,
               "recipe": recipe.describe(), "recipe_sha256": recipe.sha256,
               "request": request.receipt(), "members": []}

    import threading
    # Member rows are written by the preparation threads as each finishes
    # (start-first) while the forecast runs on this thread; one lock orders
    # every change to the receipt and every write of it.
    receipt_lock = threading.RLock()

    def publish():
        with receipt_lock:
            temporary = root / (RECEIPT_NAME + ".pending")
            temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True, default=str) + "\n",
                                 encoding="utf-8")
            temporary.replace(root / RECEIPT_NAME)

    #: Where the run is, for the failure record: the stage and its member.
    where = {"stage": "prepare", "member_id": None, "started": time.monotonic()}

    def forecast_members(rows):
        """The members a forecast failure belongs to: the error's own, else the provider's."""
        ids = _member_ids(rows)
        if not ids and where["member_id"] is not None:
            ids = [where["member_id"]]
        return ids

    def subject(ids=()):
        if where["stage"] == "prepare":
            return f"member {where['member_id']}'s preparation"
        if ids:
            from woof.ensemble.execution import member_label as members_label
            return f"the forecast of {members_label(ids)}"
        return "the forecast"

    def failed(error, code, *, stopped=False, error_class=None, message=None, rows=None):
        """Record the failure where a reader of the run folder looks, and say it once.

        A forecast failure names its members from what run control wrote
        into the error (or, for a returned code, into ``ensemble-run.json``):
        ``member_id`` for one member, ``member_ids`` and ``failed_members``
        for a pack or a wave.
        """
        receipt["status"] = "interrupted" if stopped or code == 130 else "failed"
        failure = {"stage": where["stage"], "member_id": where["member_id"],
                   "error_class": error_class if error is None else type(error).__name__,
                   "message": message if error is None else str(error),
                   "exit_code": code}
        if where["stage"] == "forecast":
            if rows is None:
                from woof.ensemble.execution import failed_member_rows
                rows = [] if error is None else failed_member_rows(error)
            ids = forecast_members(rows)
            failure["member_id"] = ids[0] if len(ids) == 1 else None
            failure["member_ids"] = ids
            if rows:
                failure["failed_members"] = rows
        receipt["failure"] = failure
        try:
            publish()
        except OSError:
            pass
        _notify(observer, "stage_end", label=where["stage"], exit_code=code, ok=False,
                elapsed_seconds=time.monotonic() - where["started"], progress=None)

    publish()
    prepared = {}
    lineage_fetches = {}
    prepared_banks = {}
    source_bindings = {}
    for plan in plans:
        source_bindings.setdefault(plan.source_key, set()).add(plan.physics_tail)
    # Single-tail sources need no retained stream. Each multi-tail source is
    # spent and removed immediately after its last distinct tail is sealed.
    composition_banks = {key: tempfile.TemporaryDirectory(prefix="source-bank-", dir=root)
                         for key, tails in source_bindings.items() if len(tails) > 1}
    # Opt-in (WOOF_SHARED_HORIZONTAL=1, experimental): the same sources
    # map each forcing time once for all their tails
    # (woof.ensemble.shared_horizontal); a member's anomaly and column
    # stages stay its own.
    from woof.ensemble.shared_horizontal import (
        HorizontalBank, bound as bound_horizontal, enabled as horizontal_enabled)
    horizontal_folders = {key: tempfile.TemporaryDirectory(prefix="horizontal-bank-", dir=root)
                          for key, tails in source_bindings.items()
                          if len(tails) > 1 and horizontal_enabled()}
    horizontal_banks = {key: HorizontalBank(folder.name, len(source_bindings[key]), label=key[:12])
                        for key, folder in horizontal_folders.items()}
    #: Each preparation's leader experiment, and each sharing member's
    #: runtime overrides over it (member_variants.start_overrides).
    leader_experiments, start_overrides_by_member = {}, {}
    # The caller may supply a qualified source-head diagnostic. Automatic
    # installation belongs to the preparation integrator: the delivered
    # fixed-clock canary cannot certify ordinary adaptive-clock requests.
    canaries = options.get("_head_canaries")
    # Each distinct member configuration's kernels compile beside the
    # preparation and are joined before the runner starts (kernel_warm).
    from woof.ensemble.kernel_warm import EnsembleKernelWarm
    kernel_warm = EnsembleKernelWarm(root)
    from woof.ingest.preparation_workers import CompanionTurns
    companion_turns = None
    try:
        from concurrent.futures import InvalidStateError, ThreadPoolExecutor
        from contextvars import copy_context
        try:
            cpu_workers = len(os.sched_getaffinity(0))
        except AttributeError:
            cpu_workers = os.cpu_count() or 1
        workers = max(1, min(len(plans), cpu_workers))
        # Concurrent members each own a decoded staging tree. Limit that
        # concurrency on scratch-constrained hosts without restricting the
        # native threads within an individual preparation.
        worker_cap = os.environ.get("WOOF_ENSEMBLE_PREPARATION_WORKERS")
        if worker_cap is not None:
            if not worker_cap.isdecimal() or int(worker_cap) < 1:
                raise ValueError("WOOF_ENSEMBLE_PREPARATION_WORKERS must be a positive integer")
            workers = min(workers, int(worker_cap))
        # A member that composes a companion run (REFS: its start and each boundary
        # time decode the RRFS beside the member, 2 to 12 GB an engine by the domain)
        # sizes its decodes to the host's headroom; two such members side by side
        # would each take that headroom.  They share one set of turns, as many as the
        # headroom holds (preparation_workers.companion_turn), so the members prepare
        # side by side and their engines never outnumber it; a host with room for one
        # prepares them one after another.  Breakage it prevents: five REFS members of one
        # wofs order (14 Dec 2026 12Z, 1000 x 1000 km) were admitted three at a
        # time at the 16 GiB a member is priced before one is measured, and the
        # kernel killed their engines (exit -9), on two runs (a 24-core, 123 GB host, 17 Dec 2026).
        companions = sorted({str(plan.member.trajectory.source) for plan in plans
                             if _composes_companion(plan.member.trajectory.source)})
        turns = None
        if companions:
            from woof.mapped_direct import companion_compose_plan
            outer = [plan.experiment.domains[0].run for plan in plans]
            turns = companion_compose_plan(len(plans) * 64, cpus=cpu_workers, ground_km2=max(
                float(run.nx) * float(run.dx) * float(run.ny) * float(run.dy) / 1.0e6
                for run in outer))[0] if os.name == "posix" else 1
            workers = min(workers, turns)
            companion_turns = CompanionTurns(turns, root, sharing=_companion_sharers(plans))
        preparation_started = time.monotonic()
        preparation_started_unix = time.time()
        admission = _PreparationAdmission(workers)
        # Split the box budget over the members that can download (an upper
        # bound: members sharing a request, or a ready preparation, fetch nothing).
        download_admission = _DownloadAdmission(expected=len(plans) or None)
        receipt["preparation_execution"] = {"backend": "independent_member_workers",
            "workers": workers, "available_cpu_workers": cpu_workers,
            "requested_worker_cap": worker_cap,
            **({"companion_sources": companions, "companion_valid_times_at_once": turns,
                "members_sharing_a_companion": _companion_sharers(plans)} if companions else {}),
            "host_admission": admission.receipt(),
            "shared_binding_policy": "one preparation per exact source and physics binding"}
        jobs, by_binding = [], {}
        shared_downloads = _SharedDownloads()
        #: Each preparation's start and end, seconds after the door began.
        preparation_clock = {}

        def prepare_job(member, member_config, member_wps, member_experiment, binding, directory,
                        head_future=None):
            # ``head_future`` (streaming members only) is answered as soon as
            # the preparation publishes its chained head: the member's start
            # state, with interval 0 next.  The door publishes the member and
            # its forecast starts on the head while this thread goes on
            # writing the 48 h of boundary intervals to the seal, as plain
            # ``woof go`` does.  Named breakage: the roster door built every
            # member's whole boundary before step 1, 84.4-369.5 s per member
            # (a 16-member storm-scale run, 2026-12-10, "Initialize remaining forcing
            # states" in each member's prepare-events.jsonl).
            started = time.monotonic()
            preparation_clock[binding.key] = {"started_seconds": round(started - door_started, 3)}
            download = None
            leader = False
            def answer(value=None, error=None):
                if head_future is None or head_future.done():
                    return
                try:
                    if error is None:
                        head_future.set_result(value)
                    else:
                        head_future.set_exception(error)
                except InvalidStateError:
                    pass            # cancelled by the door's own failure

            def on_head(prepared_root, head_sha256):
                if member_wps is None:
                    return          # the seal names the namelist; wait for it
                _say(f"member {member.index} streams from its prepared head; its later "
                     "boundary intervals are written beside its forecast")
                preparation_clock[binding.key]["head_seconds"] = round(
                    time.monotonic() - door_started, 3)
                answer(({"prepared_root": str(prepared_root),
                         "experiment_config": str(member_config),
                         "wps_namelist": str(member_wps),
                         "prepared_head_sha256": head_sha256},
                        None, time.monotonic() - started, download))
            try:
                reused_run = stored = None
                if store is not None:
                    store_key = prepared_store.store_key(member.trajectory.identity, member_config,
                                                         member_experiment, context)
                    if binding.key not in reusable:
                        stored = (store.find(store_key) if options["prepare_only"]
                                  else store.restore(store_key, directory))
                if binding.key in reusable:
                    result, reused_run = reusable[binding.key]
                    _say(f"member {member.index} reuses its ready preparation from {reused_run}")
                    if canaries is not None:
                        canaries.submit({"source": member.trajectory.source, **result})
                elif stored is not None:
                    result, reused_run = stored, f"prepared store {store.root}"
                    restored = stored["prepared_store"]
                    _say(f"member {member.index} takes its preparation from the prepared store "
                         f"({restored['mode']}, {restored['bytes'] / 1e9:.2f} GB in {restored['seconds']:.1f} s)")
                else:
                    from woof.go_cli import managed_download_dir
                    request, key = member_download_request(member_config, member_experiment, options)
                    leader, row = shared_downloads.claim(
                        key, member.index, lambda: managed_download_dir(case_root, request))
                    download = {"folder": str(row["folder"]),
                                "downloaded_by_member": row["member_id"], "wait_seconds": 0.0}
                    if not leader:
                        if not row["fetched"].is_set():
                            _say(f"member {member.index} waits for member {row['member_id']}'s "
                                 f"download of {Path(row['folder']).name}")
                        waited = time.monotonic()
                        row["fetched"].wait()
                        download["wait_seconds"] = round(time.monotonic() - waited, 3)
                    # The download runs under its own admission; the decode
                    # takes a host-RAM slot only once its inputs are on disk.
                    gate = _MemberStages(admission=admission, downloads=download_admission,
                                         order=member.index, leader=leader, folder=row["folder"],
                                         fetched=row["fetched"] if leader else None)
                    try:
                        with bound_horizontal(horizontal_banks.get(binding.source_key)):
                            result = prepare_member(
                                member_config, member_experiment, source=member.trajectory.source,
                                directory=directory, downloads=case_root, geog_root=geog_root,
                                composition_bank=(composition_banks[binding.source_key].name
                                                  if binding.source_key in composition_banks else None),
                                composition_source_key=binding.source_key,
                                recipe_sha256=recipe.sha256, member_id=member.index, options={**options,
                                "_head_canaries": canaries, "_canary_namelist": member_wps},
                                download_dir=row["folder"], stage_gate=gate,
                                on_head=None if head_future is None else on_head)
                    finally:
                        gate.close()
                        download.update(gate.timings)
                if store is not None and options["prepare_only"] and stored is None:
                    entry = store.publish(store_key, result, elapsed=time.monotonic() - started, member={
                        "member_id": member.index, "source": member.trajectory.source,
                        "cycle": member.trajectory.cycle.isoformat(), "trajectory_sha256": member.trajectory.identity,
                        "preparation_binding_sha256": binding.key})
                    result = {**result, "prepared_store": {"key": store_key, "store": str(store.root),
                              "mode": "published", "bytes": entry["bytes"], "files": len(entry["files"]),
                              "seconds": entry.get("publish_seconds")}}
                    _say(f"member {member.index} published to the prepared store as {store_key[:12]} "
                         f"({entry['bytes'] / 1e9:.2f} GB)")
                if head_future is not None and head_future.done() and not head_future.cancelled():
                    streamed = head_future.result()[0]
                    if any(Path(streamed[key]).resolve() != Path(result[key]).resolve()
                           for key in ("prepared_root", "experiment_config", "wps_namelist")):
                        raise RuntimeError(
                            f"member {member.index}'s seal names other files than the head its "
                            f"forecast started on: {dict(result)} against {streamed}")
                sealed = (result, reused_run, time.monotonic() - started, download)
                # The member's row may be written the moment its future is
                # answered, so its clock is complete first.
                preparation_clock[binding.key]["finished_seconds"] = round(
                    time.monotonic() - door_started, 3)
                answer(sealed)
                return sealed
            except BaseException as error:
                from woof.ensemble.execution import name_failing_members
                name_failing_members(error, (member.index,))
                answer(error=error)
                raise

            finally:
                preparation_clock[binding.key].setdefault("finished_seconds", round(
                    time.monotonic() - door_started, 3))
                if leader:
                    # A failed or fetch-less downloader still releases its
                    # followers; each one's own fetch then resumes the folder.
                    row["fetched"].set()

        # One thread per preparation: a thread waiting on a download or a
        # leader's folder holds no CPU, and the host-RAM admission bounds
        # the decodes.  With only ``workers`` threads, later cycles' leaders
        # could not start their downloads until an earlier decode ended.
        pool = ThreadPoolExecutor(max_workers=max(workers, min(len(plans), 512)),
                                  thread_name_prefix="ensemble-prepare")
        # START-FIRST.  The forecast runner starts the moment member ``base``
        # is prepared, and asks for every other member through ``provider``,
        # which waits on that member's own preparation and nothing else.
        # Before this, the door waited for every preparation in roster order
        # before the runner started: the runner's own start (engine, base
        # preflight, session, collector) and each member's preflight came
        # after the last preparation instead of beside the others (an
        # 8-member ensemble, 10 Dec 2026: prepare 751.6 s, then 44.5 s of
        # runner start before the first step).  The session still binds every
        # member's own prepared inputs before it prices a card or steps a
        # member, so each forecast is the barrier path's, byte for byte.
        # WOOF_ENSEMBLE_START_FIRST=0 runs the barrier path (the proof's A/B).
        start_first = (not options["prepare_only"] and canaries is None
                       and os.environ.get("WOOF_ENSEMBLE_START_FIRST", "1").strip() != "0")
        receipt["preparation_execution"]["start_first"] = start_first
        recorded, announced = set(), set()
        completion = {"done": False}
        preparation_failure = {}
        stage_clock = {"started": door_started}
        roster_position = {member.index: position for position, member in enumerate(recipe.members)}
        provenance_rows = {}
        #: Set once the receipt's sealing step exists; a stop after the runner
        #: started still seals a preparation that every member finished.
        late = {}
        # A single-domain member's forecast starts on its preparation's
        # chained head; its thread goes on to the seal beside the forecast
        # (prepare_job).  Prepare-only runs and head canaries keep the sealed
        # hand-off.
        from concurrent.futures import Future
        stream_heads = not options["prepare_only"] and canaries is None
        seals = []
        try:
            for plan in plans:
                member = plan.member
                directory = root / "members" / f"member-{member.index:03d}"
                member_config, member_wps, member_experiment = member_configuration(
                    raw, config, wps, recipe, member, directory / "source", original=experiment)
                kernel_warm.offer(member.index, member_config, member_experiment)
                from woof.ensemble.member_variants import preparation_binding_parts
                member_document = tomllib.loads(Path(member_config).read_text(encoding="utf-8"))
                lineage_fetches[member.index] = member_document["fetch"]
                binding = preparation_binding_parts(member.trajectory.identity, member_document,
                                                     experiment=member_experiment,
                                                     base_dir=Path(member_config).parent)
                original_member = prepared_banks.setdefault(binding.source_key, {}).get(binding.physics_tail)
                if binding.key in leader_experiments:
                    # Selectors no preparation reads are this member's own,
                    # applied when it starts (runtime run overrides).
                    from woof.ensemble.member_variants import start_overrides
                    extra = start_overrides(leader_experiments[binding.key], member_experiment)
                    if extra:
                        start_overrides_by_member[member.index] = extra
                else:
                    leader_experiments[binding.key] = member_experiment
                if binding.key not in by_binding:
                    _say(f"preparing member {member.index} ({member.trajectory.source} "
                         f"{member.trajectory.cycle:%Y-%m-%dT%H}Z)")
                    _notify(observer, "stage_begin", label="prepare", command=[
                        "woof", command, str(config), "#", member_label(member)])
                    head_future = (Future() if stream_heads and len(member_experiment.domains) == 1
                                   else None)
                    future = pool.submit(copy_context().run, prepare_job, member,
                        member_config, member_wps, member_experiment, binding, directory,
                        head_future)
                    seals.append((member.index, future))
                    by_binding[binding.key] = future if head_future is None else head_future
                    prepared_banks[binding.source_key][binding.physics_tail] = member.index
                jobs.append((plan, binding, original_member, by_binding[binding.key]))
            kernel_warm.start()
            entries = {entry[0].member.index: entry for entry in jobs}

            # The request's lineage reads only the plan and each member's own
            # fetch table, never a prepared file, so it is sealed here, before
            # any member row is written.
            from woof.ensemble.lineage import enrich_request, trajectory_records
            from dataclasses import replace
            if not request.provenance:
                records, weights = trajectory_records([
                    {"source": member.trajectory.source, "cycle": member.trajectory.cycle.isoformat(),
                     **({"member": member.trajectory.member} if member.trajectory.member is not None else {})}
                    for member in recipe.members], base_seed=request.base_seed,
                    variants=request.member_variants, stochastic=request.stochastic, weights=request.family_weights)
                request = replace(request, provenance=records, family_weights=weights)
            request = enrich_request(request, [lineage_fetches[member.index] for member in recipe.members])
            with receipt_lock:
                receipt["request"] = request.receipt()
            provenance_rows.update({member.index: request.provenance[member.index] for member in recipe.members})

            def record(entry):
                """Write one member's row once, as soon as its own preparation is known done."""
                plan, binding, original_member, future = entry
                member = plan.member
                result, reused_run, elapsed, download = future.result()
                with receipt_lock:
                    if member.index in recorded:
                        return
                    prepared[member.index] = dict(result)
                    if original_member is not None:
                        extra = start_overrides_by_member.get(member.index)
                        _say(f"member {member.index} reuses member {original_member}'s prepared source; "
                             "its seeded surface state is applied at initialization"
                             + ("" if not extra else
                                f", and its start selectors {sorted(extra)} when it starts"))
                    clock = dict(preparation_clock.get(binding.key) or {})
                    receipt["members"].append({
                        "member_id": member.index, "seed": member.seed,
                        "source": member.trajectory.source, "cycle": member.trajectory.cycle.isoformat(),
                        "source_member": member.trajectory.member,
                        "trajectory_sha256": member.trajectory.identity,
                        "preparation_binding_sha256": binding.key,
                        "source_binding_sha256": binding.source_key,
                        "physics_tail_sha256": binding.physics_tail,
                        "start_lead_hours": plan.start_lead,
                        "preparation_elapsed_seconds": elapsed,
                        # Door clock: when this member's preparation began and
                        # ended, and when its row was written, so a run says from
                        # its own numbers how soon each card could have started.
                        **({} if "started_seconds" not in clock else
                           {"preparation_started_seconds": clock["started_seconds"]}),
                        **({} if "finished_seconds" not in clock else
                           {"preparation_finished_seconds": clock["finished_seconds"]}),
                        "recorded_seconds": round(time.monotonic() - door_started, 3),
                        **({} if download is None else {"download": download}),
                        **({} if not recipe.member_variants else
                           {"variant": recipe.member_variants[member.index]}),
                        **({} if original_member is None else
                           {"preparation_reused_from_member": original_member}),
                        **({} if member.index not in start_overrides_by_member else
                           {"start_overrides": start_overrides_by_member[member.index]}),
                        **({} if reused_run is None else {"preparation_reused_from_run": reused_run}),
                        **({} if member.index not in provenance_rows else
                           {"provenance": provenance_rows[member.index]}),
                        **prepared[member.index]})
                    recorded.add(member.index)
                    publish()

            def record_when_done(entry, future):
                # A preparation thread writes its own row; a failed one writes
                # none (the waiting side reports it, by member, in roster order).
                try:
                    if not future.cancelled() and future.exception() is None:
                        record(entry)
                except BaseException:  # noqa: BLE001 - reported where the member is waited on
                    pass

            def announce(entry):
                # The observer hears a preparation's end on this (the door's)
                # thread only, once per prepared source.
                plan, binding, original_member, future = entry
                if original_member is None and plan.member.index not in announced:
                    announced.add(plan.member.index)
                    _notify(observer, "stage_end", label="prepare", exit_code=0, ok=True,
                            elapsed_seconds=future.result()[2], progress=None)

            def preparations_complete():
                """Every member is prepared: seal the preparation's receipt and clocks, once."""
                if completion["done"]:
                    return
                completion["done"] = True
                elapsed = time.monotonic() - preparation_started
                fetched = _fetch_seconds(
                    [root / "members" / f"member-{plan.member.index:03d}"
                     for plan, binding, original_member, future in jobs
                     if original_member is None and future.result()[1] is None],
                    preparation_started_unix, time.time())
                # The door's stage clocks, handed to the session so
                # ensemble-run.json names where the whole run's wall went
                # (fetch, prepare, forecast, products).  The session reads
                # them when it ends; start-first fills them here, while the
                # runner is already up.
                stage_clock.update(plan=preparation_started - door_started, fetch=fetched,
                                   prepare=elapsed - fetched)
                if start_first:
                    stage_clock["forecast_started"] = time.monotonic()
                if all(future.done() for _, future in seals):
                    # A streamed preparation still reads its bank until it
                    # seals; the door's last step removes the banks then.
                    for bank in composition_banks.values():
                        bank.cleanup()
                    for folder in horizontal_folders.values():
                        folder.cleanup()
                with receipt_lock:
                    receipt["preparation_execution"]["elapsed_seconds"] = elapsed
                    receipt["preparation_execution"]["streamed_members"] = sorted(
                        member_id for member_id, row in prepared.items() if "prepared_head_sha256" in row)
                    receipt["preparation_execution"]["complete_seconds"] = round(
                        time.monotonic() - door_started, 3)
                    receipt["preparation_execution"]["host_admission"] = admission.receipt()
                    receipt["preparation_execution"]["download_admission"] = download_admission.receipt()
                    receipt["members"].sort(key=lambda row: roster_position[row["member_id"]])
                    receipt["preparation_execution"]["shared_preparation"] = _shared_preparation_receipt(
                        receipt["members"], horizontal_banks, decode_shared=set(composition_banks))
                if canaries is not None:
                    canaries.close()
                    receipt["canary_sources"] = list(canaries.bindings)
                with receipt_lock:
                    receipt["preparation_status"] = "ready"
                    publish()

            def first_failed_preparation():
                """The first failed member preparation in roster order, after every one has ended."""
                if "member" in preparation_failure:
                    return preparation_failure["member"], preparation_failure["error"]
                from concurrent.futures import wait as wait_all
                wait_all({future for _, _, _, future in jobs})
                for plan, binding, original_member, future in jobs:
                    if future.cancelled():
                        continue
                    error = future.exception()
                    if error is not None:
                        return plan.member.index, error
                return None

            def seal_if_every_member_prepared():
                # After a stop or a forecast failure: preparations still
                # running were joined above; if every one finished, the
                # receipt says ready, so a relaunch reuses them (as the
                # barrier path's receipt did).
                if completion["done"] or not jobs or any(
                        not future.done() or future.cancelled() or future.exception() is not None
                        for _, _, _, future in jobs):
                    return
                for entry in jobs:
                    record(entry)
                preparations_complete()
            late["seal"] = seal_if_every_member_prepared

            base = recipe.members[0].index
            if start_first:
                for entry in jobs:
                    entry[3].add_done_callback(lambda future, entry=entry: record_when_done(entry, future))
                where.update(stage="prepare", member_id=base)
                record(entries[base])
                announce(entries[base])
                if all(future.done() for _, _, _, future in jobs) and first_failed_preparation() is None:
                    for entry in jobs:
                        record(entry)
                        announce(entry)
                    preparations_complete()
            else:
                # The barrier: every member in roster order before the runner.
                for entry in jobs:
                    where.update(stage="prepare", member_id=entry[0].member.index)
                    record(entry)
                    announce(entry)
                pool.shutdown(wait=True)
                preparations_complete()
                if options["prepare_only"]:
                    with receipt_lock:
                        receipt["status"] = "prepared"
                        receipt["kernel_prewarm"] = kernel_warm.join()
                    publish()
                    _say(f"prepare-only: {len(recipe.members)} members prepared under {root / 'members'}; "
                         f"launch without --prepare-only and with --outdir {root}")
                    return 0
            publish()
            where.update(stage="forecast", member_id=None, started=time.monotonic())
            if not start_first:
                stage_clock["forecast_started"] = where["started"]
            bundle = (stage_cli.resolve_bundle(Path(prepared[base]["prepared_root"]))
                      if "prepared_head_sha256" not in prepared[base] else
                      stage_cli.resolve_head_bundle(Path(prepared[base]["prepared_root"]),
                                                    prepared[base]["prepared_head_sha256"]))
            forecast_dir = root / "run"
            # Relaunching an explicit failed run folder must not mix its old
            # forecast outputs into this attempt or trip the create-only runner.
            if forecast_dir.exists():
                forecast_dir = root / "forecast-attempts" / "run-001"
                attempt = 1
                while forecast_dir.exists():
                    attempt += 1
                    forecast_dir = root / "forecast-attempts" / f"run-{attempt:03d}"
            cache = {}

            def provider(*, shared_inputs, member_id, request):
                # This member's own preparation, waited on alone: a card's pair
                # is bound as soon as its two members are ready, whatever the
                # other members are still doing.
                entry = entries[member_id]
                if member_id not in recorded:
                    try:
                        entry[3].result()
                    except BaseException as error:
                        preparation_failure.setdefault("member", member_id)
                        preparation_failure.setdefault("error", error)
                        raise
                    record(entry)
                announce(entry)
                if not completion["done"] and len(recorded) == len(jobs):
                    preparations_complete()
                # Member ``base`` IS the bundle the runner preflighted; every other
                # member is the same preflight applied to its own prepared bundle.
                extra = start_overrides_by_member.get(member_id)
                if not extra and (member_id == base or prepared[member_id] == prepared[base]):
                    return shared_inputs
                binding = tuple(prepared[member_id][name] for name in
                                ("prepared_root", "experiment_config", "wps_namelist"))
                if extra:
                    binding += (json.dumps(extra, sort_keys=True, default=str),)
                if binding not in cache:
                    # A member whose bundle the preflight refuses is that
                    # member's forecast failure, and the receipt says which.
                    where["member_id"] = member_id
                    cache[binding] = (member_inputs(shared_inputs, prepared[member_id],
                                                    runtime_run_overrides=extra) if extra else
                                      member_inputs(shared_inputs, prepared[member_id]))
                    where["member_id"] = None
                return cache[binding]

            def raise_preparation_failure(stop=None):
                # A member's preparation failed while the runner was up: it is
                # that preparation's failure, as on the barrier path (its own
                # exit code and sentence), not the forecast's.
                if not start_first or (stop is not None and "member" not in preparation_failure):
                    return
                failure = first_failed_preparation()
                if failure is not None:
                    where.update(stage="prepare", member_id=failure[0])
                    raise failure[1]

            sim = stage_cli.sim_command(
                bundle, experiment_config=Path(prepared[base]["experiment_config"]),
                wps_namelist=(None if prepared[base]["wps_namelist"] is None else
                              Path(prepared[base]["wps_namelist"])), outdir=forecast_dir,
                physics_profile=None, progress_format="jsonl",
                render_products=options.get("render_products"),
                **({"devices": args.devices} if getattr(args, "devices", None) is not None else {}),
                tiles=member_tiles(experiment, bundle),
                memory_gate=not options.get("no_memory_gate"))
            with receipt_lock:
                receipt["status"] = "forecasting"
                receipt["forecast_directory"] = str(forecast_dir)
                receipt["preparation_execution"]["forecast_started_seconds"] = round(
                    time.monotonic() - door_started, 3)
            publish()
            _say(f"running {len(recipe.members)} members in {forecast_dir}"
                 + ("" if completion["done"] else
                    f" ({len(recorded)} of {len(recipe.members)} prepared; each member is bound "
                    "as its own preparation ends)"))
            # The pre-warm is joined (at most its own wait) right before the
            # runner, which start-first opens once member 0 is prepared.
            prewarm = kernel_warm.join()
            with receipt_lock:
                receipt["kernel_prewarm"] = prewarm
            publish()
            _notify(observer, "stage_begin", label="forecast", command=list(sim))
            from woof.timeline.ledger import emit as _clock, span as _clocked
            with _clocked("boot.forecast.runner_import"):
                if bundle["layout"] == "tree":
                    from woof import prepared_domain_tree_forecast as runner
                else:
                    from woof import prepared_single_domain_forecast as runner
            _clock("boot.forecast.session_open", "begin")
            # Bind the prepared authority before the real session constructor
            # validates member_variants and active surface controls. Binding it
            # after entering the scope refused a fully prepared named roster.
            with production_run_scope(request, output_directory=forecast_dir,
                                      input_provider=provider, render_products=options.get("render_products"),
                                      **({"restart_roster": args.restart_roster}
                                         if getattr(args, "restart_roster", None) is not None else {})) as session:
                _clock("boot.forecast.session_open", "end")
                if session is not None:
                    # The same dict: start-first fills its preparation clocks
                    # when the last member is prepared, before any step.
                    session.door_stage_clock = stage_clock
                try:
                    code = runner.main(sim[3:], observer=hosted_observer)
                except BaseException as error:
                    raise_preparation_failure(
                        stop=error if isinstance(error, (KeyboardInterrupt, SystemExit)) else None)
                    raise
                raise_preparation_failure()
                if start_first and not completion["done"]:
                    # A runner that finished without asking for a member
                    # (only a stand-in does) still leaves a complete receipt.
                    for entry in jobs:
                        record(entry)
                        announce(entry)
                    preparations_complete()
                if code:
                    # The runner said why on its own line (a refusal, or a
                    # source lead later than its budget) and returned its code.
                    # The session's run record keeps the real error and its
                    # members; the receipt takes them from there.
                    code = int(code)
                    forecast_record = _forecast_record(forecast_dir)
                    rows = list(forecast_record.get("failed_members") or ())
                    failed(None, code, stopped=forecast_record.get("status") == "interrupted",
                           error_class=forecast_record.get("error_type"),
                           message=forecast_record.get("error") or f"the forecast stage exited {code}",
                           rows=rows)
                    print(f"ensemble: stopped during {subject(forecast_members(rows))} "
                          f"(exit {code}). No later member or stage ran; "
                          f"{root / RECEIPT_NAME} records it."
                          + (f" Its finished work is kept: woof resume {config} --outdir {root} continues every member."
                             if (forecast_dir / "ensemble-restart.json").is_file() else ""),
                          file=sys.stderr, flush=True)
                    return code
                if stream_heads and seals:
                    # Written on every streamed run (0.0 when every boundary
                    # sealed before the forecast ended), not only when a seal
                    # was still running: the receipt always says it.
                    waited = time.monotonic()
                    for _, future in seals:
                        future.result()
                    with receipt_lock:
                        receipt["preparation_execution"]["sealed_after_forecast_seconds"] = round(
                            time.monotonic() - waited, 3)
                products_receipt = session.completed_products()
                forecast_record = getattr(session, "last_manifest", None) or {}
                timing_seconds = forecast_record.get("timing_seconds")
                # A run that went on without a member says so in its receipt and in its last line too.
                without = {key: forecast_record[key] for key in ("members_not_completed", "failed_members", "note")
                           if key in forecast_record}
        finally:
            # A forecast that ended early stops the preparations it started
            # on, so the run ends with its own error, not after every later
            # boundary time is built (boundary_stream.run_chained does the
            # same for plain go).
            _stop_streamed_preparations(prepared, seals, "the ensemble forecast ended")
            # The pool's own futures: a member's head future is answered by
            # its preparation thread, at its head or at its end.
            for _, future in seals:
                future.cancel()
            # No worker can still read a shared bank when it is removed.
            pool.shutdown(wait=True, cancel_futures=True)
            if start_first and "seal" in late:
                try:
                    late["seal"]()
                except Exception:  # noqa: BLE001 - the run's own failure is what is reported
                    pass
        _notify(observer, "stage_end", label="forecast", exit_code=0, ok=True,
                elapsed_seconds=time.monotonic() - where["started"], progress=None)
    except BaseException as error:  # noqa: BLE001 - every exit is recorded in the receipt
        if canaries is not None:
            canaries.close(raise_error=False)
        code = _exit_code(error)
        from woof.ensemble.execution import failed_member_rows
        what = subject(forecast_members(failed_member_rows(error))
                       if where["stage"] == "forecast" else ())
        said = (str(error) or type(error).__name__).rstrip(".")
        if isinstance(error, SystemExit):
            # A stop signal, as run control reads it: the session says
            # ``interrupted``, so the receipt does too, with the stop's own
            # code.  One sentence, and the stop keeps the process status.
            failed(error, code, stopped=True)
            print(f"ensemble: interrupted during {what} (exit {code}). No later member "
                  f"or stage ran; {root / RECEIPT_NAME} records it.",
                  file=sys.stderr, flush=True)
            raise
        if code is not None:
            # A stage's own exit: it printed its reason above.  One line
            # and its code, as the ordinary door ends.
            failed(error, code)
            verb = "interrupted" if code == 130 else "stopped"
            print(f"ensemble: {verb} during {what}: {said}. No later member "
                  f"or stage ran; {root / RECEIPT_NAME} records it.",
                  file=sys.stderr, flush=True)
            return code
        failed(error, 2 if isinstance(error, ValueError) else 1)
        if isinstance(error, ValueError):
            # A refusal reached from inside a chain: the command's own
            # boundary prints its sentence at exit 2.
            raise
        if not isinstance(error, Exception):
            raise                              # GeneratorExit
        import traceback
        log = root / FAILURE_LOG_NAME
        try:
            log.write_text(traceback.format_exc(), encoding="utf-8")
            kept = f" Its traceback is in {log}."
        except OSError:
            kept = ""
        print(f"ensemble: {what} failed: {type(error).__name__}: {said}. "
              f"{root / RECEIPT_NAME} records it.{kept}", file=sys.stderr, flush=True)
        if explain_enabled(args):
            traceback.print_exc()
        return 1
    finally:
        if companion_turns is not None:
            companion_turns.close()
        for bank in composition_banks.values():
            bank.cleanup()
        for folder in horizontal_folders.values():
            folder.cleanup()
        # A failed or stopped run leaves no pre-warm child behind.
        kernel_warm.join(0)
    receipt["status"] = "complete"
    receipt["products"] = products_receipt
    if timing_seconds is not None:
        receipt["timing_seconds"] = timing_seconds
    receipt.update(without)
    publish()
    from woof.ensemble.execution import member_label as members_label
    gone = without.get("members_not_completed", ())
    held = f"{len(recipe.members) - len(gone)} of {len(recipe.members)}" if gone else len(recipe.members)
    again = (f"; woof resume {config} --outdir {root} runs {members_label(gone)} again"
             if gone and (forecast_dir / "ensemble-restart.json").is_file() else "")
    _say(f"complete: {held} members, products under {forecast_dir}; "
         f"member plan in {root / RECEIPT_NAME}{again}")
    return 0
