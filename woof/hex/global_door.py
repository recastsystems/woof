"""``woof hex global``: one command from a global row and a cycle to a scored,
drawn and exported forecast.

    woof hex global --row global-60km --cycle 2026-10-11T12 --work-dir RUN

THE STAGES, in order, each one an existing door this module composes and does
not reimplement:

  mesh      the NCAR-published quasi-uniform mesh the row names, fetched once
            into the mesh cache and pinned by the SHA-256 of the archive and
            of the grid file inside it;
  static    the native static for that grid, built once by rw_mpas_static with
            the native init_atmosphere static stream and the native GWD
            statistics, and registered as a runtime mesh row (bytes pinned) so
            the forecast door binds it like any registered mesh;
  init      ``init-source`` for the row's source (GFS by default) at the cycle;
  forecast  the forecast door, which picks how many cards the mesh needs from
            its own capacity rows and spreads it over them (``--devices``
            overrides);
  products  the standard product set through the Rust renderer;
  export    the history on a regular lat-lon grid, without drawing;
  score     the observation scorecard over the whole globe.

A stage with nothing to do says so: a cached mesh or static is skipped OUT
LOUD, with the digest that made the skip safe, because a quiet skip is how a
reader comes to believe a static was built when a stale one was used.

THE MACHINE SURFACE.  Every run writes, under ``--work-dir``:
``global-plan.json`` (the run plan: row, paths, every stage's argument vector,
the card estimate), ``status.json`` (atomic, one document) and
``events.jsonl`` (append-only), the contract in :mod:`woof.hex.run_status`, and
``global-receipt.json`` at the end.  ``woof hex run-plan`` prints the plan
without running anything.

A new resolution, mesh or physics arm is a row of ``data/global-runs.v1.json``,
never a code path here.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from typing import Any, Mapping, Sequence
import urllib.error
import urllib.request

from .engines import static_geog_argv
from .errors import MpasPortError

DATA = Path(__file__).with_name("data")
TABLE = DATA / "global-runs.v1.json"
SCHEMA = "gpuwm-hex.global-runs/v1"
PLAN_SCHEMA = "gpuwm-hex.global-plan/v1"
RECEIPT_SCHEMA = "gpuwm-hex.global-run/v1"
FETCH_SCHEMA = "gpuwm-hex.global-mesh-fetch/v1"
STAGES = ("mesh", "static", "init", "forecast", "products", "export", "score")
CACHE_ENV = "WOOF_HEX_GLOBAL_CACHE"
PENDING = "PENDING"


class GlobalDoorError(MpasPortError):
    """The global door refuses, and says why."""


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------
def _live_followers(forecast: Path) -> list[int]:
    """Process ids of live ``store <forecast> --follow`` keepers (woof.hex.forecast_door.start_store_follower) of this
    forecast root, read from /proc (none where /proc is absent)."""
    import os
    wanted = str(forecast)
    found = []
    proc = Path("/proc")
    if not proc.is_dir():
        return found
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [a.decode(errors="replace") for a in argv if a]
        if "store" in words and "--follow" in words and wanted in words:
            found.append(int(entry.name))
    return sorted(found)


#: How long a resume in place waits for the previous run's store follower to keep its last hours.
RESUME_FOLLOWER_WAIT_SECONDS = 900.0


def _wait_for_followers(forecast: Path, status, *, timeout: float | None = None, poll: float = 2.0) -> None:
    """Wait until no store follower of ``forecast`` is alive, or stop by name.

    THE BREAKAGE THIS PREVENTS (1 Dec 2026, gfs_v17 on two ranks): a resume in place started while the straight
    run's follower was still keeping its last hours; the root was moved aside, the follower (which follows the path)
    made <work>/forecast/products/... again, and the resumed driver stopped on 'output root must be absent'."""
    import time as _time
    pids = _live_followers(forecast)
    if not pids:
        return
    status.note(f"resume: waiting for the previous run's store follower (pid {', '.join(map(str, pids))}) to keep "
                f"its last hours of {forecast}")
    limit = RESUME_FOLLOWER_WAIT_SECONDS if timeout is None else float(timeout)
    deadline = _time.monotonic() + limit
    while pids and _time.monotonic() < deadline:
        _time.sleep(poll)
        pids = _live_followers(forecast)
    if pids:
        raise GlobalDoorError(f"the previous run's store follower (pid {', '.join(map(str, pids))}) is still "
                         f"keeping {forecast} after {limit:.0f} s; resume once it has ended (its log: "
                         f"{forecast / 'store.log'})")


def _orphans_aside(forecast: Path, status) -> None:
    """An attempt stopped after its physics initialization and before its folder leaves <forecast>.physics-init.nc*
    alone; it moves aside so the forecast door does not refuse "physics initialization destination already exists"."""
    import datetime as _dt
    if forecast.is_dir() or not forecast.parent.is_dir():
        return
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    orphans = sorted(forecast.parent.glob(forecast.name + ".physics-init.nc*"))
    for item in orphans:
        item.rename(item.with_name(f"{forecast.name}.unstarted-{stamp}{item.name[len(forecast.name):]}"))
    if orphans:
        status.note("an earlier attempt's physics initialization with no forecast folder moved aside: "
                    + ", ".join(item.name for item in orphans))


def _find_checkpoint(command: list[str], forecast: Path, status) -> list[str]:
    """``command`` with its ``--restart-from`` naming a file that is there: a checkpoint of ``forecast/`` that an earlier
    resume moved aside is read from the folder it went to.

    THE BREAKAGE THIS PREVENTS (0.7.13): a resumed run that died could not be resumed again with the same command. The first
    resume had moved forecast/ (and the named checkpoint in it) to forecast.resumed-from-<time>, so the second named a file
    that was gone. Asked before anything moves, so a checkpoint that is nowhere is refused with the folders as they were."""
    at = next((i for i, a in enumerate(command) if a == "--restart-from" or a.startswith("--restart-from=")), None)
    if at is None or (command[at] == "--restart-from" and at + 1 >= len(command)):
        return command
    joined = command[at].startswith("--restart-from=")
    named = command[at][len("--restart-from="):] if joined else command[at + 1]
    root = Path(os.path.normpath(forecast))
    path = Path(named)
    whole = Path(os.path.normpath(path if path.is_absolute() else Path.cwd() / path))
    folders = sorted(root.parent.glob(root.name + ".resumed-from-*"), reverse=True)
    newest = max((p for folder in (root, *folders) for p in folder.glob("*.pkl")), key=lambda p: p.stat().st_mtime, default=None)
    if whole.exists():
        if root in whole.parents and newest is not None and newest.name > whole.name:
            print(f"woof hex global: resuming from {whole.name}; a later checkpoint is there too: {newest}", file=sys.stderr, flush=True)
        return command
    if root not in whole.parents:
        return command      # not this run's own: the forecast command names a file it cannot read
    found = next((folder / whole.relative_to(root) for folder in folders if (folder / whole.relative_to(root)).exists()), None)
    if found is None:
        raise GlobalDoorError(f"--restart-from {named} is not there, in {root.name}/ or in a folder an earlier resume moved it to; "
                              + (f"the newest checkpoint of this run is {newest}" if newest is not None else "this run holds no checkpoint"))
    status.note(f"resume: the checkpoint is read from {found}, where an earlier resume moved it")
    print(f"woof hex global: an earlier resume moved this checkpoint; reading {found}"
          + (f" (a later one is there too: {newest})" if newest is not None and newest.name > found.name else ""),
          file=sys.stderr, flush=True)
    command = list(command)
    command[at if joined else at + 1] = f"--restart-from={found}" if joined else str(found)
    return command


def _frames(folder: Path) -> dict[str, tuple[str, Path]]:
    """{file name: (valid time, path)} of the output files in a forecast folder: every netCDF named by its valid time
    (history, diag, cuda-history, gfs-sfcf), restart files apart."""
    from .products_door import frame_stamp

    return {path.name: (stamp, path) for path in Path(folder).glob("*.nc")
            if "restart" not in path.name and path.is_file() and (stamp := frame_stamp(path)) is not None}


def join_resumed(forecast: Path) -> list[Path]:
    """Put the hours before a resume beside the resumed hours, in the one forecast folder; returns the files added.

    The run stopped and resumed left each stretch in a folder of its own (``forecast.resumed-from-<time>``). From the
    newest back, each gives the files valid before the first the forecast folder already holds, so where two stretches
    ran the same hour the later one's is kept. A file is a hard link (no space, no copy); a file system without them
    gets a symbolic link, and one without either a copy. The folder moved aside keeps its own.

    THE BREAKAGE THIS PREVENTS (0.7.13): after a resume the maps, the export and the scoring read the resumed hours only;
    a 10-day run resumed at day 6 ended with four days of maps."""
    import os
    import shutil

    forecast, added = Path(forecast), []
    here = _frames(forecast) if forecast.is_dir() else {}
    if not here:
        return added
    first = min(stamp for stamp, _ in here.values())
    for earlier in sorted(forecast.parent.glob(forecast.name + ".resumed-from-*"), reverse=True):
        found = _frames(earlier) if earlier.is_dir() else {}
        for name, (stamp, path) in sorted(found.items()):
            target = forecast / name
            if stamp >= first or target.exists():
                continue
            for put in (os.link, lambda a, b: os.symlink(os.path.abspath(a), b), shutil.copy2):
                try:
                    put(path.resolve(), target)
                    break
                except FileExistsError:
                    break
                except (OSError, NotImplementedError):
                    continue
            else:
                raise GlobalDoorError(f"{path} could not be linked or copied into {forecast}")
            added.append(target)
        first = min([first, *(stamp for stamp, _ in found.values())])
    return added


class _Rejoin(threading.Thread):
    """Runs ``join_resumed`` as soon as the resumed forecast has written its first output, so the scorer the forecast
    starts at its own end finds the whole run too; ``finish`` does it for a run too short to have been seen."""

    def __init__(self, forecast: Path, status, *, poll: float = 1.0):
        super().__init__(name="rejoin", daemon=True)
        self.forecast, self.status, self.poll, self.over = Path(forecast), status, poll, threading.Event()

    def _join(self) -> int:
        added = join_resumed(self.forecast)
        if added:
            self.status.note(f"resume: {len(added)} output files of the hours before it are in {self.forecast} too, so "
                             "the maps, the export and the scoring take the whole run")
        return len(added)

    def run(self) -> None:
        while not self.over.wait(self.poll):
            try:
                if self.forecast.is_dir() and _frames(self.forecast):
                    self._join()
                    return
            except (OSError, GlobalDoorError) as error:   # finish() tries again and says it
                self.status.note(f"resume: {error}")
                return

    def finish(self) -> int:
        self.over.set()
        if self.is_alive():
            self.join()
        return self._join()


def load_table(path: Path | str | None = None) -> dict[str, Any]:
    path = Path(path) if path else TABLE
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != SCHEMA:
        raise GlobalDoorError(
            f"{path} is not a {SCHEMA} document (schema {data.get('schema')!r}); its rows "
            f"cannot be read as stage bindings")
    ids = [row["id"] for row in data["rows"]]
    duplicate = sorted({name for name in ids if ids.count(name) > 1})
    if duplicate:
        raise GlobalDoorError(f"global rows {duplicate} occur more than once in {path}")
    for row in data["rows"]:
        if row["mesh"] not in data["meshes"]:
            raise GlobalDoorError(f"global row {row['id']!r} names mesh {row['mesh']!r}, which the table lacks")
        if row["physics"] not in data["physics"]:
            raise GlobalDoorError(f"global row {row['id']!r} names physics {row['physics']!r}, which the table lacks")
    data["_path"] = str(path)
    data["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return data


def resolve_row(table: Mapping[str, Any], name: str, physics: str | None = None
                ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows = [row for row in table["rows"] if row["id"] == name]
    if len(rows) != 1:
        known = ", ".join(row["id"] for row in table["rows"])
        raise GlobalDoorError(f"no global row {name!r} (rows: {known})")
    row = dict(rows[0])
    if physics is not None:
        if physics not in table["physics"]:
            raise GlobalDoorError(
                f"--physics-row {physics!r} is not a physics row (rows: {', '.join(table['physics'])})")
        row["physics"] = physics
    return row, dict(table["meshes"][row["mesh"]]), dict(table["physics"][row["physics"]])


_FORECAST_PHYSICS_FLAGS = {"--physics-backend": "backend", "--physics-profile": "profile",
                           "--physics-suite": "suite", "--physics-mode": "mode",
                           "--physics-namelist": "namelist"}


def forecast_arg_physics(forecast_args: Sequence[str] | None) -> dict[str, str]:
    """The physics choices a run passes through ``--forecast-arg``, spelled ``--flag=VALUE`` or as two
    ``--forecast-arg`` values.  The last one wins, as in the forecast door's own parser."""

    found: dict[str, str] = {}
    items = [str(item) for item in forecast_args or ()]
    index = 0
    while index < len(items):
        flag, equals, value = items[index].partition("=")
        if flag in _FORECAST_PHYSICS_FLAGS:
            if not equals:
                if index + 1 >= len(items):
                    break  # the forecast door refuses a flag with no value by name
                index += 1
                value = items[index]
            found[_FORECAST_PHYSICS_FLAGS[flag]] = value
        index += 1
    return found


def producer_init_flags(forecast_args: Sequence[str] | None, geog: Any = None) -> list[str]:
    """``--physics-suite SUITE`` (and ``--geog``) for the init when the run's suite initializes through its own
    producer (hrrrv5, rrfs_*: RUC's nine soil levels and the fork's own static), else nothing.

    THE BREAKAGE THIS PREVENTS (60 km hrrrv5 physics multipliers from a global row, 18 Dec 2026): the global door's
    init-source was given no suite, so it built the row's own start (Noah's four soil levels) whatever suite the
    forecast ran, and every hrrrv5 forecast stopped at the door after the init ("carries 4 soil levels ... sf_ruc
    integrates 9").  mesh-plan and the regional door already forward the suite (physics_default.init_flags).  Every
    other suite's init argv is unchanged.  ``--geog`` is the root the door's static reads; with none, init-source
    stages its own (init_sources.prepare_producer_geog).
    """
    from .physics_default import init_producer, producer_land
    suite = forecast_arg_physics(forecast_args).get("suite")
    if not suite or not init_producer(suite):
        return []
    return ["--physics-suite", suite, *producer_land(forecast_args, suite), *(["--geog", str(Path(geog).expanduser().absolute())] if geog else [])]


def start_suite_flags(forecast_args: Sequence[str] | None) -> list[str]:
    """The suite and its scheme choices for the start command, when the run's land model has other soil layers than the
    plain start's four (RUC: nine); else nothing, so every other suite's start command is unchanged.

    THE BREAKAGE THIS PREVENTS (22 Dec 2026, a global row and a country region on rrfs_v2_dev): the start was made for
    Noah, and the forecast made it again for RUC without the source's cloud, rain, ice, snow and graupel and with skin
    temperatures up to 40 K off. A start is made again whole now (woof.hex.start_again); this saves making it twice."""
    from .init_physics import init_selection
    from .physics_default import init_flags, init_producer
    words = init_flags(forecast_args)
    if "--physics-suite" not in words:
        return []
    suite = words[words.index("--physics-suite") + 1]
    if init_producer(suite):
        return []  # its model has its own start program (producer_init_flags)
    picks = [words[i + 1] for i, word in enumerate(words) if word == "--physics"]
    return words if init_selection(suite, None, overrides=picks or None)["land_surface"] == "ruc" else []


def forecast_physics_arm(table: Mapping[str, Any], named: Mapping[str, str],
                         physics_row: str | None) -> tuple[str, dict[str, Any]] | None:
    """The physics arm a run takes when ``--forecast-arg`` names a suite or a namelist, or None.

    THE BREAKAGE THIS PREVENTS (G12, 2026-10-20): ``--forecast-arg=--physics-suite=mesoscale_reference``
    ran the MPAS suite, but the plan (and the ``global-plan.json`` the run keeps as its physics record)
    said ``physics: arwen``, "No override: the forecast door's own default", and the WOOF-ArWen arm's step
    cap was computed for it.  The suite is the run's physics: it is labelled as such, carries no WOOF-ArWen
    overrides, and its step cap is the one the forecast door itself applies to that suite's selectors
    (:func:`default_step_cap`)."""

    suite, namelist = named.get("suite"), named.get("namelist")
    if suite is None and namelist is None:
        return None
    if physics_row is not None:
        raise GlobalDoorError(
            f"--physics-row {physics_row} and "
            + (f"--physics-suite {suite}" if suite is not None else f"--physics-namelist {namelist}")
            + " both name the run's physics; give one")
    if suite is None:
        return "namelist", {
            "about": f"The physics of MPAS namelist {namelist} (--physics-namelist): its "
                     "config_physics_suite and scheme selectors, resolved by the forecast door, whose receipt "
                     "records the suite it ran.",
            "overrides": {}, "namelist": namelist, "selectors": {}}
    from .physics_suites import load_table as load_suites, mpas_suite_names, recordable_suite_names, suite_row

    if suite not in recordable_suite_names():
        from .physics_guide import unknown_suite
        raise GlobalDoorError("--physics-suite: " + unknown_suite(suite))
    if suite in mpas_suite_names():
        selectors = dict(load_suites()["mpas_suites"]["suites"][suite])
        about = (f"MPAS-A's own {suite} suite (--physics-suite), resolved by the forecast door "
                 "as MPAS resolves it: " + ", ".join(f"{key}={value}" for key, value in selectors.items()) + ".")
    else:
        hex_row = suite_row(suite)
        selectors = dict(hex_row.get("selectors") or {})
        about = f"The hex {suite} suite (--physics-suite): {hex_row.get('describes', '')}".rstrip(": ")
    return suite, {"about": about, "overrides": {}, "suite": suite, "selectors": selectors}


def engine_identities() -> frozenset[str]:
    """The algorithm identities of the importable engine that a step cap can depend on: its default
    YSU generation in the arithmetic mode this process selects (``GPUWM_WRF_EXACT``), and its
    cumulus schemes.  Empty when the engine publishes neither table.  The forecast door runs on the
    same engine, so these are the schemes the run takes; the door asks only to decide whether an
    arm's ``max_dt_seconds`` still binds."""

    found: set[str] = set()
    try:
        from woof.wrf_exact import ENABLED
        from woof.ysu_generations import YSU_DEFAULT_GENERATION, ysu_algorithm_identity
        found.add(str(ysu_algorithm_identity(YSU_DEFAULT_GENERATION, strict=bool(ENABLED))))
    except (ImportError, AttributeError, KeyError, ValueError):
        pass
    try:
        from woof.checkpoint_identity import CUMULUS_ALGORITHM_IDENTITIES
        found.update(str(value) for value in CUMULUS_ALGORITHM_IDENTITIES.values())
        # THE BREAKAGE THIS PREVENTS (gpuwm 3.0.20): --numerics strict applies New Tiedtke's rates unbounded, as WRF
        # does, and names that form, so a strict 120 km globe fell from 720 s to 300 s.  Strict reproduces the
        # reference at the reference's own step, so the fast form this engine carries counts for it.
        from woof import numerics
        if numerics.mode() == "strict" and "new-tiedtke-wrf461-cumastrn-v1" in found and not ENABLED:
            found.add("new-tiedtke-wrf461-cumastrn-donor-bound-v2")
    except (ImportError, AttributeError, NameError):
        pass
    try:
        # TEMPO's semi-Lagrangian sedimentation on the column route (one call per 300 s inner step): an engine
        # that reads tempo_sedi_semi / tempo_decfl names it (microphysics_inner_step passes them only then).
        from woof.core.tempo_substep import SEMI_LAGRANGIAN_IDENTITY
        found.add(str(SEMI_LAGRANGIAN_IDENTITY))
    except (ImportError, AttributeError):
        pass
    return frozenset(found)


def row_step(mesh: Mapping[str, Any], physics: Mapping[str, Any], *,
             engine: frozenset[str] | set[str] = frozenset()) -> dict[str, Any]:
    """The forecast step a row runs: the mesh's own (MPAS's 6 s per km, rounded down to divide the
    hour), unless the physics arm declares ``max_dt_seconds``. Then the largest step at or under that
    cap that divides the hour, and the arm's measured reason with it.

    The cap is the physics arm's, not the mesh's: the mesh row is shared by every arm, and a step
    a scheme cannot take is a property of the scheme (``max_dt_why`` in the table).

    A cap dies with its defect: ``max_dt_retired_by_engine`` lists the engine algorithm identities
    that carry the fix, and the cap is retired when ``engine`` (:func:`engine_identities`) holds all
    of them.  Then the mesh's own step runs and the plan records which cap was retired and by what;
    otherwise the plan names the identities the engine lacks."""
    from .mpas_defaults import SECONDS_PER_KM, default_dt_seconds

    mesh_dt = float(default_dt_seconds(float(mesh["nominal_dx_m"]))["dt_seconds"])
    cap = physics.get("max_dt_seconds")
    if cap is None or mesh_dt <= float(cap):
        return {"dt_seconds": mesh_dt, "capped": False, "mesh_dt_seconds": mesh_dt, "source": "mesh"}
    required = sorted(str(value) for value in physics.get("max_dt_retired_by_engine") or ())
    if required and set(required) <= set(engine):
        return {"dt_seconds": mesh_dt, "capped": False, "mesh_dt_seconds": mesh_dt, "source": "mesh",
                "cap_retired": {"cap_seconds": float(cap), "engine_identities": required}}
    capped = float(default_dt_seconds(float(cap) * 1000.0 / SECONDS_PER_KM)["dt_seconds"])
    step = {"dt_seconds": capped, "capped": True, "mesh_dt_seconds": mesh_dt, "cap_seconds": float(cap),
            "source": "physics arm", "why": physics.get("max_dt_why")}
    if required:
        step["engine_lacks"] = sorted(set(required) - set(engine))
    return step


def default_step_cap(dt_selection: Mapping[str, Any], selectors: Mapping[str, Any], *,
                     radiation_seconds: float, engine: frozenset[str] | set[str] | None = None,
                     table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The forecast door's DEFAULT step under the physics arm's long-step cap (:func:`row_step`).

    THE BREAKAGE THIS PREVENTS (hex 0.4.0 recut, 2026-10-16): only this door capped its rows, so a
    bare ``woof hex forecast`` on the 120 km or 60 km globe took the mesh's own step (600 s, 360 s)
    with YSU and showed the single boundary-layer-top layers 5 to 24 K hotter than their neighbours
    that the cap exists for (the ``arwen`` arm's ``max_dt_why``).  A YSU selection now takes the same
    cap on any door; Grell-Freitas with it takes the ``morrison`` arm's, which no engine bound retires.
    The cap dies with its defect exactly as here: an engine carrying every identity in the arm's
    ``max_dt_retired_by_engine`` runs the mesh's own step.  Only the default (``source == "mesh"``)
    is capped; an explicit ``--dt`` or a namelist ``config_dt`` is the caller's and runs as given."""
    from .mpas_defaults import SECONDS_PER_KM, default_dt_seconds

    selection = dict(dt_selection)
    if selection.get("source") != "mesh" or str(selectors.get("config_pbl_scheme", "")) != "bl_ysu":
        return selection
    table = load_table() if table is None else table
    arm_name = "morrison" if str(selectors.get("config_convection_scheme", "")) == "cu_grell_freitas" else "arwen"
    arm = table["physics"][arm_name]
    cap = arm.get("max_dt_seconds")
    mesh_dt = float(selection["dt_seconds"])
    if cap is None or mesh_dt <= float(cap):
        return selection
    required = sorted(str(value) for value in arm.get("max_dt_retired_by_engine") or ())
    engine = engine_identities() if engine is None else engine
    if required and set(required) <= set(engine):
        selection["cap_retired"] = {"cap_seconds": float(cap), "engine_identities": required, "arm": arm_name}
        return selection
    capped = default_dt_seconds(float(cap) * 1000.0 / SECONDS_PER_KM, radiation_seconds=float(radiation_seconds))
    capped.update(source="physics cap", mesh_dt_seconds=mesh_dt, cap_seconds=float(cap), arm=arm_name,
                  why=arm.get("max_dt_why"),
                  rule=f"the {arm_name} arm's {float(cap):g} s cap (data/global-runs.v1.json) under the mesh's "
                       f"own {mesh_dt:g} s, rounded down to divide the hour")
    if required:
        capped["engine_lacks"] = sorted(set(required) - set(engine))
    return capped


#: The RunConfig word that sets TEMPO's inner time step (woof.core.tempo_substep).
INNER_STEP_WORD = "tempo_inner_seconds"
#: The RunConfig words of TEMPO's semi-Lagrangian sedimentation (woof.core.tempo_substep): on/off (1/0) and
#: the sub-step Courant limit (the GFS decfl).
SEDI_SEMI_WORD = "tempo_sedi_semi"
DECFL_WORD = "tempo_decfl"


def _whole_word(overrides: Mapping[str, Any], word: str, allowed: str, ok) -> int | None:
    given = overrides.get(word)
    if given is None:
        return None
    try:
        value = float(given)
    except (TypeError, ValueError):
        raise GlobalDoorError(f"--physics {word}={given!r}: {allowed}") from None
    if isinstance(given, bool) or value != int(value) or not ok(int(value)):
        raise GlobalDoorError(f"--physics {word}={given!r}: {allowed}")
    return int(value)


#: The RunConfig word naming one coherent TEMPO configuration (woof.core.tempo_profile) and the GFS v17 one.
PROFILE_WORD = "tempo_profile"
GFS_V17_PROFILE = "gfs_v17"


def _gfs_v17_inner_step(step: float, scheme: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
    """TEMPO under ``tempo_profile = gfs_v17``: the GFS v17 driver's own rule (woof.core.tempo_profile), with
    ``tempo_inner_seconds`` as its dt_inner when given, else the model step (the GFS workflow's DT_INNER =
    DT_ATMOS with semi-Lagrangian sedimentation): one call a step.  The profile fixes the sedimentation (TEMPO's
    own semi-Lagrangian, factor 10), so the door passes nothing, and a sedimentation word is refused: THE
    BREAKAGE THIS PREVENTS is a run whose receipt names a decfl or sedi_semi the profile never reads."""
    import math

    for word in (SEDI_SEMI_WORD, DECFL_WORD):
        if overrides.get(word) is not None:
            raise GlobalDoorError(
                f"--physics {word}={overrides[word]!r}: tempo_profile={GFS_V17_PROFILE} runs TEMPO's sedimentation "
                "as GFS v17 does (TEMPO's own semi-Lagrangian rain and graupel, factor 10); leave the word out")
    given = overrides.get(INNER_STEP_WORD)
    inner = float(given) if given is not None else step
    if not (inner > 0.0) or not math.isfinite(inner):
        raise GlobalDoorError(f"--physics {INNER_STEP_WORD}={given!r}: TEMPO's dt_inner must be a positive number")
    calls = max(int(math.floor(step / inner + 0.5)), 1)
    call_seconds = max(step / calls, inner) if step / calls <= inner else step / calls
    return {"scheme": scheme, "inner_seconds": inner, "calls_per_step": calls, "call_seconds": call_seconds,
            "step_seconds": step,
            "source": ("--physics " + INNER_STEP_WORD) if given is not None else
                      "tempo_profile gfs_v17 (dt_inner = the model step)",
            "word": INNER_STEP_WORD, "sedimentation": "TEMPO semi-Lagrangian (GFS v17)", "decfl": 10,
            "pass_words": {}, "pass_to_engine": False}


def microphysics_inner_step(dt_seconds: float, selectors: Mapping[str, Any],
                            overrides: Mapping[str, Any] | None = None, *, route: str = "arwen",
                            table: Mapping[str, Any] | None = None,
                            engine: frozenset[str] | set[str] | None = None,
                            settings: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """How TEMPO takes a model step of ``dt_seconds`` on the WOOF-ArWen route, or None when the picked
    microphysics has no inner-step row (``microphysics_long_steps`` ``inner_step_seconds``).

    On an engine that names the row's ``semi_lagrangian.engine_identity`` (woof.core.tempo_substep), a step
    above ``semi_lagrangian.above_seconds`` (150 s) takes TEMPO's semi-Lagrangian sedimentation (the GFS
    ``sedi_semi``, Juang and Hong 2010) and ``max(nint(dt / inner), 1)`` calls, ``inner`` the table's
    ``semi_lagrangian.inner_step_seconds`` (300 s, the GFS ``dt_inner``): one call up to 449 s.  The door
    hands the engine ``tempo_sedi_semi=1``, ``tempo_decfl`` and ``tempo_inner_seconds`` (the words the caller
    did not give) in ``pass_words``.  ``--physics tempo_sedi_semi=0`` keeps the explicit sedimentation, whose
    long step is ``ceil(dt / 150)`` calls (the inner-step workaround of 1 Dec 2026, a fallback by hand); an
    older engine without the identity gets that fallback.  A step at or under 150 s with no word passes
    nothing: the one explicit call.

    A suite's default step is the mesh's own.  To 0.7.15 TEMPO over an ArWen-route suite was held to 150 s
    whatever the engine, from before this scheme: 2.4 times the steps gfs_v17 takes at 60 km, 4.8 times at 120 km."""
    import math

    scheme = str(selectors.get("config_microp_scheme", "") or "")
    table = load_table() if table is None else table
    row = (table.get("microphysics_long_steps") or {}).get(scheme)
    if not isinstance(row, Mapping) or route not in (row.get("routes") or ()) or "inner_step_seconds" not in row:
        return None
    overrides = overrides or {}
    profile = (overrides.get(PROFILE_WORD) if overrides.get(PROFILE_WORD) is not None
               else (settings or {}).get(PROFILE_WORD))
    if profile == GFS_V17_PROFILE:
        return _gfs_v17_inner_step(float(dt_seconds), scheme, overrides)
    given = overrides.get(INNER_STEP_WORD)
    if given is not None:
        try:
            given_inner = float(given)
        except (TypeError, ValueError):
            raise GlobalDoorError(f"--physics {INNER_STEP_WORD}={given!r} is not a number of seconds") from None
        if not (given_inner > 0.0) or not math.isfinite(given_inner):
            raise GlobalDoorError(
                f"--physics {INNER_STEP_WORD}={given!r}: TEMPO's inner step must be a positive number of seconds")
    given_semi = _whole_word(overrides, SEDI_SEMI_WORD, "TEMPO's semi-Lagrangian sedimentation is 1 (on) or 0 (off)",
                             lambda v: v in (0, 1))
    given_decfl = _whole_word(overrides, DECFL_WORD, "the semi-Lagrangian sub-step Courant limit is a whole number, "
                              "1 or more (TEMPO's and GFS's is 10)", lambda v: v >= 1)
    semi_row = row.get("semi_lagrangian") if isinstance(row.get("semi_lagrangian"), Mapping) else None
    step = float(dt_seconds)
    able = False
    if semi_row is not None:
        engine = engine_identities() if engine is None else engine
        able = str(semi_row["engine_identity"]) in set(engine)
    if (given_semi == 1 or given_decfl is not None) and not able:
        raise GlobalDoorError(
            f"--physics {SEDI_SEMI_WORD}/{DECFL_WORD}: this engine lacks TEMPO's semi-Lagrangian sedimentation on "
            f"the column route ({semi_row['engine_identity'] if semi_row else 'no table row'}); leave the words out "
            "to take the explicit sedimentation's inner step")
    semi = able and (given_semi == 1 or (given_semi is None and step > float(semi_row["above_seconds"])))
    words: dict[str, Any] = {}
    if semi:
        inner = given_inner if given is not None else float(semi_row["inner_step_seconds"])
        calls = max(int(math.floor(step / inner + 0.5)), 1)
        decfl = given_decfl if given_decfl is not None else int(semi_row["decfl"])
        if given_semi is None:
            words[SEDI_SEMI_WORD] = 1
        if given_decfl is None:
            words[DECFL_WORD] = decfl
        if given is None:
            words[INNER_STEP_WORD] = inner
        sedimentation = "semi-Lagrangian"
    else:
        inner = given_inner if given is not None else float(row["inner_step_seconds"])
        calls = 1 if step <= inner else int(math.ceil(step / inner - 1.0e-9))
        decfl = None
        if given is None and calls > 1:
            words[INNER_STEP_WORD] = inner
        sedimentation = "explicit"
    if given is not None or given_semi is not None or given_decfl is not None:
        source = "--physics " + ", ".join(w for w, v in ((INNER_STEP_WORD, given), (SEDI_SEMI_WORD, given_semi),
                                                          (DECFL_WORD, given_decfl)) if v is not None)
    else:
        source = "data/global-runs.v1.json microphysics_long_steps"
    return {"scheme": scheme, "inner_seconds": inner, "calls_per_step": calls, "call_seconds": step / calls,
            "step_seconds": step, "source": source, "word": INNER_STEP_WORD, "sedimentation": sedimentation,
            "decfl": decfl, "pass_words": words, "pass_to_engine": bool(words)}


def cache_root(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).expanduser().absolute()
    env = os.environ.get(CACHE_ENV)
    if env:
        return Path(env).expanduser().absolute()
    from .assets import user_cache_home
    return user_cache_home() / "global"


def runtime_mesh_name(mesh_id: str) -> str:
    """The runtime row name the door registers the pair under.  A runtime row
    may never shadow a shipped registry row (``x1.40962`` is one, pinned to
    the NCAR-published static), so the native-static pair gets its own name."""

    return f"hex-{mesh_id}-native"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# the plan
# ---------------------------------------------------------------------------
def _cycle(text: str) -> _dt.datetime:
    try:
        return _dt.datetime.strptime(text, "%Y-%m-%dT%H")
    except ValueError as error:
        raise GlobalDoorError(
            f"--cycle {text!r} must be YYYY-MM-DDTHH; it is the init's valid time") from error


def _visible_cards() -> list[int]:
    """Total memory of each visible card in bytes, read without CUDA (nvidia-smi),
    honouring CUDA_VISIBLE_DEVICES; [] when it cannot be read."""

    return _query_cards("memory.total")


def _visible_card_free() -> list[int]:
    """Free memory of each visible card in bytes (what the forecast door's admission compares with), read as
    :func:`_visible_cards` reads the total; [] when it cannot be read."""

    return _query_cards("memory.free")


def _query_cards(field: str) -> list[int]:
    """``field`` (MiB) of each visible card in bytes, in the order ``--devices`` counts them (woof.hex.card_order)."""

    from .card_order import smi_cards, visible_cards

    def number(card):
        try:
            return int(float(card.values[0])) * 1024 * 1024
        except ValueError:
            return None

    cards = [card for card in smi_cards(field) if number(card) is not None]
    return [number(card) for card in visible_cards(cards)]


def one_card_visible(device: str) -> str:
    """The CUDA_VISIBLE_DEVICES token for ``--devices N`` (one card): ordinal N of the cards this process may
    use (CUDA_VISIBLE_DEVICES, else a card queue's grant), or N itself when neither names any.

    CUDA_VISIBLE_DEVICES goes first: a queue sets it beside its grant, to the same cards in the same order, and its
    words are CUDA's. The grant holds nvidia-smi's indices, which name another card where the cards are of more than
    one kind (woof.hex.card_order)."""

    from . import card_order, card_queue
    visible = card_order.mask() or card_order.cuda_words(card_queue.granted())
    if device.isdigit() and visible:
        if int(device) >= len(visible):
            raise GlobalDoorError(f"--devices {device} names card ordinal {device}, but this process may use "
                                  f"{len(visible)} card(s): {','.join(visible)}")
        return visible[int(device)]
    return device


def mpas_cards_needed(cells: int, levels: int, suite: str,
                      card_free_bytes: int | Sequence[int]) -> dict[str, Any]:
    """How many cards a member on the MPAS suite route needs, from the rank ledger the forecast door admits its
    ranks with (:func:`woof.hex.mpasphys.rank_ledger.cards_needed`): the fewest cards whose largest rank fits, every
    count's per-card price in MiB beside it."""

    from .mpasphys.rank_ledger import MIB, cards_needed

    answer = cards_needed(int(cells), int(levels), suite, card_free_bytes)
    return {"cards_needed": answer["cards"], "suite": suite, "levels": int(levels),
            "by_cards": [{"cards": row["cards"], "local_columns": row["local_cells"],
                          "owned_columns": row["owned_cells"],
                          "required_mib_per_card": round(row["required_bytes"] / MIB),
                          "comfortable_mib_per_card": round(row["comfortable_bytes"] / MIB),
                          "free_mib": round(row["free_bytes"] / MIB), "fits": row["fits"],
                          "priced_by": row["priced_by"]} for row in answer["by_cards"]],
            "basis": answer["basis"]}


def card_estimate(cells: int, devices: str | None, *, suite: str | None = None,
                  levels: int = 55, forecast_argv: Sequence[Any] = ()) -> dict[str, Any]:
    """The card count for this mesh on this host.

    ``suite``: a named MPAS suite (the MPAS suite route) is priced by the rank ledger at each visible card's free
    memory (:func:`mpas_cards_needed`) and takes the cards the measured splits pay for, more where only those hold it
    (woof.hex.card_choice.door_cards); ``devices`` in the answer is the ``--devices`` value the forecast gets. A forecast
    whose own words (``forecast_argv``) ask for a part that runs on one card stays on one.  Otherwise the forecast
    door's own card-count row (device_admission.select_card_count)."""

    def free_memory() -> list[int]:
        # Each visible card's free memory; where it cannot be read card by card, its total (an empty card).
        total = _visible_cards()
        free = _visible_card_free() if total else []
        return free if len(free) == len(total) else total

    if devices:
        named = len([d for d in devices.split(",") if d.strip()])
        out = {"selected_cards": named, "basis": "--devices names the cards"}
        free = free_memory() if suite is not None else []
        if free:
            out["mpas"] = mpas_cards_needed(cells, levels, suite, free)
            out["mpas"]["named_cards_hold_it"] = bool(out["mpas"]["cards_needed"]) and named >= out["mpas"]["cards_needed"]
        return out
    if suite is not None:
        free = free_memory()
        if not free:
            return {"selected_cards": None, "suite": suite,
                    "basis": "no card visible to nvidia-smi on this host; `woof hex global --stage plan` on the "
                             "host that runs it says how many cards this mesh needs"}
        need = mpas_cards_needed(cells, levels, suite, free)
        out = {"mpas": need, "card_free_mib": [round(m / 1048576) for m in free]}
        if not need["cards_needed"]:
            return {"selected_cards": None, **out,
                    "basis": f"the rank ledger: no count up to {len(free)} visible cards holds the largest rank"}
        from . import card_choice
        word = card_choice.one_card_word(forecast_argv)
        if word is not None:
            return {"selected_cards": 1, **out, "basis": f"{word} runs on one card unless --devices names more"}
        total = _visible_cards()
        choice = card_choice.door_cards(cells, levels, suite, regional=False,
                                        memory={card: (free[card], total[card]) for card in range(len(total))})
        count = choice["selected_cards"]
        return {"selected_cards": count, "devices": choice["devices"], "reason": choice["reason"], **out,
                "choice": choice,
                "basis": (f"{count} of {len(total)} cards ({choice['columns_per_card']:,} columns each): "
                          + ("the fewest that hold it" if choice["reason"] == "memory" else
                             "one process per card is not available here, so one card is faster"
                             if choice["reason"] == "one process per card is not available here" else
                             "past that a further card adds little (woof.hex.card_choice)"))}
    memory = _visible_cards()
    if not memory:
        return {"selected_cards": None,
                "basis": "no card visible to nvidia-smi on this host; the forecast door decides at bind"}
    try:
        from .device_admission import select_card_count
        policy = select_card_count(int(cells), min(memory), len(memory), levels=int(levels))
    except Exception as error:  # the door re-decides at bind; the plan says why it could not
        return {"selected_cards": None, "basis": f"card-count rows did not answer here: {error}"}
    policy["card_memory_mib"] = [round(m / 1048576) for m in memory]
    return policy


def lease_estimate(grid: Path, cells: int, count: int | None, levels: int, suite: str | None) -> dict[str, Any]:
    """What to declare to a box lease per card (``gpu-lease --vram-mib``), from the forecast door's own
    admission row (woof.hex.drivers.samehost_forecast_v841.lease_vram_mib), or why it cannot be priced here.

    ``suite``: a named MPAS suite: on two or more cards the rank ledger's comfortable size of the largest rank
    (the real partition once the mesh is built, estimated from the cell count before), on one the MPAS route's
    one-card curve."""

    if not count:
        return {"vram_mib_per_card": None, "basis": "the card count is decided at bind"}
    if not Path(grid).is_file() and not (suite is not None and int(count) > 1):
        return {"vram_mib_per_card": None, "basis": "the mesh is not built yet; the mesh stage builds it"}
    try:
        from .drivers.samehost_forecast_v841 import lease_vram_mib
        return lease_vram_mib(grid, int(count), cells=int(cells), levels=int(levels), suite=suite)
    except Exception as error:  # the forecast door re-decides at bind; the plan says why it could not
        return {"vram_mib_per_card": None, "basis": f"not priced here: {error}"}


def _visible_card_names() -> list[str]:
    """The names of the cards this process may use; of the machine's cards where it may use none."""

    from .card_order import smi_cards, visible_cards

    cards = smi_cards()
    return [card.name for card in visible_cards(cards) or cards if card.name]


_ANY_SUITE = object()


def named_forecast_suite(forecast_argv: Sequence[Any]) -> str | None:
    """The suite a forecast command names (the last --physics-suite, in either spelling), or None."""
    tokens = [str(a) for a in forecast_argv]
    named = None
    for i, token in enumerate(tokens):
        if token == "--physics-suite" and i + 1 < len(tokens):
            named = tokens[i + 1]
        elif token.startswith("--physics-suite="):
            named = token.split("=", 1)[1]
    return named


def plain_run_suite(table: Mapping[str, Any], row: Mapping[str, Any]) -> str:
    """What --list prints as a row's physics: the suite a plain run of the row from the default source (gfs) takes.
    A row on the mpas arm with no overrides and no radiation bound by its vertical declaration runs gfs_v17
    (global_default_suite); a row that declares another arm prints that arm's name."""
    physics = table["physics"].get(row["physics"], {})
    if physics.get("route") == "mpas" and not physics.get("overrides") and not _row_vertical_radiation(row):
        return "gfs_v17"
    return str(row["physics"])


def wall_estimate(table: Mapping[str, Any], mesh_id: str, cards: int | None, hours: float,
                  card_names: Sequence[str] | None = None, suite: Any = _ANY_SUITE) -> dict[str, Any] | None:
    """A measured rate for this mesh, card count, card AND physics suite, or None.  A rate
    measured on another part is not an estimate for this one (a 96 GB
    workstation card and a 16 GB consumer card differ by several times), and a rate
    measured on another suite is not one for this run (the plan passes the suite its
    forecast runs: a gfs_v17 run took the arwen_mpas_column row's 5.5 s/h)."""

    names = [name.lower() for name in (card_names if card_names is not None else _visible_card_names())]
    rows = [r for r in table.get("measured_seconds_per_forecast_hour", [])
            if r["mesh"] == mesh_id and (cards is None or r["cards"] == cards)
            and (suite is _ANY_SUITE or r.get("suite") == suite)
            and any(str(r.get("card_match", r["card"])).lower() in name for name in names)]
    if not rows:
        return None
    row = rows[0]
    return {"seconds": round(row["seconds"] * hours, 1), "per_forecast_hour": row["seconds"],
            "measured_on": f"{row['cards']} x {row['card']}", "basis": row["basis"]}


def _forecast_arg_timing(forecast_args: Sequence[str] | None) -> dict[str, float | None]:
    """Read explicit --dt and --radiation-seconds from --forecast-arg tokens (None when absent)."""
    out: dict[str, float | None] = {"dt": None, "radiation_seconds": None}
    tokens = [str(item) for item in (forecast_args or ())]
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        for flag, key in (("--dt", "dt"), ("--radiation-seconds", "radiation_seconds")):
            if tok == flag and i + 1 < len(tokens):
                try:
                    out[key] = float(tokens[i + 1])
                except ValueError:
                    pass
                i += 1
                break
            if tok.startswith(flag + "="):
                try:
                    out[key] = float(tok.split("=", 1)[1])
                except ValueError:
                    pass
                break
        i += 1
    return out


def coupled_ocean_window(forecast_args: Sequence[str] | None) -> float | None:
    """The coupling window of a run whose --forecast-arg tokens turn the coupled ocean on (``--ocean-mode
    coupled``; ``--coupled-ocean-seconds`` else 900 s), None for every other run."""
    tokens = [str(item) for item in (forecast_args or ())]
    mode, window = None, 900.0
    for i, tok in enumerate(tokens):
        for flag in ("--ocean-mode", "--coupled-ocean-seconds"):
            value = None
            if tok == flag and i + 1 < len(tokens):
                value = tokens[i + 1]
            elif tok.startswith(flag + "="):
                value = tok.split("=", 1)[1]
            if value is None:
                continue
            if flag == "--ocean-mode":
                mode = value
            else:
                try:
                    window = float(value)
                except ValueError:
                    pass
    if mode != "coupled" or not (window > 0.0):
        return None
    return window


def coupled_ocean_step(step: Mapping[str, Any], window_s: float, *, explicit_dt: float | None,
                       radiation_seconds: float) -> dict[str, Any]:
    """The plan's step with the coupled ocean on (woof.hex.ocean_coupled.coupled_step, which the forecast door runs
    on its own step): a step named with ``--forecast-arg=--dt`` that does not divide the coupling window is refused
    here, before the mesh, the init or the ocean is built; the row's default step moves to the largest step at or
    below it that divides the window and the radiation interval (450 s at 120 km), as the forecast door then does
    to the step it resolves, after its own caps, and says in its timestep line.

    THE BREAKAGE THIS PREVENTS (0.7.6 fold, 6 Dec 2026): ``global --row global-120km
    --forecast-arg=--ocean-mode=coupled`` planned the row's 720 s step, built the ocean, and stopped inside its first
    composite step on "the physics step 720 s does not divide the coupling window 900 s"."""
    from .ocean_coupled import coupled_step, step_refusal

    if explicit_dt is not None:
        refusal = step_refusal(float(explicit_dt), window_s, radiation_seconds, flag="--dt")
        if refusal is not None:
            raise GlobalDoorError(refusal + ". Nothing was built or downloaded.")
        return dict(step)
    moved = coupled_step({"dt_seconds": float(step["dt_seconds"]), "source": "mesh"}, window_s,
                         radiation_seconds=radiation_seconds, door=None)
    if "coupled_ocean_window" not in moved:
        return dict(step)
    return {**step, "dt_seconds": moved["dt_seconds"], "coupled_ocean_window": moved["coupled_ocean_window"]}


def forecast_door_step(flags: Sequence[str], *, nominal_dx_m: float, mesh_name: str | None = None,
                       table: Mapping[str, Any] | None = None,
                       engine: frozenset[str] | set[str] | None = None,
                       output_seconds: float | None = None) -> dict[str, Any] | None:
    """The fixed step the forecast door runs for these forecast flags on a mesh of ``nominal_dx_m``, or None when
    the flags do not resolve (the forecast door then refuses them in its own words).

    The forecast door's own chain (woof.hex.forecast_door.resolve_request), read from the same flags: the explicit
    ``--dt`` or the namelist's config_dt, else the mesh's step (a divisor of the hour, at most the radiation interval:
    ``--radiation-seconds``, the namelist's, the suite row's, else 1800 s); a default step under the YSU / Grell-Freitas arm cap
    (:func:`default_step_cap`, on the selectors of the resolved suite, or of the engine's column suite on the legacy
    road, where ``--convection gf`` takes the morrison arm's); then the run's own output times (``output_seconds``, mpas_defaults.fit_output).
    Full-step local time stepping moves the step onto its class clock with the
    history interval as one of its events, so the fixed step is the one a history interval must divide.

    THE BREAKAGE THIS PREVENTS (gfs_v17 open item 7, 30 Nov 2026, and the rest of it found 8 Dec 2026): the global
    door checked a history interval against the step it computed itself, which knew only the YSU arm cap and the
    radiation interval.  ``--forecast-arg=--physics-suite=tempo_edmf`` on the 60 km globe runs at 150 s, and the
    global door checked 360 s: ``--history-every-minutes 6`` was admitted, the init ran, and the forecast door then
    refused 360 s as "not a whole number of 150 s steps".  The same held for ``--convection gf`` on an MPAS row (300 s,
    not 360 s).  (TEMPO's 150 s cap is gone since; the YSU and Grell-Freitas caps are not.)"""
    import argparse as _argparse
    import contextlib
    import io

    from .forecast_door import (_CONVECTION_SPELLING, _command_line_overrides, add_forecast_arguments,
                                default_step_selectors, resolve_schedule)
    from .mpas_defaults import named_step_seconds, radiation_seconds_for, resolve_dt
    from .physics_default import is_arwen_default
    from .physics_suites import (_starting_point, engine_selector_aliases, generation_keys, load_table as load_suites,
                                 mpas_suite_names, suite_radiation_seconds)

    parser = _argparse.ArgumentParser(prog="woof hex forecast", add_help=False)
    add_forecast_arguments(parser)
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            arguments = parser.parse_args([str(flag) for flag in flags])
    except SystemExit:
        return None
    suite = getattr(arguments, "physics_suite", None)
    raw = list(getattr(arguments, "physics", None) or ())
    namelist = getattr(arguments, "physics_namelist", None)
    convection = getattr(arguments, "convection", "auto")
    radiation = getattr(arguments, "radiation_seconds", None)
    imported = None
    name = profile = None
    legacy = ((suite is None and not raw and namelist is None
               and convection in (None, "auto", *_CONVECTION_SPELLING))
              or is_arwen_default(suite, overrides=raw, namelist=namelist, convection=convection))
    try:
        if legacy:
            # The forecast door's legacy road (resolve_door_physics returns no physics): the engine's column suite
            # with --convection.
            selectors = default_step_selectors(None, arguments)
        else:
            overrides = _command_line_overrides(arguments)
            if namelist is not None:
                from .physics_namelist import read_physics_namelist

                generation = {k: v for k, v in overrides.items() if k in generation_keys()}
                imported = read_physics_namelist(namelist, mesh=mesh_name,
                                                 overrides={k: v for k, v in overrides.items() if k not in generation})
                suite, overrides = imported.suite, {**imported.overrides, **generation}
                if radiation is None and imported.radiation_seconds is not None:
                    radiation = imported.radiation_seconds
            name, _kind, selectors, _origins, _row = _starting_point(suite, mesh_name)
            keys = tuple(load_suites()["selector_keys"])
            aliases = engine_selector_aliases()
            for key, value in overrides.items():
                if key in keys or key in aliases:
                    text = str(value).strip()
                    if text != "suite":
                        selectors[key if key in keys else aliases[key]] = text
            if radiation is None:
                radiation = suite_radiation_seconds(name)
        if radiation is None:
            radiation = radiation_seconds_for(None if getattr(arguments, "physics_mode", None) == "exact" else nominal_dx_m,
                                              named_step_seconds(getattr(arguments, "dt", None)))
        radiation = float(radiation)
        schedule_dt = resolve_schedule(arguments, imported)["dt"]
        selection = resolve_dt(getattr(arguments, "dt", None) if schedule_dt is None else schedule_dt,
                               nominal_dx_m=float(nominal_dx_m), row_dt_seconds=None, radiation_seconds=radiation)
        if schedule_dt is not None:
            selection["source"] = "namelist"
        if selection.get("source") == "mesh":
            selection = default_step_cap(selection, selectors, radiation_seconds=radiation, engine=engine,
                                         table=table)
        if output_seconds is not None:
            from .mpas_defaults import fit_output
            selection = fit_output(selection, output_seconds)
    except (MpasPortError, OSError, ValueError, KeyError):
        return None
    return {**selection, "radiation_seconds": radiation, "suite": name,
            "selectors": {key: selectors.get(key) for key in ("config_pbl_scheme", "config_convection_scheme",
                                                               "config_microp_scheme") if key in selectors}}


def history_cadence(hours: float, explicit: int | None, row_default: int, steps_seconds: set[float],
                    row_id: str) -> dict[str, Any]:
    """The history cadence a run writes at, in minutes, and where it came from.

    THE BREAKAGE THIS PREVENTS (unified-image check, 2026-10-16): ``global --row global-60km --hours 1``
    handed the row's 180-minute default to the forecast door, which refused it (rc 2, "does not divide
    the 1.0 h run") only after the init had run, so no short run of a global row could go through.
    A cadence the caller did not set is fitted to the run: the row default when it divides the run,
    else the largest divisor of it that divides the run in whole steps, else the run length itself
    (one frame at the end).  A cadence the caller DID set is theirs: one that does not divide the run
    is refused here, before any stage runs, for the forecast door's reason."""

    run_seconds = float(hours) * 3600.0

    def fits(minutes: int) -> bool:
        seconds = minutes * 60.0
        return (minutes > 0 and abs(run_seconds / seconds - round(run_seconds / seconds)) < 1e-9
                and all(abs(seconds / dt - round(seconds / dt)) < 1e-9 for dt in steps_seconds))

    if explicit is not None:
        if not fits(int(explicit)):
            raise GlobalDoorError(
                f"--history-every-minutes {explicit} does not divide the {hours:g} h run of row {row_id} "
                f"in whole {' / '.join(f'{dt:g}' for dt in sorted(steps_seconds))} s steps; the last frame "
                "would fall inside the run rather than at its end, so the output would silently not cover "
                "the length asked for.  Leave it unset and the door picks a cadence that divides the run.")
        return {"minutes": int(explicit), "source": "--history-every-minutes", "row_default": row_default}
    if fits(row_default):
        return {"minutes": row_default, "source": "row default", "row_default": row_default}
    for minutes in range(row_default - 1, 0, -1):
        if row_default % minutes == 0 and fits(minutes):
            return {"minutes": minutes, "row_default": row_default,
                    "source": f"largest divisor of the row's {row_default} min that divides the {hours:g} h run"}
    run_minutes = run_seconds / 60.0
    if abs(run_minutes - round(run_minutes)) < 1e-9 and fits(int(round(run_minutes))):
        return {"minutes": int(round(run_minutes)), "row_default": row_default,
                "source": f"the run length (one frame at the end): no divisor of {row_default} min divides it"}
    # Not a whole number of steps at all: the forecast door refuses that by name.
    return {"minutes": row_default, "source": "row default", "row_default": row_default}


#: Bytes a history frame takes per cell and model level (None: every other suite), measured from the files of whole
#: runs on 21 Dec 2026: gfs_v17 41.4 to 42.9 and convection_permitting 76.7 to 80.0 on 60 km globes, the storm profile
#: 85.4 to 89.1, hrrrv5 74.0 to 92.5, ArWen's route 36.1 to 38.2 and TEMPO's RRFS suite 47.1 to 48.0.
FRAME_BYTES_PER_CELL_LEVEL = {"gfs_v17": 42.9, "hrrr-like-aerosol": 87.0, "hrrrv5": 88.0, "arwen_mpas_column": 38.0,
                              "rrfs_v2_tempo_candidate": 48.0, None: 78.0}


def history_disk_words(cells: int, levels: int, hours: float, minutes: float, suite: str | None, out: Path,
                       *, profile: str | None = None, members: int = 1) -> str:
    """The save interval, the frames and the disk they take, said before anything is built or downloaded.

    A globe saves every hour by default.  THE BREAKAGE THIS PREVENTS (0.7.14): the 15 and 10 km globes and every zoom
    globe saved every three hours to spare the disk and never said what an hour would take."""
    sizes = FRAME_BYTES_PER_CELL_LEVEL
    per_level = sizes.get(profile) if profile in sizes and profile else sizes.get(suite, sizes[None])
    frame = per_level * int(cells) * int(levels) / 1.0e9
    frames = int(round(float(hours) * 60.0 / float(minutes))) + 1
    folder = Path(out).absolute()
    while not folder.is_dir() and folder != folder.parent:
        folder = folder.parent
    free = shutil.disk_usage(folder).free / 1.0e9
    total = frame * frames * max(1, int(members))
    many = f" for each of {members} members" if members > 1 else ""
    words = (f"history: one frame every {minutes:g} min, {frames} frames of about {frame:.2g} GB{many}, "
             f"{total:,.0f} GB in all" if total >= 10 else
             f"history: one frame every {minutes:g} min, {frames} frames of about {frame:.2g} GB{many}, {total:.1f} GB in all")
    words += f"; {folder} has {free:,.0f} GB free"
    if total > free:
        words += ". THE DISK FILLS before the run ends: give --history-every-minutes more minutes, or another folder"
    return words


#: --forecast-arg flags with which a plain run keeps the mesh's own suite: gfs_v17 under local time stepping is
#: experimental (woof.hex.gfs_v17_lts), so it runs when a run names both.
_LOCAL_STEP_FLAGS = ("--local-timestep", "--fullstep-local-timestep")


def _row_vertical_radiation(row: Mapping[str, Any] | None) -> str | None:
    """The radiation pair a row's own vertical declaration binds at run time (its ``runtime`` block), or None."""
    if not row or not row.get("vertical_spec"):
        return None
    try:
        runtime = json.loads((DATA / str(row["vertical_spec"])).read_text(encoding="utf-8")).get("runtime") or {}
    except (OSError, ValueError):
        return None
    pair = [str(runtime[key]) for key in ("radiation_lw", "radiation_sw") if runtime.get(key)]
    return "/".join(pair) or None


#: The doors whose plain global run takes gfs_v17 by this rule (global_default_suite), and how each names a suite.
#: THE BREAKAGE THIS PREVENTS (woof hex 0.7.11 public-package chain, 18 Dec 2026): `mesh-plan --global-mesh --run
#: --source gfs` kept convection_permitting where `global` from the same GFS start runs gfs_v17, and its plan line
#: said neither that gfs_v17 was passed over nor how to ask for it.
#: And (0.7.13) `run-plan`, which prints what `global` will do, was not in this table, so it planned
#: convection_permitting at 600 s on the 120 km row where the run takes gfs_v17 at 720 s.
DEFAULT_SUITE_DOORS = {"global": "--physics-suite ", "run-plan": "--physics-suite ",
                       "mesh-plan": "--physics-suite ", "zoom": "--physics-suite "}


def generated_source(source: str) -> bool:
    """Whether ``source`` is a generated (earth2-*) row: its init is a model's forecast (``generation``)."""
    from .gfs_v17_builder import canonical_source, table_rows

    table = table_rows()
    return bool((table.get(canonical_source(str(source), table)) or {}).get("generation"))


def global_default_suite(args: argparse.Namespace, physics: Mapping[str, Any], mesh: Mapping[str, Any],
                         row: Mapping[str, Any] | None = None, *, source: str | None = None,
                         earlier: Sequence[str] = ()) -> str | None:
    """Pick gfs_v17 for a plain global run of 10 km and coarser from every source whose gfs_v17 start exists; say which
    suite and why.

    A globe with cells under 10 km runs the storm physics (physics_default), from every source.  THE BREAKAGE THIS
    PREVENTS (0.7.5 to 0.7.14): a plain 60 -> 3 km storm zoom from GFS ran GFS v17, a coarse global model's physics.

    A plain run names no physics set: no suite, profile, namelist or mode in --forecast-arg, no --physics-row, and a row
    whose physics names no overrides.  A single option (--physics KEY=VALUE, --convection) stays laid over the set picked
    here; one gfs_v17 does not take is laid over the mesh's own default, and the line says so.  It runs gfs_v17
    (added to --forecast-arg as --physics-suite=gfs_v17, so it takes exactly the path of a run that names it) when the source has a gfs_v17 start: gfs and gfs-rrfs hand the
    engine the GFS analysis itself, every other source goes through the shared builder from its row
    (woof.hex.gfs_v17_builder.row_for, the ``gfs_v17_start`` column of init-sources.v1.json).  A source with no row
    (regional sources), a generated earth2-* source (its start runs when named: experimental), or a run with local
    time stepping, keeps the mesh's default suite.  Either way the first line says which suite and why.  Returns the
    suite added, or None.

    The same rule and words on both doors (DEFAULT_SUITE_DOORS): ``global`` and ``mesh-plan --global-mesh``, which
    passes the start it will run from as ``source`` (None for the named --source, "" when none is known yet) and the
    flags of its earlier default (physics_default.ensure: the suite and its profile) as ``earlier``, so the line names
    exactly what to pass for it.
    """

    from .gfs_v17_builder import SourceRowMissing, row_for
    from .physics_default import default_suite, names_physics

    door = str(getattr(args, "command", "global") or "global")
    if door not in DEFAULT_SUITE_DOORS or (door in ("mesh-plan", "zoom") and not getattr(args, "global_mesh", False)):
        # the s2s door plans through this door with its own arguments; its suite is unchanged
        return None
    if (forecast_arg_physics(args.forecast_arg) or names_physics(args.forecast_arg)
            or getattr(args, "physics_row", None) is not None or physics.get("overrides")):
        return None
    mesh_suite = default_suite(float(mesh["nominal_dx_m"])) if physics.get("route") == "mpas" else "arwen_mpas_column"
    others = [str(flag) for flag in earlier if not str(flag).startswith("--physics-suite")]
    mesh_suite = next((str(flag).split("=", 1)[1] for flag in earlier if str(flag).startswith("--physics-suite=")),
                      mesh_suite)
    profile = next((str(flag).split("=", 1)[1] for flag in others if str(flag).startswith("--physics-profile=")), None)
    label = mesh_suite + (f" + {profile}" if profile else "")
    asked = DEFAULT_SUITE_DOORS[door] + mesh_suite + "".join(" " + flag.replace("=", " ", 1) for flag in others
                                                             if not flag.startswith("--physics-mode="))
    source = str(getattr(args, "source", "gfs") or "gfs") if source is None else str(source)
    flags = [str(a).split("=", 1)[0] for a in (args.forecast_arg or ())]
    refused = next((f for f in _LOCAL_STEP_FLAGS if f in flags), None)
    bound_radiation = _row_vertical_radiation(row)
    why = None
    if physics.get("route") != "mpas":
        # A row that declares its own arm (global-120km-high-top: physics=arwen) runs that arm's suite.
        why = f"the row declares the {physics.get('route')} arm, so it runs that arm's suite"
    elif bound_radiation:
        why = (f"the row's vertical declaration binds radiation {bound_radiation} at run time, which gfs_v17 does not "
               "take")
    elif float(mesh["nominal_dx_m"]) < COARSE_FROM_M:
        why = (f"cells down to {float(mesh['nominal_dx_m']) / 1000.0:g} km make their own storms, and gfs_v17 is a coarse "
               "global model's physics")
    elif (option := _gfs_v17_option_refusal(args.forecast_arg)) is not None:
        why = option
    elif refused:
        why = f"{refused}: gfs_v17 with local time stepping is experimental, so it runs when it is named too"
    elif any(str(flag).split("=", 1)[0] == "--source-table" for flag in flags):
        why = "--source-table: this suite carries the released tracer, and gfs_v17 does not yet"
    elif not source:
        why = ("no --source is named; gfs_v17 is the default of a run from a source with a gfs_v17 start "
               "(--source gfs among them)")
    else:
        try:
            row = row_for(source)
        except SourceRowMissing as missing:
            why = f"gfs_v17 is the default only from a source with a gfs_v17 start, and {missing}"
        else:
            if generated_source(source):
                # Opt-in: the generated rows' gfs_v17 start is new in 0.7.13 (woof.hex.gfs_v17_rows.earth2), so a plain
                # run from them is unchanged; naming the suite runs it.
                why = (f"{source} is a generated (earth2) source, whose gfs_v17 start is experimental: it runs when "
                       "named (--physics-suite gfs_v17)")
    if why is None:
        args.forecast_arg = [*(args.forecast_arg or ()), "--physics-suite=gfs_v17"]
        from .turbo_controls import apply_gfs_v17_fast_default
        apply_gfs_v17_fast_default("gfs_v17")
        start = ("the GFS analysis itself" if row.passthrough else
                 "the source's own surface and soil through the shared gfs_v17 start builder (its first lines name every substitute)")
        words = (f"woof hex {door}: physics gfs_v17 (GFS v17), the default for a global run from --source {source} "
                 f"({start}). {_gfs_v17_precision_words()} {asked} runs the mesh's earlier default instead.")
        args.default_suite_words = {"suite": "gfs_v17", "earlier": label, "earlier_words": asked, "line": words}
        print(words, file=sys.stderr, flush=True)
        return "gfs_v17"
    kept = ("the default for a mesh of this spacing" if physics.get("route") == "mpas" else "the row's suite")
    words = f"woof hex {door}: physics {label}, {kept}; {why}."
    args.default_suite_words = {"suite": mesh_suite, "earlier": None, "line": words}
    print(words, file=sys.stderr, flush=True)
    return None


#: gfs_v17 is the default from this finest spacing up; under it the storm physics is (physics-default.v1.json).
COARSE_FROM_M = 10_000.0


def _gfs_v17_option_refusal(forecast_args: Sequence[str] | None) -> str | None:
    """Why a single option the run names cannot be laid over gfs_v17, or None (no option, or gfs_v17 takes them all)."""
    from .physics_default import _unwrap, _values, physics_overrides
    from .physics_suites import parse_override, resolve_physics

    items = _unwrap(forecast_args or ())
    picks = physics_overrides(items)
    picks += [f"config_convection_scheme={word}" for word in _values(items, "--convection")
              if word.strip().lower() not in ("", "auto")]
    if not picks:
        return None
    try:
        resolve_physics("gfs_v17", dict(parse_override(item) for item in picks))
        return None
    except Exception as error:  # the suite's own refusal words
        reasons = [item.line() for item in getattr(error, "refusals", ())] or [str(error)]
        return "gfs_v17 does not take " + ", ".join(picks) + f" ({reasons[0]})"


def _gfs_v17_precision_words(environ: Mapping[str, str] | None = None) -> str:
    """What the first line says about the column physics' precision: the one THIS run uses.

    THE BREAKAGE THIS PREVENTS (a fresh install of 0.7.5): with GPUWM_FWD_SPEED=1 set the first line still read "runs
    in binary64 unless GPUWM_FWD_SPEED=1", so it never said which one the run was using; only the admission lines
    named gfs_v17:binary32. Since 0.7.6 binary32 is the gfs_v17 default (turbo_controls.apply_gfs_v17_fast_default)."""
    from .device_admission import _switch_on
    from .turbo_controls import GFS_V17_FAST_DEFAULT_MARK
    env = os.environ if environ is None else environ
    if _switch_on(env.get("GPUWM_FWD_SPEED")) and _switch_on(env.get(GFS_V17_FAST_DEFAULT_MARK)):
        return ("This run's column physics is binary32, the default (WOOF_HEX_FAST_DEFAULT=0, "
                "WOOF_HEX_GFS_V17_FAST_DEFAULT=0 or --numerics strict runs it in binary64).")
    if _switch_on(env.get("GPUWM_FWD_SPEED")):
        return ("This run's column physics is binary32 (GPUWM_FWD_SPEED=1: faster and with less card memory; values "
                "differ from binary64).")
    if _switch_on(env.get("WOOF_GFS_V17_FP32_POOL")):
        return "This run's GFS physics state is binary32 (WOOF_GFS_V17_FP32_POOL=1, experimental)."
    return ("This run's column physics is binary64 (WOOF_HEX_FAST_DEFAULT=0, WOOF_HEX_GFS_V17_FAST_DEFAULT=0, GPUWM_FWD_SPEED=0 or strict "
            "numerics; the gfs_v17 default is binary32).")


def plan(args: argparse.Namespace, table: Mapping[str, Any] | None = None) -> dict[str, Any]:
    table = table or load_table(args.table)
    cycle = _cycle(args.cycle)
    lead = int(getattr(args, "lead_hours", 0) or 0)
    if lead < 0:
        raise GlobalDoorError(f"--lead-hours {lead} is negative; it is the forecast hour of --cycle the run starts from")
    if getattr(args, "from_last_hour", False):
        # Extend a run: start from the source's LAST posted hour for this cycle (its table row's ladder).
        from .init_sources import load_table as _sources, resolve_source as _source
        from .source_horizon import SourceHorizonError, resolve_lead
        try:
            lead = resolve_lead(_source(_sources(), args.source, getattr(args, "accept_licence", ())), cycle, lead,
                                True)
        except SourceHorizonError as error:
            raise GlobalDoorError(str(error)) from None
        args.lead_hours = lead
    if lead and (getattr(args, "members", None) or getattr(args, "lagged", None) is not None):
        # The ensemble door binds every member's own lead to the common valid time from --lagged
        # (global_ensemble.member_bindings); a start lead on top would have to shift each binding, which it does not.
        raise GlobalDoorError("--lead-hours starts one forecast from a later hour of --cycle; an ensemble's members "
                              "take their leads from --lagged, so pass one of them")
    cycle = cycle + _dt.timedelta(hours=lead)
    issued_label = f"{args.cycle} f{lead:03d}" if lead else args.cycle
    row, mesh, physics = resolve_row(table, args.row, args.physics_row)
    global_default_suite(args, physics, mesh, row)
    hours = float(args.hours if args.hours is not None else row.get("hours", 24))
    if not 0.0 < hours < float("inf"):
        raise GlobalDoorError(f"--hours {hours:g} is not a forecast length: pass a number of hours above 0. Nothing was "
                              "built or downloaded.")
    named = forecast_arg_physics(args.forecast_arg)
    suite_arm = forecast_physics_arm(table, named, args.physics_row)
    # The hex default (2026-10-25): a row on the "mpas" arm with no suite named runs MPAS-A's own
    # suite for its mesh (woof.hex.physics_default), passed to the forecast door below as --physics-suite.  An
    # "arwen" arm with no overrides passes --physics-suite arwen_mpas_column (the ArWen route as it always ran).
    route_suite = None
    default_flags: list[str] = []
    from .physics_default import ensure, names_physics
    if suite_arm is None and physics.get("route") == "mpas" and names_physics(args.forecast_arg):
        # --forecast-arg names a choice only ArWen physics runs (a scheme MPAS's does not have, a backend row) with no
        # suite: the forecast door runs it on the ArWen suite, so the plan says so and takes that arm's step.
        row["physics"], physics = "arwen", dict(table["physics"]["arwen"])
    if suite_arm is None and physics.get("route") == "mpas":
        from .physics_default import default_suite, record as default_record

        route_suite = default_suite(float(mesh["nominal_dx_m"]))
        # The rest of the default set (its mode and profile, under 10 km), which the forecast and the start both take.
        default_flags = [flag for flag in ensure(args.forecast_arg, float(mesh["nominal_dx_m"]))[len(args.forecast_arg or ()):]
                         if not flag.startswith("--physics-suite=")]
        suite_arm = forecast_physics_arm(table, {"suite": route_suite}, None)
        suite_arm[1]["about"] = (f"MPAS-A's own {route_suite} suite on the MPAS route, the hex default for this mesh "
                                 "(data/profiles/physics-default.v1.json): " + suite_arm[1]["about"].split(": ", 1)[-1])
        suite_arm[1]["default"] = default_record(float(mesh["nominal_dx_m"]))
    elif (suite_arm is None and physics.get("route") == "arwen" and not physics.get("overrides")
          and not names_physics(args.forecast_arg)):
        from .physics_default import arwen_suite

        route_suite = arwen_suite()
    timing = _forecast_arg_timing(args.forecast_arg)
    from .mpas_defaults import default_dt_seconds as _default_dt_seconds, named_step_seconds, radiation_seconds_for
    if timing["radiation_seconds"] is None and named.get("suite"):
        # The forecast door takes a suite row's own interval when none is named (physics_suites.suite_radiation_seconds).
        from .physics_suites import suite_radiation_seconds
        timing = {**timing, "radiation_seconds": suite_radiation_seconds(named["suite"])}
    rad_seconds = (float(timing["radiation_seconds"]) if timing["radiation_seconds"] is not None else
                   radiation_seconds_for(None if named.get("mode") == "exact" else float(mesh["nominal_dx_m"]),
                                         named_step_seconds(timing["dt"])))
    if suite_arm is None:
        step = row_step(mesh, physics, engine=engine_identities())
        if timing["radiation_seconds"] is not None and not step.get("capped"):
            rad_dt = float(_default_dt_seconds(float(mesh["nominal_dx_m"]), radiation_seconds=rad_seconds)["dt_seconds"])
            step = {**step, "dt_seconds": rad_dt, "mesh_dt_seconds": rad_dt}
    else:
        # A named suite takes the step the forecast door gives that suite's selectors, at this run's radiation
        # interval.
        row["physics"], physics = suite_arm
        mesh_dt = float(_default_dt_seconds(float(mesh["nominal_dx_m"]), radiation_seconds=rad_seconds)["dt_seconds"])
        step = default_step_cap({"dt_seconds": mesh_dt, "source": "mesh"}, physics["selectors"],
                                radiation_seconds=rad_seconds, table=table)
        step = {**step, "capped": step.get("source") == "physics cap", "mesh_dt_seconds": mesh_dt,
                "passed_as_dt": False,
                "note": "the forecast door applies this step to the named suite itself; the global door passes no --dt"}
    from .mpasphys.forecast_v842 import forecast_args_slot_refusal
    door_flags = [str(item) for item in (args.forecast_arg or ())]
    if route_suite is not None and not named.get("suite"):
        door_flags += ["--physics-suite", route_suite]
    if getattr(args, "wind_farms", None) is not None:
        door_flags += ["--wind-farms", str(args.wind_farms)]
        if getattr(args, "devices", None):      # turbines run on one card: refused here, before any download
            door_flags += ["--devices", str(args.devices)]
    if getattr(args, "chemistry_config", None) is not None:
        door_flags += ["--chemistry-config", str(args.chemistry_config)]
        if getattr(args, "devices", None):      # chemistry runs on one card: refused here, before any download
            door_flags += ["--devices", str(args.devices)]
    slot_refusal = forecast_args_slot_refusal(door_flags, nominal_dx_m=float(mesh["nominal_dx_m"]))
    if slot_refusal is not None:
        # The forecast door's own refusal, read before the mesh, the static and any download.
        raise GlobalDoorError(slot_refusal + " Nothing was built or downloaded.")
    physics["mode"] = named.get("mode") or "correct"
    physics["mode_source"] = ("--physics-mode" if named.get("mode")
                              else "the forecast door default (correct)")
    coupled_window = coupled_ocean_window(args.forecast_arg)
    # The step divides the history interval the caller named and the run's length, as the forecast door's does.
    from .mpas_defaults import fit_output, output_interval_seconds
    output_seconds = output_interval_seconds(args.history_every_minutes, None, hours)
    if timing["dt"] is None:
        step = {**step, **{key: value for key, value in
                           fit_output({"dt_seconds": step["dt_seconds"]}, output_seconds).items()}}
    if coupled_window is not None:
        step = coupled_ocean_step(step, coupled_window, explicit_dt=timing["dt"], radiation_seconds=rad_seconds)
        moved = step.get("coupled_ocean_window")
        if moved is not None and step.get("capped") and suite_arm is None:
            # This door hands the step to the forecast door as --dt, so the line is this door's; otherwise the
            # forecast door moves its own default step and prints the same line.
            print(f"woof hex global: timestep {moved['step_seconds']:g} s, under the {moved['default_step_seconds']:g}"
                  f" s default step: the coupled ocean exchanges every {coupled_window:g} s and the physics step "
                  f"must divide that window (and the {rad_seconds:g} s radiation interval); --dt "
                  f"SECONDS that divides {coupled_window:g} s runs a step of your choosing", file=sys.stderr,
                  flush=True)
    # The history interval is checked against the step the forecast door will run, read from the flags this door
    # hands it (forecast_door_step): its microphysics and Grell-Freitas caps included, which this door's own step
    # did not know (gfs_v17 open item 7 and the TEMPO suites, 8 Dec 2026).
    step_flags: list[str] = []
    for key, value in physics["overrides"].items():
        step_flags += ["--physics", f"{key}={value}"]
    if route_suite is not None:
        step_flags += ["--physics-suite", route_suite]
    if step["capped"] and suite_arm is None:
        step_flags += ["--dt", f"{step['dt_seconds']:g}"]
    step_flags += [str(item) for item in (args.forecast_arg or ())]
    door_step = forecast_door_step(step_flags, nominal_dx_m=float(mesh["nominal_dx_m"]),
                                   mesh_name=runtime_mesh_name(row["mesh"]), table=table,
                                   output_seconds=output_seconds)
    if door_step is not None and coupled_window is not None and timing["dt"] is None:
        # The forecast door moves its own default step onto the coupling window (ocean_coupled.coupled_step),
        # after its caps; the history interval must divide the step it then runs.
        from .ocean_coupled import coupled_step
        moved_door = coupled_step({"dt_seconds": float(door_step["dt_seconds"]), "source": "mesh"},
                                  coupled_window, radiation_seconds=float(door_step.get("radiation_seconds")
                                                                          or rad_seconds), door=None)
        door_step = {**door_step, "dt_seconds": float(moved_door["dt_seconds"])}
    passed_dt = float(step["dt_seconds"])
    if door_step is not None and float(door_step["dt_seconds"]) != float(step["dt_seconds"]):
        step = {**step, "dt_seconds": float(door_step["dt_seconds"]), "global_door_dt_seconds": passed_dt,
                "forecast_door": {key: door_step.get(key) for key in
                                  ("source", "arm", "cap_seconds", "rule", "suite", "radiation_seconds")
                                  if door_step.get(key) is not None}}
    cadence_dt = (float(door_step["dt_seconds"]) if door_step is not None
                  else float(timing["dt"]) if timing["dt"] is not None else float(step["dt_seconds"]))
    cadence = history_cadence(hours, args.history_every_minutes, int(row.get("history_every_minutes", 60)),
                              {cadence_dt}, row["id"])
    every = cadence["minutes"]
    work = Path(args.work_dir).expanduser().absolute()
    cache = cache_root(args.cache_dir)
    mesh_dir = cache / "meshes" / row["mesh"]
    grid = mesh_dir / mesh["grid_member"]
    static = mesh_dir / f"{row['mesh']}.native.static.nc"
    rows_file = mesh_dir / "mesh-rows.json"
    from .vertical_spec import (VerticalSpec, missing_spec_words, reflecting_lid_note, resolve_spec_path,
                                unsponged_high_lid_note)
    explicit_vertical = getattr(args, "vertical_spec", None)
    vertical = (resolve_spec_path(explicit_vertical) if explicit_vertical else
                (DATA / row.get("vertical_spec", table["vertical_spec"])).resolve())
    if explicit_vertical and not vertical.is_file():
        raise GlobalDoorError(missing_spec_words(explicit_vertical))
    spec = VerticalSpec.from_file(vertical)
    note = unsponged_high_lid_note(spec) or reflecting_lid_note(spec)
    if note:
        print("woof hex global: " + note, file=sys.stderr, flush=True)
    selected_vertical = bool(explicit_vertical or row.get("vertical_spec"))
    mesh_name = runtime_mesh_name(row["mesh"])
    if selected_vertical:
        mesh_name += "-v" + spec.sha256()[:12]
        rows_file = work / "mesh-rows.json"
    source = args.source
    from .init_sources import load_table as load_sources, resolve_source
    accepted = getattr(args, "accept_licence", ())
    source_row = resolve_source(load_sources(), source, accepted)
    from .init_sources import admit_column_top, admit_cycle, require_engine_for, ruc_soil_row
    from .physics_default import start_physics

    start_row = ruc_soil_row(load_sources(), source_row, **start_physics(args.forecast_arg))
    if start_row is not source_row:
        source, source_row = start_row["id"], start_row

    require_engine_for(source_row)
    # Refused before the mesh, the static and any download: a cycle the publisher never posted or posted
    # without what the init needs (the row's cycles block).
    admit_cycle(source_row, _cycle(args.cycle))
    admit_column_top(source_row, _cycle(args.cycle), forecast_arg_physics(args.forecast_arg).get("suite"))
    from .source_horizon import beyond_source, label as horizon_label
    # The hours past the source's last forecast hour are a free run of our own model (a globe needs no boundaries).
    extension = beyond_source(source_row, _cycle(args.cycle), lead, hours)
    if extension and not getattr(args, "brand", None):
        # Every sounding of a run past its source says so, top right (the host's own --brand wins).
        from .source_horizon import brand as horizon_brand
        args.brand = horizon_brand(f"{source} {issued_label}", extension)
    issued_label = horizon_label(issued_label, extension)
    if lead:
        from .init_sources import Cycle, template_context

        # Refused at the plan, before any download: a lead off the row's cadence or past its horizon.
        template_context(Cycle.parse(args.cycle), source_row, getattr(args, "member", None), lead)
    init_dir = work / "init"
    if selected_vertical:
        init_dir /= spec.sha256()[:12]
    producer = producer_init_flags(args.forecast_arg, getattr(args, "geog", None))
    if producer:
        # Its own folder: the row's own start in init/ is another state, and the cached-init check matches by path.
        init_dir /= producer[1]
    init = init_dir / "init.nc"
    forecast = work / "forecast"
    start = cycle.strftime("%Y-%m-%d_%H:00:00")
    common = ["--grid", str(grid), "--static", str(static)]
    init_argv = ["init-source", "--source", source, "--cycle", args.cycle, "--out-dir", str(init_dir),
                 *common, "--vertical-spec", str(vertical)]
    if lead:
        init_argv += ["--lead-hours", str(lead)]
    for licence in accepted:
        init_argv += ["--accept-licence", licence]
    for staged in args.staged or []:
        init_argv += ["--staged", str(staged)]
    if getattr(args, "earth2_input", None) is not None:
        init_argv += ["--earth2-input", str(Path(args.earth2_input).expanduser().absolute())]
    if getattr(args, "member", None) is not None:
        if getattr(args, "members", None) or getattr(args, "lagged", None) is not None:
            raise GlobalDoorError("--member runs one member and --members an ensemble; pass one of them")
        init_argv += ["--member", str(args.member)]
    init_argv += producer
    from .physics_default import init_flags
    init_argv += init_flags(default_flags)
    init_argv += start_suite_flags(door_flags)  # an ensemble's members copy this command
    forecast_argv = ["forecast", "--mesh", mesh_name, *common, "--init", str(init),
                     "--start-time", start,
                     "--init-source", f"{source} {issued_label}"
                     + (f" member {args.member}" if getattr(args, "member", None) is not None else "")
                     + f"; global row {row['id']}",
                     "--hours", f"{hours:g}", "--history-every-minutes", str(every),
                     "--out", str(forecast), "--scratch", str(work / "scratch"),
                     "--case-label", f"{row['id']}-{cycle.strftime('%Y%m%d%H')}", "--no-products"]
    from woof.output_formats import argument_values
    forecast_argv += argument_values(args)
    from .wave_options import argument_values as wave_arguments
    forecast_argv += wave_arguments(args)
    # Resolve a config-only base before ensemble commands add their member paths.
    from woof.output_formats import options
    _, output_store = options(args)
    if output_store is not None and "--icechunk-store" not in forecast_argv:
        forecast_argv += ["--icechunk-store", str(output_store)]
    if getattr(args, "chemistry_config", None) is not None:
        forecast_argv += ["--chemistry-config", str(args.chemistry_config)]
    if getattr(args, "wind_farms", None) is not None:
        forecast_argv += ["--wind-farms", str(args.wind_farms)]
    for key, value in physics["overrides"].items():
        forecast_argv += ["--physics", f"{key}={value}"]
    if route_suite is not None:
        forecast_argv += ["--physics-suite", route_suite, *default_flags]
    forecast_argv += spec.forecast_arguments()
    if step["capped"] and suite_arm is None:
        # Only a binding cap is passed: an uncapped row keeps the forecast door's own default.
        # A --forecast-arg=--dt=... given by the caller comes later and wins.
        forecast_argv += ["--dt", f"{passed_dt:g}"]
    named_devices = [d.strip() for d in (args.devices or "").split(",") if d.strip()]
    if len(named_devices) > 1:
        forecast_argv += ["--samehost-devices", ",".join(named_devices)]
    # One named card is a plain one-card forecast on that card (forecast_device below), not a rank list: THE
    # BREAKAGE THIS PREVENTS (2026-11-25, 24 km on one 96 GB card): `--devices 0` became `--samehost-devices 0`
    # and every MPAS-suite run stopped after admission with "same-host MPAS physics needs at least two rank devices".
    if getattr(args, "memory_margin", None) is not None:
        forecast_argv += ["--memory-margin", f"{float(args.memory_margin):g}"]
    if getattr(args, "stochastic", None) is not None:
        forecast_argv += ["--stochastic", args.stochastic]
    for extra in args.forecast_arg or []:
        forecast_argv.append(extra)
    from . import nudge_targets
    from .nudging import NudgeRefusal
    try:
        nudge = nudge_targets.plan(args.forecast_arg, row=source_row, cycle=_cycle(args.cycle), lead=lead, hours=hours,
                                   work=work, member=getattr(args, "member", None),
                                   earth2_input=getattr(args, "earth2_input", None),
                                   ensemble=bool(getattr(args, "members", None)) or getattr(args, "lagged", None) is not None)
    except NudgeRefusal as error:
        raise GlobalDoorError(str(error)) from None
    if nudge is not None:
        forecast_argv += ["--nudge-dir", nudge["dir"]]
    from .products_door import label_argv

    # One case for the first look and the full pass. THE BREAKAGE THIS PREVENTS (parity run group 4, 2026-10-24):
    # the products door names a case from the forecast receipt's mesh binding, which the MPAS-physics route does not
    # write, so its full pass filed into x1.40962-<cycle> while the first look filed into hex-x1.40962-native-<cycle>:
    # the full pass could not skip the hours drawn live and every such hour was drawn twice, into two trees.
    case = f"{mesh_name}-{str(args.cycle).replace('-', '').replace('T', '')}"
    products_argv = ["products", str(forecast), "--out", str(work / "products"), "--case", case, *label_argv(args)]
    export_argv = ["export", str(forecast), "--out", str(work / "export"), "--window", "global",
                   "--field-set", args.export_field_set, "--overwrite", *(["--grib2"] if getattr(args, "grib2", False) else [])]
    if getattr(args, "grib2", False):
        from .grib2_door import exporter
        exporter()   # a missing exporter is named in the plan, not after the forecast
    score_config = work / "observation-scorecard.config.json"
    score_argv = ["score", str(forecast), "--config", str(score_config)]
    from .physics_suites import mpas_suite_names
    # The MPAS suite route's cards and lease come from the rank ledger its forecast door admits ranks with.
    mpas_suite = physics.get("suite") if suite_arm is not None and physics.get("suite") in mpas_suite_names() else None
    cards = card_estimate(mesh["cells"], args.devices, suite=mpas_suite, levels=spec.n_vert_levels,
                          forecast_argv=forecast_argv)
    ensemble = bool(getattr(args, "members", None)) or getattr(args, "lagged", None) is not None
    if (getattr(args, "wind_farms", None) not in (None, "", "off") and not named_devices
            and len([d for d in str(cards.get("devices") or "").split(",") if d.strip()]) > 1):
        # The plan's own card count, which the flags above did not carry (woof.hex.wind_farm.plan_refusal).
        from .wind_farm import MULTI_CARD_REFUSAL
        raise GlobalDoorError(f"--wind-farms {args.wind_farms}: {MULTI_CARD_REFUSAL}; this globe needs "
                              f"{cards['devices'].count(',') + 1} cards. Nothing was built or downloaded.")
    if cards.get("devices") and not named_devices and not ensemble:
        # The MPAS suite route takes no cards by itself: the plan names them. An ensemble gives each member its own
        # cards (woof.hex.global_ensemble.cards_per_member).
        forecast_argv += ["--samehost-devices", cards["devices"]]
    if selected_vertical and not args.devices and mpas_suite is None:
        cards = {"selected_cards": None,
                 "basis": "this vertical grid has no card-fit measurement; forecast admission must measure it"}
    cards["lease"] = (lease_estimate(grid, mesh["cells"], cards.get("selected_cards"), spec.n_vert_levels,
                                     mpas_suite)
                      if suite_arm is None or mpas_suite is not None else
                      {"vram_mib_per_card": None, "basis": "a named non-MPAS suite prices its own device memory"})
    from .gfs_v17_sea_records import plan_sea
    result = {
        "schema": PLAN_SCHEMA,
        "row": row, "mesh": {"id": row["mesh"], **mesh}, "physics": {"row": row["physics"], **physics},
        "table": {"path": table["_path"], "sha256": table["_sha256"]},
        "cycle": args.cycle, "lead_hours": lead, "start_time": start, "hours": hours, "history_every_minutes": every,
        "beyond_source": extension,
        "history_cadence": cadence,
        "source": source,
        "vertical": {**spec.to_mapping(), "sha256": spec.sha256(), "mesh_name": mesh_name,
                     "explicit_binding": selected_vertical},
        "accepted_licences": list(accepted),
        "sea": plan_sea(choice=getattr(args, "sea", None), source=source, suite=named_forecast_suite(forecast_argv),
                        cycle=_cycle(args.cycle), lead_hours=lead, hours=hours, forecast_argv=forecast_argv,
                        work=work, environ=os.environ),
        "paths": {"work": str(work), "cache": str(cache), "grid": str(grid), "static": str(static),
                  "mesh_rows": str(rows_file), "vertical_spec": str(vertical), "init": str(init),
                  "forecast": str(forecast), "products": str(work / "products"),
                  "export": str(work / "export"), "score_config": str(score_config)},
        "static_argv": ["--grid", str(grid), "--out", str(static), *table["static"]["argv"],
                        *(["--native-subpixels"] if physics.get("mode") == "exact" else []),
                        *static_geog_argv(args.geog),
                        "--receipt", str(mesh_dir / "static-receipt.json")],
        "case": case,
        "forecast_device": named_devices[0] if len(named_devices) == 1 else None,
        "commands": {"init": init_argv, "forecast": forecast_argv, "products": products_argv,
                     "export": export_argv, "score": score_argv},
        # The scorer reads init and start from the forecast receipt when it can; a run stopped before
        # writing one (a killed or timed-out forecast still leaves its frames) would otherwise score nothing.
        "score_config": {**dict(table.get("score", {})), "init": str(init), "grid": str(grid),
                         "mesh": mesh_name, "start": start},
        "step": step,
        "cards": cards,
        "wall_estimate": (None if selected_vertical else
                          wall_estimate(table, row["mesh"], cards.get("selected_cards"), hours,
                                        suite=named_forecast_suite(forecast_argv))),
        "stages": list(STAGES),
        **({"nudge": nudge} if nudge is not None else {}),
    }
    if getattr(args, "members", None) or getattr(args, "lagged", None):
        from .global_ensemble import member_plan, parse_members
        from .init_sources import load_table as load_sources, resolve_source

        from .lagged_members import parse_lags
        ensemble_source = bool(resolve_source(load_sources(None), source).get("members"))
        if ensemble_source and not args.members:
            raise GlobalDoorError("an ensemble source needs --members with --lagged")
        result["members"] = member_plan(result, parse_members(args.members or "0"),
                                         parse_lags(args.lagged) if args.lagged is not None else None)
        from .stochastic import ensemble_seed, member_number, member_options
        from .stochastic import object_options
        try:
            options = object_options(getattr(args, 'stochastic', None))
        except ValueError as error:
            raise GlobalDoorError(str(error)) from None
        if 'member' in options:
            raise GlobalDoorError('ensemble stochastic member identity comes from the source roster')
        own_seed = options.pop('seed', None)
        for member in result['members']:
            identity = member['member'] if member['member'] is not None and not member['provenance']['lag_hours'] else member_number(member['run_id'])
            seed = ensemble_seed(own_seed, getattr(args, 'stochastic_seed', None), start_time=member['provenance']['valid_time'])
            member['stochastic'] = member_options(identity, seed=seed,
                source_members=len({item['member'] for item in result['members']}), ensemble_size=len(result['members']), **options)
        from .global_ensemble import validate_member_bindings
        validate_member_bindings(result['members'], GlobalDoorError)
    return result


# ---------------------------------------------------------------------------
# the stages
# ---------------------------------------------------------------------------
# A slow or flaky link drops the connection part way; Python's http.client then returns an empty block on a
# short body instead of raising, so the byte count is the only witness of a cut.  A cut resumes the kept
# ``.part`` file with a Range request; this many attempts in a row that add no bytes end the fetch.
_FETCH_STALLS = 6


def _download(url: str, target: Path, status, expected_bytes: int | None) -> None:
    partial = target.with_name(target.name + ".part")
    target.parent.mkdir(parents=True, exist_ok=True)
    total = int(expected_bytes or 0)
    best, stalls, last, error = -1, 0, 0.0, None
    while True:
        done = partial.stat().st_size if partial.is_file() else 0
        if total and done > total:
            partial.unlink()
            done = 0
        if total and done == total:
            break
        headers = {"User-Agent": "woof hex"}
        if done:
            headers["Range"] = f"bytes={done}-"
        want, error = None, None
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                length = response.headers.get("Content-Length")
                ranged = done and getattr(response, "status", None) == 206
                if ranged:
                    match = re.match(r"bytes (\d+)-\d+/(\d+|\*)", response.headers.get("Content-Range") or "")
                    if not match or int(match.group(1)) != done:
                        raise urllib.error.URLError(f"resume answered Content-Range "
                                                    f"{response.headers.get('Content-Range')!r}, not bytes {done}-")
                    if match.group(2) != "*":
                        want = int(match.group(2))
                    elif length is not None:
                        want = done + int(length)
                else:
                    done = 0  # a first request, or a server that ignored the Range: the body is the whole file
                    want = int(length) if length is not None else None
                total = want or total
                with partial.open("ab" if ranged else "wb") as out:
                    while True:
                        block = response.read(1 << 22)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if total and time.monotonic() - last > 5.0:
                            status.step(int(100 * done / total), note=f"{done} of {total} bytes")
                            last = time.monotonic()
        except (OSError, http.client.HTTPException) as caught:  # URLError, timeouts and resets are OSErrors
            error = caught
        got = partial.stat().st_size if partial.is_file() else 0
        want = want or total or None
        if error is None and (want is None or got >= want):
            break  # the server sent everything it declared; stage_mesh checks the bytes against the pins
        stalls = 0 if got > best else stalls + 1
        best = max(best, got)
        if stalls >= _FETCH_STALLS:
            raise GlobalDoorError(
                f"{url}: the download was cut off at {got} of {total or '?'} bytes and {_FETCH_STALLS} resumes in "
                f"a row added nothing (last: {error or 'the server closed the connection early'}); "
                f"{partial} is kept and the next run resumes it")
        status.note(f"the link was cut at {got} of {total or '?'} bytes "
                    f"({error or 'the server closed the connection early'}); resuming")
        time.sleep(min(30.0, 2.0 ** stalls))
    os.replace(partial, target)


def stage_mesh(value: Mapping[str, Any], status) -> dict[str, Any]:
    mesh = value["mesh"]
    grid = Path(value["paths"]["grid"])
    for key in ("archive_sha256", "grid_sha256"):
        if mesh.get(key) in (None, "", PENDING):
            raise GlobalDoorError(
                f"mesh {mesh['id']} has no pinned {key} in the global table; an unpinned archive could "
                f"be any bytes, so the door does not fetch it. Pin it in data/global-runs.v1.json")
    if grid.is_file() and sha256_file(grid) == mesh["grid_sha256"]:
        status.skip("mesh", f"the cache holds {grid.name} with the pinned sha256 {mesh['grid_sha256'][:16]}")
        return {"grid": str(grid), "cached": True}
    # One run at a time fetches and unpacks a mesh into this cache; a run that arrives meanwhile waits and then
    # finds the grid.  THE BREAKAGE THIS PREVENTS (hex 0.5.0 both-routes matrix and its exact rerun, 2026-11-09):
    # two `woof hex global` runs started together on an empty cache both fetched the archive; the loser of the
    # publish stopped ("could not publish x1.40962.tar.gz without replacing existing bytes: File exists"), and
    # with that forgiven it stopped a second later on FileNotFoundError, because the winner had unpacked the
    # grid and removed the archive under it.
    from .file_lock import lock as _flock, unlock as _funlock
    gate = grid.with_name(grid.name + ".lock")
    gate.parent.mkdir(parents=True, exist_ok=True)
    with gate.open("a") as stream:
        try:
            _flock(stream, blocking=False)
        except BlockingIOError:
            status.note(f"another run on this cache is fetching {grid.name}; waiting for it")
            _flock(stream)
        try:
            if grid.is_file() and sha256_file(grid) == mesh["grid_sha256"]:
                status.skip("mesh", f"another run on this cache fetched {grid.name}; it has the pinned sha256 "
                                    f"{mesh['grid_sha256'][:16]}")
                return {"grid": str(grid), "cached": True}
            return _fetch_mesh(mesh, grid, status)
        finally:
            _funlock(stream)


def mesh_sources(mesh: Mapping[str, Any]) -> list[str]:
    """The URLs that serve a mesh row's pinned archive, in the order the mesh stage asks them: the row's ``url``
    (the MPAS project's download on NCAR's server), then its ``mirror_url`` (the WOOF-ArWen geography mirror, which
    republishes the same bytes under the same SHA-256).  THE BREAKAGE THIS PREVENTS (2026-12-18): NCAR's server
    refused connections and a first `woof hex global` run of 0.7.11 could not fetch its pinned mesh, whose only URL
    was NCAR's."""
    return [url for url in (mesh.get("url"), mesh.get("mirror_url")) if url]


def _fetch_mesh(mesh: Mapping[str, Any], grid: Path, status) -> dict[str, Any]:
    archive = grid.parent / Path(mesh["url"]).name
    size = int(mesh.get("archive_bytes") or 0)
    served = mesh["url"]
    if not (archive.is_file() and sha256_file(archive) == mesh["archive_sha256"]):
        status.stage("mesh", step_count=100)
        # Use the engine's bounded ranged transfer and pin gate. It splits a
        # whole object into 16 MiB requests, with the box-wide socket cap.
        from woof.table_assets import _rw_asset
        from woof.geog_assets import GeogFetchError
        sources = mesh_sources(mesh)
        failures: list[str] = []
        for index, url in enumerate(sources):
            status.note(f"fetching {url}")
            if size and archive.is_file() and archive.stat().st_size < size:
                # A short archive is resumed, not refused; every source serves the same pinned bytes, so a part
                # one host left is resumed from the next.
                os.replace(archive, archive.with_name(archive.name + ".part"))
            try:
                _rw_asset("asset", url=url, output=archive,
                          bytes=size, sha256=mesh["archive_sha256"])
            except GeogFetchError as error:
                detail = str(error)
                if "pin refused" in detail or "pinned object refused" in detail:
                    archive.unlink(missing_ok=True)
                    failures.append(f"{url}: not the published mesh; {detail}")
                # Another run on this cache published the same archive while this one was fetching it (the
                # fetcher never replaces existing bytes).  The pinned bytes are in place, which is all this stage
                # needs.  THE BREAKAGE THIS PREVENTS (hex 0.5.0 both-routes matrix, 2026-11-09): two `woof hex
                # global` runs started together on an empty cache; the second to finish stopped in its mesh stage
                # with "could not publish x1.40962.tar.gz without replacing existing bytes: File exists".
                elif archive.is_file() and sha256_file(archive) == mesh["archive_sha256"]:
                    status.note(f"{archive.name} was fetched by another run on this cache; its bytes are the "
                                "pinned ones")
                    served = url
                    break
                else:
                    failures.append(f"{url}: {detail}")
                if index + 1 < len(sources):
                    status.note(f"{url} did not serve the pinned mesh; asking {sources[index + 1]} for the same "
                                "bytes")
                continue
            served = url
            break
        else:
            raise GlobalDoorError(
                f"no source served the pinned {archive.name} (sha256 {mesh['archive_sha256']}):\n  "
                + "\n  ".join(failures))
        got = sha256_file(archive)
        if got != mesh["archive_sha256"]:
            archive.unlink()
            raise GlobalDoorError(
                f"{served} has sha256 {got}, not the pinned {mesh['archive_sha256']}; the archive "
                f"is not the published mesh and was removed")
    from woof.table_assets import _rw_asset
    from woof.geog_assets import GeogFetchError
    # rapidgzip is a declared dependency, so pip puts its executable beside this interpreter. A user who runs the
    # venv's woof hex by its full path (cron, a service, no activated venv) has that folder off PATH; look there too.
    import sysconfig
    decoder = shutil.which("rapidgzip") or shutil.which("rapidgzip", path=sysconfig.get_path("scripts"))
    if decoder is None:
        raise GlobalDoorError("rapidgzip is missing; reinstall woof hex to get the parallel mesh decoder")
    # The Rust tar reader walks the decoded stream once, checking paths and
    # the decoder's CRC/exit status before publishing the grid.
    import uuid
    staging = grid.with_name(grid.name + ".unpack." + uuid.uuid4().hex)
    try:
        _rw_asset("unpack", input=archive, output=staging,
                  datasets=mesh["grid_member"], gzip_decoder=decoder)
        source = staging / mesh["grid_member"]
        if not source.is_file():
            raise GlobalDoorError(f"{archive.name} has no file {mesh['grid_member']}")
        os.replace(source, grid)
    except GeogFetchError as error:
        raise GlobalDoorError(str(error)) from error
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    got = sha256_file(grid)
    if got != mesh["grid_sha256"]:
        grid.unlink()
        raise GlobalDoorError(
            f"{mesh['grid_member']} inside the pinned archive has sha256 {got}, not the pinned "
            f"{mesh['grid_sha256']}; the grid was removed")
    receipt = {"schema": FETCH_SCHEMA, "url": served, "archive": str(archive),
               "archive_sha256": mesh["archive_sha256"], "grid": str(grid), "grid_sha256": got,
               "fetched_utc": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()}
    (grid.parent / "fetch-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    archive.unlink()
    return {"grid": str(grid), "cached": False}


def _static_flags(argv: Sequence[str]) -> list[str]:
    """The builder's words that say which file it is. The one that asks for MPAS-A's pixels is left out: the file says
    itself which it holds (:func:`_static_suits`), and a cache from before the word is not fetched again for it."""
    return [a for a in argv if a.startswith("--native") and a != "--native-subpixels"]


def _static_receipt_matches(static: Path, receipt_path: Path, grid_sha: str, argv: Sequence[str]) -> bool:
    try:
        receipt = json.loads(receipt_path.with_name("global-static.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (static.is_file() and receipt.get("grid_sha256") == grid_sha
            and receipt.get("static_sha256") == sha256_file(static)
            and _static_flags(receipt.get("flags") or ()) == _static_flags(argv))


def _static_suits(static: Path, receipt_path: Path, exact: bool) -> bool:
    """Whether the cached static holds the plant cover this run reads.

    THE BREAKAGE THIS PREVENTS: a cache keeps its file across versions. One built here by an older builder counts the
    blank satellite pixels of towns as bare ground for good, and one built since is not MPAS-A's, which exact mode reads. A
    published file is right for both: its cells are mended as it is read (``published_static``). The builder that made the file
    would write it again as it is."""
    from . import engines
    from .published_static import blanks_left_out, table
    try:
        mended = blanks_left_out(static)
        made = json.loads(receipt_path.with_name("global-static.json").read_text(encoding="utf-8"))
        if exact or mended:
            return exact != mended
        return (any(row["static_sha256"] == made["static_sha256"] for row in table().values())
                or made.get("builder_sha256") == sha256_file(engines.resolve(engines.STATIC)))
    except (OSError, ValueError, KeyError, engines.EngineRefusal):
        return True


def _fetch_ready_static(value: Mapping[str, Any], static: Path, receipt_path: Path, status) -> bool:
    """The ready-made static of a published mesh (the mesh row's ``static``: url, bytes, sha256), fetched in place of
    building it; False when the row has none, the run names its own geography (``--geog``), or no host serves the
    pinned bytes, and then the stage builds it as before.

    THE BREAKAGE THIS PREVENTS (0.7.13 and earlier): a first 120 km forecast needed the whole geography, about 2.5 GiB
    to download and 31.3 GiB unpacked, to make one 75 MB file that is the same on every machine."""
    argv = list(value["static_argv"])
    # ``static`` is MPAS-A's own form, which exact mode reads; a row may name the plain form beside it.
    ready = (None if "--native-subpixels" in argv else value["mesh"].get("static_plain")) or value["mesh"].get("static") or {}
    if not ready.get("url") or not ready.get("sha256") or "--geog" in argv:
        return False
    from woof.geog_assets import GeogFetchError
    from woof.table_assets import _rw_asset
    status.stage("static")
    status.note(f"fetching the ready static of {value['mesh']['id']}: {ready['url']} ({int(ready['bytes']) / 1e6:,.0f} MB)")
    started = time.monotonic()
    part = static.with_name(static.name + ".fetch")
    try:
        part.unlink(missing_ok=True)
        _rw_asset("asset", url=ready["url"], output=part, bytes=int(ready["bytes"]), sha256=ready["sha256"])
        if sha256_file(part) != ready["sha256"]:
            raise GeogFetchError("the bytes are not the pinned ones")
    except GeogFetchError as error:
        part.unlink(missing_ok=True)
        why = f"{str(error).splitlines()[0][:200]}); building it here from the geography"
        status.note(f"no ready static ({why}")
        # Said on the screen too: a first run without the geography stops next, and this is why it needs one.
        print(f"[global] no ready static file of {value['mesh']['id']} could be had ({why} (`woof fetch-geog` stages it, "
              "about 32 GB on the disk)", flush=True)
        return False
    os.replace(part, static)
    receipt_path.unlink(missing_ok=True)  # a build's receipt of the file this one replaces
    receipt_path.with_name("global-static.json").write_text(json.dumps({
        "source": ready["url"], "builder_sha256": ready.get("builder_sha256"), "argv": argv,
        "flags": _static_flags(argv), "grid_sha256": value["mesh"]["grid_sha256"],
        "static_sha256": ready["sha256"], "seconds": round(time.monotonic() - started, 1),
        "datasets": ready.get("datasets", []),
    }, indent=2) + "\n", encoding="utf-8")
    return True


def _build_static(argv: Sequence[str], static: Path, receipt_path: Path, grid_sha: str, status) -> None:
    from . import engines
    try:
        exe = engines.resolve(engines.STATIC)
    except engines.EngineRefusal as error:
        raise GlobalDoorError(str(error)) from None
    probe = subprocess.run([str(exe), "--help"], capture_output=True, text=True)
    missing = [flag for flag in argv if flag.startswith("--native") and flag not in probe.stdout + probe.stderr]
    if missing:
        raise GlobalDoorError(
            f"{exe} does not know {missing}: it predates the native static builder, and a static "
            f"built without the native stream is not the static this row declares. Use a woof "
            f"engine whose rw_mpas_static carries the native path (or set WOOF_RW_MPAS_STATIC)")
    if "--geog" not in argv:
        # THE BREAKAGE THIS PREVENTS (1.2.11): the plan is made before a machine without geography fetches it, so the first
        # `woof hex global` of a mesh with no ready static downloaded 2 GB and stopped on "no geography root".
        argv = [*argv, *engines.static_geog_argv(None)]
    status.note(f"building the native static with {exe}")
    if static.exists():
        static.unlink()
    started = time.monotonic()
    result = subprocess.run([str(exe), *argv], capture_output=True, text=True)
    (static.parent / "static.log").write_text(result.stdout + "\n" + result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise GlobalDoorError(
            f"rw_mpas_static exited {result.returncode} (log {static.parent / 'static.log'}):\n"
            f"{engines.refusal_text(result.stderr)}")
    (receipt_path.with_name("global-static.json")).write_text(json.dumps({
        "builder": str(exe), "builder_sha256": sha256_file(exe), "argv": argv,
        "flags": _static_flags(argv), "grid_sha256": grid_sha,
        "static_sha256": sha256_file(static), "seconds": round(time.monotonic() - started, 1),
    }, indent=2) + "\n", encoding="utf-8")


def stage_static(value: Mapping[str, Any], status) -> dict[str, Any]:
    paths = value["paths"]
    grid, static, rows_file = Path(paths["grid"]), Path(paths["static"]), Path(paths["mesh_rows"])
    argv = list(value["static_argv"])
    receipt_path = Path(argv[argv.index("--receipt") + 1])
    grid_sha = value["mesh"]["grid_sha256"]
    held = _static_receipt_matches(static, receipt_path, grid_sha, argv)
    if held and _static_suits(static, receipt_path, "--native-subpixels" in argv):
        status.skip("static", f"the cache holds {static.name}, made for grid {grid_sha[:16]} (global-static.json)")
    elif not _fetch_ready_static(value, static, receipt_path, status):
        if status.current_stage != "static":  # the fetch has opened it: once more read "static: done in 0 s"
            status.stage("static")
        aside = static.with_name(static.name + ".held")
        if held:
            os.replace(static, aside)
        try:
            _build_static(argv, static, receipt_path, grid_sha, status)
        except GlobalDoorError as error:
            if not held:
                raise
            os.replace(aside, static)
            why = f"{static.name} is kept from an earlier run, with the plant cover it has: it could not be built again"
            status.note(f"{why} ({str(error).splitlines()[-1][:200]})")
            print(f"[global] {why} (`woof fetch-geog` stages the geography it needs)", flush=True)
        aside.unlink(missing_ok=True)
    # The RRFS-shape suite's GSL drag reads the mesh's orographic statistics (woof.hex.ugwp_oro); built
    # here, beside the cached static, so no card waits on it.
    from .ugwp_oro import prepare_for_forecast
    prepare_for_forecast(value.get("commands", {}).get("forecast", ()), grid,
                         argv[argv.index("--geog") + 1] if "--geog" in argv else None, log=status.note)
    # The KIM drag (gwdo_version=kim2026, by name only; v842 is the default) reads MPAS PR #1408's elvmax and statistics
    # (woof.hex.kim_gwd_static); built here too, so the forecast finds them and no card waits.
    from .kim_gwd_static import prepare_for_forecast as prepare_kim_statistics
    forecast_cmd = value.get("commands", {}).get("forecast", ())
    prepare_kim_statistics(forecast_cmd, grid,
                           argv[argv.index("--geog") + 1] if "--geog" in argv else None, log=status.note)
    # When the planned forecast runs gfs_v17, pre-stage the cycle's MERRA-2 aerosol climatology pair here
    # so the forecast runs from an empty cache with no ad-hoc env vars and no card waits on network I/O.
    if any(str(a) == "gfs_v17" or str(a).endswith("=gfs_v17") for a in forecast_cmd):
        cycle = value.get("cycle")
        if cycle:
            from .gfs_v17_start import stage_gfs_v17_fix_files
            stage_gfs_v17_fix_files(str(cycle), log=status.note)
    _register(value, grid, static, rows_file,
              receipt_path if receipt_path.is_file() else receipt_path.with_name("global-static.json"))
    return {"static": str(static), "mesh_rows": str(rows_file)}


def _register(value: Mapping[str, Any], grid: Path, static: Path, rows_file: Path, receipt_path: Path) -> None:
    from . import mesh_rows
    from .mpas_defaults import default_dt_seconds

    mesh = value["mesh"]
    dx = float(mesh["nominal_dx_m"])
    dims = mesh_rows._dimensions(grid)
    vertical = value.get("vertical", {})
    n_levels = int(vertical.get("n_vert_levels", 55))
    rows_file.parent.mkdir(parents=True, exist_ok=True)
    row = mesh_rows.MeshRow(
        kind=mesh_rows.ARCHIVED_GLOBAL_KIND, name=vertical.get("mesh_name", runtime_mesh_name(mesh["id"])),
        n_cells=int(dims["nCells"]), n_edges=int(dims["nEdges"]), n_levels=n_levels, n_interfaces=n_levels + 1,
        n_soil_levels=4, nominal_dx_m=dx, dt_seconds=float(default_dt_seconds(dx)["dt_seconds"]),
        grid=str(grid), grid_bytes=grid.stat().st_size, grid_sha256=mesh["grid_sha256"],
        static=str(static), static_bytes=static.stat().st_size, static_sha256=sha256_file(static),
        spec_sha256=mesh["archive_sha256"], generator_receipt=str(grid.parent / "fetch-receipt.json"),
        static_receipt=str(receipt_path), point_deg=(0.0, 0.0), fine_dx_m=dx, core_radius_km=0.0,
        background_km=dx / 1000.0,
        admission={"scope": "global row: NCAR-published quasi-uniform grid, native static; every "
                            "geometry and Courant admission is measured again at forecast bind",
                   "url": mesh["url"]})
    mesh_rows.write_rows(rows_file, [row])


def _init_matches(value: Mapping[str, Any]) -> bool:
    from .published_static import start_agrees
    init = Path(value["paths"]["init"])
    try:
        receipt = json.loads((init.parent / "init-source-receipt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    digits = "".join(ch for ch in str(receipt.get("cycle", "")) if ch.isdigit())
    return (init.is_file()
            and (receipt.get("init") or {}).get("path") == str(init)
            and str(receipt.get("source")) == str(value["source"])
            and digits.startswith(value["cycle"].replace("-", "").replace("T", ""))
            # An init from another forecast hour of the same cycle is another start state.
            and int(receipt.get("lead_hours") or 0) == int(value.get("lead_hours") or 0)
            and start_agrees(init, (value.get("physics") or {}).get("mode")))


def _run_door(argv: Sequence[str], env: Mapping[str, str]) -> int:
    from . import cli

    saved = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
        # The forecast runs in its own process, so its device memory ends with it (cli.DEVICE_COMMANDS).
        return cli.run_stage(list(argv))
    finally:
        for key, old in saved.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


def _say_score(door: str, status: Any) -> Any:
    """The score stage's lines, in the terminal and in the run's log."""

    def say(line: str) -> None:
        print(f"woof hex {door}: score: {line}", flush=True)
        status.note(line)
    return say


def _stage_list(args: argparse.Namespace) -> list[str]:
    if args.stage == "all":
        # The scorecard fetches gigabytes of observations and other forecasts, so a run is scored only with --score.
        chosen = [stage for stage in STAGES if stage != "score" or getattr(args, "score", False)]
    else:
        chosen = [args.stage]
    skip = set(args.skip or [])
    from .global_ensemble import ENSEMBLE_MAPS_STAGE

    unknown = skip - set(STAGES) - {ENSEMBLE_MAPS_STAGE}
    if unknown:
        raise GlobalDoorError(f"--skip {sorted(unknown)} names no stage (stages: {', '.join(STAGES)}, and "
                              f"{ENSEMBLE_MAPS_STAGE} for an ensemble's own maps)")
    return [stage for stage in chosen if stage not in skip]


def host_memory_plan(value: Mapping[str, Any]) -> dict[str, Any]:
    """What the forecast holds of this computer's own memory and what is free now (:mod:`woof.hex.host_need`)."""

    from . import host_need
    from .multi_member import argv_physics_route

    argv = [str(item) for item in value["commands"]["forecast"]]
    named = _last_flag(argv, "--samehost-devices")
    ranks = len(named.split(",")) if named else int((value.get("cards") or {}).get("selected_cards") or 1)
    return host_need.check(int(value["mesh"]["cells"]), route=argv_physics_route(argv), ranks=ranks,
                           levels=int(value["vertical"]["n_vert_levels"]))


def _last_flag(argv: Sequence[str], flag: str) -> str | None:
    found = None
    for index, item in enumerate(argv):
        if item == flag and index + 1 < len(argv):
            found = str(argv[index + 1])
        elif str(item).startswith(flag + "="):
            found = str(item).split("=", 1)[1]
    return found


def forecast_memory_refusal(value: Mapping[str, Any]) -> str | None:
    """The forecast door's memory refusal, priced before the mesh, the static and any download, or None.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.6 user walk, 8 Dec 2026, one RTX 5070 Ti): the plain global run from
    a GFS start (gfs_v17 on the WOOF-ArWen route) downloaded and built for about 9.5 min, then the forecast stage refused
    the card for memory in 1.8 s.  Here a one-card run of a suite with measured one-card runs is priced from those
    runs alone (device_admission.arwen_suite_floor_bytes, at the run's --memory-margin) against the card's free
    memory now.  That price is never above the forecast door's own ask (the door adds the run's allowances and
    its own footprint row on top), so a run refused here is one the door refuses; the door still decides at launch.
    Same-host rank runs, a named card, and hosts where no card can be read are left to the forecast door."""

    argv = [str(item) for item in value["commands"]["forecast"]]
    if value.get("forecast_device") is not None or "--samehost-devices" in argv:
        return None
    suite = _last_flag(argv, "--physics-suite")
    if suite is None:
        return None
    from .device_admission import KNOWN_CARDS, admission_suite, arwen_suite_floor_bytes
    priced = admission_suite(suite)
    cells = int(value["mesh"]["cells"])
    levels = int(value["vertical"]["n_vert_levels"])
    margin = _last_flag(argv, "--memory-margin")
    # The card is not read here: the strict increment's store is taken at the fewest threads a known card holds, so
    # this early price stays at or under the door's own ask on the card it then reads.
    fewest = min(KNOWN_CARDS.values(), key=lambda card: int(card.resident_threads))
    try:
        floor = arwen_suite_floor_bytes(cells, levels, priced, None if margin is None else float(margin), card=fewest)
    except ValueError:
        return None
    if floor is None:
        return None
    total = _visible_cards()
    free = _visible_card_free() if total else []
    if not free or not total or floor <= free[0]:
        return None
    from . import forecast_door as fd
    from .device_admission import replace
    model = replace(fd.FOOTPRINT_MODEL, levels=levels) if levels != fd.FOOTPRINT_MODEL.levels else None
    verdict = fd.admission_verdict(mesh=str(value["vertical"].get("mesh_name") or value["mesh"]["id"]), cells=cells,
                                   free_bytes=int(free[0]), total_bytes=int(total[0]), headroom_bytes=None,
                                   registry={}, model=model, suite=suite,
                                   run_margin=None if margin is None else float(margin))
    if verdict.admitted:
        return None
    from . import host_memory
    switch = _last_flag(argv, "--host-memory")
    if host_memory.would_take(int(verdict.required_bytes), int(free[0]), int(total[0]), switch=switch):
        return None                      # the forecast door runs it with its rest in the machine's memory
    try:
        fd.require_admitted(verdict)
    except MpasPortError as error:
        words = str(error)
    else:
        return None
    said = host_memory.words()
    if said:                             # this command takes it as a forecast word
        words = words.replace(said, host_memory.door_words(switch))
    return words.replace("Forecast has not started.", "Refused before the mesh, the static and any download; "
                                                      "nothing was built or downloaded.")


def _sea_stage(value: dict, args: argparse.Namespace, env: dict, receipt: dict, status) -> None:
    """The run's sea temperature and ice records, said once and bound for every forecast this door starts."""
    from .gfs_v17_sea_records import stage_sea
    try:
        sea = stage_sea(value, getattr(args, "sea", None), env)
    except ValueError as error:
        raise GlobalDoorError(str(error)) from None
    if receipt.get("sea") != sea:
        status.note(sea["words"])
        print(f"[global] {sea['words']}", flush=True)
    receipt["sea"] = sea
    if sea["mode"] == "forecast":
        env["WOOF_HEX_SURFACE_SERIES"] = sea["path"]


def run_global(args: argparse.Namespace) -> int:
    from .run_status import StatusWriter

    if args.list:
        table = load_table(args.table)
        if args.json:
            print(json.dumps({"rows": table["rows"], "physics": table["physics"],
                              "meshes": table["meshes"]}, indent=2))
        else:
            for row in table["rows"]:
                mesh = table["meshes"][row["mesh"]]
                print(f"{row['id']:24s} {row['mesh']:12s} {mesh['cells']:>9,d} cells  "
                      f"physics={plain_run_suite(table, row):9s} {row.get('about', '')}")
        return 0
    missing = [f"--{flag.replace('_', '-')}" for flag in ("row", "cycle", "work_dir") if getattr(args, flag) is None]
    if missing:
        raise GlobalDoorError(f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} required (e.g. "
                              "woof hex global --row global-120km --cycle latest --work-dir runs/first); "
                              "--list shows the rows")
    from .global_cycle import resolve_cycle_argument
    from .global_ensemble import ensemble_words_note, ensemble_words_refusal

    unread = ensemble_words_refusal(args)
    if unread:
        raise GlobalDoorError(unread)
    note = ensemble_words_note(args)
    if note:
        print(f"[global] {note}", file=sys.stderr, flush=True)  # --stage plan prints JSON on stdout
    percentile_maps = bool(getattr(args, "ensemble_percentiles", False))
    # --cycle latest: the newest due cycle of the source, waited for until it posts (a plan never waits).
    resolution = resolve_cycle_argument(args, say=lambda text: print(f"[global] {text}", flush=True,
                                                                     file=sys.stderr if args.stage == "plan" else None),
                                        wait=args.stage != "plan")
    value = plan(args)
    from .init_sources import require_icon_ruc_engine
    require_icon_ruc_engine(getattr(args, "source", None),
                            value["physics"].get("suite") or named_forecast_suite(getattr(args, "forecast_arg", None) or ()))
    from .convective_ice import require_forecast_args
    require_forecast_args(getattr(args, "forecast_arg", None) or (), value["physics"].get("overrides"))
    if resolution is not None:
        value["cycle_resolution"] = resolution
    from .global_ensemble import ENSEMBLE_MAPS_STAGE, draws_ensemble_maps

    asked = [name for name in STAGES if args.stage in ("plan", "all", name) and name not in set(args.skip or [])]
    value["host_memory"] = host_memory_plan(value)
    if draws_ensemble_maps(args, asked, value.get("members")):
        value["stages"] = [*value["stages"], ENSEMBLE_MAPS_STAGE]
    from .physics_default import say
    say("global", value["commands"]["forecast"], float(value["mesh"]["nominal_dx_m"]))
    print("woof hex global: " + history_disk_words(
        int(value["mesh"]["cells"]), int(value["vertical"]["n_vert_levels"]), float(value["hours"]),
        float(value["history_every_minutes"]), value["physics"].get("suite"), Path(value["paths"]["work"]),
        profile=value["physics"].get("profile")),
        file=sys.stderr, flush=True)
    if args.stage == "plan":
        print(json.dumps(value, indent=2))
        return 0
    work = Path(value["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "global-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    stages = _stage_list(args)
    maps_follow = draws_ensemble_maps(args, stages, value.get("members"))
    status = StatusWriter(work, "global", stages=(*stages, ENSEMBLE_MAPS_STAGE) if maps_follow else tuple(stages),
                          row=value["row"]["id"])
    if status.log_path is not None:
        print(f"log: {status.log_path}", flush=True)
    receipt: dict[str, Any] = {"schema": RECEIPT_SCHEMA, "plan": str(work / "global-plan.json"),
                               "row": value["row"]["id"], "cycle": value["cycle"], "stages": {},
                               "physics": {"planned": {"row": value["physics"]["row"],
                                                       "suite": value["physics"].get("suite"),
                                                       "mode": value["physics"]["mode"]},
                                           # The MPAS suite route writes native-physics-receipt.json, never
                                           # forecast-receipt.json; the pointer named a file that did not exist.
                                           "forecast_receipt": str(Path(value["paths"]["forecast"])
                                                                   / ("native-physics-receipt.json"
                                                                      if value["physics"].get("suite")
                                                                      else "forecast-receipt.json"))}}
    rows_env = os.pathsep.join(filter(None, [value["paths"]["mesh_rows"], os.environ.get("WOOF_HEX_MESH_ROWS")]))
    from .published_static import environment as published_static_environment
    from .start_corrections import environment as start_environment
    env = {"WOOF_HEX_MESH_ROWS": rows_env, **published_static_environment(value["physics"]["mode"]),
           **start_environment(value["physics"]["mode"])}
    if value.get("forecast_device") is not None:
        env["CUDA_VISIBLE_DEVICES"] = one_card_visible(str(value["forecast_device"]))
    # The forecast door reads WOOF_HEX_OBSERVATION_CONFIG and keeps this row's config (the whole globe) in the run
    # folder, so a later `woof hex score` scores the globe and not the CONUS default; the score stage below reads the
    # same file. With WOOF_HEX_OBSERVATION_SCORING=background the stage joins the scorer the forecast started.
    score_config = Path(value["paths"]["score_config"])
    if "forecast" in stages or "score" in stages:
        config = dict(value["score_config"])
        if args.observation_config:
            config.update(json.loads(Path(args.observation_config).read_text(encoding="utf-8")))
            config["region"] = value["score_config"].get("region", config.get("region"))
        score_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if score_config.is_file():
        env["WOOF_HEX_OBSERVATION_CONFIG"] = str(score_config)
    if "score" in set(args.skip or []):
        # --skip score: no background scorer either, should the environment ask for one (observation_scorecard.SCORING_ENV).
        env["WOOF_HEX_OBSERVATION_SCORING"] = "off"
    if "forecast" in stages and len(((value.get("cards") or {}).get("choice") or {}).get("free_mib") or ()) > 1:
        from . import card_choice
        words = card_choice.words(value["cards"]["choice"], cells=int(value["mesh"]["cells"]))
        status.note(words)
        card_choice.say(words)
    if "forecast" in stages:
        # The run takes its suite's binary32 default (turbo_controls.apply_fast_default) before the card is priced
        # below and before the forecast stage reads any switch, also when the suite was named in --forecast-arg. A
        # forecast whose own words name strict numerics is the proof lane and takes none of it.
        from .card_fit import forecast_numerics
        from .turbo_controls import apply_fast_default
        words = [str(item) for item in value["commands"]["forecast"]]
        if forecast_numerics(words) != "strict":
            apply_fast_default(_last_flag(words, "--physics-suite"))
    from . import run_stop

    def stopped(reason: str) -> None:
        receipt["stopped"] = reason
        _write_receipt(work, receipt)

    stops = run_stop.take(status, command="global", work=work, receipt=stopped)
    from . import run_screen
    screen = run_screen.show(status, command="global", work=work, hours=value.get("hours"),
                             forecast=Path(value["paths"]["forecast"]), maps=Path(value["paths"]["products"]),
                             members=bool(value.get("members")))
    try:
        early = forecast_memory_refusal(value) if "forecast" in stages and not value.get("members") else None
        if early is not None:
            raise GlobalDoorError(early)
        if "forecast" in stages and not value.get("members"):
            # This computer's own memory, before the mesh, the static and any download (woof.hex.host_need).
            from . import host_need
            host = value.get("host_memory") or {}
            if host.get("refusal"):
                raise GlobalDoorError(host["refusal"] + " Nothing was built or downloaded.")
            if host.get("note"):
                host_need.say(host["note"])
        from .prep_store import ENV_STORE
        if ("static" in stages and not os.environ.get(ENV_STORE)
                and not Path(value["paths"]["static"]).is_file()):
            # A machine with no geography fetches it here, before the mesh and the source's first file.
            from .door_geography import stage_door_geography
            stage_door_geography(getattr(args, "geog", None), say=status.note)
        if value.get("members"):
            from .global_ensemble import run_ensemble

            if percentile_maps:
                from .ensemble_products import percentiles_not_drawn
                why_not = percentiles_not_drawn(len(value["members"]))
                if why_not:
                    # Said before a member runs; the maps step says it again, and its receipt keeps it.
                    words = f"the ensemble maps will be drawn without percentiles: {why_not}"
                    status.note(words)
                    print(f"[global] {words}", flush=True)
            for name in [stage for stage in stages if stage in ("mesh", "static")]:
                started = time.monotonic()
                result = stage_mesh(value, status) if name == "mesh" else stage_static(value, status)
                receipt["stages"][name] = {**result, "seconds": round(time.monotonic() - started, 1)}
            if "init" in stages or "forecast" in stages:
                _sea_stage(value, args, env, receipt, status)
            ensemble = run_ensemble(value, args, [s for s in stages if s not in ("mesh", "static")], status, env)
            receipt["stages"].update(ensemble["stages"])
            receipt["ensemble"] = str(work / "ensemble.json")
            maps = ensemble["stages"].get(ENSEMBLE_MAPS_STAGE)
            if maps is not None and maps["returncode"]:
                words = (f"the ensemble maps failed: {maps['reason']} (log {maps['log']}); the members' forecasts and "
                         f"their own maps are kept in {work}")
                receipt["failed"] = words
                status.failed(words)
                _write_receipt(work, receipt)
                print(f"[global] {words}", flush=True)
                return int(maps["returncode"])
            status.done(f"{value['row']['id']} {value['cycle']}: {len(value['members'])} members, {', '.join(stages)}")
            _write_receipt(work, receipt)
            if maps is not None and maps.get("reason"):
                print(f"[global] no ensemble maps: {maps['reason']}", flush=True)
            elif maps is not None:
                print(f"[global] ensemble maps in {work / 'ensemble-products'}"
                      + (f"; percentiles {maps.get('percentiles') or 'not recorded'}" if percentile_maps else ""),
                      flush=True)
            return 0
        if "forecast" in stages and "products" in stages:
            from .drawing_programs import launch_check
            receipt["drawing_programs"] = launch_check()
        live_receipt = None  # the first look's live-frames.json: the products pass skips the hours it rendered
        rejoin = None        # a resumed forecast's earlier hours, put back beside its new ones
        scoring = None       # door_scorecard's answer: the last line says whether the scorer has finished
        for name in stages:
            started = time.monotonic()
            if name == "mesh":
                result = stage_mesh(value, status)
            elif name == "static":
                result = stage_static(value, status)
            else:
                if name in ("init", "forecast") and "sea" not in receipt:
                    _sea_stage(value, args, env, receipt, status)
                    started = time.monotonic()
                if name == "init" and _init_matches(value) and not args.rebuild_init:
                    status.skip("init", f"{value['paths']['init']} already holds {value['source']} {value['cycle']}")
                    receipt["stages"][name] = {"skipped": True}
                    continue
                if name == "score":
                    from .observation_scorecard import door_scorecard
                    status.stage("score")
                    scoring = door_scorecard(value["paths"]["forecast"], score_config, say=_say_score("global", status))
                    status.note(scoring["note"])
                    receipt["stages"][name] = {**scoring, "seconds": round(time.monotonic() - started, 1)}
                    continue
                if name == "forecast" and value.get("nudge"):
                    # --nudge holds the run to its source: the source's later hours on this mesh, as a region's edges are.
                    from . import nudge_targets
                    from .nudging import NudgeRefusal
                    status.stage("nudge")
                    try:
                        receipt["stages"]["nudge"] = nudge_targets.make(value, status)
                    except NudgeRefusal as error:
                        raise GlobalDoorError(str(error)) from None
                    receipt["stages"]["nudge"]["seconds"] = round(time.monotonic() - started, 1)
                    started = time.monotonic()
                status.stage(name, eta_s=(value["wall_estimate"] or {}).get("seconds") if name == "forecast" else None)
                status.note("woof hex " + " ".join(value["commands"][name]))
                look = None
                if name == "forecast" and "products" in stages:
                    # The f000 maps the moment the first frame is written, not after the whole forecast (first_look.py).
                    from .first_look import FirstLook
                    paths = value["paths"]
                    # The full pass's labels too, so its pictures replace the first look's in place.
                    products_command = [str(a) for a in value["commands"]["products"]]
                    labels = products_command[products_command.index("--case") + 2:]
                    look = FirstLook(Path(paths["forecast"]), grid=paths["grid"], init=paths["init"],
                                     start_time=value["start_time"], out=paths["products"], extra=labels,
                                     case=value["case"])
                    look.start()
                command = value["commands"][name]
                runs = True
                if name == "forecast":
                    # A rerun goes on from the forecast's newest checkpoint, or keeps a finished one; an attempt that
                    # wrote no hour, or another forecast, moves aside whole (woof.hex.forecast_resume).
                    from .forecast_resume import settle
                    _orphans_aside(Path(value["paths"]["forecast"]), status)
                    _wait_for_followers(Path(value["paths"]["forecast"]), status)
                    command = _find_checkpoint([str(a) for a in command], Path(value["paths"]["forecast"]), status)
                    runs = settle(command, status.note)
                    if any(Path(work).glob(Path(value["paths"]["forecast"]).name + ".resumed-from-*")):
                        rejoin = _Rejoin(Path(value["paths"]["forecast"]), status)     # a run an earlier release resumed
                        rejoin.start()
                if name == "products" and live_receipt is not None:
                    command = [*command, "--live-frames", str(live_receipt)]
                # A door that refuses by name writes its words here (cli.REFUSAL_FILE_ENV), so a stage's refusal is
                # recorded as refused, not failed (docs/global-door.md).  THE BREAKAGE THIS PREVENTS (woof hex 0.7.6
                # user walk, 8 Dec 2026, one 16 GB card): the forecast stage's memory refusal (exit 2 in its own
                # process) was written to status.json as "the forecast stage exited 2", state failed.
                from .cli import REFUSAL_FILE_ENV
                refusal_file = Path(work) / f"{name}-refusal.txt"
                refusal_file.unlink(missing_ok=True)
                rc = _run_door(command, {**env, REFUSAL_FILE_ENV: str(refusal_file)}) if runs else 0
                result = {"returncode": rc}
                if name == "forecast" and rejoin is not None:
                    rejoin.finish()
                if name == "forecast" and rc == 0:
                    # The forecast is the last GPU stage (the first look's last hours, products, export and score
                    # are CPU work): a card queue gets its card back now, before the wait for the first look, instead
                    # of after them (woof.hex.card_lease; mesh_plan_door gives it back at the same point).
                    from .card_lease import gpu_work_done
                    result["card_given_back"] = gpu_work_done(env)
                if look is not None:
                    result["first_look"] = look.finish()
                    live_receipt = look.receipt()
                    status.note(f"first look: {result['first_look'].get('status')}")
                refusal = refusal_file.read_text(encoding="utf-8").strip() if refusal_file.is_file() else ""
                if rc != 0 and name == "products" and "forecast" in stages:
                    # The forecast is whole on disk: the run is a success that names what was not drawn.
                    from .drawing_programs import finished_without
                    undrawn = finished_without(value["paths"]["forecast"], rc, out=value["paths"]["products"],
                                               case=value["case"], why=refusal or None)
                    result["products_missing"] = receipt["products_missing"] = undrawn["products_missing"]
                    rc = 0
                if rc != 0:
                    receipt["stages"][name] = {**result, "seconds": round(time.monotonic() - started, 1)}
                    from .forecast_stop import words as stopped_words
                    unstable = stopped_words(value["paths"]["forecast"]) if name == "forecast" and not refusal else None
                    if unstable:
                        receipt["stages"][name]["failed"] = receipt["failed"] = unstable
                        status.failed(unstable)
                    elif refusal:
                        receipt["stages"][name]["refused"] = refusal
                        receipt["refused"] = refusal
                        status.refused(f"the {name} stage refused: {refusal}")
                    else:
                        status.failed(f"the {name} stage exited {rc}")
                    _write_receipt(work, receipt)
                    return rc
            receipt["stages"][name] = {**result, "seconds": round(time.monotonic() - started, 1)}
        from .observation_scorecard import say_scoring, say_unscored, stages_done_text
        from .drawing_programs import sentence
        status.done(f"{value['row']['id']} {value['cycle']}: {stages_done_text(stages, scoring)}"
                    + (f"; {sentence(receipt['products_missing'])}" if receipt.get("products_missing") else ""))
        _write_receipt(work, receipt)
        say_scoring("global", stages, scoring)   # the terminal's last line: the scorecard's status
        if "forecast" in stages and "score" not in stages and "score" not in set(args.skip or []):
            say_unscored("global", value["paths"]["forecast"], score_config)
        return 0
    except MpasPortError as error:
        status.refused(str(error))
        receipt["refused"] = str(error)
        _write_receipt(work, receipt)
        raise
    except Exception as error:
        status.failed(f"{type(error).__name__}: {error}")
        receipt["failed"] = f"{type(error).__name__}: {error}"
        _write_receipt(work, receipt)
        raise
    except BaseException as error:
        stops.record(error)     # Ctrl-C or a stop signal: "stopped" in status.json, events.jsonl and the receipt
        raise
    finally:
        screen.close()
        stops.release()


def _ran_physics(path: Path) -> dict[str, Any] | None:
    """The suite and mode the forecast stage ran, from its own receipt (None until it writes one).

    The WOOF-ArWen route's door receipt records the mode under ``configuration.physics_mode`` (only for correct); the MPAS
    suite route's record keeps it at ``physics.physics_mode``. Neither means exact.
    THE BREAKAGE THIS PREVENTS: a correct-mode global run on an MPAS suite wrote ``"ran": {"mode": "exact"}`` into
    global-receipt.json, because only the WOOF-ArWen route's key was read."""

    try:
        forecast = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    physics = forecast.get("physics") or {}
    block = (forecast.get("configuration") or {}).get("physics_mode") or {}
    mode = block.get("physics.mode") or physics.get("physics_mode") or "exact"
    return {"suite": physics.get("suite") or "arwen", "mode": mode}


def _write_receipt(work: Path, receipt: Mapping[str, Any]) -> None:
    physics = receipt.get("physics")
    if isinstance(physics, dict) and "forecast" in receipt.get("stages", {}):
        ran = _ran_physics(Path(physics["forecast_receipt"]))
        if ran is not None:
            physics["ran"] = ran
    (work / "global-receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                              encoding="utf-8")


def run_plan_command(args: argparse.Namespace) -> int:
    args.stage = "plan"
    args.list = False
    return run_global(args)


def _add_common(parser: argparse.ArgumentParser) -> None:
    from woof.output_formats import add_arguments
    add_arguments(parser)
    from .wave_options import add_arguments as add_wave_arguments
    add_wave_arguments(parser)
    parser.add_argument("--row", default=None, help="required (except with --list): a row of data/global-runs.v1.json "
                                                     "(see --list)")
    parser.add_argument("--cycle", default=None,
                        help="required (except with --list): YYYY-MM-DDTHH, the init cycle; or latest: the source's "
                             "newest due cycle, waited for until it posts (see --max-wait-minutes)")
    # THE BREAKAGE THIS PREVENTS (a fresh install of 0.7.5): --help showed [--work-dir WORK_DIR] as optional and the
    # plain command without it exited 2 with "--work-dir is required"; the help line now says so first.
    parser.add_argument("--work-dir", type=Path, default=None,
                        help="required (except with --list): the run folder (mesh link, start, forecast, maps)")
    parser.add_argument("--source", default="gfs", help="init-source row (default gfs; see init-source --list)")
    parser.add_argument("--lead-hours", type=int, default=0, metavar="H",
                        help="start from this forecast hour of --cycle (a forecast source's own cadence, e.g. GFS "
                             "2026-10-23T18 --lead-hours 348); the run's start is cycle + H")
    parser.add_argument("--from-last-hour", action="store_true",
                        help="start from the source's LAST forecast hour for --cycle (IFS HRES 00/12Z: 360 h) and run "
                             "--hours on: the hours past the source are a free run of our own model, and the receipt "
                             "says so")
    parser.add_argument("--accept-licence", action="append", default=[], metavar="LICENCE",
                        help="research-only model opt-in naming each exact code/weight licence")
    parser.add_argument("--member", type=int, default=None, help="one member of an ensemble source (e.g. gefs)")
    parser.add_argument("--earth2-input", type=Path, default=None, metavar="DIR",
                        help="for a generated --source (earth2-*, e.g. earth2-weathernext2): a sealed forecast folder "
                             "(`woof fetch --source earth2-<model>`) every start reads in place, with no inference "
                             "(--members k reads member k)")
    parser.add_argument("--physics-row", default=None,
                        help="override the row's physics arm: mpas (MPAS-A's suite by mesh; the arm under gfs_v17, the "
                             "default of a global run from a gfs_v17 start source), arwen, morrison")
    parser.add_argument("--vertical-spec", type=Path, default=None,
                        help="versioned vertical grid and runtime settings: a file, or a packaged declaration's "
                             "name (l127-v3: the 127-level grid, lid at 66.3 km, with the wind sponge; l127-v2, lid at 45 km, "
                             "stays selectable by name; packaged: "
                             + ", ".join(sorted(p.name[:-len(".json")] for p in (DATA / "countries").glob("*.json")))
                             + ") (default: the row's specification)")
    parser.add_argument("--hours", type=float, default=None, help="forecast length (default: the row's)")
    parser.add_argument("--history-every-minutes", type=int, default=None)
    parser.add_argument("--sea", choices=("forecast", "start"), default=None,
                        help="sea temperature and sea ice during a gfs_v17 run: forecast (the default past 24 hours) "
                             "follows the dated records of the source's own forecast, or GFS's for a source without "
                             "them; start keeps the first hour's. The run prints and records which it used")
    parser.add_argument("--devices", default=None, metavar="D0,D1,...",
                        help="cards to run on (default: the free cards that pay for themselves, about 65,000 columns "
                             "each, more where only that holds the run); one card "
                             "(--devices 1) runs the forecast alone on that card, two or more split it into ranks")
    parser.add_argument("--memory-margin", type=float, default=None, metavar="FRACTION",
                        help="passed to the forecast door: the share over a one-card MPAS-route run's peak kept "
                             "free (default 0.10); lower only to run a mesh that fills its card, with a warning")
    parser.add_argument("--cache-dir", type=Path, default=None,
                        help=f"mesh and static cache (default ${CACHE_ENV}, else $XDG_CACHE_HOME/gpuwm-hex/global, "
                             "else ~/.cache/gpuwm-hex/global)")
    parser.add_argument("--geog", type=Path, default=None,
                        help="WPS_GEOG root for the static (default: rw_mpas_static's own, which "
                             "`woof fetch-geog` stages)")
    parser.add_argument("--staged", type=Path, action="append", default=[],
                        help="directory already holding the source's files (init-source --staged)")
    parser.add_argument("--observation-config", type=Path, default=None,
                        help="observation scorecard overrides (the region stays the row's)")
    parser.add_argument("--export-field-set", default="surface", choices=("surface", "full"))
    from .grib2_door import add_argument as add_grib2_argument
    add_grib2_argument(parser, more=" in the export stage. With --export-field-set full the pressure levels too")
    parser.add_argument("--chemistry-config", type=Path, default=None,
                        help="N-species chemistry transport configuration, forwarded to forecast")
    from .forecast_flags import add_forecast_arg
    add_forecast_arg(parser)
    parser.add_argument("--wind-farms", default=None, metavar="uswtdb|TABLE|off",
                        help="opt-in Fitch turbine drag and TKE")
    parser.add_argument("--table", type=Path, default=None, help="alternative table (tests)")
    from .products_door import add_label_arguments

    add_label_arguments(parser)
    from .global_cycle import add_cycle_arguments
    from .global_ensemble import add_ensemble_arguments

    add_cycle_arguments(parser)
    add_ensemble_arguments(parser)


def add_global_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "global", help="one command: global mesh, native static, init, forecast, products, export (and --score)",
        description=__doc__.split("\n\n")[0])
    _add_common(parser)
    parser.add_argument("--stage", default="all", choices=("plan", "all", *STAGES),
                        help="plan prints the run plan; all (default) runs every stage in order, score only with --score")
    parser.add_argument("--score", action="store_true",
                        help="after the other stages, compare the run with radiosondes, stations, radar rain and the GFS "
                             "and IFS forecasts, inside this command. It says first what it downloads (about 3 GB for a "
                             "24 h run with hourly history) and stops when the disk is short. --stage score does it for a finished run")
    parser.add_argument("--skip", action="append", default=[], metavar="STAGE",
                        help="leave one stage out of 'all', repeatable; ensemble-products leaves out the maps of "
                             "the ensemble (mean, spread, chance) that a run with --members ends with")
    parser.add_argument("--rebuild-init", action="store_true", help="rebuild the init even when present")
    parser.add_argument("--list", action="store_true", help="print the rows and exit")
    parser.add_argument("--json", action="store_true", help="with --list, print JSON")
    parser.set_defaults(handler=run_global)


def run_sources(args: argparse.Namespace) -> int:
    """What a workspace can offer: every init source and every global row."""

    from .init_sources import load_table as load_sources

    sources = load_sources(None)
    table = load_table(args.table)
    value = {
        "schema": "gpuwm-hex.sources/v1",
        "init_sources": [{"id": row["id"], "display_name": row.get("display_name"),
                          "aliases": row.get("aliases", []), "role": row.get("role"),
                          "status": row.get("status", "runnable"),
                          "coverage": row.get("coverage", "global"),
                          "members": bool(row.get("members"))} for row in sources["sources"]],
        "global_rows": [{"id": row["id"], "mesh": row["mesh"], "cells": table["meshes"][row["mesh"]]["cells"],
                         "nominal_dx_m": table["meshes"][row["mesh"]]["nominal_dx_m"],
                         "physics": row["physics"], "plain_run_suite": plain_run_suite(table, row),
                         "hours": row.get("hours"), "about": row.get("about")}
                        for row in table["rows"]],
        "physics_rows": {name: physics.get("about") for name, physics in table["physics"].items()},
    }
    if args.json:
        print(json.dumps(value, indent=2))
    else:
        for row in value["init_sources"]:
            print(f"source  {row['id']:10s} {row['status']:9s} {row['coverage']:12s} {row['display_name']}")
        for row in value["global_rows"]:
            print(f"global  {row['id']:24s} {row['mesh']:12s} physics={row['plain_run_suite']}")
    return 0


def add_sources_parser(commands: Any) -> None:
    parser = commands.add_parser("sources", help="list init sources and global rows (--json for machines)")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--table", type=Path, default=None, help="alternative global table (tests)")
    parser.set_defaults(handler=run_sources)


def add_run_plan_parser(commands: Any) -> None:
    parser = commands.add_parser(
        "run-plan", help="print a global row's run plan as JSON (paths, commands, card estimate) and exit")
    _add_common(parser)
    parser.set_defaults(handler=run_plan_command, skip=[], rebuild_init=False, json=True)
