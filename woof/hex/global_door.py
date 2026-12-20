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


def _unstarted_aside(command, forecast: Path, status) -> Path | None:
    """A forecast folder left by an attempt that never wrote a frame or a checkpoint (refused before its start, for
    memory or anything else) moves aside, so the same command can be run again; returns where it went, or None.

    THE BREAKAGE THIS PREVENTS (a fresh install of 0.7.5): after "Not enough GPU memory" the same `woof hex global`
    command in the same work folder exited 2 with "--out .../forecast exists": the refused attempt had left a folder
    holding only its receipt and timeline, and the door had no way past it but moving it by hand. A folder holding any
    history frame or checkpoint is a forecast's output and is never moved: the door refuses once, naming the folder, its
    physics initialization and --restart-from (before, two stops in the forecast door's words)."""
    import datetime as _dt
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    init_prefix = forecast.name + ".physics-init.nc"
    if any(a == "--restart-from" or str(a).startswith("--restart-from=") for a in command):
        return None
    if not forecast.is_dir():
        # An attempt stopped after its physics initialization and before its folder: the forecast door would refuse
        # "physics initialization destination already exists" with nothing to show for it. Moved aside, not deleted.
        orphans = sorted(forecast.parent.glob(init_prefix + "*")) if forecast.parent.is_dir() else []
        for sib in orphans:
            sib.rename(sib.with_name(forecast.name + ".unstarted-" + stamp + sib.name[len(forecast.name):]))
        if orphans:
            status.note(f"an earlier attempt's physics initialization with no forecast folder moved aside: "
                        f"{', '.join(p.name for p in orphans)}")
            print(f"woof hex global: an earlier attempt's {init_prefix} had no {forecast.name}/ beside it; moved to "
                  f"{forecast.name}.unstarted-{stamp}.physics-init.nc so this run can start", file=sys.stderr,
                  flush=True)
        return None
    if any(forecast.glob("*.nc")) or any(forecast.glob("*.pkl")) or any(forecast.glob("*.nc.part")):
        # A started attempt's output is never moved. Before, the same command stopped twice in the forecast door's
        # words ("--out ... exists" with no --out given, then "physics initialization destination already exists")
        # and the user had to find both paths; one refusal now names them and the two ways on.
        siblings = sorted(forecast.parent.glob(init_prefix + "*"))
        checkpoints = sorted(forecast.glob("*.pkl"))
        paths = ", ".join(str(p) for p in [forecast, *siblings])
        resume = (f"continue it from its last checkpoint with --forecast-arg=--restart-from={checkpoints[-1]}"
                  if checkpoints else "it wrote no checkpoint, so it cannot be continued")
        raise GlobalDoorError(
            f"an earlier forecast in this work folder already wrote frames or checkpoints (it finished, or was stopped "
            f"part-way): {paths}. Its output is not moved: {resume}; or move {'these' if siblings else 'it'} aside "
            "(or pass another --work-dir) to run it again from the start")
    aside = forecast.with_name(forecast.name + ".unstarted-" + stamp)
    forecast.rename(aside)
    # the attempt's physics initialization beside it too, which a new attempt would refuse to overwrite
    for sib in sorted(forecast.parent.glob(init_prefix + "*")):
        sib.rename(sib.with_name(aside.name + sib.name[len(forecast.name):]))
    status.note(f"the earlier attempt's folder held no frame or checkpoint (it never started): moved to {aside}")
    print(f"woof hex global: the earlier attempt's {forecast.name}/ held no frame or checkpoint (it never started); "
          f"moved to {aside.name}/ so this run can start", file=sys.stderr, flush=True)
    return aside


def _resume_aside(command, forecast: Path, status) -> list:
    """A resumed forecast (``--restart-from``) writes a fresh output root, as every forecast does; the previous
    root, which holds the checkpoint, moves aside first and the checkpoint path follows it.

    THE BREAKAGE THIS PREVENTS (1 Dec 2026): resuming a global row from its own checkpoint was refused
    ("output root must be absent"), because the checkpoint lives inside <work>/forecast; and calling the forecast
    door directly could not name the global row's mesh."""
    command = [str(a) for a in command]
    flags = [i for i, a in enumerate(command) if a == "--restart-from" or a.startswith("--restart-from=")]
    if not flags or not forecast.exists():
        return command
    _wait_for_followers(forecast, status)
    import datetime as _dt
    aside = forecast.with_name(forecast.name + ".resumed-from-" + _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    forecast.rename(aside)
    # Move sibling <out>.physics-init.nc* files aside too so the resumed segment's physics init
    # does not refuse with "physics initialization destination already exists".
    init_prefix = forecast.name + ".physics-init.nc"
    for sib in sorted(forecast.parent.glob(init_prefix + "*")):
        sib.rename(sib.with_name(aside.name + sib.name[len(forecast.name):]))
    out = []
    rewrite_next = False

    def _moved(value: str) -> str | None:
        # A relative path is read from the working directory, as the forecast door reads it (1 Dec 2026: a relative
        # RUN/forecast/checkpoint...pkl was left as given and named a file the move had just taken away).
        path = Path(value)
        whole = path if path.is_absolute() else Path.cwd() / path
        whole = Path(os.path.normpath(whole))
        root = Path(os.path.normpath(forecast))
        if whole == root or root in whole.parents:
            return str(aside / whole.relative_to(root))
        return None

    for a in command:
        if rewrite_next:
            moved = _moved(a)
            if moved is not None:
                a = moved
            out.append(a)
            rewrite_next = False
        elif a == "--restart-from":
            out.append(a)
            rewrite_next = True
        elif a.startswith("--restart-from="):
            value = a[len("--restart-from="):]
            moved = _moved(value)
            if moved is not None:
                value = moved
            out.append("--restart-from=" + value)
        else:
            out.append(a)
    status.note(f"resume: the previous forecast root moved to {aside}; the checkpoint is read from there")
    return out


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
    from .physics_default import init_producer
    suite = forecast_arg_physics(forecast_args).get("suite")
    if not suite or not init_producer(suite):
        return []
    return ["--physics-suite", suite, *(["--geog", str(Path(geog).expanduser().absolute())] if geog else [])]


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
            f"--physics-row {physics_row} and --forecast-arg "
            + (f"--physics-suite {suite}" if suite is not None else f"--physics-namelist {namelist}")
            + " both name the run's physics; give one")
    if suite is None:
        return "namelist", {
            "about": f"The physics of MPAS namelist {namelist} (--forecast-arg=--physics-namelist): its "
                     "config_physics_suite and scheme selectors, resolved by the forecast door, whose receipt "
                     "records the suite it ran.",
            "overrides": {}, "namelist": namelist, "selectors": {}}
    from .physics_suites import load_table as load_suites, mpas_suite_names, recordable_suite_names, suite_row

    if suite not in recordable_suite_names():
        raise GlobalDoorError(f"--forecast-arg --physics-suite {suite!r} names no suite "
                              f"(suites: {', '.join(recordable_suite_names())})")
    if suite in mpas_suite_names():
        selectors = dict(load_suites()["mpas_suites"]["suites"][suite])
        about = (f"MPAS-A's own {suite} suite (--forecast-arg=--physics-suite), resolved by the forecast door "
                 "as MPAS resolves it: " + ", ".join(f"{key}={value}" for key, value in selectors.items()) + ".")
    else:
        hex_row = suite_row(suite)
        selectors = dict(hex_row.get("selectors") or {})
        about = f"The hex {suite} suite (--forecast-arg=--physics-suite): {hex_row.get('describes', '')}".rstrip(": ")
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
    except (ImportError, AttributeError):
        pass
    try:
        # An engine that carries the fix of a microphysics long-step defect names it here
        # (microphysics_step_cap); gpuwm 2.9.13 publishes no such table.
        from woof.checkpoint_identity import MICROPHYSICS_ALGORITHM_IDENTITIES
        found.update(str(value) for value in MICROPHYSICS_ALGORITHM_IDENTITIES.values())
    except (ImportError, AttributeError):
        pass
    try:
        # TEMPO's inner time step on the column route (woof.core.tempo_substep, on by default): an engine
        # that sub-cycles TEMPO inside a long model step names tempo-arwen-column-long-step-v1, which
        # retires the mp_tempo rows of microphysics_step_caps.
        from woof.core.tempo_substep import LONG_STEP_IDENTITY
        found.add(str(LONG_STEP_IDENTITY))
    except (ImportError, AttributeError):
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
    radiation interval), unless the physics arm declares ``max_dt_seconds``. Then the largest step at
    or under that cap that divides the radiation interval, and the arm's measured reason with it.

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
                       f"own {mesh_dt:g} s, rounded down to divide the {float(radiation_seconds):g} s radiation interval")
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
    microphysics has no inner-step row (``microphysics_step_caps`` ``inner_step_seconds``).

    On an engine that names the row's ``semi_lagrangian.engine_identity`` (woof.core.tempo_substep), a step
    above ``semi_lagrangian.above_seconds`` (150 s) takes TEMPO's semi-Lagrangian sedimentation (the GFS
    ``sedi_semi``, Juang and Hong 2010) and ``max(nint(dt / inner), 1)`` calls, ``inner`` the table's
    ``semi_lagrangian.inner_step_seconds`` (300 s, the GFS ``dt_inner``): one call up to 449 s.  The door
    hands the engine ``tempo_sedi_semi=1``, ``tempo_decfl`` and ``tempo_inner_seconds`` (the words the caller
    did not give) in ``pass_words``.  ``--physics tempo_sedi_semi=0`` keeps the explicit sedimentation, whose
    long step is ``ceil(dt / 150)`` calls (the inner-step workaround of 1 Dec 2026, a fallback by hand); an
    older engine without the identity gets that fallback.  A step at or under 150 s with no word passes
    nothing: every step the old cap allowed is the one explicit call it always was."""
    import math

    scheme = str(selectors.get("config_microp_scheme", "") or "")
    table = load_table() if table is None else table
    row = (table.get("microphysics_step_caps") or {}).get(scheme)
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
        source = "data/global-runs.v1.json microphysics_step_caps"
    return {"scheme": scheme, "inner_seconds": inner, "calls_per_step": calls, "call_seconds": step / calls,
            "step_seconds": step, "source": source, "word": INNER_STEP_WORD, "sedimentation": sedimentation,
            "decfl": decfl, "pass_words": words, "pass_to_engine": bool(words)}


def microphysics_step_cap(dt_selection: Mapping[str, Any], selectors: Mapping[str, Any], *,
                          radiation_seconds: float, route: str = "arwen",
                          engine: frozenset[str] | set[str] | None = None,
                          table: Mapping[str, Any] | None = None,
                          long_default: bool = True,
                          profile: str | None = None) -> dict[str, Any]:
    """The WOOF-ArWen route's step under the picked microphysics' long-step cap (``microphysics_step_caps`` in
    data/global-runs.v1.json).

    ``profile`` ``gfs_v17`` (the suite's ``tempo_profile``) is not capped, default step or explicit: GFS v17's
    TEMPO runs the GFS driver's own rule (:func:`_gfs_v17_inner_step`: TEMPO's semi-Lagrangian sedimentation,
    dt_inner = the model step), not the explicit column the cap was measured on.  gfs_v17 ran 6 h at 360 s on
    the 60 km mesh and 24 h at 720 s on the 120 km mesh with no non-finite value.  The selection carries
    ``microphysics_cap_exempt`` saying so.

    ``long_default`` False keeps the cap on a DEFAULT step (mesh, row or another arm's cap) even on an engine
    that retires it; an explicit longer step still runs as given there.  The forecast door passes False for
    every suite but gfs_v17: decided 1 Dec 2026 06:00Z, no existing suite's default step moves (tempo_edmf
    stays at 150 s at 60 km), and the long step by default belongs to gfs_v17.

    THE BREAKAGE THIS PREVENTS (hex 0.5.0, after the ArWen-route microphysics picks of WOOF run
    the recorded run, 2026-11-09): TEMPO picked over arwen_mpas_column on the 120 km globe ran at the
    mesh's own 600 s step, held 0.90 kg/kg of rain water and 74 dBZ by +30 min and stopped at 2400 s on a
    non-finite density; at 300 s it still grew (0.16 kg/kg at +1 h); at 150 s it stayed bounded.  A DEFAULT
    step (the mesh's, the row's, or another arm's cap) above the scheme's cap takes the cap; an EXPLICIT step
    above it (``--dt`` or a namelist ``config_dt``) is refused by name, because that run would stop or draw
    rain that is not there.  Only the WOOF-ArWen route is capped: MPAS-A's own suites run TEMPO on the MPAS route,
    which sub-steps microphysics itself.  The cap dies with its defect: an engine that publishes every
    identity in the row's ``max_dt_retired_by_engine`` (:func:`engine_identities`) runs the step as given.
    An engine carrying woof.core.tempo_substep (tempo-arwen-column-long-step-v1) sub-cycles TEMPO inside
    the long step by default (:func:`microphysics_inner_step`), so with it the cap never binds; it binds
    only an older engine, which still calls TEMPO once over the whole step."""
    from .mpas_defaults import SECONDS_PER_KM, default_dt_seconds

    selection = dict(dt_selection)
    scheme = str(selectors.get("config_microp_scheme", "") or "")
    table = load_table() if table is None else table
    arm = (table.get("microphysics_step_caps") or {}).get(scheme)
    if not isinstance(arm, Mapping) or route not in (arm.get("routes") or ()):
        return selection
    cap = float(arm["max_dt_seconds"])
    step = float(selection["dt_seconds"])
    if step <= cap:
        return selection
    if profile == GFS_V17_PROFILE:
        selection["microphysics_cap_exempt"] = {
            "scheme": scheme, "cap_seconds": cap, "profile": GFS_V17_PROFILE,
            "why": "TEMPO as GFS v17 runs it: semi-Lagrangian sedimentation, dt_inner = the model step"}
        return selection
    required = sorted(str(value) for value in arm.get("max_dt_retired_by_engine") or ())
    engine = engine_identities() if engine is None else engine
    default_step = selection.get("source") in ("mesh", "row", "physics cap")
    if required and set(required) <= set(engine) and (long_default or not default_step):
        selection["microphysics_cap_retired"] = {"scheme": scheme, "cap_seconds": cap,
                                                 "engine_identities": required}
        return selection
    lacks = sorted(set(required) - set(engine))
    if not default_step and "inner_step_seconds" in arm:
        # 0.7.3: an EXPLICIT step above the cap runs; microphysics_inner_step then plans TEMPO's calls inside it (the
        # semi-Lagrangian sedimentation where the engine has it, else ceil(dt / 150) explicit calls, the case measured
        # bounded on 1 Dec 2026), and says so in one line.  Until 0.7.3 it was refused unless the engine published
        # tempo-arwen-column-long-step-v1, which no engine release publishes, so the refusal never lifted.  The 150 s
        # DEFAULT cap (the 1 Dec decision on default steps) stays.
        selection["microphysics_cap_explicit"] = {"scheme": scheme, "cap_seconds": cap, "step_seconds": step,
                                                  "engine_lacks": lacks}
        print(f"woof hex: {scheme} on the WOOF-ArWen route at an explicit {step:g} s step, above its {cap:g} s cap: "
              "TEMPO is sub-stepped inside it (see the inner-step line)", flush=True)
        return selection
    if not default_step:
        raise GlobalDoorError(
            f"{scheme} on the WOOF-ArWen route at a {step:g} s step: TEMPO picked over a WOOF-ArWen-route suite goes "
            f"non-physical above {cap:g} s on this engine (120 km globe: stopped at 600 s, rain water still "
            f"growing at 300 s, bounded at 150 s; data/global-runs.v1.json microphysics_step_caps)"
            + (f"; this engine lacks {', '.join(lacks)}" if lacks else "")
            + f".  Give --dt {cap:g} or less, leave --dt out to take the capped default, or run an MPAS-A "
              "suite that carries TEMPO (hrrrv5) on the MPAS route")
    capped = default_dt_seconds(cap * 1000.0 / SECONDS_PER_KM, radiation_seconds=float(radiation_seconds))
    capped.update(source="physics cap", mesh_dt_seconds=float(selection.get("mesh_dt_seconds", step)),
                  cap_seconds=cap, arm=f"microphysics {scheme}", why=arm.get("max_dt_why"),
                  rule=(f"the {scheme} microphysics cap of {cap:g} s on the WOOF-ArWen route (data/global-runs.v1.json "
                        f"microphysics_step_caps) under the {step:g} s default, rounded down to divide the "
                        f"{float(radiation_seconds):g} s radiation interval"))
    if selection.get("source") == "physics cap":
        capped["under_arm"] = {"arm": selection.get("arm"), "cap_seconds": selection.get("cap_seconds")}
    if lacks:
        capped["engine_lacks"] = lacks
    return capped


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
    try:
        out = subprocess.run([*__import__('woof.gpu_smi', fromlist=['command']).command(), f"--query-gpu=index,uuid,{field}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    if out.returncode != 0:
        return []
    cards, uuids = {}, {}
    for line in out.stdout.splitlines():
        try:
            index, uuid, mib = (part.strip() for part in line.split(","))
            cards[int(index)] = int(float(mib)) * 1024 * 1024
            uuids[uuid] = int(index)
        except ValueError:
            continue
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        chosen = []
        for token in visible.split(","):
            token = token.strip()
            if token.isdigit() and int(token) in cards:
                chosen.append(cards[int(token)])
            elif token.startswith("GPU-"):
                matching = [index for uuid, index in uuids.items() if uuid.startswith(token)]
                if len(matching) == 1:
                    chosen.append(cards[matching[0]])
        return chosen
    return [cards[key] for key in sorted(cards)]


def one_card_visible(device: str) -> str:
    """The CUDA_VISIBLE_DEVICES token for ``--devices N`` (one card): ordinal N of the cards this process may
    use (a card queue's grant, else CUDA_VISIBLE_DEVICES), or N itself when neither names any."""

    from . import card_queue
    visible = card_queue.granted() or [t.strip() for t in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
                                       if t.strip()]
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
                  levels: int = 55) -> dict[str, Any]:
    """The card count for this mesh on this host.

    ``suite``: a named MPAS suite (the MPAS suite route) is priced by the rank ledger at each visible card's free
    memory (:func:`mpas_cards_needed`), and the plan says how many cards to name with ``--devices``: without it that
    route runs one card.  Otherwise the forecast door's own card-count row (device_admission.select_card_count)."""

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
        count = need["cards_needed"]
        return {"selected_cards": count, "mpas": need, "card_free_mib": [round(m / 1048576) for m in free],
                "basis": ((f"the rank ledger: {count} card{'s' if count != 1 else ''} hold the largest rank at the "
                           f"visible cards' free memory" + ("; name them with --devices (without it the MPAS "
                                                             "suite route runs one card)" if count > 1 else ""))
                          if count else
                          f"the rank ledger: no count up to {len(free)} visible cards holds the largest rank")}
    memory = _visible_cards()
    if not memory:
        return {"selected_cards": None,
                "basis": "no card visible to nvidia-smi on this host; the forecast door decides at bind"}
    try:
        from .device_admission import select_card_count
        policy = select_card_count(int(cells), min(memory), len(memory))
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
    try:
        out = subprocess.run([*__import__('woof.gpu_smi', fromlist=['command']).command(), "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()] if out.returncode == 0 else []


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
        refusal = step_refusal(float(explicit_dt), window_s, radiation_seconds, flag="--forecast-arg=--dt")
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
                       engine: frozenset[str] | set[str] | None = None) -> dict[str, Any] | None:
    """The fixed step the forecast door runs for these forecast flags on a mesh of ``nominal_dx_m``, or None when
    the flags do not resolve (the forecast door then refuses them in its own words).

    The forecast door's own chain (woof.hex.forecast_door.resolve_request), read from the same flags: the explicit
    ``--dt`` or the namelist's config_dt, else the mesh's step at the run's radiation interval (``--radiation-seconds``,
    the namelist's, the suite row's, else 1800 s); a default step under the YSU / Grell-Freitas arm cap
    (:func:`default_step_cap`, on the selectors of the resolved suite, or of the engine's column suite on the legacy
    road, where ``--convection gf`` takes the morrison arm's); then, for a suite that is not an MPAS-A suite, the
    microphysics long-step cap (:func:`microphysics_step_cap`: TEMPO's 150 s default cap, which gfs_v17's
    tempo_profile is exempt from).  Full-step local time stepping moves the step onto its class clock with the
    history interval as one of its events, so the fixed step is the one a history interval must divide.

    THE BREAKAGE THIS PREVENTS (gfs_v17 open item 7, 30 Nov 2026, and the rest of it found 8 Dec 2026): the global
    door checked a history interval against the step it computed itself, which knew only the YSU arm cap and the
    radiation interval.  ``--forecast-arg=--physics-suite=tempo_edmf`` on the 60 km globe runs at 150 s, and the
    global door checked 360 s: ``--history-every-minutes 6`` was admitted, the init ran, and the forecast door then
    refused 360 s as "not a whole number of 150 s steps"; ``--history-every-minutes 5`` (two 150 s steps) was refused
    before any stage for not dividing 360 s.  The same held for rrfs_v2_tempo_candidate, for TEMPO picked with
    ``--physics config_microp_scheme=mp_tempo``, and for ``--convection gf`` on an MPAS row (300 s, not 360 s)."""
    import argparse as _argparse
    import contextlib
    import io

    from .forecast_door import (_CONVECTION_SPELLING, _command_line_overrides, add_forecast_arguments,
                                default_step_selectors, resolve_schedule)
    from .mpas_defaults import DEFAULT_RADIATION_SECONDS, resolve_dt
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
            # with --convection, and no microphysics cap.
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
            name, _kind, selectors, _origins, suite_row_ = _starting_point(suite, mesh_name)
            keys = tuple(load_suites()["selector_keys"])
            aliases = engine_selector_aliases()
            for key, value in overrides.items():
                if key in keys or key in aliases:
                    text = str(value).strip()
                    if text != "suite":
                        selectors[key if key in keys else aliases[key]] = text
            profile = (overrides[PROFILE_WORD] if PROFILE_WORD in overrides
                       else ((suite_row_ or {}).get("settings") or {}).get(PROFILE_WORD))
            if radiation is None:
                radiation = suite_radiation_seconds(name)
        radiation = float(radiation) if radiation is not None else float(DEFAULT_RADIATION_SECONDS)
        schedule_dt = resolve_schedule(arguments, imported)["dt"]
        selection = resolve_dt(getattr(arguments, "dt", None) if schedule_dt is None else schedule_dt,
                               nominal_dx_m=float(nominal_dx_m), row_dt_seconds=None, radiation_seconds=radiation)
        if schedule_dt is not None:
            selection["source"] = "namelist"
        if selection.get("source") == "mesh":
            selection = default_step_cap(selection, selectors, radiation_seconds=radiation, engine=engine,
                                         table=table)
        if not legacy and name not in mpas_suite_names():
            long_default = str(profile) == GFS_V17_PROFILE
            with contextlib.redirect_stdout(io.StringIO()):
                selection = microphysics_step_cap(selection, selectors, radiation_seconds=radiation,
                                                  engine=engine, table=table, long_default=long_default,
                                                  profile=GFS_V17_PROFILE if long_default else None)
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


#: --forecast-arg flags under which gfs_v17 is refused by name (woof.hex.gfs_v17_lts): a plain run naming them keeps
#: the mesh's suite instead of being turned into a refused run.
_GFS_V17_REFUSED_FLAGS = ("--local-timestep", "--fullstep-local-timestep")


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
DEFAULT_SUITE_DOORS = {"global": "--forecast-arg=--physics-suite=", "mesh-plan": "--physics-suite "}


def generated_source(source: str) -> bool:
    """Whether ``source`` is a generated (earth2-*) row: its init is a model's forecast (``generation``)."""
    from .gfs_v17_builder import table_rows

    return bool((table_rows().get(str(source)) or {}).get("generation"))


def global_default_suite(args: argparse.Namespace, physics: Mapping[str, Any], mesh: Mapping[str, Any],
                         row: Mapping[str, Any] | None = None, *, source: str | None = None,
                         earlier: Sequence[str] = ()) -> str | None:
    """Pick gfs_v17 for a plain global run from every source whose gfs_v17 start exists; say which suite and why.

    A plain run names no physics: no suite, namelist or physics option in --forecast-arg, no --physics-row, and a row
    whose physics names no overrides.  It runs gfs_v17 (added to --forecast-arg as --physics-suite=gfs_v17, so it
    takes exactly the path of a run that names it) when the source has a gfs_v17 start: gfs and gfs-rrfs hand the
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
    if door not in DEFAULT_SUITE_DOORS or (door == "mesh-plan" and not getattr(args, "global_mesh", False)):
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
    asked = DEFAULT_SUITE_DOORS[door] + mesh_suite + "".join(f" --forecast-arg={flag}" for flag in others
                                                             if not flag.startswith("--physics-mode="))
    source = str(getattr(args, "source", "gfs") or "gfs") if source is None else str(source)
    flags = [str(a).split("=", 1)[0] for a in (args.forecast_arg or ())]
    refused = next((f for f in _GFS_V17_REFUSED_FLAGS if f in flags), None)
    bound_radiation = _row_vertical_radiation(row)
    why = None
    if physics.get("route") != "mpas":
        # A row that declares its own arm (global-120km-high-top: physics=arwen) runs that arm's suite.
        why = f"the row declares the {physics.get('route')} arm, so it runs that arm's suite"
    elif bound_radiation:
        why = (f"the row's vertical declaration binds radiation {bound_radiation} at run time, which gfs_v17 does not "
               "take")
    elif refused:
        why = f"gfs_v17 is refused by name with {refused} (local time stepping has no gfs_v17 wiring that has passed a run)"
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
    kept = "the mesh's default" if physics.get("route") == "mpas" else "the row's suite"
    words = f"woof hex {door}: physics {label}, {kept}; {why}."
    args.default_suite_words = {"suite": mesh_suite, "earlier": None, "line": words}
    print(words, file=sys.stderr, flush=True)
    return None


def _gfs_v17_precision_words(environ: Mapping[str, str] | None = None) -> str:
    """What the first line says about the column physics' precision: the one THIS run uses.

    THE BREAKAGE THIS PREVENTS (a fresh install of 0.7.5): with GPUWM_FWD_SPEED=1 set the first line still read "runs
    in binary64 unless GPUWM_FWD_SPEED=1", so it never said which one the run was using; only the admission lines
    named gfs_v17:binary32. Since 0.7.6 binary32 is the gfs_v17 default (turbo_controls.apply_gfs_v17_fast_default)."""
    from .device_admission import _switch_on
    from .turbo_controls import GFS_V17_FAST_DEFAULT_MARK
    env = os.environ if environ is None else environ
    if _switch_on(env.get("GPUWM_FWD_SPEED")) and _switch_on(env.get(GFS_V17_FAST_DEFAULT_MARK)):
        return ("This run's column physics is binary32, the gfs_v17 default (WOOF_HEX_GFS_V17_FAST_DEFAULT=0 or "
                "--numerics strict runs it in binary64).")
    if _switch_on(env.get("GPUWM_FWD_SPEED")):
        return ("This run's column physics is binary32 (GPUWM_FWD_SPEED=1: faster and with less card memory; values "
                "differ from binary64).")
    if _switch_on(env.get("WOOF_GFS_V17_FP32_POOL")):
        return "This run's GFS physics state is binary32 (WOOF_GFS_V17_FP32_POOL=1, experimental)."
    return ("This run's column physics is binary64 (WOOF_HEX_GFS_V17_FAST_DEFAULT=0, GPUWM_FWD_SPEED=0 or strict "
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
    named = forecast_arg_physics(args.forecast_arg)
    suite_arm = forecast_physics_arm(table, named, args.physics_row)
    # The hex default (2026-10-25): a row on the "mpas" arm with no suite named runs MPAS-A's own
    # suite for its mesh (woof.hex.physics_default), passed to the forecast door below as --physics-suite.  An
    # "arwen" arm with no overrides passes --physics-suite arwen_mpas_column (the ArWen route as it always ran).
    route_suite = None
    from .physics_default import names_physics
    if suite_arm is None and physics.get("route") == "mpas" and names_physics(args.forecast_arg):
        # --forecast-arg names an ArWen-route option (--physics KEY=VALUE, --convection, a backend row) with no
        # suite: the forecast door runs it on the ArWen suite, so the plan says so and takes that arm's step.
        row["physics"], physics = "arwen", dict(table["physics"]["arwen"])
    if suite_arm is None and physics.get("route") == "mpas":
        from .physics_default import default_suite, record as default_record

        route_suite = default_suite(float(mesh["nominal_dx_m"]))
        suite_arm = forecast_physics_arm(table, {"suite": route_suite}, None)
        suite_arm[1]["about"] = (f"MPAS-A's own {route_suite} suite on the MPAS route, the hex default for this mesh "
                                 "(data/profiles/physics-default.v1.json): " + suite_arm[1]["about"].split(": ", 1)[-1])
        suite_arm[1]["default"] = default_record(float(mesh["nominal_dx_m"]))
    elif (suite_arm is None and physics.get("route") == "arwen" and not physics.get("overrides")
          and not names_physics(args.forecast_arg)):
        from .physics_default import arwen_suite

        route_suite = arwen_suite()
    timing = _forecast_arg_timing(args.forecast_arg)
    from .mpas_defaults import DEFAULT_RADIATION_SECONDS, default_dt_seconds as _default_dt_seconds
    if timing["radiation_seconds"] is None and named.get("suite"):
        # The forecast door takes a suite row's own interval when none is named (physics_suites.suite_radiation_seconds).
        from .physics_suites import suite_radiation_seconds
        timing = {**timing, "radiation_seconds": suite_radiation_seconds(named["suite"])}
    rad_seconds = float(timing["radiation_seconds"]) if timing["radiation_seconds"] is not None else float(DEFAULT_RADIATION_SECONDS)
    if suite_arm is None:
        step = row_step(mesh, physics, engine=engine_identities())
        if timing["radiation_seconds"] is not None and not step.get("capped"):
            rad_dt = float(_default_dt_seconds(float(mesh["nominal_dx_m"]), radiation_seconds=rad_seconds)["dt_seconds"])
            step = {**step, "dt_seconds": rad_dt, "mesh_dt_seconds": rad_dt}
    else:
        # A named suite takes the step the forecast door gives that suite's selectors (with this run's
        # radiation interval, e.g. 720 s at 120 km for hourly radiation / gfs_v17 instead of 600 s at 1800 s).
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
    slot_refusal = forecast_args_slot_refusal(door_flags)
    if slot_refusal is not None:
        # The forecast door's own refusal, read before the mesh, the static and any download.
        raise GlobalDoorError(slot_refusal + " Nothing was built or downloaded.")
    physics["mode"] = named.get("mode") or "correct"
    physics["mode_source"] = ("--forecast-arg=--physics-mode" if named.get("mode")
                              else "the forecast door default (correct)")
    coupled_window = coupled_ocean_window(args.forecast_arg)
    if coupled_window is not None:
        step = coupled_ocean_step(step, coupled_window, explicit_dt=timing["dt"], radiation_seconds=rad_seconds)
        moved = step.get("coupled_ocean_window")
        if moved is not None and step.get("capped") and suite_arm is None:
            # This door hands the step to the forecast door as --dt, so the line is this door's; otherwise the
            # forecast door moves its own default step and prints the same line.
            print(f"woof hex global: timestep {moved['step_seconds']:g} s, under the {moved['default_step_seconds']:g}"
                  f" s default step: the coupled ocean exchanges every {coupled_window:g} s and the physics step "
                  f"must divide that window (and the {rad_seconds:g} s radiation interval); --forecast-arg=--dt="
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
                                   mesh_name=runtime_mesh_name(row["mesh"]), table=table)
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
    cadence = history_cadence(hours, args.history_every_minutes, int(row.get("history_every_minutes", 180)),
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
    from .init_sources import admit_cycle, require_engine_for

    require_engine_for(source_row)
    # Refused before the mesh, the static and any download: a cycle the publisher never posted or posted
    # without what the init needs (the row's cycles block).
    admit_cycle(source_row, _cycle(args.cycle))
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
        forecast_argv += ["--physics-suite", route_suite]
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
    from .products_door import label_argv

    # One case for the first look and the full pass. THE BREAKAGE THIS PREVENTS (parity run group 4, 2026-10-24):
    # the products door names a case from the forecast receipt's mesh binding, which the MPAS-physics route does not
    # write, so its full pass filed into x1.40962-<cycle> while the first look filed into hex-x1.40962-native-<cycle>:
    # the full pass could not skip the hours drawn live and every such hour was drawn twice, into two trees.
    case = f"{mesh_name}-{str(args.cycle).replace('-', '').replace('T', '')}"
    products_argv = ["products", str(forecast), "--out", str(work / "products"), "--case", case, *label_argv(args)]
    export_argv = ["export", str(forecast), "--out", str(work / "export"), "--window", "global",
                   "--field-set", args.export_field_set, "--overwrite"]
    score_config = work / "observation-scorecard.config.json"
    score_argv = ["score", str(forecast), "--config", str(score_config)]
    from .physics_suites import mpas_suite_names
    # The MPAS suite route's cards and lease come from the rank ledger its forecast door admits ranks with.
    mpas_suite = physics.get("suite") if suite_arm is not None and physics.get("suite") in mpas_suite_names() else None
    cards = card_estimate(mesh["cells"], args.devices, suite=mpas_suite, levels=spec.n_vert_levels)
    if selected_vertical and not args.devices and mpas_suite is None:
        cards = {"selected_cards": None,
                 "basis": "this vertical grid has no card-fit measurement; forecast admission must measure it"}
    cards["lease"] = (lease_estimate(grid, mesh["cells"], cards.get("selected_cards"), spec.n_vert_levels,
                                     mpas_suite)
                      if suite_arm is None or mpas_suite is not None else
                      {"vram_mib_per_card": None, "basis": "a named non-MPAS suite prices its own device memory"})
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
        "paths": {"work": str(work), "cache": str(cache), "grid": str(grid), "static": str(static),
                  "mesh_rows": str(rows_file), "vertical_spec": str(vertical), "init": str(init),
                  "forecast": str(forecast), "products": str(work / "products"),
                  "export": str(work / "export"), "score_config": str(score_config)},
        "static_argv": ["--grid", str(grid), "--out", str(static), *table["static"]["argv"],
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
        from .stochastic import member_number, member_options
        from .stochastic import object_options
        try:
            options = object_options(getattr(args, 'stochastic', None))
        except ValueError as error:
            raise GlobalDoorError(str(error)) from None
        if 'member' in options:
            raise GlobalDoorError('ensemble stochastic member identity comes from the source roster')
        seed = options.pop('seed', getattr(args, 'stochastic_seed', 53))
        for member in result['members']:
            identity = member['member'] if member['member'] is not None and not member['provenance']['lag_hours'] else member_number(member['run_id'])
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


def _static_receipt_matches(static: Path, receipt_path: Path, grid_sha: str, argv: Sequence[str]) -> bool:
    try:
        receipt = json.loads(receipt_path.with_name("global-static.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (static.is_file() and receipt.get("grid_sha256") == grid_sha
            and receipt.get("static_sha256") == sha256_file(static)
            and receipt.get("flags") == [a for a in argv if a.startswith("--native")])


def stage_static(value: Mapping[str, Any], status) -> dict[str, Any]:
    from . import engines

    paths = value["paths"]
    grid, static, rows_file = Path(paths["grid"]), Path(paths["static"]), Path(paths["mesh_rows"])
    argv = list(value["static_argv"])
    receipt_path = Path(argv[argv.index("--receipt") + 1])
    grid_sha = value["mesh"]["grid_sha256"]
    if not _static_receipt_matches(static, receipt_path, grid_sha, argv):
        status.stage("static")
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
            "flags": [a for a in argv if a.startswith("--native")], "grid_sha256": grid_sha,
            "static_sha256": sha256_file(static), "seconds": round(time.monotonic() - started, 1),
        }, indent=2) + "\n", encoding="utf-8")
    else:
        status.skip("static", f"the cache holds {static.name}, built natively from grid "
                              f"{grid_sha[:16]} (global-static.json)")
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
    _register(value, grid, static, rows_file, receipt_path)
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
            and int(receipt.get("lead_hours") or 0) == int(value.get("lead_hours") or 0))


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


def _stage_list(args: argparse.Namespace) -> list[str]:
    if args.stage == "all":
        chosen = list(STAGES)
    else:
        chosen = [args.stage]
    skip = set(args.skip or [])
    unknown = skip - set(STAGES)
    if unknown:
        raise GlobalDoorError(f"--skip {sorted(unknown)} names no stage (stages: {', '.join(STAGES)})")
    return [stage for stage in chosen if stage not in skip]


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
    try:
        fd.require_admitted(verdict)
    except MpasPortError as error:
        words = str(error)
    else:
        return None
    return words.replace("Forecast has not started.", "Refused before the mesh, the static and any download; "
                                                      "nothing was built or downloaded.")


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
    resolution = resolve_cycle_argument(args, say=lambda text: print(f"[global] {text}", flush=True),
                                        wait=args.stage != "plan")
    value = plan(args)
    from .init_sources import require_icon_ruc_engine
    require_icon_ruc_engine(getattr(args, "source", None),
                            value["physics"].get("suite") or named_forecast_suite(getattr(args, "forecast_arg", None) or ()))
    from .convective_ice import require_forecast_args
    require_forecast_args(getattr(args, "forecast_arg", None) or (), value["physics"].get("overrides"))
    if resolution is not None:
        value["cycle_resolution"] = resolution
    if percentile_maps:
        value["stages"] = [*value["stages"], "ensemble-products"]
    if args.stage == "plan":
        print(json.dumps(value, indent=2))
        return 0
    work = Path(value["paths"]["work"])
    work.mkdir(parents=True, exist_ok=True)
    (work / "global-plan.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    stages = _stage_list(args)
    status = StatusWriter(work, "global", stages=(*stages, "ensemble-products") if percentile_maps else tuple(stages),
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
    env = {"WOOF_HEX_MESH_ROWS": rows_env}
    if value.get("forecast_device") is not None:
        env["CUDA_VISIBLE_DEVICES"] = one_card_visible(str(value["forecast_device"]))
    # ONE scorer per run. The forecast door queues the automatic scorer when the forecast ends; it
    # reads WOOF_HEX_OBSERVATION_CONFIG, so it scores with this row's config (the whole globe), and
    # the score stage below joins it instead of scoring the run a second time. Before this the hook
    # never saw the row's config (it scored the CONUS default) and the stage then scored the globe again,
    # over 30 min of single-process scoring per 24 h run (hex global on 1-2 cards, 2026-10-16).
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
        # --skip score: the forecast door queues no automatic scorer either (observation_scorecard.SCORING_ENV).
        env["WOOF_HEX_OBSERVATION_SCORING"] = "off"
    if "forecast" in stages:
        # gfs_v17 takes its binary32 default (turbo_controls.apply_gfs_v17_fast_default) before the card is priced
        # below and before the forecast stage reads any switch, also when the suite was named in --forecast-arg.
        from .turbo_controls import apply_gfs_v17_fast_default
        apply_gfs_v17_fast_default(_last_flag([str(item) for item in value["commands"]["forecast"]], "--physics-suite"))
    try:
        early = forecast_memory_refusal(value) if "forecast" in stages and not value.get("members") else None
        if early is not None:
            raise GlobalDoorError(early)
        from .static_cache import door_geography_cycle_refusal
        geography_cycle = door_geography_cycle_refusal(getattr(args, "geog", None))
        if geography_cycle:
            # Read before any stage, so the log, status.json and the receipt carry the words (static_cache
            # .geography_cycle_refusal says what this prevents).
            raise GlobalDoorError(geography_cycle)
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
            ensemble = run_ensemble(value, args, [s for s in stages if s not in ("mesh", "static")], status, env)
            receipt["stages"].update(ensemble["stages"])
            receipt["ensemble"] = str(work / "ensemble.json")
            maps = ensemble["stages"].get("ensemble-products") if percentile_maps else None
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
            if maps is not None:
                print(f"[global] ensemble maps in {work / 'ensemble-products'}; percentiles "
                      f"{maps.get('percentiles') or 'not recorded'}", flush=True)
            return 0
        live_receipt = None  # the first look's live-frames.json: the products pass skips the hours it rendered
        scoring = None       # door_scorecard's answer: the last line says whether the scorer has finished
        for name in stages:
            started = time.monotonic()
            if name == "mesh":
                result = stage_mesh(value, status)
            elif name == "static":
                result = stage_static(value, status)
            else:
                if name == "init" and _init_matches(value) and not args.rebuild_init:
                    status.skip("init", f"{value['paths']['init']} already holds {value['source']} {value['cycle']}")
                    receipt["stages"][name] = {"skipped": True}
                    continue
                if name == "score":
                    from .observation_scorecard import door_scorecard
                    joined = scoring = door_scorecard(value["paths"]["forecast"], score_config)
                    if joined is not None:
                        status.skip("score", joined["note"])
                        receipt["stages"][name] = {**joined, "seconds": round(time.monotonic() - started, 1)}
                        continue
                status.stage(name, eta_s=(value["wall_estimate"] or {}).get("seconds") if name == "forecast" else None)
                status.note("woof hex " + " ".join(value["commands"][name]))
                look = None
                if name == "forecast" and "products" in stages:
                    # The f000 maps the moment the first frame is written, not after the whole forecast (first_look.py).
                    from .first_look import FirstLook
                    paths = value["paths"]
                    # The full pass's labels too, so its pictures replace the first look's in place.
                    products_command = [str(a) for a in value["commands"]["products"]]
                    labels = [a for flag in ("--model-label", "--brand") if flag in products_command
                              for a in (flag, products_command[products_command.index(flag) + 1])]
                    look = FirstLook(Path(paths["forecast"]), grid=paths["grid"], init=paths["init"],
                                     start_time=value["start_time"], out=paths["products"], extra=labels,
                                     case=value["case"])
                    look.start()
                command = value["commands"][name]
                if name == "forecast":
                    _unstarted_aside(command, Path(value["paths"]["forecast"]), status)
                    command = _resume_aside(command, Path(value["paths"]["forecast"]), status)
                if name == "products" and live_receipt is not None:
                    command = [*command, "--live-frames", str(live_receipt)]
                # A door that refuses by name writes its words here (cli.REFUSAL_FILE_ENV), so a stage's refusal is
                # recorded as refused, not failed (docs/global-door.md).  THE BREAKAGE THIS PREVENTS (woof hex 0.7.6
                # user walk, 8 Dec 2026, one 16 GB card): the forecast stage's memory refusal (exit 2 in its own
                # process) was written to status.json as "the forecast stage exited 2", state failed.
                from .cli import REFUSAL_FILE_ENV
                refusal_file = Path(work) / f"{name}-refusal.txt"
                refusal_file.unlink(missing_ok=True)
                rc = _run_door(command, {**env, REFUSAL_FILE_ENV: str(refusal_file)})
                result = {"returncode": rc}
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
                if name == "forecast" and rc == 0:
                    if "score" in stages:
                        from .observation_scorecard import door_scorecard
                        result["observation_scoring"] = scoring = door_scorecard(value["paths"]["forecast"], score_config)
                if rc != 0:
                    receipt["stages"][name] = {**result, "seconds": round(time.monotonic() - started, 1)}
                    refusal = refusal_file.read_text(encoding="utf-8").strip() if refusal_file.is_file() else ""
                    if refusal:
                        receipt["stages"][name]["refused"] = refusal
                        receipt["refused"] = refusal
                        status.refused(f"the {name} stage refused: {refusal}")
                    else:
                        status.failed(f"the {name} stage exited {rc}")
                    _write_receipt(work, receipt)
                    return rc
            receipt["stages"][name] = {**result, "seconds": round(time.monotonic() - started, 1)}
        from .observation_scorecard import say_scoring, stages_done_text
        status.done(f"{value['row']['id']} {value['cycle']}: {stages_done_text(stages, scoring)}")
        _write_receipt(work, receipt)
        say_scoring("global", stages, scoring)   # the terminal's last line: still running, or the scorecard's status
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
    parser.add_argument("--devices", default=None, metavar="D0,D1,...",
                        help="cards to run on (default: the forecast door's own count for this mesh); one card "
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
    parser.add_argument("--chemistry-config", type=Path, default=None,
                        help="N-species chemistry transport configuration, forwarded to forecast")
    parser.add_argument("--forecast-arg", action="append", default=[], metavar="ARG",
                        help="one extra forecast-door argument, repeatable (e.g. --forecast-arg=--checkpoint-hours=6)")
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
        "global", help="one command: global mesh, native static, init, forecast, products, export, score",
        description=__doc__.split("\n\n")[0])
    _add_common(parser)
    parser.add_argument("--stage", default="all", choices=("plan", "all", *STAGES),
                        help="plan prints the run plan; all (default) runs every stage in order")
    parser.add_argument("--skip", action="append", default=[], metavar="STAGE",
                        help="leave one stage out of 'all', repeatable")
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
