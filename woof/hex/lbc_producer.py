"""Orchestrate the unchanged Rust writer as each MET endpoint is published."""
from .met_names import met_name
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import sys
import threading
import time
import subprocess

from .lbc_stream import atomic_json, checked_marker, file_name, FORMAT, READY, SERIES, sha256

#: ``--physics-mode`` of the boundary door (physics.mode, the shared key of woof.hex.correct_mode).
#: ``correct`` is this door's default: boundary edge winds are extrapolated below and above the
#: first-guess column the way the initial conditions are (IN4), every boundary file must carry its
#: own valid time (IN5), first-guess relative humidity the horizontal stencil returned below 0 is read
#: as 0 (IN6), and the driving model's cloud, rain, ice, snow and graupel are carried (IN7).  ``exact`` reproduces
#: native init_atmosphere v8.4.2 case 9.
LBC_PHYSICS_MODES = ("correct", "exact")


def boundary_hydrometeors(arguments, grid) -> dict:
    """Whether the boundary times carry the driving model's cloud and rain (IN7): the run's own choice for its start.

    ``--first-guess-hydrometeors`` decides; without it the start's receipt beside ``grid`` does, so an init made with
    ``no`` gets edges without them too; else yes, and no under strict numerics. ``WOOF_HEX_SOURCE_CLOUD=off`` leaves
    out what is only put on the layers from a column amount (``column_cloud``), as it does in the start.
    ``condensate_load``: the edges' columns carry the weight of that cloud and rain, as the start beside them does."""
    from . import column_cloud, numerics, start_corrections
    from .init_balance import start_was_balanced
    chosen, by = getattr(arguments, "first_guess_hydrometeors", None), "--first-guess-hydrometeors"
    if chosen is None and numerics.is_strict():
        chosen, by = "no", "strict numerics (native case 9)"
    if chosen is None:
        try:
            start = json.loads(Path(f"{grid}.provenance.json").read_text(encoding="utf-8"))
            chosen, by = (start.get("first_guess_hydrometeors") or {}).get("requested"), "the start's receipt"
            if chosen is None and column_cloud.NOT_WANTED in str((start.get("column_cloud") or {}).get("reason")):
                chosen = "no"  # a producer suite's start, whose receipt has no line for the switch
        except (OSError, ValueError, AttributeError):
            chosen = None
    if chosen not in ("yes", "no"):
        chosen, by = "yes", "default"
    record = {"requested": chosen, "chosen_by": by}
    if chosen == "yes" and column_cloud.switched_off():
        record["column_cloud"] = "no"
    if chosen == "yes" and start_was_balanced(grid):
        record["condensate_load"] = True
    if repairs := start_corrections.wanted_at_the_edges(grid):
        record[start_corrections.RECEIPT] = repairs
    return record


def lbc_physics_mode(engine, mode, hydrometeors=None):
    """``(argv, record)``: the rw_mpas_lbc arguments for one physics mode and the correct-mode record
    for the door receipt (``None`` in exact mode).

    Both modes ask the engine first.  ``exact`` is named to an engine that speaks ``--physics-mode``
    and adds nothing for one that does not (which writes native case 9 anyway).  THE BREAKAGE THIS
    PREVENTS (hex 0.7.0): rw_mpas_lbc reads a missing ``--physics-mode`` as ``correct``
    (``config_physics_mode``'s default), and this door used to pass nothing in exact mode, so an exact
    boundary series got IN4 and IN5 (and, from the rebuilt 0.7.0 engine, IN6) while its receipt said
    nothing of them.  In ``correct`` mode, an rw_mpas_lbc built before
    ``--physics-mode`` existed reads unknown flags without complaint, so it would silently write the
    native case-9 boundary winds.  Such an engine is not handed the flag; the run writes the native
    case-9 series and its record names IN4 to IN7 as gaps, printed loudly (woof.hex.correct_mode: a
    correction the run cannot apply is a named gap, never a refusal).  The record never says a
    correction was applied when the engine could not apply it.

    ``hydrometeors`` is :func:`boundary_hydrometeors`' record: a run whose start took no cloud asks for none at the
    edges either, and IN7 is then no part of its record.
    """
    from .hrrr_intermediate import IntermediateRefusal
    from . import correct_mode, start_corrections
    if mode not in LBC_PHYSICS_MODES:
        raise IntermediateRefusal(f"--physics-mode {mode!r} is not one of {LBC_PHYSICS_MODES}")
    try:
        probe = subprocess.run([str(engine), "--abi"], capture_output=True, text=True, timeout=60)
        speaks = probe.returncode == 0 and "--physics-mode" in probe.stdout
    except OSError:
        speaks = False
    if mode == "exact":
        return (["--physics-mode", "exact"] if speaks else []), None
    wanted = (hydrometeors or {}).get("requested", "yes") == "yes"
    findings = tuple(f for f in correct_mode.LBC_FINDINGS if wanted or f != "IN7")
    if not speaks:
        gaps = [correct_mode.CorrectionGap(
            finding, "engine rw_mpas_lbc",
            f"{engine} does not speak --physics-mode (its --abi does not name it); the boundary series "
            "is native init_atmosphere v8.4.2 case 9") for finding in findings]
        return [], correct_mode.receipt_block(
            "correct", gaps=correct_mode.report_gaps(gaps, context="boundary door"))
    switches = [] if wanted else ["--first-guess-hydrometeors", "no"]
    if (hydrometeors or {}).get("column_cloud") == "no":
        switches += ["--column-cloud", "no"]
    # An engine without the switch writes zero cloud and rain, which is what "no" asks, and is a gap under "yes".
    switches = switches if "--first-guess-hydrometeors" in probe.stdout else []
    if wanted and (hydrometeors or {}).get("condensate_load"):
        if "--condensate-load" in probe.stdout:
            switches += ["--condensate-load", "yes"]
        else:
            print(f"WARNING {engine} does not take --condensate-load: the pressure above a storm on the edge is too "
                  "high by the weight of its cloud and rain. Stage the rw_mpas_lbc of this release", file=sys.stderr,
                  flush=True)
    repairs, applied = start_corrections.for_program(engine, (hydrometeors or {}).get(start_corrections.RECEIPT, ()))
    record = correct_mode.receipt_block("correct", applied=findings)
    if applied:
        record[start_corrections.RECEIPT] = applied
    return ["--physics-mode", "correct", *switches, *repairs], record


def engine_receipts_of(path):
    """The engine receipts one boundary run wrote at ``path``: the engine's own receipt, or each part's when
    the door ran one process per group of times (``gpuwm-hex.lbc-engine-parts/v1``); [] when there is none."""
    path = Path(path)
    if not path.is_file():
        return []
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") == "gpuwm-hex.lbc-engine-parts/v1":
        return list(document.get("parts") or [])
    return [document]


def settle_lbc_record(record, engine_receipts):
    """The correct-mode record after the run: ``applied`` keeps the findings every engine receipt lists under
    ``corrections``; a finding the engine did not list becomes a named gap, printed loudly.

    THE BREAKAGE THIS PREVENTS (hex 0.7.0, IN6): the ``--abi`` probe tells an engine that speaks
    ``--physics-mode`` from one that does not, not which findings it carries.  The rw_mpas_lbc this wheel
    bundles carries IN4 to IN7; one built before IN6 (named by ``WOOF_HEX_RW_MPAS_LBC``, or found in a
    woof bridge directory) carries IN4 and IN5 only, and without this the receipt would say IN6 was applied
    while the boundary files kept the negative water vapour.  A record with nothing applied, an exact run and
    a run whose receipts are missing or list no corrections are returned as they are.
    """
    if not record or record.get("mode") != "correct" or not record.get("applied"):
        return record
    listed = [receipt.get("corrections") if isinstance(receipt, dict) else None for receipt in engine_receipts]
    if not listed or any(not isinstance(corrections, list) for corrections in listed):
        return record
    carried = set.intersection(*(set(corrections) for corrections in listed))
    missing = [finding for finding in record["applied"] if finding not in carried]
    if not missing:
        return record
    from . import correct_mode
    gaps = [correct_mode.CorrectionGap(
        finding, "engine rw_mpas_lbc",
        "the engine's receipt does not list it under corrections (an rw_mpas_lbc built before it)")
        for finding in missing]
    settled = correct_mode.receipt_block(
        "correct", applied=[finding for finding in record["applied"] if finding in carried],
        skipped=record.get("skipped", ()),
        gaps=[*record.get("gaps", []), *correct_mode.report_gaps(gaps, context="boundary door")])
    return {**record, **settled}


def lbc_physics_mode_args(engine, mode):
    """The rw_mpas_lbc arguments for one physics mode (see :func:`lbc_physics_mode`)."""
    return lbc_physics_mode(engine, mode)[0]


def wait_intermediate_hour(met_dir, moment, hour):
    """The boundary hour's intermediate ``MET:YYYY-MM-DD_HH`` once its ready marker (INTERMEDIATE_READY) is
    published and checked; a failed endpoint (ENDPOINTS_FAILED) refuses at once, by name."""
    from .hrrr_intermediate import IntermediateRefusal
    met = Path(met_dir).absolute() / met_name("MET", f"{moment:%Y-%m-%d_%H}")
    marker = met.with_name(met.name + ".ready.json")
    started = time.monotonic()
    while not marker.exists():
        failed = met.with_name(ENDPOINTS_FAILED)
        if failed.is_file():
            # The hour's source endpoint failed (produce_source_endpoints stream=True): said now, by name,
            # instead of after the wait below.
            raise IntermediateRefusal(f"boundary hour {moment:{FORMAT}} has no intermediate: its source "
                                      f"endpoint failed ({failed.read_text().strip()})")
        if time.monotonic() - started > 1800:
            raise IntermediateRefusal(f"missing_intermediate_hour {hour}: {marker}; refuses incomplete boundary input")
        time.sleep(0.05)
    admitted = checked_marker(marker, schema="gpuwm-hex.intermediate.hour/v1")
    if admitted != met:
        raise IntermediateRefusal(f"{marker}: unexpected MET path; refuses the wrong boundary hour")
    return met


def run_stream(arguments, engine):
    from .hrrr_intermediate import IntermediateRefusal
    from . import time_ledger
    start, stop = (datetime.strptime(value, FORMAT) for value in (arguments.start_time, arguments.stop_time))
    span = (stop - start).total_seconds()
    # The series' step (--stream-interval-hours): a source whose boundary times are 3 h apart (IFS, a 3-hourly ICON
    # lead) streams its own times, as its foreground series would write them. THE BREAKAGE THIS PREVENTS: the stream
    # read every whole hour, so a 3-hourly series waited 1800 s for an intermediate that is never made.
    every = 3600 * max(1, int(getattr(arguments, "stream_interval_hours", None) or 1))
    if span < every or span % every:
        raise IntermediateRefusal("streamed LBC window must cover whole boundary intervals; refuses missing "
                                  "interpolation endpoints")
    output = Path(arguments.out_dir).absolute()
    output.mkdir(parents=True, exist_ok=True)
    times = [start + timedelta(seconds=every * index) for index in range(int(span / every) + 1)]
    hydrometeors = boundary_hydrometeors(arguments, Path(arguments.grid).absolute())
    physics, correct_record = lbc_physics_mode(engine, getattr(arguments, "physics_mode", "correct"), hydrometeors)
    atomic_json(output / "lbc-series.json", {"schema": SERIES, "valid_times": [t.strftime(FORMAT) for t in times],
                                             **({"interval_seconds": every} if every != 3600 else {})})
    files = []
    receipts = []
    try:
        for hour, moment in enumerate(times):
            met = wait_intermediate_hour(arguments.met_dir, moment, hour)
            from .hrrr_intermediate import dry_boundary_refusal, first_guess_moisture_refusal
            refusal = first_guess_moisture_refusal([met], arguments.use_spechumd)
            if refusal:
                raise IntermediateRefusal(refusal)
            staging = output / f".hour-{hour:04d}"
            staging.mkdir()
            argv = [str(engine), "--grid", str(Path(arguments.grid).absolute()), "--out-dir", str(staging),
                    "--start-time", arguments.start_time, "--stop-time", arguments.stop_time,
                    "--interval", f"{moment:{FORMAT}}={met}", "--nfglevels", str(arguments.nfglevels),
                    "--fg-interval-seconds", str(every), "--extrap-airtemp", arguments.extrap_airtemp,
                    "--use-spechumd", arguments.use_spechumd, "--theta-adv-order", str(arguments.theta_adv_order),
                    "--coef-3rd-order", repr(float(arguments.coef_3rd_order)), "--oned-underflow", arguments.oned_underflow,
                    *physics, "--receipt", str(staging / "receipt.json")]
            attrs = {"hour": hour, "valid_time": moment.strftime(FORMAT)}
            time_ledger.emit("prep.lbc.hour", "begin", attrs=attrs)
            completed = subprocess.run(argv, capture_output=True, text=True)
            (output / f"lbc-hour-{hour:04d}.log").write_text(
                "$ " + " ".join(argv) + f"\nexit {completed.returncode}\n" + completed.stdout + completed.stderr)
            if completed.returncode:
                raise IntermediateRefusal(f"rw_mpas_lbc exited {completed.returncode}; log {output / f'lbc-hour-{hour:04d}.log'}")
            produced = staging / file_name(moment.strftime(FORMAT))
            refusal = dry_boundary_refusal([produced])
            if refusal:
                raise IntermediateRefusal(refusal)
            destination = output / produced.name
            produced.replace(destination)
            if (staging / "receipt.json").is_file():
                receipts.append(json.loads((staging / "receipt.json").read_text(encoding="utf-8")))
            document = {"schema": READY, **attrs, "path": str(destination),
                        "bytes": destination.stat().st_size, "sha256": sha256(destination)}
            atomic_json(destination.with_name(destination.name + ".ready.json"), document)
            files.append(document)
            time_ledger.emit("prep.lbc.hour", "end", attrs={**attrs, "status": "complete"})
            time_ledger.emit("prep.lbc.hour", attrs=document)
            print(f"READY {destination}", flush=True)
        correct_record = settle_lbc_record(correct_record, receipts)
        atomic_json(output / "lbc-door-receipt.json", {"schema": "gpuwm-hex.lbc-door/v1", "streamed": True, "files": files,
                                                        **({"correct_mode": correct_record} if correct_record else {})})
    except BaseException as error:
        time_ledger.emit("prep.lbc.hour", "end", attrs={"status": "failed", "error": str(error)})
        atomic_json(output / "lbc-failed.json", {"error": str(error)})
        raise
    return 0


def run_producer_stream(arguments, producer, grid):
    """``lbc --stream`` on a producer suite (hrrrv5): the producer's own case 9 writes each boundary hour as its
    intermediate is published (INTERMEDIATE_READY, woof.hex.lead_stream), beside the forecast that admits each hour by
    its ready marker (lbc_stream.wait_file).

    The whole schedule (``lbc-series.json``) is written first. The first job is the producer's carrier and case 9
    over the start and the next hour; each later hour is case 9 over the start and that hour, on the same carrier.
    Every job carries the whole series' start and stop: the start initialises the worker's GOCART climatology on the
    mesh (a job without it is refused), and the stop is what the file's attributes and Time read. Each hour's file then
    equals, field for field and attribute for attribute, the file the whole-series job writes, but for ``file_id``,
    which the worker draws at random for every file (two whole-series runs differ in it too: measured on a REFS member
    on a 3 km region, 2026-12-17). A failure leaves ``lbc-failed.json``, which the forecast refuses on by name."""
    import shutil
    from . import time_ledger
    from .hrrr_intermediate import IntermediateRefusal, dry_boundary_refusal, first_guess_moisture_refusal
    from .mpasphys.rrfs.cold_start_rrfs import (RrfsInitError, _sha256 as worker_sha256, boundary_recipe, case9_jobs,
                                                 resolve_aerosol_table, resolve_worker, run_jobs, switches_worker_takes)

    start, stop = (datetime.strptime(value, FORMAT) for value in (arguments.start_time, arguments.stop_time))
    every = 3600 * max(1, int(getattr(arguments, "stream_interval_hours", None) or 1))
    span = (stop - start).total_seconds()
    if span < every or span % every:
        raise IntermediateRefusal("streamed LBC window must cover whole boundary intervals; refuses missing "
                                  "interpolation endpoints")
    output = Path(arguments.out_dir).expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)
    grid = Path(grid).absolute()
    names = [(start + timedelta(seconds=every * index)).strftime(FORMAT) for index in range(int(span / every) + 1)]
    atomic_json(output / "lbc-series.json", {"schema": SERIES, "valid_times": names,
                                             **({"interval_seconds": every} if every != 3600 else {})})
    work = output / ".lead-stream"
    shutil.rmtree(work, ignore_errors=True)
    key, row = producer
    row = dict(row, lbc=dict(row["lbc"], fg_interval_seconds=every))
    recipe = getattr(arguments, "boundary_recipe", None)
    began = time.monotonic()
    chosen = record = worker = aerosols = None
    mets, files, stages = [], [], []
    try:
        for hour, name in enumerate(names):
            met = wait_intermediate_hour(arguments.met_dir, datetime.strptime(name, FORMAT), hour)
            refusal = first_guess_moisture_refusal([met], "yes")
            if refusal:
                raise IntermediateRefusal(refusal)
            mets.append((name, met))
            if hour == 0:
                continue
            try:
                if chosen is None:
                    chosen, record = boundary_recipe(row, recipe, mets)
                    worker = resolve_worker(chosen, getattr(arguments, "rrfs_worker", None))
                    aerosols = resolve_aerosol_table(getattr(arguments, "wif_climatology", None))
                elif recipe not in (None, "default"):
                    _, later = boundary_recipe(row, recipe, [(name, met)])
                    if later.get("config") != record.get("config"):
                        raise RrfsInitError("boundary parents select different hydrometeor settings within one "
                                            "series; case 9 uses one setting for all times and would discard fields "
                                            "at some endpoints")
                staging = work / f"{hour:04d}"
                staging.mkdir(parents=True)
                jobs = case9_jobs(chosen, init=grid, start_time=names[0], intervals=[mets[0], (name, met)],
                                  nfglevels=int(arguments.nfglevels), out_dir=staging, carrier=work / "carrier.nc",
                                  aerosols=aerosols, hydrometeors=boundary_hydrometeors(arguments, grid)["requested"])
                jobs[-1]["config"]["stop_time"] = names[-1]
                jobs = switches_worker_takes(worker, jobs)
                attrs = {"hour": hour, "valid_time": name}
                time_ledger.emit("prep.lbc.hour", "begin", attrs=attrs)
                stages += run_jobs(worker, jobs if hour == 1 else jobs[1:], work / "logs" / f"{hour:04d}")
            except RrfsInitError as error:
                raise IntermediateRefusal(str(error)) from error
            for item in ([names[0], name] if hour == 1 else [name]):
                produced = staging / file_name(item)
                refusal = dry_boundary_refusal([produced])
                if refusal:
                    raise IntermediateRefusal(refusal)
                destination = output / produced.name
                produced.replace(destination)
                document = {"schema": READY, "valid_time": item, "path": str(destination),
                            "bytes": destination.stat().st_size, "sha256": sha256(destination)}
                atomic_json(destination.with_name(destination.name + ".ready.json"), document)
                files.append(document)
                print(f"READY {destination}", flush=True)
            shutil.rmtree(staging)
            time_ledger.emit("prep.lbc.hour", "end", attrs={**attrs, "status": "complete"})
        intermediates = []
        for name, met in mets:
            marker = json.loads(met.with_name(met.name + ".ready.json").read_text(encoding="utf-8"))
            intermediates.append({"valid_time": name, "path": str(met), "sha256": marker["sha256"]})
        receipt = {"schema": "gpuwm-hex.lbc-door/v1", "route": "init-producer case 9", "streamed": True,
                   "physics_suite": getattr(arguments, "physics_suite", None), "grid": str(grid),
                   "producer": {"key": key, "source_pin": chosen["source_pin"], "worker": str(worker),
                                "worker_sha256": worker_sha256(worker), "abi": chosen["worker"]["abi"]},
                   "boundary_recipe": record, "fg_interval_seconds": every, "stages": stages,
                   "seconds": round(time.monotonic() - began, 3), "intermediates": intermediates,
                   "files": [{"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]} for item in files],
                   "series": {"path": str(output / "lbc-series.json"),
                              "scheduled": [str(output / file_name(name)) for name in names], "complete": True}}
        atomic_json(output / "lbc-door-receipt.json", receipt)
    except BaseException as error:
        time_ledger.emit("prep.lbc.hour", "end", attrs={"status": "failed", "error": str(error)})
        atomic_json(output / "lbc-failed.json", {"error": str(error)})
        raise
    finally:
        (work / "carrier.nc").unlink(missing_ok=True)
    return 0


def analysis_every_hours(row):
    """The time step of an analysis series, from its table row (``boundaries.analysis_every_hours``: ERA5 1 h), or
    None for a row that declares none. A region's boundaries from such a row are its own analyses at each boundary
    time; a row with no forecast block and no analysis series (ICON reads only its f000) has no boundaries to give."""
    from .errors import MpasPortError
    every = (row.get("boundaries") or {}).get("analysis_every_hours")
    if every is None:
        return None
    if type(every) is not int or every < 1:
        raise MpasPortError(f"{row.get('id')}: boundaries.analysis_every_hours must be a whole number of hours of at "
                            f"least 1, not {every!r}")
    return every


def endpoint_clock(row, cycle, lead):
    """The (cycle, lead hours) a boundary time ``lead`` hours after ``cycle`` is read at: a lead of the one cycle for
    a forecast row, the analysis valid at that time (lead 0) for any other row. Both region doors take it, so the
    regional door's table stage and the country door's endpoints read the same files."""
    if row.get("forecast"):
        return cycle, int(lead)
    return cycle + timedelta(hours=int(lead)), 0


def source_endpoint_commands(*, source, cycle, hours, out_dir, staged=(), member=None, table=None, lead_hours=0,
                             boundary_interval_hours=None, remap_window=None, earth2_input=None):
    """Plan source-table endpoints, including the first endpoint beyond the run.

    ``lead_hours`` starts the run at that forecast hour of ``cycle`` (a forecast row only): the run's start is
    cycle + lead_hours, and endpoint ``index`` reads the same cycle at lead_hours + index * cadence. Before it, a
    run could only start at a cycle's first hour, so a run over a source's day-14 pattern had no front door.

    The cadence of a forecast row is the finest step its ladder posts over the run (init_sources.boundary_step:
    GFS 1 h to 120 h, IFS and GEFS 3 h), or ``boundary_interval_hours`` when given. It was the row's
    ``interval_hours`` (6 h for all of them), so a region from GFS was driven by 6-hourly boundaries.

    A generated row (earth2-*) reads ONE forecast at every endpoint (``init-source --earth2-input``): the sealed one
    ``earth2_input`` names, or one inference through the last endpoint that each command's ``forecast`` step makes
    first (produce_source_endpoints runs it once). THE BREAKAGE THIS PREVENTS: each endpoint ran an inference of its
    own (``hours = spin-up + lead``), several at once on one card, as the regional door's hours did.
    """
    import math
    from .init_sources import load_table, resolve_source, Cycle, plan_products, boundary_step, windows
    from .errors import MpasPortError
    table = load_table(table)
    row = resolve_source(table, source)
    if not math.isfinite(hours) or hours <= 0:
        raise MpasPortError("limited-area hours must be finite and positive")
    if boundary_interval_hours is not None and int(boundary_interval_hours) < 1:
        raise MpasPortError(f"--boundary-interval-hours {boundary_interval_hours} is not a positive number of hours")
    issued = Cycle.parse(cycle)
    forecast = row.get("forecast")
    if forecast:
        # No posted step: fall back to the asked or declared step, so plan_products below refuses the lead by name.
        cadence = (boundary_step(forecast, issued.when.hour, lead_hours, hours, requested=boundary_interval_hours)
                   or int(boundary_interval_hours or forecast["interval_hours"]))
    else:
        # An analysis series reads its analyses at the source's own time step (the row's
        # boundaries.analysis_every_hours, ERA5 1 h) unless a step is asked.
        cadence = int(boundary_interval_hours or analysis_every_hours(row) or 1)
    count = math.ceil(hours / cadence)
    if lead_hours and not row.get("forecast"):
        raise MpasPortError(
            f"--lead-hours {lead_hours}: {row['id']} is an analysis source with no forecast hours; "
            "start from one of its analysis times instead")
    start = Cycle(issued.when + timedelta(hours=lead_hours))
    commands = []
    for index in range(count + 1):
        lead = index * cadence
        when, source_lead = endpoint_clock(row, issued.when, lead_hours + lead)
        source_cycle = Cycle(when)
        # Validate cadence, member, and product templates before any transfer.
        plan_products(row, source_cycle, member, source_lead)
        argv = ["init-source", "--source", row["id"], "--cycle", source_cycle.when.strftime("%Y-%m-%dT%H"),
                "--lead-hours", str(source_lead), "--stop-after", "decode",
                "--out-dir", str(Path(out_dir) / f"endpoint-{lead:04d}")]
        # Only the first endpoint is the run's initial state (country_door points it at the init's own decode),
        # so only it takes the cold land donor. Later endpoints are boundary meteorology: GFS's donor row is
        # analysis-only and refused every one of them, so each GFS limited-area region stopped at its 1 h
        # endpoint (the WOOF 0.4.10 bake's region warm, 2026-10-30; regional_door already did this).
        if lead:
            argv += ["--soil-remap", "off"]
        if lead and remap_window is not None and windows(row):
            # A boundary hour is read only around the region (init_sources.windowed_target, or the fetch area of a row
            # such as ERA5); the start keeps the whole grid, which the parent mesh's init reads.
            # One word with "=": a southern window starts with "-", which argparse would read as a flag.
            argv += ["--remap-window=" + ",".join(f"{float(x):.4f}" for x in remap_window)]
        if table.get("_path"):
            argv += ["--table", table["_path"]]
        if member is not None:
            argv += ["--member", str(member)]
        for path in staged:
            argv += ["--staged", str(path)]
        commands.append({"valid_time": (start.when + timedelta(hours=lead)).strftime(FORMAT), "argv": argv,
                         "boundary_only": bool(lead)})
    if row.get("generation") and commands:
        shared = Path(earth2_input).expanduser().absolute() if earth2_input else Path(out_dir) / "forecast" / "generation"
        forecast = None
        if not earth2_input:
            last = commands[-1]["argv"]
            forecast = {"argv": ["init-source", "--source", row["id"], "--cycle", last[last.index("--cycle") + 1],
                                 "--lead-hours", last[last.index("--lead-hours") + 1], "--stop-after", "acquire",
                                 "--out-dir", str(Path(out_dir) / "forecast"),
                                 *(["--table", table["_path"]] if table.get("_path") else []),
                                 *(["--member", str(member)] if member is not None else [])],
                        "generation": str(shared)}
        for command in commands:
            command["argv"] += ["--earth2-input", str(shared)]
            if forecast is not None:
                command["forecast"] = forecast
    return commands


#: A streamed region's boundary hours in flight at once (produce_source_endpoints stream=True), in time order, each
#: with the object streams `workers` hours used to share (STREAM_OBJECTS_PER_HOUR): the hours its forecast reads
#: first arrive first. THE BREAKAGE THIS PREVENTS (hex region from ICON, 24 h, a recorded run, 12 Dec 2026):
#: eight hours of 121 DWD objects each downloaded side by side at 8 objects apiece, so the start's own hour took
#: 361 s at home while seven later hours took the same line, and the forecast waited for all 25 hours.
STREAM_HOURS_AT_ONCE = 2
#: Objects a worker's share of a streamed boundary fetch holds at once (the count the streamed hours were measured with).
STREAM_OBJECTS_PER_WORKER = 8
#: The marker a streamed boundary hour's intermediate is published under (lbc_stream.checked_marker reads it;
#: lbc --stream waits for it), and the file a failed endpoint leaves so that wait ends at once, by name.
INTERMEDIATE_READY = "gpuwm-hex.intermediate.hour/v1"
ENDPOINTS_FAILED = "source-endpoints-failed.json"


def stream_objects_per_hour(workers):
    """The objects each streamed hour fetches at once: the `workers` hours' 8 apiece, shared by the hours in flight."""
    from .init_sources import OBJECTS_AT_ONCE_MAX
    # The streamed hours keep the share they were measured with (8 objects a worker, split over the hours in flight),
    # not the start's own count (init_sources.SINGLE_STREAM_OBJECTS_AT_ONCE, 12 since 0.7.8): two hours in flight at 48
    # each would put 96 requests on one host, past the start's measured knee.
    return max(STREAM_OBJECTS_PER_WORKER,
               min(OBJECTS_AT_ONCE_MAX, int(workers) * STREAM_OBJECTS_PER_WORKER // STREAM_HOURS_AT_ONCE))


def publish_ready_intermediate(source, dest, valid_time, digest):
    """A verified intermediate published for ``lbc --stream``: ``dest`` a hard link of ``source`` (a copy across file
    systems; the ready marker admits a file of its own directory only, lbc_stream.checked_marker) and its ready marker
    (INTERMEDIATE_READY: valid time, path, bytes, sha256)."""
    source, dest = Path(source), Path(dest)
    marker = dest.with_name(dest.name + ".ready.json")
    marker.unlink(missing_ok=True)
    dest.unlink(missing_ok=True)
    try:
        os.link(source, dest)
    except OSError:
        import shutil
        shutil.copyfile(source, dest)
    atomic_json(marker, {"schema": INTERMEDIATE_READY, "valid_time": valid_time, "path": str(dest),
                         "bytes": dest.stat().st_size, "sha256": digest})
    return marker


def reusable_decode(argv):
    """The receipt an earlier ``init-source ... --stop-after decode`` with the same words left in its ``--out-dir``,
    when its intermediate is still the file it decoded (source, cycle, lead, member, table, window and sha256 all
    match); else None, and the decode runs. The country door's endpoints and the regional door's leads both read it, so
    a retried run fetches only the times its earlier attempt did not finish."""
    from .init_sources import load_table
    root = Path(argv[argv.index("--out-dir") + 1])
    receipt = root / "init-source-receipt.json"
    if not receipt.is_file():
        return None
    try:
        candidate = json.loads(receipt.read_text())
    except (OSError, ValueError):
        return None
    expected_cycle = argv[argv.index("--cycle") + 1].replace("T", "_") + ":00:00"
    expected_member = int(argv[argv.index("--member") + 1]) if "--member" in argv else None
    expected_lead = int(argv[argv.index("--lead-hours") + 1])
    expected_table = load_table(Path(argv[argv.index("--table") + 1]) if "--table" in argv else None)
    named = next((word.split("=", 1)[1] for word in argv if word.startswith("--remap-window=")), None)
    expected_window = [float(x) for x in named.split(",")] if named else None
    met = Path(candidate.get("decode", {}).get("met", ""))
    from .init_sources import met_pmin_for_vertical_spec
    expected_pmin = met_pmin_for_vertical_spec(
        argv[argv.index("--vertical-spec") + 1] if "--vertical-spec" in argv else None)
    # A receipt that went on to build an init (parent/init after an earlier run in this work dir) is not a
    # decode receipt: the init stage's --from-decoded refuses it, so the endpoint decodes again.
    if ("init" not in candidate and not candidate.get("failed")
            and candidate.get("table", {}).get("sha256") == expected_table["_sha256"]
            and candidate.get("source") == argv[argv.index("--source") + 1]
            and candidate.get("source_cycle") == expected_cycle
            and candidate.get("lead_hours") == expected_lead
            and candidate.get("member") == expected_member
            and candidate.get("remap_window") == expected_window
            and (candidate.get("decode") or {}).get("pmin_pa") == expected_pmin
            and met.is_file() and sha256(met) == candidate["decode"].get("met_sha256")):
        return candidate
    return None


def produce_source_endpoints(commands, met_dir, *, workers=2, runner=None, on_ready=None, stream=False):
    """Acquire/decode endpoints concurrently; only Rust touches field data.

    ``on_ready(item, record)`` is called as each endpoint is verified and published, so a stage that reads one
    endpoint's directory (the region's init reads endpoint 0's decode) can start when that endpoint is done
    instead of writing the same directory beside it.

    ``stream``: the hours go STREAM_HOURS_AT_ONCE at a time in time order, each with stream_objects_per_hour(workers)
    objects at once, and each published intermediate is a file of ``met_dir`` with its ready marker (sha256, bytes),
    which ``lbc --stream`` turns into that hour's boundary file while the forecast runs. A failed hour leaves
    ENDPOINTS_FAILED in ``met_dir``, which ends that wait by name."""
    from concurrent.futures import ThreadPoolExecutor
    from .errors import MpasPortError
    from .init_sources import load_table
    if workers < 1:
        raise MpasPortError("boundary endpoint workers must be positive")
    if runner is None:
        from .cli import main
        runner = main
    met_dir = Path(met_dir)
    met_dir.mkdir(parents=True, exist_ok=True)
    def produce(item):
        argv = item["argv"]
        root = Path(argv[argv.index("--out-dir") + 1])
        receipt = root / "init-source-receipt.json"
        data = reusable_decode(argv)
        if data is None:
            rc = runner([*argv, "--objects-at-once", str(stream_objects_per_hour(workers))]
                        if stream and at_once != workers else argv)
            if rc:
                raise MpasPortError(f"boundary source endpoint {item['valid_time']} exited {rc}")
            data = json.loads(receipt.read_text())
        if data["valid_time"] != item["valid_time"]:
            raise MpasPortError(f"boundary endpoint clock differs: {receipt}")
        source = Path(data["decode"]["met"])
        if sha256(source) != data["decode"]["met_sha256"]:
            raise MpasPortError(f"boundary intermediate digest differs: {source}")
        dest = met_dir / met_name("MET", item["valid_time"][:13])
        if dest.is_symlink():
            dest.unlink()
        elif dest.exists() and not stream:
            raise MpasPortError(f"boundary destination already exists: {dest}")
        if stream:
            publish_ready_intermediate(source, dest, item["valid_time"], data["decode"]["met_sha256"])
        else:
            dest.symlink_to(source)
        if item.get("boundary_only"):
            # A boundary endpoint is read only through its verified intermediate (and its receipt, which reuse checks):
            # its downloaded products and composed frames go once that file is in place. THE BREAKAGE THIS PREVENTS
            # (ERA5 regions, 2026-11-13): every hourly ERA5 endpoint kept its whole-globe download and frames beside
            # its 1.0 GB intermediate, 5.0 GB an hour, so a 48 h region wrote about 245 GB on the box.
            import shutil
            for spent in ("products", "mapped"):
                if (root / spent).is_dir() and not (root / spent).is_symlink():
                    shutil.rmtree(root / spent)
        record = {"valid_time": item["valid_time"], "receipt": str(receipt), "met": str(dest)}
        if on_ready is not None:
            on_ready(item, record)
        return record
    # A generated row's one forecast (source_endpoint_commands), made once before any endpoint reads it.
    for argv in {tuple(item["forecast"]["argv"]) for item in commands if item.get("forecast")}:
        if stream:
            (met_dir / ENDPOINTS_FAILED).unlink(missing_ok=True)
        rc = runner(list(argv))
        if rc:
            if stream:
                atomic_json_replace(met_dir / ENDPOINTS_FAILED, {
                    "valid_time": commands[0]["valid_time"], "error": f"forecast exited {rc}",
                    "message": f"the forecast every boundary hour reads exited {rc}"})
            raise MpasPortError(f"the forecast every boundary endpoint reads exited {rc}: {' '.join(argv)}")
    at_once = workers
    if stream:
        (met_dir / ENDPOINTS_FAILED).unlink(missing_ok=True)
        at_once = stream_hours_at_once(commands, workers)
        first_failure = threading.Lock()

        def guarded(item):
            try:
                return produce(item)
            except BaseException as error:
                # The first failed hour's own words stay: the hours stop() ends after it fail too, by its doing.
                with first_failure:
                    if not (met_dir / ENDPOINTS_FAILED).exists():
                        atomic_json_replace(met_dir / ENDPOINTS_FAILED, {
                            "valid_time": item["valid_time"], "error": f"{type(error).__name__}: {error}",
                            "message": str(error)})
                raise
    with ThreadPoolExecutor(max_workers=at_once) as pool:
        result = list(pool.map(guarded if stream else produce, commands))
    atomic_json(met_dir / "source-endpoints.json", {"schema": "gpuwm-hex.source-endpoints/v1",
                "workers": workers, "endpoints": result,
                **({"streamed": {"hours_at_once": at_once,
                                 "objects_per_hour": stream_objects_per_hour(workers) if at_once != workers else None}}
                   if stream else {})})
    return result


def single_stream_row(commands) -> bool:
    """Whether the endpoints' source row serves each object on one stream (every product declares ``streams: 1``: DWD's
    ICON, ICON-EU and ICON-D2), read from its own table row."""
    from .init_sources import load_table, resolve_source
    if not commands:
        return False
    argv = commands[0]["argv"]
    table = load_table(Path(argv[argv.index("--table") + 1]) if "--table" in argv else None)
    try:
        row = resolve_source(table, argv[argv.index("--source") + 1])
    except Exception:  # noqa: BLE001 - a row the endpoint itself refuses keeps the plain count
        return False
    products = row.get("products") or []
    return bool(products) and all(product.get("streams") == 1 for product in products)


def stream_hours_at_once(commands, workers) -> int:
    """Boundary hours a streamed series fetches at once, in time order (a FIFO, so the first hours still come first).

    A row whose objects come one stream each (single_stream_row: DWD) takes STREAM_HOURS_AT_ONCE hours, each with the
    objects the ``workers`` hours shared (stream_objects_per_hour): the hours the forecast reads first arrive first, and
    the host sees the same number of connections. Every other row keeps ``workers`` hours at once, as before streaming:
    GFS, GEFS and IFS read byte ranges on many streams per file, ERA5 its own fetch. THE BREAKAGE THIS PREVENTS (fold check
    of hex-region-stream-0706, 12 Dec 2026): two hours at once for every hourly source quartered a GFS region's
    boundary fetch and decode with nothing in return, so a long GFS region's forecast could wait at every hour."""
    return STREAM_HOURS_AT_ONCE if single_stream_row(commands) else max(1, int(workers))


def atomic_json_replace(path, document):
    """atomic_json for a file that may already exist (a second failed hour replaces the first one's words)."""
    path = Path(path)
    temporary = path.with_name(path.name + f".{os.getpid()}.{threading.get_ident()}.partial")
    temporary.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)
