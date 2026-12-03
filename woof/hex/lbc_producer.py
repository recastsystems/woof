"""Orchestrate the unchanged Rust writer as each MET endpoint is published."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import time
import subprocess

from .lbc_stream import atomic_json, checked_marker, file_name, FORMAT, READY, SERIES, sha256

#: ``--physics-mode`` of the boundary door (physics.mode, the shared key of woof.hex.correct_mode).
#: ``correct`` is this door's default: boundary edge winds are extrapolated below and above the
#: first-guess column the way the initial conditions are (IN4), every boundary file must carry its
#: own valid time (IN5), and first-guess relative humidity the horizontal stencil returned below 0 is read
#: as 0 (IN6).  ``exact`` reproduces native init_atmosphere v8.4.2 case 9.
LBC_PHYSICS_MODES = ("correct", "exact")


def lbc_physics_mode(engine, mode):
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
    case-9 series and its record names IN4, IN5 and IN6 as gaps, printed loudly (woof.hex.correct_mode: a
    correction the run cannot apply is a named gap, never a refusal).  The record never says a
    correction was applied when the engine could not apply it.
    """
    from .hrrr_intermediate import IntermediateRefusal
    from . import correct_mode
    if mode not in LBC_PHYSICS_MODES:
        raise IntermediateRefusal(f"--physics-mode {mode!r} is not one of {LBC_PHYSICS_MODES}")
    try:
        probe = subprocess.run([str(engine), "--abi"], capture_output=True, text=True, timeout=60)
        speaks = probe.returncode == 0 and "--physics-mode" in probe.stdout
    except OSError:
        speaks = False
    if mode == "exact":
        return (["--physics-mode", "exact"] if speaks else []), None
    if not speaks:
        gaps = [correct_mode.CorrectionGap(
            finding, "engine rw_mpas_lbc",
            f"{engine} does not speak --physics-mode (its --abi does not name it); the boundary series "
            "is native init_atmosphere v8.4.2 case 9") for finding in correct_mode.LBC_FINDINGS]
        return [], correct_mode.receipt_block(
            "correct", gaps=correct_mode.report_gaps(gaps, context="boundary door"))
    return ["--physics-mode", "correct"], correct_mode.receipt_block(
        "correct", applied=correct_mode.LBC_FINDINGS)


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
    bundles carries IN4, IN5 and IN6; one built before IN6 (named by ``WOOF_HEX_RW_MPAS_LBC``, or found in a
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
    return correct_mode.receipt_block(
        "correct", applied=[finding for finding in record["applied"] if finding in carried],
        skipped=record.get("skipped", ()),
        gaps=[*record.get("gaps", []), *correct_mode.report_gaps(gaps, context="boundary door")])


def lbc_physics_mode_args(engine, mode):
    """The rw_mpas_lbc arguments for one physics mode (see :func:`lbc_physics_mode`)."""
    return lbc_physics_mode(engine, mode)[0]


def run_stream(arguments, engine):
    from .hrrr_intermediate import IntermediateRefusal
    from . import time_ledger
    start, stop = (datetime.strptime(value, FORMAT) for value in (arguments.start_time, arguments.stop_time))
    span = (stop - start).total_seconds()
    if span < 3600 or span % 3600:
        raise IntermediateRefusal("streamed LBC window must cover complete hours; refuses missing interpolation endpoints")
    output = Path(arguments.out_dir).absolute()
    output.mkdir(parents=True, exist_ok=True)
    times = [start + timedelta(hours=hour) for hour in range(int(span / 3600) + 1)]
    physics, correct_record = lbc_physics_mode(engine, getattr(arguments, "physics_mode", "correct"))
    atomic_json(output / "lbc-series.json", {"schema": SERIES, "valid_times": [t.strftime(FORMAT) for t in times]})
    files = []
    receipts = []
    try:
        for hour, moment in enumerate(times):
            met = Path(arguments.met_dir).absolute() / f"MET:{moment:%Y-%m-%d_%H}"
            marker = met.with_name(met.name + ".ready.json")
            started = time.monotonic()
            while not marker.exists():
                if time.monotonic() - started > 1800:
                    raise IntermediateRefusal(f"missing_intermediate_hour {hour}: {marker}; refuses incomplete boundary input")
                time.sleep(0.05)
            admitted = checked_marker(marker, schema="gpuwm-hex.intermediate.hour/v1")
            if admitted != met:
                raise IntermediateRefusal(f"{marker}: unexpected MET path; refuses the wrong boundary hour")
            from .hrrr_intermediate import dry_boundary_refusal, first_guess_moisture_refusal
            refusal = first_guess_moisture_refusal([met], arguments.use_spechumd)
            if refusal:
                raise IntermediateRefusal(refusal)
            staging = output / f".hour-{hour:04d}"
            staging.mkdir()
            argv = [str(engine), "--grid", str(Path(arguments.grid).absolute()), "--out-dir", str(staging),
                    "--start-time", arguments.start_time, "--stop-time", arguments.stop_time,
                    "--interval", f"{moment:{FORMAT}}={met}", "--nfglevels", str(arguments.nfglevels),
                    "--fg-interval-seconds", "3600", "--extrap-airtemp", arguments.extrap_airtemp,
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
                             boundary_interval_hours=None):
    """Plan source-table endpoints, including the first endpoint beyond the run.

    ``lead_hours`` starts the run at that forecast hour of ``cycle`` (a forecast row only): the run's start is
    cycle + lead_hours, and endpoint ``index`` reads the same cycle at lead_hours + index * cadence. Before it, a
    run could only start at a cycle's first hour, so a run over a source's day-14 pattern had no front door.

    The cadence of a forecast row is the finest step its ladder posts over the run (init_sources.boundary_step:
    GFS 1 h to 120 h, IFS and GEFS 3 h), or ``boundary_interval_hours`` when given. It was the row's
    ``interval_hours`` (6 h for all of them), so a region from GFS was driven by 6-hourly boundaries.
    """
    import math
    from .init_sources import load_table, resolve_source, Cycle, plan_products, boundary_step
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
        if table.get("_path"):
            argv += ["--table", table["_path"]]
        if member is not None:
            argv += ["--member", str(member)]
        for path in staged:
            argv += ["--staged", str(path)]
        commands.append({"valid_time": (start.when + timedelta(hours=lead)).strftime(FORMAT), "argv": argv,
                         "boundary_only": bool(lead)})
    return commands


def produce_source_endpoints(commands, met_dir, *, workers=2, runner=None, on_ready=None):
    """Acquire/decode endpoints concurrently; only Rust touches field data.

    ``on_ready(item, record)`` is called as each endpoint is verified and published, so a stage that reads one
    endpoint's directory (the region's init reads endpoint 0's decode) can start when that endpoint is done
    instead of writing the same directory beside it."""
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
        data = None
        if receipt.is_file():
            candidate = json.loads(receipt.read_text())
            expected_cycle = argv[argv.index("--cycle") + 1].replace("T", "_") + ":00:00"
            expected_member = int(argv[argv.index("--member") + 1]) if "--member" in argv else None
            expected_lead = int(argv[argv.index("--lead-hours") + 1])
            expected_table = load_table(Path(argv[argv.index("--table") + 1]) if "--table" in argv else None)
            met = Path(candidate.get("decode", {}).get("met", ""))
            # A receipt that went on to build an init (parent/init after an earlier run in this work dir) is not a
            # decode receipt: the init stage's --from-decoded refuses it, so the endpoint decodes again.
            if ("init" not in candidate and not candidate.get("failed")
                    and candidate.get("table", {}).get("sha256") == expected_table["_sha256"]
                    and candidate.get("source") == argv[argv.index("--source") + 1]
                    and candidate.get("source_cycle") == expected_cycle
                    and candidate.get("lead_hours") == expected_lead
                    and candidate.get("member") == expected_member
                    and met.is_file() and sha256(met) == candidate["decode"].get("met_sha256")):
                data = candidate
        if data is None:
            rc = runner(argv)
            if rc:
                raise MpasPortError(f"boundary source endpoint {item['valid_time']} exited {rc}")
            data = json.loads(receipt.read_text())
        if data["valid_time"] != item["valid_time"]:
            raise MpasPortError(f"boundary endpoint clock differs: {receipt}")
        source = Path(data["decode"]["met"])
        if sha256(source) != data["decode"]["met_sha256"]:
            raise MpasPortError(f"boundary intermediate digest differs: {source}")
        dest = met_dir / ("MET:" + item["valid_time"][:13])
        if dest.is_symlink():
            dest.unlink()
        elif dest.exists():
            raise MpasPortError(f"boundary destination already exists: {dest}")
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
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(produce, commands))
    atomic_json(met_dir / "source-endpoints.json", {"schema": "gpuwm-hex.source-endpoints/v1",
                "workers": workers, "endpoints": result})
    return result
