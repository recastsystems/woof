"""Regional intermediate series from the shared canonical composition table.

Each lead is independently composed because a source grid may move. Source
names, products, cadence, selectors and donors are all table declarations.
"""
from __future__ import annotations

from .met_names import met_name
from datetime import timedelta
import json
from pathlib import Path
import subprocess
import sys
import time
import tempfile
import shutil


def with_donor_in_band_supplement(args):
    """``args`` with the storm-merge donor's in-band supplement bound to the donor's own files, when its source has one
    (woof.fetch_routes.in_band_supplement_role: the composition reads its terrain-surface role from the same files)
    and the caller bound none; else ``args`` unchanged.

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate, 29 Nov 2026, `woof hex regional --point 34.0,-118.3
    --source gfs --cycle 2026-11-25T18 --hours 6 --storm-merge gfs-pressure --storm-merge-input GFS_F000
    --storm-center 34.0,-118.3`): the background lead got `--supplement native_surface=<its own file>` from its fetch
    handoff, but the donor got no role, so every storm merge stopped at the intermediate stage, after the mesh, with
    "supplement role inventory differs from the composition contract: missing native_surface". A donor whose source
    has no in-band role (HAFS: a separate surface donor) still names its roles with --storm-merge-supplement."""
    source = getattr(args, "storm_merge", None)
    inputs = list(getattr(args, "storm_merge_input", None) or ())
    if not source or not inputs:
        return args
    from woof.fetch_routes import in_band_supplement_role
    role = in_band_supplement_role(source)
    given = list(getattr(args, "storm_merge_supplement", None) or ())
    if role is None or any(entry.partition("=")[0] == role for entry in given):
        return args
    import copy
    bound = copy.copy(args)
    bound.storm_merge_supplement = given + [f"{role}={path}" for path in inputs]
    return bound


#: The engine's storm-core merge program: an on-demand bridge artifact (woof.bridge_assets), which no wheel carries.
STORM_MERGE_TOOL = "rw_storm_merge"


def storm_merge_tool_refusal() -> str | None:
    """Why a storm merge cannot run on this install, or None: its merge program is found, or staged now from the
    installed woof release's bridge bundle (woof.bridges.fetch_on_demand, the one pinned ZIP member).

    THE BREAKAGE THIS PREVENTS (woof hex 0.7.0 candidate on the gpuwm 3.0.8 candidate, 29 Nov 2026): no installed wheel
    carries rw_storm_merge, and the engine's merge looks for it without staging it, so every `regional --storm-merge`
    built its mesh and decoded its leads, then stopped with "build tools/storm_merge and set GPUWM_STORM_MERGE_BIN",
    naming a source build where a pinned fetch serves the same file."""
    from woof import bridges

    name = bridges.executable_name(STORM_MERGE_TOOL)

    def found():
        return bridges.find_artifact("GPUWM_STORM_MERGE_BIN", name, crate_relative="tools/storm_merge")

    if found() is not None or (bridges.fetch_on_demand(STORM_MERGE_TOOL) and found() is not None):
        return None
    failure = bridges.on_demand_failure(STORM_MERGE_TOOL)
    import woof
    version = getattr(woof, "__version__", "this")
    return (f"--storm-merge needs the engine's {STORM_MERGE_TOOL}, which no woof wheel carries: it is served on demand "
            f"from woof {version}'s release bridge bundle (one pinned ZIP member, checked by size and SHA-256), and "
            "it could not be staged here" + (f" ({failure})" if failure else "") + ". Stage it with `woof "
            f"fetch-bridges --partial --artifact {STORM_MERGE_TOOL}` where the release is reachable, or point "
            f"GPUWM_STORM_MERGE_BIN at a {STORM_MERGE_TOOL} from that bundle. Nothing was built or downloaded for "
            "the region.")


def storm_merge_arguments(args) -> list[str]:
    """woof.storm_merge.command_arguments with the donor's in-band supplement bound (with_donor_in_band_supplement)."""
    from woof.storm_merge import command_arguments
    return command_arguments(with_donor_in_band_supplement(args))


def run(args, row):
    from .hrrr_intermediate import parse_cycle, parse_hours, IntermediateRefusal, sha256_file
    from woof.initial_source import initial_inputs_from_fetch
    command_arguments = storm_merge_arguments
    spec = row["intermediate"]
    engine_source = spec.get("engine_source_id", row["engine_source_id"])
    parameters = getattr(args, "source_parameters", None)
    cycle = parse_cycle(args.cycle)
    requested = parse_hours(args.hours)
    cadence = spec["cadence_hours"]
    if requested[0] % cadence or requested[-1] % cadence:
        raise IntermediateRefusal("requested endpoints must lie on the source table's lead cadence")
    hours = range(requested[0], requested[-1] + 1, cadence)
    # The box the other two roads take, from the cull grid (--grid, what the regional door passes since 0.6.2), a
    # plan or a point and reach. THE BREAKAGE THIS PREVENTS (hex start sweep, 25 Nov 2026): this road read only
    # --from-plan or --point, so every region whose edges come from a mapped-composition row (GFS: the site's RRFS
    # start, `regional --source rrfs --boundary-source gfs`) stopped at its intermediate stage with "a mapped
    # regional source needs --from-plan or --point and --radius-km".
    from .hrrr_intermediate import _target_from_arguments
    target, basis = _target_from_arguments(args)
    area = f"{target.south},{target.west},{target.south+(target.ny-1)*target.dlat},{target.west+(target.nx-1)*target.dlon}"
    out = Path(args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    files = []
    started = time.perf_counter()
    for hour in hours:
        moment = cycle + timedelta(hours=hour)
        dest = Path(args.grib_dir).resolve() / f"lead-{hour:03d}"
        dest.mkdir(parents=True, exist_ok=True)
        fetch = [sys.executable, "-m", "woof", "fetch", "--source", engine_source,
                 "--cycle", args.cycle, "--hours", "0", "--forecast-start-hour", str(hour),
                 "--whole-cycle", "--out", str(dest)]
        if parameters:
            fetch += ["--source-parameters", parameters]
        subprocess.run(fetch, check=True)
        inventory = initial_inputs_from_fetch(engine_source, dest, dest / "initial-inputs.json")
        declaration = json.loads(inventory.read_text())
        met = out / met_name(args.prefix, f"{moment:%Y-%m-%d_%H}")
        # The receipt and declarations survive; full canonical weather arrays
        # belong only to this lead and are removed before fetching the next.
        workspace = tempfile.TemporaryDirectory(prefix=f"composition-{hour:03d}-", dir=out)
        work = Path(workspace.name)
        try:
            command = [sys.executable, "-m", "woof.hex.packaged_export", "--source", engine_source,
                       "--profile", spec["profile"], "--valid-time", moment.isoformat(),
                       "--out", str(met), "--work-dir", str(work), "--workers", str(args.workers),
                       "--coverage", "regional", "--target-area", area]
            for path in declaration["input_files"]:
                command += ["--input", path]
            for role, paths in declaration["supplements"].items():
                for path in paths:
                    command += ["--supplement", f"{role}={path}"]
            # A merge changes the initial state only; later lateral forcing remains
            # the background source. Every lead's ordinary output is still retained.
            if hour == requested[0]:
                command += command_arguments(args)
            subprocess.run(command, check=True)
            export = json.loads(met.with_name(met.name + ".receipt.json").read_text())
            evidence = out / f"evidence-{hour:03d}"
            for path in work.rglob("*.json"):
                target_path = evidence / path.relative_to(work)
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target_path)
            expected = row["first_guess"]
            if (export["nfglevels"], export["nfgsoillevels"]) != (expected["nfglevels"], expected["nfgsoillevels"]):
                raise IntermediateRefusal("exported vertical dimensions differ from the source table")
            files.append(dict(path=str(met), sha256=sha256_file(met), valid_time=moment.isoformat(),
                              export_receipt=str(met.with_name(met.name + ".receipt.json"))))
        finally:
            workspace.cleanup()
    receipt = dict(schema="gpuwm-hex.mapped-intermediate-series/v1", source=row["id"],
                   profile=spec["profile"], source_parameters=parameters,
                   cadence_hours=cadence, target_area=area, target_basis=basis, files=files,
                   levels=dict(count=row["first_guess"]["nfglevels"]),
                   elapsed_seconds=time.perf_counter()-started)
    (out / "intermediate-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0
