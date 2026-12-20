"""``woof export-awips``: simulated dual-polarisation volumes, hail size and precipitation type for AWIPS II.

EXPERIMENTAL and opt-in: nothing else runs it, and it changes no forecast and no other product. This module carries
arguments only. The fields, the CF NetCDF and GRIB2 files and the AWIPS II localisation files are made in Rust by
``rw_simradar --awips-request`` (crate ``rw-awips``), the binary that holds the radar scattering tables.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

REQUEST_SCHEMA = "awips-export.request/v1"
#: What ``rw_simradar --awips-abi`` must answer (crates/rw-awips/src/lib.rs ``ABI``). THE BREAKAGE THIS PREVENTS: an
#: rw_simradar older than the export does not know ``--awips-request`` and would fail with its usage line.
ABI = ("rw_simradar --awips-request REQUEST.json schema=awips-export.request/v1 "
       "manifest=awips-export.manifest/v1 formats=grib2,netcdf bands=S,C,X levels=msl,agl,isotherm,native")
#: The 33 heights above sea level (m) of NSSL's merged radar volumes, the default.
MRMS_HEIGHTS_M = (*range(500, 3001, 250), *range(3500, 9001, 500), *range(10000, 19001, 1000))
DEFAULT_AGL_M = (1000, 4000)
DEFAULT_ISOTHERMS_C = (0, -10, -20)
#: A hex run's own scheme names, beside the WRF numbers.
HEX_MICROPHYSICS = {"mp_wsm6": 6, "mp_thompson": 8, "mp_nssl2m": 18, "mp_thompson_aerosols": 28, "mp_p3": 50,
                    "mp_tempo": 900}
LABEL = "export-awips"


def _split(value) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _levels(value, default, option) -> list[float]:
    """``--heights-msl`` and its siblings: a comma list, ``none``, or the default when the option is absent."""
    if value is None:
        return [float(v) for v in default]
    if value.strip().lower() == "none":
        return []
    if value.strip().lower() == "mrms" and option == "--heights-msl":
        return [float(v) for v in MRMS_HEIGHTS_M]
    try:
        return [float(v) for v in _split(value)]
    except ValueError:
        raise ValueError(f"{option} takes numbers separated by commas, or none; got {value!r}") from None


def _microphysics(value) -> int | None:
    if value is None:
        return None
    text = value.strip().lower()
    if text in HEX_MICROPHYSICS:
        return HEX_MICROPHYSICS[text]
    if not text.isdigit():
        raise ValueError(f"--microphysics takes a WRF number or one of {', '.join(HEX_MICROPHYSICS)}; got {value!r}")
    return int(text)


def register_cli(sub) -> None:
    parser = sub.add_parser(
        "export-awips", help="experimental: radar-display volumes (CF NetCDF, GRIB2) for AWIPS II",
        description="Experimental. Write simulated reflectivity, differential reflectivity, specific differential "
                    "phase, correlation coefficient, hail size and precipitation type from forecast history as CF "
                    "NetCDF and GRIB2, with the localisation files AWIPS II needs to name them. "
                    "See docs/awips-export.md.")
    parser.add_argument("inputs", nargs="*", metavar="INPUT",
                        help="history files, run folders, .gz histories or a history ZIP (a hex run: its converted "
                             "Lambert or latitude-longitude files)")
    parser.add_argument("--out", type=Path, help="export folder")
    parser.add_argument("--domains", help="comma-separated d01,d02,... (default: all)")
    parser.add_argument("--times", help="comma-separated UTC valid times, YYYY-MM-DDTHH:MM:SS (default: all)")
    parser.add_argument("--start", help="first UTC valid time to write")
    parser.add_argument("--end", help="last UTC valid time to write")
    parser.add_argument("--formats", default="grib2,netcdf", help="grib2, netcdf or both (default)")
    parser.add_argument("--fields", help="comma-separated fields (--list names them); a named field this forecast's "
                                         "microphysics cannot give refuses the export (default: every field it can)")
    parser.add_argument("--heights-msl", metavar="M,M,...|mrms|none",
                        help="heights above sea level in metres (default mrms: the 33 heights of the MRMS volumes, "
                             "500 to 19000)")
    parser.add_argument("--heights-agl", metavar="M,M,...|none", help="heights above ground in metres (default 1000,4000)")
    parser.add_argument("--isotherms", metavar="C,C,...|none",
                        help="isotherms in degrees Celsius (default 0,-10,-20; write a leading minus as --isotherms=-10)")
    parser.add_argument("--native-levels", action="store_true",
                        help="also write every model level, with its height in the NetCDF file")
    parser.add_argument("--microphysics", metavar="SCHEME",
                        help="the scheme the forecast ran, for a history that does not say (a converted hex run other "
                             "than P3): a WRF number or a hex name (mp_wsm6, mp_thompson, mp_thompson_aerosols, "
                             "mp_nssl2m, mp_tempo)")
    parser.add_argument("--band", choices=("S", "C", "X"), default="S", help="radar band, default S (WSR-88D)")
    parser.add_argument("--operator", choices=("auto", "finite-particle", "bulk"), default="auto",
                        help="scattering operator: auto (default) is finite-particle T-matrix where the microphysics "
                             "has a size-distribution closure (Thompson 8 and 28, Milbrandt-Yau 9, NSSL 18, P3 50 to "
                             "53), else the S-band bulk operator")
    parser.add_argument("--reflectivity", choices=("model", "operator"), default="model",
                        help="reflectivity values: model (default) is the history's REFL_10CM, as every map draws it; "
                             "operator is the scattering operator's own (always, for C and X)")
    parser.add_argument("--min-dbz", type=float, default=0.0,
                        help="differential reflectivity, specific differential phase and correlation coefficient are "
                             "missing below this reflectivity, default 0 dBZ")
    parser.add_argument("--model-name", default="WOOF", help="the model's name in AWIPS II and in the file names")
    parser.add_argument("--no-localization", action="store_true", help="leave the AWIPS II localisation files out")
    parser.add_argument("--append", action="store_true",
                        help="write only the frames the folder does not hold yet; repeat it while a forecast runs")
    parser.add_argument("--threads", type=int, help="Rust worker threads (default: every core)")
    parser.add_argument("--list", action="store_true", help="show every field with its GRIB2 code and AWIPS II name")
    parser.add_argument("--json", action="store_true", help="machine-readable list or progress")
    parser.set_defaults(func=main)


def build_request(args) -> dict:
    if args.out is None:
        raise ValueError("--out is required")
    if not args.inputs:
        raise ValueError("at least one history input is required")
    if args.threads is not None and args.threads < 1:
        raise ValueError("--threads must be positive")
    domains = _split(args.domains)
    if any(len(d) != 3 or d[0] != "d" or not d[1:].isdigit() or d == "d00" for d in domains):
        raise ValueError("--domains uses d01,d02,...")
    levels = {"msl_m": _levels(args.heights_msl, MRMS_HEIGHTS_M, "--heights-msl"),
              "agl_m": _levels(args.heights_agl, DEFAULT_AGL_M, "--heights-agl"),
              "isotherm_c": _levels(args.isotherms, DEFAULT_ISOTHERMS_C, "--isotherms"),
              "native": bool(args.native_levels)}
    request = {"schema": REQUEST_SCHEMA, "inputs": [str(Path(p).resolve()) for p in args.inputs],
               "out": str(args.out.resolve()), "domains": domains, "times": _split(args.times),
               "start": args.start, "end": args.end, "formats": _split(args.formats), "fields": _split(args.fields),
               "levels": levels, "microphysics": _microphysics(args.microphysics), "band": args.band,
               "operator": args.operator, "reflectivity": args.reflectivity,
               "min_dbz": args.min_dbz, "model_name": args.model_name, "localization": not args.no_localization,
               "append": bool(args.append), "threads": args.threads}
    return request


def require_binary() -> Path:
    """The installed ``rw_simradar``, refused by name when it predates this export."""
    from woof import rustwx

    binary = rustwx.require_simulated_radar_binary()
    probe = subprocess.run([str(binary), "--awips-abi"], capture_output=True, text=True, timeout=60,
                           env=rustwx.renderer_env())
    if probe.returncode or probe.stdout.strip() != ABI:
        raise rustwx.SimulatedRadarRefusal(
            f"{binary} does not answer this release's radar-display export contract, so it cannot write these files. "
            "Next: rebuild or re-stage rw_simradar.\n" + rustwx._simulated_radar_remedy())
    return binary


def invoke(binary: Path, request: dict, *, as_json=False, stream=None) -> int:
    from woof.rustwx import renderer_env

    stream = stream or sys.stdout
    with tempfile.TemporaryDirectory(prefix="awips-export-") as scratch:
        path = Path(scratch) / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        # stderr goes to a file, so a full pipe cannot stall the writer.
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
            process = subprocess.Popen([str(binary), "--awips-request", str(path)], stdout=subprocess.PIPE,
                                       stderr=errors, text=True, errors="replace", env=renderer_env())
            reported = False
            said: set[tuple[str, str]] = set()
            try:
                for line in process.stdout:
                    line = line.strip()
                    if as_json:
                        print(line, file=stream, flush=True)
                        reported = True
                        continue
                    try:
                        event = json.loads(line)
                    except ValueError:
                        print(line, file=stream, flush=True)
                        continue
                    reported = _report(event, stream, said) or reported
                status = process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
                process.stdout.close()
            if status and not reported:
                errors.seek(0)
                print(f"{LABEL}: {errors.read().strip() or f'rw_simradar ended with {status}'}", file=sys.stderr)
            return status


def _report(event: dict, stream, said: set) -> bool:
    """One progress line; True when it was the failure itself. A field left out for one reason is named once, not in
    every frame: ``said`` holds what this call has named (manifest.json lists each frame's)."""
    kind = event.get("event")
    if kind == "frame":
        files = ", ".join(f"{f['path']} ({f['bytes'] / 1e6:.1f} MB)" for f in event["files"])
        operator = "no scattering" if event["operator"] == "none" else f"{event['operator']} operator"
        print(f"{event['domain']} {event['valid']}Z: {files}, {event['seconds']:.1f} s, {operator}", file=stream,
              flush=True)
        reasons: dict[str, list[str]] = {}
        for row in event.get("omitted", ()):
            if (row["id"], row["reason"]) not in said:
                said.add((row["id"], row["reason"]))
                reasons.setdefault(row["reason"], []).append(row["id"])
        for reason, ids in reasons.items():
            print(f"  not written: {', '.join(ids)}: {reason}", file=stream, flush=True)
    elif kind == "done":
        held = f", {event['already_written']} already there" if event.get("already_written") else ""
        print(f"{LABEL}: {event['frames']} frames{held}, {event['bytes'] / 1e6:.1f} MB, {event['seconds']:.1f} s in "
              f"{event['out']}", file=stream, flush=True)
    elif kind == "error":
        print(f"{LABEL}: {event['message']}", file=sys.stderr, flush=True)
        return True
    return False


def _print_list(binary: Path, as_json: bool) -> int:
    from woof.rustwx import renderer_env

    result = subprocess.run([str(binary), "--awips-list"], capture_output=True, text=True, timeout=60,
                            env=renderer_env())
    if result.returncode:
        print(f"{LABEL}: {result.stderr.strip()}", file=sys.stderr)
        return result.returncode
    if as_json:
        print(result.stdout.strip())
        return 0
    catalog = json.loads(result.stdout)
    print("EXPERIMENTAL: simulated from a forecast, not observed by a radar")
    for row in catalog["fields"]:
        print(f"{row['id']:<26} {row['grib2']:<9} {row['table']:<11} {row['awips']:<9} {row['units']:<12} {row['name']}")
    return 0


def main(args) -> int:
    from woof.rustwx import SimulatedRadarRefusal

    try:
        request = None if args.list else build_request(args)
        binary = require_binary()
    except (ValueError, SimulatedRadarRefusal) as error:
        print(f"{LABEL}: {error}", file=sys.stderr)
        return 2
    if args.list:
        return _print_list(binary, args.json)
    return invoke(binary, request, as_json=args.json)
