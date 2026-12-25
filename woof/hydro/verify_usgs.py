"""NextGen gauge verification CLI (worldwide gauge rows). All decode, matching and numerical work runs in Rust."""
from __future__ import annotations
import argparse
import os
from pathlib import Path
import shutil
import subprocess


def _binary() -> str:
    from woof import bridges
    configured = os.environ.get("WOOF_NEXTGEN_VERIFY")
    if configured:
        if not Path(configured).is_file():
            raise FileNotFoundError(f"WOOF_NEXTGEN_VERIFY names a missing executable: {configured}")
        return str(Path(configured).resolve())
    name = bridges.executable_name("rw_nextgen_verify")
    checkout = Path(__file__).resolve().parents[2] / "tools" / "nextgen_verify"
    for candidate in (checkout / "target" / "release" / name, checkout / "target" / "debug" / name):
        if candidate.is_file():
            return str(bridges.accept_resolved(candidate.resolve()))
    installed = bridges.find_artifact("WOOF_NEXTGEN_VERIFY", name)
    if installed is None and bridges.fetch_on_demand("rw_nextgen_verify"):
        # On demand since 2.9.3 (not in recast-woof-rda): staged from this release's bundle.
        installed = bridges.find_artifact("WOOF_NEXTGEN_VERIFY", name)
    if installed:
        return str(installed)
    found = shutil.which("rw_nextgen_verify")
    if found:
        return found
    failure = bridges.on_demand_failure("rw_nextgen_verify")
    raise RuntimeError(
        "the NextGen gauge verification executable (rw_nextgen_verify) is not built or not found"
        + (f"; {failure}" if failure else "") + ".\n"
        + bridges.artifact_remedy(env_var="WOOF_NEXTGEN_VERIFY", filename=name,
                                  subject="the NextGen gauge verification executable",
                                  crate_relative="tools/nextgen_verify",
                                  artifact="rw_nextgen_verify"))


def _execute(args: argparse.Namespace) -> int:
    command = args.verify_command
    table = str(getattr(args, "table", ""))
    if command == "fetch":
        tail = [table, args.source, args.start, args.end, args.out]
    elif command == "import":
        tail = [table, args.layout, args.files, args.out]
    elif command == "score":
        tail = [args.model, args.reference, args.observations, args.out]
    elif command == "compare":
        tail = [args.prediction, args.label, args.observations, args.out]
    elif command == "replay":
        tail = [table, args.source, args.station, args.raw, args.expected, args.out]
    elif command == "stations":
        tail = [args.attributes, args.records, args.station_field, args.feature_field, args.out]
    elif command == "match":
        tail = [table, args.fabric, args.stations, args.out]
    elif command == "match-check":
        tail = [args.fabric, args.matches, args.out]
    elif command == "discover":
        tail = [table, args.source, args.bbox, args.out]
    elif command == "describe":
        tail = [table, args.source, args.out]
    else:
        tail = [args.observations, args.out]
    return subprocess.run([_binary(), command, *map(str, tail)], check=False).returncode


#: Where each command writes, and what each of its own options is: one line of
#: --help apiece, read from what rw_nextgen_verify does with the argument.
_OUT = {
    "fetch": "folder for observations.json, stations.json and the fetch receipt",
    "import": "folder for hydrographs.json and import.json",
    "compare": "folder for comparison.json and the hydrograph pictures",
    "score": "folder for scores.json and the hydrograph pictures",
    "replay": "folder for replay.json",
    "observations": "folder for the observed hydrographs and observed.json",
    "stations": "the station/reach table JSON to write (a receipt is written beside it)",
    "match": "folder for matches.json, gauges.json and match.json",
    "match-check": "the check report JSON to write",
    "discover": "the new gauge table JSON to write, with the stations found",
    "describe": "folder for stations.json; stations already in it are kept and skipped",
}
_FIELDS = {
    "fetch": (("start", "first time to fetch, RFC 3339 with its offset, such as 2024-01-01T00:00:00Z"),
              ("end", "last time to fetch, RFC 3339 with its offset; after --start")),
    "import": (("layout", "the layout row in the gauge table that reads these files"),
               ("files", "a JSON list of the files (CSV, JSON or NetCDF) to import")),
    "compare": (("prediction", "the predicted flows JSON"),
                ("label", "the name the prediction is shown under"),
                ("observations", "the observed flows JSON")),
    "score": (("model", "the model's flows JSON"),
              ("reference", "the reference model's flows JSON, scored beside the model"),
              ("observations", "the observed flows JSON")),
    "replay": (("station", "the station id in the gauge table"),
               ("raw", "a saved raw source response for that station"),
               ("expected", "the observations JSON the replay must reproduce")),
    "observations": (("observations", "the observed flows JSON to draw"),),
    "stations": (("attributes", "the station attributes JSON"),
                 ("records", "JSON pointer to the records in it, with * for every element"),
                 ("station-field", "JSON pointer, inside a record, to the station id"),
                 ("feature-field", "JSON pointer, inside a record, to the reach id")),
    "match": (("fabric", "the hydrofabric GeoPackage whose reaches the gauges are matched to"),
              ("stations", "the station records JSON, as fetch or describe writes it (stations.json)")),
    "match-check": (("fabric", "the hydrofabric GeoPackage whose own gauge links are the check"),
                    ("matches", "the matches.json that match wrote")),
    "discover": (("bbox", "the box to search, MINLON,MINLAT,MAXLON,MAXLAT"),),
    "describe": (),
}


def _arguments(parser: argparse.ArgumentParser) -> None:
    children = parser.add_subparsers(dest="verify_command", required=True)
    for name in ("fetch", "import", "compare", "score", "replay", "observations", "stations", "match", "match-check", "discover", "describe"):
        p = children.add_parser(name)
        p.add_argument("--out", required=True, help=_OUT[name])
        if name in ("fetch", "import", "replay", "match", "discover", "describe"):
            p.add_argument("--table", type=Path, default=Path(__file__).with_name("usgs_table.json"),
                           help="the gauge table: sources, layouts, stations and matching rules "
                                "(default: the bundled usgs_table.json)")
        if name in ("fetch", "replay", "discover", "describe"):
            p.add_argument("--source", default="usgs-continuous",
                           help="the source row in the gauge table (default usgs-continuous)")
        for field, text in _FIELDS[name]:
            p.add_argument("--" + field, required=True, help=text)
        p.set_defaults(func=_execute)


def register_cli(subparsers) -> None:
    _arguments(subparsers.add_parser("verify-usgs", help="Fetch gauges worldwide (USGS, PEGELONLINE, ECCC/HYDAT, BOM), match them to fabric reaches and verify streamflow"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    _arguments(parser)
    return _execute(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
