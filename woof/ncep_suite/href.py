"""`woof href`: HREF v3-style CONUS ensemble products from real members (experimental, opt-in).

  woof href --cycle 2026120812 --hours 1-12 --out href

The members are rows of ``woof/data/ncep_suite/href_sources.json``. HRRR and RRFS v1 are read from NOAA's public
files, the needed records only (:mod:`woof.ncep_suite.href_members`); members written on this machine (`woof hiresw
run`, WOOF-NAM nests) are read under ``--local-root``. ``rw_href`` then writes the HREF set on the card.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "ncep_suite"
TABLE = DATA / "href_conus_v3.tsv"
SOURCES = DATA / "href_sources.json"


def door():
    """The Rust program (env override, source build, bundle, fetched on first use)."""
    from woof.obs.frontdoor import FrontDoor
    return FrontDoor(name="rw_href", env_var="WOOF_RW_HREF", subject="the HREF ensemble-product writer", abi_marker="")


def members_for(sources: dict, asked: str = "", local_root: Path | None = None) -> list[str]:
    """The member rows to read: those named, else every NOAA one, and every local one when --local-root is given."""
    slots = sources["slots"]
    named = [name for name in asked.split(",") if name]
    unknown = [name for name in named if name not in slots]
    if unknown:
        raise SystemExit(f"href: no member row {', '.join(unknown)}; the rows are {', '.join(slots)}")

    def local(name):
        return any("{root}" in url for url in sources["sources"][slots[name]["source"]]["files"].values())

    chosen = named or [name for name in slots if local_root is not None or not local(name)]
    needs = [name for name in chosen if local(name)]
    if needs and local_root is None:
        raise SystemExit(f"href: {', '.join(needs)} are read from files on this machine; name their folder with --local-root")
    return chosen


def write_products(*, cycle: str, hours: str, out: Path, work: Path, slots: list[str], sources: Path = SOURCES,
                   table: Path = TABLE, local_root: Path | None = None, step: int = 1, extra: tuple[str, ...] = (),
                   device: int = 0, name: str = "href") -> int:
    """Read every member's records, run ``rw_href`` over them and say what was written."""
    from woof.ncep_suite.href_members import assemble, hours_read

    datetime.strptime(cycle, "%Y%m%d%H")
    if not re.fullmatch(r"\d+(-\d+)?", hours):
        raise SystemExit(f"{name}: --hours is FIRST-LAST, for example 1-12, not {hours!r}")
    exe = door().require()
    summary = assemble(cycle, hours, work, slots, sources=sources, local_root=local_root or "", step=step)
    have = []
    for slot, report in summary["slots"].items():
        if isinstance(report, str):
            print(f"{name}: member {slot}: {report}")
            continue
        read = hours_read(report)
        gaps = sorted({status for status in report.values() if not status.startswith("ok")})
        print(f"{name}: member {slot}: {read} of {len(report)} hours read" + (f" ({'; '.join(gaps)})" if gaps else ""))
        have += [slot] if read else []
    if not have:
        raise SystemExit(f"{name}: no member has a file for {cycle} {hours}; see {work / f'fetch-{cycle}.json'}")
    command = [str(exe), "--work", str(work), "--cycle", cycle, "--hours", hours, "--out", str(out), "--table", str(table),
               "--slots", ",".join(have), "--device", str(device), *(["--step", str(step)] if step != 1 else []), *extra]
    status = subprocess.run(command).returncode
    if status:
        raise SystemExit(f"{name}: rw_href stopped with exit {status}")
    files = sorted(Path(out).glob("**/ensprod/*.grib2"))
    print(json.dumps({"members": have, "files": len(files), "folder": str(files[0].parent) if files else str(out)}))
    return 0 if files else 1


def cli_main(args) -> int:
    sources = json.loads(SOURCES.read_text(encoding="utf-8"))
    return write_products(cycle=args.cycle, hours=args.hours, out=args.out, work=args.work or args.out / "work",
                          slots=members_for(sources, args.members, args.local_root), local_root=args.local_root,
                          device=args.device)


def add_arguments(parser):
    parser.add_argument("--cycle", required=True, help="YYYYMMDDHH, 00, 06, 12 or 18 UTC")
    parser.add_argument("--hours", default="1-48", help="forecast hours, FIRST-LAST (default 1-48)")
    parser.add_argument("--out", type=Path, required=True, help="products go to OUT/href.YYYYMMDD/ensprod")
    parser.add_argument("--members", default="", metavar="A,B",
                        help="member rows (default HRRR and RRFS v1, the newest run and an older one of each; with "
                             "--local-root every row)")
    parser.add_argument("--local-root", type=Path, help="folder of members made on this machine, such as `woof hiresw run --out`")
    parser.add_argument("--work", type=Path, help="where the members' records are kept (default OUT/work)")
    parser.add_argument("--device", type=int, default=0, help="card number")
