"""NOAA-shaped HiresW ARW product files from one WOOF-ArWen run (experimental, opt-in).

NCEP retired HiresW on 2026-11-03 (Guam aside). The rows in ``configs/ncep-hiresw/`` run its ARW members on WOOF-ArWen
from NCEP's own hiresw.v8 namelists; this door turns such a run into
``hiresw.tCCz.arw_5km.fFF.<domain>.grib2`` plus ``.idx`` in NOAA's record order, grid and identities:

  woof go configs/ncep-hiresw/hiresw_hi_arw.toml --grib2 --outdir runs
  python -m woof.ncep_suite.hiresw post --run runs/<run folder> --domain hi --cycle 2026120112 --out products

Two Rust programs do every array operation, on all cores and the card:

- ``rw_rrfs_upp`` with ``hiresw_extras_profile.json`` writes the records the WOOF post does not (LFTX, PLI, 4LFTX,
  HINDEX, ABSV 500 hPa) on the native grid, one file per hour;
- ``rw_ncep_products`` reads each hour's native GRIB2 pair (``woof go --grib2``), its wrfout, the extras file and
  the frames the 1 h and 3 h windows start at, and writes the product file from the table ``hiresw_arw.json``.

The files carry centre 7 with generating process 254, so no file claims to be NCEP's. Records the run cannot make are
left out and named with their reason in the receipts (``<product>.receipts.jsonl``). Nothing on a default path calls
this module.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import re
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "ncep_suite"
TABLE = DATA / "hiresw_arw.json"
EXTRAS_PROFILE = DATA / "hiresw_extras_profile.json"
DOMAINS = ("conus", "ak", "hi", "pr")
EXTRAS_NAME = "hiresw-extras.t{HH}z.f{FF}.grib2"


def doors():
    """The two Rust front doors this module drives (env override, source build, bundle, on-demand fetch)."""
    from woof.obs.frontdoor import FrontDoor

    writer = FrontDoor(name="rw_rrfs_upp", env_var="WOOF_RW_RRFS_UPP",
                       subject="the NOAA field-set GRIB2 writer", abi_marker="")
    products = FrontDoor(name="rw_ncep_products", env_var="WOOF_RW_NCEP_PRODUCTS",
                         subject="the NCEP product-file writer", abi_marker="")
    return writer, products


FRAME_NAME = re.compile(r"wrfout_d01_\d{4}-\d\d-\d\d_\d\d_\d\d_\d\d")


def history_frames(run: Path) -> list[Path]:
    """The run's wrfout frames in time order (auxiliary streams and sidecar files are not frames)."""
    found = {}
    for p in sorted(run.glob("**/wrfout/wrfout_d01_*")):
        if FRAME_NAME.fullmatch(p.name) and p.is_file():
            found.setdefault(p.name, p)
    return [found[k] for k in sorted(found)]


def _first(run: Path, pattern: str) -> Path | None:
    """The first file under ``run`` matching ``pattern`` (a run folder keeps them below forecast/)."""
    return next(iter(sorted(p for p in run.glob(pattern) if p.is_file())), None)


def model_dt(frame: Path) -> float | None:
    """The model time step a wrfout carries (global attribute DT), or None when it cannot be read."""
    try:
        import netCDF4
    except ImportError:
        return None
    from woof.io.netcdf_serialization import netcdf4_session  # one thread in HDF5 at a time
    with netcdf4_session(), netCDF4.Dataset(frame) as ds:
        return float(ds.getncattr("DT")) if "DT" in ds.ncattrs() else None


def _extras_name(frame: Path, cycle: datetime) -> str:
    """The extras file rw_rrfs_upp writes for one wrfout frame (EXTRAS_NAME at the frame's forecast hour)."""
    valid = datetime.strptime(frame.name[len("wrfout_d01_"):], "%Y-%m-%d_%H_%M_%S")
    ff = int((valid - cycle).total_seconds() // 3600)
    return EXTRAS_NAME.replace("{HH}", f"{cycle:%H}").replace("{FF}", f"{ff:02d}")


def _frame(run: Path, valid: datetime, extras: Path | None, cycle: datetime):
    stamp = valid.strftime("%Y%m%dT%H%M%SZ")
    sfc = _first(run, f"**/grib2/wrfsfc_d01_{stamp}.grib2")
    prs = _first(run, f"**/grib2/wrfprs_d01_{stamp}.grib2")
    hist = _first(run, f"**/wrfout/wrfout_d01_{valid:%Y-%m-%d_%H_%M_%S}")
    if sfc is None or prs is None or hist is None:
        return None
    files = [str(sfc), str(prs)]
    if extras is not None:
        ff = int((valid - cycle).total_seconds() // 3600)
        x = extras / f"hiresw-extras.t{cycle:%H}z.f{ff:02d}.grib2"
        if x.is_file():
            files.append(str(x))
    return {"grib2": files, "history": str(hist)}


def _hour(exe: Path, args, product: str, fhr: int, cycle: datetime, extras: Path | None):
    frames = {}
    for back in (0, 1, 3):
        h = fhr - back
        if h < 0 or (back and h == 0 and fhr == back):
            continue
        f = _frame(args.run, cycle + timedelta(hours=h), extras, cycle)
        if f is not None:
            frames[str(h)] = f
    if str(fhr) not in frames:
        return {"fhr": fhr, "error": "no native GRIB2 pair and wrfout for this hour"}
    req = {"schema": "woof.ncep-products.request/v1", "table": str(args.table), "product": product,
           "cycle": args.cycle, "fhr": fhr, "frames": frames, "out_dir": str(args.out), "threads": args.threads}
    path = args.out / "requests" / f"{product}.f{fhr:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(req, indent=1))
    p = subprocess.run([str(exe), "--request", str(path)], capture_output=True, text=True)
    if p.returncode != 0:
        return {"fhr": fhr, "error": p.stderr.strip()[-2000:], "rc": p.returncode}
    return json.loads(p.stdout)


def post(args) -> int:
    cycle = datetime.strptime(args.cycle, "%Y%m%d%H")
    product = f"hiresw.arw_5km.{args.domain}"
    frames = history_frames(args.run)
    if not frames:
        raise SystemExit(f"hiresw: no wrfout frames under {args.run}; run the row with `woof go ROW --grib2` first")
    writer, products = doors()
    args.out.mkdir(parents=True, exist_ok=True)
    extras = None
    if not args.no_extras:
        extras = args.out / "extras"
        extras.mkdir(exist_ok=True)
    if extras is not None and not all((extras / _extras_name(f, cycle)).is_file() for f in frames):
        # Written once per run: a second `post` over the same --out reuses them (the card step is the extras;
        # the product files are all-core CPU work).
        dt = args.dt if args.dt is not None else model_dt(frames[0])
        cmd = [str(writer.require()), "--out", str(extras), "--profile-json", str(EXTRAS_PROFILE),
               "--file-name", EXTRAS_NAME]
        if dt is not None:
            cmd += ["--dt", repr(dt)]
        cmd += ["--frames", *map(str, frames)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise SystemExit(f"hiresw: rw_rrfs_upp exit {p.returncode} on the extras: {p.stderr.strip()[-1500:]}")
    exe = products.require()
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda h: _hour(exe, args, product, h, cycle, extras), range(args.hours + 1)))
    log = args.out / f"{product}.receipts.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in results))
    bad = [r for r in results if "error" in r]
    written = [r for r in results if "error" not in r]
    print(json.dumps({"product": product, "hours_written": len(written), "hours_failed": len(bad),
                      "records_per_hour": sorted({r["records_written"] for r in written}),
                      "bytes": sum(r["bytes"] for r in written),
                      "seconds_max": max((r["seconds"]["total"] for r in written), default=0),
                      "failed": bad[:3], "receipts": str(log)}))
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m woof.ncep_suite.hiresw",
                                 description="NOAA-shaped HiresW ARW product files from one WOOF-ArWen run (experimental).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("post", help="write the NOAA-shaped product files of one HiresW ARW run")
    p.add_argument("--run", type=Path, required=True, help="the run folder `woof go ROW --grib2` wrote")
    p.add_argument("--domain", choices=DOMAINS, required=True)
    p.add_argument("--cycle", required=True, help="YYYYMMDDHH, the run start")
    p.add_argument("--hours", type=int, default=48)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--table", type=Path, default=TABLE)
    p.add_argument("--jobs", type=int, default=4, help="hours written at once")
    p.add_argument("--threads", type=int, default=None, help="cores each hour uses (default all)")
    p.add_argument("--dt", type=float, default=None, help="model time step in s (default: the wrfout DT)")
    p.add_argument("--no-extras", action="store_true",
                   help="leave out the five records rw_rrfs_upp writes (LFTX, PLI, 4LFTX, HINDEX, ABSV)")
    args = ap.parse_args(argv)
    return post(args)


if __name__ == "__main__":
    sys.exit(main())
