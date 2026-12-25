"""SREF v7.1 mock: the ARW half on WOOF-ArWen through the ensemble switch, the NMMB half on WOOF-NAM.

NCEP retired SREF on 2026-11-03 12Z (SCN 26-47). This module turns the member table of record
(woof/data/ncep_suite/sref_v7_members.v1.json: the EMC SREFv7 implementation briefing, pages 4-5) into runs:

  woof sref run --cycle 2026110303 --hours 24 --out sref [--members ctl,p1]
      everything for the ARW half: the configuration below, `woof go`, each member's GRIB2 and the grid 212 mean,
      spread and probability files. `woof sref products --run RUN` writes the files for a run that is there.
  woof sref arw-config --cycle 2026110303 --out sref_arw.toml [--members ctl,p1]
      one WOOF-ArWen configuration: the SREF ARW grid (811 x 583 Lambert, 16 km, 40 levels) and an [ensemble] table
      with recipe "member-roster": each named member's physics selectors, its drier-soil factor and its
      trajectory (GEFS member, or GFS for the ctl), started 3 h into that GEFS/GFS cycle as SREF was.
  woof sref nmb-roster --out sref_nmb.json
      the WOOF-NAM roster for `woof-nam ensemble` (woof-nam ships the same file as parm/ensembles/sref_v7_nmb.json).
  woof sref table
      the 26 members, their recipe and which engine runs each today.
  woof sref rw-href-sources --out sref_rw_href_sources.json
      the member sources file for rw-href (--layout sref --grid 212): one slot per member of the table, reading
      the members' own GRIB2 (WOOF-NAM awphys, WOOF-ArWen export-grib2) under --local-root.

Everything about a member is a row of the table; nothing here knows a member by name.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / "data" / "ncep_suite" / "sref_v7_members.v1.json"


def table(path: Path = TABLE) -> dict:
    t = json.loads(Path(path).read_text())
    if t.get("schema") != "gpuwm-sref-members.v1":
        raise SystemExit(f"sref: {path} is not a gpuwm-sref-members.v1 table")
    return t


def start_and_cycle(cycle: str) -> tuple[datetime, datetime]:
    """An SREF cycle (03/09/15/21Z) and the GEFS/GFS cycle 3 h before it whose f003 it starts from."""
    start = datetime.strptime(cycle, "%Y%m%d%H")
    t = table()
    if start.hour not in t["cycles_utc"]:
        raise SystemExit(f"sref: SREF cycles are {t['cycles_utc']} UTC, not {start:%H}Z")
    return start, start - timedelta(hours=3)


def _toml_value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    raise TypeError(type(v))


# The shared ARW configuration every member keeps (geometry and clock are source-bound in member-roster: a member
# may change physics selectors only). 40 levels to 50 hPa, WRF's own default eta ladder (the SREF eta_levels are in
# fix/ files the public repo does not carry).
# 41 interfaces to 50 hPa: the ladder woof domain emits for nz = 40 (SREF's own eta_levels are in fix/ files the
# public repo does not carry).
ETA_LEVELS_40 = [
    1.0, 0.99721275, 0.9938085, 0.98966975, 0.98464700, 0.97843875, 0.970807, 0.96156075, 0.950384, 0.93686075,
    0.92018, 0.90017175, 0.876279, 0.8479155, 0.8138435, 0.7736275, 0.726976, 0.673477, 0.61273, 0.545413,
    0.479965, 0.421477, 0.3692165, 0.323139, 0.282108, 0.24543625, 0.212664, 0.18354975, 0.157834, 0.134846,
    0.1142975, 0.09593725, 0.07979, 0.06537375, 0.052494, 0.0409825, 0.030775, 0.021744, 0.0136625, 0.006448, 0.0,
]

SHARED = {
    "nz": 40, "eta_levels": ETA_LEVELS_40, "p_top": 5000.0, "ztop": 20000.0, "hybrid_opt": 2, "etac": 0.2, "base_temp": 290.0,
    "time_step_sound": 4, "epssm": 0.5, "emdiv": 0.01, "smdiv": 0.1, "hypsometric_opt": 2,
    "h_sca_adv_order": 5, "moist_adv_opt": 1, "w_damping": 1, "damp_opt": 3, "zdamp": 5000.0, "dampcoef": 0.2,
    "khdif": 0.0, "kvdif": 0.0, "km_opt": 4, "diff_6th_opt": 2, "diff_6th_slopeopt": 1, "spec_zone": 1, "relax_zone": 4,
    "terrain_opt": 1, "top_lid": False, "moist": True, "moist_cq": True, "map_proj": 1,
    "sf_urban_physics": 0, "nwp_diagnostics": 1, "uh_layers": 1,
}


def _fetch_area(g: dict, margin_deg: float = 5.0) -> str:
    """[fetch].area "south,west,north,east" covering the Lambert grid with a margin: the grid's edge points through
    the spherical Lambert conformal inverse (WRF's sphere, R = 6370 km). A footprint wider than 300 degrees of
    longitude (the SREF ARW grid reaches 87 N) takes the full band, as the domain wizard does."""
    import math
    r = 6370000.0
    p1, p2, p0 = (math.radians(g[k]) for k in ("truelat1", "truelat2", "ref_lat"))
    n = (math.log(math.cos(p1) / math.cos(p2))
         / math.log(math.tan(math.pi / 4 + p2 / 2) / math.tan(math.pi / 4 + p1 / 2)))
    f = math.cos(p1) * math.tan(math.pi / 4 + p1 / 2) ** n / n
    rho0 = r * f / math.tan(math.pi / 4 + p0 / 2) ** n
    nx, ny, dx = g["e_we"], g["e_sn"], float(g["dx_m"])
    lats, lons = [], []
    edge = [(i, j) for i in range(nx) for j in (0, ny - 1)] + [(i, j) for j in range(ny) for i in (0, nx - 1)]
    for i, j in edge:
        x, y = (i - (nx - 1) / 2) * dx, (j - (ny - 1) / 2) * dx
        rho = math.copysign(math.hypot(x, rho0 - y), n)
        lats.append(math.degrees(2 * math.atan((r * f / rho) ** (1 / n)) - math.pi / 2))
        lons.append(g["stand_lon"] + math.degrees(math.atan2(x, rho0 - y) / n))
    s, nth = max(-89.7, min(lats) - margin_deg), min(89.71, max(lats) + margin_deg)
    w, e = min(lons) - margin_deg, max(lons) + margin_deg
    if e - w > 300.0 or nth >= 89.0:
        w, e = -180.0, 180.0
    return f"{s:.2f},{w:.2f},{nth:.2f},{e:.2f}"


def arw_config(cycle: str, out: Path, members: list[str] | None = None, geog_root: str | None = None,
               data_dir: str | None = None, history_interval_s: float = 3600.0, hours: int | None = None) -> dict:
    t = table()
    g = t["grid"]["arw"]
    start, src_cycle = start_and_cycle(cycle)
    rows = [m for m in t["members"] if m["core"] == "arw" and (not members or m["member"] in members)]
    if not rows:
        raise SystemExit(f"sref: no ARW members match {members}")
    first = rows[0]["mock"]["physics"]
    hours = int(t["hours"]) if hours is None else int(hours)
    if hours < 3 or hours % 3:
        raise SystemExit(f"sref: a run is 3 h or longer, in 3 h steps (the grid 212 files are 3-hourly), not {hours}")
    lines = [
        "# SREF v7.1 mock, ARW members (WOOF-ArWen through the ensemble switch).",
        f"# Written by woof sref arw-config --cycle {cycle}.",
        "# Member table of record: woof/data/ncep_suite/sref_v7_members.v1.json (EMC SREFv7 briefing pp. 4-5).",
        f"# Members: {', '.join(m['member'] for m in rows)}. SREF cycle {start:%Y-%m-%d %H}Z starts 3 h into the "
        f"{src_cycle:%H}Z GEFS/GFS cycle.",
        "",
        "[experiment]",
        f'name = "sref-arw-{start:%Y%m%d%H}"',
        f"start_time = {start:%Y-%m-%dT%H:%M:%S}",
        f"run_seconds = {hours * 3600.0}",
        "feedback = 0", "smooth_option = 0", "blend_width = 5", "spec_bdy_width = 5", "restart_interval_s = 0.0",
        "",
        "[projection]",
        f'map_proj = "{g["map_proj"]}"', f"ref_lat = {g['ref_lat']}", f"ref_lon = {g['ref_lon']}",
        f"truelat1 = {g['truelat1']}", f"truelat2 = {g['truelat2']}", f"stand_lon = {g['stand_lon']}",
        "",
        "[shared]",
    ]
    shared = dict(SHARED, **first)
    lines += [f"{k} = {_toml_value(v)}" for k, v in shared.items()]
    lines += [
        "",
        "[[domain]]",
        "grid_id = 1", "parent_id = 0", "i_parent_start = 1", "j_parent_start = 1", "parent_grid_ratio = 1",
        "parent_time_step_ratio = 1",
        f"nx = {g['e_we'] - 1}", f"ny = {g['e_sn'] - 1}", f"time_step = {g['time_step_s']}", f"dx = {float(g['dx_m'])}",
        "specified = true", "nested = false", f"history_interval_s = {history_interval_s}", "radt = 15.0",
        f"cu_physics = {first.get('cu_physics', 1)}", "cudt_minutes = 0.0", "diff_6th_factor = 0.12",
        "",
        "[fetch]",
        f'source = "{rows[0]["mock"]["trajectory"]["source"]}"',
        f'cycle = "{src_cycle:%Y-%m-%dT%H}"',
        f"hours = {hours + 3}",
        "cadence = 3",
        f"forecast_start_hour = {int((start - src_cycle).total_seconds() // 3600)}",
    ]
    # A crop only where the source has a subsetting service (GFS NOMADS); GEFS publishes whole objects and
    # woof fetch refuses a crop on it (prep maps the files onto the grid).
    from woof.fetch import fetch_accepts_area
    if fetch_accepts_area(rows[0]["mock"]["trajectory"]["source"]):
        lines.append(f'area = "{_fetch_area(g)}"')
    if rows[0]["mock"]["trajectory"]["member"]:
        lines.append(f'member = "{rows[0]["mock"]["trajectory"]["member"]}"')
    if data_dir:
        lines.append(f'out = "{data_dir}"')
    if geog_root:
        lines += ["", "[static]", f'geog_root = "{geog_root}"']
    lines += ["", "[ensemble]", 'recipe = "member-roster"', f"members = {len(rows)}", "keep_member_files = true"]
    for m in rows:
        lines += ["", "[[ensemble.member_variants]]", f'name = "{m["file_token"].replace(".", "-")}"',
                  f"physics = {_toml_value(m['mock']['physics'])}"]
        if m["mock"]["surface"]:
            lines.append(f"surface = {_toml_value(m['mock']['surface'])}")
    for m in rows:
        tr = m["mock"]["trajectory"]
        lines += ["", "[[ensemble.trajectories]]", f'source = "{tr["source"]}"', f'cycle = "{src_cycle:%Y-%m-%dT%H}"']
        if tr["member"]:
            lines.append(f'member = "{tr["member"]}"')
    Path(out).write_text("\n".join(lines) + "\n")
    return {"out": str(out), "members": [m["member"] for m in rows], "start": f"{start:%Y-%m-%dT%H}",
            "source_cycle": f"{src_cycle:%Y-%m-%dT%H}"}


SOURCES = Path(__file__).resolve().parents[1] / "data" / "ncep_suite" / "sref_sources.json"


def rw_href_sources(out: Path, base: Path = SOURCES) -> dict:
    """rw-href sources (tables/sources.json layout) for the SREF members: the field rows and file patterns of
    each core live in sref_sources.json; the slots (one per member, named <core>_<member>) come from the member
    table, so a member added there is a slot here."""
    b = json.loads(Path(base).read_text())
    t = table()
    slots = {}
    for m in t["members"]:
        name = f"{m['core']}_{m['member']}"
        slots[name] = {"source": f"sref_{m['core']}", "member": m["member"], "lag": 0,
                       "label": f"{m['file_token']} ({m['mock']['engine'] if 'engine' in m['mock'] else m['core']}): "
                                f"{m['sref']['cumulus']}/{m['sref']['pbl_sfc']}/{m['sref']['microphysics']}/"
                                f"{m['sref']['radiation']}, {m['sref']['soil']} soil, LBC {m['sref']['lbc']}"}
    r = {"_doc": b["_doc"], "levels": b["levels"], "keys": b["keys"], "sources": b["sources"], "slots": slots}
    Path(out).write_text(json.dumps(r, indent=1) + "\n")
    return {"out": str(out), "slots": len(slots)}


def nmb_roster(out: Path) -> dict:
    t = table()
    members = []
    for m in t["members"]:
        if m["core"] != "nmb":
            continue
        mem = m["mock"]["trajectory"]["member"] or "c00"
        members.append({"name": m["member"], "source_member": mem, "configfile": m["mock"]["configfile"],
                        "recipe": {"sref": m["sref"]}})
    r = {"schema": "woof-nam-roster.v1", "name": "sref_v7_nmb", "domain": t["grid"]["nmb"]["domain"],
         "source": "gefs", "members": members}
    Path(out).write_text(json.dumps(r, indent=1) + "\n")
    return {"out": str(out), "members": len(members)}


PRODUCT_TABLE = Path(__file__).resolve().parents[1] / "data" / "ncep_suite" / "sref_212_v7.tsv"


def run(args) -> int:
    """The ARW half from a cycle to its grid 212 files."""
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = root / f"sref_arw_{args.cycle}.toml"
    made = arw_config(args.cycle, config, [m for m in args.members.split(",") if m], args.geog_root, hours=args.hours)
    print(f"sref: {config} ({len(made['members'])} members)")
    runs = root / f"run-{args.cycle}"
    command = [sys.executable, "-m", "woof.cli", "go", str(config), "--outdir", str(runs)]
    status = subprocess.run([*command, "--dry-run"] if args.dry_run else command).returncode
    if status or args.dry_run:
        return status
    args.run = runs
    return products(args)


def member_histories(run: Path) -> dict[int, list[Path]]:
    """Each member's history files in the newest ensemble under ``run`` (`woof go` or `woof run`)."""
    folders = {}
    for path in sorted(Path(run).glob("**/members/member-*/**/wrfout_d01_*")):
        if path.is_file() and path.suffix != ".json":
            parts = path.parts
            at = max(i for i, part in enumerate(parts) if part == "members")
            folders.setdefault(Path(*parts[:at + 1]), {}).setdefault(int(parts[at + 1].split("-")[1]), []).append(path)
    if not folders:
        raise SystemExit(f"sref: no member history files under {run}; its config needs [ensemble] keep_member_files = true")
    return folders[max(folders, key=lambda folder: folder.stat().st_mtime)]


def products(args) -> int:
    """Each member's GRIB2, then the ensemble files on grid 212 with ``rw_href``."""
    from woof.ncep_suite import href

    root, asked = args.out.resolve(), [m for m in args.members.split(",") if m]
    rows = [m["member"] for m in table()["members"] if m["core"] == "arw" and (not asked or m["member"] in asked)]
    histories = member_histories(args.run)
    if len(histories) != len(rows):
        raise SystemExit(f"sref: {args.run} holds {len(histories)} members and the ARW table {len(rows)}; name the "
                         "members it was made with (--members)")
    for index, name in enumerate(rows):
        folder = root / "sref-arw" / name / "grib2"
        if len(list(folder.glob("wrfprs_d01_*.grib2"))) >= len(histories[index]):
            continue
        command = [sys.executable, "-m", "woof.cli", "export-grib2", *map(str, histories[index]), "--out", str(folder)]
        if subprocess.run(command).returncode:
            raise SystemExit(f"sref: the GRIB2 of member {name} was not written")
    sources = root / "sref_sources.json"
    rw_href_sources(sources)
    last = args.hours if args.hours is not None else (max(len(files) for files in histories.values()) - 1) // 3 * 3
    return href.write_products(
        cycle=args.cycle, hours=f"3-{last}", out=root, work=root / f"work-{args.cycle}",
        slots=[f"arw_{name}" for name in rows], sources=sources, table=PRODUCT_TABLE, local_root=root, step=3, name="sref",
        extra=("--grid", "212", "--layout", "sref", "--bucket-h", "3"), device=args.device)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="woof sref", description=__doc__.split("\n\n")[0])
    add_arguments(ap)
    return cli_main(ap.parse_args(argv))


def add_arguments(ap) -> None:
    sub = ap.add_subparsers(dest="sref_command", required=True)
    for command, text in (("run", "run the ARW members of a cycle and write the grid 212 ensemble files"),
                          ("products", "write the grid 212 ensemble files of a finished run")):
        p = sub.add_parser(command, help=text)
        p.add_argument("--cycle", required=True, help="SREF cycle YYYYMMDDHH (03, 09, 15 or 21 UTC)")
        p.add_argument("--out", type=Path, required=True,
                       help="folder for the configuration, the run and the grid 212 files")
        p.add_argument("--members", default="", help="comma list (default: all 13 ARW members)")
        p.add_argument("--device", type=int, default=0, help="card number for the product files")
        if command == "run":
            p.add_argument("--hours", type=int, default=None, help="run length in 3 h steps (default 87, NCEP's own)")
            p.add_argument("--geog-root", default=None,
                           help="geography folder for the members' preparation (default: the staged WPS_GEOG tree)")
            p.add_argument("--dry-run", action="store_true", help="write the config and print the plan; run nothing")
        else:
            p.add_argument("--run", type=Path, required=True, help="the run folder")
            p.add_argument("--hours", type=int, default=None, help="last hour (default: what the run holds)")
    a1 = sub.add_parser("arw-config")
    a1.add_argument("--cycle", required=True, help="SREF cycle YYYYMMDDHH (03, 09, 15 or 21 UTC)")
    a1.add_argument("--out", type=Path, required=True, help="the ARW ensemble configuration file to write")
    a1.add_argument("--members", default="", help="comma list (default: all 13 ARW members)")
    a1.add_argument("--geog-root", default=None,
                    help="geography folder written into the configuration (default: the staged WPS_GEOG tree)")
    a1.add_argument("--data-dir", default=None, help="folder the configuration fetches its source data into")
    a1.add_argument("--history-interval-s", type=float, default=3600.0,
                    help="seconds between history files (default 3600)")
    a2 = sub.add_parser("nmb-roster")
    a2.add_argument("--out", type=Path, required=True, help="the NMMB member roster JSON to write")
    sub.add_parser("table")
    a3 = sub.add_parser("rw-href-sources")
    a3.add_argument("--out", type=Path, required=True, help="the rw-href sources JSON to write")


def cli_main(a) -> int:
    command = a.sref_command
    if command in ("run", "products"):
        return {"run": run, "products": products}[command](a)
    if command == "arw-config":
        print(json.dumps(arw_config(a.cycle, a.out, [x for x in a.members.split(",") if x], a.geog_root,
                                    a.data_dir, a.history_interval_s)))
    elif command == "nmb-roster":
        print(json.dumps(nmb_roster(a.out)))
    elif command == "rw-href-sources":
        print(json.dumps(rw_href_sources(a.out)))
    else:
        for m in table()["members"]:
            mk = m["mock"]
            runs = mk.get("runs_today", True)
            print(f"{m['file_token']:<14} {m['sref']['ic']:<5} {m['sref']['lbc']:<7} "
                  f"{m['sref']['cumulus']:<16} {m['sref']['pbl_sfc']:<5} {m['sref']['microphysics']:<10} "
                  f"{m['sref']['radiation']:<10} {m['sref']['soil']:<7} "
                  f"{'runs' if runs else 'port: ' + ', '.join(mk['port_items'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
