"""The release legs that are easy to leave out: strict numerics, fast numerics and the speed check.

    python -m tools.battery.gate_legs run --leg strict --out DIR [--workers N]
    python -m tools.battery.gate_legs run --leg fast   --out DIR [--workers N]
    python -m tools.battery.gate_legs speed --config CASE.toml --before BIN/gpuwm --now BIN/gpuwm --geog-root G --out DIR

Each of the first three writes one verdict file, ``DIR/leg-<name>.json``, and ``tools/release/cut/gpu_gate.py`` refuses
to bind a release's results without all three. Run them from the root of the tree at the commit being released, with
the gate's python first on PATH; on a shared card, inside that machine's own pool lease.

What breaks without this file. The strict leg existed from 3.0.18 and was started only by one of the per-release
scripts, which every cut copied by hand: 3.0.18 and 3.0.19 were released with none of its 254 tests run. The suite's
own setup forced strict numerics on every process, so no gate ever ran the fast arithmetic every user gets: the 15
tests of TEMPO's fast column, its water budget among them, skipped at every release. And no step of a release timed a
forecast, so a slower release was found by the people who ran it. One launcher for every leg and a receipt that
names what is missing leave nothing to copy.

Standard library only: it runs before anything of the package is trusted.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

LEG_SCHEMA = "arwen.gate-leg.v1"
#: Card files that may run no test at a release, each with what it reads; a listed file of a leg that runs no test
#: and is not named here fails the leg (gpu_gate.py reads the same list).
WHOLE_FILE_SKIPS = "tools/battery/whole_file_skips.txt"
SPEED_SCHEMA = "arwen.gate-speed.v1"
#: leg -> its list, the environment its processes start with, the marker, and what the process must say of itself.
LEGS = {
    "strict": {
        "manifest": "tools/battery/strict_files.txt",
        "env": {"GPUWM_NUMERICS": "strict", "GPUWM_WRF_EXACT": "1", "GPUWM_WRF_EXACT_DIFFUSION": "1"},
        "marker": "not slow and not network",
        "process": {"numerics": "strict", "wrf_exact": True, "wrf_exact_diffusion": True},
    },
    "fast": {
        "manifest": "tools/battery/fast_files.txt",
        "env": {"GPUWM_NUMERICS": "fast"},
        "marker": "gpu and not slow and not network",
        "process": {"numerics": "fast", "wrf_exact": False, "wrf_exact_diffusion": True},
    },
}
#: Asked of a python started in the leg's own environment. A leg whose variables did not reach its processes would
#: skip what it is for and end green.
PROCESS = ("import json\nfrom woof import numerics, wrf_exact\n"
           "print(json.dumps({'numerics': numerics.mode(), 'wrf_exact': bool(wrf_exact.ENABLED), "
           "'wrf_exact_diffusion': bool(wrf_exact.DIFFUSION_ENABLED)}))\n")
CARD = ("import json, cupy as cp\nfrom cupy_backends.cuda.libs import nvrtc\n"
        "p = cp.cuda.runtime.getDeviceProperties(0)\n"
        "print(json.dumps({'name': p['name'].decode(), 'compute_capability': '%d%d' % (p['major'], p['minor']),"
        " 'driver': cp.cuda.runtime.driverGetVersion(), 'nvrtc': '.'.join(map(str, nvrtc.getVersion())),"
        " 'device_count': cp.cuda.runtime.getDeviceCount()}))\n")
#: A release slower than the last one by more than this is stopped.
SPEED_LIMIT = 1.02


class LegRefused(SystemExit):
    """The leg cannot say anything about the release; the message names why."""


def utc() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def listed(path: Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]


def tree_revision(tree: Path) -> str:
    """The commit of ``tree``: git's, or the stamp the release bundles carry in a tree without git."""
    stamp = tree / ".r6-rev"
    if stamp.is_file():
        return stamp.read_text(encoding="utf-8").strip()
    found = subprocess.run(["git", "-C", str(tree), "rev-parse", "HEAD"], capture_output=True, text=True)
    if found.returncode:
        raise LegRefused(f"gate_legs: {tree} has neither git history nor a .r6-rev stamp; the leg cannot name its commit")
    return found.stdout.strip()


def _ask(python: str, code: str, env: dict, tree: Path) -> dict:
    found = subprocess.run([python, "-c", code], cwd=tree, env=env, capture_output=True, text=True)
    if found.returncode:
        raise LegRefused("gate_legs: a python of this leg could not start: " + found.stderr.strip()[-600:])
    return json.loads(found.stdout.strip().splitlines()[-1])


def leg_environment(name: str, base: dict) -> dict:
    """The environment the leg's processes start with: no numerics choice of the caller's own is left in it."""
    env = {key: value for key, value in base.items() if not key.startswith("GPUWM_WRF_EXACT") and key != "GPUWM_NUMERICS"}
    env.update(LEGS[name]["env"])
    return env


def file_outcomes(junit: Path, files: list[str]) -> dict[str, dict[str, int]]:
    """``{file: {passed, skipped, failed}}`` of a JUnit report, read as gpu_gate reads it."""
    modules = {name.removesuffix(".py").replace("/", "."): name for name in files}
    rows = {name: {"passed": 0, "skipped": 0, "failed": 0} for name in files}
    for case in ET.parse(junit).getroot().iter("testcase"):
        module = case.get("classname") or case.get("name") or ""
        while module and module not in modules:
            module = module.rpartition(".")[0]
        if not module:
            continue
        failed = case.find("failure") is not None or case.find("error") is not None
        rows[modules[module]]["failed" if failed else "skipped" if case.find("skipped") is not None else "passed"] += 1
    return rows


def run_leg(args) -> int:
    leg, tree, out = LEGS[args.leg], Path(args.tree).resolve(), Path(args.out).resolve()
    verdict = out / f"leg-{args.leg}.json"
    if verdict.exists():
        raise LegRefused(f"gate_legs: {verdict} exists; each attempt keeps its own folder")
    files = args.files or listed(tree / leg["manifest"])
    absent = [name for name in files if not (tree / name).is_file()]
    if absent:
        raise LegRefused("gate_legs: the list names files the tree lacks: " + ", ".join(absent[:8]))
    out.mkdir(parents=True, exist_ok=True)
    python = args.python or sys.executable
    env = leg_environment(args.leg, dict(os.environ))
    process = _ask(python, PROCESS, env, tree)
    if process != leg["process"]:
        raise LegRefused(f"gate_legs: the {args.leg} leg's process is {process}, not {leg['process']}")
    card = _ask(python, CARD, env, tree)
    junit, log = out / f"{args.leg}.xml", out / f"{args.leg}.log"
    command = [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-m", leg["marker"], "--timeout=3000",
               "--tb=short", "-rfE", f"--junitxml={junit}", f"--basetemp={out / 'tmp'}"]
    if args.workers > 1:
        command += ["-n", str(args.workers), "--dist", "loadfile"]
    started = utc()
    with open(log, "wb") as handle:
        code = subprocess.run([*command, *files], cwd=tree, env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code not in (0, 1) or not junit.is_file():
        print(log.read_text(encoding="utf-8", errors="replace")[-3000:])
        raise LegRefused(f"gate_legs: the {args.leg} leg stopped (pytest exit {code}); it gives no verdict. Log: {log}")
    rows = file_outcomes(junit, files)
    counts = {key: sum(row[key] for row in rows.values()) for key in ("passed", "skipped", "failed")}
    silent = sorted(name for name, row in rows.items() if not row["passed"] and not row["failed"])
    named = {line.partition("#")[0].strip() for line in listed(tree / WHOLE_FILE_SKIPS)}
    unnamed = [name for name in silent if name not in named]
    record = {
        "schema": LEG_SCHEMA, "leg": args.leg, "revision": tree_revision(tree), "manifest": leg["manifest"],
        "manifest_sha256": sha256(tree / leg["manifest"]), "whole_list": args.files is None, "process": process,
        "card": card, "hostname": socket.gethostname(), "started_utc": started, "ended_utc": utc(),
        "process_exit": code, "counts": counts, "files_that_ran_no_test": silent,
        "report": {"path": junit.name, "sha256": sha256(junit)},
    }
    verdict.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"{args.leg} leg at {record['revision'][:12]}: {counts['passed']} passed, {counts['failed']} failed, "
          f"{counts['skipped']} skipped in {len(files)} files, {started} to {record['ended_utc']}, {verdict}")
    for name in silent:
        print(f"  ran no test: {name}" + ("" if name in unnamed else f" (named in {WHOLE_FILE_SKIPS})"))
    return 1 if counts["failed"] or unnamed else 0


# ----------------------------------------------------------------------------------------------- the speed check


def _go(woof: str, arguments: list[str], env: dict, log: Path) -> None:
    with open(log, "wb") as handle:
        code = subprocess.run([woof, *arguments], env=env, stdout=handle, stderr=subprocess.STDOUT).returncode
    if code:
        print(log.read_text(encoding="utf-8", errors="replace")[-3000:])
        raise LegRefused(f"gate_legs: `{woof} {arguments[0]}` stopped with exit {code}; no timing. Log: {log}")


def speed_verdict(before: list[float], now: list[float], *, limit: float = SPEED_LIMIT) -> dict:
    """The median seconds per forecast hour of both arms, and whether the new one is within ``limit``."""
    old, new = statistics.median(before), statistics.median(now)
    ratio = new / old
    return {"before_s_per_fh": round(old, 3), "now_s_per_fh": round(new, 3), "ratio": round(ratio, 4),
            "limit": limit, "within": round(ratio, 4) <= limit}


def speed_sentence(record: dict) -> str:
    """The line the release notes carry."""
    case = record["case"]
    change = (record["ratio"] - 1) * 100
    how = "as fast as" if abs(change) < 0.5 else f"{abs(change):.1f} % {'slower' if change > 0 else 'faster'} than"
    return (f"Speed: {record['now_s_per_fh']:g} seconds per forecast hour on a {case['nx']} x {case['ny']} x {case['nz']} "
            f"grid at {case['dx_m'] / 1000:g} km (one {record['card']['name']}), {how} {record['before']['version']} "
            f"({record['before_s_per_fh']:g}) on the same card.")


def run_speed(args) -> int:
    out = Path(args.out).resolve()
    verdict = out / "leg-speed.json"
    if verdict.exists():
        raise LegRefused(f"gate_legs: {verdict} exists; each attempt keeps its own folder")
    out.mkdir(parents=True, exist_ok=True)
    config = Path(args.config).resolve()
    env = {key: value for key, value in os.environ.items()
           if not key.startswith("GPUWM_WRF_EXACT") and key != "GPUWM_NUMERICS"}
    arms = {"before": args.before, "now": args.now}
    prepared = {}
    for arm, woof in arms.items():
        # Each arm forecasts from the start it prepared itself, as its users do.
        prep = out / f"prep-{arm}"
        _go(woof, ["go", str(config), "--prepare-only", "--geog-root", args.geog_root, "--outdir", str(prep),
                    "--run-stamp", "off", *(["--data-dir", args.data_dir] if args.data_dir else [])],
            {**env, "CUDA_VISIBLE_DEVICES": ""}, out / f"prep-{arm}.log")
        found = sorted(path.parent for path in prep.rglob("proof.json") if path.parent.name == "prepared")
        if len(found) != 1:
            raise LegRefused(f"gate_legs: {prep} holds {len(found)} prepared starts, expected one")
        prepared[arm] = found[0]
    # One untimed run each first: the first run of a build on a card compiles its kernels.
    order = ["before", "now"] + ["before", "now", "now", "before"] * args.repeats
    walls, facts = {"before": [], "now": []}, {}
    for number, arm in enumerate(order):
        run = out / f"run-{number:02d}-{arm}"
        _go(arms[arm], ["go", str(config), "--prepared-root", str(prepared[arm]), "--geog-root", args.geog_root,
                        "--products", "none", "--no-verify-visuals", "--outdir", str(run), "--run-stamp", "off"],
            env, out / f"run-{number:02d}-{arm}.log")
        # Read by this release's `bench report` for both arms: it reads the run's own files and runs nothing.
        text = subprocess.run([args.now, "bench", "report", str(run), "--json"], env=env, capture_output=True, text=True)
        if text.returncode:
            raise LegRefused("gate_legs: bench report refused the run: " + text.stderr.strip()[-600:])
        report = json.loads(text.stdout)
        if report["run"]["status"] != "PASS":
            raise LegRefused(f"gate_legs: {run} ended {report['run']['status']}; a run that did not finish is no timing")
        facts[arm] = report["run"]
        if number >= 2:
            walls[arm].append(report["s_per_fh"])
        print(f"{arm} {report['run']['version']}: {report['s_per_fh']} s per forecast hour"
              + ("" if number >= 2 else " (warm-up, not counted)"), flush=True)
        for frame in run.rglob("wrfout_*"):
            frame.unlink()
    card = _ask(args.python or sys.executable, CARD, env, Path.cwd())
    grid = facts["now"]["grid"]
    record = {
        "schema": SPEED_SCHEMA, "leg": "speed", "revision": args.revision or tree_revision(Path(args.tree).resolve()),
        "case": {"config_sha256": sha256(config), **grid, "dx_m": facts["now"]["dx_m"], "dt_s": facts["now"]["dt_s"]},
        "card": card, "hostname": socket.gethostname(), "ended_utc": utc(),
        "before": {"version": facts["before"]["version"], "s_per_fh": walls["before"]},
        "now": {"version": facts["now"]["version"], "s_per_fh": walls["now"]},
        **speed_verdict(walls["before"], walls["now"]),
    }
    if grid != facts["before"]["grid"] or facts["now"]["dt_s"] != facts["before"]["dt_s"]:
        raise LegRefused("gate_legs: the two releases ran different grids or time steps; that is no comparison: "
                         f"{facts['before']['grid']} at {facts['before']['dt_s']} s, {grid} at {facts['now']['dt_s']} s")
    record["sentence"] = speed_sentence(record)
    verdict.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(record["sentence"])
    print(verdict)
    if not record["within"]:
        print(f"STOP: {(record['ratio'] - 1) * 100:.1f} % slower than {record['before']['version']}; the limit is "
              f"{(record['limit'] - 1) * 100:g} %")
    return 0 if record["within"] else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="command", required=True)
    run = actions.add_parser("run", help="run the strict or the fast leg and write its verdict")
    run.add_argument("--leg", choices=sorted(LEGS), required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--tree", default=".")
    run.add_argument("--python", help="the gate's python (default: this one)")
    run.add_argument("--workers", type=int, default=1, help="pytest processes at once on the card")
    run.add_argument("--files", nargs="+", help="only these files; the verdict then says it is not the whole list")
    speed = actions.add_parser("speed", help="time the fixed 3 km case on the last release and on this one")
    speed.add_argument("--config", required=True, help="the case (docs/benchmarks.md, the 1050 km row)")
    speed.add_argument("--before", required=True, metavar="GPUWM", help="woof of the last release")
    speed.add_argument("--now", required=True, metavar="GPUWM", help="woof of the wheels being released")
    speed.add_argument("--geog-root", required=True)
    speed.add_argument("--data-dir", help="the case's downloaded files")
    speed.add_argument("--repeats", type=int, default=1, help="rounds of before, now, now, before (default 1)")
    speed.add_argument("--revision", help="the commit --now was built from (default: the tree's)")
    speed.add_argument("--tree", default=".")
    speed.add_argument("--python")
    speed.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    return {"run": run_leg, "speed": run_speed}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
