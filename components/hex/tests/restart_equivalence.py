"""Experimental real-run restart differential. Run this file with --help.

Use a fresh, dedicated output directory and absolute input names. The run
command reuses the original forecast length. All runs must use the same
device, build, and numerics. Pass a pool command ending in -- via --prefix.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


def stamp(name):
    match = re.search(r"(\d{4})-?(\d\d)-?(\d\d)[_T ]?(\d\d)[:_.-]?(\d\d)[:_.-]?(\d\d)", name)
    if not match:
        raise ValueError(f"missing valid time in {name}")
    return datetime(*map(int, match.groups()))


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def netcdf(binary, a, b):
    proc = subprocess.run([binary, a, b], capture_output=True, text=True)
    if proc.returncode not in (0, 1):
        raise ValueError(f"cannot compare {a} and {b}: {proc.stderr}")
    rows = {}
    for line in proc.stdout.splitlines():
        key, kind, count, failed, first = line.split("\t")
        rows[key] = [int(kind), int(count), int(failed), first]
    if not rows or (proc.returncode == 1) != any(row[2] for row in rows.values()):
        raise ValueError(f"invalid comparator response for {a}")
    return rows


def compare(binary, reference, resumed, cut, *, in_place=False):
    if reference.samefile(resumed):
        raise ValueError("two independent forecasts are required")
    original = inventory(reference)
    actual = inventory(resumed)
    expected = {k: v for k, v in original.items() if in_place or k == "meta/zgrid.nc" or stamp(v.name) > cut}
    if not any(is_history(v) and stamp(v.name) > cut for v in expected.values()):
        raise ValueError("no history after the cut")
    # Auxiliary streams may have a cadence different from history. Require the
    # entire suffix in both directions, including every child and every member.
    if expected.keys() != actual.keys():
        raise ValueError(f"missing {sorted(expected.keys()-actual.keys())}, "
                         f"extra {sorted(actual.keys()-expected.keys())}")
    result = dict(cut=cut.isoformat(), files={}, numeric_values=0, differences=0, bound_ulp=0)
    for key in sorted(expected):
        a, b = expected[key], actual[key]
        if a.samefile(b):
            raise ValueError(f"same input file twice: {a}")
        rows = read_words(binary, a, b)
        left, right = file_hash(a), file_hash(b)
        values = sum(n for ty, n, _, _ in rows.values() if ty != 2)
        failed = sum(row[2] for row in rows.values())
        if not values:
            raise ValueError(f"empty comparison for {a}")
        result["files"][key] = dict(numeric_values=values, differences=failed,
                                    byte_identical=left == right, sha256=[left, right], fields=rows)
        result["numeric_values"] += values
        result["differences"] += failed
    return result


def verify_inventory(files, start, expected):
    """Check an independent list of planned frames, even if both runs lost one."""
    from fnmatch import fnmatchcase
    for spec in expected:
        pattern, values = spec.split("=", 1)
        minutes = sorted(int(v) for v in values.split(","))
        actual = sorted((stamp(path.name) - start).total_seconds() / 60
                        for key, path in files.items() if fnmatchcase(key, pattern))
        if minutes != actual:
            raise ValueError(f"{pattern} expected minutes {minutes}, found {actual}")


def require_fields(result, required):
    """Require each named output in every matching compared file."""
    from fnmatch import fnmatchcase
    for spec in required:
        pattern, values = spec.split("=", 1)
        found = False
        for key, record in result["files"].items():
            if fnmatchcase(key, pattern):
                found = True
                missing = set(values.split(",")) - record["fields"].keys()
                if missing:
                    raise ValueError(f"{key} missing required fields {sorted(missing)}")
        if not found:
            raise ValueError(f"no files for required pattern {pattern}")


def write_receipt(path, row):
    path.write_text(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    print(path, "numeric values", row["numeric_values"], "differing words", row["differences"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="fresh proof folder")
    p.add_argument("--start", type=datetime.fromisoformat, required=True, help="original UTC start, no offset")
    p.add_argument("--hours", type=int, nargs="+", default=[1, 2], help="hourly cuts")
    p.add_argument("--mode", choices=("strict", "fast"), required=True)
    p.add_argument("--prefix", default="", help="shell-quoted command prefix for each forecast process")
    p.add_argument("--compare", type=Path, nargs="+", help="uninterrupted folder and one resumed folder per cut")
    p.add_argument("--binary", type=Path, help="prebuilt restart_words executable")
    p.add_argument("--expect", default=[], action="append", metavar="GLOB=M,M,...",
                   help="expected original files by relative name glob and lead minutes (repeatable)")
    p.add_argument("--require", default=[], action="append", metavar="GLOB=FIELD,FIELD,...",
                   help="fields required in every matching compared file (repeatable)")
    add_options(p)
    p.add_argument("command", nargs=argparse.REMAINDER, help="-- followed by forecast arguments")
    args = p.parse_args()
    if args.start.tzinfo or min(args.hours) <= 0 or len(set(args.hours)) != len(args.hours):
        p.error("use naive UTC and distinct positive cuts")
    if args.compare:
        if len(args.compare) != 1 + len(args.hours) or args.command:
            p.error("--compare needs the original and each resumed directory in cut order")
    elif not args.command or len(args.hours) < 2:
        p.error("run mode needs a forecast command and at least two cuts")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        binary = args.binary or Path(tmp) / "restart_words"
        if not args.binary:
            subprocess.run(["rustc", "-O", "--edition=2021", Path(__file__).with_name("restart_words.rs"),
                            "-o", binary], check=True)
        original = args.compare[0] if args.compare else launch(args, None, None)
        files = inventory(original)
        verify_inventory(files, args.start, args.expect)
        frames = {stamp(v.name) for v in files.values() if is_history(v)}
        cuts = [args.start + timedelta(hours=h) for h in args.hours]
        if not args.compare and set(cuts) <= frames:
            p.error("at least one checkpoint must be between history frames")
        failures = 0
        for index, (hour, cut) in enumerate(zip(args.hours, cuts)):
            resumed = args.compare[index+1] if args.compare else launch(args, original, hour)
            row = compare(binary, original, resumed, cut, in_place=getattr(args, "kill_roster", False))
            row.update(mode=args.mode, history_at_cut=cut in frames, start=args.start.isoformat())
            require_fields(row, args.require)
            row.update(expected=args.expect, required=args.require)
            check_extra(args, original, resumed, row)
            write_receipt(args.out / f"cut-{hour}.json", row)
            failures += row["differences"]
    return int(failures > 0)


def run(args, label, argv):
    full = [*shlex.split(args.prefix), *map(str, argv)]
    (args.out / f"{label}.argv.json").write_text(json.dumps(full) + "\n")
    env = dict(os.environ, GPUWM_NUMERICS=args.mode, WOOF_HEX_NUMERICS=args.mode)
    with (args.out / f"{label}.log").open("x") as log:
        subprocess.run(full, stdout=log, stderr=subprocess.STDOUT, env=env, check=True)


def user_args(args):
    return args.command[1:] if args.command[:1] == ["--"] else args.command


def add_options(p):
    pass


def is_history(path):
    return path.name.startswith(("history.", "cuda-history.", "output."))


def inventory(root):
    result = {}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name.endswith((".tmp", ".part", ".partial", ".pending")):
            raise ValueError(f"unpublished output {path}")
        if path.suffix != ".nc":
            continue
        # The driver also stages its input mesh in scratch.
        rel = path.relative_to(root)
        if rel.parts[0] == "scratch" and not is_history(path):
            continue
        if rel.as_posix() != "meta/zgrid.nc":
            stamp(path.name)
        result[rel.as_posix()] = path
    return result


def read_words(binary, a, b):
    return netcdf(binary, a, b)


def check_column(args, original, resumed, row):
    reports = [root / "forecast-receipt.json" for root in (original, resumed)]
    if not any(p.is_file() for p in reports):
        return
    start = datetime.fromisoformat(row["start"])
    cut = datetime.fromisoformat(row["cut"])
    row["column"] = []
    clocks = []
    for path, instant in zip(reports, (start, cut)):
        report = json.loads(path.read_text())
        if report["numerics"]["mode"] != args.mode:
            raise ValueError(f"requested mode differs from {path}")
        driver = report["driver_receipt"]
        run = driver["forecast"]
        schedule = run["schedule"]
        steps = run["steps_requested"]
        if (report["status"] != "passed" or driver["status"] != "passed" or run["refusal"]
                or steps <= 0 or run["steps_executed"] != steps):
            raise ValueError(f"incomplete column forecast in {path}")
        contract = run.get("jedi_contract") or {}
        saved = contract.get("restart")
        step = contract.get("start_step", 0)
        dt = schedule["dt_seconds"]
        clocks.append((steps, dt))
        if (stamp(schedule["start_time"]) != start or clocks[0] != clocks[-1]
                or not 0 <= step < steps or step * dt != (instant - start).total_seconds()
                or bool(saved) != (instant != start)
                or (saved and (saved["step"] != step or stamp(saved["valid_time"]) != cut
                               or not saved.get("checkpoint_sha256")))):
            raise ValueError(f"wrong checkpoint or clock in {path}")
        row["column"].append(dict(steps=steps, start_step=step, dt_seconds=dt, sha256=file_hash(path),
                                  checkpoint_sha256=saved["checkpoint_sha256"] if saved else None))
    traces = [root / "step-receipts.jsonl" for root in (original, resumed)]
    if any(p.is_file() for p in traces):
        row["column_physics"] = compare_column_steps(*traces, first=step + 1, end=steps)


def compare_column_steps(reference, resumed, *, first, end):
    """Check model diagnostics in step order, excluding host timings and provenance."""
    if reference.samefile(resumed):
        raise ValueError("same physics ledger twice")

    def rows(path, begin):
        with path.open() as stream:
            for expected in range(begin, end + 1):
                line = stream.readline()
                if not line:
                    raise ValueError(f"{path} ended early, expected step {expected}")
                item = json.loads(line)
                if item["step"] != expected:
                    raise ValueError(f"{path} expected step {expected}, got {item['step']}")
                if expected < first:
                    continue
                backend = item["backend"]
                record = {k: backend[k] for k in ("arwen_step_index", "start_time_seconds",
                                                  "end_time_seconds", "cadence") if k in backend}
                record["recovery_time"] = item["recovery"]["time_seconds"]
                record["gwdo_calls"] = backend.get("gwdo", {}).get("committed_calls")
                record["lagged_heating"] = backend.get("lagged_heating", {}).get("carried")
                record["surface"] = item.get("arwen_v2_surface_execution")
                yield json.dumps(record, sort_keys=True, allow_nan=False).encode()
            if stream.readline():
                raise ValueError(f"{path} has extra physics steps")

    digest = hashlib.sha256()
    for step, (a, b) in enumerate(zip(rows(reference, 1), rows(resumed, first), strict=True), first):
        if a != b:
            raise ValueError(f"column physics differs at step {step}: {a!r} vs {b!r}")
        digest.update(a + b"\n")
    return dict(steps=end - first + 1, sha256=digest.hexdigest())


def check_extra(args, original, resumed, row):
    row["history_count"] = sum(is_history(Path(k)) for k in row["files"])
    reports = [root / "native-physics-receipt.json" for root in (original, resumed)]
    if not any(p.is_file() for p in reports):
        return check_column(args, original, resumed, row)
    offset = (datetime.fromisoformat(row["cut"]) - datetime.fromisoformat(row["start"])).total_seconds()
    row["native"] = []
    origin = datetime.fromisoformat(row["start"])
    clocks = []
    for path, seconds in zip(reports, (0, offset)):
        report = json.loads(path.read_text())
        request = json.loads(path.with_name("native-physics-request.json").read_text())
        if request["numerics"]["mode"] != args.mode:
            raise ValueError(f"requested mode differs from {path}")
        if not report["completed"] or report["steps_completed"] != report["steps_requested"]:
            raise ValueError(f"incomplete native forecast in {path}")
        if report.get("clock_offset_seconds", 0) != seconds:
            raise ValueError(f"wrong restart offset in {path}")
        from fractions import Fraction
        dt = Fraction(str(request["dt"]))
        begin, end = stamp(request["start"]), stamp(request["stop"])
        steps = report["steps_completed"]
        clocks.append((dt, end))
        if (stamp(request["initial_time"]) != origin or begin != origin + timedelta(seconds=seconds)
                or request["steps"] != steps or steps <= 0 or dt <= 0
                or dt * steps != (end - begin).total_seconds() or clocks[-1] != clocks[0]):
            raise ValueError(f"inconsistent native forecast clock in {path}")
        row["native"].append(dict(steps=steps, offset_seconds=seconds, dt=str(dt),
                                  stop=end.isoformat(), sha256=file_hash(path)))


def checkpoint(root, start, hour):
    when = start + timedelta(hours=hour)
    choices = [p for p in root.glob("checkpoint.*.pkl")
               if p.name in (f"checkpoint.f{hour:03d}.pkl", f"checkpoint.t{hour*3600:08d}.pkl")
               or (not p.name.startswith(("checkpoint.f", "checkpoint.t")) and stamp(p.name) == when)]
    if len(choices) != 1:
        raise ValueError(f"expected one sealed checkpoint at {when}, got {choices}")
    return choices[0]


def launch(args, original, hour):
    label = f"resume-{hour}" if original else "straight"
    folder = args.out / label
    argv = ["woof hex", "forecast", *user_args(args), "--numerics", args.mode,
            "--no-products", "--out", folder]
    if original:
        argv += ["--restart-from", checkpoint(original, args.start, hour)]
    else:
        argv += ["--checkpoint-hours", ",".join(map(str, args.hours))]
    run(args, label, argv)
    return folder


if __name__ == "__main__":
    raise SystemExit(main())
