"""Experimental full-grid rank and restart differential through woof hex forecast.

Run this script once per grid, suite, numerics mode and time scheme. Example:

    python tests/split_equals_whole.py --start 2026-11-18T06 --out strict-globe \
        --suite convection_permitting --mode strict --dt 360 --cross \
        --prefix 'gpu-lease.sh split-globe {cards} --est 300 --' -- --init globe.nc

The default matrix seals each 2-hour trajectory at hour 1, runs the remainder
again from that seal on the same layout, and compares both to rank one. Use
--cross to additionally resume the whole native fixed-step seal on each split.
Column and active class seals are indexed by their original partition.
Use --lts for active classes. Use --shared-card only as a smoke test.
--compare WHOLE OTHER --ranks N [--resumed] checks existing directories.
Use --binary for a precompiled tests/restart_words.rs. Store forecasts in a
fresh directory. The lease wraps only the forecast, never the comparisons.

Both modes require identical primitive words, including signs of zeros and
NaN payloads. The fast bound is zero within a single build and GPU family.
Changing ownership must preserve the operand order of each published cell.
This does not compare fast to strict, or either to a different time scheme.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

import restart_equivalence as restart


def fields(binary, left, right):
    proc = subprocess.run([binary, left, right, "--max-abs"], text=True, capture_output=True)
    if proc.returncode not in (0, 1):
        raise ValueError(f"cannot compare {left} and {right}: {proc.stderr}")
    rows = {}
    for line in proc.stdout.splitlines():
        key, kind, total, count, first, peak = line.split("\t")
        peak = float(peak)
        if key in rows or not 0 <= int(count) <= int(total):
            raise ValueError(f"invalid field row for {key}")
        rows[key] = dict(type=int(kind), values=int(total), different=int(count),
                         first=first, max_abs=peak if math.isfinite(peak) else "nonfinite")
    if not any(v["values"] and v["type"] != 2 for v in rows.values()):
        raise ValueError(f"empty comparison for {left}")
    if (proc.returncode == 1) != any(v["different"] for v in rows.values()):
        raise ValueError(f"inconsistent comparison for {left}")
    return rows


def expected_files(root, args, resumed):
    files = restart.inventory(root)
    if "meta/zgrid.nc" not in files:
        raise ValueError(f"missing meta/zgrid.nc in {root}")
    minutes = ",".join(str(m) for m in range(0, args.hours * 60 + 1, args.history_minutes)
                       if not resumed or m > args.cut * 60)
    patterns = ["history.*.nc", "diag.*.nc"] if args.native else ["cuda-history.*.nc"]
    restart.verify_inventory(files, args.start, [f"{pattern}={minutes}" for pattern in patterns])
    return files


def compare_outputs(binary, whole, other, args, resumed=False):
    if whole.samefile(other):
        raise ValueError("comparison needs independent forecast directories")
    left = expected_files(whole, args, False)
    if resumed:
        cut = args.start + timedelta(hours=args.cut)
        left = {k: p for k, p in left.items() if k == "meta/zgrid.nc" or restart.stamp(p.name) > cut}
    right = expected_files(other, args, resumed)
    if left.keys() != right.keys():
        raise ValueError(f"missing {sorted(left.keys()-right.keys())}, extra {sorted(right.keys()-left.keys())}")
    result = dict(files={}, differences=0, numeric_values=0, bound_abs=0, bound_ulp=0, variables={})
    for name in sorted(left):
        a, b = left[name], right[name]
        if a.samefile(b):
            raise ValueError(f"aliased output {name}")
        rows = fields(binary, a, b)
        hashes = [restart.file_hash(p) for p in (a, b)]
        count = sum(v["different"] for v in rows.values())
        result["files"][name] = dict(fields=rows, sha256=hashes, byte_identical=hashes[0] == hashes[1],
                                     differences=count)
        result["differences"] += count
        result["numeric_values"] += sum(v["values"] for v in rows.values() if v["type"] != 2)
        for field, row in rows.items():
            key = f"{a.name.split('.')[0]}/{field}"
            total = result["variables"].setdefault(key, dict(values=0, different=0, max_abs=0))
            total["values"] += row["values"]
            total["different"] += row["different"]
            pair = total["max_abs"], row["max_abs"]
            total["max_abs"] = "nonfinite" if "nonfinite" in pair else max(pair)
    restart.require_fields(result, args.require)
    return result


def devices(args, ranks):
    return [0]*ranks if args.shared_card else list(range(ranks))


def native_class_identity(launch, rows, dt):
    """Compare the rate map and owned census independently of how each class was cut."""
    identity = (launch.get("checkpoint") or {}).get("class_identity") or {}
    sizes = launch.get("owned_cells", ())
    rates = launch["unit_rates"]
    blocks = launch["blocks"]
    if (len(sizes) != len(rows) or sum(sizes) != identity.get("n_cells")
            or identity.get("classes") != len(set(rates)) or identity.get("top_rate") != max(rates)
            or identity.get("base_dt") != dt or not identity.get("rates_sha256")
            or not identity.get("plan_sha256") or blocks != identity.get("blocks")
            or (blocks is not None and blocks != len(rows))):
        raise ValueError("incomplete native class plan or owner count")
    owned = {}
    for i, (size, rate, row) in enumerate(zip(sizes, rates, rows)):
        unit = row.get("rank_execution") or {}
        if (size <= 0 or unit.get("klass") != i or unit.get("rate") != rate
                or unit.get("owned_cells") != size or unit.get("steps") != row["steps_completed"]):
            raise ValueError(f"wrong native class execution at unit {i}")
        owned[str(rate)] = owned.get(str(rate), 0) + size
    return dict(rates_sha256=identity["rates_sha256"], plan_sha256=identity["plan_sha256"],
                owned_columns=owned)


def check_run(root, args, ranks, resumed):
    """Verify the executed route. In particular a silent fixed-step fallback cannot pass LTS."""
    offset = args.cut * 3600 if resumed else 0
    steps = args.hours * 3600 // args.dt
    requested = devices(args, ranks)
    rates = []
    unit_rates = []
    cadence = {}
    if args.native:
        path = root / "native-physics-receipt.json"
        report = json.loads(path.read_text())
        request = json.loads((root / "native-physics-request.json").read_text())
        if (request["numerics"]["mode"] != args.mode or report["physics"]["suite"] != args.suite
                or float(request["dt"]) != args.dt or not report["completed"]
                or restart.stamp(request["start"]) != args.start + timedelta(seconds=offset)
                or restart.stamp(request["stop"]) != args.start + timedelta(hours=args.hours)
                or report["steps_completed"] != report["steps_requested"]
                or report.get("clock_offset_seconds", 0) != offset):
            raise ValueError(f"native mode, suite, completion or clock in {path}")
        missing = report.get("missing_fields", {})
        if any(missing.get(k) for k in ("output", "diagnostics", "surface")):
            raise ValueError(f"missing published native fields in {path}")
        lts = report.get("fullstep_lts")
        launch = report.get("samehost", {})
        actual = launch.get("devices", [0])
        rate = 1
        if launch and (not launch.get("completed") or launch.get("ranks") != ranks
                       or launch.get("steps_completed") != [report["steps_completed"]] * ranks
                       or len(launch.get("owned_cells", ())) != ranks
                       or not all(n > 0 for n in launch["owned_cells"])):
            raise ValueError(f"incomplete fixed ranks in {path}")
        if lts:
            rates = sorted(set(lts["rates"]))
            unit_rates = lts["unit_rates"]
            rate = unit_rates[0]
            actual = lts["rank_devices"]
            classes = report["class_receipts"]
            if (not lts["completed"] or not lts["registers_empty"] or len(classes) != lts["classes"]
                    or sorted(set(unit_rates)) != rates or len(classes) != len(unit_rates)
                    or lts["devices"] != sorted(set(requested))
                    or not all(c and c["completed"] and c["steps_completed"] * r * args.dt + offset == args.hours * 3600
                               for c, r in zip(classes, unit_rates))
                    or (ranks > 1) != bool(lts["blocks"])
                    or (ranks > 1 and lts["blocks"] < ranks)):
                raise ValueError(f"incomplete class launch in {path}")
            cadence = native_class_identity(lts, classes, args.dt)
            if resumed and "class carriers" not in str((lts.get("checkpoint") or {}).get("resume")):
                raise ValueError(f"missing sealed classes in {path}")
        if report["steps_completed"] * rate * args.dt + offset != args.hours * 3600:
            raise ValueError(f"wrong native step count in {path}")
    else:
        path = root / "forecast-receipt.json"
        report = json.loads(path.read_text())
        driver = report["driver_receipt"]
        run = driver["forecast"]
        if (report["numerics"]["mode"] != args.mode or report["status"] != "passed"
                or driver["status"] != "passed" or run.get("refusal") or run["steps_requested"] != steps):
            raise ValueError(f"column mode or completion in {path}")
        contract = run.get("jedi_contract") or {}
        saved = contract.get("restart") or run.get("restart")
        start = saved["step"] if saved else 0
        schedule = run.get("schedule")
        if schedule and (restart.stamp(schedule["start_time"]) != args.start
                         or schedule["dt_seconds"] != args.dt):
            raise ValueError(f"wrong column schedule in {path}")
        # Only fixed same-host ranks count the suffix. A serial column
        # forecast has no nested schema and reports the final step index.
        suffix_only = ranks > 1 and not args.lts
        if suffix_only != (run.get("schema") == "mpas-port.samehost-forecast/v1"):
            raise ValueError(f"wrong column rank schema in {path}")
        if (start * args.dt != offset or bool(saved) != resumed
                or contract.get("start_step", start) != start
                or run["steps_executed"] != (steps-start if suffix_only else steps)):
            raise ValueError(f"wrong column clock or seal in {path}")
        lts = run.get("fullstep_lts")
        actual = run.get("devices", [0])
        if lts:
            actual = lts.get("devices", [0])
            entries = lts.get("block_physics" if ranks > 1 else "class_physics") or []
            if ranks > 1 and (len(entries) < ranks or
                               sorted(e["block"] for e in entries) != list(range(len(entries)))):
                raise ValueError(f"missing or duplicate LTS block in {path}")
            rates = sorted({entry["rate"] for entry in entries})
            unit_rates = [entry["rate"] for entry in entries]
            owned = {str(rate): 0 for rate in rates}
            for entry in entries:
                rate = entry["rate"]
                if (entry["steps"] * rate != steps or entry["step_seconds"] != rate * args.dt
                        or entry["owned_columns"] <= 0):
                    raise ValueError(f"incomplete LTS physics at rate {rate} in {path}")
                alarms = {k: entry[k] for k in ("steps", "radiation", "surface_pbl", "cumulus",
                                                "radiation_times_seconds")}
                if cadence.setdefault(str(rate), alarms) != alarms:
                    raise ValueError(f"inconsistent physics at rate {rate} in {path}")
                owned[str(rate)] += entry["owned_columns"]
            # A repeated device ID cannot distinguish two blocks on one card.
            # Each rate must cover as many columns as its one-card class.
            cadence["owned_columns"] = owned
            cadence["rates_sha256"] = lts["rates_sha256"]
            if not lts["registers_empty_at_end"] or (ranks > 1 and
                    sorted({entry["card"] for entry in entries}) != sorted(set(requested))):
                raise ValueError(f"incomplete LTS blocks in {path}")
    if actual != requested or bool(lts) != args.lts or (args.lts and len(rates) < 2):
        raise ValueError(f"wrong devices or time scheme in {path}: {actual}, rates {rates}")
    return dict(ranks=ranks, devices=actual, rates=rates, resumed=resumed, offset_seconds=offset,
                unit_rates=unit_rates, cadence=cadence, sha256=restart.file_hash(path))


def native_calls(whole, other, args, original, run):
    """Check each local clock against its own rate on one card, including every alarm flag."""
    def files(root, launch):
        if launch["unit_rates"]:
            return [(r, root / f"physics-calls.class{i}.jsonl") for i, r in enumerate(launch["unit_rates"])]
        if launch["ranks"] == 1:
            return [(1, root / "physics-calls.jsonl")]
        return [(1, root / f"physics-calls.rank{i}.jsonl") for i in range(launch["ranks"])]

    def digest(path, rate, resumed):
        stride = rate * args.dt
        skip = run["offset_seconds"] // stride
        length = args.hours * 3600 // stride - (skip if resumed else 0)
        sha = hashlib.sha256()
        with path.open() as stream:
            for index in range(1, length + 1):
                line = stream.readline()
                if not line:
                    raise ValueError(f"short physics calls in {path} at {index}")
                row = json.loads(line)
                if row["step"] != index or not row["calls"]:
                    raise ValueError(f"missing physics calls in {path} at {index}")
                if resumed or index > skip:
                    sha.update(json.dumps(row["calls"], sort_keys=True, allow_nan=False).encode() + b"\n")
            if stream.readline():
                raise ValueError(f"extra physics calls in {path}")
        return sha.hexdigest()

    by_rate = {rate: digest(path, rate, False) for rate, path in files(whole, original)}
    proof = {}
    for rate, path in files(other, run):
        sha = digest(path, rate, bool(run["offset_seconds"]))
        if sha != by_rate[rate]:
            raise ValueError(f"different physics calls at rate {rate} in {path}")
        proof[path.name] = dict(rate=rate, sha256=sha, steps=(args.hours*3600-run["offset_seconds"])//(rate*args.dt))
    return proof


def column_rank_calls(whole, other, ranks, first, end):
    """Compare each rank's committed column alarms with the corresponding whole step."""
    def clock(row):
        backend = row["backend"]
        values = {k: backend[k] for k in ("arwen_step_index", "start_time_seconds",
                                          "end_time_seconds", "cadence")}
        values.update(recovery=row["recovery"]["time_seconds"],
                      gwdo=backend.get("gwdo", {}).get("committed_calls"),
                      lagged=backend.get("lagged_heating", {}).get("carried"))
        return json.dumps(values, sort_keys=True, allow_nan=False).encode()

    forecast = json.loads((other / "forecast-receipt.json").read_text())["driver_receipt"]["forecast"]
    rows = forecast["step_receipts"]
    if len(rows) != end - first + 1:
        raise ValueError("incomplete column step ledger")
    digest = hashlib.sha256()
    with (whole / "step-receipts.jsonl").open() as stream:
        for step in range(1, end + 1):
            line = stream.readline()
            if not line or (reference := json.loads(line))["step"] != step:
                raise ValueError(f"missing whole column step {step}")
            if step < first:
                continue
            row = rows[step - first]
            if row["step"] != step or len(row["ranks"]) != ranks:
                raise ValueError(f"missing column rank or wrong step at {step}")
            expected = clock(reference)
            for rank, entry in enumerate(row["ranks"]):
                if clock(entry) != expected:
                    raise ValueError(f"column physics differs at step {step} rank {rank}")
            digest.update(expected + b"\n")
        if stream.readline():
            raise ValueError("extra whole column steps")
    return dict(ranks=ranks, steps=len(rows), sha256=digest.hexdigest())


def column_diagnostics(whole, other, args, original, run, ranks):
    """Compare owned health envelopes on every commit and LTS integrals at shared times."""
    final = args.hours * 3600 // args.dt
    offset = run["offset_seconds"] // args.dt
    stride = max(original["rates"], default=1)
    extrema = ("rho_min", "exner_min", "theta_m_min", "theta_m_max", "vertical_velocity_abs_max",
               "qv_min", "qv_max", "hydrometeor_min")

    def number(value):
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"nonfinite or missing column diagnostic {value}")
        return float(value)

    def samples(directory, start, count):
        forecast = json.loads((directory / "forecast-receipt.json").read_text())["driver_receipt"]["forecast"]
        rows = forecast.get("step_health", forecast.get("health"))
        steps = range(start + stride, final + 1, stride)
        if not rows or len(rows) != len(steps):
            raise ValueError(f"incomplete column health in {directory}")
        data = {}
        for step, row in zip(steps, rows):
            units = row if isinstance(row, list) else [row]
            if len(units) != count or any(u["step"] != step or u["finite"] is not True for u in units):
                raise ValueError(f"incomplete column health at step {step} in {directory}")
            if step <= offset:
                continue
            for key in extrema:
                reduce = min if key.endswith("_min") else max
                data[step, "health/" + key] = reduce(number(u[key]) for u in units)
            data[step, "health/dry_mass_kg"] = math.fsum(
                number(v) for u in units for v in (u["dry_mass_kg"], *u.get("dry_mass_residual_kg", ())))
        if args.lts:
            # Totals include the initial state on each leg, also the restored cut.
            rows = forecast["fullstep_lts"]["dry_mass_series"]
            interval = max(stride, round(3600 / args.dt / stride) * stride)
            expected = [start] + [s for s in steps if s % interval == 0 or s == final]
            if [r["step"] for r in rows] != expected:
                raise ValueError(f"missing column totals in {directory}")
            for row in rows:
                step = row["step"]
                if step < offset:
                    continue
                if row["seconds"] != step * args.dt or not {"dry_mass", "rho_theta"} <= row.keys():
                    raise ValueError(f"incomplete column totals at step {step}")
                for key, value in row.items():
                    if key in ("seconds", "step"):
                        continue
                    if isinstance(value, list):
                        for index, entry in enumerate(value):
                            data[step, f"totals/{key}[{index}]"] = number(entry)
                    else:
                        data[step, "totals/" + key] = number(value)
        return data

    left = samples(whole, 0, len(original["unit_rates"]) if args.lts else 1)
    right = samples(other, offset, len(run["unit_rates"]) if args.lts else ranks)
    if left.keys() != right.keys():
        raise ValueError(f"column diagnostic inventory differs at {min(left.keys() ^ right.keys())}")
    result = {}
    for (step, key), a in left.items():
        b = right[step, key]
        row = result.setdefault(key, dict(values=0, different=0, max_abs=0))
        row["values"] += 1
        if a.hex() != b.hex():
            row["different"] += 1
            row["max_abs"] = max(row["max_abs"], abs(a - b))
            row.setdefault("first", dict(step=step, whole=a, other=b))
    return result


def compare(args, binary, whole, other, ranks, resumed, label):
    original = check_run(whole, args, 1, False)
    run = check_run(other, args, ranks, resumed)
    if original["rates"] != run["rates"]:
        raise ValueError("whole and split used different rate classes")
    if args.native and args.lts and original["cadence"] != run["cadence"]:
        raise ValueError("native class plan, rate assignment or owned count differs from whole")
    result = compare_outputs(binary, whole, other, args, resumed)
    result.update(whole=original, run=run, mode=args.mode, suite=args.suite, lts=args.lts,
                  start=args.start.isoformat(), hours=args.hours, dt_seconds=args.dt, cut=args.cut,
                  shared_card=args.shared_card, label=label)
    try:
        if args.native:
            result["physics_calls"] = native_calls(whole, other, args, original, run)
        elif original["cadence"] != run["cadence"]:
            raise ValueError("column rate assignment, ownership or physics alarms differ")
        elif ranks > 1 and not args.lts:
            result["column_physics"] = column_rank_calls(
                whole, other, ranks, run["offset_seconds"] // args.dt + 1, args.hours * 3600 // args.dt)
        elif ranks == 1 and not args.lts:
            result["column_physics"] = restart.compare_column_steps(
                whole / "step-receipts.jsonl", other / "step-receipts.jsonl",
                first=run["offset_seconds"] // args.dt + 1, end=args.hours * 3600 // args.dt)
        if not args.native:
            rows = column_diagnostics(whole, other, args, original, run, ranks)
            result["variables"].update(rows)
            result["column_diagnostic_values"] = sum(row["values"] for row in rows.values())
            result["numeric_values"] += result["column_diagnostic_values"]
            result["differences"] += sum(row["different"] for row in rows.values())
    except (ValueError, OSError, KeyError) as error:
        result["physics_error"] = str(error)
    restart.write_receipt(args.out / f"{label}.json", result)
    if "physics_error" in result:
        raise ValueError(result["physics_error"])
    return result["differences"]


def launch(args, label, ranks, seal=None):
    folder = args.out / label
    argv = ["woof hex", "forecast", *args.command, "--start-time", args.start.strftime("%Y-%m-%d_%H:%M:%S"),
            "--physics-suite", args.suite, "--dt", args.dt, "--hours", args.hours, "--history-every-minutes", args.history_minutes,
            "--numerics", args.mode, "--no-products", "--out", folder]
    if ranks > 1:
        argv += ["--devices", ",".join(map(str, devices(args, ranks)))]
    if args.lts:
        # The forecast door can auto-select fixed steps on one card. Exercise
        # the requested experimental class scheme even where it costs more.
        argv = ["env", "WOOF_HEX_FULLSTEP_LTS_FORCE=1", *argv]
        argv += ["--fullstep-local-timestep", "--fullstep-lts-mode", "active",
                 "--fullstep-lts-max-rate", args.max_rate]
    else:
        argv += ["--no-fullstep-local-timestep"]
    argv += ["--restart-from", seal] if seal else ["--checkpoint-hours", args.cut]
    prefix = args.prefix.replace("{cards}", str(len(set(devices(args, ranks)))))
    restart.run(argparse.Namespace(**{**vars(args), "prefix": prefix}), label, argv)
    return folder


def run_case(args, binary):
    failures = []
    def attempt(label, function, *values):
        try:
            return function(*values)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            failures.append(label)
            (args.out / f"{label}.error.txt").write_text(str(error) + "\n")
            print(label, error, flush=True)
            return None

    whole = launch(args, "rank-1", 1)
    check_run(whole, args, 1, False)
    expected_files(whole, args, False)
    saved = restart.checkpoint(whole, args.start, args.cut)
    for n in args.ranks:
        name = f"rank-{n}"
        straight = whole if n == 1 else attempt(name, launch, args, name, n)
        if straight and n != 1:
            if attempt(name, compare, args, binary, whole, straight, n, False, name):
                failures.append(name)
        sources = [(name + "-resume", straight)]
        if args.cross and n != 1:
            sources.append((name + "-from-whole", whole))
        for label, origin in sources:
            if origin is None:
                continue
            seal = saved if origin == whole else attempt(label, restart.checkpoint, origin, args.start, args.cut)
            if seal:
                run = attempt(label, launch, args, label, n, seal)
                if run and attempt(label, compare, args, binary, whole, run, n, True, label):
                    failures.append(label)
    (args.out / "matrix.json").write_text(json.dumps(dict(failed=failures, ranks=args.ranks)) + "\n")
    return int(bool(failures))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=datetime.fromisoformat, required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--dt", type=int, required=True)
    p.add_argument("--mode", choices=["strict", "fast"], default="strict")
    p.add_argument("--ranks", type=int, nargs="+", default=[1, 2, 3, 4], choices=[1, 2, 3, 4])
    p.add_argument("--hours", type=int, default=2)
    p.add_argument("--cut", type=int, default=1)
    p.add_argument("--history-minutes", type=int, default=60)
    p.add_argument("--prefix", default="")
    p.add_argument("--binary", type=Path)
    p.add_argument("--shared-card", action="store_true")
    p.add_argument("--lts", action="store_true")
    p.add_argument("--max-rate", type=int, choices=[2, 4, 8, 16, 32], default=4)
    p.add_argument("--cross", action="store_true")
    p.add_argument("--compare", type=Path, nargs=2)
    p.add_argument("--resumed", action="store_true")
    p.add_argument("--require", action="append", default=[], metavar="PATTERN=FIELD,FIELD")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    args.native = args.suite != "arwen_mpas_column"
    if not 0 < args.cut < args.hours or args.dt <= 0 or 3600 % args.dt:
        p.error("the cut must be inside the run and dt must divide the hourly frame")
    if (args.history_minutes <= 0 or args.hours*60 % args.history_minutes
            or args.history_minutes*60 % args.dt):
        p.error("frames must fall on step boundaries and include the final hour")
    if args.cross and (not args.native or args.lts):
        p.error("cross-layout resume requires native fixed-step checkpoints")
    if len(set(args.ranks)) != len(args.ranks):
        p.error("duplicate rank count")
    if args.compare:
        if args.command or len(args.ranks) != 1:
            p.error("--compare needs --ranks N and no forecast arguments")
    else:
        if args.resumed or not args.command or args.command.pop(0) != "--" or not args.command:
            p.error("supply forecast input arguments after --")
        managed = {"--physics-suite", "--dt", "--hours", "--history-every-minutes", "--start-time",
                   "--checkpoint-hours", "--restart-from", "--numerics", "--out", "--devices", "--samehost-devices"}
        if any(v.split("=")[0] in managed or v.startswith(("--fullstep-", "--no-fullstep-")) for v in args.command):
            p.error("the harness controls schedule, numerics, devices, suite, time scheme and output")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        binary = args.binary.resolve() if args.binary else Path(tmp) / "words"
        if not args.binary:
            subprocess.run(["rustc", "-O", "--edition=2021", Path(__file__).with_name("restart_words.rs"),
                            "-o", binary], check=True)
        if args.compare:
            return int(bool(compare(args, binary, *args.compare, args.ranks[0], args.resumed, "comparison")))
        return run_case(args, binary)


if __name__ == "__main__":
    raise SystemExit(main())
