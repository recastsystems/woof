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
    expected = {k: v for k, v in original.items() if in_place or stamp(v.name) > cut}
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
    p.add_argument("--stochastic", action="store_true", help="require final checkpoint spectra and RNG state")
    p.add_argument("--kill-roster", action="store_true",
                   help="kill an independent local roster process after a durable seal and continue it in place")
    p.add_argument("--expanded", type=Path, help="expanded roster TOML to pass to --restart-roster")
    p.add_argument("--resume-options", default="", help="other go options for the roster continuation")


def live_files(root, pattern):
    for path in root.rglob(pattern):
        if ".ensemble-resume" not in path.relative_to(root).parts and path.is_file():
            yield path


def is_history(path):
    return path.name.startswith(("wrfout_", "frame_")) and not path.name.endswith(".json")


def inventory(root):
    result = {}
    for path in live_files(root, "*"):
        name = path.name
        if name.endswith((".tmp", ".pending", ".part")):
            raise ValueError(f"unpublished output {path}")
        if (not name.endswith(".nc") and not name.startswith(("wrfout_", "auxhist", "wrfxtrm"))
                and not (name.endswith(".npz") and "verification_inputs" in path.parts)):
            continue
        if name.endswith((".json", ".txt", ".png", ".sha256")):
            continue
        # Prepared inputs do not belong to a member's forecast.
        if "prepared" in path.relative_to(root).parts:
            continue
        result[str(path.relative_to(root))] = path
    return result


def npy_header(stream):
    import ast
    import struct
    if stream.read(6) != b"\x93NUMPY":
        raise ValueError("invalid NPY magic")
    version = stream.read(2)
    fmt = {1: "<H", 2: "<I", 3: "<I"}[version[0]]
    size, = struct.unpack(fmt, stream.read(struct.calcsize(fmt)))
    if size > 1024 * 1024:
        raise ValueError("oversized NPY header")
    return ast.literal_eval(stream.read(size).decode("utf8" if version[0] == 3 else "latin1"))


def archive_compare(a, b, *, stochastic=False):
    """Compare uncompressed NPY payloads. Never unpickle an archive."""
    import math
    import zipfile
    rows = {}
    with zipfile.ZipFile(a) as x, zipfile.ZipFile(b) as y:
        def keys(z):
            ids = [k for k in z.namelist() if not stochastic or k.startswith("stochastic/")]
            if not ids or len(set(ids)) != len(ids):
                raise ValueError(f"empty or duplicate field inventory in {z.filename}")
            return sorted(ids)
        if keys(x) != keys(y):
            raise ValueError(f"array inventory differs for {a} and {b}")
        if stochastic:
            def state(z):
                with z.open("__gpuwm_restart_header__.npy") as h:
                    npy_header(h)
                    return json.loads(h.read())["ensemble_stochastic"]
            if state(x) != state(y):
                raise ValueError(f"stochastic metadata differs for {a} and {b}")
        for key in keys(x):
            with x.open(key) as l, y.open(key) as r:
                meta = npy_header(l)
                if meta != npy_header(r) or not re.fullmatch(r"[<>=|][biufc]\d+", meta["descr"]):
                    raise ValueError(f"incompatible NPY field {key}")
                width = int(meta["descr"][2:])
                count = math.prod(meta["shape"])
                if width <= 0 or count < 0:
                    raise ValueError(f"invalid shape or word size for {key}")
                failed, first = 0, "-"
                for offset in range(0, count, 65536):
                    size = min(count - offset, 65536) * width
                    one, two = l.read(size), r.read(size)
                    if len(one) != size or len(two) != size:
                        raise ValueError(f"short NPY payload {key}")
                    if one != two:
                        for i in range(0, size, width):
                            if one[i:i+width] != two[i:i+width]:
                                if not failed:
                                    first = str(offset + i // width)
                                failed += 1
                if l.read(1) or r.read(1):
                    raise ValueError(f"long NPY payload {key}")
                rows[key] = [meta["descr"], count, failed, first]
    return rows


def read_words(binary, a, b):
    return archive_compare(a, b) if a.suffix == ".npz" else netcdf(binary, a, b)


def column_payload(path):
    """Hash every encoded tile, allowing only the writer's cache-hit note to differ."""
    import struct
    with path.open("rb") as f:
        is_series = path.suffix == ".wser"
        if f.read(8) != (b"RWSERIE1" if is_series else b"RWSTORE2"):
            raise ValueError(f"unknown column file {path}")
        size, = struct.unpack("<I", f.read(4))
        if size > 16 * 1024 * 1024:
            raise ValueError("invalid column header length")
        doc = json.loads(f.read(size))
        offset = doc.pop("index_offset")
        tiles = doc["tiles_x"] * doc["tiles_y"]
        if offset != f.tell() or tiles < 1:
            raise ValueError("invalid main index")
        surface = doc.get("surface")
        if surface:
            surface_offset = surface.pop("index_offset")
        notes = (surface or doc).get("notes", {})
        for key, value in notes.items():
            if isinstance(value, str) and key.endswith("_total_mm"):
                notes[key] = value.removesuffix(" (resumed from the total at an earlier frame)")
        digest = hashlib.sha256(json.dumps(doc, sort_keys=True).encode())
        cursor = offset + 12 * tiles
        for index in ([offset, surface_offset] if surface else [offset]):
            f.seek(index)
            entries = f.read(tiles * 12)
            if len(entries) != tiles * 12:
                raise ValueError("truncated column index")
            f.seek(cursor)
            for start, length in struct.iter_unpack("<QI", entries):
                if start != cursor or not length:
                    raise ValueError("bad tile offset or length")
                data = f.read(length)
                if len(data) != length:
                    raise ValueError("truncated tile")
                digest.update(struct.pack("<I", length))
                digest.update(data)
                cursor += length
        if surface:
            if cursor != surface_offset:
                raise ValueError("bad surface index")
            f.seek(cursor + 12 * tiles)
            if f.read(8) != b"RWSURF01":
                raise ValueError("missing surface trailer")
        if f.read(1):
            raise ValueError("unexpected column trailer")
        return digest.hexdigest()


def compare_columns(original, resumed, row, *, in_place):
    def store(root):
        if in_place:
            # A roster can place its stores in run/columns/members or
            # columns/members. Compare every published member in place.
            return root
        if root.name == "run" and root.parent.name == "chain":
            root = root.parent.parent
        return root / "columns"

    def files(root, pattern):
        return {p.relative_to(root): p for p in live_files(root, pattern)}

    cut = datetime.fromisoformat(row["cut"])
    left, right = store(original), store(resumed)
    expected = {k: v for k, v in files(left, "*.wcol").items() if in_place or stamp(k.name) > cut}
    actual = files(right, "*.wcol")
    if expected.keys() != actual.keys():
        raise ValueError(f"column inventory differs: {expected.keys() ^ actual.keys()}")
    row["columns"] = {}
    with tempfile.TemporaryDirectory() as tmp:
        view = left if in_place else Path(tmp)
        for key, a in expected.items():
            b = actual[key]
            if a.samefile(b):
                raise ValueError(f"same column twice: {a}")
            hashes = [column_payload(a), column_payload(b)]
            row["columns"][str(key)] = dict(sha256=[file_hash(a), file_hash(b)], payload=hashes)
            if hashes[0] != hashes[1]:
                row["differences"] += 1
            if not in_place:
                (view / key).parent.mkdir(parents=True, exist_ok=True)
                (view / key).symlink_to(a.resolve())
        # A fresh continuation files the suffix. The uninterrupted series also
        # contains the earlier hours, so fold the same suffix from its own data.
        if not in_place and expected and files(left, "*.wser"):
            from woof.soundings import write_series
            write_series(view)
        series, other = files(view, "*.wser"), files(right, "*.wser")
        if series.keys() != other.keys() or (expected and files(left, "*.wser") and not series):
            raise ValueError("series inventory differs or reference series was not rebuilt")
        for key, a in series.items():
            b = other[key]
            if a.samefile(b):
                raise ValueError("same series twice")
            hashes = [column_payload(a), column_payload(b)]
            row["columns"][str(key)] = dict(sha256=[file_hash(a), file_hash(b)], payload=hashes)
            if hashes[0] != hashes[1]:
                row["differences"] += 1


def compare_json(a, b):
    """Count differing scalar entries. A different layout is a failed inventory."""
    if type(a) is not type(b):
        raise ValueError("diagnostic types differ")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("diagnostic keys differ")
        return sum(compare_json(value, b[key]) for key, value in a.items())
    if isinstance(a, list):
        if len(a) != len(b):
            raise ValueError("diagnostic lengths differ")
        return sum(compare_json(x, y) for x, y in zip(a, b))
    # Equality of parsed floats alone loses the sign of zero.
    return int(json.dumps(a, allow_nan=False) != json.dumps(b, allow_nan=False))


def diagnostic_series(original, resumed, row, *, in_place):
    def files(root):
        return {str(p.relative_to(root)): p for p in live_files(root, "diagnostic-timeseries.json")}

    a, b = files(original), files(resumed)
    if a.keys() != b.keys():
        raise ValueError("diagnostic files differ")
    for key, path in a.items():
        if path.samefile(b[key]):
            raise ValueError("same diagnostic file twice")
        minutes = (datetime.fromisoformat(row["cut"]) - datetime.fromisoformat(row["start"])).total_seconds() / 60

        def records(source, skip_prefix):
            result = {}
            for item in json.loads(source.read_text()):
                t = item["xtime_minutes"]
                if skip_prefix and t <= minutes:
                    continue
                index = item["grid_id"], t
                if index in result or not item["values"]:
                    raise ValueError(f"duplicate or empty diagnostic in {source}")
                result[index] = item
            if not result:
                raise ValueError(f"empty diagnostic in {source}")
            return result

        expected = records(path, not in_place)
        failed = compare_json(expected, records(b[key], False))
        row.setdefault("timeseries", {})[key] = dict(records=len(expected), differences=failed,
                                                     sha256=[file_hash(path), file_hash(b[key])])
        row["differences"] += failed


def compare_state(original, resumed, row, mode):
    reports = [p / "report.json" for p in (original, resumed)]
    if not any(p.is_file() for p in reports):
        return
    runs = [json.loads(p.read_text()) for p in reports]
    if any(d.get("status") != "PASS" for d in runs):
        raise ValueError("forecast status is not PASS")
    if any(d.get("numerics", {}).get("mode") != mode for d in runs):
        raise ValueError("requested mode differs from run")
    lengths = [d.get("run_seconds", d.get("experiment", {}).get("run_seconds")) for d in runs]
    if not lengths[0] or lengths[0] != lengths[1]:
        raise ValueError("different forecast lengths")
    cut = datetime.fromisoformat(row["cut"])
    seconds = (cut - datetime.fromisoformat(row["start"])).total_seconds()
    first, second = (d["restart_contract"] for d in runs)
    handle = second.get("restart_input")
    if (first.get("restart_input") or not handle or stamp(Path(handle).name) != cut
            or second.get("restored_seconds", seconds) != seconds or second.get("already_complete")):
        raise ValueError("report does not show a restart at the requested cut")
    row["restart"] = dict(checkpoint=Path(handle).name, restored_seconds=seconds,
                          reports=[file_hash(p) for p in reports])

    def diagnostics(run, offset):
        health = run.get("health", {})
        result = {k: run[k] for k in ("physics", "lateral_boundary_hydrometeors") if k in run}
        result.update({k: health[k] for k in ("final", "final_stability") if k in health})
        if "history" in health:
            result["history"] = [item for item in health["history"] if item["elapsed_seconds"] > offset]
        return result

    left, right = diagnostics(runs[0], seconds), diagnostics(runs[1], -1)
    if left or right:
        if left.keys() != right.keys():
            raise ValueError("diagnostic report inventory differs")
        row["report_differences"] = {k: compare_json(v, right[k]) for k, v in left.items()}
        row["differences"] += sum(row["report_differences"].values())
    a, b = (d.get("final_state_digest") for d in runs)
    if a or b:
        if not (a and b and a.keys() == b.keys()):
            raise ValueError("missing final digest")

        def digest(x, y):
            if not (x.get("sha256") and y.get("sha256") and x["array_count"] and y["array_count"]):
                raise ValueError("missing final digest")
            row["differences"] += int(x != y)
            return dict(sha256=[x["sha256"], y["sha256"]], array_count=x["array_count"])

        if "sha256" in a:
            row["final_state"] = digest(a, b)
        else:
            row["final_state"] = {grid: digest(a[grid], b[grid]) for grid in sorted(a)}


def check_roster(original, resumed, row):
    event_path = resumed.parent / "interruption.json"
    if not event_path.is_file():
        raise ValueError(f"missing roster interruption receipt {event_path}")
    event = json.loads(event_path.read_text())
    hour = (datetime.fromisoformat(row["cut"]) - datetime.fromisoformat(row["start"])).total_seconds() / 3600
    members = event.get("members")
    seal = Path(event["seal"]).resolve()
    roots = {resumed.resolve(), (resumed / "run").resolve()}
    if (event.get("hour") != hour or event.get("returncode") != -9 or not event.get("killed_pids")
            or seal.name != "ensemble-restart.json" or seal.parent not in roots or not members
            or any(m["status"] != "checkpoint" or m["model_elapsed_seconds"] != hour * 3600
                   for m in members)):
        raise ValueError("roster interruption does not match requested cut")
    row["interruption"] = dict(hour=hour, members=len(members), sha256=file_hash(event_path))

    def filed(root):
        result = {}
        for path in live_files(root, "roster-member.json"):
            record = json.loads(path.read_text())
            pool = path.parent / "pool"
            link = record["pool"]
            index = pool / "pool.json"
            if (record.get("outcome") != "succeeded" or not link or link["path"] != pool.name
                    or link["index_sha256"] != file_hash(index)):
                raise ValueError(f"missing or stale filed pool at {path}")
            data = json.loads(index.read_text())
            if record["member_index"] != data["member_index"] or not data["frames"]:
                raise ValueError(f"wrong or empty pool {index}")
            stamps = set()
            frames = {}
            for item in [data["coordinates"], *data["frames"]]:
                target = pool / item["path"]
                if (target.parent != pool or not target.is_file() or file_hash(target) != item["sha256"]
                        or target.name in frames):
                    raise ValueError(f"invalid indexed pool file {target}")
                if item is not data["coordinates"]:
                    valid = stamp(item["valid_time"])
                    if valid != stamp(target.name) or valid in stamps or not item["fields"]:
                        raise ValueError(f"invalid pool frame {target}")
                    stamps.add(valid)
                frames[target.name] = sorted(item.get("fields", ()))
            if frames.keys() != {p.name for p in pool.glob("*.nc")}:
                raise ValueError(f"unindexed pool files in {pool}")
            result[str(path.relative_to(root))] = dict(row=record["row"], index=data["member_index"],
                                                       frames=frames, stochastic=record.get("stochastic"))
        if len(result) != len(members):
            raise ValueError(f"wrong count of filed roster members in {root}")
        return result

    row["roster"] = filed(original)
    if row["roster"] != filed(resumed):
        raise ValueError("filed roster or pool inventory differs")


def compare_members(original, resumed, row, mode):
    """Check every member forecast independently of the ensemble summary."""
    def reports(root):
        result = {}
        for base in (root / "members", root / "run/members"):
            for path in base.glob("member-*/report.json"):
                suffix = path.parent.name.removeprefix("member-")
                if not suffix.isdigit() or int(suffix) in result:
                    raise ValueError(f"ambiguous member report {path}")
                result[int(suffix)] = path
        return result

    left, right = reports(original), reports(resumed)
    required = {entry["index"] for entry in row["roster"].values()}
    if not required or left.keys() != required or right.keys() != required:
        raise ValueError("missing or unexpected member report")
    row["member_reports"] = {}
    for index in sorted(required):
        if left[index].samefile(right[index]):
            raise ValueError("same member report twice")
        member = dict(start=row["start"], cut=row["cut"], differences=0)
        compare_state(left[index].parent, right[index].parent, member, mode)
        if not member.get("final_state") or not member.get("report_differences"):
            raise ValueError("incomplete member report")
        row["member_reports"][index] = member
        row["differences"] += member["differences"]


def check_extra(args, original, resumed, row):
    if args.kill_roster:
        check_roster(original, resumed, row)
        compare_members(original, resumed, row, args.mode)
    else:
        compare_state(original, resumed, row, args.mode)
    diagnostic_series(original, resumed, row, in_place=args.kill_roster)
    compare_columns(original, resumed, row, in_place=args.kill_roster)
    if not args.stochastic:
        return

    def final(root):
        sets = {}
        for path in live_files(root, "gpuwmrst_d*.npz"):
            key = str(path.parent.relative_to(root) / path.name.split("__")[0])
            if key in sets:
                raise ValueError(f"ambiguous checkpoint {key}")
            sets[key] = path
        end = max(stamp(p.name) for p in inventory(root).values() if is_history(p))
        return {k: v for k, v in sets.items() if stamp(v.name) == end}

    a, b = final(original), final(resumed)
    if not a or a.keys() != b.keys():
        raise ValueError("expected matching stochastic checkpoints at final history")
    row["stochastic"] = {}
    for key in sorted(a):
        fields = archive_compare(a[key], b[key], stochastic=True)
        row["stochastic"][key] = fields
        row["differences"] += sum(r[2] for r in fields.values())


def stop_roster(process):
    """Stop only this launch's new Linux session, using one pinned PID at a time."""
    import signal

    if not hasattr(os, "pidfd_open"):
        raise RuntimeError("the interruption probe needs Linux pidfds")
    sid = process.pid
    handles = {}
    try:
        def freeze(pid):
            if pid in handles:
                return
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                return
            try:
                if os.getsid(pid) != sid:
                    return
                signal.pidfd_send_signal(fd, signal.SIGSTOP)
                handles[pid] = fd
            except ProcessLookupError:
                return
            finally:
                if pid not in handles:
                    os.close(fd)

        freeze(sid)
        if sid not in handles:
            raise RuntimeError("roster exited during interruption")
        # A worker can start another subprocess between the driver seal and
        # its own stop. Repeat the inventory until no new processes appear.
        while True:
            count = len(handles)
            processes = subprocess.check_output(["ps", "--sid", str(sid), "-o", "pid="], text=True)
            for pid in processes.split():
                freeze(int(pid))
            if count == len(handles):
                break
    finally:
        for fd in reversed(handles.values()):
            try:
                signal.pidfd_send_signal(fd, signal.SIGKILL)
            except ProcessLookupError:
                pass
            finally:
                os.close(fd)
    return list(handles)


def interrupt_after_seal(root, hour, argv):
    """Run inside the card lease. Interrupt the new local session at a published seal."""
    import signal
    import time
    process = subprocess.Popen(argv, start_new_session=True)
    try:
        while process.poll() is None:
            seals = list(live_files(root, "ensemble-restart.json"))
            if len(seals) > 1:
                raise ValueError("select a single roster group")
            if seals:
                payload = json.loads(seals[0].read_text())
                rows = payload["members"]
                if rows and all(r["status"] == "checkpoint" and
                                r["model_elapsed_seconds"] == hour * 3600 for r in rows):
                    killed = stop_roster(process)
                    if process.wait() != -signal.SIGKILL:
                        raise RuntimeError("roster completed before interruption")
                    (root / "interruption.json").write_text(json.dumps(
                        dict(hour=hour, seal=str(seals[0]), members=rows, killed_pids=killed,
                             returncode=process.returncode)))
                    return
            time.sleep(0.1)
        raise RuntimeError("no matching durable roster before exit")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


def launch(args, original, hour):
    import sys
    label = f"resume-{hour}" if original else "straight"
    folder = args.out / label
    argv = ["woof", "go", *user_args(args), "--products", "none",
            "--keep-checkpoints", "0", "--outdir", str(folder)]
    if args.kill_roster:
        if not args.expanded:
            raise ValueError("--kill-roster requires --expanded")
        argv.append("--keep-member-files")
    if original and args.kill_roster:
        run(args, label + "-kill", [sys.executable, Path(__file__).resolve(), "_kill",
                                    folder, hour, *argv])
        seal = Path(json.loads((folder / "interruption.json").read_text())["seal"])
        argv = ["woof", "go", args.expanded, "--restart-roster", seal, "--outdir", seal.parent,
                "--products", "none", "--keep-member-files", "--keep-checkpoints", "0",
                *shlex.split(args.resume_options)]
    elif original:
        instant = args.start + timedelta(hours=hour)
        matches = [path for path in live_files(original, "gpuwmrst_d01_*.npz") if stamp(path.name) == instant]
        if len(matches) != 1:
            raise ValueError(f"expected one root checkpoint at {instant}, got {matches}")
        argv += ["--restart", matches[0]]
    run(args, label, argv)
    runs = [d for d in folder.glob("run-*") if d.is_dir()]
    if len(runs) > 1:
        raise ValueError(f"ambiguous runs in {folder}")
    root = runs[0] if runs else folder
    return root if args.kill_roster or not (root / "chain/run").exists() else root / "chain/run"


if __name__ == "__main__":
    import sys
    if sys.argv[1:2] == ["_kill"]:
        interrupt_after_seal(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:])
    else:
        raise SystemExit(main())
