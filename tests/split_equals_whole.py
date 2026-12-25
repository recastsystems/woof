"""Compare raw forecast outputs, or exercise the prepared forecast CLI.

Run once per prepared physics profile. Use "matrix --help" for the input
contract. Use "compare" to audit an existing pair on a CPU. The bound in
both modes is zero ULP including signed zeros and NaN payloads. A slab
boundary only moves operands. On identical hardware, with identical
compiler flags *within* a mode, per-cell expressions and extrema should
therefore give identical bits. A change in operation order, even in fast
mode, deserves inspection. This does not compare fast against strict.
"""
from __future__ import annotations

import argparse
import hashlib
import tempfile
from datetime import datetime, timedelta
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tomllib

import netCDF4
import numpy as np


STAMP = re.compile(r"(\d{4}-\d\d-\d\d_\d\d[:_]\d\d[:_]\d\d)")
FORMAT = "%Y-%m-%d_%H:%M:%S"


def timestamp(path):
    match = STAMP.search(path.name)
    if match:
        return datetime.strptime(match[1].replace("_", ":"), "%Y-%m-%d:%H:%M:%S")


def check_marker(path):
    """The default progress stream publishes a JSON marker after each frame."""
    info = json.loads(path.read_text())
    frame = path.parent.parent / "wrfout" / path.stem
    match = re.fullmatch(r"wrfout_d(\d+)_" + STAMP.pattern, path.stem)
    # Output trees may be copied off the forecast host before auditing.
    if (not match or not frame.is_file() or not isinstance(info, dict)
            or info.get("schema") != "gpuwm.frame-ready/v1"
            or info.get("domain") != int(match[1])
            or info.get("valid_time") != timestamp(frame).strftime(FORMAT)
            or info.get("size_bytes") != frame.stat().st_size
            or Path(info.get("path", "")).name != frame.name):
        raise ValueError(f"Invalid history marker {path}")


def inventory(root, after=None):
    """Include extensionless histories, auxiliary streams and nested folders."""
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.parent.name == "ready" and path.match("wrfout_*.json"):
            check_marker(path)
            continue
        with path.open("rb") as handle:
            magic = handle.read(8)
        if not magic.startswith((b"CDF", b"\x89HDF\r\n\x1a\n")):
            if path.suffix in (".nc", ".nc4") or path.name.startswith(("wrfout_", "auxhist")):
                raise ValueError(f"Unreadable forecast file {path}")
            continue
        if after is not None:
            clock = timestamp(path)
            if clock is None:
                raise ValueError(f"Cannot infer restart suffix for {path}")
            if clock <= after:
                continue
        result[path.relative_to(root).as_posix()] = path
    return result


def fields(group, prefix=""):
    for name, var in group.variables.items():
        var.set_auto_maskandscale(False)
        var.set_auto_chartostring(False)
        yield prefix + name, var
    for name, child in group.groups.items():
        yield from fields(child, prefix + name + "/")


def attributes(group, prefix=""):
    """Include packing, map projection, units, group and producer metadata."""
    for key in group.ncattrs():
        yield f"{prefix}@{key}", np.asarray(group.getncattr(key))
    for name, var in group.variables.items():
        for key in var.ncattrs():
            yield f"{prefix}{name}@{key}", np.asarray(var.getncattr(key))
    for name, child in group.groups.items():
        yield from attributes(child, prefix + name + "/")


def check_attributes(a, b, name, errors):
    left, right = dict(attributes(a)), dict(attributes(b))
    for key in sorted(left.keys() | right.keys()):
        if key not in left or key not in right:
            errors.append(f"Unpaired attribute {name}/{key}")
            continue
        x, y = left[key], right[key]
        if (x.dtype != y.dtype or x.shape != y.shape or
                (not np.array_equal(x, y) if x.dtype.hasobject else x.tobytes() != y.tobytes())):
            errors.append(f"Attribute mismatch {name}/{key} {x!r} vs {y!r}")


def measure(a, b, stats=False):
    """Count unequal storage words. Never subtract in the stored precision."""
    if a.dtype.kind not in "iuf":
        if a.dtype.kind not in "SUO" or (a.dtype.kind == "O" and not all(
                isinstance(x, (str, bytes)) for arr in (a, b) for x in arr.flat)):
            raise TypeError(f"Unsupported variable type {a.dtype}")
        return {"text_equal": bool(np.array_equal(a, b))}
    word = np.dtype(f"u{a.itemsize}")
    different = a.view(word) != b.view(word)
    count = int(np.count_nonzero(different))
    row = {"values": a.size, "different": count, "max_abs": 0}
    if stats:
        for key, arr in (("whole", a), ("candidate", b)):
            valid = arr[np.isfinite(arr)]
            row[key] = {"nonzero": int(np.count_nonzero(valid)),
                        "max": valid.max().item() if valid.size else None}
    if count:
        index = np.unravel_index(np.argmax(different), a.shape)
        row["first"] = list(map(int, index))
        row["words"] = [hex(int(arr.view(word)[index])) for arr in (a, b)]
        left, right = a[different], b[different]
        if a.dtype.kind == "f":
            with np.errstate(over="ignore", invalid="ignore"):
                delta = np.abs(left.astype("d") - right.astype("d")).max()
            row["max_abs"] = float(delta) if np.isfinite(delta) else "nonfinite"
        else:
            row["max_abs"] = int(np.abs(left.astype(object) - right.astype(object)).max())
    return row


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def column_files(root, after):
    """For a resume rebuild just the reference series from the matching columns."""
    columns = {}
    for path in root.rglob("*.wcol"):
        if after is None or datetime.strptime(path.stem, "%Y%m%dT%H%M%SZ") > after:
            columns[path.relative_to(root).as_posix()] = path
    series = [p.relative_to(root) for p in root.rglob("*.wser")]
    if after is None or not series:
        columns.update((str(p), root / p) for p in series)
        yield columns
        return
    from woof.soundings import write_series

    with tempfile.TemporaryDirectory(prefix="split-series-") as tmp:
        base = Path(tmp)
        for name, src in columns.items():
            dest = base / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.symlink_to(src.resolve())
        write_series(base / "columns", threads=1)
        for path in series:
            if not (base / path).is_file():
                raise ValueError(f"Cannot rebuild reference series {path}")
            columns[str(path)] = base / path
        yield columns


def column_payload(path):
    """Hash every tile and both indices using offsets relative to the header.

    A writer that had access to the previous frame can reuse its totals.
    A resume can recompute the same totals from the earlier history. Only
    these five text suffixes and the displacements they induce may differ.
    """
    suffix = " (resumed from the total at an earlier frame)"
    cached = []
    sha = hashlib.sha256()
    with path.open("rb") as f:
        magic = f.read(8)
        if magic not in (b"RWSTORE2", b"RWSERIE1"):
            raise ValueError("Unknown column format")
        size = int.from_bytes(f.read(4), "little")
        raw = f.read(size)
        header = json.loads(raw)
        surface = magic == b"RWSTORE2"
        notes = (header["surface"] if surface else header)["notes"]
        for key in ("freezing_rain_total_mm", "ice_pellets_total_mm",
                    "rain_liquid_total_mm", "snow_kuchera_total_mm", "snow_liquid_total_mm"):
            value = notes.get(key, "")
            if value.endswith(suffix):
                cached.append(key)
                # Replace the exact field in situ. Keep all other header
                # bytes, including the textual precision of every number.
                field = json.dumps({key: value}, ensure_ascii=False,
                                   separators=(",", ":"))[1:-1].encode()
                if raw.count(field) != 1:
                    raise ValueError("Ambiguous column note")
                raw = raw.replace(field, field[:-len(suffix) - 1] + b'"')
        if header["index_offset"] != 12 + size:
            raise ValueError("Unexpected column index")
        count = header["tiles_x"] * header["tiles_y"]
        offsets = [header["index_offset"]]
        if surface:
            offsets.append(header["surface"]["index_offset"])
        for offset in offsets:
            key = b'"index_offset":' + str(offset).encode()
            if raw.count(key) != 1:
                raise ValueError("Ambiguous column index")
            raw = raw.replace(key, b'"index_offset":' + str(offset - size).encode())
        # The writer space-pads the header as displacement digit counts change.
        raw = raw.rstrip(b" ")
        sha.update(magic + len(raw).to_bytes(4, "little") + raw)
        for offset in offsets:
            if offset < f.tell() or offset + 12 * count > path.stat().st_size:
                raise ValueError("Invalid column index extent")
            while f.tell() < offset:
                sha.update(f.read(min(1 << 20, offset - f.tell())))
            index = np.frombuffer(f.read(count * 12),
                                  dtype=[("offset", "<u8"), ("length", "<u4")]).copy()
            if np.any(index["offset"] < size):
                raise ValueError("Invalid column tile offset")
            index["offset"] -= size
            sha.update(index.tobytes())
        for block in iter(lambda: f.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest(), cached


def compare_columns(whole, candidate, after, errors):
    rows = {}
    with column_files(whole, after) as left, column_files(candidate, None) as right:
        for name in sorted(left.keys() | right.keys()):
            if name not in left or name not in right:
                errors.append(f"{'Extra' if name in right else 'Missing'} column product {name}")
                continue
            x, y = digest(left[name]), digest(right[name])
            row = rows[name] = {"whole": x, "candidate": y, "byte_equal": x == y}
            if x != y and after is not None:
                a, first = column_payload(left[name])
                b, second = column_payload(right[name])
                row.update(whole_payload=a, candidate_payload=b,
                           whole_cached_totals=first, candidate_cached_totals=second)
                if a == b and first != second:
                    continue
            if x != y or left[name].samefile(right[name]):
                errors.append(f"Column product mismatch or alias {name}")
    return rows


def diagnostic_values(root, report, cut):
    """Scientific diagnostics only. Exclude placement, timing and resource use."""
    health = report["health"]
    result = {"final_stability": health["final_stability"],
              "final_state": report["final_state_digest"],
              "history": [r for r in health["history"] if r["elapsed_seconds"] > cut]}
    if "limits" in health:
        result["limits"] = health["limits"]
    for stage in ("initial", "final"):
        if stage not in health or (stage == "initial" and cut >= 0):
            continue
        # The store also reports scan cost and coverage. Compare the scientific
        # verdict common to both kernels, for every grid in a domain tree.
        verdict = health[stage]
        def gate(row):
            return {k: row[k] for k in ("ok", "status_bits", "first_bad_field",
                    "first_bad_flat_index", "first_bad_index", "first_bad_value",
                    "reason") if k in row}
        result[stage] = (gate(verdict) if "ok" in verdict else
                         {grid: gate(row) for grid, row in verdict.items()})
    for key in ("terrain_clock", "acoustic_substeps", "relocation",
                "chem_ledger", "lateral_boundary_hydrometeors", "ocean",
                "hydro_products", "wave_products"):
        if key in report:
            result[key] = report[key]
    if "physics" in report:
        physics = report["physics"]
        # Single domains record clock advice in physics, trees at the root.
        for key in ("terrain_clock", "acoustic_substeps"):
            if key in physics:
                result.setdefault("physics", {})[key] = physics[key]
        for key in ("profile", "radiation_update_count", "microphysics_update_count",
                    "swdown_min_wm2", "swdown_max_wm2", "rainnc_max_mm",
                    "surface_radiation_policy", "surface_radiation_carriers"):
            result[key] = physics[key]
    for name in ("stability-recovery", "microphysics-transitions"):
        path = root / "evidence" / (name + ".json")
        if path.is_file():
            data = json.loads(path.read_text())
            # The transition log explicitly counts parent steps observed
            # by this process. The prefix belongs to a different process.
            if name == "microphysics-transitions" and cut >= 0:
                data.pop("resumed_process", None)
                for edge in data["transitions"]:
                    first = edge.pop("first_parent_step")
                    count = edge.pop("process_force_count")
                    last = edge["last_parent_step"]
                    edge["process_force_count_consistent"] = (
                        count == (last - first + 1 if first is not None else 0))
                    for key in ("process_start_parent_ticks", "first_parent_ticks",
                                "current_process_coverage_complete"):
                        edge.pop(key, None)
                result[name] = data
            else:
                result[name] = data
    if cut < 0:
        if "executor" in report:
            # These count work in this process only. On restart the final
            # model clock and the cumulative physics counters still apply.
            result["executor"] = {k: report["executor"][k]
                                  for k in ("steps", "forces", "feedback_calls")}
        for key in ("lake_initialization", "lake_initialization_by_domain",
                    "aerosol_initialization", "aerosol_initialization_by_domain",
                    "initial_perturbation"):
            if key in report:
                result[key] = report[key]
    return result


def leaves(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            if key not in ("receipt_path", "wall_seconds"):
                yield from leaves(child, prefix + "/" + key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from leaves(child, prefix + "/" + str(index))
    else:
        yield prefix[1:], value


def child_values(report, log, devices, errors):
    """Downscale writes its rank assignment and intermediate checks to stdout."""
    if report["pipeline"] != "archived-parent-to-native-standalone-cuda-child":
        raise ValueError(f"Not a downscale report for {log}")
    if report["result"] != "PASS":
        errors.append(f"Child failed in {log}")
    result = {k: report[k] for k in (
        "child_health", "child_steps", "boundary_clock", "placement")}
    for key in ("parent_geometry_sha256", "effective_nz", "effective_eta_levels",
                "target_mp_physics", "child_ozone_routing", "aerosol_initialization",
                "microphysics_conversion", "boundary_conversion_frames", "boundary_intervals",
                "child_simulated_seconds", "child_terrain", "acoustic_substeps"):
        if key in report:
            result[key] = report[key]
    placements = []
    checks = result["checks"] = []
    with log.open() as f:
        for line in f:
            if not line.startswith("{"):
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue  # Pretty printed report, not a JSON event.
            if event.get("event") == "child_devices":
                placements.append((event["count"], event["cards"]))
            if event.get("event") == "child_step":
                checks.append({k: v for k, v in event.items()
                               if k not in ("memory", "wall_seconds", "boundary_device_reload_count")})
    wanted = [(devices["count"], devices["ids"])] if devices else []
    if placements != wanted:
        errors.append(f"Wrong child assignment {placements} in {log}")
    if not checks or checks[-1]["step"] != report["child_steps"]:
        errors.append(f"Missing final health check in {log}")
    return result


def verify_completion(path, record, errors):
    total = record.get("experiment", record).get("run_seconds")
    progress = path.with_name("progress.json")
    if record.get("status") != "PASS" or not total or total <= 0:
        errors.append(f"Failed or missing run status or duration in {path}")
    if not record["input"].get("authority_sha256"):
        errors.append(f"Missing input authority in {path}")
    if not progress.is_file():
        errors.append(f"Missing completion record {progress}")
    else:
        end = json.loads(progress.read_text())
        if (end.get("status") != "PASS" or end.get("requested_run_seconds") != total
                or end.get("model_elapsed_seconds") != total):
            errors.append(f"Failed or incomplete forecast in {progress}")
    return total


def compare_diagnostics(whole, candidate, mode, after, errors, child_logs=None, child_devices=None,
                        experiment=None):
    rows = {}
    if child_logs and not (whole / "report.json").is_file():
        errors.append("Missing downscale report")
    for report in ("report.json", "evidence/run-receipt.json"):
        paths = [root / report for root in (whole, candidate)]
        if not any(p.is_file() for p in paths):
            continue
        if not all(p.is_file() for p in paths):
            errors.append(f"Unpaired run receipt {report}")
            continue
        a, b = [json.loads(p.read_text()) for p in paths]
        if child_logs:
            x = dict(leaves(child_values(a, child_logs[0], None, errors)))
            y = dict(leaves(child_values(b, child_logs[1], child_devices, errors)))
        else:
            if report == "evidence/run-receipt.json":
                for name in ("stability-recovery.json", "microphysics-transitions.json"):
                    for path in paths:
                        if not path.with_name(name).is_file():
                            errors.append(f"Missing tree diagnostic {path.with_name(name)}")
            duration, other = [verify_completion(p, r, errors) for p, r in zip(paths, (a, b))]
            if duration != other or (experiment and duration != experiment["run_seconds"]):
                errors.append("Wrong forecast duration")
            if a["restart_contract"].get("restart_input") or (
                    not after and b["restart_contract"].get("restart_input")):
                errors.append("Unexpected restart in uninterrupted run")
            if any(r["numerics"]["mode"] != mode for r in (a, b)):
                errors.append("Wrong numerics mode in run receipt")
            for k in ("authority_sha256", "prepared_content_sha256"):
                if a["input"].get(k) != b["input"].get(k):
                    errors.append(f"Different input {k}")
            cut = -1
            if after:
                restart = b["restart_contract"]
                if not restart["restart_input"] or timestamp(Path(restart["restart_input"])) != after:
                    errors.append("Wrong restart time in candidate")
                if "experiment" in b:
                    cut = (after - datetime.fromisoformat(b["experiment"]["start_time"])).total_seconds()
                else:
                    cut = float(restart["restored_seconds"])
                if experiment:
                    start = experiment["start_time"]
                    if isinstance(start, str):
                        start = datetime.fromisoformat(start)
                    if cut != (after - start).total_seconds():
                        errors.append("Wrong restored duration")
                if not duration or not 0 < cut < duration:
                    errors.append("Expected an intermediate checkpoint in candidate")
            x = dict(leaves(diagnostic_values(whole, a, cut)))
            y = dict(leaves(diagnostic_values(candidate, b, cut)))
        for key in sorted(x.keys() | y.keys()):
            if key not in x or key not in y:
                errors.append(f"Unpaired diagnostic {key}")
                continue
            left, right = x[key], y[key]
            equal = json.dumps(left, allow_nan=False) == json.dumps(right, allow_nan=False)
            if isinstance(left, (int, float)) and isinstance(right, (int, float)):
                rows[key] = {"max_abs": abs(left - right), "different": int(not equal)}
            if key.endswith("/process_force_count_consistent") and not (left and right):
                errors.append(f"Inconsistent transition count {key}")
            if not equal:
                errors.append(f"Diagnostic mismatch {key}")
                rows.setdefault(key, {}).update(whole=left, candidate=right)
    return rows


def compare_timeseries(whole, candidate, errors, cut, mode, grids):
    """Compare each native diagnostic at its own grid and step start clock."""
    def inventory(root):
        return {p.relative_to(root): p for p in root.rglob("diagnostic-timeseries.json")}

    def read(path, reference):
        data = {}
        for record in json.loads(path.read_text()):
            grid, clock = record["grid_id"], record["xtime_minutes"]
            # update_precipitation runs before the model increments its clock.
            if reference and clock < cut / 60:
                continue
            if (grid, clock) in data or not record["values"]:
                errors.append(f"Duplicate or empty diagnostic at d{grid:02d} {clock} in {path}")
            if mode and record["diag_print"] != mode:
                errors.append(f"Wrong diag_print in {path}")
            data[grid, clock] = record
        if not data:
            errors.append(f"Empty diagnostic series in {path}")
        return data

    left, right = inventory(whole), inventory(candidate)
    if mode and not left:
        errors.append("Missing diagnostic-timeseries.json")
    result = {}
    seen = set()
    for name in sorted(left.keys() | right.keys()):
        if name not in left or name not in right or left[name].samefile(right[name]):
            errors.append(f"Unpaired or aliased diagnostic series {name}")
            continue
        a, b = read(left[name], True), read(right[name], False)
        if a.keys() != b.keys():
            errors.append(f"Different grids or clocks in {name}")
        for key in sorted(a.keys() & b.keys()):
            seen.add(key[0])
            x, y = dict(leaves(a[key])), dict(leaves(b[key]))
            if x.keys() != y.keys():
                errors.append(f"Different diagnostic fields at {key} in {name}")
            for field in x.keys() & y.keys():
                label = f"{name}/d{key[0]:02d}/{field}"
                same = json.dumps(x[field], allow_nan=False) == json.dumps(y[field], allow_nan=False)
                if not same:
                    errors.append(f"Diagnostic mismatch {label} at minute {key[1]}")
                if isinstance(x[field], (int, float)) and isinstance(y[field], (int, float)):
                    row = result.setdefault(label, dict(values=0, different=0, max_abs=0))
                    row["values"] += 1
                    row["different"] += int(not same)
                    row["max_abs"] = max(row["max_abs"], abs(x[field] - y[field]))
    if mode and grids - seen:
        errors.append(f"Missing diagnostic time series on grids {sorted(grids - seen)}")
    return result


def compare(whole, candidate, mode, *, after=None, expected=(),
            child_logs=None, child_devices=None, experiment=None, diag_print=0):
    """For restarts, cut only the uninterrupted reference at the checkpoint."""
    if whole.resolve() == candidate.resolve():
        raise ValueError("Expected two distinct output directories")
    left, right = inventory(whole, after), inventory(candidate)
    errors = []
    files = {}
    hashes = {}
    columns = compare_columns(whole, candidate, after, errors)
    diagnostics = compare_diagnostics(whole, candidate, mode, after, errors, child_logs, child_devices, experiment)
    total = changed = 0
    if not left or not right:
        errors.append("Empty output inventory")
    prepared = (whole / "report.json").exists() or (whole / "evidence/run-receipt.json").exists()
    if experiment and not prepared:
        errors.append("Missing run reports for prepared forecast")
    expected = list(expected)
    cut = -1
    if after and experiment:
        start = experiment["start_time"]
        if isinstance(start, str):
            start = datetime.fromisoformat(start)
        cut = (after - start).total_seconds()
    elif after and any(whole.rglob("diagnostic-timeseries.json")):
        raise ValueError("A diagnostic series across restart requires the experiment clock")
    diagnostics.update(compare_timeseries(whole, candidate, errors, cut, diag_print,
                                           {gid for gid, _, _ in expected}))
    # The column store writes a frame on its cadence only (woof.live_columns: whole hours unless
    # WOOF_COLUMNS_EVERY_MINUTES says otherwise), so a 15-minute nest frame has no .wcol of its own.
    from woof.live_columns import every_minutes
    minutes = every_minutes()
    for gid, clock, shape in expected:
        if prepared:
            on_cadence = minutes > 0 and clock.second == 0 and (clock.hour * 60 + clock.minute) % minutes == 0
            for product in ((clock.strftime("%Y%m%dT%H%M%SZ.wcol"),) if on_cadence else ()) + ("series.wser",):
                name = f"columns/d{gid:02d}/{product}"
                if name not in columns:
                    errors.append(f"Expected column product {name}")
        matches = [p for p in left.values() if p.name.startswith(f"wrfout_d{gid:02d}_")
                   and timestamp(p) == clock]
        if len(matches) != 1:
            errors.append(f"Expected one history for d{gid:02d} at {clock}")
        else:
            with netCDF4.Dataset(matches[0]) as nc:
                if prepared:
                    for depth in (1, 2, 3):
                        key = f"UP_HELI_MAX{depth:02d}"
                        if key not in nc.variables:
                            errors.append(f"Missing {key} in {matches[0]}")
                if tuple(len(nc.dimensions[d]) for d in (
                        "west_east", "south_north", "bottom_top")) != shape:
                    errors.append(f"Unexpected grid dimensions in {matches[0]}")
    for name in sorted(left.keys() | right.keys()):
        if name not in left or name not in right:
            errors.append(f"{'Extra' if name in right else 'Missing'} file {name}")
            continue
        if left[name].samefile(right[name]):
            errors.append(f"Same file on both sides {name}")
            continue
        rows = files[name] = {}
        x_hash, y_hash = digest(left[name]), digest(right[name])
        hashes[name] = {"whole": x_hash, "candidate": y_hash}
        with netCDF4.Dataset(left[name]) as x, netCDF4.Dataset(right[name]) as y:
            if x_hash != y_hash:
                check_attributes(x, y, name, errors)
            lhs, rhs = dict(fields(x)), dict(fields(y))
            for key in sorted(lhs.keys() | rhs.keys()):
                if key not in lhs or key not in rhs:
                    errors.append(f"{'Extra' if key in rhs else 'Missing'} field {name}/{key}")
                    continue
                a, b = lhs[key], rhs[key]
                if (a.dtype, a.dimensions, a.shape) != (b.dtype, b.dimensions, b.shape):
                    errors.append(f"Schema mismatch {name}/{key}")
                    continue
                # Identical files already prove every word identical. Still count
                # every element and read the helicity fields to expose blank maps.
                if x_hash == y_hash and a.dtype.kind in "iuf" and not key.startswith("UP_HELI"):
                    row = {"values": int(a.size), "different": 0, "max_abs": 0}
                else:
                    row = measure(np.asarray(a[...]), np.asarray(b[...]), key.startswith("UP_HELI"))
                rows[key] = row
                if not row.get("text_equal", True):
                    errors.append(f"Text mismatch {name}/{key}")
                total += row.get("values", 0)
                changed += row.get("different", 0)
            if not any(r.get("values") for r in rows.values()):
                errors.append(f"No numeric values compared for {name}")
    return {"mode": mode, "bound_ulp": 0, "after": after and after.strftime(FORMAT),
            "values": total, "different": changed, "errors": errors,
            "sha256": hashes, "columns": columns, "diagnostics": diagnostics,
            "passed": not errors and changed == 0 and total > 0, "files": files}


def verify_placement(out, grid_ids, table, mode, *, restart=None):
    tree = len(grid_ids) > 1
    path = out / ("evidence/run-receipt.json" if tree else "report.json")
    record = json.loads(path.read_text())
    if record["numerics"]["mode"] != mode:
        raise ValueError(f"Wrong numerics mode in {path}")
    # Both legs write at the same clock. The live matrix can also establish
    # which run supplied the checkpoint, before any output is moved.
    if restart is not None and record["restart_contract"]["restart_input"] != str(restart.resolve()):
        raise ValueError(f"Wrong restart source in {path}")
    devices = record.get("devices")
    if table is None:
        if devices:
            raise ValueError(f"Reference used split devices in {path}")
        return
    if not devices or any(devices["options"][k] != table[k] for k in ("count", "ids")):
        raise ValueError(f"Wrong rank assignment in {path}")
    if tree:
        wanted = {f"d{i:02d}" for i in table.get("domains", grid_ids)}
        if set(devices["grids"]) != wanted:
            raise ValueError(f"Wrong split grids in {path}")
    elif not devices["decision"]["road"].startswith("ranks"):
        raise ValueError(f"Expected ranked execution in {path}")
    # The request alone cannot prove execution. Check the decomposition
    # actually built, including the card pairs observed by the transport.
    for run in (devices["grids"].values() if tree else [devices]):
        detail = (run if tree else run["decision"]).get("detail", {})
        actual = detail.get("devices", {})
        shapes = detail.get("rank_shapes", [])
        layout = detail.get("grid", [])
        count = table["count"]
        if (count < 2 or len(table["ids"]) != count
                or any(actual.get(k) != table[k] for k in ("count", "ids"))
                or len(layout) != 2 or min(layout) < 1 or layout[0] * layout[1] != count
                or len(shapes) != count or any(len(x) != 2 or min(x) < 1 for x in shapes)):
            raise ValueError(f"Wrong rank layout in {path}")
        cards = set(table["ids"])
        used = set()
        for transfer in run.get("transport_report", []):
            src, dst = transfer["src_dev"], transfer["dst_dev"]
            if src == dst and len(cards) > 1:
                continue
            if src != dst and transfer["actual"] == "local":
                raise ValueError(f"Local transfer across cards in {path}")
            used.update((src, dst))
        if used != cards:
            raise ValueError(f"Missing or unexpected transport endpoints in {path}")


def expected_frames(config, after=None):
    start = config["experiment"]["start_time"]
    if isinstance(start, str):
        start = datetime.fromisoformat(start)
    end = start + timedelta(seconds=config["experiment"]["run_seconds"])
    for grid in config["domain"]:
        shape = (grid["nx"], grid["ny"], config["shared"]["nz"])
        step = timedelta(seconds=grid["history_interval_s"])
        if step <= timedelta():
            raise ValueError("A positive history interval is required")
        t = start + timedelta(seconds=grid.get("history_begin_s", 0))
        stop = min(end, start + timedelta(seconds=grid.get(
            "history_end_s", config["experiment"]["run_seconds"])))
        while t <= stop:
            if after is None or t > after:
                yield grid["grid_id"], t, shape
            t += step


def checkpoint(out, grids, end):
    for path in sorted(out.rglob("gpuwmrst_d01_*.npz")):
        t = timestamp(path)
        if t and t < end and all(path.with_name(path.name.replace(
                "_d01_", f"_d{i:02d}_")).exists() for i in grids):
            return path
    raise ValueError(f"No complete intermediate checkpoint under {out}")


def variants(ids, grid_ids, counts):
    for count in counts:
        table = {"count": count, "ids": [ids[i % len(ids)] for i in range(count)]}
        yield f"split-{count}", table
        if len(grid_ids) > 1:
            yield f"nests-{count}", {**table, "domains": grid_ids[1:]}
            yield f"parent-{count}", {**table, "domains": grid_ids[:1]}


def save(path, result):
    path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    print(path, {k: v for k, v in result.items() if k not in ("files", "columns", "sha256", "diagnostics")}, flush=True)
    return result["passed"]


def matrix(args):
    config = tomllib.loads(args.experiment_config.read_text())
    if "devices" in config:
        raise ValueError("Prepare without [devices] for an unsplit reference")
    grids = [g["grid_id"] for g in config["domain"]]
    end = max(t for _, t, _ in expected_frames(config))
    args.out.mkdir(parents=True, exist_ok=False)
    lease = shlex.split(args.lease) + ["--"] if args.lease else []
    passed = True
    for mode in args.modes:
        def run(label, table=None, restart=None):
            out = args.out / f"{mode}-{label}"
            cards = len(set(table["ids"])) if table else 1
            prefix = [word.replace("{cards}", str(cards)) for word in lease]
            cmd = prefix + [sys.executable, "-m", "woof", "sim", str(args.root),
                            "--experiment-config", str(args.experiment_config),
                            "--outdir", str(out), "--run-stamp", "off", "--no-verify-visuals"]
            if args.no_memory_gate and table:
                cmd.append("--no-memory-gate")
            if args.wps_namelist:
                cmd.extend(["--wps-namelist", str(args.wps_namelist)])
            if table:
                cmd.extend(["--devices-table", json.dumps(table)])
            if restart:
                cmd.extend(["--restart", str(restart)])
            env = dict(os.environ, GPUWM_NUMERICS=mode, WOOF_KEEP_CHECKPOINTS="0")
            if mode == "fast" and env.get("GPUWM_WRF_EXACT") == "1":
                raise ValueError("Unset GPUWM_WRF_EXACT for fast comparisons")
            print(mode, shlex.join(cmd), flush=True)
            with out.with_suffix(".log").open("w") as log:
                subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            verify_placement(out, grids, table, mode, restart=restart)
            return out

        whole = run("whole")

        def check(path, after=None):
            report = compare(whole, path, mode, after=after, expected=expected_frames(config, after),
                             experiment=config["experiment"], diag_print=config["shared"].get("diag_print", 0))
            return save(path.with_suffix(".json"), report)

        for name, table in variants(args.ids, grids, args.splits):
            split = run(name, table)
            passed &= check(split)
            if not args.no_restart:
                for src, layout, label in [(whole, table, f"to-{name}"), (split, None, f"from-{name}")]:
                    rst = checkpoint(src, grids, end)
                    resumed = run(label, layout, rst)
                    passed &= check(resumed, timestamp(rst))
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    pair = sub.add_parser("compare")
    pair.add_argument("whole", type=Path)
    pair.add_argument("candidate", type=Path)
    pair.add_argument("--mode", choices=["strict", "fast"], required=True)
    pair.add_argument("--out", type=Path, required=True)
    pair.add_argument("--after", type=lambda t: datetime.strptime(t, FORMAT),
                      help="checkpoint time YYYY-MM-DD_HH:MM:SS, cut reference only")
    pair.add_argument("--experiment-config", type=Path, help="check shapes and history times")
    pair.add_argument("--devices-table", type=json.loads, help="verify both execution receipts")
    pair.add_argument("--child-logs", nargs=2, type=Path, metavar=("WHOLE", "SPLIT"),
                      help="woof downscale stdout logs. Supply --devices-table and the mode "
                           "used at launch, which the child report does not record")
    runs = sub.add_parser("matrix", description="Run per prepared case with an intermediate "
                         "restart interval and one time per history file. Use a fresh output directory.")
    runs.add_argument("root", type=Path, help="prepared_root from go --prepare-only")
    runs.add_argument("--experiment-config", required=True, type=Path)
    runs.add_argument("--wps-namelist", type=Path, help="required for single domains")
    runs.add_argument("--out", type=Path, required=True)
    runs.add_argument("--modes", nargs="+", choices=["strict", "fast"], default=["strict", "fast"])
    runs.add_argument("--splits", nargs="+", type=int, choices=[2, 3, 4, 8], default=[2, 4, 8])
    runs.add_argument("--ids", type=int, nargs="+", default=[0], help="card sequence repeated per rank")
    runs.add_argument("--lease", help="pool command without final --, {cards} expands to distinct card count")
    runs.add_argument("--no-restart", action="store_true")
    runs.add_argument("--no-memory-gate", action="store_true",
                      help="forward to ranked runs only, for known-fit repeated card IDs")
    args = parser.parse_args()
    if args.command == "matrix":
        return matrix(args)
    frames = ()
    if args.child_logs:
        if args.after or args.experiment_config or not args.devices_table:
            parser.error("--child-logs needs --devices-table and two complete downscale runs")
        return save(args.out, compare(args.whole, args.candidate, args.mode,
                                      child_logs=args.child_logs, child_devices=args.devices_table))
    if args.experiment_config:
        config = tomllib.loads(args.experiment_config.read_text())
        frames = expected_frames(config, args.after)
        if args.devices_table is not None or args.after:
            grids = [g["grid_id"] for g in config["domain"]]
            verify_placement(args.whole, grids, None, args.mode)
            verify_placement(args.candidate, grids, args.devices_table, args.mode)
    elif args.devices_table:
        parser.error("--devices-table needs --experiment-config")
    return save(args.out, compare(args.whole, args.candidate, args.mode,
                                  expected=frames, after=args.after,
                                  diag_print=config["shared"].get("diag_print", 0) if args.experiment_config else 0,
                                  experiment=config["experiment"] if args.experiment_config else None))


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
