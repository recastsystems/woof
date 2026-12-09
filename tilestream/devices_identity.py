"""Compare NetCDF history fields and restart bytes from two woof sim runs.

Run with python -m tilestream.devices_identity REFERENCE SPLIT. The split run's
report supplies the grid by default. Use --grid for copies without a report
or --cut x:INDEX / --cut y:INDEX for a nonstandard partition. Indices are
zero-based; the cut index is the first mass column on the high side.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from zipfile import BadZipFile, ZipFile

from netCDF4 import Dataset
import numpy as np


AXES = {
    "x": ("west_east", "west_east_stag"),
    "y": ("south_north", "south_north_stag"),
}
HISTORY_NAME = re.compile(r"wrfout_(d\d+)_(\d{4}-\d\d-\d\d)_([\d_:]{8})(?:\.nc)?")
RESTART_NAME = re.compile(
    r"(gpuwmrst_d\d+_\d{4}-\d\d-\d\d_[\d_:]{8})(?:__[^.]+)?\.npz")
RESTART_HEADER = "__gpuwm_restart_header__.npy"


def run_folder(path):
    if not path.is_dir():
        raise ValueError(f"run folder does not exist: {path}")
    if (path / "wrfout").is_dir() or any(HISTORY_NAME.fullmatch(p.name) for p in path.iterdir()):
        return path
    children = sorted(p for p in path.glob("run-*") if p.is_dir())
    if len(children) == 1:
        return children[0]
    raise ValueError(f"expected history or one timestamped run in {path}")


def history_folder(run):
    wrfout = run / "wrfout"
    return wrfout if wrfout.is_dir() else run


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    return hashlib.sha256(value.reshape(-1).view(np.uint8)).hexdigest()


def report_grid(folder, domain):
    report_path = folder / "report.json"
    if not report_path.exists():
        return (1, 1)
    devices = json.loads(report_path.read_text()).get("devices") or {}
    for row in devices.get("grids", ()):
        if row["grid_id"] == int(domain[1:]):
            return row.get("grid", (1, 1))
    explicit = (devices.get("options") or {}).get("grid")
    if explicit:
        return parse_grid(explicit)
    return devices.get("grid", (1, 1))


def frame_cuts(dataset, grid, user_cuts):
    if user_cuts:
        return user_cuts
    result = []
    for axis, count in zip(("y", "x"), grid, strict=True):
        for part in range(1, count):
            mass, staggered = AXES[axis]
            if mass in dataset.dimensions:
                extent = len(dataset.dimensions[mass])
            elif staggered in dataset.dimensions:
                extent = len(dataset.dimensions[staggered]) - 1
            else:
                raise ValueError(f"history has no dimension for the {axis} cut")
            result.append((axis, part * extent // count))
    return result


def difference_summary(left, right, dimensions, cuts):
    # Compare full words, including float sign bits, non-finite payloads and
    # character records. The numerical maximum is a separate measurement.
    words = np.dtype((np.void, left.dtype.itemsize))
    different = (left.reshape(-1).view(words) !=
                 right.reshape(-1).view(words)).reshape(left.shape)
    count = int(np.count_nonzero(different))
    parts = [f"words={count}/{left.size}"]
    if left.dtype.kind in "fiub":
        indices = np.flatnonzero(different)
        dtype = np.longdouble if left.dtype.kind in "iu" else np.float64
        a = left.reshape(-1)[indices].astype(dtype)
        b = right.reshape(-1)[indices].astype(dtype)
        finite = np.isfinite(a) & np.isfinite(b)
        if np.any(finite):
            finite_indices = np.flatnonzero(finite)
            distances = np.abs(a[finite] - b[finite])
            maximum = int(np.argmax(distances))
            index = np.unravel_index(indices[finite_indices[maximum]], left.shape)
            position = ",".join(f"{dim}={coord}" for dim, coord in zip(dimensions, index))
            parts.append(f"max_abs_finite={distances[maximum]:.12g} at ({position})")
        else:
            parts.append("max_abs_finite=unavailable")
        if np.any(~finite):
            parts.append(f"nonfinite_words={int(np.count_nonzero(~finite))}")
    for axis, cut in cuts:
        for dimension in AXES[axis]:
            if dimension in dimensions:
                column_axis = dimensions.index(dimension)
                other_axes = tuple(i for i in range(left.ndim) if i != column_axis)
                by_column = different.sum(axis=other_axes)
                populated = np.flatnonzero(by_column)
                locations = ",".join(
                    f"{i}({i - cut:+d})={by_column[i]}" for i in populated)
                parts.append(f"{axis}_cut={cut} columns[index(offset)=words]={locations}")
    return " ".join(parts)


def compare_frame(left, right, frame, cuts, seen_difference):
    equal = True
    for name in sorted(left.variables.keys() | right.variables.keys()):
        a, b = left.variables.get(name), right.variables.get(name)
        prefix = f"FIELD {frame} {name}"
        if a is None or b is None:
            detail = f"missing={'reference' if a is None else 'split'}"
        elif (a.dimensions, a.shape, a.dtype) != (b.dimensions, b.shape, b.dtype):
            detail = (f"schema reference={(a.dimensions, a.shape, a.dtype)} "
                      f"split={(b.dimensions, b.shape, b.dtype)}")
        else:
            av, bv = np.ascontiguousarray(a[...]), np.ascontiguousarray(b[...])
            if av.dtype.hasobject or bv.dtype.hasobject:
                raise ValueError(f"{frame} {name} has a variable-length dtype")
            a_sha, b_sha = array_sha(av), array_sha(bv)
            if a_sha == b_sha:
                print(f"{prefix} equal sha256={a_sha}")
                continue
            # A NetCDF scalar becomes a one-element contiguous array above.
            detail = (f"reference_sha256={a_sha} split_sha256={b_sha} "
                      f"{difference_summary(av.reshape(a.shape), bv.reshape(b.shape), a.dimensions, cuts)}")
        print(f"{prefix} different {detail}")
        if equal and not seen_difference:
            print(f"FIRST DIFFERING FIELD {frame} {name} {detail}")
        equal = False
    return equal


def matching_files(folder, pattern):
    files = {}
    for path in folder.iterdir():
        match = pattern.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        # Runtime checkpoint generations put a UUID in the filename.
        # Match by domain and valid time, then hash the original file.
        key = f"{match[1]}.npz" if pattern is RESTART_NAME else path.name
        if key in files:
            raise ValueError(f"multiple files for {key} in {folder}")
        files[key] = path
    return files


def restart_geometry(split, name, grid, cuts):
    domain = name.split("_")[1]
    for path in sorted(history_folder(split).iterdir()):
        match = HISTORY_NAME.fullmatch(path.name)
        if match and match[1] == domain:
            with Dataset(path) as ds:
                extents = tuple(
                    {len(ds.dimensions[key]): key for key in AXES[axis]
                     if key in ds.dimensions} for axis in ("y", "x"))
                return extents, frame_cuts(ds, grid or report_grid(split, domain), cuts)
    return ({}, {}), ()


def compare_restart_members(left, right, name, extents, cuts):
    with ZipFile(left) as za, ZipFile(right) as zb:
        left_members, right_members = set(za.namelist()), set(zb.namelist())
        for member in sorted(left_members | right_members):
            sha = []
            for archive, members in ((za, left_members), (zb, right_members)):
                if member in members:
                    with archive.open(member) as stream:
                        sha.append(hashlib.file_digest(stream, "sha256").hexdigest())
                else:
                    sha.append("missing")
            if sha[0] == sha[1]:
                continue
            detail = ""
            if "missing" not in sha and member.endswith(".npy"):
                with za.open(member) as stream_a, zb.open(member) as stream_b:
                    a, b = (np.lib.format.read_array(stream, allow_pickle=False)
                            for stream in (stream_a, stream_b))
                if member != RESTART_HEADER and (a.shape, a.dtype) == (b.shape, b.dtype):
                    dims = tuple(f"axis{i}" for i in range(a.ndim))
                    if a.ndim >= 2:
                        horizontal = tuple(axis.get(size, fallback) for axis, size, fallback
                                           in zip(extents, a.shape[-2:], dims[-2:]))
                        dims = (*dims[:-2], *horizontal)
                    detail = " " + difference_summary(a, b, dims, cuts)
            print(f"RESTART MEMBER {name} {member} different "
                  f"reference_sha256={sha[0]} split_sha256={sha[1]}{detail}")
            if member == RESTART_HEADER and "missing" not in sha:
                a, b = (json.loads(array.tobytes()) for array in (a, b))
                fields = sorted(key for key in a.keys() | b.keys()
                                if key not in a or key not in b or a[key] != b[key])
                print(f"RESTART HEADER {name} different_keys={','.join(fields)}")


def compare_files(reference, split, *, label, pattern, grid=None, cuts=()):
    left_folder, right_folder = (map(history_folder, (reference, split))
                                 if pattern is HISTORY_NAME else (reference, split))
    left = matching_files(left_folder, pattern)
    right = matching_files(right_folder, pattern)
    if not left or not right:
        print(f"{label} missing files reference={len(left)} split={len(right)}")
        return False, False
    files_equal = fields_equal = True
    seen_difference = False
    for name in sorted(left.keys() | right.keys(), key=lambda n: (n.split("_", 2)[2], n)):
        if name not in left or name not in right:
            print(f"{label} {name} different missing={'reference' if name not in left else 'split'}")
            files_equal = fields_equal = False
            continue
        a, b = left[name], right[name]
        a_sha, b_sha = file_sha(a), file_sha(b)
        same = a_sha == b_sha
        files_equal &= same
        print(f"{label} {name} {'equal' if same else 'different'} "
              f"reference_sha256={a_sha} split_sha256={b_sha}")
        if label == "HISTORY":
            domain, day, time = pattern.fullmatch(name).groups()
            frame = f"{domain} {day}T{time.replace('_', ':')}"
            with Dataset(a) as da, Dataset(b) as db:
                for ds in (da, db):
                    ds.set_auto_maskandscale(False)
                    ds.set_auto_chartostring(False)
                locations = frame_cuts(da, grid or report_grid(split, domain), cuts)
                frame_equal = compare_frame(da, db, frame, locations, seen_difference)
                seen_difference |= not frame_equal
                fields_equal &= frame_equal
        elif not same:
            extents, locations = restart_geometry(split, name, grid, cuts)
            compare_restart_members(a, b, name, extents, locations)
    return files_equal, fields_equal


def parse_grid(value):
    match = re.fullmatch(r"([1-9]\d*)x([1-9]\d*)", value)
    if not match:
        raise argparse.ArgumentTypeError("grid must be GYxGX, for example 1x2")
    return tuple(map(int, match.groups()))


def parse_cut(value):
    match = re.fullmatch(r"([xy]):([1-9]\d*)", value)
    if not match:
        raise argparse.ArgumentTypeError("cut must be x:INDEX or y:INDEX")
    return match[1], int(match[2])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--grid", type=parse_grid, help="split grid GYxGX")
    parser.add_argument("--cut", action="append", type=parse_cut, default=[])
    args = parser.parse_args(argv)
    try:
        reference, split = map(run_folder, (args.reference, args.split))
        files, fields = compare_files(reference, split, label="HISTORY",
                                      pattern=HISTORY_NAME, grid=args.grid, cuts=args.cut)
        restarts, _ = compare_files(reference, split, label="RESTART", pattern=RESTART_NAME,
                                    grid=args.grid, cuts=args.cut)
    except (BadZipFile, OSError, ValueError) as exc:
        print(f"comparison error: {exc}", file=sys.stderr)
        return 2
    print(f"SUMMARY history_files_equal={files} history_fields_equal={fields} "
          f"restart_files_equal={restarts}")
    return 0 if files and fields and restarts else 1


if __name__ == "__main__":
    raise SystemExit(main())
