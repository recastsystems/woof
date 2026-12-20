"""Experimental offline audit of paired, single-time NetCDF forecast files.

Pass a CSV with suite,hour,stream,reference,candidate columns. Use one row
per expected file, even for missing outputs. Compare stored words including
fill values, character arrays and signed zeros. Report, never intersect away,
missing fields and incompatible representations. A zero exit requires all
expected files and fields to be present and every stored word to match.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path

import netCDF4
import numpy as np

KEYS = ("suite", "hour", "stream")
COLUMNS = (*KEYS, "field", "status", "values", "different", "max_abs",
           "first_index", "first_ref_bits", "first_test_bits", "max_index",
           "dtype", "shape", "unit_ref", "unit_test", "detail")


def _slabs(shape, limit):
    """Choose the largest contiguous slabs within the word budget."""
    if not shape:
        yield ()
        return
    axis = len(shape) - 1
    size = 1
    while axis > 0 and size * shape[axis] <= limit:
        size *= shape[axis]
        axis -= 1
    width = max(1, limit // size)
    for prefix in itertools.product(*(range(n) for n in shape[:axis])):
        for start in range(0, shape[axis], width):
            yield prefix + (slice(start, start + width),)


def _position(i, shape):
    return ",".join(map(str, np.unravel_index(i, shape))) or "scalar"


def compare_field(a, b, words=2**23):
    """Return a raw bit count and the largest numerical error for one pair."""
    meta = dict(dtype=str(a.dtype), shape="x".join(map(str, a.shape)),
                unit_ref=getattr(a, "units", ""), unit_test=getattr(b, "units", ""))
    if (a.dimensions != b.dimensions or a.shape != b.shape or
            a.dtype != b.dtype or not a.size or
            getattr(a.dtype, "kind", "") not in "iufS" or
            a.dtype.itemsize not in (1, 2, 4, 8)):
        return dict(meta, status="incompatible",
                    detail=f"{a.dimensions} {a.shape} {a.dtype} vs "
                           f"{b.dimensions} {b.shape} {b.dtype}")
    char = a.dtype.kind == "S"
    bits = np.dtype(f"u{a.dtype.itemsize}")
    seen = different = 0
    peak = 0
    nonfinite = False
    for sl in _slabs(a.shape, words):
        left, right = (np.asarray(v[sl]).ravel() for v in (a, b))
        x, y = left.view(bits), right.view(bits)
        diff = x != y
        count = int(np.count_nonzero(diff))
        if count:
            if not different:
                i = int(diff.argmax())
                meta.update(first_index=_position(seen + i, a.shape),
                            first_ref_bits=hex(int(x[i])), first_test_bits=hex(int(y[i])))
            different += count
            if not char:
                # Python ints keep int64 extremes exact, even above 2**53.
                cast = object if a.dtype.kind in "iu" and a.dtype.itemsize == 8 else np.float64
                with np.errstate(invalid="ignore", over="ignore"):
                    delta = np.abs(left[diff].astype(cast) - right[diff].astype(cast))
                if cast is not object and not np.isfinite(delta).all():
                    nonfinite = True
                elif not nonfinite:
                    j = int(delta.argmax())
                    if delta[j] > peak:
                        peak = delta[j]
                        i = np.flatnonzero(diff)[j]
                        meta["max_index"] = _position(seen + int(i), a.shape)
        seen += x.size
    if seen != math.prod(a.shape):
        raise ValueError(f"incomplete traversal: {seen} of {a.shape}")
    if nonfinite:
        meta.pop("max_index", None)
    return dict(meta, status="different" if different else "equal", values=seen,
                different=different, max_abs="" if char else "nonfinite" if nonfinite else peak)


def compare_pair(reference, candidate, words=2**23):
    paths = (Path(reference), Path(candidate))
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        yield dict(status="missing_file", detail=", ".join(missing))
        return
    with netCDF4.Dataset(paths[0]) as a, netCDF4.Dataset(paths[1]) as b:
        for dataset in (a, b):
            dataset.set_auto_maskandscale(False)
            dataset.set_auto_chartostring(False)
        if a.groups or b.groups or not (a.variables or b.variables):
            yield dict(status="unsupported", detail="expected nonempty, flat files")
            return
        for field in sorted(a.variables.keys() | b.variables.keys()):
            if field not in a.variables:
                yield dict(field=field, status="candidate_only")
            elif field not in b.variables:
                yield dict(field=field, status="reference_only")
            else:
                yield dict(field=field, **compare_field(a[field], b[field], words))


def audit(manifest, output):
    writer = csv.DictWriter(output, fieldnames=COLUMNS)
    writer.writeheader()
    failed = False
    seen = set()
    for row in csv.DictReader(manifest):
        key = tuple(row[k] for k in KEYS)
        if key in seen or not all(key):
            raise ValueError(f"duplicate or incomplete file identity: {key}")
        seen.add(key)
        for result in compare_pair(row["reference"], row["candidate"]):
            writer.writerow({**dict(zip(KEYS, key)), **result})
            failed |= result["status"] != "equal"
        output.flush()
    if not seen:
        raise ValueError("empty manifest")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.manifest.open(newline="") as src, args.output.open("x", newline="") as dest:
        raise SystemExit(audit(src, dest))
