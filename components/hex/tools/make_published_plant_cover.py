#!/usr/bin/env python3
"""Make data/published-plant-cover: what leaving the satellite's blank pixels out does to the ready global statics.

    make_published_plant_cover.py PUBLISHED NEW OUT.npz

PUBLISHED is the ready file of a global mesh and NEW the same mesh from a builder that leaves the blank pixels out. A cell whose
twelve months change by one factor (its blank pixels are blank all year) keeps the factor, any other its twelve values. The
cells of data/published-static-repairs.v1.json, land that the published file has as sea among them, take their values from there."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from netCDF4 import Dataset

from woof.hex.published_static import blanks_left_out, row_of

#: The two files' own arithmetic: a cell under this is the same in both, and a factor holds when it gives every month this close.
SAME = 2e-6


def table(published: Path, new: Path) -> dict[str, np.ndarray]:
    found = row_of(published)
    if found is None:
        raise SystemExit(f"{published} is not a published file of data/published-static-repairs.v1.json")
    if blanks_left_out(published) or not blanks_left_out(new):
        raise SystemExit("the first file must count the blank pixels and the second leave them out")
    read = lambda path: np.asarray(Dataset(path)["greenfrac"][:], dtype=np.float32)  # noqa: E731
    old, now = read(published), read(new)
    changed = np.abs(now - old).max(axis=1) > SAME * np.maximum(old.max(axis=1), 1e-3)
    changed[[item["cell"] for item in found[1]["cells"]]] = False
    total = old.sum(axis=1, dtype=np.float64)
    factor = np.divide(now.sum(axis=1, dtype=np.float64), total, out=np.ones(total.shape), where=total > 0).astype(np.float32)
    one = changed & (np.abs(old * factor[:, None] - now).max(axis=1) <= SAME * now.max(axis=1))
    cell, whole = np.flatnonzero(one).astype(np.int32), np.flatnonzero(changed & ~one).astype(np.int32)
    return {"cell": cell, "factor": factor[cell], "whole": whole, "months": now[whole]}


if __name__ == "__main__":
    published, new, out = map(Path, sys.argv[1:4])
    made = table(published, new)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **made)
    print(f"{out}: {made['cell'].size} cells by a factor, {made['whole'].size} by their months, {out.stat().st_size} bytes")
