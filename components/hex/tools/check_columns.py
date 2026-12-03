"""The column comparer: decode column files (WCX1) and hold their values against the history's own, every level.

    python3 tools/check_columns.py --root RUN_FOLDER --history FRAME.nc --hour H [--cells 2000] [--fields all|a,b]
                                   [--zgrid ZGRID.nc] [--edge-check] [--out RESULT.json]

Written apart from the writer on purpose: its own cells.wcc reader, its own WCX1 decoder (inflate, split the bytes,
un-zigzag, undo the cell-to-cell residual, then the residual up the column), its own frame read (h5py) and its own
derivations in float64. At each chosen cell (random, plus the cells on each side of every block edge it lands near,
plus the first and the last cell) and at every level, a value passes when it is within half the level's step of the
frame's own (in log10 space for a log field), a NaN in the frame reads "no value", and a value at or under a log
field's floor reads "clear". With ``--zgrid`` the interface heights are held to the zgrid file within 0.5 m.
``all`` is every field the run's ``columns/index.json`` lists.

The winds are the frame's ``u_zonal``/``v_meridional`` (the WOOF-ArWen route), else MPAS-A's ``uReconstructZonal``/
``uReconstructMeridional`` (the MPAS-physics route), as the level writer reads them. With ``--edge-check`` the cell
winds of the whole frame are also held against its prognostic edge-normal ``u``: the mean of the two cells' winds
on each edge, projected on the edge normal (``angleEdge`` from east), against ``u`` at every edge and level
(correlation, mean and RMS difference; a reconstruction on the mesh, so close but not equal).
Verification tooling, not a run path.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

KAPPA = 2.0 / 7.0
# column field id -> (frame variable or derivation, scale)
FIELDS = {
    "temperature": ("T", 1.0), "theta": ("theta", 1.0), "u": ("u_zonal", 1.0), "v": ("v_meridional", 1.0),
    "w": ("w", 1.0), "rh": ("RH", 1.0), "qv": ("qv", 1000.0), "pressure": ("pressure", 0.01),
    "qc": ("qc", 1000.0), "qi": ("qi", 1000.0), "qs": ("qs", 1000.0), "qr": ("qr", 1000.0), "qg": ("qg", 1000.0),
    "reflectivity": ("refl10cm", 1.0),
}
#: The MPAS-A name a frame of the MPAS-physics route carries a wind under (rw-mpas keep::levels CARRIERS).
CARRIERS = {"u_zonal": "uReconstructZonal", "v_meridional": "uReconstructMeridional"}


def wcc_ids(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:4] == b"WCC1", "not a cells.wcc"
    n, tiles = struct.unpack_from("<II", b, 8)
    at = 64 + tiles * 20
    out = np.empty(n, dtype=np.int64)
    filled = 0
    for t in range(tiles):
        start, count = struct.unpack_from("<II", b, 64 + t * 20 + 8)
        assert start == filled
        at += count * 6
        out[filled:filled + count] = np.frombuffer(b, dtype="<u4", count=count, offset=at)
        at += count * 4
        filled += count
    return out


class Wcx:
    def __init__(self, path: Path):
        self.raw = path.read_bytes()
        assert self.raw[:4] == b"WCX1", path
        h = struct.unpack_from("<I", self.raw, 4)[0]
        self.head = json.loads(self.raw[8:8 + h])
        self.cells, self.levels, self.block = self.head["cells"], self.head["levels"], self.head["block"]
        nb = -(-self.cells // self.block)
        self.off = np.frombuffer(self.raw, "<u8", nb + 1, 8 + h)
        assert int(self.off[0]) == 8 + h + 8 * (nb + 1) and int(self.off[-1]) == len(self.raw)
        self._cache: dict[int, np.ndarray] = {}

    def block_codes(self, b: int) -> np.ndarray:
        if b not in self._cache:
            n = min(self.block, self.cells - b * self.block)
            L = self.levels
            body = np.frombuffer(zlib.decompress(self.raw[int(self.off[b]):int(self.off[b + 1])]), np.uint8)
            assert body.size == 2 * n * L
            z = ((body[:n * L].astype(np.int64) << 8) | body[n * L:].astype(np.int64)).reshape(n, L)
            d = (z >> 1) ^ -(z & 1)
            r = np.cumsum(d, axis=0) & 0xFFFF          # undo cell to cell
            self._cache[b] = (np.cumsum(r, axis=1) & 0xFFFF).astype(np.int64)  # undo up the column
        return self._cache[b]

    def codes(self, positions: np.ndarray) -> np.ndarray:
        out = np.empty((positions.size, self.levels), np.int64)
        for j, p in enumerate(positions):
            out[j] = self.block_codes(int(p) // self.block)[int(p) % self.block]
        return out


def main(argv=None) -> int:
    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--hour", type=int, required=True)
    ap.add_argument("--cells", type=int, default=2000)
    ap.add_argument("--fields", default="all")
    ap.add_argument("--zgrid", default=None)
    ap.add_argument("--edge-check", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    t0 = time.time()
    ids = wcc_ids(root / "cells.wcc")
    n = ids.size
    rng = np.random.default_rng(20261127 + a.hour)
    pos = np.unique(np.concatenate([rng.integers(0, n, a.cells), [0, n - 1, 1023, 1024, (n // 1024) * 1024 - 1,
                                                                  (n // 1024) * 1024]]))
    f = h5py.File(a.history, "r")
    hist_ids = f["indexToCellID"][:].astype(np.int64)
    at = np.full(int(hist_ids.max()) + 1, -1, dtype=np.int64)
    at[hist_ids] = np.arange(hist_ids.size)
    rows_in_frame = at[ids[pos]]
    assert (rows_in_frame >= 0).all()
    cache: dict[str, np.ndarray] = {}

    def carrier(name):
        return name if name in f or name not in CARRIERS else CARRIERS[name]

    def var(name):
        if name not in cache:
            cache[name] = f[carrier(name)][0][rows_in_frame].astype(np.float64)  # (chosen cells, levels)
        return cache[name]

    def truth(fid):
        src, scale = FIELDS[fid]
        if src == "T":
            return var("theta") * (var("pressure") / 1e5) ** KAPPA
        if src == "RH":
            p = var("pressure")
            tc = var("theta") * (p / 1e5) ** KAPPA - 273.15
            q = np.maximum(var("qv"), 0.0)
            e = p / 100.0 * q / (0.622 + q)
            es = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
            return np.maximum(100.0 * e / es, 0.0)
        return var(src) * scale

    if a.fields == "all":
        listed = json.loads((root / "columns" / "index.json").read_text()).get("fields") or []
        fields = [r["id"] for r in listed if r.get("id") in FIELDS]
    else:
        fields = a.fields.split(",")
    results, worst = [], 0.0
    for fid in fields:
        w = Wcx(root / "columns" / fid / f"{a.hour:03d}.wcx")
        codes = w.codes(pos)
        x = truth(fid)
        assert x.shape == codes.shape, (fid, x.shape, codes.shape)
        bad_nan = bad_clear = 0
        ratio = 0.0
        valued = 0
        for k, c in enumerate(w.head["coding"]):
            ck, xk = codes[:, k], x[:, k]
            bad_nan += int(((ck == 0) != np.isnan(xk)).sum())
            m = ck >= 2
            valued += int(m.sum())
            dec = c["lo"] + (ck[m] - 2.0) * c["step"]
            if c["type"] == "log10":
                clear = (xk <= c["floor"]) & ~np.isnan(xk)
                bad_clear += int(((ck == 1) != clear).sum())
                err = np.abs(dec - np.log10(xk[m]))
            else:
                bad_clear += int((ck == 1).sum())
                err = np.abs(dec - xk[m])
            if err.size:
                ratio = max(ratio, float(err.max() / (0.5 * c["step"])))
        ok = ratio <= 1.0 + 1e-6 and bad_nan == 0 and bad_clear == 0
        worst = max(worst, ratio)
        row = {"field": fid, "levels": w.levels, "cells": int(pos.size), "compared": int(pos.size * w.levels),
               "valued": valued, "worstErrOverHalfStep": round(ratio, 6), "noValueWrong": bad_nan,
               "clearWrong": bad_clear, "pass": ok}
        results.append(row)
        print(json.dumps(row), flush=True)
        for name in [FIELDS[fid][0]]:
            if name not in ("T", "RH", "theta", "pressure", "qv"):
                cache.pop(name, None)
    heights = None
    if a.zgrid:
        z = h5py.File(a.zgrid, "r")["zgrid"]
        zt = np.asarray(z[:])[ids[pos] - 1].astype(np.float64)  # mesh order: id - 1
        w = Wcx(root / "columns" / "static" / "zgrid.wcx")
        c = w.head["coding"][0]
        zc = c["lo"] + (w.codes(pos) - 2.0) * c["step"]
        heights = {"cells": int(pos.size), "interfaces": w.levels, "worstM": round(float(np.abs(zc - zt).max()), 4)}
    edges = None
    if a.edge_check:
        uz = f[carrier("u_zonal")][0].astype(np.float64)
        vm = f[carrier("v_meridional")][0].astype(np.float64)
        un = f["u"][0].astype(np.float64)
        coe = f["cellsOnEdge"][:].astype(np.int64) - 1
        ang = f["angleEdge"][:].astype(np.float64)[:, None]
        ue = 0.5 * (uz[coe[:, 0]] + uz[coe[:, 1]])
        ve = 0.5 * (vm[coe[:, 0]] + vm[coe[:, 1]])
        proj = ue * np.cos(ang) + ve * np.sin(ang)
        d = proj - un
        edges = {"edges": int(un.shape[0]), "levels": int(un.shape[1]), "from": [carrier("u_zonal"), carrier("v_meridional")],
                 "correlation": round(float(np.corrcoef(proj.ravel(), un.ravel())[0, 1]), 6),
                 "meanDiff": round(float(d.mean()), 4), "rmsDiff": round(float(np.sqrt((d * d).mean())), 4),
                 "rmsU": round(float(np.sqrt((un * un).mean())), 4),
                 "swappedCorrelation": round(float(np.corrcoef((ve * np.cos(ang) + ue * np.sin(ang)).ravel(),
                                                               un.ravel())[0, 1]), 6)}
        print(json.dumps({"edgeCheck": edges}), flush=True)
    summary = {"hour": a.hour, "history": Path(a.history).name, "cells": int(pos.size), "fields": len(results),
               "failed": [r for r in results if not r["pass"]], "worstErrOverHalfStep": round(worst, 6),
               "heights": heights, "edges": edges, "seconds": round(time.time() - t0, 1)}
    print(json.dumps(summary), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "fields": results}, indent=1))
    return 0 if not summary["failed"] and (heights is None or heights["worstM"] <= 0.5 + 1e-3) else 1


if __name__ == "__main__":
    sys.exit(main())
