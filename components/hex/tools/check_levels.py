"""The native-level comparer: decode level planes (WCP1) and hold every cell against the history's own values.

    python3 tools/check_levels.py --root RUN_FOLDER --history FRAME.nc --hour H [--levels 1,22,47,64,104,127]
                                  [--fields all|a,b] [--out RESULT.json]

Written apart from the writer on purpose: its own cells.wcc reader, its own WCP1 decoder (the page's arithmetic:
inflate, split bytes, un-zigzag, running sum), its own frame read (h5py) and its own derivations in float64. A
plane passes when every cell's value read back is within half the plane's header step of the frame's own value (in
log10 space for a log field), every NaN cell reads "no value", and every cell at or under a log field's floor reads
"clear". Verification tooling, not a run path.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

KT = 1.9438445
KAPPA = 2.0 / 7.0
WIND_K = 93.0

# field id -> (frame variable or derivation, scale, grid)
FIELDS = {
    "temperature": ("T", 1.0, "full"), "theta": ("theta", 1.0, "full"), "wind_speed": ("SPEED", KT, "full"),
    "wind": ("WIND", KT, "full"), "u": ("u_zonal", 1.0, "full"), "v": ("v_meridional", 1.0, "full"),
    "w": ("w", 1.0, "interface"), "rh": ("RH", 1.0, "full"), "qv": ("qv", 1000.0, "full"),
    "pressure": ("pressure", 0.01, "full"), "rho": ("rho", 1.0, "full"), "qc": ("qc", 1000.0, "full"),
    "qi": ("qi", 1000.0, "full"), "qs": ("qs", 1000.0, "full"), "qr": ("qr", 1000.0, "full"),
    "qg": ("qg", 1000.0, "full"), "reflectivity": ("refl10cm", 1.0, "full"), "nc": ("nc", 1e-6, "full"),
    "ni": ("ni", 1e-6, "full"), "nr": ("nr", 1e-6, "full"), "ng": ("ng", 1e-6, "full"), "nwfa": ("nwfa", 1e-6, "full"),
    "nifa": ("nifa", 1e-6, "full"), "volg": ("volg", 1e6, "full"), "tke": ("tke_edmf", 1.0, "full"),
    "soil_temperature": ("tslb", 1.0, "soil"), "soil_moisture": ("smois", 1.0, "soil"),
    "gwd_u_tendency": ("dtaux3d", 1.0, "full"), "gwd_v_tendency": ("dtauy3d", 1.0, "full"),
    "pbl_u_tendency": ("rubldiff", 1.0, "full"), "pbl_v_tendency": ("rvbldiff", 1.0, "full"),
}


def wcc_ids(path: Path) -> np.ndarray:
    b = path.read_bytes()
    assert b[:4] == b"WCC1", "not a cells.wcc"
    n, tiles = struct.unpack_from("<II", b, 8)
    rows = 64
    at = rows + tiles * 20
    out = np.empty(n, dtype=np.int64)
    filled = 0
    for t in range(tiles):
        start, count = struct.unpack_from("<II", b, rows + t * 20 + 8)
        assert start == filled
        at += count * 6
        out[filled:filled + count] = np.frombuffer(b, dtype="<u4", count=count, offset=at)
        at += count * 4
        filled += count
    assert filled == n
    return out


def read_wcp(path: Path) -> tuple[dict, np.ndarray]:
    b = path.read_bytes()
    assert b[:4] == b"WCP1", f"{path} is not WCP1"
    (h,) = struct.unpack_from("<I", b, 4)
    header = json.loads(b[8:8 + h])
    raw = np.frombuffer(zlib.decompress(b[8 + h:]), dtype=np.uint8)
    n = header["cells"]
    assert raw.size == 2 * n
    hi, lo = raw[:n].astype(np.uint16), raw[n:].astype(np.uint16)
    if header["coding"]["type"] == "wind":
        codes = (np.cumsum(hi, dtype=np.uint64) % 256).astype(np.uint16) << 8
        codes |= (np.cumsum(lo, dtype=np.uint64) % 256).astype(np.uint16)
        return header, codes
    z = (hi << 8) | lo
    d = (z >> 1).astype(np.int64) ^ -(z & 1).astype(np.int64)
    codes = (np.cumsum(d) % 65536).astype(np.uint16)
    return header, codes


def wind_of(q):
    return q * (1.0 + np.abs(q) / WIND_K)


def wind_half_step(x):
    a = 0.5 * WIND_K * (np.sqrt(1.0 + 4.0 * np.abs(x) / WIND_K) - 1.0)
    return 0.5 * (wind_of(np.floor(a) + 1.0) - wind_of(np.floor(a)))


def main(argv=None) -> int:
    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--hour", type=int, required=True)
    ap.add_argument("--levels", default="1,22,47,64,104,127")
    ap.add_argument("--fields", default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    root = Path(a.root)
    t0 = time.time()
    f = h5py.File(a.history, "r")
    ids = wcc_ids(root / "cells.wcc")
    hist_ids = f["indexToCellID"][:].astype(np.int64)
    at = np.full(int(hist_ids.max()) + 1, -1, dtype=np.int64)
    at[hist_ids] = np.arange(hist_ids.size)
    order = at[ids]
    assert (order >= 0).all(), "cells.wcc names a cell the history lacks"
    want = [int(x) for x in a.levels.split(",")]
    fields = list(FIELDS) if a.fields == "all" else a.fields.split(",")
    cache: dict[str, np.ndarray] = {}

    def var(name):
        if name not in cache:
            cache[name] = f[name][0][order].astype(np.float64)  # (cells in file order, levels)
        return cache[name]

    def truth(fid, k):
        src, scale, _ = FIELDS[fid]
        if src == "T":
            return var("theta")[:, k] * (var("pressure")[:, k] / 1e5) ** KAPPA
        if src == "SPEED":
            return np.hypot(var("u_zonal")[:, k], var("v_meridional")[:, k]) * KT
        if src == "RH":
            p = var("pressure")[:, k]
            tc = var("theta")[:, k] * (p / 1e5) ** KAPPA - 273.15
            q = np.maximum(var("qv")[:, k], 0.0)
            e = p / 100.0 * q / (0.622 + q)
            es = 6.112 * np.exp(17.67 * tc / (tc + 243.5))
            return np.maximum(100.0 * e / es, 0.0)
        return var(src)[:, k] * scale

    results = []
    worst_ratio = 0.0
    for fid in fields:
        src, scale, grid = FIELDS[fid]
        if grid == "soil":
            levels = [1, 2, 3, 4]
        elif grid == "interface":
            levels = sorted(set([1] + want + [128]))
        else:
            levels = want
        for level in levels:
            path = root / "levels" / fid / f"{level:03d}" / f"{a.hour:03d}.wcp"
            if not path.is_file():
                results.append({"field": fid, "level": level, "missing": True})
                continue
            header, codes = read_wcp(path)
            k = level - 1
            row = {"field": fid, "level": level, "bytes": path.stat().st_size, "coding": header["coding"]["type"]}
            if src == "WIND":
                u = var("u_zonal")[:, k] * KT
                v = var("v_meridional")[:, k] * KT
                du = wind_of((codes >> 8).astype(np.float64) - 128.0)
                dv = wind_of((codes & 255).astype(np.float64) - 128.0)
                cap = wind_of(127.0)
                eu = np.where(np.abs(u) >= cap, 0.0, np.abs(du - u)) / wind_half_step(u)
                ev = np.where(np.abs(v) >= cap, 0.0, np.abs(dv - v)) / wind_half_step(v)
                ratio = float(max(eu.max(), ev.max()))
                row.update({"maxErrOverHalfStep": round(ratio, 6), "maxErrKt": round(float(max(np.abs(du - u).max(), np.abs(dv - v).max())), 4)})
            else:
                x = truth(fid, k)
                c = header["coding"]
                step, lo = c["step"], c["lo"]
                nan_ok = bool(((codes == 0) == np.isnan(x)).all())
                if c["type"] == "log10":
                    clear = x <= c["floor"]
                    clear_ok = bool(((codes == 1) == (clear & ~np.isnan(x))).all())
                    m = (codes >= 2)
                    dec = lo + (codes[m].astype(np.float64) - 2.0) * step
                    err = np.abs(dec - np.log10(x[m])) if m.any() else np.zeros(1)
                else:
                    clear_ok = bool((codes != 1).all())
                    m = (codes >= 2)
                    dec = lo + (codes[m].astype(np.float64) - 2.0) * step
                    err = np.abs(dec - x[m]) if m.any() else np.zeros(1)
                ratio = float(err.max() / (0.5 * step))
                row.update({"step": step, "maxErr": float(err.max()), "maxErrOverHalfStep": round(ratio, 6),
                            "nanOk": nan_ok, "clearOk": clear_ok, "valued": int(m.sum()),
                            "min": header.get("min"), "max": header.get("max")})
                if not (nan_ok and clear_ok):
                    ratio = max(ratio, 99.0)
            # Float64 rounding of the decode itself: a plane passes at half a step plus one part in a million. The wind
            # plane is coded from the knots as float32 (the globe's Coder::encode_wind takes f32), so a component on
            # a step's edge may land one float32 rounding (about 1e-5 kt) past half the curve step.
            row["pass"] = ratio <= 1.0 + (1e-4 if src == "WIND" else 1e-6)
            worst_ratio = max(worst_ratio, ratio)
            results.append(row)
            print(json.dumps(row), flush=True)
        # Free the field's own variable (the derivation inputs stay).
        if src not in ("T", "SPEED", "RH", "WIND") and src not in ("theta", "pressure", "qv", "u_zonal", "v_meridional"):
            cache.pop(src, None)
    summary = {"hour": a.hour, "planes": len([r for r in results if not r.get("missing")]),
               "missing": len([r for r in results if r.get("missing")]),
               "failed": [r for r in results if r.get("pass") is False],
               "worstErrOverHalfStep": round(worst_ratio, 6), "cellsPerPlane": int(ids.size),
               "seconds": round(time.time() - t0, 1)}
    print("SUMMARY " + json.dumps(summary), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summary, "planes": results}, indent=1))
    return 0 if not summary["failed"] and not summary["missing"] else 1


if __name__ == "__main__":
    sys.exit(main())
