#!/usr/bin/env python3
"""Run the generated GFS Noah-MP CUDA kernel (noahmpdrv_run, one thread a column) on a harness columns file
and write the outputs in the harness layout (CCPP standard names), then compare with the Fortran reference.

  run_gpu_noahmp.py --cuh noahmp_gfs_gen.cuh --layout noahmp_gfs_layout.json --meta noahmpdrv.meta
      --tables noahmp_tables.bin --fpvs fpvs_table.bin --in IN.nc --out OUT.nc [--fp32] [--steps N]
      [--ref REF.nc]
"""
import argparse, json, re, sys, time
import numpy as np
import netCDF4 as nc
import cupy as cp

GFS_V17_OPTIONS = {"DVEG": 4, "CRS": 2, "BTR": 1, "RUN": 1, "SFC": 3, "FRZ": 1, "INF": 1, "RAD": 3, "ALB": 1,
                   "SNF": 4, "TBOT": 2, "STC": 3, "TRS": 2, "DIAG": 2,
                   # noahmpdrv_run's own hard-coded words
                   "RSF": 4, "SOIL": 1, "PEDO": 1, "CROP": 0, "GLA": 2, "Z0M": 1,
                   # the pinned source as written, which is what the Fortran reference runs (--land-heat: corrected)
                   "HEAT": 0, "WATER": 0}


def parse_meta(path, table="noahmpdrv_run"):
    out, cur, name = {}, None, None
    for raw in open(path):
        s = raw.split("#", 1)[0].strip()
        if not s:
            continue
        if s == "[ccpp-arg-table]":
            cur = None
            continue
        m = re.match(r"^name\s*=\s*(\S+)", s)
        if m and cur is None and name is None:
            pass
        m = re.match(r"^\[\s*(\w+)\s*\]$", s)
        if m:
            name = m.group(1).lower()
            if cur is not None:
                cur[name] = {}
            continue
        m = re.match(r"^name\s*=\s*(\S+)", s)
        if m and name is None or (m and cur is None):
            cur = {} if m.group(1).lower() == table else None
            if cur is not None:
                out = cur
            name = None
            continue
        if cur is not None and name and "=" in s:
            k, v = s.split("=", 1)
            cur[name][k.strip()] = v.strip()
    return out


def np_ctype(ct, fp32):
    return {"real_t": np.float32 if fp32 else np.float64, "double": np.float64, "int": np.int32,
            "bool": np.bool_}[ct]


def main():
    ap = argparse.ArgumentParser()
    for k in ("cuh", "layout", "meta", "tables", "fpvs", "in", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--ref")
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--glibc", default="glibc_flt64.cuh", help="engine glibc-equal binary64 libm (strict path)")
    ap.add_argument("--fmad", action="store_true", help="allow FMA contraction (fast path)")
    ap.add_argument("--land-heat", action="store_true", help="with the engine's land heat correction")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--dump-steps", default="", help="comma list of steps whose state is written as OUT.<step>.nc")
    a = ap.parse_args()
    lay = json.load(open(a.layout))
    meta = parse_meta(a.meta)
    std_of = {k: v.get("standard_name") for k, v in meta.items()}
    fp32 = a.fp32
    rt = np.float32 if fp32 else np.float64
    # ---- tables struct
    tfields = []
    for t in lay["tables"]:
        dt = np_ctype(t["ctype"], fp32)
        tfields.append((t["name"], dt, (t["count"],)) if t["count"] > 1 or t["dims"] else (t["name"], dt))
    TDT = np.dtype(tfields, align=True)
    tabs = np.zeros(1, TDT)
    raw = open(a.tables, "rb").read()
    off = 0
    for t in lay["tables"]:
        if t["module"] != "noahmp_tables":
            continue
        fdt = np.int32 if t["ctype"] == "int" else np.float64
        n = t["count"]
        v = np.frombuffer(raw, fdt, n, off)
        off += v.nbytes
        tabs[t["name"]] = v.reshape(tabs[t["name"]].shape[1:]) if n > 1 or t["dims"] else v[0]
    assert off == len(raw), (off, len(raw))
    fp = np.frombuffer(open(a.fpvs, "rb").read(), np.float64)
    FDT = np.dtype([("c1", np.float64), ("c2", np.float64), ("tb", np.float64, (7501,))], align=True)
    fpv = np.zeros(1, FDT)
    fpv["c1"], fpv["c2"], fpv["tb"] = fp[0], fp[1], fp[2:]
    d_tabs = cp.asarray(tabs.view(np.uint8))
    d_fpv = cp.asarray(fpv.view(np.uint8))
    # ---- inputs
    D = nc.Dataset(a.in_ if hasattr(a, "in_") else getattr(a, "in"))
    ncol = D.dimensions["col"].size
    afields, keep = [], {}
    host = {}
    for f in lay["drv_args"]:
        nm = f["name"]
        std = std_of.get(nm)
        if f["kind"] == "array":
            afields.append((nm, np.uint64))
            dt = np_ctype(f["ctype"], fp32)
            if std and std in D.variables:
                v = np.array(D[std][:])
                arr = np.ascontiguousarray(v.astype(dt))
            elif f.get("optional"):
                arr = None
            elif f["intent"] == "out" and f["rank"] == 1:
                arr = np.zeros(ncol, dt)
            elif nm in ("rmol1", "flhc1", "flqc1"):
                arr = np.zeros(ncol, dt)
            else:
                raise KeyError(f"no input for {nm} ({std})")
            if arr is None:
                continue
            host[nm] = arr
        elif f["kind"] == "scalar_ptr":
            afields.append((nm, np.uint64))
            host[nm] = np.zeros(1, np_ctype(f["ctype"], fp32))
        else:
            afields.append((nm, np_ctype(f["ctype"], fp32)))
    ADT = np.dtype(afields, align=True)
    A = np.zeros(1, ADT)
    dev = {k: cp.asarray(v) for k, v in host.items()}
    for f in lay["drv_args"]:
        nm = f["name"]
        if f["kind"] in ("array", "scalar_ptr"):
            A[nm] = dev[nm].data.ptr if nm in dev else 0
        else:
            std = std_of.get(nm)
            if nm == "im":
                val = ncol
            elif std in D.variables:
                val = np.array(D[std][:]).item()
            elif nm == "lsnowl":
                val = -2
            elif nm in ("km",):
                val = 4
            else:
                raise KeyError(f"no scalar {nm} ({std})")
            A[nm] = val
    d_A = cp.asarray(A.view(np.uint8))
    # ---- compile
    src = open(a.cuh).read()
    strict = not fp32 and not a.fmad
    if strict and a.glibc:
        src = open(a.glibc).read() + "\n#define NMP_GLIBC64 1\n" + src
    opts = ["-std=c++17", "-diag-suppress=177,550,549", "--fmad=true" if a.fmad else "--fmad=false"]
    opts += [f"-DNMP_OPT_{k}={v}" for k, v in {**GFS_V17_OPTIONS, "HEAT": int(a.land_heat)}.items()]
    if fp32:
        opts.append("-DNMP_FP32")
    if a.fmad:
        opts.append("-DNMP_FAST")
    t0 = time.time()
    mod = cp.RawModule(code=src, options=tuple(opts), backend="nvrtc")
    k = mod.get_function("noahmpdrv_run_kernel")
    tc = time.time() - t0
    threads = 128
    blocks = (ncol + threads - 1) // threads
    times = []
    dumps = {int(x) for x in a.dump_steps.split(",") if x}
    for s in range(a.steps):
        cp.cuda.Device().synchronize()
        t1 = time.time()
        k((blocks,), (threads,), (d_tabs, d_fpv, d_A))
        cp.cuda.Device().synchronize()
        times.append(time.time() - t1)
        if (s + 1) in dumps:
            write_out(a.out + f".{s + 1}.nc", D, lay, dev, std_of)
    times = times if len(times) <= 5 else times[:2] + [sum(times[2:]) / len(times[2:])]
    stop = mod.get_global("nmp_stop_flag")
    stopv = int(cp.ndarray((1,), cp.int32, stop).get()[0])
    write_out(a.out, D, lay, dev, std_of, extra={"compile_seconds": tc, "kernel_seconds": json.dumps(times),
                                                 "stop_flag": stopv})
    print(f"compiled {tc:.1f} s; kernel {['%.5f' % x for x in times]} s; stop_flag {stopv}")
    if a.ref:
        compare(a.out, a.ref, getattr(a, "in"))


def write_out(path, D, lay, dev, std_of, extra=None):
    O = nc.Dataset(path, "w")
    for dn, dd in D.dimensions.items():
        O.createDimension(dn, dd.size)
    for f in lay["drv_args"]:
        nm = f["name"]
        if f["kind"] != "array" or f["intent"] not in ("out", "inout") or nm not in dev:
            continue
        std = std_of.get(nm)
        if not std:
            continue
        v = cp.asnumpy(dev[nm])
        if std in D.variables:
            dims = D[std].dimensions
        else:
            dims = ("col",) if v.ndim == 1 else ("x%d" % v.shape[0], "col")
            for dn, sz in zip(dims, v.shape):
                if dn not in O.dimensions:
                    O.createDimension(dn, sz)
        O.createVariable(std, v.dtype if v.dtype != np.bool_ else np.int8, dims)[:] = v
    for k_, v_ in (extra or {}).items():
        setattr(O, k_, v_)
    O.close()


def compare(out, ref, inp):
    O, R, I = nc.Dataset(out), nc.Dataset(ref), nc.Dataset(inp)
    dry = np.array(I["flag_nonzero_land_surface_fraction"][:]).astype(bool)
    rows = []
    for k in O.variables:
        if k not in R.variables:
            continue
        o = np.array(O[k][:], dtype=np.float64)
        r = np.array(R[k][:], dtype=np.float64)
        if o.shape != r.shape:
            rows.append((k, "shape", o.shape, r.shape))
            continue
        m = dry if o.ndim == 1 else np.broadcast_to(dry, o.shape)
        diff = np.abs(o - r)[m]
        scale = np.abs(r)[m]
        nb = int(np.sum(o[m] != r[m]))
        rel = float(np.max(diff / np.maximum(scale, 1e-300))) if diff.size else 0.0
        rows.append((k, nb, int(m.sum()), float(diff.max()) if diff.size else 0.0, rel))
    for r in sorted(rows, key=lambda x: -(x[4] if isinstance(x[1], int) else 1e9)):
        print(r)


if __name__ == "__main__":
    main()
