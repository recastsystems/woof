"""GFS v17 SA-TKE-EDMF qualification on real forecast columns (verification harness, never a forecast path).

Inputs: column captures (pblcols-call*.npz, written by a forecast with the capture
hook) or the synthetic regimes of check.columns().  For each set it runs:

  strict  the packed binary64 GPU column (woof.core.satmedmf.run_device,
          satmedmf_options) against the Fortran reference library given, word
          for word (check.compare, strict).
  fused   the forecast's own fused kernel (binary64, from the FP32 fields) against
          the reference cast to the fused outputs, word for word.
  fast    the fused binary32 kernel (satmedmf_precision = "single") against the
          binary64 fused kernel, and, when --oracle-r4 is given, the scheme's own
          single-precision Fortran build against the binary64 one, so the fast
          path's error is stated beside the error of GFS's own 32-bit build.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from tools.satmedmf_ccpp_oracle.check import Oracle, columns, compare

PACKED = ("u", "v", "t", "q", "swh", "hlw", "prsi", "prsl", "prslk", "phii", "phil", "sfc")


def mesh_labels(labels, idx, terrain, mesh_history):
    """Add latitude classes when the columns' terrain is the mesh's own (so the physics order is
    the mesh order): tropics |lat| < 20, polar_night lat < -67 (21 May), arctic lat > 67."""
    import netCDF4
    d = netCDF4.Dataset(mesh_history)
    lat = np.degrees(np.asarray(d.variables["latCell"][:], np.float64))
    ter = np.asarray(d.variables["ter"][:] if "ter" in d.variables else d.variables["zgrid"][:, 0], np.float64)
    if ter.ndim > 1:
        ter = ter.reshape(-1)
    same = bool(np.allclose(ter[idx], terrain, atol=1e-2))
    if not same:
        return labels, {"mesh_order_verified": False}
    la = lat[idx]
    extra = np.where(np.abs(la) < 20, "tropics", np.where(la < -67, "polar_night", np.where(la > 67, "arctic_day", "")))
    return labels, {"mesh_order_verified": True, "lat": la, "lat_class": extra}


def load_sets(paths, synthetic, mesh_history=None):
    sets = []
    for p in paths:
        z = np.load(p, allow_pickle=False)
        x = {k: np.asfortranarray(z["packed_" + k].astype(np.float64)) for k in PACKED}
        raw = {k[4:]: z[k] for k in z.files if k.startswith("raw_")}
        labels = z["labels"]
        info = {}
        if mesh_history:
            labels, info = mesh_labels(labels, z["idx"], raw["zif"][0], mesh_history)
        sets.append(dict(name=Path(p).stem, x=x, raw=raw, dt=float(z["dt"]), dxdy=float(z["dxdy"]),
                         labels=labels, q_names=list(z["q_names"]), mesh=info))
    if synthetic:
        x = columns(ncolumns=256, nlevels=55, ntrac=10)
        sets.append(dict(name="synthetic", x=x, raw=None, dt=360.0, dxdy=None,
                         labels=np.array(["synthetic"] * 256), q_names=None, mesh={}))
    return sets


def fused(raw, nt, dt, dxdy, options, single):
    """The forecast's fused kernel on captured FP32 fields (one column per thread)."""
    import cupy as cp
    from woof.core.satmedmf import (_table, option_module, workspace_capacity, _allocate_workspace,
                                     _workspace_budget_bytes)
    from woof.core.kernels import get_kernel
    from woof.core import satmedmf_fast as sf
    nz, n = raw["u"].shape
    f = lambda a: cp.ascontiguousarray(cp.asarray(a, dtype=cp.float32))
    ins = [f(raw[k]) for k in ("u", "v", "t", "swh", "hlw", "prsl", "prsi", "zif")]
    ins.append(f(raw["rho0"]))
    ins += [f(raw[k]) for k in ("znt", "vegfra", "xland", "br", "tsk", "hfx", "qfx", "ust", "wspd",
                                "u10", "v10", "fm", "fh", "msft")]
    qs = [f(raw["q"][m]) for m in range(nt)]
    qptr = cp.asarray(np.array([a.data.ptr for a in qs], dtype=np.uint64))
    outs = [cp.zeros((nz, n), cp.float32) for _ in range(4)]
    dqs = [cp.zeros((nz, n), cp.float32) for _ in range(nt - 1)]
    dqptr = cp.asarray(np.array([a.data.ptr for a in dqs], dtype=np.uint64))
    pblh = cp.zeros(n, cp.float32); kpbl = cp.zeros(n, cp.int32)
    exh = cp.zeros((nz, n), cp.float32); exm = cp.zeros((nz, n), cp.float32)
    if single:
        table = sf._table_f32(); kernel = sf.get_fast_physics_kernel(options)
        ws_dtype = cp.float32; dt_arg = np.float32(dt); dxdy_arg = np.float32(dxdy)
    else:
        table = _table(); kernel = get_kernel(option_module(options), "satmedmf_column_physics_f32")
        ws_dtype = cp.float64; dt_arg = np.float64(dt); dxdy_arg = np.float64(dxdy)
    capacity = workspace_capacity(nz, nt)
    chunk = max(32, (_workspace_budget_bytes(options=options) // (capacity * (4 if single else 8))) // 32 * 32)
    ws, chunk = _allocate_workspace(n, chunk, capacity, ws_dtype)
    status = cp.zeros(4, cp.int32)
    for first in range(0, n, chunk):
        nc = min(chunk, n - first)
        kernel(((nc + 127) // 128,), (128,), (np.int32(first), np.int32(nc), np.int64(n), np.int32(nz), np.int32(nt),
               dt_arg, dxdy_arg, *ins, qptr, *outs, dqptr, pblh, kpbl, exh, exm, ws, np.int32(capacity), table, status))
    st = status.get()
    res = {"du": outs[0], "dv": outs[1], "dtheta": outs[2], "dtke": outs[3], "pblh": pblh, "kpbl": kpbl,
           "exch_h": exh, "exch_m": exm}
    for j in range(nt - 1):
        res[f"dq{j}"] = dqs[j]
    return {k: cp.asnumpy(v) for k, v in res.items()}, st.tolist()


def oracle_as_fused(ref, x, dt):
    """The reference outputs in the fused kernel's output words (its own casts)."""
    nt = x["q"].shape[2]
    out = {"du": ref["du"].T.astype(np.float32), "dv": ref["dv"].T.astype(np.float32),
           "dtheta": (ref["tdt"] / x["prslk"]).T.astype(np.float32),
           "dtke": ref["rtg"][:, :, nt - 1].T.astype(np.float32),
           "pblh": ref["hpbl"].astype(np.float32), "kpbl": ref["kpbl"].astype(np.int32),
           "exch_h": ref["dkt"].T.astype(np.float32), "exch_m": ref["dku"].T.astype(np.float32)}
    old = x["q"][:, :, : nt - 1]; new = old + dt * ref["rtg"][:, :, : nt - 1]
    den_old = 1.0 - old[:, :, 0]; den_new = 1.0 - new[:, :, 0]
    rate = (new / den_new[:, :, None] - old / den_old[:, :, None]) / dt
    for j in range(nt - 1):
        out[f"dq{j}"] = rate[:, :, j].T.astype(np.float32)
    return out


def words_equal(a, b):
    a = np.ascontiguousarray(a); b = np.ascontiguousarray(b)
    if a.dtype.kind == "f":
        return int((a.view(np.uint32 if a.dtype == np.float32 else np.uint64)
                    != b.view(np.uint32 if b.dtype == np.float32 else np.uint64)).sum())
    return int((a != b).sum())


def err_stats(test, ref):
    """Max |error|, and that maximum as a fraction of the field's largest magnitude."""
    out = {}
    for k in ref:
        a = np.asarray(test[k], np.float64); b = np.asarray(ref[k], np.float64)
        scale = float(np.max(np.abs(b))) or 1.0
        e = np.abs(a - b)
        out[k] = {"max_abs": float(e.max()), "max_rel_to_field_max": float(e.max() / scale),
                  "rms_rel_to_field_rms": float(np.sqrt(np.mean(e ** 2)) / (np.sqrt(np.mean(b ** 2)) or 1.0)),
                  "differing_words": int((a != b).sum()), "words": int(a.size)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("captures", nargs="*")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--options", default="gfs_v17")
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--oracle-r4", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh-history", default=None, help="a history file of the same mesh (latCell, ter)")
    ap.add_argument("--dts", default="", help="extra physics steps (s) to run every set at, e.g. 360")
    a = ap.parse_args()
    import woof.core.satmedmf as sm
    from woof.numerics import is_strict
    ref_lib = Oracle(a.oracle)
    r4_lib = Oracle(a.oracle_r4) if a.oracle_r4 else None
    receipt = {"options": a.options, "oracle": a.oracle, "oracle_r4": a.oracle_r4, "strict_numerics": is_strict(), "sets": []}
    tot = {"columns": 0, "column_calls": 0, "strict_mismatch_words": 0, "fused_mismatch_words": 0,
           "fused_mismatch_values_above_binary32_subnormal": 0, "by_category": {}}
    runs = []
    for s in load_sets(a.captures, a.synthetic, a.mesh_history):
        runs.append((s, s["dt"]))
        for extra in [float(v) for v in a.dts.split(",") if v.strip()]:
            if extra != s["dt"]:
                runs.append((s, extra))
    seen = set()
    for s, dt in runs:
        x = s["x"]
        n = x["u"].shape[0]
        if s["mesh"].get("mesh_order_verified"):
            s["labels"] = np.array([f"{a}" for a in s["labels"]])
            lc = s["mesh"]["lat_class"]
        else:
            lc = np.array([""] * n)
        ref = ref_lib(x, dt)
        gpu = sm.run_columns(x, dt=dt, strict=True, options=a.options)
        rec = compare(ref, gpu)
        cats = {str(c): int((s["labels"] == c).sum()) for c in np.unique(s["labels"])}
        bad = sum(v["mismatches"] for v in rec.values())
        # columns with any mismatching word, by category
        badcols = np.zeros(n, bool)
        for k in ref:
            e = ref[k]; g = gpu[k]
            m = (np.ascontiguousarray(e).view(np.uint64) != np.ascontiguousarray(g).view(np.uint64)) if e.dtype == np.float64 else (e != g)
            badcols |= m.reshape(n, -1).any(axis=1)
        entry = {"set": s["name"], "columns": n, "levels": x["u"].shape[1], "tracers": x["q"].shape[2], "dt": dt,
                 "categories": cats, "strict": {k: {kk: v[kk] for kk in ("pass", "mismatches", "max_ulp", "max_absolute_error")} for k, v in rec.items()},
                 "strict_mismatch_words": bad, "strict_mismatch_columns": int(badcols.sum()),
                 "strict_mismatch_columns_by_category": {str(c): int((badcols & (s["labels"] == c)).sum()) for c in np.unique(s["labels"])},
                 "hpbl_m": [float(ref["hpbl"].min()), float(np.median(ref["hpbl"])), float(ref["hpbl"].max())],
                 "kpbl_range": [int(ref["kpbl"].min()), int(ref["kpbl"].max())],
                 "mesh_order_verified": bool(s["mesh"].get("mesh_order_verified", False)),
                 "latitude_classes": {str(c): int((lc == c).sum()) for c in np.unique(lc) if c},
                 "strict_mismatch_columns_by_latitude_class": {str(c): int((badcols & (lc == c)).sum()) for c in np.unique(lc) if c}}
        if s["name"] not in seen:
            tot["columns"] += n; seen.add(s["name"])
            for c in list(np.unique(s["labels"])) + [c for c in np.unique(lc) if c]:
                m = (s["labels"] == c) | (lc == c)
                tot["by_category"][str(c)] = tot["by_category"].get(str(c), 0) + int(m.sum())
        tot["column_calls"] += n; tot["strict_mismatch_words"] += bad
        if hasattr(ref_lib.library, "satmedmf_last_tkeh") and a.options == "gfs_v17":
            # The interface TKE the scheme hands SAMF (production tkeh) against the card's helper.
            import ctypes
            km = x["u"].shape[1]
            tkeh = np.zeros((n, km), order="F")
            ref_lib.library.satmedmf_last_tkeh(ctypes.c_int(n), ctypes.c_int(km), ctypes.c_void_p(tkeh.ctypes.data))
            from woof.core.gfs_mp_post import interface_tke
            got = interface_tke(np.ascontiguousarray(x["q"][:, :, -1].T)).get().T
            d = int((np.ascontiguousarray(tkeh).view(np.uint64) != np.ascontiguousarray(got).view(np.uint64)).sum())
            entry["interface_tke_words_differing"] = d
            tot["interface_tke_words_differing"] = tot.get("interface_tke_words_differing", 0) + d
        if s["raw"] is not None:
            nt = x["q"].shape[2]
            fd, st = fused(s["raw"], nt, dt, s["dxdy"], a.options, single=False)
            want = oracle_as_fused(ref, x, dt)
            mism = {k: words_equal(fd[k], want[k]) for k in want}
            entry["fused_binary64_vs_reference_words_differing"] = mism
            # The same, counting +0 and -0 as one value, with the largest difference left.
            entry["fused_binary64_vs_reference_values_differing"] = {
                k: {"values": int((np.asarray(fd[k]) != np.asarray(want[k])).sum()),
                    "max_abs": float(np.max(np.abs(np.asarray(fd[k], np.float64) - np.asarray(want[k], np.float64))))}
                for k in want}
            entry["fused_status"] = st
            tot["fused_mismatch_words"] += sum(mism.values())
            # The fused kernel's module flushes binary32 subnormals (CuPy's -ftz): rates under
            # 1.18e-38 come out zero there.  Anything larger is a real difference.
            tot["fused_mismatch_values_above_binary32_subnormal"] += sum(
                int((np.abs(np.asarray(fd[k], np.float64) - np.asarray(want[k], np.float64)) >= np.finfo(np.float32).tiny).sum())
                for k in want)
            if not is_strict():
                ff, st32 = fused(s["raw"], nt, dt, s["dxdy"], a.options, single=True)
                entry["fast_binary32_vs_binary64"] = err_stats(ff, fd)
                entry["fast_status"] = st32
                if r4_lib is not None:
                    r4 = r4_lib(x, dt)
                    entry["gfs_own_32bit_build_vs_64bit"] = err_stats(oracle_as_fused(r4, x, dt), want)
        receipt["sets"].append(entry)
        print(json.dumps({"set": s["name"], "dt": dt, "columns": n, "strict_mismatch_words": bad,
                          "latitude_classes": entry["latitude_classes"]}), flush=True)
    receipt["total"] = tot
    Path(a.out).write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps(tot))
    return 0 if tot["strict_mismatch_words"] == 0 and tot["fused_mismatch_values_above_binary32_subnormal"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
