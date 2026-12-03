#!/usr/bin/env python3
"""Run the generated SAMF CUDA kernels on columns written by extract_cols.py and compare with the Fortran reference.

  gpu_run.py --cols DIR --ref REFDIR --mode deep|shal --numerics strict|fast [--kernels DIR] [--out DIR]

WOOF-ArWen contribution, Apache-2.0.
"""
import argparse
import json
import math
import os
import sys
import time
import numpy as np
import cupy as cp

ap = argparse.ArgumentParser()
ap.add_argument("--cols", required=True)
ap.add_argument("--ref", required=True)
ap.add_argument("--mode", required=True)
ap.add_argument("--numerics", default="strict")
ap.add_argument("--kernels", default=os.path.dirname(os.path.abspath(__file__)))
ap.add_argument("--include", default="")
ap.add_argument("--out", default="")
ap.add_argument("--nt", type=int, default=0)
ap.add_argument("--json", default="")
ap.add_argument("--repeat", type=int, default=0)
ap.add_argument("--tag", default="")
a = ap.parse_args()

# ---- physical constants (ccpp-physics physcons.F90) and GFS v17 settings (GFS_typedefs defaults)
con = dict(g=9.80665e+0, rd=2.8705e+2, rv=4.6150e+2, cp=1.0046e+3, cvap=1.8460e+3, cliq=4.1855e+3,
           csol=2.1060e+3, hvap=2.5000e+6, hfus=3.3358e+5, psat=6.1078e+2, t0c=2.7315e+2, ttp=2.7316e+2)
con["fvirt"] = con["rv"] / con["rd"] - 1.0
con["eps"] = con["rd"] / con["rv"]
con["epsm1"] = con["rd"] / con["rv"] - 1.0


def fpvs_table():
    """funcphys gpvs/fpvsx, operation for operation (C libm pow/exp through math)."""
    ttp, psat, cvap, cliq, csol, hvap, hfus, rv = (con[k] for k in ("ttp", "psat", "cvap", "cliq", "csol", "hvap", "hfus", "rv"))
    tliq = ttp
    tice = ttp - 20.0
    dldtl = cvap - cliq
    heatl = hvap
    xponal = -(dldtl / rv)
    xponbl = -(dldtl / rv) + heatl / (rv * ttp)
    dldti = cvap - csol
    heati = hvap + hfus
    xponai = -(dldti / rv)
    xponbi = -(dldti / rv) + heati / (rv * ttp)
    xmin, xmax, n = 180.0, 330.0, 7501
    xinc = (xmax - xmin) / float(n - 1)
    c2 = 1.0 / xinc
    c1 = 1.0 - xmin * c2
    tb = np.empty(n + 2)
    tb[0], tb[1] = c1, c2
    for jx in range(1, n + 1):
        t = xmin + float(jx - 1) * xinc
        tr = ttp / t
        if t >= tliq:
            v = psat * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
        elif t < tice:
            v = psat * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
        else:
            w = (t - tice) / (tliq - tice)
            pvl = psat * math.pow(tr, xponal) * math.exp(xponbl * (1.0 - tr))
            pvi = psat * math.pow(tr, xponai) * math.exp(xponbi * (1.0 - tr))
            v = w * pvl + (1.0 - w) * pvi
        tb[jx + 1] = v
    return tb


sc = open(os.path.join(a.cols, "scalars.txt")).read().split()
im, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(x) for x in sc[:9])
delt = float(sc[9])
do_ca = int(sc[10])


def rd(name, n, dt=np.float64):
    x = np.fromfile(os.path.join(a.cols, name + ".bin"), dtype=dt)
    assert x.size == n, (name, x.size, n)
    return cp.asarray(x)


ncol = im
inp = {
    "t1": rd("t1", ncol * km), "q1": rd("q1", ncol * km), "u1": rd("u1", ncol * km), "v1": rd("v1", ncol * km),
    "prslp": rd("prslp", ncol * km), "delp": rd("delp", ncol * km), "phil": rd("phil", ncol * km),
    "dot": rd("dot", ncol * km), "psp": rd("psp", ncol), "garea": rd("garea", ncol), "hpbl": rd("hpbl", ncol),
    "tkeh": rd("tkeh", ncol * (km + 1)), "qtr": rd("qtr", ncol * km * nn), "q": rd("q", ncol * km),
    "prevsq": rd("prevsq", ncol * km), "tmf": rd("tmf", ncol * km * ntrac), "qmicro": rd("qmicro", ncol * km),
    "sigmain": rd("sigmain", ncol * km), "sigmaout": rd("sigmaout", ncol * km), "cnvw": rd("cnvw", ncol * km),
    "cnvc": rd("cnvc", ncol * km), "ca_deep": rd("ca_deep", ncol), "islimsk": rd("islimsk", ncol, np.int32),
    "kcnv": rd("kcnv", ncol, np.int32),
}
z2 = lambda: cp.zeros(ncol * km)
outs = {"ten_t": z2(), "ten_u": z2(), "ten_v": z2(), "ten_q": cp.zeros(ncol * km * ntrac), "dqtr": cp.zeros(ncol * km * nn),
        "cldwrk": cp.zeros(ncol), "rn": cp.zeros(ncol), "kbot": cp.zeros(ncol, cp.int32), "ktop": cp.zeros(ncol, cp.int32),
        "ud_mf": z2(), "dd_mf": z2(), "dt_mf": z2(), "rainevap": cp.zeros(ncol), "omegain": z2(), "omegaout": z2(),
        "qlcn": z2(), "qicn": z2(), "w_upi": z2(), "cf_upi": z2(), "cnv_mfd": z2(), "cnv_dqldt": z2(), "clcn": z2(),
        "cnv_fice": z2(), "cnv_ndrop": z2(), "cnv_nice": z2(), "maxmf": cp.zeros(ncol), "fscav": cp.zeros(1)}
arrays = dict(inp)
arrays.update(outs)
extents = {"tkeh": [None, km + 1], "qtr": [None, km, nn], "dqtr": [None, km, nn], "tmf": [None, km, ntrac],
           "ten_q": [None, km, ntrac]}
deep = a.mode == "deep"
scal = dict(im=1, km=km, nn=nn, first_time_step=bool(first), restart=bool(restart), itc=0, ntc=0,
            cliq=con["cliq"], cp=con["cp"], cvap=con["cvap"], eps=con["eps"], epsm1=con["epsm1"], fv=con["fvirt"],
            grav=con["g"], hvap=con["hvap"], rd=con["rd"], rv=con["rv"], t0c=con["t0c"], delt=delt, ntk=ntk, ntr=ntr,
            hwrf_samfdeep=False, hwrf_samfshal=False, progsigma=bool(progsig), progomega=False, ncloud=2, mp_phys=88,
            mp_phys_mg=10, clam=0.1 if deep else 0.3, c0s=0.002, c1=0.002 if deep else 5.0e-4, betal=0.05, betas=0.05,
            evef=0.09, pgcon=0.55, asolfac=0.958, cscale=1.0, do_ca=bool(do_ca), ca_closure=False, ca_entr=False,
            ca_trigger=bool(do_ca), nthresh=18.0, betadcu=2.0, betamcu=1.0, betascu=8.0, lbb1=4.0, lbb2=0.8, lbb3=1.0,
            do_mynnedmf=False, sigmab_coldstart=False, cat_adj_deep=1.0, cat_adj_shal=1.0, dt_decay=3600.0)

side = json.load(open(os.path.join(a.kernels, f"samf_{a.mode}{a.tag}.json")))
inc = a.include
strict = a.numerics == "strict"
fp32 = side["wp"] == "f"
macros = []
if strict:
    macros += ['#include "glibc_flt64.cuh"', "#define SAMF_EXP glibc_exp", "#define SAMF_LOG glibc_log",
               "#define SAMF_POW glibc_pow", "#define SAMF_SQRT sqrt"]
else:
    macros += ["#define SAMF_EXP exp", "#define SAMF_LOG log", "#define SAMF_POW pow", "#define SAMF_SQRT sqrt"]
macros += ["#define SAMF_EXPF expf", "#define SAMF_LOGF logf", "#define SAMF_POWF powf", "#define SAMF_SQRTF sqrtf"]
srcfile = os.path.join(a.kernels, f"samf_{a.mode}{a.tag}.cuh")
code = "\n".join(macros) + "\n" + open(srcfile).read()
opts = ("-std=c++17", "--fmad=false" if strict else "--fmad=true", "-diag-suppress=177,550,20012")
if inc:
    opts += (f"-I{inc}",)
t0 = time.time()
mod = cp.RawModule(code=code, options=opts, name_expressions=None)
kern = mod.get_function(side["kernel"])
tcomp = time.time() - t0

tb = cp.asarray(fpvs_table())
args = []
for p in side["params"]:
    n = p["name"]
    if p["array"]:
        if n not in arrays:
            raise SystemExit(f"no buffer for {n}")
        args.append(arrays[n])
    elif "extent_of" in p:
        ex = extents.get(p["extent_of"], [None, km, None])
        args.append(np.int32(ex[p["dim"] - 1]))
    else:
        if n not in scal:
            raise SystemExit(f"no scalar for {n}")
        v = scal[n]
        args.append({"int": np.int32, "double": np.float64, "float": np.float32, "bool": np.bool_}[p["ctype"]](v))
NT = a.nt or ncol


def ws_bytes():
    env = dict(im=1, km=km, nn=nn, ntr=ntr, ntc=0)
    tot = 0
    for rname, locs in side["locals"].items():
        for L in locs:
            cnt = 1
            for lo, hi in L["dims"]:
                cnt *= eval(hi.replace("/", "//"), {}, env) - eval(lo, {}, env) + 1
            b = max(cnt, 0) * NT * (8 if L["ctype"] == "double" else 4)
            tot += (b + 255) & ~255
    return tot


ws = cp.zeros(ws_bytes(), dtype=cp.uint8)
block = 64
times = []
for col0 in range(0, ncol, NT):
    kern(((NT + block - 1) // block,), (block,), tuple(args) + (tb, np.int32(ncol), np.int32(col0), np.int32(ncol),
                                                              np.int32(NT), ws))
cp.cuda.Device().synchronize()
# outputs: rerun timing on fresh copies if asked
for r in range(a.repeat):
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    for col0 in range(0, ncol, NT):
        kern(((NT + block - 1) // block,), (block,), tuple(args) + (tb, np.int32(ncol), np.int32(col0), np.int32(ncol),
                                                                  np.int32(NT), ws))
    e1.record(); e1.synchronize()
    times.append(cp.cuda.get_elapsed_time(e0, e1))

# ---- compare
names = ["ten_t", "ten_u", "ten_v", "ten_q", "dqtr", "rn", "ud_mf", "dt_mf", "cnvw", "cnvc", "sigmaout", "tkeh",
         "kbot", "ktop", "kcnv"] + (["cldwrk", "rainevap", "dd_mf"] if deep else [])
res = {"mode": a.mode, "numerics": a.numerics, "wp": side["wp"], "columns": ncol, "levels": km, "fields": {},
       "compile_s": round(tcomp, 2)}
if a.repeat:
    res["kernel_ms_median"] = float(np.median(times))
cls = np.fromfile(os.path.join(a.cols, "column_class.bin"), dtype=np.int32)
worst_all = 0.0
for n in names:
    ref = np.fromfile(os.path.join(a.ref, n + ".bin"), dtype=np.int32 if n in ("kbot", "ktop", "kcnv") else np.float64)
    got = cp.asnumpy(arrays[n])
    if ref.size != got.size:
        raise SystemExit(f"{n}: size {ref.size} vs {got.size}")
    if ref.dtype == np.int32:
        nd = int((ref != got).sum())
        res["fields"][n] = {"differing": nd}
        continue
    d = np.abs(got - ref)
    nd = int((got != ref).sum())
    scale = np.abs(ref).max() if ref.size else 0.0
    rel = float(d.max() / scale) if scale > 0 else 0.0
    # ULP distance
    gi = got.view(np.int64)
    ri = ref.view(np.int64)
    gi = np.where(gi < 0, np.int64(-0x8000000000000000) - gi, gi)
    ri = np.where(ri < 0, np.int64(-0x8000000000000000) - ri, ri)
    ulp = np.abs(gi - ri)
    ulp[(got == 0) & (ref == 0)] = 0
    res["fields"][n] = {"differing_words": nd, "max_abs": float(d.max()), "max_rel_to_field_max": rel,
                        "max_ulp": int(ulp.max()), "nonzero": int((ref != 0).sum()), "field_max": float(scale)}
    worst_all = max(worst_all, rel)
res["worst_rel_to_field_max"] = worst_all
res["convecting_columns_ref"] = int((np.fromfile(os.path.join(a.ref, "kcnv.bin"), dtype=np.int32) != 0).sum())
res["columns_by_class"] = np.bincount(cls)[1:].tolist()
# fpvs sweep check
sweep = np.fromfile(os.path.join(a.ref, "fpvs_sweep.bin"), dtype=np.float64)
fmod = cp.RawModule(code=code + r"""
extern "C" __global__ void fpvs_sweep(const double* tb, double* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = samf_fpvs(170.0 + 0.0017 * (double)i, tb); }
""", options=opts)
fs = fmod.get_function("fpvs_sweep")
o = cp.zeros(sweep.size)
fs(((sweep.size + 255) // 256,), (256,), (tb, o, np.int32(sweep.size)))
res["fpvs_sweep_differing_words"] = int((cp.asnumpy(o) != sweep).sum())
print(json.dumps(res, indent=1))
if a.json:
    json.dump(res, open(a.json, "w"), indent=1)
if a.out:
    os.makedirs(a.out, exist_ok=True)
    for n in names:
        cp.asnumpy(arrays[n]).tofile(os.path.join(a.out, n + ".bin"))
