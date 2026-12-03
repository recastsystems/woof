# SPDX-License-Identifier: Apache-2.0
"""Proof of the GFS v17 radiation twin on real 60 km columns (binary64).

usage: python prove.py COLS.bin DATA_DIR OUT.json [--ncol N] [--chunk C] [--only tl|dot|all] [--h H]

(a) tangent-linear against centred finite differences of the strict forward, every input field against
    every output field, ratio <FD, TL>/<TL, TL> over all columns, and per column with the on-switch
    columns (McICA mask, cloudy flag or a kink inside [x-h, x+h]) named and reported apart;
(b) dot test <TL dx, w> against <dx, AD w>, all inputs at once, random w on every output;
(c') replay: the twin's values against the strict forward, words differing;
(e) cost: time and pool memory of forward, TL and AD.
"""
import argparse
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "gfs_radiation_reference"))
import refio  # noqa: E402

import cupy as cp  # noqa: E402
from woof.core import gfs_radiation as gr  # noqa: E402
from woof.ad.gfs_v17.radiation import twin as tw  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("cols")
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--ncol", type=int, default=0)
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--only", default="all", help="all, tl, dot, dcyc or validity")
ap.add_argument("--h", type=float, default=1e-6)
ap.add_argument("--dot-outs", default="", help="comma list: seed only these outputs in the dot test")
ap.add_argument("--dot-inputs", default="", help="comma list: perturb only these inputs in the dot test")
ap.add_argument("--dot-w", default="random", help="random, or tl: w = TL dx, the test ||L dx||^2 = <dx, L^T L dx>")
a = ap.parse_args()

d = refio.read_input(a.cols)
hdr = d["hdr"]
idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
L = d["nlev"]
nc = d["ncol"] if not a.ncol else min(a.ncol, d["ncol"])
sel = np.arange(nc) if nc == d["ncol"] else np.linspace(0, d["ncol"] - 1, nc).astype(int)   # every class
T = lambda x: np.ascontiguousarray(x[sel].T)
cols = dict(prsl=T(d["p_lay"]), tgrs=T(d["t_lay"]), prsi=T(d["p_lev"]), q=T(d["q"]), o3=T(d["o3"]), qc=T(d["qc"]),
            qi=T(d["qi"]), qr=T(d["qr"]), qs=T(d["qs"]), effc=T(d["effc"]), effi=T(d["effi"]), effs=T(d["effs"]),
            cnvw=T(d["cnvw"]), tsfc=d["tsfc"][sel], semis=d["semis"][sel], lat=d["lat"][sel], lon=d["lon"][sel],
            alb_nir_dir=d["alb_nir_dir"][sel], alb_nir_dif=d["alb_nir_dif"][sel], alb_vis_dir=d["alb_vis_dir"][sel],
            alb_vis_dif=d["alb_vis_dif"][sel])
cells = d["cells"][sel]
cols = {k: cp.asarray(v) for k, v in cols.items()}
rep = {"ncol": int(nc), "nlay": int(L), "card": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
       "pins": tw.check_pins()}
rng = np.random.default_rng(20261201)

fwd = gr.GfsRadiation(nlay=L, precision="double", data_dir=a.data)
ts = fwd.time_scalars(idate4, jdate8, float(d["sec"]), float(d["dt"]))
OUT = ("htrlw", "htrsw", "flwu", "flwd", "fswu", "fswd", "flwuc", "flwdc", "fswuc", "fswdc", "sfcdlw", "sfculw",
       "sfcdsw", "sfcnsw", "sfcdswc", "nirbm", "nirdf", "visbm", "visdf", "topflw_up", "topfsw_up", "topfsw_dn")


def F(c):
    return fwd.run(c, ts, cells, d["nmesh"])


cp.cuda.Device().synchronize()
t0 = time.time(); base = F(cols); cp.cuda.Device().synchronize(); t_fwd = time.time() - t0
t0 = time.time(); base = F(cols); cp.cuda.Device().synchronize(); t_fwd = time.time() - t0


def direction(k, x):
    """A real analysis-increment-like direction: 1 K for temperatures, relative 10 % elsewhere."""
    r = cp.asarray(rng.standard_normal(x.shape))
    if k in ("tgrs", "tsfc"):
        return r
    return r * 0.1 * cp.abs(x)


tl = tw.GfsRadiationTwin(nlay=L, data_dir=a.data, mode="tl")
# replay: the twin's values are the forward's
v0, _ = tw.tangent_linear(tl, cols, {}, ts, cells, d["nmesh"])
rep["replay_words_differing"] = {k: int(cp.count_nonzero(v0[k] != base[k]).get()) for k in OUT}
cp.cuda.Device().synchronize()
t0 = time.time(); tw.tangent_linear(tl, cols, {}, ts, cells, d["nmesh"]); cp.cuda.Device().synchronize()
t_tl = time.time() - t0
rep["cost"] = {"forward_s": t_fwd, "tl_s": t_tl}

sw_mask_words = lambda r: (r["mask_lw"], r["mask_sw"], r["cloudy_lw"])


def col_inner(x, y):
    x = x.reshape(-1, nc) if x.ndim == 2 else x.reshape(1, nc)
    y = y.reshape(-1, nc) if y.ndim == 2 else y.reshape(1, nc)
    return (x * y).sum(axis=0)


if a.only in ("all", "tl"):
    SIZES = (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)
    table = {}
    worst = (0.0, None)
    switch_cols_all = set()
    for k in tw.INPUT_COLS:
        dx = {k: direction(k, cols[k])}
        _, tan = tw.tangent_linear(tl, cols, dx, ts, cells, d["nmesh"])
        runs = {}
        for h in SIZES:
            for hh in (h, h / 2):
                cpl = dict(cols); cpl[k] = cols[k] + hh * dx[k]
                cmi = dict(cols); cmi[k] = cols[k] - hh * dx[k]
                runs[hh] = (F(cpl), F(cmi))
        sw_at = {}
        for h in SIZES:
            rp, rm = runs[h]
            sw = cp.zeros(nc, bool)        # a sampled McICA mask or the cloudy flag differs between x+h and x-h
            for wp, wm in zip(sw_mask_words(rp), sw_mask_words(rm)):
                sw |= (wp != wm) if wp.size == nc else (wp.reshape(-1, nc) != wm.reshape(-1, nc)).any(axis=0)                     if wp.size % nc == 0 and wp.ndim == 2 else (wp.reshape(nc, -1) != wm.reshape(nc, -1)).any(axis=1)
            sw_at[h] = sw
        rows = {}
        for o in OUT:
            t_ = tan[o]
            ci_t = col_inner(t_, t_)
            tt = float(ci_t.sum().get())
            if tt == 0.0:
                rp, rm = runs[1e-5]
                fd = (rp[o] - rm[o]) / 2e-5
                rows[o] = {"tl_norm": 0.0, "fd_norm_at_1e-5": float(cp.sqrt((fd * fd).sum()).get())}
                continue
            best = None
            curve = {}
            for h in SIZES:
                rp, rm = runs[h]
                rp2, rm2 = runs[h / 2]
                fd = (rp[o] - rm[o]) / (2 * h)
                fd2 = (rp2[o] - rm2[o]) / h
                ci_f = col_inner(fd, t_)
                ci_f2 = col_inner(fd2, t_)
                # a kink or jump inside [x-h, x+h] (clamp, table bin, limiter): the centred differences at h and
                # h/2 disagree at first order (a smooth column differs at O(h^2))
                kink = cp.abs(ci_f - ci_f2) > 1e-3 * cp.abs(ci_f2) + 1e-300
                on = sw_at[h] | kink
                off = (ci_t > 0) & ~on
                tt_off = float(ci_t[off].sum().get())
                r_off = float(ci_f[off].sum().get()) / tt_off if tt_off > 0 else None
                r_all = float(ci_f.sum().get()) / tt
                curve[h] = {"ratio_off_switch": r_off, "ratio_all": r_all, "on_switch": int(on.sum().get()),
                            "on_mask": int(sw_at[h].sum().get())}
                if r_off is not None and (best is None or abs(r_off - 1) < abs(best[1] - 1)):
                    best = (h, r_off, on)
            if best is None:
                rows[o] = {"curve": curve, "best": None}
                continue
            h, r, on = best
            rows[o] = {"best_h": h, "ratio_off_switch": r, "on_switch_columns": int(on.sum().get()), "curve": curve}
            switch_cols_all |= set(cp.where(on)[0].get().tolist())
            if abs(r - 1) > worst[0]:
                worst = (abs(r - 1), f"{k}->{o} at h={h}")
        table[k] = rows
        print(k, {o: (r.get("best_h"), round(r.get("ratio_off_switch") or 0, 12), r.get("on_switch_columns"))
                  for o, r in rows.items() if "best_h" in r}, flush=True)
    rep["tl_vs_fd"] = {"sizes": SIZES, "direction": "1 K (tgrs, tsfc) or 10 % of the field, N(0,1) per element",
                       "table": table, "worst_off_switch": {"abs_ratio_minus_1": worst[0], "pair": worst[1]},
                       "on_switch_share": len(switch_cols_all) / nc}

if a.only in ("all", "dot"):
    ad = tw.GfsRadiationTwin(nlay=L, data_dir=a.data, mode="ad")
    dx = {k: direction(k, cols[k]) * (1.0 if not a.dot_inputs or k in a.dot_inputs.split(",") else 0.0)
          for k in tw.INPUT_COLS}
    _, tan = tw.tangent_linear(tl, cols, dx, ts, cells, d["nmesh"])
    w = {o: cp.asarray(rng.standard_normal(base[o].shape)) * (1.0 if not a.dot_outs or o in a.dot_outs.split(",")
                                                               else 0.0) for o in OUT}
    rep["dot_outs"] = a.dot_outs or "all"
    if a.dot_w == "tl":
        w = {o: tan[o] * (1.0 if not a.dot_outs or o in a.dot_outs.split(",") else 0.0) for o in OUT}
    rep["dot_w"] = a.dot_w
    lhs = sum(float((tan[o] * w[o]).sum().get()) for o in OUT)
    grads = {k: cp.zeros_like(cols[k]) for k in tw.INPUT_COLS}
    cp.get_default_memory_pool().free_all_blocks()
    t0 = time.time()
    peak = 0
    maxcnt = {}
    for c0 in range(0, nc, a.chunk):
        s = slice(c0, min(nc, c0 + a.chunk))
        cc = {k: (v[:, s] if v.ndim == 2 else v[s]) for k, v in cols.items()}
        ww = {o: (w[o][:, s] if w[o].ndim == 2 else w[o][s]) for o in OUT}
        cs = cells[s]
        _, g = tw.adjoint(ad, {k: cp.ascontiguousarray(v) for k, v in cc.items()}, ts, cs, d["nmesh"],
                          {o: cp.ascontiguousarray(v) for o, v in ww.items()})
        for name, _, _, _, mx in ad._launches:
            maxcnt[name] = max(maxcnt.get(name, 0), mx)
        peak = max(peak, cp.get_default_memory_pool().total_bytes())
        for k in tw.INPUT_COLS:
            if grads[k].ndim == 2:
                grads[k][:, s] = g[k]
            else:
                grads[k][s] = g[k]
        ad._reset_ad()
        cp.get_default_memory_pool().free_all_blocks()
    cp.cuda.Device().synchronize()
    t_ad = time.time() - t0
    rhs = sum(float((dx[k] * grads[k]).sum().get()) for k in tw.INPUT_COLS)
    abs_terms = sum(float(cp.abs(tan[o] * w[o]).sum().get()) for o in OUT)
    per = {}
    for k in tw.INPUT_COLS:
        _, tk = tw.tangent_linear(tl, cols, {k: dx[k]}, ts, cells, d["nmesh"])
        l_k = sum(float((tk[o] * w[o]).sum().get()) for o in OUT)
        r_k = float((dx[k] * grads[k]).sum().get())
        per[k] = {"tl_dot_w": l_k, "dx_dot_adw": r_k, "rel": abs(l_k - r_k) / max(abs(l_k), 1e-300)}
    rep["dot_test"] = {"tl_dot_w": lhs, "dx_dot_adw": rhs, "rel": abs(lhs - rhs) / max(abs(lhs), 1e-300),
                       "rel_to_sum_abs_terms": abs(lhs - rhs) / max(abs_terms, 1e-300),
                       "per_input_dx_dot_adw": per}
    rep["cost"].update({"ad_s": t_ad, "ad_chunk": a.chunk, "ad_pool_peak_bytes_per_chunk": peak,
                        "tape_nodes_max_per_thread": maxcnt})
    print("dot", rep["dot_test"]["rel"], lhs, rhs, flush=True)

if a.only in ("all", "dcyc"):
    # dcyc2t3, every step between radiation calls, at the call's own fluxes; 1.5 steps after the call
    lsm = np.rint(d["lsmask"][sel]).astype(int)
    b = base
    inp = dict(coszen=b["coszen"], lon=cols["lon"], lat=cols["lat"], tf=b["t_lay"][0] + 0.5, tsflw=b["tsfa"],
               sfcdlw=b["sfcdlw"], tsfc_lnd=cols["tsfc"], tsfc_ice=cols["tsfc"], tsfc_wat=cols["tsfc"],
               emis_lnd=cols["semis"], emis_ice=cols["semis"], emis_wat=cols["semis"],
               surf=np.where(lsm == 1, 1, np.where(lsm == 2, 2, 4)), sfcnsw=b["sfcnsw"], sfcdsw=b["sfcdsw"],
               sfcdswc=b["sfcdswc"], nirbmu=b["nirbm"] * cols["alb_nir_dir"], nirdfu=b["nirdf"] * cols["alb_nir_dif"],
               visbmu=b["visbm"] * cols["alb_vis_dir"], visdfu=b["visdf"] * cols["alb_vis_dif"], nirbmd=b["nirbm"],
               nirdfd=b["nirdf"], visbmd=b["visbm"], visdfd=b["visdf"], swh=b["htrsw"], hlw=b["htrlw"])
    scal = (float(ts["solhr"]) + 1.5 * float(d["dt"]) / 3600.0, ts["slag"], ts["sdec"], ts["cdec"], float(d["dt"]))
    base_d = fwd.dcyc2t3(inp, *scal)
    tld = tw.GfsRadiationTwin(nlay=L, data_dir=a.data, mode="tl")
    v0, _ = tw.dcyc2t3_tl(tld, inp, {}, *scal)
    rep["dcyc2t3_replay_words_differing"] = {k: int(cp.count_nonzero(v0[k] != base_d[k]).get()) for k in base_d}
    DOUT = [k for k in base_d if k not in ("xcosz",)]
    dx = {k: direction("tsfc" if k in ("tf", "tsflw", "tsfc_lnd", "tsfc_ice", "tsfc_wat") else k, cp.asarray(inp[k]))
          for k in tw.DCYC_ACTIVE}
    rows = {}
    for k in tw.DCYC_ACTIVE:
        _, tk = tw.dcyc2t3_tl(tld, inp, {k: dx[k]}, *scal)
        best = {}
        for o in DOUT:
            tt = float((tk[o] * tk[o]).sum().get())
            if tt == 0.0:
                continue
            r_best = None
            for h in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
                ip = dict(inp); ip[k] = cp.asarray(inp[k]) + h * dx[k]
                im = dict(inp); im[k] = cp.asarray(inp[k]) - h * dx[k]
                fd = (fwd.dcyc2t3(ip, *scal)[o] - fwd.dcyc2t3(im, *scal)[o]) / (2 * h)
                r = float((fd * tk[o]).sum().get()) / tt
                if r_best is None or abs(r - 1) < abs(r_best[1] - 1):
                    r_best = (h, r)
            best[o] = r_best
        rows[k] = best
    worst = max(((abs(r - 1), f"{k}->{o} h={h}") for k, bb in rows.items() for o, (h, r) in bb.items()), default=(0, None))
    ad_d = tw.GfsRadiationTwin(nlay=L, data_dir=a.data, mode="ad")
    w = {o: cp.asarray(rng.standard_normal(base_d[o].shape)) for o in DOUT}
    _, tk = tw.dcyc2t3_tl(tld, inp, dx, *scal)
    lhs = sum(float((tk[o] * w[o]).sum().get()) for o in DOUT)
    _, g = tw.dcyc2t3_ad(ad_d, inp, w, *scal)
    rhs = sum(float((dx[k] * g[k]).sum().get()) for k in tw.DCYC_ACTIVE)
    rep["dcyc2t3"] = {"tl_vs_fd": rows, "worst": worst, "dot": {"lhs": lhs, "rhs": rhs, "rel": abs(lhs - rhs) / abs(lhs)}}
    print("dcyc", worst, rep["dcyc2t3"]["dot"], rep["dcyc2t3_replay_words_differing"], flush=True)

if a.only in ("all", "validity"):
    # tangent-linear validity over one radiation call for analysis-increment-sized perturbations:
    # 1 K in temperature (air and skin), 1 g/kg in vapour (at most 30 % of the local value), and both together
    vt = {}
    rT = cp.asarray(rng.standard_normal(cols["tgrs"].shape))
    rq = cp.asarray(rng.standard_normal(cols["q"].shape)) * cp.minimum(1e-3, 0.3 * cols["q"])
    rs = cp.asarray(rng.standard_normal(cols["tsfc"].shape))
    cases = {"T 1 K": {"tgrs": rT, "tsfc": rs}, "q 1 g/kg": {"q": rq}, "T and q": {"tgrs": rT, "tsfc": rs, "q": rq}}
    for name, dx in cases.items():
        _, tan = tw.tangent_linear(tl, cols, dx, ts, cells, d["nmesh"])
        cpl = dict(cols)
        for k, v in dx.items():
            cpl[k] = cols[k] + v
        rp = F(cpl)
        row = {}
        for o in OUT:
            nl = (rp[o] - base[o]).ravel()
            t_ = tan[o].ravel()
            nn = float(cp.sqrt((nl * nl).sum()).get())
            if nn == 0.0:
                continue
            tn = float(cp.sqrt((t_ * t_).sum()).get())
            corr = float(((nl - nl.mean()) * (t_ - t_.mean())).sum().get()) / max(
                float(cp.sqrt(((nl - nl.mean()) ** 2).sum() * ((t_ - t_.mean()) ** 2).sum()).get()), 1e-300)
            row[o] = {"corr": corr, "amplitude_ratio_tl_over_nl": tn / nn}
        vt[name] = row
        print("validity", name, {o: (round(v["corr"], 5), round(v["amplitude_ratio_tl_over_nl"], 4)) for o, v in row.items()},
              flush=True)
    rep["validity_one_call"] = vt

json.dump(rep, open(a.out, "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in rep.items() if k not in ("tl_vs_fd",)}, default=float)[:3000])
if "tl_vs_fd" in rep:
    print(json.dumps({"worst": rep["tl_vs_fd"]["worst_off_switch"], "share": rep["tl_vs_fd"]["on_switch_share"]}))
