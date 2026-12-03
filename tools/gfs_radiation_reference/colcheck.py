"""Column reference test: the GPU radiation group against the ccpp-physics Fortran on the same columns.

usage: python colcheck.py cols.bin ref.bin data_dir [double|single ...]
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, ".")
import refio  # noqa: E402
import gfs_radiation as gr  # noqa: E402

cols_path, ref_path, data_dir = sys.argv[1:4]
precs = sys.argv[4:] or ["double", "single"]
d = refio.read_input(cols_path)
r = refio.read_ref(ref_path)
hdr = d["hdr"]
idate4 = (int(hdr[11]), int(hdr[9]), int(hdr[10]), int(hdr[8]))
jdate8 = (int(hdr[2]), int(hdr[3]), int(hdr[4]), 0, int(hdr[5]), int(hdr[6]), 0, 0)
sec, dt = float(d["sec"]), float(d["dt"])
L = d["nlev"]
T = lambda a: np.ascontiguousarray(a.T)
cols = dict(prsl=T(d["p_lay"]), tgrs=T(d["t_lay"]), prsi=T(d["p_lev"]), q=T(d["q"]), o3=T(d["o3"]), qc=T(d["qc"]),
            qi=T(d["qi"]), qr=T(d["qr"]), qs=T(d["qs"]), effc=T(d["effc"]), effi=T(d["effi"]), effs=T(d["effs"]),
            cnvw=T(d["cnvw"]), tsfc=d["tsfc"], semis=d["semis"], lat=d["lat"], lon=d["lon"],
            alb_nir_dir=d["alb_nir_dir"], alb_nir_dif=d["alb_nir_dif"], alb_vis_dir=d["alb_vis_dir"],
            alb_vis_dif=d["alb_vis_dif"])
report = {"ncol": d["ncol"], "nlev": L}
for prec in precs:
    t0 = time.time()
    rad = gr.GfsRadiation(nlay=L, precision=prec, data_dir=data_dir)
    t1 = time.time()
    ts = rad.time_scalars(idate4, jdate8, sec, dt)
    scal = {k: (ts[k], r[k2]) for k, k2 in (("solcon", "solcon"), ("sdec", "sdec"), ("cdec", "cdec"), ("slag", "slag"),
                                             ("solhr", "solhr"))}
    report.setdefault("scalars", {k: {"gpu_host": a, "fortran": b, "diff": a - b} for k, (a, b) in scal.items()})
    report["ipsd0"] = {"python": ts["ipsd0"], "fortran": r["ipsd0"]}
    out = rad.run(cols, ts, d["cells"], d["nmesh"])
    t2 = time.time()
    g = {k: (v.get() if hasattr(v, "get") else np.asarray(v)) for k, v in out.items()}

    def cmp(name, gpu, ref, scale=None):
        gpu = np.asarray(gpu, dtype=np.float64)
        ref = np.asarray(ref, dtype=np.float64)
        dif = np.abs(gpu - ref)
        den = np.maximum(np.abs(ref), 1e-300)
        rel = dif / den
        m = int(np.argmax(dif))
        return {"max_abs": float(dif.max()), "max_rel_where_ref_gt_1e-6": float(np.max(np.where(np.abs(ref) > 1e-6, rel, 0))),
                "rms": float(np.sqrt(np.mean(dif ** 2))), "n_exact": int(np.sum(dif == 0)), "n": int(dif.size),
                "worst": {"gpu": float(gpu.flat[m]), "ref": float(ref.flat[m]), "index": m}}
    res = {}
    lev = lambda k: g[k].T
    for k in ("flwu", "flwd", "flwuc", "flwdc", "fswu", "fswd", "fswuc", "fswdc", "t_lev"):
        res[k] = cmp(k, lev(k), r[k])
    for k in ("t_lay", "vmr_h2o", "vmr_o3", "vmr_co2", "relhum", "qs_lay"):
        res[k] = cmp(k, lev(k), r[k])
    res["deltaZc"] = cmp("dzc", g["dzc"].T, r["deltaZc"])
    for k, k2 in (("cf", "cld_frac"), ("lwp", "cld_lwp"), ("iwp", "cld_iwp"), ("rwp", "cld_rwp"), ("swp", "cld_swp"),
                  ("reliq", "cld_reliq"), ("reice", "cld_reice"), ("resnow", "cld_resnow"), ("alpha", "overlap")):
        res[k2] = cmp(k, g[k].T, r[k2])
    res["htrlw_K_per_day"] = cmp("htrlw", g["htrlw"].T * 86400, r["htrlw"] * 86400)
    res["htrsw_K_per_day"] = cmp("htrsw", g["htrsw"].T * 86400, r["htrsw"] * 86400)
    for k in ("coszen", "coszdg", "de_lgth", "tsfg", "tsfa", "cldfra2d", "icsdsw", "icsdlw", "nirbm", "nirdf",
              "visbm", "visdf", "uvbfc", "uvbf0"):
        res[k] = cmp(k, g[k], r[k])
    # dcyc2t3, three steps after the radiation step, fed the reference's own radiation outputs
    lsm = np.rint(d["lsmask"]).astype(int)
    surf = np.where(lsm == 1, 1, np.where(lsm == 2, 2, 4))
    dc_in = dict(coszen=r["coszen"], lon=d["lon"], lat=d["lat"], tf=r["t_lay"][:, 0] + 0.5, tsflw=r["tsfa"],
                 sfcdlw=r["flwd"][:, 0], tsfc_lnd=d["tsfc"], tsfc_ice=d["tsfc"], tsfc_wat=d["tsfc"],
                 emis_lnd=d["semis"], emis_ice=d["semis"], emis_wat=d["semis"], surf=surf,
                 sfcnsw=r["fswd"][:, 0] - r["fswu"][:, 0], sfcdsw=r["fswd"][:, 0], sfcdswc=r["fswdc"][:, 0],
                 nirbmu=r["nirbm"] * d["alb_nir_dir"], nirdfu=r["nirdf"] * d["alb_nir_dif"],
                 visbmu=r["visbm"] * d["alb_vis_dir"], visdfu=r["visdf"] * d["alb_vis_dif"],
                 nirbmd=r["nirbm"], nirdfd=r["nirdf"], visbmd=r["visbm"], visdfd=r["visdf"],
                 swh=np.ascontiguousarray(r["htrsw"].T), hlw=np.ascontiguousarray(r["htrlw"].T))
    dco = rad.dcyc2t3(dc_in, r["solhr2"], r["slag"], r["sdec"], r["cdec"], dt)
    dco = {k: v.get() for k, v in dco.items()}
    for k in ("xmu", "xcosz", "adjsfcdlw", "adjsfcdsw", "adjsfcnsw", "adjnirbmd", "adjvisdfd"):
        res["dcyc2t3_" + k] = cmp(k, dco[k], r[k])
    res["dcyc2t3_ten_t_K_per_day"] = cmp("ten_t", dco["ten_t"].T * 86400, r["ten_t"] * 86400)
    report[prec] = {"build_s": round(t1 - t0, 2), "run_s": round(t2 - t1, 3), "fields": res}
print(json.dumps(report, indent=1))
