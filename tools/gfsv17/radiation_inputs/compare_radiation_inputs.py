"""Reference test for gfs_v17 radiation inputs: the GPU kernels against the ccpp-physics Fortran on real columns.

usage: python compare_radiation_inputs.py COLS.bin REF.bin FIX_DIR MERRA2_DIR [manifest.json] [out.json]
COLS.bin is written by prep_radin.py, REF.bin by radin_driver (ccpp-physics 8b1a0085, UFS 64-bit GNU flags).
Prints, per field: max |diff|, max relative diff, max ULP distance and the share of bit-identical values for the
strict (float64) path, and max |diff| / max relative diff for the fast (float32) path.
"""
import json
import sys

import numpy as np
import cupy as cp

from woof.core.gfs_radiation_inputs import GfsRadiationInputs, solar_state, merra2_month_pair

cols_path, ref_path, fix_dir, merra_dir = sys.argv[1:5]
man = json.load(open(sys.argv[5])) if len(sys.argv) > 5 else None
out_json = sys.argv[6] if len(sys.argv) > 6 else None

# ---- columns
f = open(cols_path, "rb")
hdr = np.fromfile(f, "<i4", 16)
ncol, nlev = int(hdr[0]), int(hdr[1])
yy, mo, dd, hh, mi = (int(v) for v in hdr[2:7])
cells = np.fromfile(f, "<i4", ncol)
dt_, fhswr, sec = np.fromfile(f, "<f8", 3)
names1 = ["lat", "lon", "tsk", "t2", "lsmask", "landfrac", "lakefrac", "fice", "snodl", "snodi", "sncovr",
          "sncovr_ice", "zorl", "hprime", "tisfc", "albdvis", "albdnir", "albivis", "albinir", "semis_lnd",
          "semis_ice", "dx"]
C = {n: np.fromfile(f, "<f8", ncol) for n in names1}
for n in ["p", "t", "q", "qc", "qi", "qr", "qs", "qg", "ni", "o3"]:
    C[n] = np.fromfile(f, "<f8", ncol * nlev).reshape((ncol, nlev), order="F")
C["plev"] = np.fromfile(f, "<f8", ncol * (nlev + 1)).reshape((ncol, nlev + 1), order="F")
f.close()

# ---- reference
f = open(ref_path, "rb")
ih = np.fromfile(f, "<i4", 8)
nday, nbl, nbs = int(ih[2]), int(ih[3]), int(ih[4])
solcon, slag, sdec, cdec, solhr = np.fromfile(f, "<f8", 5)
R = {}
for n in ["jindx1", "jindx2", "ddy", "iindx1", "iindx2", "ddx"]:
    R[n] = np.fromfile(f, "<f8", ncol)
for n in ["coszen", "coszdg", "tsfg", "tsfa", "semis", "semisbase", "semis_lnd", "semis_ice", "semis_wat"]:
    R[n] = np.fromfile(f, "<f8", ncol)
R["sfcalb"] = np.fromfile(f, "<f8", ncol * 4).reshape((ncol, 4), order="F")
R["sfc_alb_dif"] = np.fromfile(f, "<f8", ncol)
for n, k in [("p_lay", nlev), ("p_lev", nlev + 1), ("tv_lay", nlev), ("relhum", nlev), ("vmr_co2", nlev),
             ("vmr_ch4", nlev), ("vmr_n2o", nlev), ("vmr_o2", nlev)]:
    R[n] = np.fromfile(f, "<f8", ncol * k).reshape((ncol, k), order="F")
R["aer_nm"] = np.fromfile(f, "<f8", ncol * nlev * 15).reshape((ncol, nlev, 15), order="F")
R["aerodp"] = np.fromfile(f, "<f8", ncol * 6).reshape((ncol, 6), order="F")
R["ext550"] = np.fromfile(f, "<f8", ncol * nlev).reshape((ncol, nlev), order="F")
for n, nb in [("aersw_tau", nbs), ("aersw_ssa", nbs), ("aersw_g", nbs), ("aerlw_tau", nbl), ("aerlw_ssa", nbl),
              ("aerlw_g", nbl)]:
    R[n] = np.fromfile(f, "<f8", ncol * nlev * nb).reshape((ncol, nlev, nb), order="F")
f.close()


def ulp(a, b):
    a = np.ascontiguousarray(a, np.float64).view(np.int64)
    b = np.ascontiguousarray(b, np.float64).view(np.int64)
    a = np.where(a < 0, np.int64(-2**63) - a, a)
    b = np.where(b < 0, np.int64(-2**63) - b, b)
    return np.abs(a - b)


def stats(name, got, ref, fast=False):
    got = np.asarray(got, np.float64)
    ref = np.asarray(ref, np.float64)
    d = np.abs(got - ref)
    scale = np.maximum(np.abs(ref), 1e-300)
    rel = d / scale
    big = np.abs(ref) > 1e-12 * max(np.abs(ref).max(), 1e-300)
    row = {"field": name, "n": int(ref.size), "max_abs": float(d.max()),
           "max_rel": float(rel[big].max()) if big.any() else 0.0}
    if not fast:
        u = ulp(got, ref)
        row["max_ulp"] = int(u.max())
        row["identical_pct"] = float(100.0 * (u == 0).mean())
    return row


results = {"strict": [], "fast": []}
when = (yy, mo, dd, hh, mi)
for mode in ("strict", "fast"):
    g = GfsRadiationInputs(C["lat"], C["lon"], fix_dir, merra_dir, fast=(mode == "fast"))
    fast = mode == "fast"
    st, cz, czdg = g.sun(yy, mo, dd, hh, mi, solhr=float(solhr))
    rows = results[mode]
    rows.append(stats("solcon", np.array([st.solcon]), np.array([solcon]), fast))
    rows.append(stats("sdec(sin decl)", np.array([st.sdec]), np.array([sdec]), fast))
    rows.append(stats("cdec(cos decl)", np.array([st.cdec]), np.array([cdec]), fast))
    rows.append(stats("slag(eq. of time)", np.array([st.slag]), np.array([slag]), fast))
    rows.append(stats("coszen", cz.get(), R["coszen"], fast))
    rows.append(stats("coszdg", czdg.get(), R["coszdg"], fast))
    aer = g.aerosol_mixing_ratios(cp.asarray(C["p"]), yy, mo, dd, hh)
    if not fast:
        idx = [a.get() for a in g._idx]
        for n, a in zip(["jindx1", "jindx2", "ddy", "iindx1", "iindx2", "ddx"], idx):
            rows.append(stats("setindxaer." + n, a, R[n], fast))
    rows.append(stats("aer_nm (15 MERRA-2 species)", aer.get(), R["aer_nm"], fast))
    # optics on the reference's own GFS_rrtmgp_pre outputs and the reference's aer_nm (isolates the optics)
    o = g.aerosol_optics(cp.asarray(R["aer_nm"]), cp.asarray(R["p_lev"]), cp.asarray(R["p_lay"]),
                         cp.asarray(R["tv_lay"]), cp.asarray(R["relhum"]))
    for n in ["aersw_tau", "aersw_ssa", "aersw_g", "aerlw_tau", "aerlw_ssa", "aerlw_g", "ext550", "aerodp"]:
        rows.append(stats(n, o[n].get(), R[n], fast))
    # end to end: our interpolation feeding our optics
    o2 = g.aerosol_optics(aer, cp.asarray(R["p_lev"]), cp.asarray(R["p_lay"]), cp.asarray(R["tv_lay"]),
                          cp.asarray(R["relhum"]))
    rows.append(stats("aerodp end-to-end", o2["aerodp"].get(), R["aerodp"], fast))
    rows.append(stats("aersw_tau end-to-end", o2["aersw_tau"].get(), R["aersw_tau"], fast))
    gs = g.gases(cp.asarray(R["p_lev"]), yy, mo)
    for n in ["vmr_co2", "vmr_n2o", "vmr_ch4", "vmr_o2"]:
        rows.append(stats(n, gs[n].get(), R[n], fast))
    sfc = {"landfrac": C["landfrac"], "lakefrac": C["lakefrac"], "fice": C["fice"], "snodi": C["snodi"],
           "zorl": C["zorl"], "hprime": C["hprime"], "tsfg": R["tsfg"], "tisfc": C["tisfc"],
           "sncovr_ice": C["sncovr_ice"], "albdvis_lnd": C["albdvis"], "albdnir_lnd": C["albdnir"],
           "albivis_lnd": C["albivis"], "albinir_lnd": C["albinir"], "semis_lnd": C["semis_lnd"],
           "semis_ice": C["semis_ice"]}
    s = g.surface({k: cp.asarray(v) for k, v in sfc.items()}, cp.asarray(R["coszen"]))
    rows.append(stats("sfcalb (4 streams)", s["sfcalb"].get(), R["sfcalb"], fast))
    rows.append(stats("sfc_alb_dif", s["sfc_alb_dif"].get(), R["sfc_alb_dif"], fast))
    rows.append(stats("semis", s["semis"].get(), R["semis"], fast))
    rows.append(stats("semis_ice", s["semis_ice"].get(), R["semis_ice"], fast))
    rows.append(stats("semis_wat", s["semis_wat"].get(), R["semis_wat"], fast))
    if not fast:
        # per column class, worst relative difference of the SW optical depth
        if man is not None:
            lab = np.asarray(man["labels"])
            d = np.abs(o["aersw_tau"].get() - R["aersw_tau"]) / np.maximum(np.abs(R["aersw_tau"]), 1e-300)
            results["strict_by_class"] = {c: float(d[lab == c].max()) for c in sorted(set(lab))}
    del g
    cp.get_default_memory_pool().free_all_blocks()

print(f"columns {ncol} x {nlev} layers, valid {yy:04d}-{mo:02d}-{dd:02d}T{hh:02d}, daylit {nday}")
if man is not None:
    print("classes", man["counts"])
for mode in ("strict", "fast"):
    print(f"--- {mode}")
    for r in results[mode]:
        extra = (f"  max_ulp {r['max_ulp']:>6d}  identical {r['identical_pct']:6.2f}%" if mode == "strict" else "")
        print(f"{r['field']:34s} n={r['n']:>9d}  max_abs {r['max_abs']:.3e}  max_rel {r['max_rel']:.3e}{extra}")
if "strict_by_class" in results:
    print("strict aersw_tau max_rel by class:", json.dumps(results["strict_by_class"]))
print("reference AOD550 (aerodp total): min %.4f mean %.4f max %.4f" % (R["aerodp"][:, 0].min(),
      R["aerodp"][:, 0].mean(), R["aerodp"][:, 0].max()))
if out_json:
    json.dump(results, open(out_json, "w"), indent=1)
