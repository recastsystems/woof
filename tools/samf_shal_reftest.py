"""Reference test of the GPU SAMF shallow convection against the Fortran scheme.

  extract  real columns of the 60 km case (one MPAS history frame + init.nc)
           into the reference driver's stream file (tools/samf_shal_ref/)
  gpu      run woof.core.samf_shallow on the same file (a word-for-word
           precision needs GPUWM_NUMERICS=strict in the environment)
  compare  per-field max abs / max rel / exact-word counts, overall and per
           column class, against the Fortran output
  fixture  the committed replay set from the full input and both Fortran
           outputs; fixture-input and fixture-refs rebuild its two reference
           sets from its own columns

The Fortran driver ends its output with the width of conv_wp (64 for the
default GFS build, 32 for NOAA's single-precision SAMF build, build.sh
SINGLE=1).  The fixture commands read it and refuse a file of the wrong
build: the first fixture's "32-bit" set was the binary64 build compiled a
second time (-DSAMFCNV_32BIT is not the symbol mo_conv_kind.F90 reads).

Column classes (most specific first): 6 high terrain (> 2,000 m), 5 polar
night (lat < -66.5 in May), 4 tropics deep (|lat| < 20 and deep-convective
rain in the frame), 3 sea ice, 2 open sea, 1 land.  The 2,048-column set takes
the same number from each class (half of them where shallow convection fires
in the reference), the full set is every cell of the mesh.  woof, Apache-2.0.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

G = 9.80665
RD, CP = 287.05, 1004.6
NN, NTR, NTK, NTRAC = 9, 2, 3, 10
FIELDS_L = ("delp", "prslp", "phil", "dot", "q1", "t1", "u1", "v1")


def write_in(path, d, delt):
    ncol = d["psp"].size
    km = d["t1"].shape[0]
    with open(path, "wb") as f:
        np.array([ncol, km, NN, NTR, NTK, NTRAC], dtype="<i4").tofile(f)
        np.array([delt], dtype="<f8").tofile(f)
        for k in ("psp", "garea", "hpbl"):
            d[k].astype("<f8").tofile(f)
        for k in ("islimsk", "kcnv"):
            d[k].astype("<i4").tofile(f)
        for k in FIELDS_L:
            d[k].astype("<f8").tofile(f)
        d["tkeh"].astype("<f8").tofile(f)
        d["qtr"].astype("<f8").tofile(f)
        for k in ("cnvw", "cnvc", "ud_mf", "dt_mf"):
            d[k].astype("<f8").tofile(f)


def read_in(path):
    with open(path, "rb") as f:
        ncol, km, nn, ntr, ntk, ntrac = np.fromfile(f, "<i4", 6)
        delt = float(np.fromfile(f, "<f8", 1)[0])
        d = {}
        for k in ("psp", "garea", "hpbl"):
            d[k] = np.fromfile(f, "<f8", ncol)
        for k in ("islimsk", "kcnv"):
            d[k] = np.fromfile(f, "<i4", ncol)
        for k in FIELDS_L:
            d[k] = np.fromfile(f, "<f8", ncol * km).reshape(km, ncol)
        d["tkeh"] = np.fromfile(f, "<f8", ncol * (km + 1)).reshape(km + 1, ncol)
        d["qtr"] = np.fromfile(f, "<f8", ncol * km * nn).reshape(nn, km, ncol)
        for k in ("cnvw", "cnvc", "ud_mf", "dt_mf"):
            d[k] = np.fromfile(f, "<f8", ncol * km).reshape(km, ncol)
    return int(ncol), int(km), delt, d


def read_out(path, ncol, km):
    with open(path, "rb") as f:
        o = {}
        for k in ("kcnv", "kbot", "ktop"):
            o[k] = np.fromfile(f, "<i4", ncol)
        o["rn"] = np.fromfile(f, "<f8", ncol)
        for k in ("ten_t", "ten_u", "ten_v"):
            o[k] = np.fromfile(f, "<f8", ncol * km).reshape(km, ncol)
        o["ten_q"] = np.fromfile(f, "<f8", ncol * km * NTRAC).reshape(NTRAC, km, ncol)
        o["dqtr"] = np.fromfile(f, "<f8", ncol * km * NN).reshape(NN, km, ncol)
        for k in ("cnvw", "cnvc", "ud_mf", "dt_mf"):
            o[k] = np.fromfile(f, "<f8", ncol * km).reshape(km, ncol)
        o["errflg"] = int(np.fromfile(f, "<i4", 1)[0])
        bits = np.fromfile(f, "<i4", 1)
        o["conv_wp_bits"] = int(bits[0]) if bits.size else None
    return o


def require_build(name, out, bits):
    """Refuse a reference output that is not the build ``name`` must be."""
    if out["conv_wp_bits"] != bits:
        said = ("no conv_wp width (a driver older than this check)" if out["conv_wp_bits"] is None
                else f"conv_wp binary{out['conv_wp_bits']}")
        raise SystemExit(f"{name}: the reference output says {said}; it must be the binary{bits} build "
                         "(tools/samf_shal_ref/build.sh" + (", SINGLE=1)" if bits == 32 else ")"))
    if out["errflg"] != 0:
        raise SystemExit(f"{name}: the reference run ended with errflg {out['errflg']}")


REF_FIELDS = ("kcnv", "kbot", "ktop", "rn", "ten_t", "ten_u", "ten_v", "dqtr", "cnvw", "cnvc", "ud_mf", "dt_mf")


def extract(a):
    import netCDF4
    h = netCDF4.Dataset(a.frame)
    s = netCDF4.Dataset(a.static)
    v = lambda ds, n: np.asarray(ds.variables[n][0] if ds.variables[n].dimensions[0] == "Time"
                                 else ds.variables[n][:], dtype=np.float64)
    theta, p = v(h, "theta").T, v(h, "pressure").T                 # (km, ncol)
    km, ncol = theta.shape
    qv = v(h, "qv").T
    rho = v(h, "rho").T
    zg = v(s, "zgrid").T                                            # (km+1, ncol)
    w = v(h, "w").T
    t = theta * (p / 1.0e5) ** (RD / CP)
    q = qv / (1.0 + qv)
    dz = zg[1:] - zg[:-1]
    zmid = 0.5 * (zg[1:] + zg[:-1])
    delp = G * rho * (1.0 + qv) * dz
    wmid = 0.5 * (w[1:] + w[:-1])
    dot = -rho * (1.0 + qv) * G * wmid
    tke = v(h, "tke_edmf").T if "tke_edmf" in h.variables else np.zeros_like(t)
    if tke.shape[0] == km + 1:
        tke = 0.5 * (tke[1:] + tke[:-1])
    tkeh = np.zeros((km + 1, ncol))
    tkeh[:km - 1] = 0.5 * (tke[:-1] + tke[1:])
    tkeh[km - 1] = tke[km - 1]
    lat = np.degrees(v(s, "latCell"))
    ter = v(s, "ter")
    land = v(s, "landmask") > 0.5
    xice = v(h, "xice") if "xice" in h.variables else v(s, "xice")
    isl = np.where(land, 1, np.where(xice >= 0.15, 2, 0)).astype(np.int32)
    cup = v(h, "cuprec") if "cuprec" in h.variables else np.zeros(ncol)
    # Deep convection already active (kcnv = 1 from samfdeepcnv) where the
    # frame's own deep scheme rains: the shallow scheme must leave them alone.
    kcnv = (cup > 0.0).astype(np.int32)
    qtr = np.zeros((NN, km, ncol))
    qtr[0] = v(h, "qi").T
    qtr[1] = v(h, "qc").T
    qtr[2] = tke
    # o3mr: this frame has no ozone; a smooth positive profile in pressure
    # (mixing ratio, kg/kg) exercises the transport and borrowing path.
    lp = np.log(p)
    qtr[3] = 2.0e-8 + 1.6e-5 * np.exp(-0.5 * ((lp - np.log(1000.0)) / 0.9) ** 2)
    rng = np.random.default_rng(20240521)
    cnvw = np.where(kcnv[None, :] == 1, 1.0e-5 * rng.random((km, ncol)), 0.0)
    cnvc = np.where(kcnv[None, :] == 1, 0.1 * rng.random((km, ncol)), 0.0)
    ud = np.where(kcnv[None, :] == 1, 0.5 * rng.random((km, ncol)), 0.0)
    dtm = np.zeros((km, ncol))
    d = dict(psp=v(h, "surface_pressure"), garea=v(s, "areaCell"), hpbl=v(h, "pblh"),
             islimsk=isl, kcnv=kcnv, delp=delp, prslp=p, phil=G * (zmid - zg[0][None, :]),
             dot=dot, q1=q, t1=t, u1=v(h, "u_zonal").T, v1=v(h, "v_meridional").T,
             tkeh=tkeh, qtr=qtr, cnvw=cnvw, cnvc=cnvc, ud_mf=ud, dt_mf=dtm)
    cls = np.ones(ncol, dtype=np.int32)
    cls[isl == 0] = 2
    cls[isl == 2] = 3
    cls[(np.abs(lat) < 20.0) & (cup > 0.0)] = 4
    cls[lat < -66.5] = 5
    cls[ter > 2000.0] = 6
    write_in(a.out, d, a.delt)
    np.savez(a.out + ".meta.npz", column_class=cls, cell_index=np.arange(1, ncol + 1),
             lat=lat, lon=np.degrees(v(s, "lonCell")))
    print(json.dumps(dict(ncol=ncol, km=km, classes={int(c): int((cls == c).sum()) for c in range(1, 7)},
                          kcnv1=int(kcnv.sum()), frame=a.frame)))


def gpu(a):
    import cupy as cp
    from woof.core.samf_shallow import SamfShallow
    ncol, km, delt, d = read_in(a.inp)
    g = {k: cp.asarray(x) for k, x in d.items()}
    kbot = cp.zeros(ncol, dtype=cp.int32)
    ktop = cp.zeros(ncol, dtype=cp.int32)
    sh = SamfShallow(km, precision=a.precision)
    import time
    o = sh.run(delt=delt, kbot=kbot, ktop=ktop, **g)
    cp.cuda.Device().synchronize()
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        gg = {k: x.copy() for k, x in g.items()}
        sh.run(delt=delt, kbot=kbot.copy(), ktop=ktop.copy(), **gg)
    cp.cuda.Device().synchronize()
    ms = (time.perf_counter() - t0) / reps * 1e3
    res = {k: cp.asnumpy(x) for k, x in o.items()}
    for k in ("kcnv", "cnvw", "cnvc", "ud_mf", "dt_mf"):
        res[k] = cp.asnumpy(g[k])
    res["kbot"], res["ktop"] = cp.asnumpy(kbot), cp.asnumpy(ktop)
    np.savez(a.out, ms_per_call=ms, **res)
    print(json.dumps(dict(precision=a.precision, ncol=ncol, km=km, ms_per_call=round(ms, 3))))


def _stats(r, g):
    r = np.asarray(r, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    diff = np.abs(r - g)
    scale = np.maximum(np.abs(r), np.abs(g))
    rel = np.where(scale > 0, diff / np.where(scale > 0, scale, 1), 0.0)
    exact = int((r.view(np.uint64) == g.view(np.uint64)).sum()) if r.dtype == g.dtype else 0
    return dict(max_abs=float(diff.max()) if diff.size else 0.0,
                max_rel=float(rel.max()) if rel.size else 0.0,
                exact_words=exact, words=int(r.size))


def compare(a):
    ncol, km, delt, d = read_in(a.inp)
    r = read_out(a.ref, ncol, km)
    g = dict(np.load(a.gpu))
    meta = dict(np.load(a.inp + ".meta.npz"))
    cls = meta["column_class"]
    fired = r["kcnv"] == 2
    # the 2,048-column set: equal share per class, half of each where it fired
    rng = np.random.default_rng(7)
    pick = []
    per = 2048 // 6
    for c in range(1, 7):
        idx_f = np.flatnonzero((cls == c) & fired)
        idx_n = np.flatnonzero((cls == c) & ~fired)
        nf = min(len(idx_f), per // 2)
        pick += list(rng.choice(idx_f, nf, replace=False)) if nf else []
        pick += list(rng.choice(idx_n, min(len(idx_n), per - nf), replace=False))
    extra = np.setdiff1d(np.flatnonzero(fired), pick)
    pick += list(rng.choice(extra, 2048 - len(pick), replace=False))
    pick = np.sort(np.array(pick))
    gq = {"ten_q1": r["ten_q"][0]}
    rows = {}
    pairs = [("ten_t", r["ten_t"], g["ten_t"]), ("ten_u", r["ten_u"], g["ten_u"]),
             ("ten_v", r["ten_v"], g["ten_v"]), ("ten_q(qv)", gq["ten_q1"], g["ten_q1"]),
             ("dqtr(qi)", r["dqtr"][0], g["dqtr"][0]), ("dqtr(qc)", r["dqtr"][1], g["dqtr"][1]),
             ("dqtr(tke)", r["dqtr"][2], g["dqtr"][2]), ("dqtr(o3)", r["dqtr"][3], g["dqtr"][3]),
             ("rn", r["rn"], g["rn"]), ("cnvw", r["cnvw"], g["cnvw"]), ("cnvc", r["cnvc"], g["cnvc"]),
             ("ud_mf", r["ud_mf"], g["ud_mf"]), ("dt_mf", r["dt_mf"], g["dt_mf"])]
    for name, rr, gg in pairs:
        rows[name] = dict(all=_stats(rr, gg), set2048=_stats(rr[..., pick], gg[..., pick]))
    ints = {k: int((r[k] != g[k]).sum()) for k in ("kcnv", "kbot", "ktop")}
    other_q = float(np.abs(r["ten_q"][1:]).max())
    byc = {}
    for c in range(1, 7):
        m = pick[cls[pick] == c]
        byc[c] = dict(columns=int(m.size), fired=int(fired[m].sum()),
                      ten_t_max_abs=_stats(r["ten_t"][:, m], g["ten_t"][:, m])["max_abs"],
                      ten_q_max_abs=_stats(r["ten_q"][0][:, m], g["ten_q1"][:, m])["max_abs"])
    rep = dict(ncol=ncol, km=km, fired_all=int(fired.sum()), fired_2048=int(fired[pick].sum()),
               int_mismatch=ints, ref_errflg=r["errflg"], ref_ten_q_other_tracers_max=other_q,
               fields=rows, by_class_2048=byc, gpu_ms_per_call=float(g.get("ms_per_call", np.nan)))
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)


def fixture(a):
    """A small committed replay set: n columns (half where the scheme fires,
    every class), inputs and both Fortran outputs, for tests/test_samf_shallow.py."""
    ncol, km, delt, d = read_in(a.inp)
    r = read_out(a.ref, ncol, km)
    r32 = read_out(a.ref32, ncol, km)
    require_build("--ref", r, 64)
    require_build("--ref32", r32, 32)
    cls = dict(np.load(a.inp + ".meta.npz"))["column_class"]
    fired = r["kcnv"] == 2
    rng = np.random.default_rng(11)
    pick = []
    for c in range(1, 7):
        f_ = np.flatnonzero((cls == c) & fired)
        n_ = np.flatnonzero((cls == c) & ~fired)
        k = a.n // 12
        pick += list(rng.choice(f_, min(k, len(f_)), replace=False)) if len(f_) else []
        pick += list(rng.choice(n_, min(k, len(n_)), replace=False))
    pick = np.sort(np.array(pick))
    out = {"delt": np.float64(delt), "column_class": cls[pick]}
    for k, x in d.items():
        out["in_" + k] = x[..., pick]
    for tag, rr in (("ref_", r), ("ref32_", r32)):
        for k in REF_FIELDS:
            out[tag + k] = rr[k][..., pick]
        out[tag + "ten_q1"] = rr["ten_q"][0][..., pick]
    np.savez_compressed(a.out, **out)
    print(json.dumps(dict(columns=int(pick.size), fired=int(fired[pick].sum()))))


def fixture_input(a):
    """The fixture's own columns as a reference-driver input file."""
    z = dict(np.load(a.fixture))
    d = {k[3:]: v for k, v in z.items() if k.startswith("in_")}
    write_in(a.out, d, float(z["delt"]))
    print(json.dumps(dict(columns=int(d["psp"].size), km=int(d["t1"].shape[0]))))


def fixture_refs(a):
    """Rewrite the fixture's two reference sets from the Fortran outputs of its own columns
    (fixture-input, then the binary64 and the single-precision driver); inputs are kept."""
    z = dict(np.load(a.fixture))
    ncol, km = int(z["in_psp"].size), int(z["in_t1"].shape[0])
    r = read_out(a.ref, ncol, km)
    r32 = read_out(a.ref32, ncol, km)
    require_build("--ref", r, 64)
    require_build("--ref32", r32, 32)
    changed = {}
    for tag, rr in (("ref_", r), ("ref32_", r32)):
        rr = dict(rr, ten_q1=rr["ten_q"][0])
        for k in REF_FIELDS + ("ten_q1",):
            new = np.ascontiguousarray(rr[k]).astype(z[tag + k].dtype, copy=False)
            if new.shape != z[tag + k].shape:
                raise SystemExit(f"{tag}{k}: shape {new.shape}, the fixture holds {z[tag + k].shape}")
            changed[tag + k] = int((new != z[tag + k]).sum())
            z[tag + k] = new
    np.savez_compressed(a.out, **z)
    print(json.dumps(dict(columns=ncol, fired=int((r["kcnv"] == 2).sum()), words_changed=changed)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--frame", required=True)
    e.add_argument("--static", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--delt", type=float, default=360.0)
    gp = sub.add_parser("gpu")
    gp.add_argument("--inp", required=True)
    gp.add_argument("--out", required=True)
    gp.add_argument("--precision", default="strict")
    c = sub.add_parser("compare")
    c.add_argument("--inp", required=True)
    c.add_argument("--ref", required=True)
    c.add_argument("--gpu", required=True)
    c.add_argument("--json")
    fx = sub.add_parser("fixture")
    fx.add_argument("--inp", required=True)
    fx.add_argument("--ref", required=True)
    fx.add_argument("--ref32", required=True)
    fx.add_argument("--out", required=True)
    fx.add_argument("--n", type=int, default=144)
    fi = sub.add_parser("fixture-input")
    fi.add_argument("--fixture", required=True)
    fi.add_argument("--out", required=True)
    fr = sub.add_parser("fixture-refs")
    fr.add_argument("--fixture", required=True)
    fr.add_argument("--ref", required=True)
    fr.add_argument("--ref32", required=True)
    fr.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"extract": extract, "gpu": gpu, "compare": compare, "fixture": fixture,
     "fixture-input": fixture_input, "fixture-refs": fixture_refs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
