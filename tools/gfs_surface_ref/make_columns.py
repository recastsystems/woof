"""Build GFS-surface reference columns from the 60 km case's own state.

Reads one hourly history frame of the x1.163842 L55 tempo_edmf run (state at that hour) and the
case's init file (statics), picks columns in classes (sea ice, polar night, high terrain,
tropical deep convection, light wind, land, open sea), and writes S(nfield, ncol) float64 in the
field order of gfs_surface.cu.  Land-model outputs (fluxes, skin temperature, 2 m values) are the
run's own Noah-MP values: they are inputs to the composites, the same for reference and GPU.

usage: make_columns.py FRAME INIT ZGRID CU OUT.bin [--per-class N] [--seed S]
"""
import argparse, re, sys
import numpy as np
import netCDF4 as nc

RD, CP, RV, G = 287.05, 1004.6, 461.5, 9.80665
ROCP = RD / CP
TGICE = 271.2
# Noah-MP IGBP Z0MVT (m), MPTABLE.TBL (MODIFIED_IGBP_MODIS_NOAH), classes 1..20
Z0_IGBP = [1.09, 1.10, 0.85, 0.80, 0.80, 0.20, 0.06, 0.60, 0.50, 0.12,
           0.30, 0.15, 1.00, 0.14, 0.00, 0.00, 0.00, 0.30, 0.20, 0.03]


def fields(cu):
    m = re.search(r"#define GFS_SFC_FIELDS\(X\)(.*?)\n\n", open(cu).read(), re.S)
    return re.findall(r"X\((\w+)\)", m.group(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frame"); ap.add_argument("init"); ap.add_argument("zgrid"); ap.add_argument("cu")
    ap.add_argument("out"); ap.add_argument("--per-class", type=int, default=320)
    ap.add_argument("--seed", type=int, default=20240521)
    a = ap.parse_args()
    names = fields(a.cu)
    h = nc.Dataset(a.frame); ini = nc.Dataset(a.init); zg = nc.Dataset(a.zgrid)
    g = lambda d, k: np.asarray(d.variables[k][:]).squeeze()
    lat = np.degrees(g(ini, "latCell")); lon = np.degrees(g(ini, "lonCell"))
    land = g(ini, "landmask").astype(int)
    ivgtyp = g(ini, "ivgtyp").astype(int); shdmax = g(ini, "shdmax"); vegfra = g(ini, "vegfra")
    sst = g(ini, "sst"); area = g(ini, "areaCell"); ter = g(ini, "ter")
    zgrid = g(zg, "zgrid")
    xice = g(h, "xice"); tsk = g(h, "tsk"); psfc = g(h, "surface_pressure")
    p1 = g(h, "pressure")[:, 0]; th1 = g(h, "theta")[:, 0]; qv1 = g(h, "qv")[:, 0]
    u1 = g(h, "u_zonal")[:, 0]; v1 = g(h, "v_meridional")[:, 0]
    glw = g(h, "glw"); swd = g(h, "swdown"); hfx = g(h, "hfx"); qfx = g(h, "qfx")
    u10 = g(h, "u10"); v10 = g(h, "v10"); t2 = g(h, "t2"); q2 = g(h, "q2")
    snow = g(h, "snow"); snowh = g(h, "snowh"); cuprec = g(h, "cuprec"); rho1 = g(h, "rho")[:, 0]
    t1 = th1 * (p1 / 1.0e5) ** ROCP
    q1 = qv1 / (1.0 + qv1)
    z1 = 0.5 * (zgrid[:, 1] - zgrid[:, 0])
    wspd = np.hypot(u1, v1)
    n_all = lat.size
    # classes
    rng = np.random.default_rng(a.seed)
    deep = (np.abs(lat) < 25) & (cuprec * 3600.0 > 2.0)
    polar_night = lat < -67.0
    ice = (land == 0) & (xice >= 0.15)
    high = (land == 1) & (ter > 2000.0)
    calm = wspd < 2.0
    picks = []
    def take(mask, k):
        idx = np.flatnonzero(mask & ~np.isin(np.arange(n_all), picks))
        if idx.size:
            picks.extend(rng.choice(idx, size=min(k, idx.size), replace=False).tolist())
    take(ice & (xice < 0.99), a.per_class)            # fractional sea ice (lead + ice)
    take(ice & (xice >= 0.99), a.per_class // 2)       # full ice
    take(polar_night, a.per_class)
    take(high, a.per_class)
    take(deep, a.per_class)
    take(calm & (land == 0), a.per_class // 2)
    take(calm & (land == 1), a.per_class // 2)
    take((land == 1), a.per_class)
    take((land == 0) & (xice < 0.15), a.per_class)
    idx = np.array(picks)
    n = idx.size
    klass = np.select([ice[idx], polar_night[idx], high[idx], deep[idx], calm[idx], land[idx] == 1],
                      [3, 5, 6, 4, 7, 1], default=2)
    S = {k: np.zeros(n) for k in names}
    c = lambda arr: np.asarray(arr, dtype=np.float64)[idx]
    S["ps"] = c(psfc); S["t1"] = c(t1); S["tgrs1"] = c(t1); S["q1"] = c(q1); S["z1"] = c(z1)
    S["u1"] = c(u1); S["v1"] = c(v1); S["prsl1"] = c(p1)
    S["prsik1"] = (S["ps"] / 1.0e5) ** ROCP; S["prslk1"] = (S["prsl1"] / 1.0e5) ** ROCP
    S["prslki"] = S["prsik1"] / S["prslk1"]
    S["phil1"] = G * S["z1"]
    S["garea"] = c(area); S["vfrac"] = np.clip(c(vegfra) / 100.0, 0, 1); S["shdmax"] = np.clip(c(shdmax) / 100.0, 0, 1)
    vt = c(ivgtyp).astype(int); S["vegtype"] = vt.astype(float)
    lm = c(land); xi = np.where(lm == 1, 0.0, c(xice))
    S["landfrac"] = lm; S["oceanfrac"] = 1.0 - lm; S["lakefrac"] = np.zeros(n)
    S["cice"] = xi
    S["slmsk"] = np.where(lm == 1, 1.0, np.where(xi >= 0.15, 2.0, 0.0))
    la = lat[idx]
    S["hice"] = np.where(xi > 0, np.where(la > 0, 2.0, 1.0), 0.0)
    tk = c(tsk); sstc = c(sst)
    tw = np.where(xi > 0, np.maximum(np.minimum(sstc, 275.0), TGICE), sstc)
    ti = np.where(xi > 0, np.minimum((tk - (1 - xi) * tw) / np.maximum(xi, 1e-3), 273.15), tk)
    ti = np.clip(ti, 200.0, 273.15)
    S["tsfc"] = tk; S["tsfco"] = tw; S["tsfcl"] = tk; S["tisfc"] = np.where(xi > 0, ti, tk)
    S["tiice1"] = S["tisfc"] + 0.25 * (TGICE - S["tisfc"]); S["tiice2"] = S["tisfc"] + 0.75 * (TGICE - S["tisfc"])
    S["tiice1"] = np.where(xi > 0, S["tiice1"], 0.0); S["tiice2"] = np.where(xi > 0, S["tiice2"], 0.0)
    w = c(wspd)
    ust = np.maximum(0.4 * np.maximum(w, 1.0) / np.log(np.maximum(S["z1"], 2.0) / 1.0e-3), 0.02)
    S["uustar"] = ust
    S["zorlo"] = 100.0 * np.clip(0.11 * 1.4e-5 / ust + 0.018 / G * ust * ust, 1e-7, 0.317e-2)
    S["zorll"] = np.where(lm == 1, 100.0 * np.array([Z0_IGBP[max(1, min(20, k)) - 1] for k in vt]), 0.0)
    S["zorll"] = np.maximum(S["zorll"], 0.1)
    S["zorli"] = np.where(xi > 0, 1.0, 1.0)
    S["weasd"] = c(snow); S["snowd"] = c(snowh) * 1000.0
    S["weasd_lnd"] = np.where(lm == 1, S["weasd"], 0.0); S["snowd_lnd"] = np.where(lm == 1, S["snowd"], 0.0)
    rho = c(rho1)
    alb = np.where(lm == 1, np.where(S["weasd"] > 1, 0.6, 0.2), np.where(xi > 0, 0.06 + 0.6 * xi, 0.06))
    S["adjsfcdlw"] = c(glw); S["adjsfcdsw"] = c(swd); S["adjsfcnsw"] = c(swd) * (1 - alb)
    S["semis_wat"] = np.full(n, 0.97); S["semis_lnd"] = np.full(n, 0.95); S["semis_ice"] = np.full(n, 0.96)
    S["srflag"] = (S["t1"] < 273.15).astype(float)
    S["tprcp"] = c(cuprec) * 360.0 / 1000.0
    # Noah-MP's own land answers (inputs to the composites)
    S["tsurf_lnd"] = tk
    S["hflx_lnd"] = c(hfx) / (rho * CP); S["evap_lnd"] = c(qfx) / rho; S["ep1d_lnd"] = S["evap_lnd"] * 2500000.0 * rho
    qsat = lambda T, p: 0.622 * 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65)) / p
    S["qss_lnd"] = np.minimum(qsat(tk, S["ps"]), np.maximum(S["q1"], 1e-8) + 0.002)
    S["gflx_lnd"] = 0.1 * S["hflx_lnd"] * rho * CP
    S["cmm_lnd"] = 0.003 * np.maximum(w, 1.0); S["chh_lnd"] = rho * 0.003 * np.maximum(w, 1.0)
    S["u10m"] = c(u10); S["v10m"] = c(v10)
    S["t2mmp"] = c(t2); S["q2mp"] = c(q2) / (1 + c(q2))
    S["tmpmin"] = np.full(n, 400.0); S["tmpmax"] = np.zeros(n); S["spfhmin"] = np.ones(n); S["spfhmax"] = np.zeros(n)
    S["cnvwind"] = np.zeros(n)
    arr = np.stack([S[k] for k in names]).astype(np.float64)
    with open(a.out, "wb") as f:
        np.array([n, len(names)], dtype=np.int64).tofile(f)
        arr.tofile(f)
    np.savez(a.out + ".meta.npz", cell=idx, lat=la, lon=lon[idx], klass=klass, names=np.array(names))
    print(n, "columns;", {k: int((klass == v).sum()) for k, v in
          dict(land=1, sea=2, ice=3, deep=4, polarnight=5, high=6, calm=7).items()})


if __name__ == "__main__":
    main()
