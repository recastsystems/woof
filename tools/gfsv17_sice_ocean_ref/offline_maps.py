"""Maps: hour-24 ice surface temperature and 24 h ice-thickness change, ours (GPU sfc_sice driven by the 60 km
run) beside the GFS forecast (f024 - f000), Arctic and Antarctic, polar stereographic.  usage: forcing.npz out.npz DIR"""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f = dict(np.load(sys.argv[1])); o = dict(np.load(sys.argv[2])); D = sys.argv[3]
lat, lon = f["lat"], f["lon"]
h0 = np.clip(f["init_hice"], 0.1, 8.0)
ours_t = o["f64_tice"][-1]; ours_dh = o["f64_hice"][-1] - h0
g_t = f["gfs_icetmp_f024"]; g_dh = f["gfs_icetk_f024"] - f["gfs_icetk_f000"]
stats = {}
for pole, sel in (("arctic", lat > 0), ("antarctic", lat < 0)):
    r = np.tan(np.radians(90.0 - np.abs(lat[sel])) / 2.0)
    th = np.radians(lon[sel]) if pole == "arctic" else -np.radians(lon[sel])
    x, y = r * np.sin(th), -r * np.cos(th) if pole == "arctic" else r * np.cos(th)
    fig, ax = plt.subplots(2, 3, figsize=(16, 10.5))
    tmin, tmax = 235.0, 274.0
    for j, (v, name) in enumerate(((ours_t[sel], "ours: GFS sfc_sice on GPU, tice h24 (K)"),
                                    (g_t[sel], "GFS forecast ICETMP f024 (K)"),
                                    (ours_t[sel] - g_t[sel], "ours - GFS (K)"))):
        a = ax[0, j]
        if j < 2:
            sc = a.scatter(x, y, c=v, s=5, cmap="viridis", vmin=tmin, vmax=tmax)
        else:
            sc = a.scatter(x, y, c=v, s=5, cmap="RdBu_r", vmin=-8, vmax=8)
        a.set_title(name, fontsize=10); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        plt.colorbar(sc, ax=a, shrink=0.8)
    for j, (v, name) in enumerate(((ours_dh[sel] * 100, "ours: ice thickness change 0-24 h (cm)"),
                                    (g_dh[sel] * 100, "GFS forecast ICETK f024 - f000 (cm)"),
                                    (ours_dh[sel] * 100 - g_dh[sel] * 100, "ours - GFS (cm)"))):
        a = ax[1, j]
        sc = a.scatter(x, y, c=v, s=5, cmap="RdBu_r", vmin=-6, vmax=6)
        a.set_title(name, fontsize=10); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
        plt.colorbar(sc, ax=a, shrink=0.8)
    fig.suptitle(f"{pole}: 24 h GFS sea ice (sfc_sice, kice 2) over every ice cell of the 60 km mesh, 2024-05-21 00Z + 24 h", fontsize=12)
    fig.tight_layout()
    p = f"{D}/seaice-{pole}-h24.png"; fig.savefig(p, dpi=80); plt.close(fig)
    ok = np.isfinite(g_t[sel]) & np.isfinite(g_dh[sel])
    stats[pole] = {"cells": int(sel.sum()),
                   "ours_tice_mean": float(ours_t[sel].mean()), "gfs_tice_mean": float(np.nanmean(g_t[sel])),
                   "tice_mean_diff": float(np.mean((ours_t[sel] - g_t[sel])[ok])),
                   "tice_rms_diff": float(np.sqrt(np.mean(((ours_t[sel] - g_t[sel])[ok]) ** 2))),
                   "ours_dhice_cm_mean": float(ours_dh[sel].mean() * 100), "gfs_dhice_cm_mean": float(np.nanmean(g_dh[sel]) * 100),
                   "ours_dhice_cm_p5_p95": [float(np.percentile(ours_dh[sel] * 100, 5)), float(np.percentile(ours_dh[sel] * 100, 95))],
                   "gfs_dhice_cm_p5_p95": [float(np.nanpercentile(g_dh[sel] * 100, 5)), float(np.nanpercentile(g_dh[sel] * 100, 95))],
                   "corr_dhice": float(np.corrcoef(ours_dh[sel][ok], g_dh[sel][ok])[0, 1]),
                   "corr_tice": float(np.corrcoef(ours_t[sel][ok], g_t[sel][ok])[0, 1]),
                   "fast_vs_strict_max_dtice_K": float(np.abs(o["f32_tice"][-1] - ours_t)[sel].max()),
                   "fast_vs_strict_max_dhice_m": float(np.abs(o["f32_hice"][-1] - o["f64_hice"][-1])[sel].max())}
    print(p)
json.dump(stats, open(f"{D}/seaice-h24-stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
