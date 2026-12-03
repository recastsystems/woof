#!/usr/bin/env python3
"""Build SAMF input columns from one c55 history frame of the 60 km case (x1.163842, L55).

Classes (first that fits): 1 land, 2 open sea, 3 sea ice, 4 tropics deep convection, 5 polar night, 6 high terrain.
Classes are assigned in priority 6,5,4,3 then 1/2 so the rarer regimes are populated; NCOL/6 per class.
Writes <out>/<name>.bin (float64 / int32, Fortran order: column fastest) and scalars.txt.
WOOF-ArWen contribution, Apache-2.0.
"""
import argparse
import os
import numpy as np
import netCDF4 as nc

ap = argparse.ArgumentParser()
ap.add_argument("--frame", required=True)
ap.add_argument("--init", required=True)
ap.add_argument("--grid", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ncols", type=int, default=2048)
ap.add_argument("--delt", type=float, default=360.0)
ap.add_argument("--progsigma", type=int, default=0)
ap.add_argument("--first", type=int, default=1)
ap.add_argument("--seed", type=int, default=20240521)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

f = nc.Dataset(a.frame)
ini = nc.Dataset(a.init)
g = nc.Dataset(a.grid)
G = 9.80665
lat = np.degrees(f["latCell"][:])
ter = f["ter"][:]
p = f["pressure"][0].astype(np.float64)          # (nCells, 55)
th = f["theta"][0].astype(np.float64)
qv = f["qv"][0].astype(np.float64)
ncell, km = p.shape
zgrid = ini["zgrid"][:].astype(np.float64)       # (nCells, 56)
area = g["areaCell"][:].astype(np.float64)
sphere = getattr(g, "sphere_radius", 1.0)
if sphere < 10:
    area = area * 6371229.0 ** 2
landmask = ini["landmask"][:] if "landmask" in ini.variables else (ini["xland"][0] < 1.5)
xice = f["xice"][0]
rain = f["rainc"][0] + f["rainnc"][0] if "rainc" in f.variables else np.zeros(ncell)
qr = f["qr"][0]

cls = np.zeros(ncell, np.int32)
cls[:] = np.where(np.asarray(landmask).astype(bool), 1, 2)
cls[(np.asarray(xice) > 0.15) & (cls == 2)] = 3
# tropics deep convection: |lat| < 25 with surface-to-mid rain water or heavy accumulated convective rain
deep = (np.abs(lat) < 25) & ((qr[:, :30].max(axis=1) > 2e-4) | (f["rainc"][0] > 2.0))
cls[deep] = 4
cls[lat < -66.0] = 5          # May: southern polar night
cls[ter > 2000.0] = 6

rng = np.random.default_rng(a.seed)
per = a.ncols // 6
pick = []
for c in (1, 2, 3, 4, 5, 6):
    idx = np.flatnonzero(cls == c)
    n = per if c != 1 else a.ncols - 5 * per
    if len(idx) < n:
        raise SystemExit(f"class {c}: only {len(idx)} cells")
    pick.append(np.sort(rng.choice(idx, n, replace=False)))
pick = np.concatenate(pick)
im = len(pick)

def col(x):
    return np.ascontiguousarray(np.asarray(x)[pick])

P = col(p)
T = col(th) * (P / 1.0e5) ** (287.0 / 1004.5)
QV = col(qv)
Q = QV / (1.0 + QV)
ps = col(f["surface_pressure"][0]).astype(np.float64)
# interface pressures: midpoint between layers, surface pressure below, extrapolated top
pi = np.empty((im, km + 1))
pi[:, 0] = ps
pi[:, 1:km] = 0.5 * (P[:, :-1] + P[:, 1:])
pi[:, km] = np.maximum(P[:, -1] - 0.5 * (P[:, -2] - P[:, -1]), 1.0)
delp = pi[:, :-1] - pi[:, 1:]
z = col(zgrid)
zm = 0.5 * (z[:, :-1] + z[:, 1:])
phil = G * (zm - z[:, :1])
rho = col(f["rho"][0]).astype(np.float64)
w = col(f["w"][0]).astype(np.float64)
dot = -rho * G * 0.5 * (w[:, :-1] + w[:, 1:])
tke = col(f["tke_edmf"][0]).astype(np.float64)
tkeh = np.zeros((im, km + 1))
tkeh[:, 1:km] = 0.5 * (tke[:, :-1] + tke[:, 1:])
tkeh[:, 0] = tke[:, 0]
nn = 9
ntrac = 10
qtr = np.zeros((im, km, nn))
qtr[:, :, 0] = col(f["qi"][0])
qtr[:, :, 1] = col(f["qc"][0])
qtr[:, :, 2] = tke
# ozone stand-in (o3mr is not in this frame): a smooth profile, 0.03 ppm-ish at the surface to ~8e-6 kg/kg near 10 hPa
lp = np.log(np.maximum(P, 50.0) / 1.0e5)
qtr[:, :, 3] = 6.0e-8 + 8.0e-6 * np.exp(-((lp + 4.6) / 1.1) ** 2)
gq0 = np.zeros((im, km, 10))
gq0[:, :, 0] = Q
for j, nm in ((1, "qc"), (2, "qr"), (3, "qi"), (4, "qs"), (5, "qg"), (6, "ni"), (7, "nr")):
    gq0[:, :, j] = col(f[nm][0])
gq0[:, :, 8] = tke
gq0[:, :, 9] = qtr[:, :, 3]
isl = np.where(cls[pick] == 3, 2, np.where(np.asarray(landmask)[pick].astype(bool), 1, 0)).astype(np.int32)
tmf = np.zeros((im, km, ntrac))
# a small boundary-layer moistening tendency for the prognostic-closure moisture budget
tmf[:, :, 0] = np.where(phil < G * col(f["pblh"][0])[:, None], 2.0e-8, -2.0e-9)

def wf(name, arr, dt=np.float64):
    arr = np.asarray(arr, dtype=dt)
    # arr is (col, k[, n]); Fortran order with col fastest == C order of arr.transpose(reversed)
    np.ascontiguousarray(arr.transpose(tuple(reversed(range(arr.ndim))))).tofile(os.path.join(a.out, name + ".bin"))

wf("t1", T); wf("q1", Q); wf("u1", col(f["u_zonal"][0])); wf("v1", col(f["v_meridional"][0]))
wf("prslp", P); wf("delp", delp); wf("phil", phil); wf("dot", dot); wf("psp", ps); wf("garea", col(area))
wf("hpbl", col(f["pblh"][0])); wf("tkeh", tkeh); wf("qtr", qtr); wf("q", Q)
wf("gq0", gq0); wf("prevsq", Q * (1.0 - 2.0e-3)); wf("tmf", tmf); wf("qmicro", np.full((im, km), -1.0e-9))
wf("sigmain", np.zeros((im, km)) if a.first else np.full((im, km), 0.02)); wf("sigmaout", np.zeros((im, km)))
wf("cnvw", np.zeros((im, km))); wf("cnvc", np.zeros((im, km))); wf("ca_deep", np.zeros(im))
wf("islimsk", isl, np.int32); wf("kcnv", np.zeros(im), np.int32)
wf("cell_index", pick, np.int32); wf("column_class", cls[pick], np.int32)
with open(os.path.join(a.out, "scalars.txt"), "w") as fh:
    # im km nn ntr ntk ntrac progsigma first restart delt do_ca
    fh.write(f"{im} {km} {nn} 2 3 {ntrac} {a.progsigma} {a.first} 0 {a.delt!r} 0\n")
print("columns", im, "classes", np.bincount(cls[pick])[1:], "frame", a.frame)
