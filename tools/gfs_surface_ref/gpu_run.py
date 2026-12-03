"""Run the GPU GFS surface group on a columns file, dumping S after every stage like the reference.

usage: gpu_run.py IN.bin OUT_PREFIX CONFIG.txt PRECISION(double|single)
"""
import sys
import numpy as np
import cupy as cp
from woof.core.gfs_surface import GfsSurface, GfsSurfaceSettings, FIELDS, INDEX

inp, out, cfgp, prec = sys.argv[1:5]
cfg = {}
for line in open(cfgp):
    if line.strip():
        k, v = line.split(); cfg[k] = float(v)
hdr = np.fromfile(inp, dtype=np.int64, count=2)
n, nf = int(hdr[0]), int(hdr[1])
assert nf == len(FIELDS)
S0 = np.fromfile(inp, dtype=np.float64, offset=16).reshape(nf, n)
st = GfsSurfaceSettings(frac_grid=bool(cfg["frac_grid"]), ivegsrc=int(cfg["ivegsrc"]), isot=int(cfg["isot"]),
                        sfc_z0_type=int(cfg["sfc_z0_type"]), redrag=bool(cfg["redrag"]),
                        thsfc_loc=bool(cfg["thsfc_loc"]), lseaspray=bool(cfg["lseaspray"]),
                        nstf_name1=int(cfg["nstf_name1"]), lheatstrg=bool(cfg["lheatstrg"]),
                        h0facu=cfg["h0facu"], h0facs=cfg["h0facs"], min_seaice=cfg["min_seaice"],
                        min_lakeice=cfg["min_lakeice"], opt_diag=int(cfg["opt_diag"]),
                        lsm_is_noahmp=bool(cfg["lsm_is_noahmp"]), precision=prec)
g = GfsSurface(n, st)
g.S[...] = cp.asarray(S0, dtype=g.dtype)
S0d = cp.asarray(S0, dtype=g.dtype)
LAND = ("tsurf_lnd", "hflx_lnd", "evap_lnd", "ep1d_lnd", "qss_lnd", "gflx_lnd", "cmm_lnd", "chh_lnd")

def land(surface, iteration):
    m = (surface.view("dry") != 0) & (surface.view("flag_iter") != 0)
    for name in LAND:
        v = surface.view(name); v[...] = cp.where(m, S0d[INDEX[name]], v)
    v = surface.view("tsfcl"); v[...] = cp.where(m, S0d[INDEX["tsurf_lnd"]], v)

def dump(k):
    with open(f"{out}.{k:02d}.bin", "wb") as f:
        hdr.tofile(f); cp.asnumpy(g.S).astype(np.float64).tofile(f)

g.step(kdt=int(cfg["kdt"]), delt=cfg["delt"], land=land, after_stage=dump)
cp.cuda.Device().synchronize()
print("done", n, prec)
