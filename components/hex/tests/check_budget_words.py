"""Replay native rain inventories at full shape, preserving FP32 bits.

Pack from saved history on a CPU. Replay the same inputs under a GPU
lease. The direct mixed-type multiplication is the negative control.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np


def pack(path, folder):
    import netCDF4
    with netCDF4.Dataset(path) as s:
        s.set_auto_maskandscale(False)
        area = s["areaCell"][:].astype("d")
        dz = np.diff(s["zgrid"][:].astype("d"), axis=1)
        rho = s["rho"][0].T.copy()
        qr = s["qr"][0].T.copy()
        if qr.dtype != np.float32 or qr.shape != rho.shape or rho.T.shape != dz.shape:
            raise ValueError("expect matching FP32 cell profiles")
        volume = (dz * (area / area.sum())[:, None]).T.copy()
        target = folder / (path.name + ".npz")
        np.savez_compressed(target, volume=volume, rho=rho, qr=qr)
        print(target.name, qr.shape, np.count_nonzero(qr))


def measure(path, xp, direct):
    from woof.hex.mpasphys.budget_v842 import Budget
    with np.load(path) as s:
        q, rho, volume = (s[k] for k in ("qr", "rho", "volume"))
    truth = (volume*rho*q.astype("d")).sum()
    state = NS(rho=xp.asarray(rho), scalars=xp.asarray(q[None, :, :]))
    b = object.__new__(Budget)
    b.n, b.water, b.xp, b.row = rho.shape[1], {"qr": 0}, xp, {}
    b.volume = xp.asarray(volume)
    if direct:
        value = (b.volume*state.rho*state.scalars[0]).sum()
    else:
        b.storage("final", state)
        value = b.row["final.qr"]
    measured = float(value)
    floor = (abs(measured)+abs(truth))*2.**-23
    err = measured-truth
    mag = q.view("u4") & np.uint32(0x7fffffff)
    row = dict(file=path.name, shape=q.shape, direct=direct, mode=xp.__name__,
               subnormal=int(np.count_nonzero((mag != 0) & (mag < 0x800000))),
               nonzero=int(np.count_nonzero(mag)), max_magnitude_bits=int(mag.max()),
               saved=float(truth), integral=measured, residual_mm=float(err),
               W_m2_1h_equivalent=float(err*2.5e6/3600.), screen=float(floor),
               above=bool(abs(err)>floor))
    print(json.dumps(row, allow_nan=False), flush=True)
    return row["above"]


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("inputs", type=Path, nargs="+")
    a.add_argument("--pack", type=Path)
    a.add_argument("--cpu", action="store_true")
    a.add_argument("--direct", action="store_true")
    opts = a.parse_args()
    if opts.pack:
        opts.pack.mkdir(exist_ok=True)
        for path in opts.inputs:
            pack(path, opts.pack)
        return 0
    if opts.cpu:
        xp = np
    else:
        import cupy as xp
    return int(any([measure(p, xp, opts.direct) for p in opts.inputs]))


if __name__ == "__main__":
    raise SystemExit(main())
