# SPDX-License-Identifier: Apache-2.0
"""Capture the gfs_v17 SA-TKE-EDMF launch (engine unit satmedmf_gfsv17_tempo) on the reference harness's columns.

Runs the engine's GFS v17 group harness (tools/gfs_v17_bind/harness.py, isolated: every slot on NOAA's Fortran state
at that point) with woof.ad.observer attached, copies the arguments of the first ``satmedmf_column`` launch (the
satmedmfvdifq slot, on the Fortran pool before slot 22) and the launch's own output, and stops there.  Nothing in the
forward is changed: the observer is the engine's one launch-observer slot.

    python tools/ad/livetape_gfsv17_capture.py --engine-root ENGINE --dumps DUMPS --out capture.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


class _Captured(BaseException):
    pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-root", required=True, type=Path)
    ap.add_argument("--dumps", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--numerics", default="strict")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(a.engine_root / "tools" / "gfs_v17_bind"))
    import harness  # the engine's own harness
    from woof.ad import observer
    data, meta = {}, {}
    pending = {}

    def grab(phase, kernel, args, kwargs):
        kargs = tuple(args[2] if len(args) > 2 else kwargs.get("args", ()))
        if kernel.name != "satmedmf_column":
            return
        if phase == "before" and not pending:
            nc, km, ntrac, dt = int(kargs[0]), int(kargs[1]), int(kargs[2]), float(kargs[3])
            data["column_packed"] = kargs[4].get()
            data["column_table"] = kargs[8].get()
            meta.update(nc=nc, km=km, ntrac=ntrac, dt=dt, grid=list(args[0]), block=list(args[1]), nargs=len(kargs))
            pending["k"] = kargs
        elif phase == "after" and pending:
            data["column_out"] = pending["k"][5].get()
            data["column_kpbl"] = pending["k"][6].get()
            raise _Captured()

    tmp = a.out.parent / (a.out.stem + "-harness")
    tmp.mkdir(parents=True, exist_ok=True)
    sys.argv = ["harness.py", "--dumps", str(a.dumps), "--isolated", "--numerics", a.numerics, "--out", str(tmp)]
    stopped = False
    with observer.observing(grab):
        try:
            harness.main()
        except _Captured:
            stopped = True
    if not stopped:
        raise SystemExit("no satmedmf_column launch seen before the harness ended")
    import netCDF4
    with netCDF4.Dataset(a.dumps / "00_pool_before_get_prs_fv3.nc") as d:
        d.set_auto_mask(False)
        for name in ("column_class", "latitude", "longitude"):
            if name in d.variables:
                data["pool_" + name] = np.asarray(d.variables[name][...])
        if "column_class" in d.variables:
            v = d.variables["column_class"]
            meta["column_class_attrs"] = {k: str(v.getncattr(k)) for k in v.ncattrs()}
    import woof
    meta.update(woof=woof.__version__, dumps=str(a.dumps), numerics=a.numerics,
                engine_unit="satmedmf_gfsv17_tempo", harness="tools/gfs_v17_bind/harness.py --isolated")
    np.savez(a.out, meta=np.array(json.dumps(meta)), **data)
    print(f"captured satmedmf_column (gfs_v17_tempo): {meta['nc']} columns x {meta['km']} levels, {meta['ntrac']} "
          f"tracers, dt {meta['dt']} s -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
