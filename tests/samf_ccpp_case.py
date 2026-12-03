"""Run the GFS v17 convection chain on the fixture (shared by tests/test_samf_ccpp.py and its fast child process;
imports no conftest, so a child keeps the numerics its environment selects)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

FIX = Path(__file__).resolve().parent / "data" / "samf_ccpp" / "fixture-c55-2024052103.npz"


def _load(tag):
    z = np.load(FIX)
    sc = z[f"{tag}.scalars"]
    return z, sc


def _run(tag, numerics, precision="double"):
    import cupy as cp
    from woof.core import samf_ccpp as S
    z, sc = _load(tag)
    ncol, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(x) for x in sc[:9])
    delt = float(sc[9])
    g = lambda n: cp.asarray(np.ascontiguousarray(z[f"{tag}.in.{n}"]))
    st = dict(gt0=g("t1"), gu0=g("u1"), gv0=g("v1"), gq0=g("gq0"), clw=g("qtr"), prsl=g("prslp"), delp=g("delp"),
              phil=g("phil"), dot=g("dot"), q=g("q"), prevsq=g("prevsq"), qmicro=g("qmicro"), tkeh=g("tkeh"),
              tmf=g("tmf"), psp=g("psp"), garea=g("garea"), hpbl=g("hpbl"), islimsk=g("islimsk"), kcnv=g("kcnv"),
              sigmain=g("sigmain"), sigmaout=g("sigmaout"), cnvw_phy_f3d=cp.zeros((km, ncol)),
              rainc=cp.zeros(ncol), cldwrk=cp.zeros(ncol))
    eng = S.SamfGfsV17(km, ncol, numerics=numerics, precision=precision,
                       settings=S.SamfSettings(progsigma=bool(progsig)))
    out = eng.chain(st, delt=delt, first_time_step=bool(first), restart=bool(restart))
    got = dict(gt0=st["gt0"], gu0=st["gu0"], gv0=st["gv0"], gq0=st["gq0"], rainc=st["rainc"],
               cldwrk_acc=st["cldwrk"], cnvw_phy_f3d=st["cnvw_phy_f3d"], rn_deep=out["deep"]["rn"],
               rn_shal=out["shallow"]["rn"], kcnv=st["kcnv"], sigmaout=st["sigmaout"])
    return z, {k: cp.asnumpy(v) for k, v in got.items()}


