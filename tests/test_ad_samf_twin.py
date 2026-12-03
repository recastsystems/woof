"""The generated tangent-linear and adjoint twins of GFS v17 convection (SAMF chain and cnvc90).

The twins are generated from the forward kernels (tools/ad/samf_twin_gen.py) and pin them by sha256: an edit of
samf_deep_ccpp.cuh, samf_shal_ccpp.cuh, their sidecars, samf_post.cu, or glibc_flt64.cuh turns
test_twin_is_generated_from_the_forward red until regenerated and re-proven.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).resolve().parent / "data" / "samf_ccpp" / "fixture-c55-2024052103.npz"


def test_twin_is_generated_from_the_forward():
    r = subprocess.run([sys.executable, str(ROOT / "tools" / "ad" / "samf_twin_gen.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_pins_hold_on_this_tree():
    from woof.ad import samf_twin
    from woof.ad.gfs_v17 import pins as P
    from woof.ad.gfsv17_convection.slots import TWINS
    man = samf_twin.check_pins()
    assert len(man["forward_sha256"]) == 6
    assert "cnvc90_twin_sha256" in man
    for slot, cls in TWINS.items():
        assert P.stale(cls) == [], f"{slot} pin stale: {P.stale(cls)}"


def _case(tag):
    import cupy as cp
    z = np.load(FIX)
    sc = z[f"{tag}.scalars"]
    ncol, km, nn, ntr, ntk, ntrac, progsig, first, restart = (int(v) for v in sc[:9])
    g = lambda n: cp.asarray(np.ascontiguousarray(z[f"{tag}.in.{n}"]))
    x = dict(gt0=g("t1"), gu0=g("u1"), gv0=g("v1"), gq0=g("gq0"), clw=g("qtr"), prsl=g("prslp"), delp=g("delp"),
             phil=g("phil"), dot=g("dot"), q=g("q"), prevsq=g("prevsq"), qmicro=g("qmicro"), tkeh=g("tkeh"),
             tmf=g("tmf"), psp=g("psp"), garea=g("garea"), hpbl=g("hpbl"), sigmain=g("sigmain"),
             sigmaout=g("sigmaout"))
    ki = dict(kcnv=g("kcnv").astype(cp.int32), islimsk=g("islimsk").astype(cp.int32))
    return x, ki, dict(ncol=ncol, km=km, progsigma=bool(progsig), first=bool(first), restart=bool(restart),
                       delt=float(sc[9]))


def _forward(x, ki, c):
    import cupy as cp
    from woof.core import samf_ccpp as S
    eng = S.SamfGfsV17(c["km"], c["ncol"], settings=S.SamfSettings(progsigma=c["progsigma"]))
    st = {k: v.copy() for k, v in x.items()}
    st.update(kcnv=ki["kcnv"].copy(), islimsk=ki["islimsk"], cnvw_phy_f3d=cp.zeros((c["km"], c["ncol"])),
              rainc=cp.zeros(c["ncol"]), cldwrk=cp.zeros(c["ncol"]))
    eng.chain(st, delt=c["delt"], first_time_step=c["first"], restart=c["restart"])
    return st


def _twin(mode, c, held_massflux=False):
    from woof.ad import samf_twin
    from woof.core import samf_ccpp as S
    return samf_twin.SamfChainTwin(c["km"], c["ncol"], mode=mode,
                                   settings=S.SamfSettings(progsigma=c["progsigma"]),
                                   held_massflux=held_massflux)


@requires_gpu
@pytest.mark.parametrize("tag", ["ps0", "ps1"])
def test_primal_is_the_forward(tag):
    import cupy as cp
    x, ki, c = _case(tag)
    st = _forward(x, ki, c)
    y, _, ints = _twin("primal", c).run(x, kints=ki, delt=c["delt"], first_time_step=c["first"],
                                        restart=c["restart"])
    assert cp.array_equal(ints["kcnv"], st["kcnv"]), "trigger decisions differ"
    for n in ("gt0", "gu0", "gv0", "gq0", "cnvw_phy_f3d", "rainc"):
        ref = st[n]
        change = float(cp.abs(ref - x.get(n, 0.0)).max()) or 1.0
        assert float(cp.abs(y[n].reshape(ref.shape) - ref).max()) <= 1e-9 * change, n


@requires_gpu
@pytest.mark.parametrize("tag", ["ps0", "ps1"])
def test_tangent_matches_finite_differences_and_adjoint_is_its_transpose(tag):
    import cupy as cp
    x, ki, c = _case(tag)
    rng = np.random.default_rng(7)
    tl = _twin("tl", c)
    ad = _twin("ad", c)
    dx = {n: cp.zeros_like(v) for n, v in x.items()}
    dx["gt0"] = cp.asarray(rng.standard_normal(x["gt0"].shape))
    dx["gq0"] = x["gq0"] * 0.0
    dx["gq0"][0] = cp.minimum(1e-3, 0.2 * x["gq0"][0]) * cp.asarray(rng.standard_normal(x["gt0"].shape))
    kw = dict(kints=ki, delt=c["delt"], first_time_step=c["first"], restart=c["restart"])
    y, dy, _ = tl.run(x, dx, **kw)
    nc = c["ncol"]
    col = lambda a: a.reshape(-1, nc)
    for n in ("gt0", "gq0"):
        t = col(dy[n].reshape(x[n].shape) - dx[n])
        tn = cp.sqrt((t ** 2).sum(axis=0))
        best = cp.full(nc, cp.inf)
        fdb = cp.zeros_like(t)
        fmin = cp.full(nc, cp.inf)
        for h in (1e-4, 1e-5, 1e-6):
            xp = {k: x[k] + h * dx[k] for k in x}
            xm = {k: x[k] - h * dx[k] for k in x}
            sp, sm = _forward(xp, ki, c), _forward(xm, ki, c)
            fd = col(((sp[n] - xp[n]) - (sm[n] - xm[n])) / (2 * h))
            rel = cp.sqrt(((fd - t) ** 2).sum(axis=0)) / cp.maximum(tn, 1e-300)
            better = rel < best
            fdb[:, better] = fd[:, better]
            best = cp.minimum(best, rel)
            fmin = cp.minimum(fmin, cp.sqrt((fd ** 2).sum(axis=0)))
        dxn = cp.sqrt(sum((col(v) ** 2).sum(axis=0) for v in dx.values()))
        zero = (tn == 0) & (fmin <= 1e-9 * dxn)
        agree = (tn > 0) & (best <= 1e-6)
        assert int((zero | agree).sum()) >= 0.9 * nc, f"{n}: {int((~(zero | agree)).sum())} columns off"
        ratio = float((fdb[:, agree] * t[:, agree]).sum() / (t[:, agree] ** 2).sum())
        assert abs(ratio - 1.0) < 1e-6, (n, ratio)
    ybar = {n: cp.asarray(rng.standard_normal(v.shape)) for n, v in dy.items()}
    _, xbar, _ = ad.run(x, ybar=ybar, **kw)
    lhs = sum(float((dy[n] * ybar[n]).sum()) for n in dy)
    rhs = sum(float((dx[n].reshape(xbar[n].shape) * xbar[n]).sum()) for n in dx)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs), 1.0)


@requires_gpu
def test_held_massflux_option_is_exact_transpose():
    import cupy as cp
    x, ki, c = _case("ps0")
    rng = np.random.default_rng(11)
    tl = _twin("tl", c, held_massflux=True)
    ad = _twin("ad", c, held_massflux=True)
    dx = {n: cp.asarray(rng.standard_normal(v.shape)) * (0.01 * cp.abs(v) + 1e-4) for n, v in x.items()}
    kw = dict(kints=ki, delt=c["delt"], first_time_step=c["first"], restart=c["restart"])
    y_tl, dy, _ = tl.run(x, dx, **kw)
    ybar = {n: cp.asarray(rng.standard_normal(v.shape)) for n, v in dy.items()}
    y_ad, xbar, _ = ad.run(x, ybar=ybar, **kw)
    for n in ("gt0", "gu0", "gv0", "gq0", "rainc"):
        assert cp.array_equal(y_tl[n], y_ad[n])
    lhs = sum(float((dy[n] * ybar[n]).sum()) for n in dy)
    rhs = sum(float((dx[n].reshape(xbar[n].shape) * xbar[n]).sum()) for n in dx)
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs), 1.0)


@requires_gpu
def test_cnvc90_primal_fd_and_dot():
    import cupy as cp
    from woof.ad.samf_twin import Cnvc90Twin
    from woof.core import samf_ccpp as S
    km, ncol = 55, 128
    rng = np.random.default_rng(19)
    prsi = cp.asarray(np.linspace(100000.0, 100.0, km + 1)[:, None] * np.ones((1, ncol))
                      + rng.uniform(-50.0, 50.0, (km + 1, ncol)))
    rn = cp.asarray(np.where(rng.random(ncol) < 0.6, rng.uniform(1e-4, 5e-3, ncol), 0.0))
    acv = cp.asarray(rng.uniform(0.0, 2e-3, ncol))
    acvb = cp.asarray(rng.integers(2, 15, ncol).astype(np.float64))
    acvt = cp.asarray(rng.integers(20, 48, ncol).astype(np.float64))
    cv = cp.asarray(rng.uniform(0.0, 0.5, ncol))
    cvb = cp.asarray(rng.uniform(50000.0, 95000.0, ncol))
    cvt = cp.asarray(rng.uniform(10000.0, 45000.0, ncol))
    kbot = cp.asarray(rng.integers(2, 15, ncol).astype(np.int32))
    ktop = cp.asarray(rng.integers(20, 48, ncol).astype(np.int32))
    clstp = 110.0 + 3.0  # lc=1, lz=0, ah=13.0 -> exercises accumulation + prsi lookup + cv table
    x = dict(rn=rn, prsi=prsi, acv=acv, acvb=acvb, acvt=acvt, cv=cv, cvb=cvb, cvt=cvt)
    eng = S.SamfGfsV17(km, ncol)
    st = dict(rn_deep=rn, kbot_deep=kbot, ktop_deep=ktop, prsi=prsi,
              acv=acv.copy(), acvb=acvb.copy(), acvt=acvt.copy(), cv=cv.copy(), cvb=cvb.copy(), cvt=cvt.copy())
    eng.cnvc90(st, clstp=clstp)
    yp, _ = Cnvc90Twin(km, ncol, mode="primal").run(x, kbot=kbot, ktop=ktop, clstp=clstp)
    for k in Cnvc90Twin.OUTPUTS:
        assert cp.array_equal(yp[k], st[k]), k
    dx = {k: cp.asarray(rng.standard_normal(v.shape)) * (1e-4 if k in ("rn", "acv") else 1.0) for k, v in x.items()}
    _, dy = Cnvc90Twin(km, ncol, mode="tl").run(x, dx=dx, kbot=kbot, ktop=ktop, clstp=clstp)
    ybar = {k: cp.asarray(rng.standard_normal((ncol,))) for k in Cnvc90Twin.OUTPUTS}
    _, xbar = Cnvc90Twin(km, ncol, mode="ad").run(x, ybar=ybar, kbot=kbot, ktop=ktop, clstp=clstp)
    lhs = sum(float((dy[k] * ybar[k]).sum()) for k in Cnvc90Twin.OUTPUTS)
    rhs = sum(float((dx[k] * xbar[k]).sum()) for k in Cnvc90Twin.INPUTS)
    assert abs(lhs - rhs) <= 1e-13 * max(abs(lhs), abs(rhs), 1.0)
