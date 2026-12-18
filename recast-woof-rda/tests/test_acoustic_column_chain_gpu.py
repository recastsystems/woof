"""The acoustic column's reverse in one launch (uf_acoustic_column_chain_ad) gives the words of its four reverse kernels
run one after the other (post_rt, post_w, sweep2, pre), on random columns: gradients fresh (written whole) or added to,
post_rt's cotangents there or not, rw_p's and ww_avg's there or not, with zeros and negative zeros among them."""
import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _READY = cp.cuda.runtime.getDeviceCount() > 0
except Exception:   # no driver
    _READY = False
pytestmark = pytest.mark.skipif(not _READY, reason="needs CUDA")

NL = 59
NC = int(os.environ.get("WOOF_RDA_TEST_COLUMNS", "3000"))
GR = [("rs", "L"), ("ts", "L"), ("coftz", "I"), ("rho_zz", "L"), ("w", "I"), ("rw", "I"), ("rw_save", "I"), ("a", "I"),
      ("al", "I"), ("gm", "I"), ("trw", "I"), ("cwr", "I"), ("cwz", "I"), ("cwt", "L"), ("rwp", "I"), ("rpp", "L"),
      ("rtpp", "L"), ("ww", "I")]


@pytest.fixture(scope="module")
def setup():
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    fg = D.fast_gather
    suite = D.LevelHoistedDycoreKernelSuite()
    k = dict(pw=suite.fns["acoustic_post_w"], sw=suite.fns["acoustic_sweep2"], ch=suite.fns["acoustic_col_chain"],
             rt=fg._fn1_for("fast_acoustic_column_post_rt_ad", cp.float32),
             pre=fg._fn1_for("fast_acoustic_column_pre_ad", cp.float32))
    rng = np.random.default_rng(11)
    S = {"L": (NL, NC), "I": (NL + 1, NC)}

    def g(shape, lo=None, hi=None, zeros=0.0):
        a = (rng.standard_normal(shape) if lo is None else rng.uniform(lo, hi, shape)).astype(np.float32)
        if zeros:
            a[rng.random(shape) < zeros] = 0.0
            a[rng.random(shape) < zeros] = -0.0
        return cp.asarray(a)

    dss = rng.uniform(0.001, 0.05, S["I"]).astype(np.float32)
    dss[: NL - 12] = 0.0
    dss[rng.random(S["I"]) < 0.05] = 0.0
    p = dict(
        rdzw=g((NL,), 0.5, 1.5), cofrz=g((NL,), 0.5, 1.5), ewp=g((NL + 1,), 0.2, 0.8), fzm=g((NL + 1,), 0.3, 0.7),
        fzp=g((NL + 1,), 0.3, 0.7), etp=g((NL,), 0.2, 0.8), etm=g((NL,), 0.2, 0.8), ewm=g((NL + 1,), 0.2, 0.8),
        coftz=g(S["I"], 0.5, 1.5), rw_rt=g(S["I"]), zz=g(S["L"], 0.5, 1.5), rho_zz=g(S["L"], 0.5, 1.5), w=g(S["I"]),
        dss=cp.asarray(dss), a=g(S["I"], 0.01, 0.04), al=g(S["I"], 0.6, 0.9), gm=g(S["I"], 0.1, 0.4), rw_in=g(S["I"]),
        rs=g(S["L"]), ts=g(S["L"]), rho_pp=g(S["L"]), rtheta_pp=g(S["L"]), cofwr=g(S["I"]), cofwz=g(S["I"]),
        cofwt=g(S["L"]))
    cots = dict(R=g(S["L"], zeros=0.1), T=g(S["L"], zeros=0.1), P=g(S["I"], zeros=0.1), Q=g(S["I"], zeros=0.1))
    olds = {n: g(S[s], zeros=0.05) for n, s in GR}
    return k, p, cots, olds, S


def _separate(k, p, S, R, T, P, Q, old):
    G = {n: (old[n].copy() if n in old else cp.zeros(S[s], cp.float32)) for n, s in GR}
    rt_on = R is not None or T is not None
    nl, nc, dts = np.int32(NL), np.int32(NC), np.float32(3.0)
    gb, bb = (((NL + 1) * NC + 255) // 256,), (256,)
    gc, bc = ((NC + 255) // 256,), (256,)
    z0 = np.uint64(0)
    rwp1 = P.copy() if P is not None else (cp.zeros(S["I"], cp.float32) if rt_on else None)
    if rt_on:
        k["rt"](gb, bb, (nl, nc, dts, p["rdzw"], p["coftz"], p["cofrz"], p["ewp"], p["rw_rt"],
                         R if R is not None else cp.zeros(S["L"], cp.float32),
                         T if T is not None else cp.zeros(S["L"], cp.float32), G["rs"], G["ts"], G["coftz"], rwp1))
    rwp2, ww2 = cp.zeros(S["I"], cp.float32), cp.zeros(S["I"], cp.float32)
    k["pw"](gb, bb, (nl, nc, dts, p["zz"], p["rho_zz"], p["fzm"], p["fzp"], p["dss"], p["w"], p["ewp"],
                     rwp1 if rwp1 is not None else z0, Q if Q is not None else z0,
                     G["rho_zz"], G["w"], G["rw"], G["rw_save"], rwp2, ww2))
    rwp3 = cp.full(S["I"], np.nan, cp.float32)
    k["sw"](gc, bc, (nl, nc, dts, p["a"], p["al"], p["gm"], p["rw_in"], rwp2, G["a"], G["al"], G["gm"], rwp3,
                     np.int32(0)))
    k["pre"](gb, bb, (nl, nc, dts, p["zz"], p["rs"], p["ts"], p["cofwr"], p["cofwz"], p["cofwt"], p["etp"], p["etm"],
                      p["ewm"], p["rho_pp"], p["rtheta_pp"], rwp3, ww2, G["trw"], G["rs"], G["ts"], G["cwr"],
                      G["cwz"], G["cwt"], G["rwp"], G["rpp"], G["rtpp"], G["ww"]))
    return G


def _chain(k, p, S, R, T, P, Q, old):
    rt_on = R is not None or T is not None
    acc, G = 0, {}
    for bit, (n, s) in enumerate(GR):
        if n in old:
            G[n] = old[n].copy()
            acc |= 1 << bit
        else:
            G[n] = cp.full(S[s], np.nan, cp.float32)
    z = lambda a: a if a is not None else np.uint64(0)
    k["ch"](((NC + 255) // 256,), (256,), (
        np.int32(NL), np.int32(NC), np.float32(3.0), np.int32(acc), np.int32(1 if rt_on else 0),
        p["rdzw"], p["coftz"], p["cofrz"], p["ewp"], p["rw_rt"], z(R), z(T),
        p["zz"], p["rho_zz"], p["fzm"], p["fzp"], p["dss"], p["w"], p["ewp"], z(P), z(Q),
        p["a"], p["al"], p["gm"], p["rw_in"],
        p["zz"], p["rs"], p["ts"], p["cofwr"], p["cofwz"], p["cofwt"], p["etp"], p["etm"], p["ewm"], p["rho_pp"],
        p["rtheta_pp"], *[G[n] if (n != "coftz" or rt_on) else np.uint64(0) for n, _ in GR]))
    return G


@pytest.mark.parametrize("case", ["fresh", "added", "half", "rt_off", "rt_off_no_ww", "rho_only_no_rwp", "no_ww"])
def test_the_column_reverse_in_one_launch_gives_the_words_of_four(setup, case):
    k, p, cots, olds, S = setup
    R, T, P, Q = cots["R"], cots["T"], cots["P"], cots["Q"]
    old = {}
    if case == "added" or case == "no_ww":
        old = olds
    elif case == "half":
        old = {n: olds[n] for i, (n, _) in enumerate(GR) if i % 2}
    if case.startswith("rt_off"):
        R = T = None
    if case.endswith("no_ww"):
        Q = None
    if case == "rho_only_no_rwp":
        T, P = None, None
    A = _separate(k, p, S, R, T, P, Q, old)
    B = _chain(k, p, S, R, T, P, Q, old)
    rt_on = R is not None or T is not None
    differ = [n for n, _ in GR if (n != "coftz" or rt_on)
              and not bool(cp.all(A[n].view(cp.uint32) == B[n].view(cp.uint32)))]
    assert not differ, differ
