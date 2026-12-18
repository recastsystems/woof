"""The momentum update's reverse (acoustic_ru_v841, small step > 1) with its exact cuts gives the words it gave without
them, on random fields and tables, gradients new (written whole) or added to, each cotangent there or not, with zeros
and negative zeros among them (both cotangents -0 at the same word too): ru_avg's new gradient taken over from its
cotangent in place of a copy (RU_RAVG_ADOPT); the cell pass reading ru_p's new gradient in place of the two
cotangents (RU_CELL_EFF); ru_p's gradient written with 0 added (DAMP_P0), and the divergence damping's reverse, which
reads it next, giving the same words from it."""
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
NE = 3 * NC + 17
MAXE = 7
RU_GR = [("cqu", "E"), ("tru", "E"), ("rup", "E"), ("ravg", "E"), ("ex", "L"), ("rpp", "L"), ("rtpp", "L")]
CASES = ["fresh", "added", "half", "first_cot_only", "second_cot_only", "zeros"]


def _mk(seed):
    rng = np.random.default_rng(seed)
    S = {"L": (NL, NC), "E": (NL, NE)}

    def g(shape, lo=None, hi=None, zeros=0.0):
        a = (rng.standard_normal(shape) if lo is None else rng.uniform(lo, hi, shape)).astype(np.float32)
        if zeros:
            a[rng.random(shape) < zeros] = 0.0
            a[rng.random(shape) < zeros] = -0.0
        return a

    cnt = rng.integers(3, MAXE + 1, NC).astype(np.int32)
    T = dict(cnt=cp.asarray(cnt), coe_edge=cp.asarray(rng.integers(0, NE, (MAXE, NC)).astype(np.int32)),
             coe_other=cp.asarray(rng.integers(0, NC, (MAXE, NC)).astype(np.int32)), coe_sidc=cp.asarray(g((MAXE, NC))),
             coe2=cp.asarray(rng.integers(0, NC, 2 * NE).astype(np.int32)), inv_dc=cp.asarray(g((NE,), 0.5, 1.5)))
    dsgn = g((MAXE, NC))
    dsgn[rng.random((MAXE, NC)) < 0.1] = 0.0
    T["damp_sgn"] = cp.asarray(dsgn)
    # overflow lists (cells of more edges than the table holds): 50 cells, 9 edges each
    T["ovf_ids"] = cp.asarray(rng.choice(NC, 50, replace=False).astype(np.int32))
    T["ovf_ptr"] = cp.asarray((np.arange(51) * 9).astype(np.int32))
    T["ovf_edge"] = cp.asarray(rng.integers(0, NE, 450).astype(np.int32))
    T["ovf_other"] = cp.asarray(rng.integers(0, NC, 450).astype(np.int32))
    T["ovf_sidc"] = cp.asarray(g((450,)))
    P = {k: cp.asarray(v) for k, v in dict(
        zz=g(S["L"], 0.5, 1.5), ex=g(S["L"], 0.5, 1.5), cqu=g(S["E"]), zxu=g(S["E"]), rtpp=g(S["L"]),
        thm=g(S["L"], 0.5, 1.5), rtpp_old=g(S["L"])).items()}
    cr, ca = g(S["E"], zeros=0.1), g(S["E"], zeros=0.1)
    both = rng.random(S["E"]) < 0.05
    cr[both] = -0.0
    ca[both] = -0.0
    zr, za = g(S["E"], zeros=0.6), g(S["E"], zeros=0.6)
    C = {k: cp.asarray(v) for k, v in dict(rup=cr, ravg=ca, zrup=zr, zravg=za).items()}
    olds = {n: cp.asarray(g(S[s], zeros=0.05)) for n, s in RU_GR}
    return S, T, P, C, olds


@pytest.fixture(scope="module")
def setup():
    D = pytest.importorskip("woof_rda.engines.fourdvar.tuned_dycore_ad")
    return D.LevelHoistedDycoreKernelSuite().fns, _mk(13)


def _cots(C, case):
    x, y = (C["zrup"], C["zravg"]) if case == "zeros" else (C["rup"], C["ravg"])
    if case == "second_cot_only":
        x = None
    if case == "first_cot_only":
        y = None
    return x, y


def _old(case):
    if case == "added":
        return {n for n, _ in RU_GR}
    if case == "half":
        return {n for i, (n, _) in enumerate(RU_GR) if i % 2}
    return set()


def run(fns, data, case, *, adopt=False, eff=False, p0=False, ovf=False):
    """The reverse as the dispatch launches it; adopt / eff / p0: the cuts, each where the dispatch makes it."""
    S, T, P, C, olds = data
    old = _old(case)
    G = {n: (olds[n].copy() if n in old else cp.full(S[s], np.nan, cp.float32)) for n, s in RU_GR}
    m = {n: int(n in old) for n, _ in RU_GR}
    gr, ga = _cots(C, case)
    z = lambda a: a if a is not None else np.uint64(0)
    g_ravg = G["ravg"]
    if adopt and m["ravg"] == 0 and ga is not None:
        G["ravg"] = g_ravg = ga.copy()        # the cotangent itself (a buffer of its own) becomes the gradient
        ga_in = g_ravg
        g_ravg_arg = np.uint64(0)
    else:
        ga_in = ga
        g_ravg_arg = g_ravg
    mask_e = m["cqu"] | (m["tru"] << 1) | (m["rup"] << 2) | (m["ravg"] << 3) | (int(p0) << 4)
    mask_c = m["ex"] | (m["rpp"] << 1) | (m["rtpp"] << 2)
    nl, ne, nc = np.int32(NL), np.int32(NE), np.int32(NC)
    dts, grav, rgas, cpv = np.float32(3.0), np.float32(9.80616), np.float32(287.0), np.float32(1004.5)
    nch = (NL + 7) // 8
    fns["acoustic_ru_edge"](((nch * NE + 255) // 256,), (256,), (
        nl, ne, nc, np.int32(2), np.int32(mask_e), dts, rgas, cpv, T["coe2"], T["inv_dc"], P["zz"], P["ex"], P["rtpp"],
        z(gr), z(ga_in), G["cqu"], G["tru"], G["rup"], g_ravg_arg))
    c1, c2 = (G["rup"], np.uint64(0)) if (eff and m["rup"] == 0) else (z(gr), z(ga_in))
    fns["acoustic_ru_cell"](((nch * NC + 255) // 256,), (256,), (
        nl, ne, nc, np.int32(mask_c), dts, grav, rgas, cpv, T["cnt"], T["coe_edge"], T["coe_other"], T["coe_sidc"],
        P["zz"], P["ex"], P["cqu"], P["zxu"], P["rtpp"], c1, c2, G["ex"], G["rpp"], G["rtpp"]))
    if ovf:
        fns["acoustic_ru_coe_ovf"]((50 * NL,), (128,), (
            nl, ne, nc, np.int32(50), dts, grav, rgas, cpv, T["ovf_ids"], T["ovf_ptr"], T["ovf_edge"], T["ovf_other"],
            T["ovf_sidc"], P["zz"], P["ex"], P["cqu"], P["zxu"], P["rtpp"], c1, c2, G["ex"], G["rpp"], G["rtpp"]))
    return G


def _same(A, B, skip=()):
    bad = [n for n in A if n not in skip and not bool(cp.all(A[n].view(cp.uint32) == B[n].view(cp.uint32)))]
    assert not bad, bad
    assert not any(bool(cp.isnan(v).any()) for v in B.values())


@pytest.mark.parametrize("case", CASES)
def test_ru_avg_gradient_taken_over_gives_the_words_of_the_copy(setup, case):
    fns, data = setup
    _same(run(fns, data, case, ovf=True), run(fns, data, case, adopt=True, ovf=True))


@pytest.mark.parametrize("case", CASES)
def test_the_cell_pass_reading_ru_p_gradient_gives_the_words_of_the_two_cotangents(setup, case):
    fns, data = setup
    ref = run(fns, data, case, ovf=True)
    _same(ref, run(fns, data, case, eff=True, ovf=True))
    _same(ref, run(fns, data, case, adopt=True, eff=True, ovf=True))


def _damp(fns, data, gy, acc):
    S, T, P, C, olds = data
    G = {n: (olds[o].copy() if acc else cp.full(S["L"], np.nan, cp.float32))
         for n, o in (("th", "ex"), ("rt", "rpp"), ("rto", "rtpp"))}
    fns["divergence_damping"]((((NL + 7) // 8 * NC + 255) // 256,), (256,), (
        np.int32(NL), np.int32(NC), np.int32(NE), np.int32(7 if acc else 0), np.float32(0.12),
        T["cnt"], T["coe_edge"], T["coe_other"], T["damp_sgn"], P["thm"], P["rtpp"], P["rtpp_old"], gy,
        G["th"], G["rt"], G["rto"]))
    fns["div_damp_coe_ovf"]((50 * NL,), (128,), (
        np.int32(NL), np.int32(NC), np.int32(NE), np.int32(50), np.float32(0.12),
        T["ovf_ids"], T["ovf_ptr"], T["ovf_edge"], T["ovf_other"], T["ovf_sidc"], P["thm"], P["rtpp"], P["rtpp_old"],
        gy, G["th"], G["rt"], G["rto"]))
    return G


@pytest.mark.parametrize("case", CASES)
def test_ru_p_gradient_with_0_added_and_the_damping_reverse_that_reads_it(setup, case):
    """ru_p's gradient written with 0 added holds the words written plus 0 (what the damping's pass-through makes of
    them); every other gradient as written; and the damping's reverse gives the same words from either."""
    fns, data = setup
    ref = run(fns, data, case, ovf=True)
    for kw in (dict(p0=True), dict(adopt=True, eff=True, p0=True)):
        got = run(fns, data, case, ovf=True, **kw)
        _same(ref, got, skip=("rup",))
        assert bool(cp.all(got["rup"].view(cp.uint32) == (ref["rup"] + np.float32(0)).view(cp.uint32)))
        assert not bool(cp.any(got["rup"].view(cp.uint32) == np.uint32(0x80000000)))
    if case in ("fresh", "zeros"):
        assert bool(cp.any(ref["rup"].view(cp.uint32) == np.uint32(0x80000000)))   # there were -0 words to make 0
    for acc in (False, True):
        _same(_damp(fns, data, ref["rup"], acc), _damp(fns, data, ref["rup"] + np.float32(0), acc))
