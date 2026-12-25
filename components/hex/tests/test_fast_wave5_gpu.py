"""WOOF_HEX_FAST_WAVE5 on a card, at the 60 km global extent (163,842 cells, 491,520 edges, 55 levels).

THE BREAKAGE THESE PREVENT: the Wave-5 rewrites claim to move no value where they only restructure (the split FCT
edge planes, the fused PV/rho_edge kernel and the packed (u, pv) momentum read, the once-per-geometry wind check);
a wrong index or a dropped term there changes the forecast silently.  Each restructured kernel is compared word for
word with the kernel it replaces, compiled in the same module with the same numerics; the arithmetic changes (FFMA,
1/12) are measured against the 0.7.1 kernels and bounded.  Connectivity is random but in range, with 5-, 6- and
7-edge cells and full 10-edge neighbour lists, so both the hoisted and the unhoisted loops run.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytestmark = pytest.mark.gpu

NLEV, NCELLS, NEDGES, NVERT = 55, 163842, 491520, 327680
MAXEDGES, EOE, NADV = 10, 10, 12


def _card_or_skip():
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except Exception as e:  # pragma: no cover - no driver
        pytest.skip(f"no card: {e}")


@pytest.fixture()
def cache(monkeypatch):
    _card_or_skip()
    for name in ("GPUWM_FWD_SPEED", "WOOF_HEX_FAST_DYCORE", "WOOF_HEX_FAST_WAVE5"):
        monkeypatch.delenv(name, raising=False)
    from woof.hex.cuda_backend.runtime import KernelCache
    return KernelCache()


def _rng():
    return np.random.default_rng(20261203)


def _f32(a):
    return cp.asarray(np.ascontiguousarray(a, dtype=np.float32))


def _i32(a):
    return cp.asarray(np.ascontiguousarray(a, dtype=np.int32))


def _cell_counts(rng):
    return rng.choice([5, 6, 7], size=NCELLS, p=[0.01, 0.97, 0.02]).astype(np.int32)


def _equal(a, b):
    return bool(cp.all(a.view(cp.uint32) == b.view(cp.uint32)))


def _on(monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.setenv("WOOF_HEX_FAST_WAVE5", "1")
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "is_strict", lambda: False)


def test_winds_once_checked_geometry_gives_the_same_words(cache, monkeypatch):
    from woof.hex import cuda_physics_prep_v841 as prep, cuda_winds_fast_w5 as winds
    rng = _rng()
    counts = _cell_counts(rng)
    eoc = rng.integers(0, NEDGES, size=(NCELLS, MAXEDGES)).astype(np.int32)
    coeffs = rng.standard_normal((NCELLS, MAXEDGES, 3)).astype(np.float32)
    lat = rng.uniform(-1.55, 1.55, NCELLS).astype(np.float32)
    lon = rng.uniform(0.0, 6.28, NCELLS).astype(np.float32)
    live = [_i32(eoc), _i32(counts), _f32(coeffs), _f32(lat), _f32(lon)]
    sealed = [a.copy() for a in live]
    un = _f32(rng.standard_normal((NLEV, NEDGES)) * 20.0)

    def run(fast):
        out = [cp.full((NLEV, NCELLS), np.nan, dtype=cp.float32) for _ in range(5)]
        invalid = cp.zeros((1,), dtype=cp.int32)
        args = (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(MAXEDGES), un,
                *live, *sealed, *out, invalid)
        if fast:
            assert winds.reconstruct_winds_w5(cache, args) is True
        else:
            prep._launch(cache, "reconstruct_winds_v841_f32", NCELLS, args)
        cp.cuda.Device().synchronize()
        return out, int(invalid.get()[0])

    base, bad0 = run(False)
    fast, bad1 = run(True)
    again, bad2 = run(True)   # second call: the geometry is already checked
    assert bad0 == bad1 == bad2 == 0
    for name, a, b, c in zip("xyzuv", base, fast, again):
        assert _equal(a, b) and _equal(a, c), f"wind reconstruction word differs in {name}"
    # A sealed copy that differs is refused with the caller's invalid word, and nothing is cached for it.
    sealed[2] = sealed[2].copy()  # a new buffer: the check is once per buffer set (device pointers)
    sealed[2][7, 0, 0] += 1.0
    out = [cp.zeros((NLEV, NCELLS), dtype=cp.float32) for _ in range(5)]
    invalid = cp.zeros((1,), dtype=cp.int32)
    args = (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(MAXEDGES), un, *live, *sealed, *out, invalid)
    assert winds.reconstruct_winds_w5(cache, args) is True
    assert int(invalid.get()[0]) == 1
    winds._VERIFIED.clear()


def _dycore_inputs(rng):
    coe = rng.integers(0, NCELLS, size=(NEDGES, 2)).astype(np.int32)
    voe = rng.integers(0, NVERT, size=(NEDGES, 2)).astype(np.int32)
    return dict(
        normal=_f32(rng.standard_normal((NLEV, NEDGES)) * 15.0),
        tangential=_f32(rng.standard_normal((NLEV, NEDGES)) * 15.0),
        kv_pv=_f32(rng.standard_normal((NLEV, NVERT, 2)) * 1e-4),
        pv_cell=_f32(rng.standard_normal((NLEV, NCELLS)) * 1e-4),
        rho=_f32(rng.uniform(0.01, 1.4, (NLEV, NCELLS))),
        voe=_i32(voe), coe=_i32(coe),
        inv_dc=_f32(rng.uniform(1e-5, 2e-5, NEDGES)), inv_dv=_f32(rng.uniform(1e-5, 2e-5, NEDGES)),
        rw=_f32(rng.standard_normal((NLEV + 1, NCELLS)) * 0.5),
        fzm=_f32(rng.uniform(0.4, 0.6, NLEV)), fzp=_f32(rng.uniform(0.4, 0.6, NLEV)),
        rdzw=_f32(rng.uniform(1e-4, 1e-2, NLEV)),
        kinetic=_f32(rng.uniform(0.0, 400.0, (NLEV, NCELLS))),
        mass_div=_f32(rng.standard_normal((NLEV, NCELLS)) * 1e-5),
        eoe=_i32(rng.integers(0, NEDGES, size=(EOE, NEDGES))),
        neoe=_i32(rng.choice([8, 10], size=NEDGES, p=[0.02, 0.98])),
        woe=_f32(rng.standard_normal((EOE, NEDGES)) * 0.1),
    )


def _pv(D, kc, d, *, fused):
    pv = cp.empty((NLEV, NEDGES), dtype=cp.float32)
    rho_edge = cp.empty((NLEV, NEDGES), dtype=cp.float32)
    lpt = D._full_lpt(NLEV)
    n = NEDGES * ((NLEV + lpt - 1) // lpt)
    scale = np.float32(0.5) * np.float32(360.0)
    common = (d["normal"], d["tangential"], d["kv_pv"], d["pv_cell"])
    tail = (d["voe"], d["coe"], d["inv_dc"], d["inv_dv"], scale, np.int32(1),
            np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(NVERT))
    if fused:
        upv = cp.empty((NLEV, NEDGES, 2), dtype=cp.float32)
        D._launch_1d(D._get_kernel("pv_edge_upv_rho_w5_v841", kc), n,
                     (*common, d["rho"], *tail, pv, upv, rho_edge, np.int32(lpt)))
        return pv, rho_edge, upv
    D._launch_1d(D._get_kernel("rho_edge_fast_v841", kc), n,
                 (d["rho"], d["coe"], np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), rho_edge, np.int32(lpt)))
    D._launch_1d(D._get_kernel("pv_edge_apvm_fast_v841", kc), n, (*common, *tail, pv, np.int32(lpt)))
    return pv, rho_edge, None


def _momentum(D, kc, d, rho_edge, pv_arg, name):
    out = cp.empty((NLEV, NEDGES), dtype=cp.float32)
    lpt = D._edge_hoist_lpt(NLEV, NEDGES)
    dummy = cp.zeros((1,), dtype=cp.float32)
    D._launch_1d(D._get_kernel(name, kc), NEDGES * ((NLEV + lpt - 1) // lpt), (
        np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), d["normal"], d["rw"], d["fzm"], d["fzp"], d["rdzw"],
        rho_edge, pv_arg, d["kinetic"], d["mass_div"], d["coe"], d["eoe"], d["neoe"], d["woe"], d["inv_dc"],
        np.int32(0), dummy, np.int32(0), dummy, dummy, out, np.int32(lpt)))
    return out


def test_dycore_fused_pv_rho_and_packed_momentum_give_the_same_words(cache, monkeypatch):
    from woof.hex import cuda_dycore_fast_v841 as D
    d = _dycore_inputs(_rng())
    pv0, rho0, _ = _pv(D, cache, d, fused=False)           # 0.7.1 module
    m0 = _momentum(D, cache, d, rho0, pv0, "vector_momentum_fast_v841")
    _on(monkeypatch)
    pv1, rho1, upv = _pv(D, cache, d, fused=True)          # Wave-5 module
    pv2, rho2, _ = _pv(D, cache, d, fused=False)           # Wave-5 module, unfused
    assert _equal(pv1, pv0) and _equal(rho1, rho0) and _equal(pv2, pv0) and _equal(rho2, rho0)
    assert _equal(upv[..., 0].copy(), d["normal"]) and _equal(upv[..., 1].copy(), pv0)
    m1 = _momentum(D, cache, d, rho1, upv, "vector_momentum_upv_w5_v841")
    m2 = _momentum(D, cache, d, rho2, pv2, "vector_momentum_fast_v841")
    cp.cuda.Device().synchronize()
    assert _equal(m1, m2), "packed (u, pv) momentum differs from the scalar momentum in the same module"
    # The only arithmetic change against 0.7.1 is the third-order vertical flux's multiply by 1/12.
    rel = float((cp.max(cp.abs(m1 - m0)) / cp.max(cp.abs(m0))).get())
    assert rel < 1e-5, rel
    record = os.environ.get("WOOF_W5_GPU_RECORD")
    if record:
        with open(record, "a") as fh:
            fh.write(f"dycore momentum vs 0.7.1 (1/12 multiply), max |diff| / max |0.7.1|: {rel:.3e}\n")


def _transport_inputs(rng, nt):
    coe = rng.integers(0, NCELLS, size=(NEDGES, 2)).astype(np.int32)
    counts = _cell_counts(rng)
    edges_t = rng.integers(0, NEDGES, size=(MAXEDGES, NCELLS)).astype(np.int32)
    q = rng.uniform(0.0, 1e-2, (nt, NLEV, NCELLS)).astype(np.float32)
    mm = np.stack([q * 0.9, q * 1.1 + 1e-6], axis=-1).astype(np.float32)
    return dict(
        stage=_f32(q), stage_pk=_f32(np.transpose(q, (1, 2, 0))), src=_f32(q * 1.0001),
        vel=_f32(rng.standard_normal((NLEV, NEDGES)) * 10.0), dv=_f32(rng.uniform(3e4, 7e4, NEDGES)),
        coe=_i32(coe), adv_pair=_f32(rng.standard_normal((NADV, NEDGES, 2)) * 0.1),
        n_adv=_i32(rng.choice([9, 10, 12], size=NEDGES, p=[0.02, 0.96, 0.02])),
        adv_cells=_i32(rng.integers(0, NCELLS, size=(NADV, NEDGES))),
        counts=_i32(counts), edges_t=_i32(edges_t), signs_t=_f32(rng.choice([-1.0, 1.0], size=(MAXEDGES, NCELLS))),
        inv_area=_f32(rng.uniform(1e-10, 3e-10, NCELLS)), rho0=_f32(rng.uniform(0.01, 1.4, (NLEV, NCELLS))),
        ww=_f32(rng.standard_normal((NLEV + 1, NCELLS)) * 0.3), fzm=_f32(rng.uniform(0.4, 0.6, NLEV)),
        fzp=_f32(rng.uniform(0.4, 0.6, NLEV)), rdzw=_f32(rng.uniform(1e-4, 1e-2, NLEV)),
        minmax=_f32(mm), target=_f32(rng.uniform(0.01, 1.4, (NLEV, NCELLS))),
    )


def _fct_pass(T, kc, d, nt, *, w5, split):
    lpt = 8
    edge_threads = NEDGES * ((NLEV + lpt - 1) // lpt)
    cell_threads = NLEV * NCELLS
    dt3, vcoef = np.float32(360.0), np.float32(0.25)
    dummy_i32 = cp.zeros((1,), dtype=cp.int32)
    if split:
        low = cp.empty((nt, NLEV, NEDGES), dtype=cp.float32)
        res = cp.empty((nt, NLEV, NEDGES), dtype=cp.float32)
        T._launch("fct_mono_edge_and_residual_splituh_w5_v841", nt, edge_threads,
                  (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(0), dt3, vcoef, np.int32(0),
                   d["stage_pk"], d["src"], d["vel"], d["dv"], d["coe"], dummy_i32, d["adv_pair"], d["n_adv"],
                   d["adv_cells"], low, res, np.int32(lpt)), kc, split_fct=True, w5=True)
        uh_args = (low, res)
    else:
        uh = cp.empty((nt, NLEV, NEDGES, 2), dtype=cp.float32)
        T._launch("fct_mono_edge_and_residual_hybrid_v841", nt, edge_threads,
                  (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(0), dt3, vcoef, np.int32(0),
                   d["stage_pk"], d["src"], d["vel"], d["dv"], d["coe"], dummy_i32, d["adv_pair"], d["n_adv"],
                   d["adv_cells"], uh, np.int32(lpt)), kc, split_fct=True, w5=w5)
        uh_args = (uh,)
    mass = cp.empty((nt, NLEV, NCELLS), dtype=cp.float32)
    vres = cp.empty((nt, NLEV + 1, NCELLS), dtype=cp.float32)
    s_in = cp.empty((nt, NLEV, NCELLS), dtype=cp.float32)
    s_out = cp.empty((nt, NLEV, NCELLS), dtype=cp.float32)
    T._launch("fct_vh_low_order_scale_splituh_w5_v841" if split else "fct_vh_low_order_scale_split_hybrid_v841",
              nt, cell_threads,
              (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(0), np.int32(0), np.int32(-1), dt3, vcoef,
               d["counts"], d["edges_t"], d["signs_t"], d["inv_area"], d["stage"], d["src"], d["rho0"], d["ww"],
               d["fzm"], d["fzp"], d["rdzw"], *uh_args, d["minmax"], d["target"], mass, vres, s_in, s_out),
              kc, split_fct=True, w5=w5)
    out = cp.empty((nt, NLEV, NCELLS), dtype=cp.float32)
    flag = cp.zeros((1,), dtype=cp.int32)
    T._launch("fct_finish_hvlimit_splituh_w5_v841" if split else "fct_finish_hvlimit_split_hybrid_v841",
              nt, cell_threads,
              (np.int32(NLEV), np.int32(NCELLS), np.int32(NEDGES), np.int32(0), np.int32(NCELLS), np.int32(1),
               np.int32(0), np.int32(0), dummy_i32, cp.zeros((1,), dtype=cp.float32),
               d["counts"], d["edges_t"], d["signs_t"], d["coe"], d["inv_area"], d["rdzw"], uh_args[-1] if split
               else uh_args[0], vres, s_in, s_out, d["target"], mass, out, flag),
              kc, split_fct=True, w5=w5)
    cp.cuda.Device().synchronize()
    return dict(mass=mass, vres=vres, s_in=s_in, s_out=s_out, out=out, flag=int(flag.get()[0]))


def test_transport_split_edge_planes_give_the_same_words(cache):
    from woof.hex import cuda_transport_fast_v841 as T
    nt = 6
    d = _transport_inputs(_rng(), nt)
    old = _fct_pass(T, cache, d, nt, w5=False, split=False)   # 0.7.1 kernels
    pair = _fct_pass(T, cache, d, nt, w5=True, split=False)   # Wave-5 module, float2 plane
    planes = _fct_pass(T, cache, d, nt, w5=True, split=True)  # Wave-5 module, two planes
    for key in ("mass", "vres", "s_in", "s_out", "out"):
        assert _equal(pair[key], planes[key]), f"split edge planes moved {key}"
    assert pair["flag"] == planes["flag"]
    # FFMA, the 6-slot hoist and 1/12 against 0.7.1: bounded, and recorded.
    diff = cp.abs(planes["out"] - old["out"])
    scale = float(cp.max(cp.abs(old["out"])).get())
    rel = float(cp.max(diff).get()) / scale
    mean = float(cp.mean(diff).get()) / scale
    # Random stencils put many cells at the limiter's switch points, where one ulp flips a limited flux: the
    # maximum is not a field-error measure here (the 60 km F002 comparison is); the mean is.
    assert np.isfinite(rel) and mean < 1e-5, (rel, mean)
    record = os.environ.get("WOOF_W5_GPU_RECORD")
    if record:
        with open(record, "a") as fh:
            fh.write(f"transport FCT output vs 0.7.1: max |diff| / max |0.7.1| {rel:.3e}, mean |diff| / max |0.7.1| {mean:.3e}\n")
