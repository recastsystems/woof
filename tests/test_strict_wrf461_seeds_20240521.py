"""Strict WOOF-ArWen against WRF 4.6.1 on the 21 May 2024 500x400x49, 3 km case: the
seeds the 12 h word comparison found, one gate each.

Every gate here fails without its fix.

1. ``mp_zero_out`` signed zero (first seen at step 2).  WRF's
   ``MAX(moist, 0.)`` in module_microphysics_zero_out.F compiles (gfortran
   13.3, -O2) to ``maxss`` with the field word as destination: the result is
   ``x > 0 ? x : 0``, so a -0.0 leaves as +0.0.  The comparison form
   ``if (x < 0) x = 0`` keeps -0.0, and the north ring row then carried -0.0
   where WRF writes +0.0 in QICE, QSNOW, QRAIN, QNRAIN and others.  Strict
   mode takes WRF's form; the default keeps its own, word for word.

2. Classic Thompson's powf (first seen at step 11).  glibc picks its powf at
   load time; on an x86-64 CPU with FMA it is the build of e_powf.c compiled
   with -mfma, whose fused multiply-adds round differently from the
   separately rounded build ``gfk_pow`` transcribes.  At (i=190, j=209, k=24)
   ``smoc = a_ * smo2**b_`` (module_mp_thompson.F :3353) took
   powf(0x3bba0b68, 0x3fa41441) = 0x3aad3d73 in WRF and 0x3aad3d74 in WOOF-ArWen;
   the snow fall speed one level down followed, and QSNOW left the step
   1 ULP apart.  The classic unit now calls ``gfk_pow_fma``
   (glibc_flt32_fma.cuh).  The column gate replays WRF's own driver inputs
   for that column at steps 10, 11 and 12 (the dump is described in
   data/oracles/strict_seeds_20240521/PROVENANCE.md) and requires every
   word WRF wrote.

Run GPU tests through the card queue; the column gate needs a process
started with GPUWM_WRF_EXACT=1.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = (Path(__file__).parent / "data" / "oracles" / "strict_seeds_20240521"
           / "thompson_columns_i190_j209.npz")
SPECIES = ("qv", "qc", "qr", "qi", "qs", "qg", "ni", "nr")


def _cupy():
    if os.environ.get("GPUWM_NO_LOCAL_GPU") == "1":
        pytest.skip("GPU disabled for CPU run")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() < 1:
        pytest.skip("GPU required")
    return cp


def _bits(a):
    a = a.get() if hasattr(a, "get") else np.asarray(a)
    return np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)


# --- 1. mp_zero_out signed zero -------------------------------------------

@pytest.mark.gpu
def test_wrf_floor_kernel_writes_positive_zero():
    cp = _cupy()
    from woof.core.microphysics import _mp_zero_out_kernel
    vals = np.array([-0.0, 0.0, -1.0e-30, np.nan, 3.0, -2.0], np.float32)
    x = cp.asarray(vals)
    _mp_zero_out_kernel("floor_zero_wrf")(x)
    assert _bits(x).tolist() == np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0],
                                         np.float32).view(np.uint32).tolist()
    y = cp.asarray(vals)
    _mp_zero_out_kernel("floor_zero")(y)
    # The default form keeps -0.0 and NaN: the words it always wrote.
    assert _bits(y)[0] == 0x80000000 and np.isnan(cp.asnumpy(y)[3])


@pytest.mark.gpu
@pytest.mark.parametrize("strict", [False, True])
def test_zero_out_ring_signed_zero_follows_mode(monkeypatch, strict):
    cp = _cupy()
    import woof.wrf_exact as wrf_exact
    from woof.core.microphysics import microphysics_zero_out
    monkeypatch.setattr(wrf_exact, "ENABLED", strict)
    nz, ny, nx = 2, 6, 7
    fields = {}
    for name in ("qv", "qc", "qi"):
        a = np.full((nz, ny, nx), 1.0e-3, np.float32)
        a[:, ny - 1, 3] = -0.0          # north ring row (j = jde-1)
        a[:, 0, 2] = -0.0               # south ring row
        a[:, 3, 3] = -0.0               # interior
        fields[name] = cp.asarray(a)
    state = SimpleNamespace(_scheme_base_fields=("qv", "qc", "qi"), **fields)
    cfg = SimpleNamespace(mp_zero_out=2, mp_zero_out_all=0,
                          mp_zero_out_thresh=1.0e-8, spec_zone=1,
                          specified=True, nested=False, mp_physics=8)
    microphysics_zero_out(state, cfg)
    want_ring = 0x00000000 if strict else 0x80000000
    for name in ("qv", "qc", "qi"):
        b = _bits(getattr(state, name))
        assert (b[:, ny - 1, 3] == want_ring).all(), (name, strict)
        assert (b[:, 0, 2] == want_ring).all(), (name, strict)
    # Interior: vapour takes the floor (mode 2), the condensates the
    # threshold test, which writes +0.0 in both modes.
    assert (_bits(state.qv)[:, 3, 3] == want_ring).all()
    assert (_bits(state.qc)[:, 3, 3] == 0).all()
    assert (_bits(state.qi)[:, 3, 3] == 0).all()


# --- 2. classic Thompson's powf --------------------------------------------

@pytest.mark.gpu
def test_fma_powf_gives_glibcs_word_at_the_seed():
    cp = _cupy()
    K = ROOT / "woof" / "core" / "kernels"
    src = ((K / "glibc_flt32.cuh").read_text() + (K / "glibc_flt32_fma.cuh").read_text() + r'''
extern "C" __global__ void probe(const float* x, const float* y, float* a, float* b) {
  a[0] = gfk_pow(x[0], y[0]); b[0] = gfk_pow_fma(x[0], y[0]); }''')
    k = cp.RawModule(code=src, options=("--fmad=false", "-std=c++17")).get_function("probe")
    x = cp.asarray(np.array([0x3bba0b68], np.uint32).view(np.float32))
    y = cp.asarray(np.array([0x3fa41441], np.uint32).view(np.float32))
    a = cp.empty(1, cp.float32); b = cp.empty(1, cp.float32)
    k((1,), (1,), (x, y, a, b))
    assert _bits(b)[0] == 0x3aad3d73     # glibc 2.39 powf on an FMA CPU
    assert _bits(a)[0] == 0x3aad3d74     # the separately rounded build


def test_classic_unit_calls_the_fma_powf_only():
    from woof.core.kernels import _EXTRA_HEADERS as KERNEL_HEADERS
    src = (ROOT / "woof/core/kernels/thompson_classic.cu").read_text()
    code = "\n".join(line.split("//")[0] for line in src.splitlines())
    import re
    assert not re.search(r"\bgfk_pow\(", code)
    assert re.search(r"\bgfk_pow_fma\(", code)
    assert "glibc_flt32_fma.cuh" in KERNEL_HEADERS["thompson_classic"]


@pytest.mark.gpu
def test_classic_thompson_replays_wrfs_column_at_the_seed():
    _cupy()
    if os.environ.get("GPUWM_WRF_EXACT") != "1":
        pytest.skip("run with GPUWM_WRF_EXACT=1")
    tool = ROOT / "tools" / "thompson_real_column_parity"
    for p in (str(ROOT), str(tool)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import cupy as xp
    from mp8_wrf_ulp import _State, _cols, _host
    from woof.core.microphysics import _apply_thompson
    z = np.load(FIXTURE)
    inp = {k: np.ascontiguousarray(z[f"col_{k}"], np.float32)
           for k in ("th", "p", "geop", "w") + SPECIES}
    state = _State(inp, xp)
    cfg = SimpleNamespace(mp_physics=8, no_mp_heating=0, mp_tend_lim=10.0,
                          thompson_version="wrf_461",
                          thompson_fork_snow_fall="blend")
    diag = _apply_thompson(state, cfg, float(z["dt"]), refl_10cm_due=False)
    xp.cuda.get_current_stream().synchronize()
    bad = {}
    for s in SPECIES:
        got = _cols(getattr(state, s)).view(np.uint32)
        want = z[f"wrf_{s}"].view(np.uint32)
        if (got != want).any():
            bad[s] = int((got != want).sum())
    t1d = _cols(state._scratch["mp_thompson_temperature"]).view(np.uint32)
    if (t1d != z["wrf_t1d"].view(np.uint32)).any():
        bad["t1d"] = int((t1d != z["wrf_t1d"].view(np.uint32)).sum())
    ppt = z["wrf_ppt"]
    rainncv = ((ppt[:, 0] + ppt[:, 1]).astype(np.float32) + ppt[:, 2]).astype(np.float32)
    rainncv = (rainncv + ppt[:, 3]).astype(np.float32)
    got = _host(diag.rainncv).ravel().view(np.uint32)
    if (got != rainncv.view(np.uint32)).any():
        bad["rainncv"] = int((got != rainncv.view(np.uint32)).sum())
    assert bad == {}, bad
