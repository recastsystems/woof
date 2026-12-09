"""The 59-level split column solve against the generic unfused column solve, on a card.

The split kernel (fast mode, 59 levels, unfused acoustic path) holds levels 0..41 of the forward sweep in shared
memory and 42..58 in registers, takes step 1 and the stage-3 average as template arguments, and writes the w
average in one pass. Each of the four variants (step 1 or later, with or without the average) is launched beside
``acoustic_column_solve_smem_v841`` on the same random column state, with specified-zone cells, cells past the
solve count, and implicit damping on the upper levels.

Strict numerics (``--fmad=false``): every output word must be equal (``==``, a signed zero equal to the other
zero), which proves the same operations in the same order. Fast numerics (``--fmad=true``, how fast mode compiles
it): the compiler contracts multiply-adds differently in the two kernels, so words may differ in the last places;
the check bounds the difference (relative to the field's largest magnitude) and requires every value finite.
"""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

cp = pytest.importorskip("cupy")

#: Largest |split - generic| / max|generic| accepted under fast numerics (contraction differences only).
FAST_RELATIVE_BOUND = 1e-4


def _device_ok() -> bool:
    try:
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _run(mode: str, step: int, write_avg: int):
    from woof.hex import cuda_acoustic_fast_v841 as ac
    from woof.hex import numerics
    from woof.hex.cuda_backend.runtime import KernelCache

    cache = KernelCache(base_options=numerics.kernel_base(mode))
    nlev, ncells = 59, 4099
    rng = np.random.default_rng(1000 + 10 * step + write_avg)

    def f(*shape, lo=-1.0, hi=1.0):
        return cp.asarray(rng.uniform(lo, hi, size=shape).astype(np.float32))

    zz = f(nlev, ncells, lo=0.8, hi=1.2)
    rho_zz = f(nlev, ncells, lo=0.5, hi=1.3)
    fzm = f(nlev + 1, lo=0.3, hi=0.7)
    fzp = f(nlev + 1, lo=0.3, hi=0.7)
    rdzw = f(nlev, lo=1e-3, hi=2e-3)
    dss_h = np.zeros((nlev, ncells), np.float32)
    dss_h[48:, :] = rng.uniform(0.0, 0.2, size=(nlev - 48, ncells)).astype(np.float32)
    dss_h[52, ::7] = 0.0
    dss = cp.asarray(dss_h)
    w = f(nlev + 1, ncells)
    rw = f(nlev + 1, ncells)
    rw_save = f(nlev + 1, ncells)
    tend_rw = f(nlev + 1, ncells)
    rsts = f(nlev, ncells, 2)
    cofwr, cofwz, cofwt = f(nlev + 1, ncells), f(nlev + 1, ncells), f(nlev + 1, ncells)
    coftz = f(nlev + 1, ncells)
    cofrz = f(nlev, lo=1e-3, hi=2e-3)
    a_tri = f(nlev + 1, ncells, lo=-0.1, hi=0.1)
    alpha_tri = f(nlev + 1, ncells, lo=0.8, hi=1.2)
    gamma_tri = f(nlev + 1, ncells, lo=-0.1, hi=0.1)
    etp, etm, ewp, ewm = (f(nlev + 1, lo=0.2, hi=0.8) for _ in range(4))
    rt_in = f(nlev, ncells)
    spec_h = np.zeros(ncells, np.float32)
    spec_h[::13] = 1.0
    spec = cp.asarray(spec_h)
    n_solve = ncells - 37
    tend_rho, tend_rt = f(nlev, ncells), f(nlev, ncells)
    k_dss_min = 48
    dts = np.float32(3.0)

    start_rw = f(nlev + 1, ncells)
    start_rho = f(nlev, ncells)
    start_ww = f(nlev + 1, ncells)
    outs = []
    for split in (False, True):
        rw_p, rho_pp, ww_avg = start_rw.copy(), start_rho.copy(), start_ww.copy()
        rt_out = cp.full((nlev, ncells), np.float32(7.0))
        block = 64
        grid = ((ncells + block - 1) // block,)
        common = (zz, rho_zz, fzm, fzp, rdzw, dss, w, rw, rw_save, tend_rw, rsts,
                  cofwr, cofwz, coftz, cofwt, cofrz, a_tri, alpha_tri, gamma_tri, etp, etm, ewp, ewm,
                  rt_in, np.int32(1), np.int32(n_solve), spec, tend_rho, tend_rt, rw_p, rho_pp, rt_out, ww_avg)
        if split:
            suffix = "avg" if write_avg else "noavg"
            name = f"acoustic_column_solve_l59_{'s1' if step == 1 else 'sn'}_{suffix}"
            k = cache.raw_kernel(name, ac._FAST_ACOUSTIC_L59_SPLIT_SOURCE, module_key=ac.L59_SPLIT_MODULE_KEY)
            k(grid, (block,), (np.int32(ncells), np.int32(k_dss_min), dts, *common),
              shared_mem=ac.L59_K_SPLIT * block * 4)
        else:
            k = cache.raw_kernel("acoustic_column_solve_smem_v841", ac._FAST_ACOUSTIC_SOURCE, module_key=ac.MODULE_KEY)
            k(grid, (block,), (np.int32(nlev), np.int32(ncells), np.int32(step), np.int32(write_avg),
                               np.int32(k_dss_min), dts, *common), shared_mem=(nlev + 1) * block * 4)
        cp.cuda.get_current_stream().synchronize()
        outs.append(tuple(cp.asnumpy(a) for a in (rw_p, rho_pp, rt_out, ww_avg)))
    report = {}
    for name, generic, split in zip(("rw_p", "rho_pp", "rtheta_pp_out", "ww_avg"), *outs):
        assert np.isfinite(generic).all() and np.isfinite(split).all(), name
        scale = float(np.max(np.abs(generic))) or 1.0
        report[name] = (int(np.count_nonzero(generic != split)), generic.size,
                        float(np.max(np.abs(split.astype(np.float64) - generic))) / scale)
    return report


@pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("write_avg", [0, 1])
def test_l59_split_matches_generic_column_solve(step, write_avg):
    report = _run("strict", step, write_avg)
    for name, (differ, size, _rel) in report.items():
        assert differ == 0, f"strict: {name}: {differ} of {size} words differ (step {step}, avg {write_avg})"


@pytest.mark.skipif(not _device_ok(), reason="needs a CUDA device")
@pytest.mark.parametrize("step", [1, 3])
@pytest.mark.parametrize("write_avg", [0, 1])
def test_l59_split_fast_numerics_within_contraction_bound(step, write_avg):
    report = _run("fast", step, write_avg)
    for name, (_differ, _size, rel) in report.items():
        assert rel <= FAST_RELATIVE_BOUND, f"fast: {name}: relative difference {rel:.3e} (step {step}, avg {write_avg})"
