"""One-card finite-difference against adjoint checks (fast engine inner-loop operators).

Runs only when a CUDA card is visible and WOOF_RDA_TEST_INIT_NC names a regional
MPAS init.nc (a small real 3 km region is enough; 30,120 cells x 59 levels uses
under 1 GiB). Skipped on CPU-only hosts.

The trajectory and reflectivity checks compare an FP32 adjoint with an FP32 central
difference (eps = 1e-3), so agreement is bounded by FP32 round-off in the difference,
not by the adjoint; the bounds below are set from that, with headroom over the
values measured on an RTX 5090 (1.2e-3 and 5.1e-4).
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def _gpu_or_skip():
    cp = pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no CUDA device")
    except Exception as exc:  # no driver / no device
        pytest.skip(f"no CUDA device ({exc})")
    return cp


def _init_nc_or_skip() -> Path:
    p = os.environ.get("WOOF_RDA_TEST_INIT_NC", "")
    if not p or not Path(p).is_file():
        pytest.skip("set WOOF_RDA_TEST_INIT_NC to a regional MPAS init.nc")
    return Path(p)


def test_fast_dycore_b_and_balance_adjoints_on_real_mesh():
    _gpu_or_skip()
    init_nc = _init_nc_or_skip()
    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, verify_all_dyn_adjoints

    geom = MpasGpuGeometry.from_mpas_nc(str(init_nc))
    r = verify_all_dyn_adjoints(geom)
    assert r["err_B_sym"] < 1e-5
    assert r["err_cont_adj"] < 1e-5
    assert r["traj_judged"] and r["err_traj_3step"] < 1e-2


def test_fast_tempo_reflectivity_adjoint_against_finite_difference():
    _gpu_or_skip()
    from woof_rda.engines.fast.tempo_refl_gpu import verify_tempo_grad_dot_test

    r = verify_tempo_grad_dot_test(65536)
    assert r["judged"] and r["rel_err"] < 1e-2, r
