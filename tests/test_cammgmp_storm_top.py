"""CAM 5.1 microphysics (mp_physics = 11) at a cold storm top, in the arithmetic a default run has.

THE BREAKAGE THIS PREVENTS: a 3 km forecast from HRRR stopped after 46 steps.  WRF writes the immersion freezing of
droplets as the drop number times exp(0.66 * (273.15 - T)), divided at the end by the slope to the sixth power.  At
199 K the exponential is 2e21.  WRF does this in REAL*8; a default run compiles the scheme in binary32, where the product
is infinite before the division, and two levels of the column came back as NaN.

The column is the one that stopped that run (19 May 2025, 20:15Z, central Oklahoma).  Its answers are native WRF
4.8.0's: phys/module_mp_cammgmp_driver.F through tools/cammgmp_wrf461_oracle, linked to an unmodified serial build.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from conftest import requires_gpu

import _cammgmp_host as host

COLUMN = Path(__file__).resolve().parent / "data" / "cammgmp_cold_storm_top_column.npz"


def _column():
    with np.load(COLUMN) as data:
        d = {name: data[name] for name in data.files}
    part = lambda head: {n[len(head):]: v for n, v in d.items() if n.startswith(head)}
    return part("in_"), part("pre_"), part("wrf_"), float(d["dt"]), int(d["itimestep"])


def _close(got, wrf):
    """Within binary32's rounding of WRF: 2e-3 K, and a thousandth of the column's largest amount and number."""
    for name in ("th", "qv", "qc", "qi", "qs", "qr", "nc", "ni", "ns", "nr"):
        assert np.isfinite(got[name]).all(), f"{name} is not finite at levels {np.flatnonzero(~np.isfinite(got[name]))}"
        gap = np.abs(got[name].astype(float) - wrf[name]).max()
        assert gap <= (2e-3 if name == "th" else 1e-3 * np.abs(wrf[name]).max()), f"{name}: {gap}"


@pytest.mark.skipif(host.compiler() is None, reason="needs g++")
def test_the_default_runs_arithmetic_gives_wrfs_storm_top(tmp_path):
    inputs, inout, wrf, dt, step = _column()
    assert inputs["t_phy"].min() < 200.0 and inout["qc"][inputs["t_phy"] < 200.0].max() > 0.0
    _close(host.run_column(tmp_path, inputs, inout, dt=dt, itimestep=step, default_numerics=True), wrf)


@pytest.mark.skipif(host.compiler() is None, reason="needs g++")
def test_strict_numerics_gives_wrfs_words(tmp_path):
    inputs, inout, wrf, dt, step = _column()
    got = host.run_column(tmp_path, inputs, inout, dt=dt, itimestep=step, default_numerics=False)
    for name, expected in wrf.items():
        assert np.array_equal(got[name].view(np.uint32), expected.ravel().view(np.uint32)), name


@requires_gpu
def test_the_card_gives_wrfs_storm_top_on_a_default_run(monkeypatch):
    import cupy as cp

    from woof import fp32, numerics
    from woof.core import cammgmp, kernels, regional_speed as rs
    # The default also weighs a layer without its rain and snow, which WRF does not (1cb94db71ab): off here, so that
    # the comparison with WRF's words is of the arithmetic alone.
    monkeypatch.setitem(kernels._FAST_FIX_DEFINES, "cammgmp", ())
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setattr(fp32, "_HELD", [])
    for name in (fp32.ENV, "GPUWM_WRF_EXACT", "GPUWM_NUMERICS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "1")
    assert fp32.active()
    inputs, inout, wrf, dt, step = _column()
    shape = lambda v: cp.asarray(v.reshape((-1, 1, 1) if v.size > 1 else (1, 1)))
    out = {n: shape(v) for n, v in inout.items()}
    module = cammgmp._upload_estbl(cammgmp.load_module("cammgmp"))      # not the strict one this process may hold
    monkeypatch.setattr(cammgmp, "_module", lambda: module)
    cammgmp.cammgmp_step({n: shape(v) for n, v in inputs.items()}, out, dt=dt, itimestep=step, cu_coupled=False,
                         shcu_coupled=False, accum_mode=1.0e9, aitken_mode=3.0e8, coarse_mode=2.0e5)
    _close({n: cp.asnumpy(v).ravel() for n, v in out.items()}, wrf)
