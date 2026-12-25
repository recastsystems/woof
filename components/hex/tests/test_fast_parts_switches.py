"""The fast parts that move forecast values: each has its own switch, GPUWM_FWD_SPEED=1 turns all of them on (the doors
set it for a plain run since 0.7.15, turbo_controls.apply_fast_default), strict numerics refuses each by name, and in
a process no door has set up none of them runs.

WOOF_HEX_FAST_NATIVE_MATH: CUDA's binary32 elementary functions in the MPAS physics carriers
and the UGWP non-stationary drag. WOOF_HEX_MOVING_BUDGET_GPU: device-resident moving-column balance budgets. WOOF_HEX_FAST_GFS_FOLD: the gfs-sfcf stream's per-step fold in one binary32
kernel. CPU, with GPU members (marked) that hold the fold kernel to the default fold.
"""
from __future__ import annotations

import numpy as np
import pytest

from woof.hex import numerics, turbo_controls as tc

PARTS = {
    "WOOF_HEX_FAST_PHYSICS": tc.fast_physics_enabled,
    "WOOF_HEX_FAST_NATIVE_MATH": tc.fast_native_math_enabled,
    "WOOF_HEX_FAST_GFS_FOLD": tc.fast_gfs_fold_enabled,
    "WOOF_HEX_MOVING_BUDGET_GPU": tc.moving_budget_gpu_enabled,
}


@pytest.fixture
def fast_numerics(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    for name in (*PARTS, "GPUWM_FWD_SPEED"):
        monkeypatch.delenv(name, raising=False)


def test_nothing_set_runs_none_of_them(fast_numerics):
    assert not any(f() for f in PARTS.values())


def test_the_umbrella_turns_on_every_part_and_each_can_be_kept_off(fast_numerics, monkeypatch):
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert all(f() for f in PARTS.values())
    for name, f in PARTS.items():
        monkeypatch.setenv(name, "0")
        assert not f()
        monkeypatch.delenv(name)


def test_each_part_alone(fast_numerics, monkeypatch):
    for name, f in PARTS.items():
        monkeypatch.setenv(name, "1")
        assert f()
        assert not any(g() for other, g in PARTS.items() if other != name)
        monkeypatch.delenv(name)


def test_strict_numerics_refuses_each_by_name_and_runs_none_under_the_umbrella(monkeypatch):
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    for name, f in PARTS.items():
        monkeypatch.setenv(name, "1")
        with pytest.raises(ValueError, match=name):
            f()
        with pytest.raises(ValueError, match=name):
            tc.refuse_fast_parts_if_strict()
        monkeypatch.delenv(name)
    assert not any(f() for f in PARTS.values())


def test_the_strict_proof_environment_drops_them():
    env = {"WOOF_HEX_FAST_NATIVE_MATH": "1", "WOOF_HEX_FAST_GFS_FOLD": "1", "WOOF_HEX_MOVING_BUDGET_GPU": "1", "HOME": "/x"}
    assert tc.strict_proof_environment(env) == {"HOME": "/x"}


def test_the_carrier_math_binds_glibc_unless_the_part_is_on(fast_numerics, monkeypatch):
    from woof.hex.mpasphys import math_v842
    src = 'extern "C" __global__ void k(float* x) { x[0] = expf(x[0]) + sinf(x[1]); }'
    bound = math_v842.bind_common_carrier_math(src)
    assert "gfk_exp_fma(" in bound and "glibc_sinf(" in bound
    monkeypatch.setenv("WOOF_HEX_FAST_NATIVE_MATH", "1")
    assert math_v842.bind_common_carrier_math(src) == src


def test_the_ugwp_drag_binds_glibc_unless_the_part_is_on(fast_numerics, monkeypatch):
    from woof.hex.mpasphys import ugwp_ngw_v842 as ngw
    exact = ngw.shared_math_header()
    assert "gfk_exp(x)" in exact and "glibc_sinf(x)" in exact and "expf((x))" not in exact
    assert exact in ngw.cuda_source(55)
    monkeypatch.setenv("WOOF_HEX_FAST_NATIVE_MATH", "1")
    fast = ngw.shared_math_header()
    assert "#define ngw_exp(x) expf((x))" in fast and "#define ngw_pow(x,y) powf((x),(y))" in fast
    assert "gfk_" not in fast and "glibc_" not in fast
    assert fast in ngw.cuda_source(55)
    monkeypatch.setenv("WOOF_HEX_FAST_NATIVE_MATH", "0")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert ngw.shared_math_header() == exact


@pytest.mark.gpu
def test_the_binary32_fold_holds_the_default_folds_extremes_and_its_sums_to_float32_rounding(monkeypatch):
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no card")
    from woof.hex import gfs_history as G
    monkeypatch.setattr(numerics, "is_strict", lambda: False)
    monkeypatch.delenv("GPUWM_FWD_SPEED", raising=False)
    n = 163_842
    rng = np.random.default_rng(3)
    streams = {}
    for on in ("0", "1"):
        monkeypatch.setenv("WOOF_HEX_FAST_GFS_FOLD", on)
        s = G.GfsHistory(cp, n_cells=n)
        rng = np.random.default_rng(3)
        for step in range(10):
            fields = {}
            for row in s.rows:
                for src in row["sources"]:
                    if not (src.startswith("frame:") or src == "zgrid"):
                        fields.setdefault(src, cp.asarray(rng.normal(280.0, 20.0, n).astype(np.float32)))
            u10 = rng.normal(0, 8, n).astype(np.float32)
            v10 = rng.normal(0, 8, n).astype(np.float32)
            # Inject NaN in an extreme field on step 3 to test NaN propagation in max/min reductions
            if step == 3:
                for row in s.rows:
                    if row.get("kind") in ("max", "min"):
                        for src in row["sources"]:
                            if src in fields:
                                arr = cp.asnumpy(fields[src]).copy()
                                arr[7] = np.nan
                                fields[src] = cp.asarray(arr)
                                break
            fields["u10"] = cp.asarray(u10)
            fields["v10"] = cp.asarray(v10)
            fields["wind10m"] = cp.sqrt(fields["u10"] * fields["u10"] + fields["v10"] * fields["v10"])
            if step in (2, 6):
                for src in list(fields)[:12]:                              # NaN in averaged and extreme sources
                    if src not in ("u10", "v10", "wind10m"):
                        fields[src][100 + step:103 + step] = cp.nan
            s.update(fields, t_seconds=360.0 * (step + 1), dt_seconds=360.0)
        streams[on] = s
    ref, got = streams["0"], streams["1"]
    assert set(ref.ave) == set(got.ave) and set(ref.ext) == set(got.ext)
    assert set(ref.wind_at_max) == set(got.wind_at_max) == {"u10m_max", "v10m_max"}
    for name in ref.ext:
        a, b = cp.asnumpy(ref.ext[name]), cp.asnumpy(got.ext[name])
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        if name == "wind10m_max":
            np.testing.assert_allclose(b, a, rtol=2e-7, atol=0)
        else:
            assert np.array_equal(a, b, equal_nan=True), name
    # Compare wind_at_max (u10m_max, v10m_max) to catch component-swap mutations (e.g., umax[i] = v)
    assert set(ref.wind_at_max) == set(got.wind_at_max) and len(ref.wind_at_max) >= 2
    for name in ref.wind_at_max:
        a, b = cp.asnumpy(ref.wind_at_max[name]), cp.asnumpy(got.wind_at_max[name])
        np.testing.assert_array_equal(b, a)
    for name in ref.ave:
        a, b = cp.asnumpy(ref.ave[name]), cp.asnumpy(got.ave[name]).astype(np.float64)
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        np.testing.assert_allclose(b, a, rtol=1e-6)


def test_strict_numerics_refuses_umbrella_for_every_fast_part(monkeypatch):
    """Catches mutation where _fast_part returns fwd_speed_enabled() without checking numerics.is_strict()."""
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    for name in PARTS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert not any(f() for f in PARTS.values())


def test_ugwp_shared_math_header_honours_fast_native_math_switch(fast_numerics, monkeypatch):
    from woof.hex.mpasphys import ugwp_ngw_v842
    default_hdr = ugwp_ngw_v842.shared_math_header()
    assert "#define ngw_exp(x) expf((x))" not in default_hdr
    monkeypatch.setenv("WOOF_HEX_FAST_NATIVE_MATH", "1")
    fast_hdr = ugwp_ngw_v842.shared_math_header()
    assert "#define ngw_exp(x) expf((x))" in fast_hdr
    assert "#define ngw_pow(x,y) powf((x),(y))" in fast_hdr


@pytest.mark.parametrize("switch", sorted(PARTS))
def test_doors_and_drivers_refuse_each_fast_part_alone_under_strict(switch, monkeypatch):
    """REVIEW 1: asking for any single fast-part switch under strict numerics must be refused at the doors
    and same-host/x4 drivers before step 0, naming the offending switch."""
    from pathlib import Path
    from types import SimpleNamespace
    from woof.hex import forecast_door
    from woof.hex.drivers import samehost_forecast_v841, run_cuda_v841_full_physics_x4

    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    for name in (*PARTS, "GPUWM_FWD_SPEED", "WOOF_HEX_FAST_DYCORE", "WOOF_HEX_FAST_IO", "WOOF_HEX_WARM_PARENT_INCLUDES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(switch, "1")

    # 1. samehost_forecast_v841.request_options refuses before touching CUDA
    monkeypatch.setattr(samehost_forecast_v841, "device_list", lambda s: [0, 1])
    with pytest.raises(ValueError, match=switch):
        samehost_forecast_v841.request_options(SimpleNamespace(samehost_devices="0,1"), SimpleNamespace())

    # 2. run_cuda_v841_full_physics_x4.main refuses before host prep
    monkeypatch.setattr(run_cuda_v841_full_physics_x4, "parse_args", lambda argv=None: SimpleNamespace())
    with pytest.raises(ValueError, match=switch):
        run_cuda_v841_full_physics_x4.main([])

    # 3. Both forecast_door sites call refuse_fast_parts_if_strict() unconditionally
    fd_src = Path(forecast_door.__file__).read_text(encoding="utf-8")
    assert "_tc_nat.refuse_fast_parts_if_strict()" in fd_src
    assert "_tc_fwd.refuse_fast_parts_if_strict()" in fd_src
    with pytest.raises(ValueError, match=switch):
        tc.refuse_fast_parts_if_strict()


def test_the_pinned_mynn_surface_layer_binds_glibc_unless_the_part_is_on():
    """sf_mynnsfc v6.0.0 (config_mynn_version='pinned'): the default text is the pinned composition byte for byte;
    the part changes only the four elementary-function names (the v6.1.0 default has its own fast-mode source)."""
    from woof.hex.mpasphys.rrfs import sf_mynnsfc_v600 as v600
    default = v600.cuda_source()
    names = [("SL_LOG", "mynn_glibc_logf", "logf"), ("SL_EXP", "mynn_glibc_expf", "expf"),
             ("SL_POW", "mynn_glibc_powf", "powf"), ("SL_ATAN", "glibc_atanf", "atanf")]
    head = "typedef float real;\n" + "".join(f"#define {m} {exact}\n" for m, exact, _ in names)
    assert default.startswith(head + "#define SL_SQRT __fsqrt_rn\n")
    native = v600.cuda_source(native_math=True)
    want = default
    for macro, exact, fast in names:
        want = want.replace(f"#define {macro} {exact}\n", f"#define {macro} {fast}\n", 1)
    assert native == want != default
    assert v600.cuda_source(corrections=("SF1",), native_math=True) != v600.cuda_source(corrections=("SF1",))


def test_a_plain_run_sums_the_moving_budgets_on_the_card_and_the_guide_says_so(fast_numerics, monkeypatch):
    """docs/moving-nest.md gave WOOF_HEX_MOVING_BUDGET_GPU the default 0 (the host sums) after the doors' fast
    default had turned it on for every plain run; strict numerics keeps the host sums."""
    import os
    import re
    from pathlib import Path

    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items()
                                        if k not in ("WOOF_HEX_FAST_DEFAULT", "WOOF_HEX_NUMERICS", "GPUWM_NUMERICS",
                                                     "GPUWM_WRF_EXACT")})
    assert tc.apply_fast_default("hrrrv5")
    assert tc.moving_budget_gpu_enabled()
    monkeypatch.setattr(numerics, "is_strict", lambda: True)
    os.environ.pop("WOOF_HEX_MOVING_BUDGET_GPU", None)
    assert not tc.moving_budget_gpu_enabled()
    page = (Path(__file__).resolve().parents[1] / "docs" / "moving-nest.md").read_text(encoding="utf-8")
    row = re.search(r"^\| `WOOF_HEX_MOVING_BUDGET_GPU` \| ([^|]*) \|", page, re.M)
    assert row is not None and row.group(1).startswith("on") and "strict" in row.group(1)
