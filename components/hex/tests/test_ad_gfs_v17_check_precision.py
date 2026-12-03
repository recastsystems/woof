# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 doors' --check-precision word and the binary64 kernel generator, without a card.

THE BREAKAGE THIS PREVENTS: the generator's cache default was a directory of the machine it was written on, made on
first use and written into CUPY_CACHE_DIR; and the word is read only by the gfs_v17 window, so on every other route
it has to be refused, not ignored."""
from __future__ import annotations

import argparse
import os

import pytest

from woof.hex.ad import f64_kernel_gen as K


def test_the_binary64_kernel_cache_names_no_machine_and_leaves_the_process_cache_alone(monkeypatch, tmp_path):
    assert K.F64_CUPY_CACHE_DIR is None
    monkeypatch.setenv("CUPY_CACHE_DIR", str(tmp_path / "mine"))
    assert K._ensure_f64_cache_dir(None) == tmp_path / "mine"
    assert os.environ["CUPY_CACHE_DIR"] == str(tmp_path / "mine") and not (tmp_path / "mine").exists()
    monkeypatch.delenv("CUPY_CACHE_DIR")
    assert K._ensure_f64_cache_dir(None).parts[-2:] == (".cupy", "kernel_cache") and "CUPY_CACHE_DIR" not in os.environ
    # a directory the caller names is made and used
    named = K._ensure_f64_cache_dir(tmp_path / "named")
    assert named.is_dir() and os.environ["CUPY_CACHE_DIR"] == str(named)
    monkeypatch.delenv("CUPY_CACHE_DIR")


def test_no_shipped_default_of_the_generator_is_an_absolute_path():
    text = open(K.__file__, encoding="utf-8").read()
    for top in ("work", "home", "root", "tmp"):
        word = chr(34) + "/" + top + "/"          # a quoted path under one of these roots
        assert word not in text, word


def test_every_shipped_kernel_unit_transforms_to_binary64_with_no_binary32_word_left():
    out = K.run_self_check(compile_gpu=False)
    assert out["pass"], out
    assert out["units"] == len(K.SHIPPED_CUDA_MODULES) >= 21 and out["leftover_hazards"] == 0 and not out["failed"]
    assert out["kernels"] >= 250


def test_check_precision_is_a_word_of_the_gfs_v17_window_only():
    from woof.hex import ad_doors as D
    args = argparse.Namespace(suite="hrrrv5", ad_backend="plan", reverse=None, proof=False, check_precision="f64")
    with pytest.raises(D.AdDoorError, match="--check-precision is a word of the gfs_v17 window"):
        D.gfs_v17_window(args, "sensitivity")
    args.check_precision = "f32"
    assert D.gfs_v17_window(args, "sensitivity") is None


def test_f64_transform_rewrites_cuda_f32_intrinsics_and_w_filter_to_pure_binary64():
    import numpy as np
    from woof.hex import cuda_horizontal_v841 as H
    from woof.hex.ad import f64_comparison as F64

    src = 'extern "C" __global__ void k(float* x){ x[0] = __fadd_rn(__sinf(x[0]), __saturatef(1.0f)); }'
    f64_src, audit = K.transform_f32_to_f64(src, strict_audit=True)
    assert not audit.leftover_hazards
    for tok in ("__fadd_rn", "__sinf", "__saturatef", "float"):
        assert tok not in f64_src

    horiz_src, horiz_audit = K.transform_f32_to_f64(H._CUDA_SOURCE, strict_audit=True)
    assert not horiz_audit.leftover_hazards
    assert "WFilterFactor64" in horiz_src
    assert "__float_as_int" not in horiz_src and "__int_as_float" not in horiz_src

    # same_model_parity rejects non-finite (Inf as well as NaN) in either reference or binary64 state
    z = {k: np.zeros((2, 2)) for k in ("rho", "rho_theta", "rho_u", "rho_w", "scalars")}
    z_inf = dict(z)
    z_inf["rho_u"] = np.array([[np.inf, 0.0], [0.0, 0.0]])
    with pytest.raises(FloatingPointError):
        F64.same_model_parity(z, z_inf, 1.0, 1.0)
    with pytest.raises(FloatingPointError):
        F64.same_model_parity(z_inf, z, 1.0, 1.0)

    # Rounding-mode f32 intrinsics and erff/erfcf are rewritten & audited; comment-only __global__ does not pass
    src2 = 'extern "C" __global__ void k(float* x){ x[0] = __fadd_rz(erff(x[0]), __fmul_ru(erfcf(x[0]), 2.0f)); }'
    f64_src2, audit2 = K.transform_f32_to_f64(src2, strict_audit=True)
    assert not audit2.leftover_hazards
    for tok in ("__fadd_rz", "__fmul_ru", "erff", "erfcf", "float"):
        assert tok not in f64_src2

    # Step-0 state fingerprint distinguishes omitted time_seconds from explicit 0.0
    z_t0 = {**z, "time_seconds": 0.0}
    assert F64.F64ComparisonShadow._state_fingerprint(z) != F64.F64ComparisonShadow._state_fingerprint(z_t0)

    # F64KernelCache(cache_dir=None) preserves absent CUPY_CACHE_DIR
    import os
    old_env = os.environ.pop("CUPY_CACHE_DIR", None)
    try:
        kc = K.F64KernelCache(cache_dir=None)
        assert kc._cache_dir_arg is None and "CUPY_CACHE_DIR" not in os.environ
    finally:
        if old_env is not None:
            os.environ["CUPY_CACHE_DIR"] = old_env


