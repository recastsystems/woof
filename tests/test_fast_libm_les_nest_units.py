"""The 3.0.12 additions to the two fast-libm switches (experimental, opt-in, value-changing).

``WOOF_REGIONAL_FAST_LIBM``: the third acoustic Rayleigh ``sinf`` (advance_w_phi_msf_fast), the upper-level
wind limiter's ``gfk_pow`` and the nest edge's binary64 mp8 -> mp18 number diagnosis.
``WOOF_REGIONAL_LES_FAST_LIBM``: the closure units' fixed 0.5 and 1.5 powers as square roots.
On by default since 3.0.20 (tests/test_binary32_default.py); off, every unit's source is the ordinary one; strict
numerics refuses both.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from woof.core import kernels as kernel_loader
from woof.core import regional_speed as rs


def _clear_env(monkeypatch, *, mode="fast"):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", mode)
    for var in (rs.MASTER_ENV, *rs.ALL_SUBSWITCH_ENVS, rs.LES_FAST_LIBM_ENV,
                "GPUWM_WRF_EXACT"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")       # both switches are on by default: here each is set by name


_UNITS = ("acoustic", "upper_wind_limiter", "nest_microphysics", "smag2d")


def test_off_every_unit_is_the_ordinary_source(monkeypatch):
    _clear_env(monkeypatch)
    plain = {unit: kernel_loader.module_source(unit) for unit in _UNITS}
    assert plain["acoustic"].count("sinf(__fdiv_rn(1.5707963267948966f * (hk - hbot), zdamp))") == 1
    assert "gfk_pow(2.0f, " in plain["upper_wind_limiter"]
    assert "#define gfk_pow powf" not in plain["upper_wind_limiter"]
    assert ", 0.25)" in plain["nest_microphysics"] and "double" in plain["nest_microphysics"]
    assert "gfk_pow(tketmp, 1.5f)" in plain["smag2d"] and "gpuwm_les_pow" not in plain["smag2d"]
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "0")
    monkeypatch.setenv(rs.LES_FAST_LIBM_ENV, "0")
    assert {unit: kernel_loader.module_source(unit) for unit in _UNITS} == plain


def test_fast_libm_takes_every_rayleigh_sinf(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    src = kernel_loader.module_source("acoustic")
    assert src.count("real sn = __sinf(1.5707963267948966f * (hk - hbot) / zdamp);") == 2
    assert src.count("real sn = __sinf(__fdiv_rn(1.5707963267948966f * (hk - hbot), zdamp));") == 1
    assert src.count("real sn = __sinf((phk - ph_bot) * damp_scale);") == 1
    assert "real sn = sinf(" not in src


def test_acoustic_rewrite_refuses_a_moved_anchor():
    source = (rs._ACOUSTIC_SINF_ANCHOR + "\n") * 2
    with pytest.raises(RuntimeError, match="advance_w_phi_msf_fast"):
        rs.rewrite_acoustic_fast_libm(source)


def test_fast_libm_takes_the_upper_wind_limiter(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    src = kernel_loader.module_source("upper_wind_limiter")
    assert "#define gfk_pow powf" in src
    assert src.index("#define gfk_pow powf") < src.index("void upper_wind_limiter(")
    assert kernel_loader._manifest_module_key("k:upper_wind_limiter",
                                              "upper_wind_limiter").endswith(":fwd_speed_libm")


def test_fast_libm_takes_the_nest_edge_from_its_binary32_module(monkeypatch):
    from woof.core import kernels, microphysics_transition as mt
    seen = []
    monkeypatch.setattr(kernels, "get_kernel", lambda name, func: seen.append((name, func)) or "plain")
    monkeypatch.setattr(mt, "_fast_edge_module",
                        lambda defines: seen.append(("fast", defines)) or SimpleNamespace(get_function=lambda f: "fast"))
    _clear_env(monkeypatch)
    assert mt._nssl2_edge_kernel("k", 0.5e9)[0] == "plain"
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    assert mt._nssl2_edge_kernel("k", 0.5e9)[0] == "fast"
    assert seen == [("nest_microphysics", "k"), ("fast", ())]
    src = mt.fast_edge_source()
    assert not re.search(r"double", src)
    assert src.count("nmp_qroot(") == 5          # four calls and the definition
    assert "typedef float nmp_real;" in src
    assert "fminf(intercept_number, maximum_number)" in src


def test_les_fast_libm_square_roots_only_under_its_own_switch(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.MASTER_ENV, "1")
    src = kernel_loader.module_source("smag2d")
    assert "gpuwm_les_pow" not in src                # GPUWM_FWD_SPEED leaves the closure alone
    monkeypatch.setenv(rs.LES_FAST_LIBM_ENV, "1")
    for unit in sorted(rs.LES_FAST_LIBM_MODULES):
        src = kernel_loader.module_source(unit)
        assert "#define gfk_pow gpuwm_les_pow" in src, unit
        assert "{ return y == 0.5f ? sqrtf(x) : (y == 1.5f ? x * sqrtf(x) : powf(x, y)); }" in src
        assert src.index("#define gfk_pow gpuwm_les_pow") < src.index("__global__")
    assert "gfk_pow(tketmp, 1.5f)" in kernel_loader.module_source("smag2d")   # the unit text is unchanged


@pytest.mark.parametrize("env", [rs.FAST_LIBM_ENV, rs.LES_FAST_LIBM_ENV])
def test_strict_numerics_refuses_both_switches(monkeypatch, env):
    _clear_env(monkeypatch, mode="strict")
    monkeypatch.setenv(env, "1")
    unit = "smag2d" if env == rs.LES_FAST_LIBM_ENV else "upper_wind_limiter"
    with pytest.raises(ValueError, match="strict"):
        kernel_loader.module_source(unit)


@pytest.mark.parametrize("unit", ["upper_wind_limiter", "nest_microphysics"])
def test_fast_units_compile_with_no_binary64_arithmetic(monkeypatch, unit):
    pytest.importorskip("cupy")
    from woof.core import microphysics_transition as mt
    from woof.nvrtc_cache_key import compile_program

    def f64_ops(src):
        ptx = compile_program(src, ("-std=c++17", "-arch=compute_120"),
                              name=f"{unit}.cu", target="ptx")
        ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
        ops = re.findall(r"^\s*(?:@%p\d+\s+)?([a-z]+(?:\.[a-z0-9]+)*)\s", ptx, re.M)
        return [o for o in ops if ".f64" in o and not o.startswith(("ld.", "st.", "mov."))]

    _clear_env(monkeypatch)
    assert f64_ops(kernel_loader.module_source(unit))      # the ordinary unit computes in binary64
    if unit == "nest_microphysics":
        assert f64_ops(mt.fast_edge_source()) == []
    else:
        monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
        assert f64_ops(kernel_loader.module_source(unit)) == []
