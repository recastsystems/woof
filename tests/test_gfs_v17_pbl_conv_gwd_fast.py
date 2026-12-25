"""CPU unit tests for Fast PBL, convection and drag: Blackwell sm_120/sm_103 Pure-FP32 Zero-Spill &
Active-Column Compaction for SATMEDMF (PBL), SAMF (Deep/Shallow), and UGWP v1 (GSL Drag).

NOTE: Zero ``cupy`` imports in this module so ``tests/conftest.py`` keeps every test
in the CPU (``-m "not gpu"``) lane and ``test_gpu_marker_discipline.py`` passes.
GPU parity / CUDA-Graph tests live in ``tests/test_gfs_v17_pbl_conv_gwd_fast_gpu.py``.
"""
from __future__ import annotations

import ctypes
import glob
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.core import gfs_v17_pbl_conv_gwd_fast as t16
from woof.core import samf_ccpp as sc
from woof.core import satmedmf

_KDIR = Path(t16.__file__).resolve().parent / "kernels"

_T16_ENV_VARS = (
    "GPUWM_FWD_SPEED",
    "WOOF_GFS_V17_FAST_FORWARD",
    "WOOF_T16_DISABLE_PBL",
    "WOOF_T16_DISABLE_SAMF",
    "WOOF_T16_DISABLE_UGWP",
    "GPUWM_NUMERICS",
)


def _clear_env(monkeypatch):
    for k in _T16_ENV_VARS:
        monkeypatch.delenv(k, raising=False)


def test_env_guards_default_off_and_strict_refusal(monkeypatch):
    _clear_env(monkeypatch)
    assert t16.use_fwd_speed_pbl_conv_gwd("fast") is False
    assert t16.use_t16_satmedmf("fast") is False
    assert t16.use_t16_samf("fast") is False
    assert t16.use_t16_ugwp_psl("fast") is False
    assert t16.use_fwd_speed_pbl_conv_gwd("strict") is False

    # Explicit 0 or non-"1" strings -> OFF (strict literal "1" contract)
    for off_val in ("0", " 1 ", "true", "yes", "on"):
        monkeypatch.setenv("GPUWM_FWD_SPEED", off_val)
        assert t16.use_fwd_speed_pbl_conv_gwd("fast") is False
        assert t16.use_t16_satmedmf("fast") is False
        assert t16.use_t16_samf("fast") is False
        assert t16.use_t16_ugwp_psl("fast") is False

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert t16.use_fwd_speed_pbl_conv_gwd("fast") is True
    assert t16.use_t16_satmedmf("fast") is True
    assert t16.use_t16_samf("fast") is True
    assert t16.use_t16_ugwp_psl("fast") is True

    monkeypatch.setenv("WOOF_T16_DISABLE_PBL", "1")
    assert t16.use_t16_satmedmf("fast") is False
    assert t16.use_t16_samf("fast") is True
    assert t16.use_t16_ugwp_psl("fast") is True
    monkeypatch.delenv("WOOF_T16_DISABLE_PBL")

    monkeypatch.setenv("WOOF_T16_DISABLE_SAMF", "1")
    assert t16.use_t16_samf("fast") is False
    assert t16.use_t16_satmedmf("fast") is True
    monkeypatch.delenv("WOOF_T16_DISABLE_SAMF")

    monkeypatch.setenv("WOOF_T16_DISABLE_UGWP", "1")
    assert t16.use_t16_ugwp_psl("fast") is False
    assert t16.use_t16_samf("fast") is True
    monkeypatch.delenv("WOOF_T16_DISABLE_UGWP")

    monkeypatch.setenv("WOOF_GFS_V17_FAST_FORWARD", "0")
    assert t16.use_fwd_speed_pbl_conv_gwd("fast") is False
    monkeypatch.delenv("WOOF_GFS_V17_FAST_FORWARD")

    with pytest.raises(ValueError, match="strict"):
        t16.use_fwd_speed_pbl_conv_gwd("strict")
    with pytest.raises(ValueError, match="strict"):
        t16.use_t16_satmedmf("strict")
    with pytest.raises(ValueError, match="strict"):
        t16.use_t16_samf("strict")
    with pytest.raises(ValueError, match="strict"):
        t16.use_t16_ugwp_psl("strict")


def test_suffix_f32_lits_edge_cases():
    assert t16._suffix_f32_lits("double x = 1.0 + 2.5e-8 + .25 + 1e10 + 3.0f;") == (
        "double x = 1.0f + 2.5e-8f + .25f + 1e10f + 3.0f;"
    )
    assert t16._suffix_f32_lits("q1[k] = t0c + e2 + x1e2;") == "q1[k] = t0c + e2 + x1e2;"
    hex_out = t16._suffix_f32_lits("const float a = 0x1.8p+1;")
    assert "np.float32" not in hex_out
    assert hex_out.endswith("f;")
    assert abs(float(hex_out.split("=")[1].strip().rstrip(";f")) - 3.0) < 1e-6


def test_source_builders_succeed_and_anchors_fail_closed():
    sat_src = t16.build_satmedmf_gfs_pool_f32_fast_source()
    assert "satmedmf_gfs_pool_f32_t16" in sat_src
    assert "np.float32" not in sat_src
    assert re.search(r"\bdouble\b", sat_src) is None
    assert "nz_tr_mask" in sat_src
    assert "q_diff_1" in sat_src
    assert "if (top + words > capacity) __trap();" in sat_src
    assert "a > 0.0f ? sqrtf(a) : 0.0f" in sat_src

    deep_src, sdeep, wpw_d = t16.build_samf_compact_f32_source(
        _KDIR / "samf_deep_ccpp.cuh", _KDIR / "samf_deep_ccpp.json", 55, 11, 8, deep=True
    )
    shal_src, sshal, wpw_s = t16.build_samf_compact_f32_source(
        _KDIR / "samf_shal_ccpp.cuh", _KDIR / "samf_shal_ccpp.json", 55, 11, 8, deep=False
    )
    assert sdeep["kernel"] + "_compact" in deep_src
    assert sshal["kernel"] + "_compact" in shal_src
    assert "np.float32" not in deep_src and "np.float32" not in shal_src
    assert re.search(r"\bdouble\b", deep_src) is None
    assert re.search(r"\bdouble\b", shal_src) is None
    assert "const int k_top = samf_imin(kmax, km);" in t16._SAMF_COMPACT_HELPERS_SRC
    assert "kbm[0] = samf_imin(samf_imin(kbm[0], kmax[0]), km);" in shal_src
    assert wpw_d > 0 and wpw_d % 256 == 0
    assert wpw_s > 0 and wpw_s % 256 == 0

    ugwp_src = t16._ugwp_psl_compact_source()
    assert "gfs_drag_suite_psl_compact" in ugwp_src
    assert "gfs_ugwp_reset_i32" in ugwp_src
    assert "gfs_ugwp_build_oro_list_f32" in ugwp_src
    assert "gfs_ugwp_psl_init_pool_out_f32" in ugwp_src
    assert "if (kbmax > km) kbmax = km;" in ugwp_src
    assert "need_fallback" in ugwp_src
    assert "isfinite(dxc)" in ugwp_src
    assert "roundf(" in ugwp_src
    assert "np.float32" not in ugwp_src

    # Fail-closed anchor helpers: reject BOTH missing (0) AND duplicate (2) matches!
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        t16._must_replace("abc", "missing_anchor", "x", "unit_test_missing")
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        t16._must_replace("dup dup", "dup", "x", "unit_test_dup")
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        t16._must_sub("abc", r"missing_\d+", "x", "unit_test_regex_missing")
    with pytest.raises(RuntimeError, match="anchor mismatch"):
        t16._must_sub("a1 a2", r"a\d", "x", "unit_test_regex_dup")


@pytest.mark.parametrize("km,ntrac", [(28, 4), (55, 10), (64, 10), (127, 15), (131, 10), (262, 10)])
def test_capacity_and_samf_workspace_invariants(km, ntrac):
    cap_t16 = t16.satmedmf_f32_fast_capacity(km, ntrac)
    cap_base = satmedmf.workspace_capacity(km, ntrac)
    exact_peak = (67 + 4 * ntrac) * km - ntrac - 9
    assert cap_t16 >= exact_peak + 128
    assert cap_t16 < cap_base
    # 4-byte float vs 8-byte df32 -> > 2.5x smaller per-worker byte footprint
    assert cap_t16 * 4 * 2.5 < cap_base * 8

    env = dict(im=1, km=km, nn=11, ntr=8, ntc=0)
    for fn in ("samf_deep_ccpp.json", "samf_shal_ccpp.json"):
        side = json.loads((_KDIR / fn).read_text(encoding="utf-8"))
        wpw_f32 = t16._samf_ws_bytes_f32(side, env, 32)
        wpw_f64 = sc._ws_bytes(side, env, 32)
        assert wpw_f32 > 0
        assert wpw_f32 % 256 == 0
        assert wpw_f32 < wpw_f64


def test_satmedmf_tracer_map_validation_fails_closed():
    fake_host_small = SimpleNamespace(ntrac=3, km=55, ncol=32)
    with pytest.raises(ValueError, match="ntrac >= 4"):
        t16.launch_satmedmf_t16(fake_host_small, {}, 360.0, ntke=2)

    fake_host_ok = SimpleNamespace(ntrac=10, km=55, ncol=32)
    for bad_ntke in (-1, 0, 1, 11):
        with pytest.raises(ValueError, match="ntke"):
            t16.launch_satmedmf_t16(fake_host_ok, {}, 360.0, ntke=bad_ntke)


def test_samf_can_compact_guard_matrix():
    base_s = sc.SamfSettings()
    base_tr = sc.GFSV17_TEMPO
    host = SimpleNamespace(s=base_s, tr=base_tr)
    assert t16._samf_can_compact(host, deep=True) is True
    assert t16._samf_can_compact(host, deep=False) is True

    for flag in ("progomega", "progsigma", "do_ca", "do_mynnedmf"):
        s_mod = sc.SamfSettings(**{flag: True})
        h = SimpleNamespace(s=s_mod, tr=base_tr)
        assert t16._samf_can_compact(h, deep=True) is False
        assert t16._samf_can_compact(h, deep=False) is False

    h_hd = SimpleNamespace(s=sc.SamfSettings(hwrf_samfdeep=True), tr=base_tr)
    assert t16._samf_can_compact(h_hd, deep=True) is False
    assert t16._samf_can_compact(h_hd, deep=False) is True

    h_hs = SimpleNamespace(s=sc.SamfSettings(hwrf_samfshal=True), tr=base_tr)
    assert t16._samf_can_compact(h_hs, deep=True) is True
    assert t16._samf_can_compact(h_hs, deep=False) is False

    tr_mg = SimpleNamespace(imp_physics=10)
    h_mg = SimpleNamespace(s=base_s, tr=tr_mg)
    assert t16._samf_can_compact(h_mg, deep=True) is False
    assert t16._samf_can_compact(h_mg, deep=False) is False

    # Padded vertical output extent must fall back to dense
    assert t16._samf_can_compact_from_scal({}, deep=True, km=55, extents={"ten_t": (1, 55, 1)}) is True
    assert t16._samf_can_compact_from_scal({}, deep=True, km=55, extents={"ten_t": (1, 56, 1)}) is False


def _nvrtc_libraries() -> list[str]:
    """NVRTC libraries at the places an install puts them, without walking a tree.

    THE BREAKAGE THIS PREVENTS: this used ``glob("/usr/lib/**/libnvrtc.so*",
    recursive=True)``.  A recursive glob follows links to folders, and LLVM 18's
    Ubuntu package links ``/usr/lib/llvm-18/build/Release`` back to its parent, so
    on a host with it installed the walk never ends: the release suite of
    21 Dec 2026 stood at 99 % for hours with one worker inside it.
    """
    import ctypes.util
    import os
    import sys

    named = os.environ.get("WOOF_NVRTC_LIBRARY")
    found = [named] if named and Path(named).is_file() else []
    folders = [Path(sys.prefix) / "lib"]
    for variable in ("CUDA_PATH", "CUDA_HOME"):
        if os.environ.get(variable):
            folders += [Path(os.environ[variable]) / "lib64", Path(os.environ[variable]) / "lib"]
    folders += [Path("/usr/local/cuda/lib64"), Path("/usr/lib/x86_64-linux-gnu"), Path("/usr/lib64")]
    for entry in sys.path:
        folders.append(Path(entry or ".") / "nvidia" / "cuda_nvrtc" / "lib")
        folders.append(Path(entry or ".") / "nvidia" / "cu13" / "lib")
    for folder in folders:
        found += sorted(glob.glob(str(folder / "libnvrtc.so*")))
    system = ctypes.util.find_library("nvrtc")
    if system:
        found.append(system)
    return [path for path in dict.fromkeys(found) if "builtins" not in Path(path).name]


def test_nvrtc_zero_f64_ptx_compute_120_and_103():
    """CPU-only NVRTC PTX check: 0 user binary64 (.f64) ops across ALL fast PBL, convection and drag units on sm_120 & sm_103."""
    libs = _nvrtc_libraries()
    if not libs:
        pytest.skip("libnvrtc.so not available in CPU environment")
    lib = ctypes.CDLL(libs[0])
    c_void_p, c_char_p, c_size_t = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t

    def _compile_ptx(src: str, opts: list[str]) -> str:
        prog = c_void_p()
        assert lib.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"t16.cu", 0, None, None) == 0
        arr = (c_char_p * len(opts))(*[o.encode() for o in opts])
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        if rc != 0:
            sz = c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            lib.nvrtcGetProgramLog(prog, buf)
            lib.nvrtcDestroyProgram(ctypes.byref(prog))
            raise AssertionError(f"NVRTC failed: {buf.value.decode()}")
        sz = c_size_t()
        lib.nvrtcGetPTXSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        lib.nvrtcGetPTX(prog, buf)
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
        return buf.value.decode()

    dsrc, _, _ = t16.build_samf_compact_f32_source(
        _KDIR / "samf_deep_ccpp.cuh", _KDIR / "samf_deep_ccpp.json", 55, 11, 8, deep=True
    )
    ssrc, _, _ = t16.build_samf_compact_f32_source(
        _KDIR / "samf_shal_ccpp.cuh", _KDIR / "samf_shal_ccpp.json", 55, 11, 8, deep=False
    )
    raw_post = (_KDIR / "samf_post.cu").read_text(encoding="utf-8")
    raw_post = re.sub(r"\bdouble\b", "float", raw_post)
    for fn in ("fabs", "fmod", "round", "fmax", "fmin"):
        raw_post = re.sub(rf"\b{fn}\s*\(", f"{fn}f(", raw_post)
    post_src = "\n".join(
        ln if ln.lstrip().startswith(("#", "//")) else (
            t16._suffix_f32_lits(ln.split("//", 1)[0]) + "//" + ln.split("//", 1)[1] if "//" in ln
            else t16._suffix_f32_lits(ln)
        )
        for ln in raw_post.splitlines()
    ) + "\n"

    strict_zero_units = [
        ("satmedmf_t16", t16.build_satmedmf_gfs_pool_f32_fast_source(), ["-std=c++17", "--fmad=true", "-diag-suppress=177,550"]),
        ("samf_deep_t16", dsrc, ["-std=c++17", "--fmad=true", "-diag-suppress=177,550,20012"]),
        ("samf_shal_t16", ssrc, ["-std=c++17", "--fmad=true", "-diag-suppress=177,550,20012"]),
        ("samf_helpers_t16", t16._SAMF_COMPACT_HELPERS_SRC, ["-std=c++17", "--fmad=true"]),
        ("samf_post_t16", post_src, ["-std=c++17", "--fmad=true", f"-I{_KDIR}"]),
    ]
    ugwp_src = t16._ugwp_psl_compact_source()
    for arch in ("compute_120", "compute_103"):
        for name, src, opts in strict_zero_units:
            ptx = _compile_ptx(src, [f"--gpu-architecture={arch}", *opts])
            f64 = [ln for ln in ptx.splitlines() if ".f64" in ln and not ln.strip().startswith("//")]
            assert len(f64) == 0, f"{name} on {arch} emitted {len(f64)} .f64 PTX lines: {f64[:5]}"
        # UGWP PSL + build_oro_list: only CUDA libdevice sinf cold-path range-reduction (0d3BF921FB54442D19) allowed
        ptx_u = _compile_ptx(ugwp_src, [f"--gpu-architecture={arch}", "-std=c++17", "--fmad=true", "-DREAL_T=float", "-DREAL_IS_DOUBLE=0"])
        f64_u = [ln.strip() for ln in ptx_u.splitlines() if ".f64" in ln and not ln.strip().startswith("//")]
        assert len(f64_u) <= 8 and all(
            any(tok in ln for tok in (".reg .f64", "cvt.rn.f64.s64", "0d3BF921FB54442D19", "cvt.rn.f32.f64"))
            for ln in f64_u
        ), f"ugwp_psl_t16 on {arch} has unexpected .f64 ops: {f64_u}"
