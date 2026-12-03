"""CPU unit, contract & regression tests for regional WRF-ARW forward speedups."""
from __future__ import annotations

import ast
import inspect
from pathlib import Path

import numpy as np
import pytest

from woof.core import kernels as kernel_loader
from woof.core import mynnsfc_b66187f
from woof.core import noahmp_kernel_sources as nks
from woof.core import regional_speed as rs
from woof.core import ruc_tier

REPO = Path(__file__).resolve().parents[1]

_ALL_ENVS = (
    rs.MASTER_ENV,
    *rs.ALL_SUBSWITCH_ENVS,
    "WOOF_STAGE_FACE_FLUX",
    "WOOF_ACOUSTIC_GRAPH",
    "GPUWM_SMAG_W_STRESS_CACHE",
    "GPUWM_WRF_EXACT",
)


def _clear_env(monkeypatch, *, mode: str | None = "fast"):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    if mode is None:
        monkeypatch.delenv("GPUWM_NUMERICS", raising=False)
    else:
        monkeypatch.setenv("GPUWM_NUMERICS", mode)
    for var in _ALL_ENVS:
        monkeypatch.delenv(var, raising=False)


def test_all_switches_off_by_default_and_zero(monkeypatch):
    _clear_env(monkeypatch)
    assert all(v is False for v in rs.active_summary("fast").values())
    assert all(v is False for v in rs.active_summary("strict").values())

    for var in (rs.MASTER_ENV, *rs.ALL_SUBSWITCH_ENVS):
        monkeypatch.setenv(var, "0")
    assert all(v is False for v in rs.active_summary("fast").values())
    assert all(v is False for v in rs.active_summary("strict").values())


def test_off_source_inspection_does_not_freeze_process_numerics_mode(monkeypatch):
    """P1-3 regression: OFF-mode module_source must leave numerics._mode unset."""
    from woof import numerics
    _clear_env(monkeypatch, mode=None)
    assert numerics._mode is None
    _ = kernel_loader.module_source("ysu")
    _ = mynnsfc_b66187f.module_source()
    _ = ruc_tier.ruc_fused_source(9)
    assert numerics._mode is None
    assert numerics.select("strict") == "strict"


def test_master_switch_enables_all_regional_switches_and_honors_overrides(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.MASTER_ENV, "1")
    summary = rs.active_summary("fast")
    assert all(v is True for v in summary.values()), summary

    # Individual =0 overrides disable only that lever.
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "0")
    monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", "0")
    assert rs.fast_libm_enabled("fast") is False
    assert rs.acoustic_graph_enabled("fast") is False
    assert rs.stage_face_flux_enabled("fast") is True
    assert rs.dycore_fast_enabled("fast") is True
    assert rs.ysu_reuse_enabled("fast") is True
    assert rs.ruc_device_exner_enabled("fast") is True
    assert rs.mynn_scratch_enabled("fast") is True


def test_legacy_dycore_env_flag_semantics_preserved(monkeypatch):
    """P1-4 regression: explicit legacy non-false values like '2' remain truthy."""
    _clear_env(monkeypatch)
    monkeypatch.setenv("WOOF_STAGE_FACE_FLUX", "2")
    monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", "2")
    assert rs.stage_face_flux_enabled("fast") is True
    assert rs.acoustic_graph_enabled("fast") is True
    # Legacy acoustic graph remains available under strict/WRF_EXACT when regional flags are OFF.
    assert rs.acoustic_graph_enabled("strict") is True

    monkeypatch.setenv("WOOF_STAGE_FACE_FLUX", "0")
    monkeypatch.setenv("WOOF_ACOUSTIC_GRAPH", "off")
    assert rs.stage_face_flux_enabled("fast") is False
    assert rs.acoustic_graph_enabled("fast") is False


@pytest.mark.parametrize("var", (rs.MASTER_ENV, *rs.ALL_SUBSWITCH_ENVS))
def test_strict_numerics_and_wrf_exact_refuse_every_switch(monkeypatch, var):
    _clear_env(monkeypatch)
    monkeypatch.setenv(var, "1")
    with pytest.raises(ValueError, match="strict"):
        rs.active_summary("strict")

    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(ValueError, match="strict"):
        rs.active_summary()


def test_kernel_loader_refuses_fast_libm_under_wrf_exact(monkeypatch):
    """P1-4 regression: GPUWM_WRF_EXACT=1 + WOOF_REGIONAL_FAST_LIBM=1 refuses loudly."""
    _clear_env(monkeypatch, mode=None)
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    with pytest.raises(ValueError, match="strict"):
        kernel_loader.module_source("ysu")


def test_public_kernel_cache_metadata_preserved():
    """P1-11 regression: get_kernel & loaders preserve cuda_cache_parameters and __wrapped__."""
    for fn_name in (
        "load_module",
        "load_module_int_defines",
        "load_module_unflushed",
        "load_module_no_ftz",
        "get_kernel",
        "get_kernel_int_defines",
        "get_kernel_unflushed",
    ):
        fn = getattr(kernel_loader, fn_name)
        assert hasattr(fn, "cuda_cache_parameters"), fn_name
        assert isinstance(fn.cuda_cache_parameters, dict), fn_name
        assert hasattr(fn, "__wrapped__"), fn_name
        assert callable(fn.cache_clear), fn_name
        assert callable(fn.cache_info), fn_name
    assert list(inspect.signature(kernel_loader.get_kernel.__wrapped__).parameters) == [
        "name", "func", "shape"
    ]
    assert list(inspect.signature(kernel_loader.get_kernel_int_defines.__wrapped__).parameters) == [
        "name", "func", "defines", "shape"
    ]


def test_fast_libm_off_is_byte_identical_and_on_eliminates_fp64_shims(monkeypatch):
    _clear_env(monkeypatch)
    sample_modules = (
        "ysu", "ysu_480", "sfclay", "sfclay_tofd", "ruc", "noah",
        "pxlsm", "pxsfclay", "gf", "g3", "gd", "bmj", "myjpbl",
        "shinhong", "shinhong_480", "fer_hires", "mynn_surface",
        "mynn_pbl", "mynn_pbl_v61", "mynn_dmp_sibling",
        "wsm6", "wsm5", "wdm6", "morrison", "morrison_aero", "acoustic",
    )
    baseline = {m: kernel_loader.module_source(m) for m in sample_modules}
    baseline_sfc = mynnsfc_b66187f.module_source()
    baseline_ruc_fused = ruc_tier.ruc_fused_source(9)
    from woof.core import mynn471_gpu, mynn480_gpu
    baseline_471 = mynn471_gpu.source(49)
    baseline_480 = mynn480_gpu.source(49)

    monkeypatch.setenv(rs.MASTER_ENV, "0")
    for m in sample_modules:
        assert kernel_loader.module_source(m) == baseline[m]
        assert "WOOF_REGIONAL_FAST_LIBM" not in baseline[m]
    assert mynnsfc_b66187f.module_source() == baseline_sfc
    assert ruc_tier.ruc_fused_source(9) == baseline_ruc_fused

    # Enable GPUWM_FWD_SPEED=1 (fast mode)
    monkeypatch.setenv(rs.MASTER_ENV, "1")
    for m in ("ysu", "ysu_480", "sfclay", "sfclay_tofd", "ruc", "noah", "gf",
              "shinhong", "wsm6", "wsm5", "wdm6", "morrison"):
        src = kernel_loader.module_source(m)
        assert "#define gfk_exp expf" in src
        assert "#define gfk_log logf" in src
        assert "#define gfk_pow powf" in src
        if m == "ysu":
            assert src.index("#define gfk_pow powf") < src.index("ysu_column_topo")
        if m == "ruc":
            assert "#define glibc_cosf cosf" in src
        if m in ("wsm6", "wsm5", "morrison"):
            assert "#define glibc_exp exp" in src
            assert "#define glibc_pow pow" in src
        if m == "morrison":
            assert "#define gfk_log10 log10f" in src
            assert "#define glibc_sinf sinf" in src

    # Fused RUC (P2-2: crushes 2,595 FP64 ops)
    src_ruc_fused = ruc_tier.ruc_fused_source(9)
    assert "#define gfk_pow powf" in src_ruc_fused
    assert "#define glibc_cosf cosf" in src_ruc_fused
    assert ruc_tier._ruc_fused_module_key(9, fast_libm=True).endswith(":fwd_speed_libm")
    assert not ruc_tier._ruc_fused_module_key(9, fast_libm=False).endswith(":fwd_speed_libm")

    # Morrison aero (noahmp_leaves.cu)
    src_maero = kernel_loader.module_source("morrison_aero")
    assert "__device__ __forceinline__ real r_pow(real x, real y) { return powf(x, y); }" in src_maero

    # Acoustic Rayleigh sinf -> __sinf (crushes 2 f64 compute + 4 cvt per substep)
    src_ac = kernel_loader.module_source("acoustic")
    assert src_ac.count("real sn = __sinf(1.5707963267948966f * (hk - hbot) / zdamp);") == 2

    # MYNN surface & b66187f
    src_msfc = kernel_loader.module_source("mynn_surface")
    assert "#define mynn_glibc_expf expf" in src_msfc
    assert src_msfc.index("#define mynn_glibc_expf expf") < src_msfc.index("#define SL_EXP")

    src_b66 = mynnsfc_b66187f.module_source()
    assert "#define SL_EXP expf" in src_b66
    assert "#define SL_LOG logf" in src_b66
    assert "#define SL_POW powf" in src_b66
    assert "#define SL_ATAN atanf" in src_b66

    # MYNN PBL variants
    for m in ("mynn_pbl", "mynn_pbl_v61", "mynn_dmp_sibling"):
        src_pbl = kernel_loader.module_source(m)
        assert "__device__ __forceinline__ real mynn_glibc_expf(real x) { return expf(x); }" in src_pbl
        assert "__device__ __forceinline__ real mynn_glibc_logf(real x) { return logf(x); }" in src_pbl
        assert "__device__ __forceinline__ real mynn_glibc_powf(real x, real y) { return powf(x, y); }" in src_pbl
        assert "__device__ __forceinline__ real mynn_glibc_log10f(real x) { return log10f(x); }" in src_pbl
        assert "__device__ real mynn_tanhf(real x) { return tanhf(x); }" in src_pbl

    # P1-1 regression: mynn471_gpu & mynn480_gpu stay byte-identical (AOT cubin hashes intact)
    assert mynn471_gpu.source(49) == baseline_471
    assert mynn480_gpu.source(49) == baseline_480

    # Manifest keys disambiguate fast vs ordinary
    assert kernel_loader._manifest_module_key("woof.core.kernels:ysu", "ysu", fast_libm=True) == "woof.core.kernels:ysu:fwd_speed_libm"
    assert kernel_loader._manifest_module_key("woof.core.kernels:ysu", "ysu", fast_libm=False) == "woof.core.kernels:ysu"


def test_noahmp_fast_libm_distinct_identities_and_vegprecip_coverage(monkeypatch):
    """P1-10 & P2-2 regression: effective source hashed in identity; vegprecip covered."""
    _clear_env(monkeypatch)
    ids_off = {u: nks.runtime_unit(u).identity()["identity_sha256"]
               for u in nks.NOAHMP_TRANSLATION_UNITS}

    monkeypatch.setenv(rs.MASTER_ENV, "1")
    for u in nks.NOAHMP_TRANSLATION_UNITS:
        # Default runtime_unit(u) (fast_libm=False) preserves exact ordinary provenance identity
        ru_off = nks.runtime_unit(u)
        assert ru_off.identity()["identity_sha256"] == ids_off[u]
        # Effective fast_libm=True unit hashes its transformed source accurately
        ru_on = nks.runtime_unit(u, fast_libm=True)
        assert ru_on.exports == ru_off.exports
        assert ru_on.identity()["source_sha256"] == nks._sha(ru_on.source)
        if u in ("noahmp_leaves", "noahmp_driver", "noahmp_energy", "noahmp_thermal",
                 "noahmp_glacier", "noahmp_fluxprep"):
            assert "__device__ __forceinline__ real r_pow(real x, real y) { return powf(x, y); }" in ru_on.source
            assert ru_on.identity()["identity_sha256"] != ids_off[u]
        if u in ("noahmp_water", "noahmp_radiation", "noahmp_vegeflux"):
            assert "__device__ __forceinline__ float glibc_expf(float x) { return expf(x); }" in ru_on.source
            assert ru_on.identity()["identity_sha256"] != ids_off[u]
        if u == "noahmp_vegprecip":
            assert "__device__ __forceinline__ float vp_glibc_expf(float x) { return expf(x); }" in ru_on.source
            assert "__device__ __forceinline__ float vp_glibc_powf(float x, float y) { return powf(x, y); }" in ru_on.source
            assert ru_on.identity()["identity_sha256"] != ids_off[u]


def test_physics_imports_lru_cache_and_uses_size_t_indexing():
    """P0-1 & P2-3 regression: physics.py imports lru_cache and uses size_t in prep kernels."""
    src = (REPO / "woof/core/physics.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_lru = any(
        isinstance(n, ast.ImportFrom) and n.module == "functools"
        and any(a.name == "lru_cache" for a in n.names)
        for n in tree.body
    )
    assert imported_lru, "physics.py must import lru_cache from functools"
    assert "const size_t plane = ny_s * nx_s;" in src
    assert "const size_t u_idx = (k * ny_s + j) * (nx_s + 1) + ix;" in src
    assert "uint64 plane" in src


def test_smag_w_stress_cache_and_rrtmgp_mcica_stay_untouched():
    dycore_src = (REPO / "woof/core/dycore.py").read_text(encoding="utf-8")
    start = dycore_src.index("def _smag_w_stress_cache_selected(")
    end = dycore_src.index("def launch_wrf_smag2d_hd(", start)
    body = dycore_src[start:end]
    assert "regional_speed" not in body
    assert "GPUWM_FWD_SPEED" not in body
    assert "GPUWM_SMAG_W_STRESS_CACHE" in body

    rrtmgp_src = (REPO / "woof/core/rrtmgp.py").read_text(encoding="utf-8")
    assert "regional_speed" not in rrtmgp_src

    # Verify dycore._cached_unit_msf uses cuda_cache(ready=True) and guards stream.is_capturing()
    assert "@_cuda_cache(maxsize=24, ready=True)" in dycore_src
    assert "if stream.ptr and stream.is_capturing():" in dycore_src


def test_ysu_and_mynn_scratch_are_ptds_and_capture_safe_in_source():
    """P1-6 & P1-7 CPU source verification: thread_id + is_capturing + byte-span overlap."""
    ysu_src = (REPO / "woof/core/ysu.py").read_text(encoding="utf-8")
    assert "threading.get_ident()" in ysu_src
    assert "stream.is_capturing()" in ysu_src
    assert "launch_observer.OBSERVER is None" in ysu_src
    assert "def _array_byte_span(" in ysu_src
    assert "def _spans_overlap(" in ysu_src

    mynn_src = (REPO / "woof/core/mynn_pbl_runtime.py").read_text(encoding="utf-8")
    assert "threading.get_ident()" in mynn_src
    assert "stream.is_capturing()" in mynn_src

    ruc_src = (REPO / "woof/core/ruc_fused.py").read_text(encoding="utf-8")
    assert "psfc_field.shape != shape" in ruc_src
    assert "psfc_field.dtype != cp.float32" in ruc_src


def test_ruc_device_exner_formula_matches_host_reference():
    from woof.core.ruc_runtime import SFCDIAGS_ROVCP, sfcdiags_exner_powers
    psfc = np.array([50000.0, 85000.0, 100000.0, 101325.0, 105000.0], dtype=np.float32)
    host_scale, host_inv = sfcdiags_exner_powers(psfc)
    dev_scale = np.power(np.float32(1.0e5) / psfc, SFCDIAGS_ROVCP, dtype=np.float32)
    dev_inv = np.power(np.float32(1.0e-5) * psfc, SFCDIAGS_ROVCP, dtype=np.float32)
    np.testing.assert_allclose(dev_scale, host_scale, rtol=1e-6, atol=0.0)
    np.testing.assert_allclose(dev_inv, host_inv, rtol=1e-6, atol=0.0)



def test_ysu_reused_outputs_are_built_in_the_launchers_order():
    """GPUWM_FWD_SPEED=1 with YSU stopped at the first step: the reused output buffers were built in a different
    order than the launcher checks (kpbl and cloudflg came last). The buffers must come in _YSU_OUTPUTS order, with
    3-D fields on the column shape, 2-D fields on the surface shape, and kpbl and cloudflg as int32."""
    from woof.core import physics, ysu

    plan = physics.ysu_reused_output_plan((5, 4, 3))
    assert tuple(name for name, _, _ in plan) == ysu._YSU_OUTPUTS
    for name, shape, as_int in plan:
        if name in ysu._YSU_3D_FLOAT_OUTPUTS:
            assert shape == (5, 4, 3) and not as_int, name
        elif name in ("kpbl", "cloudflg"):
            assert shape == (4, 3) and as_int, name
        else:
            assert shape == (4, 3) and not as_int, name


def test_ysu_reused_output_slots_are_rebuilt_in_a_checkpoint():
    """The reused YSU buffers are named scratch slots; a checkpoint must know them (it refused an unknown slot,
    so a fast-mode YSU run stopped when it wrote its first checkpoint)."""
    from woof.core import ysu
    from woof.io.restart import classify_scratch_slot

    for name in ysu._YSU_OUTPUTS:
        assert classify_scratch_slot(f"ysu_out_{name}") == "rebuild", name

