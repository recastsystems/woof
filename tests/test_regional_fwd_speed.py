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
    # These tests set each switch by name.  Since 3.0.20 the switches are on by default inside ArWen's doors
    # (tests/test_binary32_default.py); without the defaults an unset switch is off, as a named 0 is.
    monkeypatch.setenv(rs.FAST_DEFAULTS_ENV, "0")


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


@pytest.mark.parametrize("var", sorted(rs.INERT_UNDER_STRICT))
def test_strict_numerics_turns_the_arithmetic_free_switches_off_with_one_line(monkeypatch, capsys, var):
    _clear_env(monkeypatch)
    monkeypatch.setenv(var, "1")
    rs._INERT_NOTED.clear()
    assert rs._switch_enabled(var, "strict") is False
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    assert rs._switch_enabled(var) is False
    assert capsys.readouterr().err.count("ignored under strict numerics") == 1


@pytest.mark.parametrize("var", (rs.MASTER_ENV, *(v for v in rs.ALL_SUBSWITCH_ENVS
                                                  if v not in rs.INERT_UNDER_STRICT)))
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



# ---------------------------------------------------------------------------
# 3.0.10: speed-path defects left open in 3.0.9, and the Noah-MP frame provenance
# and slab-mode checks. Each test below fails on the 3.0.9 source and passes after.
# ---------------------------------------------------------------------------


def _fake_cupy(monkeypatch, *, capturing=False):
    """A CPU stand-in for the few cupy names the loaders and borrowers touch."""
    import sys
    import types
    from woof.core import device_cache

    stream = types.SimpleNamespace(ptr=7, is_capturing=lambda: capturing)

    class _Module:
        def load(self, image):
            self.image = image

        def get_function(self, symbol):
            return ("fn", symbol, id(self))

    fake = types.SimpleNamespace(cuda=types.SimpleNamespace(
        Device=lambda *a: types.SimpleNamespace(id=0),
        get_current_stream=lambda: stream,
        function=types.SimpleNamespace(Module=_Module),
        runtime=types.SimpleNamespace(getDevice=lambda: 0)))
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(device_cache, "_install_prebuilt_images", lambda: None)
    return fake


def test_wrf_exact_is_checked_before_an_explicit_fast_mode(monkeypatch):
    """P1-4: fast_libm_enabled("fast") and module_source(..., fast_libm=True) under GPUWM_WRF_EXACT=1 refuse.

    3.0.9 returned True and composed the fast source inside a WRF-exact process."""
    _clear_env(monkeypatch, mode=None)
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    with pytest.raises(ValueError, match="strict"):
        rs.fast_libm_enabled("fast")
    with pytest.raises(ValueError, match="strict"):
        rs.active_summary("fast")
    monkeypatch.delenv(rs.FAST_LIBM_ENV)
    with pytest.raises(ValueError, match="strict"):
        kernel_loader.module_source("ysu", fast_libm=True)
    # The explicit ordinary source stays available to a WRF-exact process.
    assert kernel_loader.module_source("ysu", fast_libm=False) == kernel_loader.module_source("ysu")


def test_no_ftz_loader_keys_on_the_fast_libm_mode_and_binds_it_for_the_compile(monkeypatch):
    """P1-1/P1-2: morrison_aero's direct-NVRTC loader (kernels/no_ftz.py) splits its caches by mode.

    3.0.9 keyed the module and function caches on (name, defines) only: after 0->1 the
    ordinary module came back, and a flip between lookup and compile sent the fast source."""
    import importlib
    from woof import nvrtc_ptx_cache
    from woof.core.kernels import no_ftz
    kernel_manifest = importlib.import_module("woof.certify.kernel_manifest")

    _clear_env(monkeypatch)
    _fake_cupy(monkeypatch)
    compiled, keys = [], []
    monkeypatch.setattr(nvrtc_ptx_cache, "compile_using_nvrtc",
                        lambda src, opts, *a: (compiled.append(src) or b"ptx", None))
    monkeypatch.setattr(kernel_manifest, "record_module", lambda key, **kw: keys.append(key))
    defines = (("MA_KMAX", 49), ("MA_T0_MILLIKELVIN", 300000))
    prefix = "".join(f"#define {k} {v}\n" for k, v in defines)
    off_src = prefix + kernel_loader.module_source("morrison_aero", fast_libm=False)
    on_src = prefix + kernel_loader.module_source("morrison_aero", fast_libm=True)
    assert off_src != on_src

    no_ftz.load_module_no_ftz.cache_clear()
    m_off = no_ftz.load_module_no_ftz("morrison_aero", defines)
    f_off = no_ftz.get_kernel_no_ftz("morrison_aero", "k", defines)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    m_on = no_ftz.load_module_no_ftz("morrison_aero", defines)
    f_on = no_ftz.get_kernel_no_ftz("morrison_aero", "k", defines)
    monkeypatch.delenv(rs.FAST_LIBM_ENV)
    assert no_ftz.load_module_no_ftz("morrison_aero", defines) is m_off
    assert m_on is not m_off and f_on != f_off
    assert compiled == [off_src, on_src]
    assert keys[0].endswith("]") and keys[1] == keys[0] + ":fwd_speed_libm"

    # A flip after the mode was read cannot reach the compiler, in either direction.
    no_ftz.load_module_no_ftz.cache_clear()
    compiled.clear()
    real_source = kernel_loader.module_source

    def flip_then_compose(name, **kw):
        if rs.FAST_LIBM_ENV in __import__("os").environ:
            monkeypatch.delenv(rs.FAST_LIBM_ENV)
        else:
            monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
        return real_source(name, **kw)

    monkeypatch.setattr(kernel_loader, "module_source", flip_then_compose)
    no_ftz.load_module_no_ftz("morrison_aero", defines)        # read OFF, flips ON inside
    no_ftz.load_module_no_ftz.cache_clear()
    no_ftz.load_module_no_ftz("morrison_aero", defines)        # read ON, flips OFF inside
    assert compiled == [off_src, on_src]


def test_integer_tier_compile_notice_names_the_manifest_key(monkeypatch):
    """P2-1: a fast integer-tier compile is announced under the key the manifest records.

    3.0.9 announced it under the bare unit key and recorded '<unit>[tier]:fwd_speed_libm'."""
    import importlib
    import sys
    import types
    from woof import physics_params
    kernel_manifest = importlib.import_module("woof.certify.kernel_manifest")

    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    observed, recorded = [], []

    class _Raw:
        def __init__(self, code, options, name_expressions):
            self.code = code

    fake = types.SimpleNamespace(RawModule=_Raw)
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(kernel_loader, "_compile_observed", lambda mod, key: observed.append(key))
    monkeypatch.setattr(kernel_manifest, "record_module", lambda key, **kw: recorded.append(key))
    monkeypatch.setattr(physics_params, "note_compiled", lambda *a, **k: None)
    raw = getattr(kernel_loader.load_module_int_defines, "__wrapped__")
    raw("ysu", (("YSU_AUDIT", 1),))
    assert observed and observed == recorded
    assert observed[0].endswith("[YSU_AUDIT=1]:fwd_speed_libm")


def test_noahmp_slab_libm_kernel_passes_resolved_fast_libm_to_module(monkeypatch):
    """_kernel() binds fast_libm once and passes it to _module(), so one kernel never mixes two libm modes."""
    import sys
    import types
    from woof import numerics
    from woof.core import noahmp_slab_libm as slab_libm

    _clear_env(monkeypatch, mode=None)
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    slab_libm._KERNEL_CACHE.clear()
    slab_libm._MODULE_CACHE.clear()
    fake_cp = types.SimpleNamespace(
        cuda=types.SimpleNamespace(runtime=types.SimpleNamespace(getDevice=lambda: 0)))
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    seen_fast = []

    def _fake_module(*, fast_libm=None):
        # Flip the switch mid-call: _kernel() must already have passed its resolved mode.
        monkeypatch.setenv("WOOF_REGIONAL_FAST_LIBM", "1")
        seen_fast.append(fast_libm)
        return types.SimpleNamespace(get_function=lambda sym: ("fn", sym, fast_libm))

    monkeypatch.setattr(slab_libm, "_module", _fake_module)
    handle_off = slab_libm._kernel("nmp_slab_powf")
    assert seen_fast == [False]
    assert handle_off == ("fn", "nmp_slab_powf", False)
    assert (0, "nmp_slab_powf", False) in slab_libm._KERNEL_CACHE
    slab_libm._KERNEL_CACHE.clear()
    slab_libm._MODULE_CACHE.clear()


def test_noahmp_frame_provenance_tracks_active_fast_libm_and_does_not_freeze_off(monkeypatch):
    """Frame pricing reflects the identities of the source that is compiled.

    3.0.9 read the ordinary identities under WOOF_REGIONAL_FAST_LIBM=1 and called the
    fast-compiled units measured.  3.0.12 to 3.0.13 priced them at the assumed bound,
    17.08 GiB of reserve for a 200 x 160 x 49 domain; since 3.0.14 they are priced from
    the fast-libm rows, which no ordinary row stands in for."""
    from types import SimpleNamespace
    from woof import numerics
    from woof.core import noahmp_frame_provenance as prov

    _clear_env(monkeypatch, mode=None)
    ids_off = prov.unit_identities()
    assert numerics._mode is None
    usable_off = prov.usable_recordings()
    assert usable_off, "OFF Noah-MP recordings must remain usable"
    row = usable_off[0]
    prof = SimpleNamespace(compile_platform=(row.compute_capability, row.nvrtc_build))
    assert prov.frame_basis_for_profile(prof).measured is True

    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    ids_on = prov.unit_identities()
    assert ids_on != ids_off
    assert prov.unit_identities(fast_libm=False) == ids_off
    basis_on = prov.frame_basis_for_profile(prof)
    from woof.core import kernel_frame_recordings as kfr
    # The ordinary row's platform has no fast-libm row: the ceiling over the fast rows.
    assert basis_on.measured is False
    assert basis_on.assumed_bound is False
    assert basis_on.fast_libm is True
    assert basis_on.ceiling_over == kfr.NOAHMP_FAST_LIBM_COMPOSED_FRAME_RECORDINGS
    assert all(row not in basis_on.ceiling_over for row in usable_off)


def test_measure_live_reads_ordinary_identities_with_fast_libm_on(monkeypatch):
    """P1-10: measure_live compiles fast_libm=False, so both identity reads are the ordinary ones."""
    import importlib
    import sys
    import types
    from woof.core import noahmp_frame_provenance as prov
    kernel_manifest = importlib.import_module("woof.certify.kernel_manifest")
    compile_platform = importlib.import_module("woof.certify.compile_platform")

    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    runtime = types.SimpleNamespace(
        getDeviceCount=lambda: 1, is_hip=False, deviceGetLimit=lambda limit: 1024,
        getDeviceProperties=lambda i: {"name": b"fake", "multiProcessorCount": 1,
                                       "maxThreadsPerMultiProcessor": 1})
    monkeypatch.setitem(sys.modules, "cupy", types.SimpleNamespace(cuda=types.SimpleNamespace(runtime=runtime)))
    monkeypatch.setattr(kernel_manifest, "kernel_manifest", lambda: {})
    monkeypatch.setattr(compile_platform, "compile_platform_fingerprint",
                        lambda: {"device_compute_capability": "120", "nvrtc_build": "13.0.48"})
    attrs = {key: 0 for key in prov.ATTRIBUTES}
    monkeypatch.setattr(prov, "compile_runtime_unit", lambda *a, **k: types.SimpleNamespace(
        get_function=lambda sym: types.SimpleNamespace(attributes=attrs)))
    row = prov.measure_live()
    assert row["unit_identity"] == prov.unit_identities(fast_libm=False)
    assert row["unit_identity"] != prov.unit_identities()


def test_scratch_made_inside_a_graph_capture_outlives_the_call(monkeypatch):
    """P1-5/P1-6: YSU, MYNN and diff6 scratch made while a stream captures is kept for the graph.

    3.0.9 dropped it at the end of the call; CuPy's pool then gave the address to the next
    array and every replay wrote into it (R3: 1,440/5,184, 1,952/1,952 and 925/925 floats)."""
    import gc
    import types
    import weakref
    from woof.core import device_cache, dycore, mynn_pbl_runtime, ysu

    class _DeviceArray:
        __module__ = "cupy._core.core"

        def fill(self, value):
            self.filled = value

    stream = types.SimpleNamespace(ptr=7, is_capturing=lambda: True)
    fake_cuda = types.SimpleNamespace(get_current_stream=lambda: stream,
                                      runtime=types.SimpleNamespace(getDevice=lambda: 0))
    fake = types.SimpleNamespace(cuda=fake_cuda, empty=lambda *a, **k: _DeviceArray(),
                                 ones=lambda *a, **k: _DeviceArray())
    import sys
    monkeypatch.setitem(sys.modules, "cupy", fake)
    monkeypatch.setattr(ysu, "cp", fake)
    monkeypatch.setattr(mynn_pbl_runtime, "cp", fake)
    monkeypatch.setattr(dycore, "cp", fake)
    device_cache.release_capture_owned() if hasattr(device_cache, "release_capture_owned") else None

    refs = [weakref.ref(ysu._borrow_ysu_workspace(64)),
            weakref.ref(mynn_pbl_runtime._borrow_mynn_scalar_work(64)),
            weakref.ref(dycore._cached_unit_msf((4, 5)))]
    gc.collect()
    assert all(ref() is not None for ref in refs)
    # Bounded: every later call captured on the same stream takes the same array, so a capture
    # of many steps (the DFI passes) holds one work space per shape, not one per call.
    assert ysu._borrow_ysu_workspace(64) is refs[0]()
    assert mynn_pbl_runtime._borrow_mynn_scalar_work(64) is refs[1]()
    assert dycore._cached_unit_msf((4, 5)) is refs[2]() and refs[2]().filled == 1.0
    assert device_cache.release_capture_owned() == 3
    gc.collect()
    assert all(ref() is None for ref in refs)


@pytest.mark.gpu
def test_graph_replay_does_not_write_into_a_later_allocation():
    """P1-5/P1-6 on a card: capture scratch users, free, reallocate a same-sized sentinel, replay."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    from woof.core import device_cache, dycore, mynn_pbl_runtime, ysu

    n = 4096
    warm = cp.empty(1 << 22, dtype=cp.float32)  # the pool holds free blocks: no cudaMalloc inside the capture
    del warm
    capture = cp.cuda.Stream(non_blocking=True)
    with capture:
        capture.begin_capture()
        try:
            ysu._borrow_ysu_workspace(n).fill(7.0)
            mynn_pbl_runtime._borrow_mynn_scalar_work(n).fill(7.0)
            dycore._cached_unit_msf((64, 64)).fill(7.0)
        finally:
            graph = capture.end_capture()
    sentinels = [cp.zeros(n, dtype=cp.float32), cp.zeros(n, dtype=cp.float32),
                 cp.zeros((64, 64), dtype=cp.float32)]
    graph.launch(capture)
    capture.synchronize()
    assert all(int(cp.count_nonzero(s)) == 0 for s in sentinels)
    device_cache.release_capture_owned()



def test_a_capture_of_many_steps_holds_one_work_space_per_shape():
    """On a card: a DFI pass is captured whole, and its 60 steps' YSU and MYNN calls hold one work space each.

    Breakage it prevents: 3.0.10 kept every work space made inside a capture, so a digital-filter start on YSU or MYNN
    grew the card's memory by one work space per captured step."""
    cp = pytest.importorskip("cupy")
    try:
        cp.cuda.runtime.getDeviceCount()
    except Exception:
        pytest.skip("no CUDA device")
    import numpy as np
    from woof.core import device_cache, mynn_pbl_runtime, ysu

    n, steps = 1 << 16, 60
    words = np.dtype(ysu.DTYPE).itemsize * n + np.dtype(mynn_pbl_runtime.DTYPE).itemsize * n
    pool = cp.get_default_memory_pool()
    device_cache.release_capture_owned()
    capture = cp.cuda.Stream(non_blocking=True)
    with capture:
        # Free blocks on this stream, so nothing is allocated from the device inside the capture.
        warm = cp.empty(steps * words + (1 << 20), dtype=cp.uint8)
        del warm
        capture.synchronize()
        before = pool.used_bytes()
        capture.begin_capture()
        try:
            for _ in range(steps):
                ysu._borrow_ysu_workspace(n).fill(7.0)
                mynn_pbl_runtime._borrow_mynn_scalar_work(n).fill(7.0)
        finally:
            graph = capture.end_capture()
    held = pool.used_bytes() - before
    graph.launch(capture)
    capture.synchronize()
    assert held <= words + 1024, f"{steps} captured steps hold {held} bytes, one step's work is {words}"
    assert device_cache.release_capture_owned() == 2

def test_mode_split_cache_isolates_modes_in_both_orders_and_mid_call(monkeypatch):
    """The mode-split cache keeps the two modes apart, tested against the shipped _mode_split_cache.

    A guard on shipped behaviour (it passes on 3.0.9 too): 0->1->0 and 1->0->1 return the
    entry of the mode asked for, a flip inside the factory does not change the mode it
    compiles, and every public generic loader is split."""
    import os
    from woof.core import device_cache

    _clear_env(monkeypatch)
    _fake_cupy(monkeypatch)
    seen = []

    @device_cache.cuda_cache(maxsize=None)
    def factory(name, func):
        first = kernel_loader._resolve_fast_libm(name)
        if rs.FAST_LIBM_ENV in os.environ:      # flip mid-call
            monkeypatch.delenv(rs.FAST_LIBM_ENV)
        else:
            monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
        second = kernel_loader._resolve_fast_libm(name)
        seen.append((first, second))
        return object()

    split = kernel_loader._mode_split_cache(factory)
    monkeypatch.delenv(rs.FAST_LIBM_ENV, raising=False)
    off = split("ysu", "k")
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    on = split("ysu", "k")
    monkeypatch.delenv(rs.FAST_LIBM_ENV, raising=False)
    assert split("ysu", "k") is off
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    assert split("ysu", "k") is on
    assert on is not off
    assert seen == [(False, False), (True, True)]
    for name in ("load_module", "load_module_int_defines", "load_module_unflushed", "load_module_no_ftz",
                 "get_kernel", "get_kernel_int_defines", "get_kernel_unflushed"):
        assert hasattr(getattr(kernel_loader, name), "__wrapped_loader__"), name


# ---------------------------------------------------------------------------
# 3.0.10 opt-in, experimental: binary32 classic Thompson (WOOF_THOMPSON_F32=1) and the
# large-eddy closure's hardware libm (WOOF_REGIONAL_LES_FAST_LIBM=1).
# ---------------------------------------------------------------------------


def test_thompson_f32_is_off_by_default_and_leaves_the_ordinary_unit_alone(monkeypatch):
    from woof import numerics
    from woof.core import kernels, thompson, thompson_f32

    _clear_env(monkeypatch, mode=None)
    monkeypatch.delenv(thompson_f32.ENV, raising=False)
    assert thompson_f32.enabled() is False
    assert numerics._mode is None
    ordinary = kernel_loader.module_source("thompson")
    assert "WOOF_THOMPSON_F32" not in ordinary and ordinary.count("const double*") >= 140
    # thompson.py stays byte-frozen (tests/test_mp8_frozen.py); routing is installed only when enabled.
    assert thompson.get_kernel is kernels.get_kernel

    _clear_env(monkeypatch)
    monkeypatch.setenv(thompson_f32.ENV, "1")
    # The binary32 unit alone: WOOF_THOMPSON_FAST_POW is on by default in fast numerics, and with it the
    # router hands out the binary32 unit of the algebraic-power source (test_thompson_fast_pow.py).
    monkeypatch.setenv("WOOF_THOMPSON_FAST_POW", "0")
    monkeypatch.setattr(thompson, "get_kernel", thompson.get_kernel)   # restored after the test
    seen = []
    monkeypatch.setattr(thompson_f32, "get_kernel", lambda func: seen.append(func) or ("f32", func))
    thompson_f32.install_launch_router()
    thompson_f32.install_launch_router()                               # idempotent
    assert thompson.get_kernel("thompson", "thompson_adapter_entry") == ("f32", "thompson_adapter_entry")
    monkeypatch.delenv(thompson_f32.ENV)
    routed_off = thompson.get_kernel._ordinary
    assert thompson.get_kernel._thompson_f32_router and routed_off is kernels.get_kernel
    assert seen == ["thompson_adapter_entry"]


def test_thompson_f32_unit_has_binary32_tables_rates_and_literals(monkeypatch):
    import re
    from woof.core import thompson_f32

    _clear_env(monkeypatch)
    f32 = kernel_loader.module_source("thompson_f32")
    assert re.search(r"\bdouble\b", f32) is None
    assert f32.count("const float*") >= 140
    assert f32 == thompson_f32.rewrite_source(kernel_loader.module_source("thompson"))
    assert "1.0e-12f" in f32 or "1e-12f" in f32
    with pytest.raises(ValueError, match="binary32"):
        thompson_f32.rewrite_source("x = 1.0e-300;")


def test_thompson_f32_refused_under_strict_and_wrf_exact(monkeypatch):
    from woof.core import thompson_f32

    _clear_env(monkeypatch, mode="strict")
    monkeypatch.setenv(thompson_f32.ENV, "1")
    with pytest.raises(ValueError, match="strict"):
        thompson_f32.enabled()
    _clear_env(monkeypatch, mode=None)
    monkeypatch.setenv(thompson_f32.ENV, "1")
    monkeypatch.setenv("GPUWM_WRF_EXACT", "1")
    with pytest.raises(ValueError, match="strict"):
        thompson_f32.enabled()


def test_thompson_f32_unit_compiles_with_no_binary64_instruction(monkeypatch):
    pytest.importorskip("cupy")
    import re
    from woof.nvrtc_cache_key import compile_program

    _clear_env(monkeypatch)
    src = kernel_loader.module_source("thompson_f32")
    # Through the keyed helper: NVRTC's cache ignores options for a fixed
    # program name (tests/test_nvrtc_cache_key.py).
    ptx = compile_program(src, ("-std=c++17", "-arch=compute_120"),
                          name="thompson_f32.cu", target="ptx")
    ptx = ptx.decode() if isinstance(ptx, bytes) else ptx
    ops = re.findall(r"^\s*(?:@%p\d+\s+)?([a-z]+(?:\.[a-z0-9]+)*)\s", ptx, re.M)
    assert [o for o in ops if ".f64" in o and not o.startswith(("ld.", "st.", "mov."))] == []


def test_les_fast_libm_is_its_own_switch(monkeypatch):
    """The closure units change only under WOOF_REGIONAL_LES_FAST_LIBM; GPUWM_FWD_SPEED leaves them as 3.0.9."""
    from woof import numerics

    _clear_env(monkeypatch, mode=None)
    plain = {u: kernel_loader.module_source(u) for u in sorted(rs.LES_FAST_LIBM_MODULES)}
    assert numerics._mode is None
    _clear_env(monkeypatch)
    monkeypatch.setenv(rs.MASTER_ENV, "1")
    assert {u: kernel_loader.module_source(u) for u in plain} == plain
    monkeypatch.setenv(rs.LES_FAST_LIBM_ENV, "1")
    for unit, text in plain.items():
        fast = kernel_loader.module_source(unit)
        assert fast != text and "#define gfk_pow powf" in fast, unit
    assert kernel_loader._manifest_module_key("k:smag2d", "smag2d").endswith(":fwd_speed_libm")
    _clear_env(monkeypatch, mode="strict")
    monkeypatch.setenv(rs.LES_FAST_LIBM_ENV, "1")
    with pytest.raises(ValueError, match="strict"):
        kernel_loader.module_source("smag2d")


def test_fast_libm_surface_layer_rescue_is_binary32_and_off_keeps_binary64(monkeypatch):
    """The sfclay family's non-finite-log rescue: binary64 in the ordinary build, binary32 under fast libm."""
    _clear_env(monkeypatch)
    for unit in ("sfclay", "sfclay_tofd", "sfclay_dx2d"):
        ordinary = kernel_loader.module_source(unit)
        assert "log(AD_WIDEN(num)) - log(zd)" in ordinary or "log((double)num) - log(zd)" in ordinary, unit
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    for unit in ("sfclay", "sfclay_tofd", "sfclay_dx2d"):
        fast = kernel_loader.module_source(unit)
        assert "log(AD_WIDEN(num)) - log(zd)" not in fast and "log((double)num) - log(zd)" not in fast, unit
        assert "logf(fmaxf(z0, 1.1754943508222875e-38f))" in fast, unit


def test_thompson_f32_refused_under_a_launch_observer(monkeypatch):
    """The regional adjoint's tape is a launch observer; binary32 Thompson has no adjoint rules."""
    from woof.core import launch_observer, thompson_f32

    _clear_env(monkeypatch)
    monkeypatch.setenv(thompson_f32.ENV, "1")
    assert thompson_f32.enabled() is True
    monkeypatch.setattr(launch_observer, "OBSERVER", object())
    with pytest.raises(ValueError, match="no adjoint"):
        thompson_f32.enabled()
