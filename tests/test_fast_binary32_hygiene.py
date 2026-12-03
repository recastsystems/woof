"""CPU regression tests for sm_120/sm_103 binary32 hygiene in GFSv17 fast builders."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from woof.core import gfs_surface_f32 as gsf
from woof.core import gfs_v17_fast_kernels as gfk
from woof.core import satmedmf_fast as smf

_KDIR = Path(gsf.__file__).resolve().parent / "kernels"
_AD_PINS = Path(gsf.__file__).resolve().parents[1] / "ad" / "gfs_v17" / "PINS.json"


def _strip_c_comments(src: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", src, flags=re.DOTALL)


def test_gfs_surface_f32_generic_post_dtf_is_float_not_double():
    src = gsf._build_surface_f32_source()
    code = _strip_c_comments(src)
    assert "float dtf, float h0facu, float h0facs" in code
    assert "float dtf, h0facu, h0facs;" in code
    assert not re.search(r"\bdouble\s+dtf\b", code)
    # Verify actual macro expansion site in GS_ENTRIES defines float dtf, not only a comment.
    m = re.search(r"gfs_generic_post_##SFX\([^)]*\)", code)
    assert m is not None and "float dtf, float h0facu, float h0facs" in m.group(0)
    # Shared gfs_surface.cu must retain its untouched binary64 entry & signature.
    raw = (_KDIR / "gfs_surface.cu").read_text(encoding="utf-8")
    assert "GS_ENTRIES(double, f64)" in raw
    assert "double dtf, double h0facu, double h0facs" in raw


def test_gfs_nsst_f32_source_has_no_active_double_compute():
    src = gsf._build_nsst_f32_source()
    active_dbls = [
        line.strip()
        for line in _strip_c_comments(src).splitlines()
        if re.search(r"\bdouble\b", line)
        and "template <> struct M<double>" not in line
        and not re.match(r"^\s*__device__\s+static\s+__forceinline__\s+double\s+", line)
    ]
    assert active_dbls == []


def test_noahmp_compact_f32_removes_stability_fp64_and_preserves_ad_pins():
    raw_hdr = (_KDIR / "noahmp_gfs" / "noahmp_gfs_gen.cuh").read_text(encoding="utf-8")
    assert "nmp_max<double>" in raw_hdr
    assert "double _result = 0;" in raw_hdr

    # Verify AD suite PINS.json hash for woof/core/noahmp_gfs.py stays 100% intact.
    pins = json.loads(_AD_PINS.read_text(encoding="utf-8"))
    nmp_py = Path(gsf.__file__).resolve().parent / "noahmp_gfs.py"
    actual_sha = hashlib.sha256(nmp_py.read_bytes()).hexdigest()
    assert actual_sha == pins["noahmpdrv"]["file:core/noahmp_gfs.py"], "noahmp_gfs.py AD pin drifted"

    compact = gfk._build_noahmp_compact_f32_source()
    code = _strip_c_comments(compact)
    assert "nmp_max<double>" not in code
    assert "double _result" not in code
    assert "_result = (double)" not in code
    assert "__device__ double " not in code
    assert "s_node = nmp_max<real_t>(s_node, RL(0.01));" in code
    assert "real_t _result = RL(0.0);" in code
    # Verify NmpFpvs struct is narrowed to float for compact mode.
    assert "struct NmpFpvs { float c1xpvs, c2xpvs; float tbpvs[7501]; };" in code


def test_satmedmf_fast_column_physics_entry_has_zero_double_and_matches_fp64_identity():
    for opt in ("gfs_v17", "hr4"):
        src = smf.kernel_source(opt)
        idx = src.index('extern "C" __global__ void satmedmf_column_physics_f32(')
        entry_code = _strip_c_comments(src[idx:])
        assert not re.search(r"\bdouble\b", entry_code), f"double leaked in satmedmf_fast[{opt}]"
        assert "float den_prod = __fmul_rn(den_new, den_old);" in entry_code and "float num_m = __fadd_rn(s_hi," in entry_code

    # Verify cancellation-free algebraic FP32 identity against FP64 across 20,000 cases.
    rng = np.random.default_rng(11)
    n = 20_000
    old_qv = rng.uniform(0.0, 0.035, n).astype(np.float32)
    rtg_qv = rng.normal(0.0, 1e-6, n).astype(np.float32)
    old_m = (10.0 ** rng.uniform(-9, -2, n)).astype(np.float32)
    rtg_m = rng.normal(0.0, 1e-7, n).astype(np.float32)
    dt = rng.choice(np.array([0.5, 10.0, 60.0, 180.0, 360.0], dtype=np.float32), n)

    oq64, rq64, om64, rm64, dt64 = [x.astype(np.float64) for x in (old_qv, rtg_qv, old_m, rtg_m, dt)]
    d0_64 = 1.0 - oq64
    d1_64 = 1.0 - (oq64 + dt64 * rq64)
    rate_64 = ((om64 + dt64 * rm64) / d1_64 - om64 / d0_64) / dt64

    d0_32 = np.float32(1.0) - old_qv
    d1_32 = np.float32(1.0) - (old_qv + dt * rtg_qv)
    inv_prod = np.float32(1.0) / (d1_32 * d0_32)
    rate_32 = (rtg_m * d0_32 + old_m * rtg_qv) * inv_prod

    abs_err = np.abs(rate_32.astype(np.float64) - rate_64)
    rel_err = abs_err / np.maximum(np.abs(rate_64), 1e-30)
    assert float(np.median(rel_err)) < 1e-6
    assert float(abs_err.max()) < 1e-12


def test_gfsv17_fast_samf_and_satmedmf_df32_sources_have_zero_double_lines():
    sources = {
        "satmedmf_pool_df32": gfk.build_satmedmf_gfs_pool_df32_source(),
        "samf_deep_df32": gfk.build_samf_warptiled_df32_source(
            _KDIR / "samf_deep_ccpp.cuh", _KDIR / "samf_deep_ccpp.json", 64, 1, 2
        )[0],
        "samf_shal_df32": gfk.build_samf_warptiled_df32_source(
            _KDIR / "samf_shal_ccpp.cuh", _KDIR / "samf_shal_ccpp.json", 64, 1, 2
        )[0],
        "samf_post_f32": gfk._samf_to_pure_f32((_KDIR / "samf_post.cu").read_text(encoding="utf-8")),
    }
    for label, src in sources.items():
        dbls = [
            (i, line.strip())
            for i, line in enumerate(_strip_c_comments(src).splitlines(), 1)
            if re.search(r"\bdouble\b", line)
        ]
        assert dbls == [], f"{label} leaked double lines: {dbls[:5]}"
