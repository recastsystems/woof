#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of the regional Thompson microphysics.

    python tools/ad/regional/gen_thompson.py --out DIR [--form wrf|closed|both]

Reads woof's own Thompson kernels (woof/core/kernels/thompson.cu) and the
vapour-fill kernel held in woof/core/microphysics.py, extracts each device
helper and the kernels the regional suite launches (for the five level-parallel
sedimentation kernels, their one-thread-per-column twins in thompson.cu, which
the engine keeps word-identical), and writes them once in forward mode
(``Dual<AD_REAL>``) and once in reverse mode (``RevVar<AD_REAL>``) against the
woof.ad header, with thompson_ad_manifest.json describing each kernel's
arguments.  Table lookups are piecewise constant: their derivative is zero.

Two forms, one per limiter the forward runs (woof.core.thompson_closed): ``wrf``
(thompson_ad_generated.cu, WRF's limiter: strict numerics, WOOF_THOMPSON_CLOSED=0,
a process outside WOOF-ArWen's doors) and ``closed`` (thompson_ad_generated_closed.cu,
from thompson.cu with woof/core/kernels/closed/thompson.cu.diff applied as the
engine applies it: the closed limiter, the default of fast numerics).  The
adjoint differentiates the form the forward compiled.

Called by tools/ad/regional/regen.py; a developer and CI tool.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[3]
THOMPSON_CU = ROOT / "woof" / "core" / "kernels" / "thompson.cu"
CLOSED_DIFF = ROOT / "woof" / "core" / "kernels" / "closed" / "thompson.cu.diff"
#: form -> (generated source, manifest), both written into --out
FORMS = {
    "wrf": ("thompson_ad_generated.cu", "thompson_ad_manifest.json"),
    "closed": ("thompson_ad_generated_closed.cu", "thompson_ad_manifest_closed.json"),
}
MICROPHYSICS_PY = ROOT / "woof" / "core" / "microphysics.py"
OUT_DIR = ROOT / "woof" / "ad" / "regional" / "families" / "thompson_mp" / "generated"
NOTICE = ("generated from gpuwm's transcription of WRF v4.6.1 module_mp_thompson.F (public domain; "
          "licenses/LICENSE-WRF-public-domain.txt) and carries that notice")


def engine_spelling(data: bytes) -> bytes:
    """Recast WOOF: microphysics.py as the engine spells it (the package woof -> gpuwm, settings WOOF_ -> GPUWM_).

    The committed derivatives keep the engine's bytes, so their header pins the engine's microphysics.py; WOOF's
    rename moves only these names in it (the vapour-fill CUDA source this generator reads keeps its bytes), and read
    back this way (its comments' product names, WOOF-ArWen and woof hex, too) the file is the engine's byte for byte.
    Without it the pin and regen --check named a forward source WOOF cannot have.
    """
    data = data.replace(b"WOOF-ArWen", b"ArWen").replace(b"woof hex", b"gpuwm-hex")   # product names in comments
    data = re.sub(rb"(?<![\w-])woof\b", b"gpuwm", data)
    return re.sub(rb"(?<![A-Za-z0-9_])WOOF_", b"GPUWM_", data)


def forward_sha256(form: str = "wrf") -> str:
    """sha256 of thompson.cu followed by microphysics.py (the two files read), and for the closed form
    the closed limiter's diff after them."""
    h = hashlib.sha256()
    h.update(THOMPSON_CU.read_bytes())
    h.update(engine_spelling(MICROPHYSICS_PY.read_bytes()))
    if form == "closed":
        h.update(CLOSED_DIFF.read_bytes())
    return h.hexdigest()


def forward_source(form: str = "wrf") -> str:
    """thompson.cu as the forward compiles it in ``form``: as written, or with the closed limiter's diff
    applied hunk by hunk, old text checked, by the engine's own function (woof.core.thompson_closed)."""
    src = THOMPSON_CU.read_text(encoding="utf-8")
    if form == "wrf":
        return src
    if form != "closed":
        raise ValueError(f"form {form!r}: wrf or closed")
    import sys
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from woof.core.micro_w30 import apply_unified_diff
    return apply_unified_diff(src, CLOSED_DIFF.read_text(encoding="utf-8"), label="thompson.cu",
                              directory="closed", switch="WOOF_THOMPSON_CLOSED")


def extract_function(src: str, name: str, include_template: bool = False) -> str:
    """Extract a complete C++/CUDA function definition (signature + brace-matched body)."""
    pat = re.compile(
        rf'(?:(?:template\s*<[^>]*>\s*)?(?:extern\s+"C"\s+)?(?:__global__|__device__)[^\n;{{]*\b{re.escape(name)}\s*\()',
        re.M,
    )
    m = pat.search(src)
    if not m:
        raise ValueError(f"Function {name!r} not found in source")
    start = m.start()
    if include_template:
        pre = src[:start].rstrip()
        tm = re.search(r'template\s*<[^>]*>\s*$', pre)
        if tm:
            start = tm.start()
    p = m.end() - 1
    depth = 0
    while p < len(src):
        if src[p] == '(':
            depth += 1
        elif src[p] == ')':
            depth -= 1
            if depth == 0:
                break
        p += 1
    brace_start = src.find('{', p)
    if brace_start < 0:
        raise ValueError(f"No body brace for {name!r}")
    b = brace_start
    depth = 0
    in_str = False
    in_line_comment = False
    in_block_comment = False
    while b < len(src):
        ch = src[b]
        nxt = src[b + 1] if b + 1 < len(src) else ''
        if in_line_comment:
            if ch == '\n':
                in_line_comment = False
        elif in_block_comment:
            if ch == '*' and nxt == '/':
                in_block_comment = False
                b += 1
        elif in_str:
            if ch == '\\':
                b += 1
            elif ch == '"':
                in_str = False
        else:
            if ch == '/' and nxt == '/':
                in_line_comment = True
                b += 1
            elif ch == '/' and nxt == '*':
                in_block_comment = True
                b += 1
            elif ch == '"':
                in_str = True
            elif ch == '{':
                depth += 1
            elif ch == '}':
                depth -= 1
                if depth == 0:
                    return src[start : b + 1]
        b += 1
    raise ValueError(f"Unclosed braces for {name!r}")


def strip_inactive_ifdefs(code: str) -> str:
    """Resolve `#ifdef GPUWM_USE_THETA_M`, `#ifndef GPUWM_USE_THETA_M`,
    and `#ifndef THOMPSON_NO_EXACT_SHORTCUTS` cleanly for default mp=8 build."""
    out_lines: list[str] = []
    stack: list[tuple[bool, bool]] = []
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("#ifdef GPUWM_USE_THETA_M"):
            parent = all(a for a, _ in stack)
            stack.append((parent and False, False))
            continue
        if s.startswith("#ifndef GPUWM_USE_THETA_M"):
            parent = all(a for a, _ in stack)
            stack.append((parent and True, False))
            continue
        if s.startswith("#ifdef THOMPSON_STRICT_ICE_FALL"):       # strict numerics' words: the tape records a default forecast
            stack.append((False, False))
            continue
        if s.startswith("#ifndef THOMPSON_STRICT_ICE_FALL"):
            stack.append((all(a for a, _ in stack), False))
            continue
        if s.startswith("#ifndef THOMPSON_NO_EXACT_SHORTCUTS"):
            parent = all(a for a, _ in stack)
            stack.append((parent and False, False))
            continue
        if s.startswith("#else") and stack:
            prev_active, _ = stack.pop()
            parent = all(a for a, _ in stack)
            stack.append((parent and (not prev_active), True))
            continue
        if s.startswith("#endif") and stack:
            stack.pop()
            continue
        if all(a for a, _ in stack):
            out_lines.append(line)
    return "\n".join(out_lines)


def split_sig_body(func_src: str) -> tuple[str, str, str]:
    """Return (header_before_params, params_str, body_inside_outer_braces)."""
    lp = func_src.find('(')
    depth = 0
    rp = lp
    while rp < len(func_src):
        if func_src[rp] == '(':
            depth += 1
        elif func_src[rp] == ')':
            depth -= 1
            if depth == 0:
                break
        rp += 1
    lb = func_src.find('{', rp)
    rb = func_src.rfind('}')
    return func_src[:lp].strip(), func_src[lp + 1 : rp].strip(), func_src[lb + 1 : rb]


def transform_body_to_ad(body: str, replace_tid: bool = False) -> str:
    """Mechanically transform float/double locals & casts in a CUDA body to `ad_t`."""
    body = strip_inactive_ifdefs(body)

    comments: list[str] = []
    def _save_comment(m):
        comments.append(m.group(0))
        return f"__AD_CMT_{len(comments)-1}__"
    body = re.sub(r'//[^\n]*|/\*.*?\*/', _save_comment, body, flags=re.S)

    protected: list[str] = []
    def _protect(m):
        protected.append(m.group(0))
        return f"__AD_PROT_{len(protected)-1}__"

    body = re.sub(r'\bconst\s+double\s+[a-zA-Z_]\w*\s*\[\s*\d+\s*\]', _protect, body)
    body = re.sub(r'\bconst\s+double\s*\*', _protect, body)
    body = re.sub(r'\(\s*const\s+float\s*\*\s*\)\s*0', _protect, body)
    body = re.sub(r'\(\s*float\s*\*\s*\)', _protect, body)
    body = re.sub(r'\(\s*const\s+float\s*\*\s*\)', _protect, body)

    # Replace value casts `(float)` and `(double)` -> `(ad_t)`
    body = re.sub(r'\(\s*(?:float|double)\s*\)', '(ad_t)', body)

    # Replace `float` and `double` local declarations (not followed by `*`) -> `ad_t`
    body = re.sub(r'\b(?:float|double)\b(?!\s*\*)', 'ad_t', body)

    # Replace `__float_as_uint(` -> `ad::ad_float_as_uint(`
    body = body.replace('__float_as_uint(', 'ad::ad_float_as_uint(')

    # Replace thread index computation when chunking
    if replace_tid:
        body = re.sub(
            r'(?:\(long long\)\s*)?blockIdx\.x\s*\*\s*blockDim\.x\s*\+\s*threadIdx\.x',
            '_ad_gidx',
            body,
        )
        body = re.sub(
            r'blockDim\.x\s*\*\s*blockIdx\.x\s*\+\s*threadIdx\.x',
            '_ad_gidx',
            body,
        )

    for i, tok in enumerate(protected):
        body = body.replace(f"__AD_PROT_{i}__", tok)
    for i, cmt in enumerate(comments):
        body = body.replace(f"__AD_CMT_{i}__", cmt)

    return body


def transform_scalar_helper(func_src: str) -> str:
    """Transform a scalar __device__ helper into `template <typename ad_t>`.
    First scalar value param deduces `ad_t`; subsequent value params use
    `typename ad::non_deduced<ad_t>::type` so mixed `(ad_t, float)` calls work."""
    header, params, body = split_sig_body(func_src)
    header_t = re.sub(r'\b(?:float|double)\b', 'ad_t', header)
    raw_params = [p.strip() for p in params.split(',') if p.strip()]
    new_params = []
    deduced_done = False
    for p in raw_params:
        if re.search(r'\b(?:float|double)\s*\*', p):
            new_params.append(re.sub(r'\b(?:float|double)\b', 'ad_t', p))
        elif re.search(r'\b(?:float|double)\b', p):
            if not deduced_done:
                new_params.append(re.sub(r'\b(?:float|double)\b', 'ad_t', p))
                deduced_done = True
            else:
                new_params.append(
                    re.sub(r'\b(?:float|double)\b', 'typename ad::non_deduced<ad_t>::type', p)
                )
        else:
            new_params.append(p)
    body_t = transform_body_to_ad(body, replace_tid=False)
    return f"template <typename ad_t>\n{header_t}(\n    " + ",\n    ".join(new_params) + f")\n{{{body_t}}}"


def transform_ptr_helper(func_src: str, replace_tid: bool = False,
                         add_gidx_param: bool = False) -> str:
    """Transform a __device__ helper taking float* / const float* array pointers into a
    template over `ad_t` and one pointer type `Ptr0, Ptr1, ...` per float* parameter."""
    header, params, body = split_sig_body(func_src)
    existing_tpl = ""
    tm = re.match(r'template\s*<([^>]*)>\s*(.*)', header, flags=re.S)
    if tm:
        existing_tpl = tm.group(1).strip()
        header = tm.group(2).strip()
    header_t = re.sub(r'\b(?:float|double)\b', 'ad_t', header)

    raw_params = [p.strip() for p in params.split(',') if p.strip()]
    tpl_args = []
    if existing_tpl:
        # Strip default template values if followed by more template params
        cleaned_tpl = [re.sub(r'\s*=.*$', '', x.strip()) for x in existing_tpl.split(',')]
        tpl_args.extend(cleaned_tpl)
    tpl_args.append("typename ad_t")

    new_params = []
    p_idx = 0
    for p in raw_params:
        # Strip any C++ default argument `= ...`
        p_nodef = re.sub(r'\s*=.*$', '', p).strip()
        m_ptr = re.match(
            r'^(?:const\s+)?float\s*\*\s*(?:__restrict__\s*)?([a-zA-Z_]\w*)$',
            p_nodef,
        )
        if m_ptr:
            pname = m_ptr.group(1)
            tname = f"Ptr{p_idx}"
            p_idx += 1
            tpl_args.append(f"typename {tname}")
            new_params.append(f"{tname}& {pname}")
        else:
            new_params.append(p_nodef)

    if add_gidx_param:
        new_params.append("int _ad_gidx")

    body_t = transform_body_to_ad(body, replace_tid=replace_tid)

    return (
        f"template <{', '.join(tpl_args)}>\n"
        f"{header_t}(\n    " + ",\n    ".join(new_params) + f")\n{{{body_t}}}"
    )


def make_table_index_helpers(src: str) -> str:
    """Keep thompson_decade_table_index[_double] & thompson_racg_index exact and passive."""
    f1 = extract_function(src, "thompson_decade_table_index")
    f2 = extract_function(src, "thompson_decade_table_index_double")
    f3 = extract_function(src, "thompson_racg_index")
    extra = """
template <typename ad_t>
__device__ __forceinline__ int thompson_decade_table_index(
    const ad_t& value, int first_exponent, int table_size)
{
    return thompson_decade_table_index((float)ad::ad_val(value), first_exponent, table_size);
}

template <typename ad_t>
__device__ __forceinline__ int thompson_decade_table_index_double(
    const ad_t& value, int first_exponent, int table_size)
{
    return thompson_decade_table_index_double((double)ad::ad_val(value), first_exponent, table_size);
}
"""
    return f1 + "\n\n" + f2 + "\n\n" + f3 + "\n" + extra


KERNEL_SPECS = [
    {
        "func_name": "thompson_adapter_prepare",
        "src_func": "thompson_adapter_prepare",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 21,
        "shared_reads": True,
        "default_max_nodes": 64,
        "args": [
            ("thb", "in_1d"),
            ("thp", "in_3d"),
            ("phb", "in_1d"),
            ("php", "in_3d"),
            ("th", "out_3d"),
            ("pii", "in_3d"),
            ("temperature", "out_3d"),
            ("dz", "out_3d"),
            ("saved_theta", "out_3d"),
            ("qc", "inout_3d"),
            ("qi", "inout_3d"),
            ("ni", "inout_3d"),
            ("qr", "inout_3d"),
            ("nr", "inout_3d"),
            ("qs", "inout_3d"),
            ("qg", "inout_3d"),
            ("entry_graupel", "out_3d"),
            ("warm_entry", "out_3d"),
            ("graupelncv", "out_2d_sub"),
            ("micro_columns", "out_2d_sub"),
            ("gravity", "scalar_f32"),
            ("size", "scalar_i32"),
            ("columns", "scalar_i32"),
            ("thb_full", "scalar_i32"),
            ("phb_full", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_adapter_entry",
        "src_func": "thompson_adapter_entry",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 10,
        "shared_reads": False,
        "default_max_nodes": 128,
        "args": [
            ("qc", "in_3d"),
            ("qi", "in_3d"),
            ("qr", "in_3d"),
            ("qs", "in_3d"),
            ("qg", "in_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("graupel_number_per_kg", "out_3d"),
            ("micro_columns", "passive_out"),
            ("size", "scalar_i32"),
            ("columns", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_frozen_vapor_cloud_network",
        "src_func": "thompson_frozen_vapor_cloud_network",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 44,
        "shared_reads": False,
        "default_max_nodes": 2048,
        "args": [
            ("qi", "inout_3d"),
            ("ni", "inout_3d"),
            ("qs", "inout_3d"),
            ("qg", "inout_3d"),
            ("qr", "inout_3d"),
            ("nr", "inout_3d"),
            ("temperature", "inout_3d"),
            ("pressure", "in_3d"),
            ("qv", "inout_3d"),
            ("qc", "inout_3d"),
            ("ice_deposition_partition", "table_f64"),
            ("ice_to_snow_mass", "table_f64"),
            ("ice_to_snow_number", "table_f64"),
            ("tcs_racs1", "table_f64"),
            ("tmr_racs1", "table_f64"),
            ("tcs_racs2", "table_f64"),
            ("tmr_racs2", "table_f64"),
            ("tcr_sacr1", "table_f64"),
            ("tms_sacr1", "table_f64"),
            ("tcr_sacr2", "table_f64"),
            ("tms_sacr2", "table_f64"),
            ("tnr_racs1", "table_f64"),
            ("tnr_racs2", "table_f64"),
            ("tnr_sacr1", "table_f64"),
            ("tnr_sacr2", "table_f64"),
            ("tcg_racg", "table_f64"),
            ("tmr_racg", "table_f64"),
            ("tcr_gacr", "table_f64"),
            ("tnr_racg", "table_f64"),
            ("tnr_gacr", "table_f64"),
            ("rain_to_ice_mass", "table_f64"),
            ("rain_to_ice_number", "table_f64"),
            ("rain_to_graupel_mass", "table_f64"),
            ("rain_to_graupel_number", "table_f64"),
            ("rain_cloud_efficiency", "table_f64"),
            ("cloud_to_ice_mass", "table_f64"),
            ("cloud_to_ice_number", "table_f64"),
            ("graupel_number_shadow", "inout_3d"),
            ("snow_velocity_boost", "inout_3d"),
            ("track_graupel_number", "scalar_i32"),
            ("include_snow_rime_conversion", "scalar_i32"),
            ("include_cold_rain", "scalar_i32"),
            ("include_cold_cloud", "scalar_i32"),
            ("dt", "scalar_f32"),
            ("size", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_warm_frozen_source_network",
        "src_func": "thompson_warm_frozen_source_network",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 31,
        "shared_reads": False,
        "default_max_nodes": 2048,
        "args": [
            ("qc", "inout_3d"),
            ("qr", "inout_3d"),
            ("nr", "inout_3d"),
            ("qs", "inout_3d"),
            ("qg", "inout_3d"),
            ("graupel_number_per_kg", "inout_3d"),
            ("graupel_melt_marker", "inout_3d"),
            ("snow_melt_marker", "inout_3d"),
            ("temperature", "inout_3d"),
            ("pressure", "in_3d"),
            ("qv", "inout_3d"),
            ("rain_cloud_efficiency", "table_f64"),
            ("snow_cloud_efficiency", "table_f64"),
            ("tcs_racs1", "table_f64"),
            ("tmr_racs1", "table_f64"),
            ("tcs_racs2", "table_f64"),
            ("tmr_racs2", "table_f64"),
            ("tcr_sacr1", "table_f64"),
            ("tms_sacr1", "table_f64"),
            ("tcr_sacr2", "table_f64"),
            ("tms_sacr2", "table_f64"),
            ("tnr_racs1", "table_f64"),
            ("tnr_racs2", "table_f64"),
            ("tnr_sacr1", "table_f64"),
            ("tnr_sacr2", "table_f64"),
            ("tcg_racg", "table_f64"),
            ("tmr_racg", "table_f64"),
            ("tcr_gacr", "table_f64"),
            ("tnr_racg", "table_f64"),
            ("tnr_gacr", "table_f64"),
            ("dt", "scalar_f32"),
            ("size", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_cloud_saturation_adjust_with_presence",
        "src_func": "thompson_cloud_saturation_adjust_with_presence",
        "mode": "point",
        "size_expr": "n",
        "size_arg_idx": 8,
        "shared_reads": False,
        "default_max_nodes": 256,
        "args": [
            ("temperature", "inout_3d"),
            ("pressure", "in_3d"),
            ("qv", "inout_3d"),
            ("qc", "inout_3d"),
            ("reference_density", "inout_3d"),
            ("reference_temperature", "inout_3d"),
            ("condensation_marker", "inout_3d"),
            ("cloud_presence", "inout_3d"),
            ("n", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_rain_evaporation_with_density_history_and_presence",
        "src_func": "thompson_rain_evaporation_with_density_history_and_presence",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 10,
        "shared_reads": False,
        "default_max_nodes": 256,
        "impl_call": (
            "thompson_rain_evaporation_impl<ad_t>("
            "qr, nr, temperature, pressure, qv, reference_density, _ad_null0, "
            "graupel_melt_marker, source_density, condensation_marker, dt, size, true, _ad_gidx);"
        ),
        "args": [
            ("qr", "inout_3d"),
            ("nr", "inout_3d"),
            ("temperature", "inout_3d"),
            ("pressure", "in_3d"),
            ("qv", "inout_3d"),
            ("reference_density", "inout_3d"),
            ("graupel_melt_marker", "passive_in"),
            ("source_density", "in_3d"),
            ("condensation_marker", "passive_in"),
            ("dt", "scalar_f32"),
            ("size", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_cloud_sediment_levels_64_with_density_and_masks",
        "src_func": "thompson_cloud_sediment_64_with_density_and_masks",
        "mode": "col",
        "size_expr": "ny * nx",
        "ny_arg_idx": 11,
        "nx_arg_idx": 12,
        "ncol_expr": "ny * nx",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 8192,
        "impl_call": (
            "thompson_cloud_sediment_held_density_impl<64, ad_t>("
            "qc, temperature, pressure, qv, reference_density, "
            "rain_active_columns, cloud_active_columns, vertical_velocity, dz, "
            "dt, nz, ny, nx, _ad_gidx);"
        ),
        "args": [
            ("qc", "inout_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("reference_density", "in_3d"),
            ("rain_active_columns", "passive_in"),
            ("cloud_active_columns", "passive_in"),
            ("vertical_velocity", "in_3d"),
            ("dz", "in_3d"),
            ("dt", "scalar_f32"),
            ("nz", "scalar_i32"),
            ("ny", "scalar_i32"),
            ("nx", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_ice_sediment_levels_64_with_density",
        "src_func": "thompson_ice_sediment_64_with_density",
        "mode": "col",
        "size_expr": "ny * nx",
        "ny_arg_idx": 13,
        "nx_arg_idx": 14,
        "ncol_expr": "ny * nx",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 16384,
        "impl_call": (
            "thompson_ice_sediment_impl<64, ad_t>("
            "qi, ni, temperature, pressure, qv, reference_density, dz, "
            "rainnc, rainncv, snownc, snowncv, dt, nz, ny, nx, _ad_gidx);"
        ),
        "args": [
            ("qi", "inout_3d"),
            ("ni", "inout_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("reference_density", "in_3d"),
            ("dz", "in_3d"),
            ("rainnc", "inout_2d"),
            ("rainncv", "inout_2d"),
            ("snownc", "inout_2d"),
            ("snowncv", "inout_2d"),
            ("dt", "scalar_f32"),
            ("nz", "scalar_i32"),
            ("ny", "scalar_i32"),
            ("nx", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_snow_sediment_levels_64_with_rain_profile_and_presence",
        "src_func": "thompson_snow_sediment_64_with_rain_profile_and_presence",
        "mode": "col",
        "size_expr": "ny * nx",
        "ny_arg_idx": 19,
        "nx_arg_idx": 20,
        "ncol_expr": "ny * nx",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 16384,
        "impl_call": (
            "thompson_snow_sediment_impl<64, true, ad_t>("
            "qs, snow_melt_marker, melt_rain_qr, melt_rain_nr, "
            "temperature, pressure, qv, reference_density, reference_temperature, "
            "velocity_boost, dz, rainnc, rainncv, snownc, snowncv, "
            "accumulate_surface, dt, nz, ny, nx, melt_rain_density, _ad_gidx);"
        ),
        "args": [
            ("qs", "inout_3d"),
            ("snow_melt_marker", "passive_in"),
            ("melt_rain_qr", "in_3d"),
            ("melt_rain_nr", "in_3d"),
            ("melt_rain_density", "in_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("reference_density", "in_3d"),
            ("reference_temperature", "in_3d"),
            ("velocity_boost", "in_3d"),
            ("dz", "in_3d"),
            ("rainnc", "inout_2d"),
            ("rainncv", "inout_2d"),
            ("snownc", "inout_2d"),
            ("snowncv", "inout_2d"),
            ("accumulate_surface", "scalar_i32"),
            ("dt", "scalar_f32"),
            ("nz", "scalar_i32"),
            ("ny", "scalar_i32"),
            ("nx", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_graupel_sediment_levels_64_with_density_and_column_mask_and_shadow",
        "src_func": "thompson_graupel_sediment_64_with_density_and_column_mask_and_shadow",
        "mode": "col",
        "size_expr": "ny * nx",
        "ny_arg_idx": 15,
        "nx_arg_idx": 16,
        "ncol_expr": "ny * nx",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 16384,
        "impl_call": (
            "if (active_columns[_ad_gidx] == 0.0f) return;\n    "
            "thompson_graupel_sediment_impl<64, true, ad_t>("
            "qg, _ad_null0, graupel_number_shadow, temperature, pressure, qv, "
            "reference_density, dz, rainnc, rainncv, graupelnc, graupelncv, "
            "accumulate_surface, dt, nz, ny, nx, _ad_gidx);"
        ),
        "args": [
            ("qg", "inout_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("reference_density", "in_3d"),
            ("dz", "in_3d"),
            ("rainnc", "inout_2d"),
            ("rainncv", "inout_2d"),
            ("graupelnc", "inout_2d"),
            ("graupelncv", "inout_2d"),
            ("active_columns", "passive_in"),
            ("graupel_number_shadow", "inout_3d"),
            ("accumulate_surface", "scalar_i32"),
            ("dt", "scalar_f32"),
            ("nz", "scalar_i32"),
            ("ny", "scalar_i32"),
            ("nx", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_rain_sediment_levels_64_with_presence",
        "src_func": "thompson_rain_sediment_64_with_presence",
        "mode": "col",
        "size_expr": "ny * nx",
        "ny_arg_idx": 12,
        "nx_arg_idx": 13,
        "ncol_expr": "ny * nx",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 16384,
        "impl_call": (
            "thompson_rain_sediment_impl<64, true, ad_t>("
            "qr, nr, temperature, pressure, qv, reference_density, dz, "
            "rainnc, rainncv, accumulate_surface, dt, nz, ny, nx, _ad_gidx);"
        ),
        "args": [
            ("qr", "inout_3d"),
            ("nr", "inout_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("reference_density", "in_3d"),
            ("dz", "in_3d"),
            ("rainnc", "inout_2d"),
            ("rainncv", "inout_2d"),
            ("accumulate_surface", "scalar_i32"),
            ("dt", "scalar_f32"),
            ("nz", "scalar_i32"),
            ("ny", "scalar_i32"),
            ("nx", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_final_phase_cleanup_with_columns",
        "src_func": "thompson_final_phase_cleanup_with_columns",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 8,
        "shared_reads": False,
        "default_max_nodes": 128,
        "impl_call": (
            "thompson_final_phase_cleanup_impl<ad_t>("
            "qc, qi, ni, temperature, pressure, qv, micro_columns, ncol, _ad_gidx);"
        ),
        "args": [
            ("qc", "inout_3d"),
            ("qi", "inout_3d"),
            ("ni", "inout_3d"),
            ("temperature", "inout_3d"),
            ("pressure", "in_3d"),
            ("qv", "inout_3d"),
            ("micro_columns", "passive_in"),
            ("ncol", "scalar_i32"),
            ("size", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_classic_graupel_number_finalize",
        "src_func": "thompson_classic_graupel_number_finalize",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 5,
        "shared_reads": False,
        "default_max_nodes": 128,
        "args": [
            ("qg", "inout_3d"),
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("graupel_number_per_kg", "inout_3d"),
            ("size", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_effective_radius",
        "src_func": "thompson_effective_radius",
        "mode": "point",
        "size_expr": "n",
        "size_arg_idx": 10,
        "shared_reads": False,
        "default_max_nodes": 256,
        "args": [
            ("temperature", "in_3d"),
            ("pressure", "in_3d"),
            ("qv", "in_3d"),
            ("qc", "in_3d"),
            ("qi", "in_3d"),
            ("ni", "in_3d"),
            ("qs", "in_3d"),
            ("effc", "out_3d"),
            ("effi", "out_3d"),
            ("effs", "out_3d"),
            ("n", "scalar_i32"),
        ],
    },
    {
        "func_name": "thompson_negative_vapour_fill",
        "src_func": "thompson_negative_vapour_fill",
        "mode": "col",
        "size_expr": "(int)ncol",
        "ncol_arg_idx": 2,
        "ncol_expr": "(int)ncol",
        "nz_expr": "nz",
        "shared_reads": False,
        "default_max_nodes": 512,
        "from_microphysics": True,
        "args": [
            ("qv", "inout_3d"),
            ("nz", "scalar_i32"),
            ("ncol", "scalar_i64"),
        ],
    },
    {
        "func_name": "thompson_adapter_finish",
        "src_func": "thompson_adapter_finish",
        "mode": "point",
        "size_expr": "size",
        "size_arg_idx": 12,
        "shared_reads": False,
        "default_max_nodes": 64,
        "args": [
            ("temperature", "in_3d"),
            ("pii", "in_3d"),
            ("th", "out_3d"),
            ("thp", "inout_3d"),
            ("h_diabatic", "inout_3d"),
            ("rainncv", "in_2d"),
            ("snowncv", "in_2d"),
            ("graupelncv", "in_2d"),
            ("sr", "out_2d_sub"),
            ("limit", "scalar_f32"),
            ("dt", "scalar_f32"),
            ("no_mp_heating", "scalar_i32"),
            ("size", "scalar_i32"),
            ("columns", "scalar_i32"),
        ],
    },
]


def emit_kernel_pair(spec: dict, thompson_src: str, vapour_fill_src: str) -> tuple[str, dict]:
    fname = spec["func_name"]
    mode = spec["mode"]
    args = spec["args"]

    if "impl_call" in spec:
        body_code = "    ad::NullSlot<ad_t> _ad_null0;\n    " + spec["impl_call"] + "\n"
    else:
        raw_src = vapour_fill_src if spec.get("from_microphysics") else thompson_src
        func_src = extract_function(raw_src, spec["src_func"])
        _, _, raw_body = split_sig_body(func_src)
        body_code = transform_body_to_ad(raw_body, replace_tid=True)
        body_code = body_code.replace(
            "thompson_cloud_saturation_adjust_impl(",
            "thompson_cloud_saturation_adjust_impl<ad_t>(",
        )
        body_code = body_code.replace(
            "thompson_classic_graupel_number(",
            "thompson_classic_graupel_number<ad_t>(",
        )
        body_code = body_code.replace(
            "thompson_level_has_microphysics(",
            "thompson_level_has_microphysics<ad_t>(",
        )

    tl_params: list[str] = []
    ad_params: list[str] = []
    tl_setup: list[str] = []
    ad_setup: list[str] = []
    ad_grad_ptrs: list[str] = []
    meta_args: list[dict] = []

    arr_id = 0
    for idx_a, (aname, role) in enumerate(args):
        if role in ("in_3d", "in_2d", "in_1d"):
            tl_params.append(f"const float* __restrict__ _ad_v_{aname}")
            tl_params.append(f"const double* __restrict__ _ad_d_{aname}")
            ad_params.append(f"const float* __restrict__ _ad_v_{aname}")
            ad_params.append(f"double* __restrict__ _ad_g_{aname}")
            tl_setup.append(f"    ad::ReadPtr<ad_t> {aname}{{_ad_v_{aname}, _ad_d_{aname}}};")
            ad_setup.append(f"    ad::ReadPtr<ad_t> {aname}{{_ad_v_{aname}, &_ad_tape, {arr_id}u}};")
            ad_grad_ptrs.append(f"_ad_g_{aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": arr_id})
            arr_id += 1
        elif role in ("inout_3d", "inout_2d"):
            # No `__restrict__` on any view of an in-out array (cuda-ad-gen's rule,
            # codegen.rs emit_kernel): a const restrict view of a word the kernel
            # also writes may be read through the non-coherent path, which on
            # sm_89 returns the word as it came in (tests/test_ad_restrict_gpu.py).
            tl_params.append(f"const float* _ad_vin_{aname}")
            tl_params.append(f"const double* _ad_din_{aname}")
            tl_params.append(f"double* _ad_dout_{aname}")
            ad_params.append(f"const float* _ad_vin_{aname}")
            ad_params.append(f"const double* _ad_gy_{aname}")
            ad_params.append(f"double* _ad_gx_{aname}")
            if mode == "col" and role == "inout_3d":
                ncol_e = spec["ncol_expr"]
                nz_e = spec["nz_expr"]
                tl_setup.append(
                    f"    ad::ColSlot<ad_t, 64> {aname}(_ad_vin_{aname}, _ad_din_{aname}, _ad_dout_{aname}, (size_t)_ad_gidx, (size_t)({ncol_e}), {nz_e});"
                )
                ad_setup.append(
                    f"    ad::ColSlot<ad_t, 64> {aname}(_ad_vin_{aname}, _ad_gy_{aname}, &_ad_tape, {arr_id}u, (size_t)_ad_gidx, (size_t)({ncol_e}), {nz_e}, true);"
                )
            else:
                tl_setup.append(
                    f"    ad::PointSlot<ad_t> {aname}(_ad_vin_{aname}, _ad_din_{aname}, _ad_dout_{aname}, (size_t)_ad_gidx, true);"
                )
                ad_setup.append(
                    f"    ad::PointSlot<ad_t> {aname}(_ad_vin_{aname}, _ad_gy_{aname}, &_ad_tape, {arr_id}u, (size_t)_ad_gidx, true, true);"
                )
            ad_grad_ptrs.append(f"_ad_gx_{aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": arr_id})
            arr_id += 1
        elif role in ("out_3d", "out_2d", "out_2d_sub"):
            tl_params.append(f"const float* __restrict__ _ad_vin_{aname}")
            tl_params.append(f"double* __restrict__ _ad_dout_{aname}")
            ad_params.append(f"const float* __restrict__ _ad_vin_{aname}")
            ad_params.append(f"const double* __restrict__ _ad_gy_{aname}")
            act_expr = "(_ad_gidx < columns)" if role == "out_2d_sub" else "true"
            tl_setup.append(
                f"    ad::PointSlot<ad_t> {aname}(_ad_vin_{aname}, nullptr, _ad_dout_{aname}, (size_t)_ad_gidx, {act_expr});"
            )
            ad_setup.append(
                f"    ad::PointSlot<ad_t> {aname}(_ad_vin_{aname}, _ad_gy_{aname}, &_ad_tape, 0u, (size_t)_ad_gidx, false, {act_expr});"
            )
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "passive_in":
            tl_params.append(f"const float* __restrict__ _ad_p_{aname}")
            ad_params.append(f"const float* __restrict__ _ad_p_{aname}")
            tl_setup.append(f"    ad::PassiveReadPtr<ad_t> {aname}{{_ad_p_{aname}}};")
            ad_setup.append(f"    ad::PassiveReadPtr<ad_t> {aname}{{_ad_p_{aname}}};")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "passive_out":
            tl_params.append(f"float* __restrict__ _ad_pout_{aname}")
            ad_params.append(f"float* __restrict__ _ad_pout_{aname}")
            tl_setup.append(f"    ad::PassiveOutSlot<ad_t> {aname};")
            ad_setup.append(f"    ad::PassiveOutSlot<ad_t> {aname};")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "table_f64":
            tl_params.append(f"const double* __restrict__ {aname}")
            ad_params.append(f"const double* __restrict__ {aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "scalar_f32":
            tl_params.append(f"float {aname}")
            ad_params.append(f"float {aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "scalar_i32":
            tl_params.append(f"int {aname}")
            ad_params.append(f"int {aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        elif role == "scalar_i64":
            tl_params.append(f"long long {aname}")
            ad_params.append(f"long long {aname}")
            meta_args.append({"orig_idx": idx_a, "name": aname, "role": role, "arr_id": None})
        else:
            raise ValueError(f"Unknown role: {role}")

    tl_params.extend(["int _ad_chunk_offset", "int _ad_chunk_size"])
    ad_params.extend([
        "int _ad_chunk_offset",
        "int _ad_chunk_size",
        "ad::RevNode<double>* _ad_tape_nodes",
        "double* _ad_tape_adj",
        "size_t _ad_tape_max_threads",
        "uint32_t _ad_tape_max_nodes",
        "int* _ad_tape_overflow",
        "int _ad_use_atomic",
        "uint32_t* _ad_thread_n_nodes",
        "uint32_t* _ad_peak_nodes",
    ])

    size_e = spec["size_expr"]
    n_grad = len(ad_grad_ptrs)
    grad_arr_decl = (
        f"    double* _ad_grad_inputs[{max(n_grad, 1)}] = "
        f"{{ {', '.join(ad_grad_ptrs) if ad_grad_ptrs else 'nullptr'} }};"
    )

    tl_params_text = ',\n    '.join(tl_params)
    tl_code = f"""
extern "C" __global__ void {fname}_tl(
    {tl_params_text})
{{
    using ad_t = ad::Dual<double>;
    using namespace ad;
    using namespace thompson_ad_detail;
    const int _ad_tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (_ad_tid >= _ad_chunk_size) return;
    const int _ad_gidx = _ad_chunk_offset + _ad_tid;
    if (_ad_gidx >= ({size_e})) return;
{chr(10).join(tl_setup)}
{body_code}
}}
"""

    ad_params_text = ',\n    '.join(ad_params)
    ad_code = f"""
extern "C" __global__ void {fname}_ad(
    {ad_params_text})
{{
    using ad_t = ad::RevVar<double>;
    using namespace ad;
    using namespace thompson_ad_detail;
    const int _ad_tid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (_ad_tid >= _ad_chunk_size) return;
    const int _ad_gidx = _ad_chunk_offset + _ad_tid;
    if (_ad_gidx >= ({size_e})) return;
    ad::RevTape<double> _ad_tape(
        _ad_tape_nodes, _ad_tape_adj, (size_t)_ad_tid, _ad_tape_max_threads,
        _ad_tape_max_nodes, _ad_tape_overflow, _ad_thread_n_nodes, _ad_peak_nodes);
{grad_arr_decl}
    ad::RevSweepGuard<double> _ad_sweep_guard{{&_ad_tape, _ad_grad_inputs, _ad_use_atomic == 1, _ad_use_atomic == 2}};
{chr(10).join(ad_setup)}
{body_code}
}}
"""

    manifest_entry = {
        "func_name": fname,
        "tl_name": f"{fname}_tl",
        "ad_name": f"{fname}_ad",
        "mode": mode,
        "shared_reads": spec["shared_reads"],
        "default_max_nodes": spec["default_max_nodes"],
        "n_grad_arrays": n_grad,
        "size_arg_idx": spec.get("size_arg_idx"),
        "ny_arg_idx": spec.get("ny_arg_idx"),
        "nx_arg_idx": spec.get("nx_arg_idx"),
        "ncol_arg_idx": spec.get("ncol_arg_idx"),
        "args": meta_args,
    }
    return tl_code + "\n" + ad_code, manifest_entry


def main(form: str = "wrf") -> None:
    thompson_src = forward_source(form)
    mp_py = MICROPHYSICS_PY.read_text(encoding="utf-8")
    vm = re.search(r'_THOMPSON_VAPOUR_FILL_SOURCE\s*=\s*r"""(.*?)"""', mp_py, flags=re.S)
    if not vm:
        raise RuntimeError("Could not find _THOMPSON_VAPOUR_FILL_SOURCE in microphysics.py")
    vapour_fill_src = vm.group(1)

    parts: list[str] = []
    sha = forward_sha256(form)
    # (WOOF) the committed derivatives keep the engine's bytes: the header names its files as the engine does.
    applied = (" with gpuwm/core/kernels/closed/thompson.cu.diff applied (the closed limiter,"
               " gpuwm.core.thompson_closed)" if form == "closed" else "")
    parts.append("// Generated by tools/ad/regional/gen_thompson.py from gpuwm/core/kernels/thompson.cu"
                 f"{applied}. Do not edit: regenerate.\n"
                 f"// Forward source sha256: {sha}\n"
                 f"// Notice: {NOTICE}\n"
                 "#include \"thompson_ad_support.cuh\"\n")
    parts.append("""namespace thompson_ad_detail {
using namespace ad;
""")

    for cname in ("thompson_sa", "thompson_sb"):
        m = re.search(
            rf'__device__\s+__constant__\s+float\s+{cname}\s*\[10\]\s*=\s*\{{[^}}]*\}};',
            thompson_src,
            flags=re.S,
        )
        if not m:
            raise RuntimeError(f"Constant {cname} not found")
        parts.append(m.group(0) + "\n")

    scalar_helpers = [
        "thompson_field_a",
        "thompson_field_b",
        "thompson_rslf",
        "thompson_rsif",
        "thompson_theta_e",
        "thompson_t_dew",
        "thompson_t_lcl",
        "thompson_theta_wetb",
        "thompson_temperature_from_theta_e",
        "thompson_wet_bulb_temperature",
        "thompson_bound_rain_number",
        "thompson_prepare_entry_rain_distribution",
        "thompson_bound_ice_number",
    ]
    for h in scalar_helpers:
        fsrc = extract_function(thompson_src, h)
        parts.append(transform_scalar_helper(fsrc) + "\n")

    parts.append(make_table_index_helpers(thompson_src) + "\n")

    ptr_helpers = [
        ("thompson_level_has_microphysics", False, False, False),
        ("thompson_classic_graupel_number", False, False, False),
        ("thompson_cloud_saturation_adjust_impl", False, False, False),
        ("thompson_rain_evaporation_impl", False, True, True),
        ("thompson_final_phase_cleanup_impl", False, False, False),
        ("thompson_rain_sediment_impl", True, True, True),
        ("thompson_ice_sediment_impl", True, True, True),
        ("thompson_cloud_sediment_held_density_impl", True, True, True),
        ("thompson_snow_sediment_impl", True, True, True),
        ("thompson_graupel_sediment_impl", True, True, True),
    ]
    for h, inc_tpl, rep_tid, add_gidx in ptr_helpers:
        fsrc = extract_function(thompson_src, h, include_template=inc_tpl)
        parts.append(transform_ptr_helper(fsrc, replace_tid=rep_tid, add_gidx_param=add_gidx) + "\n")

    parts.append("} // namespace thompson_ad_detail\n")

    manifest: dict[str, dict] = {}
    for spec in KERNEL_SPECS:
        kcode, mentry = emit_kernel_pair(spec, thompson_src, vapour_fill_src)
        parts.append(kcode)
        manifest[spec["func_name"]] = mentry

    for noop_name in ("thompson_adapter_masks", "thompson_hydrometeor_column_mask"):
        manifest[noop_name] = {
            "func_name": noop_name,
            "mode": "noop_mask",
            "args": [],
        }

    out_cu = OUT_DIR / FORMS[form][0]
    out_manifest = OUT_DIR / FORMS[form][1]
    out_cu.write_text("\n".join(parts), encoding="utf-8")
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=pathlib.Path, default=OUT_DIR)
    ap.add_argument("--form", choices=(*FORMS, "both"), default="both",
                    help="the limiter whose derivative is generated (default: both)")
    cli = ap.parse_args()
    OUT_DIR = cli.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in (FORMS if cli.form == "both" else (cli.form,)):
        main(f)
