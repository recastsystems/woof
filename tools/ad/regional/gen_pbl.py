#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of the regional surface layer, YSU and Noah.

    python tools/ad/regional/gen_pbl.py --generator PATH --out DIR

Reads woof's own kernels (woof/core/kernels: sfclay.cu + sfclay_classic.cuh,
ysu_480.cu + ysu_480_topo.cuh, noah.cu), and for the derivative copies only:
drops preprocessor branches the build does not take; replaces the float32
maths routines (the bit-exact atan, log ratio, expm1, tanh, log10 and integer
power) by the standard functions, whose derivatives the AD header knows;
evaluates in AD_REAL the two expressions the engine evaluates in binary64
(YSU's non-finite fallback of the velocity-scale product, Noah's energy-balance
residual), so their derivatives are carried rather than dropped; then runs
cuda-ad-gen (tools/ad/cuda-ad-gen) and wraps each column's in-out arrays so
every write is exact.  The engine's own kernels are never changed: the
forward that runs is always the engine's.

Called by tools/ad/regional/regen.py; a developer and CI tool, never run on a
user's machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KDIR = ROOT / "woof" / "core" / "kernels"
LOCAL_DIR = ROOT / "woof" / "ad" / "regional" / "families" / "pbl_sfclay_noah"
OUT_DIR = LOCAL_DIR / "generated"
WORK_DIR = Path(tempfile.gettempdir())
RUST_AD_GEN = Path("cuda-ad-gen")

#: stem -> forward files read (first one names the derivative)
SOURCES = {
    "sfclay": ("sfclay.cu", "sfclay_classic.cuh"),
    "ysu_480": ("ysu_480.cu", "ysu_480_topo.cuh"),
    "noah_column": ("noah.cu",),
}
_WRF = "generated from gpuwm's transcription of WRF v4.6.1 {} (public domain; licenses/LICENSE-WRF-public-domain.txt) and carries that notice"
NOTICES = {
    "sfclay": _WRF.format("module_sf_sfclayrev.F / sf_sfclayrev.F90"),
    "ysu_480": _WRF.format("bl_ysu.F90"),
    "noah_column": _WRF.format("module_sf_noahdrv.F / module_sf_noahlsm.F"),
}


#: what the derivative copies of sfclay.cu, ysu_480.cu / ysu_480_topo.cuh and
#: noah.cu are preprocessed with: their `#ifdef GPUWM_AD_MODE` arms are taken
#: (the arms the forward carries for the derivative tool), and their
#: `#ifndef AD_WIDE` fallbacks dropped, so AD_WIDE and the AD_WIDEN family of
#: macros are the generator's and the AD header's.  Every other
#: conditional is resolved as the default forward build resolves it.
#: sfclay_classic.cuh is not: its float routines become `real` below, and its
#: AD arms (ad_t overloads of the same routines, for the reach generator)
#: would then define them twice.
AD_HOOK_DEFINES = {"GPUWM_AD_MODE": 1, "AD_WIDE": 1}


def forward_sha256(files) -> str:
    """sha256 of the forward files read, concatenated in the listed order."""
    h = hashlib.sha256()
    for name in files:
        h.update((KDIR / name).read_bytes())
    return h.hexdigest()


def strip_inactive_pp(src: str, defines: dict[str, int] | None = None) -> str:
    """Strip inactive #if/#ifdef/#ifndef/#else/#endif blocks for known defines."""
    defs = dict(defines or {})
    out = []
    # stack entries: (parent_active, this_branch_active, any_branch_taken)
    stack: list[tuple[bool, bool, bool]] = []

    def eval_cond(expr: str) -> bool:
        expr = re.sub(r"//.*", "", expr).strip()
        expr = re.sub(r"/\*.*?\*/", "", expr).strip()
        # Handle || and &&
        if "||" in expr:
            return any(eval_cond(p) for p in expr.split("||"))
        if "&&" in expr:
            return all(eval_cond(p) for p in expr.split("&&"))
        if expr.startswith("!"):
            return not eval_cond(expr[1:])
        m = re.match(r"defined\s*\(\s*([A-Za-z_]\w*)\s*\)", expr)
        if m:
            return m.group(1) in defs
        if expr.isdigit():
            return int(expr) != 0
        if re.fullmatch(r"[A-Za-z_]\w*", expr):
            return bool(defs.get(expr, 0))
        return False

    for line in src.splitlines(keepends=True):
        s = line.lstrip()
        if s.startswith("#"):
            m_ifdef = re.match(r"#\s*ifdef\s+([A-Za-z_]\w*)", s)
            m_ifndef = re.match(r"#\s*ifndef\s+([A-Za-z_]\w*)", s)
            m_if = re.match(r"#\s*if\s+(.*)", s)
            m_elif = re.match(r"#\s*elif\s+(.*)", s)
            m_else = re.match(r"#\s*else\b", s)
            m_endif = re.match(r"#\s*endif\b", s)
            if m_ifdef or m_ifndef or m_if:
                parent_act = all(st[1] for st in stack)
                if m_ifdef:
                    cond = m_ifdef.group(1) in defs
                elif m_ifndef:
                    cond = m_ifndef.group(1) not in defs
                else:
                    cond = eval_cond(m_if.group(1))
                act = parent_act and cond
                stack.append((parent_act, act, cond))
                continue
            elif m_elif:
                parent_act, _, any_taken = stack.pop()
                cond = (not any_taken) and eval_cond(m_elif.group(1))
                act = parent_act and cond
                stack.append((parent_act, act, any_taken or cond))
                continue
            elif m_else:
                parent_act, _, any_taken = stack.pop()
                act = parent_act and (not any_taken)
                stack.append((parent_act, act, True))
                continue
            elif m_endif:
                stack.pop()
                continue
        if all(st[1] for st in stack):
            out.append(line)
    return "".join(out)


def replace_func_body(src: str, sig_regex: str, replacement: str) -> str:
    """Replace an entire C/CUDA function (from match start through its matching '}')."""
    m = re.search(sig_regex, src, flags=re.MULTILINE)
    if not m:
        raise ValueError(f"Pattern not found: {sig_regex}")
    brace_start = src.index("{", m.start())
    depth = 0
    i = brace_start
    while i < len(src):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[:m.start()] + replacement + src[i + 1:]
        i += 1
    raise ValueError(f"Unmatched brace for {sig_regex}")


#: sfclay_classic.cuh routines cuda-ad-gen treats as passive bit-exact helpers
#: (parser.rs is_passive_math_helper_name): it keeps their float bodies for
#: values and emits the derivative overloads itself (atan, log(num/z0)).
CLASSIC_PASSIVE_HELPERS = ("surface_le_zero", "surface_lt_zero", "sfc_classic_atanf", "sfc_log_zratio")


def float_to_real_except(src: str, keep: tuple[str, ...]) -> str:
    """`float` -> `real` (whole words) outside the definitions of the functions named in `keep`."""
    spans = []
    for name in keep:
        m = re.search(rf"__device__[^;{{}}]*?\b{name}\s*\(", src)
        if not m:
            raise ValueError(f"passive helper {name} not found")
        depth, i = 0, src.index("{", m.end())
        while True:
            depth += {"{": 1, "}": -1}.get(src[i], 0)
            if depth == 0:
                break
            i += 1
        spans.append((m.start(), i + 1))
    out, pos = [], 0
    for a, b in sorted(spans):
        out.append(re.sub(r"\bfloat\b", "real", src[pos:a]))
        out.append(src[a:b])
        pos = b
    out.append(re.sub(r"\bfloat\b", "real", src[pos:]))
    return "".join(out)


def run_cuda_ad_gen(src_path: Path, kernel: str, spec: dict, stem: str) -> tuple[Path, Path, Path]:
    spec_path = WORK_DIR / f"{stem}_spec.json"
    spec_path.write_text(json.dumps({"kernels": spec}, indent=2))
    files = SOURCES[stem]
    cmd = [
        str(RUST_AD_GEN),
        "--input", str(src_path),
        "--kernel", kernel,
        "--spec", str(spec_path),
        "--out-dir", str(OUT_DIR),
        "--scalar-type", "real",
        "--stem", stem,
        "--source-label", "gpuwm/core/kernels/" + files[0],
        "--source-sha256", forward_sha256(files),
        "--notice", NOTICES[stem],
        "--strip-comments",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"cuda-ad-gen failed for {stem}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return (
        OUT_DIR / f"{stem}_tl.cu",
        OUT_DIR / f"{stem}_ad.cu",
        OUT_DIR / f"{stem}_ad_meta.json",
    )


def ensure_real_alias(p: Path) -> None:
    txt = p.read_text()
    txt = re.sub(
        r"(using ad_t = ad::(?:Dual|RevVar)<ad_scalar_t>;)",
        r"\1\nusing real = ad_t;",
        txt,
        count=1,
    )
    p.write_text(txt)

def patch_colcell_kernel(
    cu_path: Path,
    mode: str,  # "ad" or "tl"
    kernel_name: str,
    col_expr: str,
    plane_expr: str | None,
    inout_2d: list[str],
    out_2d: list[str],
    inout_4l: list[str],
    idx_bound_expr: str,
) -> None:
    """Replace ad_inout_ptr / ad_out_ptr locals in the __global__ wrapper with
    RAII ColCellRev2D/4L (AD) or ColCellDual2D/4L (TL) so EVERY early return,
    conditional write, read-after-write, and multi-write is exact.
    """
    src = cu_path.read_text()
    src = src.replace('#include "ad_dual_rev.cuh"', '#include "ad_gpuwm_compat.cuh"')

    k_marker = f"void {kernel_name}_{mode}("
    k_pos = src.index(k_marker)
    body_start = src.index("{", k_pos)
    # Find where the pointer setup ends (right before the original kernel body)
    # In cuda-ad-gen output, pointer bindings are lines starting with
    # `    ad_in_ptr `, `    ad_out_ptr `, `    ad_inout_ptr `
    header_part = src[:body_start]
    body_part = src[body_start:]

    lines = body_part.splitlines(keepends=True)
    new_lines = []
    inserted_col_setup = False
    all_2d = set(inout_2d) | set(out_2d)
    all_4l = set(inout_4l)

    for line in lines:
        # Insert _ad_col / _ad_act right after _ad_guard (in AD) or right after `using namespace ad;` (in TL)
        if not inserted_col_setup:
            if (mode == "ad" and "RevSweepGuard" in line) or (mode == "tl" and "using namespace ad;" in line):
                new_lines.append(line)
                new_lines.append(f"    size_t _ad_col = (size_t)({col_expr});\n")
                new_lines.append(f"    bool _ad_act = ({idx_bound_expr});\n")
                if plane_expr is not None:
                    new_lines.append(f"    size_t _ad_plane = (size_t)({plane_expr});\n")
                inserted_col_setup = True
                continue

        # Rewrite `ad_inout_ptr NAME{...};` or `ad_out_ptr NAME{...};`
        m_io = re.match(r"(\s*)ad_inout_ptr\s+(\w+)\{([^}]+)\};", line)
        if m_io:
            indent, name, args_str = m_io.groups()
            parts = [p.strip() for p in args_str.split(",")]
            if mode == "ad":
                # vin, vout, gy, &_ad_tape, arr_id, 0
                vin, vout, gy, tp, arr_id = parts[0], parts[1], parts[2], parts[3], parts[4]
                if name in all_4l:
                    new_lines.append(
                        f"{indent}ad::ColCellRev4L<ad_scalar_t> _ad_cell_{name}"
                        f"({vin}, {vout}, {gy}, {tp}, {arr_id}, _ad_col, _ad_plane, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue
                elif name in all_2d:
                    new_lines.append(
                        f"{indent}ad::ColCellRev2D<ad_scalar_t> _ad_cell_{name}"
                        f"({vin}, {vout}, {gy}, {tp}, {arr_id}, _ad_col, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue
            else:
                # TL: vin, din, vout, dout
                vin, din, vout, dout = parts[0], parts[1], parts[2], parts[3]
                if name in all_4l:
                    new_lines.append(
                        f"{indent}ad::ColCellDual4L<ad_scalar_t> _ad_cell_{name}"
                        f"({vin}, {din}, {vout}, {dout}, _ad_col, _ad_plane, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue
                elif name in all_2d:
                    new_lines.append(
                        f"{indent}ad::ColCellDual2D<ad_scalar_t> _ad_cell_{name}"
                        f"({vin}, {din}, {vout}, {dout}, _ad_col, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue

        m_o = re.match(r"(\s*)ad_out_ptr\s+(\w+)\{([^}]+)\};", line)
        if m_o:
            indent, name, args_str = m_o.groups()
            parts = [p.strip() for p in args_str.split(",")]
            if mode == "ad":
                vout, gy, tp = parts[0], parts[1], parts[2]
                if name in all_2d:
                    new_lines.append(
                        f"{indent}ad::ColCellRev2D<ad_scalar_t> _ad_cell_{name}"
                        f"({vout}, {gy}, {tp}, _ad_col, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue
            else:
                vout, dout = parts[0], parts[1]
                if name in all_2d:
                    new_lines.append(
                        f"{indent}ad::ColCellDual2D<ad_scalar_t> _ad_cell_{name}"
                        f"({vout}, {dout}, _ad_col, _ad_act);\n"
                        f"{indent}auto {name} = _ad_cell_{name}.ptr();\n"
                    )
                    continue

        new_lines.append(line)

    cu_path.write_text(header_part + "".join(new_lines))
    ensure_real_alias(cu_path)


def build_sfclay():
    print("\n=== Building sfclay_column ===")
    classic = (KDIR / "sfclay_classic.cuh").read_text()
    sf = (KDIR / "sfclay.cu").read_text()

    # Classic header: strip #if (its GPUWM_AD_MODE arms are the reach generator's
    # ad_t overloads, not needed once its float routines are `real`), then
    # float -> real everywhere but in the bit-exact helpers the generator keeps
    # passive and pairs with analytical overloads of its own (atan, log(num/z0),
    # the sign tests).
    classic = strip_inactive_pp(classic, {})
    classic = float_to_real_except(classic, CLASSIC_PASSIVE_HELPERS)

    # sfclay.cu carries the differentiation hooks: its GPUWM_AD_MODE arms are the
    # derivative copy's (sf_f2d widens through the header's hook), and its
    # AD_WIDE / AD_WIDEN / AD_NARROW are the generator's and the AD header's.
    sf = strip_inactive_pp(sf, AD_HOOK_DEFINES)
    sf = replace_func_body(
        sf,
        r"__device__\s+real\s+sf_atan\s*\([^)]*\)",
        "__device__ __forceinline__ real sf_atan(real x) { return atan(x); }",
    )
    # sf_log_zratio is differentiated as written: its rescue widens through the hooks.

    prep_path = WORK_DIR / "sfclay_prep.cu"
    prep_path.write_text(classic + "\n\n" + sf)

    inout_2d = ["znt", "ust", "ustm", "mol", "hfx", "qfx", "qsfc", "zol_o", "chs_o", "chs2_o", "cqs2_o"]
    out_2d = [
        "regime_o", "psim_o", "psih_o", "fm_o", "fh_o", "lh_o", "u10_o", "v10_o",
        "th2_o", "t2_o", "q2_o", "flhc_o", "flqc_o", "qgh_o", "rmol_o", "wspd_o",
        "br_o", "gz1_o", "cpm_o", "ck_o", "cka_o", "cd_o", "cda_o",
    ]
    spec = {"sfclay_column": {}}
    for k in ["u", "v", "t", "qv", "p", "dz8w", "psfc", "tsk", "pblh", "mavail", "xland", "lakemask"]:
        spec["sfclay_column"][k] = "in"
    for k in inout_2d:
        spec["sfclay_column"][k] = "inout"
    for k in out_2d:
        spec["sfclay_column"][k] = "out"
    for k in ["dx", "option", "isfflx", "isftcflx", "iz0tlnd", "n"]:
        spec["sfclay_column"][k] = "passive_scalar"

    tl_path, ad_path, meta_path = run_cuda_ad_gen(prep_path, "sfclay_column", spec, "sfclay")

    # Patch sfclay_classic_point signature so all 34 output/inout pointer params accept ColScalarPtr<ad_t>
    for p, mode in [(tl_path, "tl"), (ad_path, "ad")]:
        txt = p.read_text()
        txt = re.sub(
            r"__device__\s+void\s+sfclay_classic_point\s*\((.*?)\)",
            lambda m: "__device__ void sfclay_classic_point(" + re.sub(
                r"\bad_t\s*\*\s*__restrict__", "ad::ColScalarPtr<ad_t>", m.group(1)
            ) + ")",
            txt,
            count=1,
            flags=re.DOTALL,
        )
        # Also make sf_log / sf_exp / sf_pow __forceinline__ instead of __noinline__
        txt = txt.replace("__device__ __noinline__ ad_t sf_", "__device__ __forceinline__ ad_t sf_")
        # Fix sfc_table & references: already ad_t&
        p.write_text(txt)
        patch_colcell_kernel(
            p, mode, "sfclay_column",
            col_expr="blockIdx.x * blockDim.x + threadIdx.x",
            plane_expr=None,
            inout_2d=inout_2d,
            out_2d=out_2d,
            inout_4l=[],
            idx_bound_expr="(_ad_col < (size_t)n)",
        )
    return tl_path, ad_path, meta_path


def build_ysu():
    print("\n=== Building ysu_column ===")
    topo = (KDIR / "ysu_480_topo.cuh").read_text()
    ysu = (KDIR / "ysu_480.cu").read_text()

    # ysu_f2d and the YsuTopo views are the hooks' AD arms.
    topo = strip_inactive_pp(topo, AD_HOOK_DEFINES)
    topo = replace_func_body(
        topo,
        r"__device__\s+real\s+ysu_expm1f\s*\([^)]*\)",
        "__device__ __forceinline__ real ysu_expm1f(real x) { return expm1(x); }",
    )
    topo = replace_func_body(
        topo,
        r"__device__\s+real\s+ysu_tanhf\s*\([^)]*\)",
        "__device__ __forceinline__ real ysu_tanhf(real x) { return tanh(x); }",
    )
    # The non-finite fallback of the velocity-scale product is evaluated in
    # AD_WIDE by the forward's own hooks, so its derivative is carried.
    ysu = strip_inactive_pp(ysu, AD_HOOK_DEFINES)
    # Remove ysu_column_bep and ysu_column_topo so only ysu_column is present
    bep_pos = ysu.find("void ysu_column_bep(")
    if bep_pos != -1:
        cut = ysu.rfind('extern "C"', 0, bep_pos)
        ysu = ysu[:cut]

    prep_path = WORK_DIR / "ysu_480_prep.cu"
    prep_path.write_text(topo + "\n\n" + ysu)

    in_args = [
        "u", "v", "theta", "qv", "qc", "qi", "p", "p_interface", "exner", "dz",
        "rthraten", "psfc", "znt", "ust", "hfx", "qfx", "wspd", "br",
        "psim", "psih", "xland", "u10", "v10",
    ]
    out_args = [
        "du", "dv", "dtheta", "dqv", "dqc", "dqi", "hpbl_out",
        "exch_h", "exch_m", "wstar_out", "delta_out",
        "topdown_radsum_out", "wstar3_2_out",
    ]
    spec = {"ysu_column": {}}
    for k in in_args:
        spec["ysu_column"][k] = "in"
    for k in out_args:
        spec["ysu_column"][k] = "out"
    for k in ["kpbl_out", "cloudflg_out", "ws"]:
        spec["ysu_column"][k] = "passive_ptr"
    for k in ["dt", "ysu_topdown_pblmix", "nz", "ny", "nx", "wskp", "col0"]:
        spec["ysu_column"][k] = "passive_scalar"

    tl_path, ad_path, meta_path = run_cuda_ad_gen(prep_path, "ysu_column", spec, "ysu_480")

    out_set = set(out_args)
    for p, mode in [(tl_path, "tl"), (ad_path, "ad")]:
        txt = p.read_text()
        txt = txt.replace('#include "ad_dual_rev.cuh"', '#include "ad_gpuwm_compat.cuh"')
        # In ysu_column_slots and ysu_column_body, change `ad_t *__restrict__ <out>` to `ad_out_ptr <out>`
        for name in out_args:
            txt = re.sub(rf"\bad_t\s*\*\s*__restrict__\s+{name}\b", f"ad_out_ptr {name}", txt)
        # ws is passive_ptr -> change `real *ws,` to `ad_ysu_480_{mode}_detail::ad_t *ws,`
        txt = txt.replace("    real *ws,", f"    ad_ysu_480_{mode}_detail::ad_t *ws,")
        # Also make ysu_thx accept template pointers if cuda-ad-gen didn't (check!)
        # And in ysu_column_slots, make sure `exch_h[col] = exch_m[col] = 0.0f;` works (RevOutRef::operator= returns RevVar<T>!)
        p.write_text(txt)
        ensure_real_alias(p)
    return tl_path, ad_path, meta_path


def _prep_noah_source() -> str:
    noah = (KDIR / "noah.cu").read_text()
    # noah_f2d and the energy-balance residual (AD_WIDE reslin) are the hooks'.
    noah = strip_inactive_pp(noah, AD_HOOK_DEFINES)
    # noah_log10f stays as written: the generator keeps it passive (a bit-exact
    # log10) and emits its derivative overload (d log10).
    noah = replace_func_body(
        noah,
        r"__device__\s+__forceinline__\s+(?:float|real)\s+noah_powi\s*\([^)]*\)",
        """__device__ __forceinline__ real noah_powi(real x, int m) {
    unsigned int n = m < 0 ? (unsigned int)(-m) : (unsigned int)m;
    real y = (n % 2u) ? x : (real)1.0f;
    while (n >>= 1) {
        x = x * x;
        if (n % 2u) y = y * x;
    }
    return m < 0 ? ((real)1.0f / y) : y;
}""",
    )
    # Remove noah_column_urban, noah_column_fasdas, noah_column_irrigation to keep translation unit clean
    for extra_k in ["noah_column_urban", "noah_column_fasdas", "noah_column_irrigation"]:
        pat = rf'extern\s+"C"\s+__global__[^{{]*?\bvoid\s+{extra_k}\s*\([^)]*\)'
        if re.search(pat, noah, flags=re.DOTALL):
            noah = replace_func_body(noah, pat, "")
    return noah


def build_noah_column():
    print("\n=== Building noah_column ===")
    noah = _prep_noah_source()
    # Also remove noah_seaice_column from this unit so noah_column compiles fast
    noah = replace_func_body(
        noah,
        r'extern\s+"C"\s+__global__[^{]*?\bvoid\s+noah_seaice_column\s*\([^)]*\)',
        "",
    )
    prep_path = WORK_DIR / "noah_column_prep.cu"
    prep_path.write_text(noah)

    in_args = [
        "psfc_a", "sfcprs_a", "sfctmp_a", "qv1_a", "qgh_a", "dz8w1_a", "glw_a",
        "swdown_a", "rainbl_a", "sr_a", "chs_a", "cqs2_a", "rib_a", "vegfra_a",
        "shdmin_a", "shdmax_a", "tmn_a", "xland_a", "xice_a", "snoalb_a", "embck_a",
        "vegtbl", "soiltbl", "genp", "dzs",
    ]
    inout_2d = [
        "chs2_a", "tsk_a", "hfx_a", "qfx_a", "lh_a", "grdflx_a", "qsfc_a",
        "canwat_a", "snow_a", "snowc_a", "snowh_a", "albedo_a", "albbck_a",
        "emiss_a", "znt_a", "z0_a", "snotime_a", "lai_a", "smstav_a", "smstot_a",
        "sfcrunoff_a", "udrunoff_a", "acsnow_a", "acsnom_a", "snopcx_a",
        "potevp_a", "noahres_a", "reslin_a", "chklowq_a",
    ]
    inout_4l = ["smois_a", "tslb_a", "sh2o_a", "smcrel_a"]
    passive_ptr = ["ivgtyp", "isltyp", "ebal_a"]
    passive_scalar = [
        "dt", "lucats", "slcats", "isurban", "isice", "xice_threshold",
        "itimestep", "frpcpn", "usemonalb", "rdlai2d", "opt_thcnd", "ny", "nx",
    ]

    spec = {"noah_column": {}}
    for k in in_args:
        spec["noah_column"][k] = "in"
    for k in inout_2d + inout_4l:
        spec["noah_column"][k] = "inout"
    for k in passive_ptr:
        spec["noah_column"][k] = "passive_ptr"
    for k in passive_scalar:
        spec["noah_column"][k] = "passive_scalar"

    tl_path, ad_path, meta_path = run_cuda_ad_gen(prep_path, "noah_column", spec, "noah_column")

    for p, mode in [(tl_path, "tl"), (ad_path, "ad")]:
        txt = p.read_text()
        # Patch noah_glacial_column and noah_column_body pointer params for ColScalarPtr / ColSoilPtr
        for fn_name in ("noah_glacial_column", "noah_column_body"):
            m = re.search(rf"void\s+{fn_name}\s*\((.*?)\)\s*\{{", txt, flags=re.DOTALL)
            assert m, f"Could not find {fn_name} in {p}"
            sig = m.group(1)
            for name in inout_2d:
                sig = re.sub(rf"\bad_t\s*\*\s*__restrict__\s+{name}\b", f"ad::ColScalarPtr<ad_t> {name}", sig)
            for name in inout_4l:
                sig = re.sub(rf"\bad_t\s*\*\s*__restrict__\s+{name}\b", f"ad::ColSoilPtr<ad_t> {name}", sig)
            if fn_name == "noah_column_body":
                for opt_p in ("fasdas_h", "fasdas_q", "fasdas_norm", "irrigation_channel_a"):
                    sig = re.sub(rf"\b_AdP\d+\s+{opt_p}\b", f"const ad_t* {opt_p} = nullptr", sig)
                for opt_p in ("frc_urb2d", "ts_urb2d"):
                    sig = re.sub(rf"\b_AdP\d+\s+{opt_p}\b", f"const ad_t* {opt_p}", sig)
            txt = txt[:m.start(1)] + sig + txt[m.end(1):]
        # Remove unused _AdP78, _AdP79, _AdP84.._AdP87 from noah_column_body template list
        txt = re.sub(r",\s*typename\s+_AdP(?:78|79|84|85|86|87)\b", "", txt)
        # Remove __launch_bounds__(64, 8) if present on AD kernel (higher register count in AD)
        txt = txt.replace("__launch_bounds__(64, 8)", "")
        txt = txt.replace("const ad_t* sv = soiltbl", "auto sv = soiltbl")
        txt = txt.replace("const ad_t* vv = vegtbl", "auto vv = vegtbl")
        p.write_text(txt)
        patch_colcell_kernel(
            p, mode, "noah_column",
            col_expr="blockIdx.x * blockDim.x + threadIdx.x",
            plane_expr="(size_t)ny * (size_t)nx",
            inout_2d=inout_2d,
            out_2d=[],
            inout_4l=inout_4l,
            idx_bound_expr="(_ad_col < (size_t)ny * (size_t)nx)",
        )
    return tl_path, ad_path, meta_path


BUILDERS = (("sfclay", build_sfclay), ("ysu_480", build_ysu), ("noah_column", build_noah_column))


def main(argv=None) -> int:
    global RUST_AD_GEN, OUT_DIR, WORK_DIR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", type=Path, required=True, help="a built cuda-ad-gen")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: the package's generated/)")
    ap.add_argument("--keep", type=Path, help="keep the preprocessed sources and specs in this folder")
    args = ap.parse_args(argv)
    RUST_AD_GEN, OUT_DIR = args.generator, args.out
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-pbl-") as tmp:
        WORK_DIR = Path(tmp)
        if args.keep is not None:
            args.keep.mkdir(parents=True, exist_ok=True)
            WORK_DIR = args.keep
        for _stem, build in BUILDERS:
            build()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
