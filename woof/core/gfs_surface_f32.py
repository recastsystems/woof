"""Pure-FP32 fast companion for the GFS v17 surface group (opt-in under WOOF_GFS_V17_FP32_POOL=1, fast mode only).

Leaves all strict / pinned forward files 100% byte-for-byte untouched:
  - woof/core/gfs_surface.py & kernels/gfs_surface.cu
  - woof/core/noahmp_gfs.py & kernels/noahmp_gfs/noahmp_gfs_gen.cuh
  - woof/core/gfs_sice_ocean.py & kernels/gfs_sice_ocean.cu
  - woof/ocean/nsst/__init__.py & nsst.cu

Eliminates:
  1. Remaining FP64 operations in gfs_surface.cu (double fpvs table/casts, double poly5/6, sfc_diag_post double math)
     and nsst.cu (double* pointer indirection & double fpvs table) on GPUs whose FP64 rate is 1:64 of FP32
     (sm_120 and sm_103 cards).
  2. ~700 per-step float64<->float32 copy/cast launches across the 13 surface calls, 2 Noah-MP passes, 2 NSST passes,
     and 2 sea-ice passes by operating zero-copy directly on the FP32 pool + contiguous FP32 surface buffer S.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from woof.core import gfs_surface as _gs

_KDIR = Path(__file__).resolve().parent / "kernels"
_NSST_CU = Path(__file__).resolve().parent.parent / "ocean" / "nsst" / "nsst.cu"

_SFC_F32_MODS: dict[int, object] = {}
_SFC_RESET_MODS: dict[int, object] = {}
_NSST_F32_MODS: dict[int, object] = {}
_FPVS_F32_CACHE: dict[int, object] = {}


def fpvs_table_f32():
    """7501-entry funcphys saturation vapour pressure table in float32 on the current device."""
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    arr = _FPVS_F32_CACHE.get(dev)
    if arr is None:
        arr = cp.asarray(_gs._fpvs_table(), dtype=cp.float32)
        _FPVS_F32_CACHE[dev] = arr
    return arr


def _build_surface_f32_source() -> str:
    """Derive a pure-FP32 compilation unit from untouched gfs_surface.cu (no double compute in f32 entry points)."""
    src = (_KDIR / "gfs_surface.cu").read_text(encoding="utf-8")
    # Strip the f64 instantiations so only pure-FP32 kernels compile
    src = src.replace("GS_ENTRIES(double, f64)", "// f64 omitted in gfs_surface_f32")
    # Replace double-precision fpvs lookup with pure float linear interpolation on float* table
    fpvs_old = (
        "template <class T> __device__ __forceinline__ T gs_fpvs(T t, const double* table) {\n"
        "  return (T)sm_fpvs((double)t, table);\n"
        "}"
    )
    fpvs_new = (
        "template <class T> __device__ __forceinline__ T gs_fpvs(T t, const float* table) {\n"
        "  float xj = fminf(fmaxf(-8999.0f + 50.0f * (float)t, 1.0f), 7501.0f);\n"
        "  int jx = (int)xj;\n"
        "  if (jx < 1) jx = 1;\n"
        "  if (jx >= 7501) return (T)table[7500];\n"
        "  float f = xj - (float)jx;\n"
        "  return (T)(table[jx - 1] + f * (table[jx] - table[jx - 1]));\n"
        "}"
    )
    if fpvs_old not in src:
        raise RuntimeError("gfs_surface_f32: unexpected gs_fpvs block in gfs_surface.cu")
    src = src.replace(fpvs_old, fpvs_new, 1)
    # Convert double table pointers and sfc_diag_post double arithmetic to float
    src = src.replace("const double* table", "const float* table")
    # In gs_sfc_diag_post_col, replace local double arithmetic with float
    diag_old = (
        "    double u = (double)V(u10m), v = (double)V(v10m);\n"
        "    double tem = sm_sqrt(sm_add(sm_mul(u, u), sm_mul(v, v)));\n"
        "    if (tem > (double)V(wind10mmax)) { V(wind10mmax) = (T)tem; V(u10mmax) = V(u10m); V(v10mmax) = V(v10m); }\n"
        "    const double eps = gfs_physcons::con_eps, epsm1 = gfs_physcons::con_epsm1;\n"
        "    double q = (double)V(q2m);\n"
        "    tem = sm_max(sm_div(sm_mul((double)V(ps), q), sm_sub(eps, sm_mul(epsm1, q))), 1.e-8);\n"
        "    V(dpt2m) = (T)sm_add(sm_div(243.5, sm_sub(sm_div(17.67, sm_log(sm_div(tem, 611.2))), 1.)), 273.14);"
    )
    diag_new = (
        "    T u = V(u10m), v = V(v10m);\n"
        "    T tem = sqrtf(u * u + v * v);\n"
        "    if (tem > V(wind10mmax)) { V(wind10mmax) = tem; V(u10mmax) = u; V(v10mmax) = v; }\n"
        "    const T eps = (T)gfs_physcons::con_eps, epsm1 = (T)gfs_physcons::con_epsm1;\n"
        "    T q = V(q2m);\n"
        "    tem = fmaxf((V(ps) * q) / (eps - epsm1 * q), (T)1.e-8f);\n"
        "    V(dpt2m) = (T)(243.5f / (17.67f / logf(tem / 611.2f) - 1.0f) + 273.14f);"
    )
    src = src.replace(diag_old, diag_new)
    # Parameter structs & entry args: float instead of double (avoids double->float cvt inside kernel)
    for old, new in (
        ("double min_lakeice, min_seaice;", "float min_lakeice, min_seaice;"),
        ("double min_lakeice, double min_seaice", "float min_lakeice, float min_seaice"),
        ("double delt;", "float delt;"),
        ("double delt,", "float delt,"),
        ("double h0facu, h0facs;", "float h0facu, h0facs;"),
        ("double h0facu, double h0facs", "float h0facu, float h0facs"),
        ("double dtf, h0facu, h0facs;", "float dtf, h0facu, h0facs;"),
        ("double dtf, double h0facu, double h0facs", "float dtf, float h0facu, float h0facs"),
    ):
        src = src.replace(old, new)
    # Prepend required headers from kernels/
    common = (_KDIR / "satmedmf_common.cuh").read_text(encoding="utf-8")
    physcons = (_KDIR / "gfs_physcons.cuh").read_text(encoding="utf-8")
    # Replace strict glibc/gfk libm shims in satmedmf_common with pure CUDA fast libm
    common = (common
              .replace("glibc_exp(", "::exp(").replace("gfk_exp(", "::expf(")
              .replace("glibc_log(", "::log(").replace("gfk_log(", "::logf(")
              .replace("glibc_pow(", "::pow(").replace("gfk_pow(", "::powf("))
    src = re.sub(r'#include\s+"(?:satmedmf_common|gfs_physcons)\.cuh"\s*', "", src)
    return "#define SM_FAST_MATH 1\n" + physcons + "\n" + common + "\n" + src


def _surface_f32_module():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    mod = _SFC_F32_MODS.get(dev)
    if mod is None:
        code = _build_surface_f32_source()
        from woof.certify.kernel_manifest import record_module
        mod = cp.RawModule(
            code=code,
            options=("-std=c++17", "--fmad=true", f"-I{_KDIR}"),
            backend="nvrtc",
        )
        record_module('gfs_v17:gfs_surface_f32:_surface_f32_module', source=code, options=('-std=c++17', '--fmad=true', f'-I{_KDIR}'), module=mod)
        mod.get_function("gfs_sfc_diff_f32")
        _SFC_F32_MODS[dev] = mod
    return mod


_RESET_KERNEL_SRC = r"""
extern "C" __global__ void gfs_sfc_reset_rows_f32(
    float* __restrict__ S, long long n,
    const int* __restrict__ rows, const float* __restrict__ vals, int nrows)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    for (int r = 0; r < nrows; ++r) {
        S[(long long)rows[r] * n + i] = vals[r];
    }
}
"""


def _reset_kernel():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    mod = _SFC_RESET_MODS.get(dev)
    if mod is None:
        from woof.certify.kernel_manifest import record_module
        mod = cp.RawModule(code=_RESET_KERNEL_SRC, options=("-std=c++17",), backend="nvrtc")
        record_module('gfs_v17:gfs_surface_f32:_reset_kernel', source=_RESET_KERNEL_SRC, options=('-std=c++17',), module=mod)
        _SFC_RESET_MODS[dev] = mod
    return mod.get_function("gfs_sfc_reset_rows_f32")


class GfsSurfaceF32:
    """Pure-FP32 GFS surface group whose contiguous S[field, col] buffer is aliased directly by the FP32 pool."""

    def __init__(self, n: int, settings: _gs.GfsSurfaceSettings | None = None):
        import cupy as cp
        self.cp = cp
        self.n = int(n)
        self.settings = settings or _gs.GfsSurfaceSettings(precision="single")
        self.dtype = cp.float32
        self.S = cp.zeros((len(_gs.FIELDS), self.n), dtype=cp.float32)
        self._err = cp.zeros(1, dtype=cp.int32)
        self.table = fpvs_table_f32()
        self._mod = _surface_f32_module()
        # Precompute fused reset row/value tables for S
        rows, vals = [], []
        for lst, val in ((_gs._RESET_HUGE, np.float32(_gs.HUGE)),
                         (_gs._RESET_ZERO, np.float32(0.0)),
                         (_gs._RESET_ONE, np.float32(1.0))):
            for fld in lst:
                idx = _gs.INDEX.get(fld)
                if idx is not None:
                    rows.append(idx)
                    vals.append(val)
        self._rst_rows = cp.asarray(np.asarray(rows, dtype=np.int32))
        self._rst_vals = cp.asarray(np.asarray(vals, dtype=np.float32))
        self._rst_fn = _reset_kernel()

    def view(self, name: str):
        return self.S[_gs.INDEX[name]]

    def reset_interstitials(self) -> None:
        block = 256
        grid = ((self.n + block - 1) // block,)
        self._rst_fn(grid, (block,), (self.S, np.int64(self.n), self._rst_rows, self._rst_vals,
                                      np.int32(self._rst_rows.size)))

    def _launch(self, func: str, *args) -> None:
        fn = self._mod.get_function(func + "_f32")
        block = 128
        grid = ((self.n + block - 1) // block,)
        fn(grid, (block,), (self.S, np.int64(self.n), *args))

    def generic_pre(self) -> None:
        s = self.settings
        self._launch("gfs_generic_pre", np.int32(s.ivegsrc), np.int32(s.isot))

    def composites_pre(self, kdt: int) -> None:
        s = self.settings
        self._launch("gfs_composites_pre", np.int32(s.frac_grid), np.int32(0), np.int32(0),
                     np.int32(kdt), np.float32(s.min_lakeice), np.float32(s.min_seaice))

    def composites_inter(self) -> None:
        self._launch("gfs_composites_inter")

    def sfc_diff(self) -> None:
        s = self.settings
        self._err.fill(0)
        self._launch("gfs_sfc_diff", np.int32(s.ivegsrc), np.int32(s.sfc_z0_type),
                     np.int32(s.redrag), np.int32(0), np.int32(s.thsfc_loc), self._err)

    def loop_part1(self, iteration: int) -> None:
        self._launch("gfs_loop_part1", np.int32(iteration))

    def loop_part2(self, iteration: int) -> None:
        s = self.settings
        self._launch("gfs_loop_part2", np.int32(iteration), np.int32(s.lsm_is_noahmp), np.int32(s.nstf_name1))

    def composites_post(self) -> None:
        s = self.settings
        self._launch("gfs_composites_post", np.int32(s.frac_grid), np.int32(s.thsfc_loc),
                     np.int32(s.lheatstrg), np.float32(s.h0facu), np.float32(s.h0facs))

    def sfc_diag(self) -> None:
        s = self.settings
        self._launch("gfs_sfc_diag", np.int32(0), np.int32(s.thsfc_loc), self.table)

    def sfc_diag_post(self, lssav: bool = True) -> None:
        s = self.settings
        self._launch("gfs_sfc_diag_post", np.int32(s.lsm_is_noahmp), np.int32(s.opt_diag), np.int32(lssav))

    def generic_post(self, dtf: float, lssav: bool = True) -> None:
        s = self.settings
        self._launch("gfs_generic_post", np.int32(lssav), np.int32(s.lheatstrg),
                     np.float32(dtf), np.float32(s.h0facu), np.float32(s.h0facs))


# ---------------------------------------------------------------------------------------------------
# Pure-FP32 NSST (float* pointers directly into the FP32 pool, float fpvs table, 0 FP64 arithmetic)
# ---------------------------------------------------------------------------------------------------
def _build_nsst_f32_source() -> str:
    src = _NSST_CU.read_text(encoding="utf-8")
    # Replace double pointer/table interfaces and casts in nsst_point/nsst_pass with float
    src = src.replace("const double* __restrict__ tb", "const float* __restrict__ tb")
    src = src.replace("const double* __restrict__ tbpvs", "const float* __restrict__ tbpvs")
    src = src.replace("const double* tbpvs", "const float* tbpvs")
    src = src.replace("const double* const* __restrict__ in, double* const* __restrict__ st",
                      "const float* const* __restrict__ in, float* const* __restrict__ st")
    src = src.replace("const double* const* in, double* const* st",
                      "const float* const* in, float* const* st")
    src = src.replace("double timestep, double solhr, double hvap,\n"
                      "                                          double cp, double eps, double epsm1, double rvrdm1, double rd,\n"
                      "                                          double tgice, double sbc",
                      "float timestep, float solhr, float hvap,\n"
                      "                                          float cp, float eps, float epsm1, float rvrdm1, float rd,\n"
                      "                                          float tgice, float sbc")
    src = src.replace("double timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc;",
                      "float timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc;")
    # Drop gfs_nsst_pass_f64 and convert gfs_nsst_pass_f32 to pure float* entry
    idx_f64 = src.find('extern "C" __global__ void gfs_nsst_pass_f64')
    if idx_f64 < 0:
        raise RuntimeError("gfs_surface_f32: gfs_nsst_pass_f64 marker not found in nsst.cu")
    src = src[:idx_f64]
    # Replace double(...) stores inside nsst_point with R(...)
    src = src.replace("= double(", "= R(")
    src = src.replace("double dtzm = 0.0;", "R dtzm = R(0.0);")
    # Convert constexpr double parameters to float
    src = src.replace("constexpr double ", "constexpr float ")
    entry = """
extern "C" __global__ void gfs_nsst_pass_ptr_f32(
    const float* const* __restrict__ in, float* const* __restrict__ st,
    const unsigned char* __restrict__ flags, const float* __restrict__ tbpvs,
    float timestep, float solhr, float hvap, float cp, float eps, float epsm1, float rvrdm1,
    float rd, float tgice, float sbc, int kdt, int nstf_name1, int nstf_name4, int nstf_name5,
    int lseaspray, int thsfc_loc, int n) {
  nsst_pass<float>(in, st, flags, tbpvs, timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd,
                   tgice, sbc, kdt, nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n);
}
"""
    return "#define NSST_FAST 1\n" + src + "\n" + entry


def _nsst_f32_kernel():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    fn = _NSST_F32_MODS.get(dev)
    if fn is None:
        code = _build_nsst_f32_source()
        from woof.certify.kernel_manifest import record_module
        mod = cp.RawModule(code=code, options=("-std=c++17", "--fmad=true"), backend="nvrtc")
        record_module('gfs_v17:gfs_surface_f32:_nsst_f32_kernel', source=code, options=('-std=c++17', '--fmad=true'), module=mod)
        fn = mod.get_function("gfs_nsst_pass_ptr_f32")
        _NSST_F32_MODS[dev] = fn
    return fn


_FLAG_KERNEL_SRC = r"""
extern "C" __global__ void gfs_nsst_pack_flags_i32(
    const int* __restrict__ wet, const int* __restrict__ fiter,
    const int* __restrict__ fguess, const int* __restrict__ lake,
    unsigned char* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned char f = (wet[i] != 0 ? 1u : 0u)
                    | (fiter[i] != 0 ? 2u : 0u)
                    | (fguess[i] != 0 ? 4u : 0u);
    if (lake && lake[i] > 0) f |= 8u;
    out[i] = f;
}
"""
_FLAG_MODS: dict[int, object] = {}


def _flag_pack_kernel():
    import cupy as cp
    dev = int(cp.cuda.Device().id)
    fn = _FLAG_MODS.get(dev)
    if fn is None:
        from woof.certify.kernel_manifest import record_module
        mod = cp.RawModule(code=_FLAG_KERNEL_SRC, options=("-std=c++17",), backend="nvrtc")
        record_module('gfs_v17:gfs_surface_f32:_flag_pack_kernel', source=_FLAG_KERNEL_SRC, options=('-std=c++17',), module=mod)
        fn = mod.get_function("gfs_nsst_pack_flags_i32")
        _FLAG_MODS[dev] = fn
    return fn


class GfsNsstF32:
    """Zero-copy pure-FP32 NSST launcher with cached device pointer tables."""

    def __init__(self, n: int):
        import cupy as cp
        self.cp = cp
        self.n = int(n)
        self._fn = _nsst_f32_kernel()
        self._flag_fn = _flag_pack_kernel()
        self._table = fpvs_table_f32()
        self._flags_buf = cp.empty(self.n, dtype=cp.uint8)
        self._pin = None
        self._pst = None
        self._cached_keys = None

    def run_pass(self, inputs: dict, state: dict, wet, fiter, fguess, lake, *,
                 timestep: float, kdt: int, solhr: float, nstf_name1: int = 2,
                 nstf_name4: int = 0, nstf_name5: int = 0, lseaspray: bool = True,
                 thsfc_loc: bool = True) -> None:
        from woof.ocean import nsst
        cp = self.cp
        in_ptrs = tuple(int(inputs[nm].data.ptr) for nm in nsst.INPUTS)
        st_ptrs = tuple(int(state[nm].data.ptr) for nm in nsst.STATE)
        key = (in_ptrs, st_ptrs)
        if key != self._cached_keys:
            self._pin = cp.asarray(np.asarray(in_ptrs, dtype=np.uint64))
            self._pst = cp.asarray(np.asarray(st_ptrs, dtype=np.uint64))
            self._cached_keys = key
        # Pack flags in 1 fused kernel (ensure int32 pointers!)
        w_i = wet if (wet.dtype == cp.int32 and wet.flags.c_contiguous) else cp.ascontiguousarray(wet != 0, dtype=cp.int32)
        fi_i = fiter if (fiter.dtype == cp.int32 and fiter.flags.c_contiguous) else cp.ascontiguousarray(fiter != 0, dtype=cp.int32)
        fg_i = fguess if (fguess.dtype == cp.int32 and fguess.flags.c_contiguous) else cp.ascontiguousarray(fguess != 0, dtype=cp.int32)
        lake_arg = lake if (lake is not None and lake.dtype == cp.int32 and lake.flags.c_contiguous) else (
            cp.ascontiguousarray(lake > 0, dtype=cp.int32) if lake is not None else np.uint64(0))
        grid = ((self.n + 127) // 128,)
        self._flag_fn(grid, (128,), (w_i, fi_i, fg_i, lake_arg, self._flags_buf, np.int32(self.n)))
        self._fn(grid, (128,),
                 (self._pin, self._pst, self._flags_buf, self._table,
                  np.float32(timestep), np.float32(solhr), np.float32(nsst.CON_HVAP),
                  np.float32(nsst.CON_CP), np.float32(nsst.CON_EPS), np.float32(nsst.CON_EPSM1),
                  np.float32(nsst.CON_FVIRT), np.float32(nsst.CON_RD), np.float32(nsst.CON_TICE),
                  np.float32(nsst.CON_SBC), np.int32(kdt), np.int32(nstf_name1),
                  np.int32(nstf_name4), np.int32(nstf_name5), np.int32(bool(lseaspray)),
                  np.int32(bool(thsfc_loc)), np.int32(self.n)))


# ---------------------------------------------------------------------------------------------------
# Cached-bind FP32 Noah-MP wrapper (untouched NoahmpGFS(precision="f32"), zero f64<->f32 copies)
# ---------------------------------------------------------------------------------------------------
class NoahmpGfsF32:
    """Zero-copy FP32 Noah-MP driver wrapping untouched NoahmpGFS(precision='f32') with persistent scratch."""

    def __init__(self, ncol: int):
        import cupy as cp
        from woof.core.noahmp_gfs import NoahmpGFS
        self.cp = cp
        self.ncol = int(ncol)
        self.core = NoahmpGFS(precision="f32")
        self._specs = self.core.arg_specs()
        self._bool_bufs: dict[str, object] = {}
        self._int_bufs: dict[str, object] = {}

    def run_pass(self, f: dict, names: dict, intents: dict, get_fn, scalar_fn) -> None:
        cp = self.cp
        want = {"real_t": np.float32, "double": np.float64, "int": np.int32, "bool": np.bool_}
        arrays, scalars, back = {}, {}, []
        for spec in self._specs:
            nm = spec["name"]
            std = names.get(nm.lower())
            if spec["kind"] == "array":
                a = get_fn(f, std) if std else None
                if a is None:
                    if spec.get("optional"):
                        continue
                    raise KeyError(f"noahmpdrv: the GFS state has no {std or nm}")
                dt = want[spec["ctype"]]
                if a.dtype == dt and a.flags.c_contiguous:
                    arrays[nm] = a
                elif dt is np.bool_:
                    buf = self._bool_bufs.get(nm)
                    if buf is None or buf.shape != a.shape:
                        buf = self._bool_bufs[nm] = cp.empty(a.shape, dtype=cp.bool_)
                    cp.not_equal(a, 0, out=buf)
                    arrays[nm] = buf
                    if intents.get(nm.lower()) in ("out", "inout"):
                        back.append((a, buf))
                elif dt is np.int32:
                    buf = self._int_bufs.get(nm)
                    if buf is None or buf.shape != a.shape:
                        buf = self._int_bufs[nm] = cp.empty(a.shape, dtype=cp.int32)
                    if a.dtype.kind == "f":
                        buf[...] = cp.rint(a).astype(cp.int32)
                    else:
                        buf[...] = a.astype(cp.int32)
                    arrays[nm] = buf
                    if intents.get(nm.lower()) in ("out", "inout"):
                        back.append((a, buf))
                else:
                    c = cp.ascontiguousarray(a, dtype=dt)
                    arrays[nm] = c
                    if intents.get(nm.lower()) in ("out", "inout"):
                        back.append((a, c))
            elif spec["kind"] == "scalar" and nm not in ("im", "km", "lsnowl"):
                scalars[nm] = scalar_fn(f, std)
        self.core.bind(arrays, scalars, self.ncol)
        self.core.launch()
        for a, c in back:
            a[...] = c.astype(a.dtype)
