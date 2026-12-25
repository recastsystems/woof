"""MYNN's cloud cover of the air a run begins with, for the first radiation call (finding RC4).

Radiation reads the cover and the unresolved cloud water (``cldfrac_bl``, ``qc_bl``, ``qi_bl``) that MYNN-EDMF leaves
behind, and the first radiation call comes before MYNN has run.

THE BREAKAGE THIS ENDS (0.7.15; science check, 23 Dec 2026, 3 km Florida, GOES comparison cases): a restart that takes an
analysis read the forecast's old cover with the analysis's cloud water, and new cloud with an old cover of zero was clear
sky: the sun at the ground was 83 W m-2 too strong in the mean on 2 July 2025 and 33 on 20 August 2026, against MYNN's own
cover of the same air.  A fresh start had cover 1 wherever its file has cloud (RC1) and no unresolved cloud: 193 and 54
too strong.  Single cells were up to 866 off, for one radiation interval.

The functions are MYNN's own (``f_get_pblh`` and ``f_mym_condensation`` of bl_mynnedmf_v611, option by option as a step
runs them), without its plumes, which need the ground's fluxes.  The spread of moisture is the carried ``qsq``: zero in a
fresh start, where the scheme's lower limits rule, and the depth of the boundary layer is the carried ``hpbl``, or that of
the profile where there is none.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Mapping

import numpy as np

from woof.hex import numerics as _hex_numerics
from woof.hex.mpasphys import one_way_out

FINDING = "RC4"
KERNEL = "mynn_start_cover"
COVER = ("cldfrac_bl", "qc_bl", "qi_bl")
STATE = ("t", "pi", "pres", "dz", "qv", "qc", "qi", "qs")
#: Column arrays of KERNEL (its inputs 24, f_mym_condensation 7) and room for their alignment.
WORK_ARRAYS = 32
#: Columns a launch: 60 levels need 30 MB of working room.
BATCH = 4096
#: Where the scheme's own launch code begins: the text before it is MYNN's column.
_DRIVER = "template<int MYNN_LANES> __device__ __forceinline__ void rrfs_mynnedmf_column("
SOURCE = r"""
extern "C" __global__ void mynn_start_cover(const float* t, const float* pi, const float* pres, const float* dz,
    const float* qv, const float* qc, const float* qi, const float* qs, const float* qsq, const float* xland,
    const float* hpbl, const float* ust, float* cldfrac_bl, float* qc_bl, float* qi_bl, unsigned char* workspace,
    unsigned long long stride, int first, int cells, int nz, int width, int cloudpdf, float closure) {
  const int lane = blockIdx.x * blockDim.x + threadIdx.x, cell = first + lane;
  if (lane >= cells) return;
  MynnArena arena{workspace + (unsigned long long)(lane - lane % 32) * stride, 0, 32, lane % 32};
  MynnColumn<1> column{arena};
  column.lane_sub = 0; column.lane_mask = 1u << (threadIdx.x & 31);
  column.active_i = cell + 1; column.active_j = 1;
  auto levels = [&](int top) {
    MynnArray<float, 1> a = mynn_array<float, 1, 32>(arena, {1}, {top});
    for (int k = 1; k <= top; ++k) a(k) = 0.0f;
    return a;
  };
  auto zw = levels(nz + 1), zagl = levels(nz), d = levels(nz), th = levels(nz), thl = levels(nz), thv = levels(nz),
       qw = levels(nz), sqv = levels(nz), sqc = levels(nz), sqi = levels(nz), sqs = levels(nz), p = levels(nz),
       ex = levels(nz), tsq = levels(nz), spread = levels(nz), cov = levels(nz), sh = levels(nz), el = levels(nz),
       cover = levels(nz), liquid = levels(nz), ice = levels(nz), vt = levels(nz), vq = levels(nz), sgm = levels(nz);
  using C = MynnColumn<1>;
  for (int k = 1; k <= nz; ++k) {
    const int x = (k - 1) * width + cell;
    const float share = 1.0f / (1.0f + qv[x]);
    d(k) = dz[x]; zagl(k) = zw(k) + 0.5f * d(k); zw(k + 1) = zw(k) + d(k);
    p(k) = pres[x]; ex(k) = pi[x]; th(k) = t[x] / pi[x];
    sqv(k) = mynn_max(qv[x] * share, 1.0e-10f); sqc(k) = mynn_max(qc[x] * share, 0.0f);
    sqi(k) = mynn_max(qi[x] * share, 0.0f); sqs(k) = mynn_max(qs[x] * share, 0.0f);
    qw(k) = sqv(k) + sqc(k) + sqi(k);
    thl(k) = th(k) - C::xlv / C::cp / ex(k) * sqc(k) - C::xlscp / ex(k) * sqi(k);
    thv(k) = th(k) * (1.0f + C::p608 * sqv(k) - (sqc(k) + sqi(k)));
    spread(k) = qsq[x];
  }
  float depth = hpbl[cell];
  int top = 0;
  if (!(depth > 0.0f)) column.f_get_pblh(1, nz, depth, thv, sh, ust[cell], zw, d, xland[cell], top);
  column.f_mym_condensation(1, nz, 0.0f, d, zagl, zw, xland[cell], thl, qw, sqv, sqc, sqi, sqs, p, ex, tsq, spread, cov,
      sh, el, cloudpdf, liquid, ice, cover, depth, 0.0f, vt, vq, th, sgm, closure, 0, tsq);
  for (int k = 1; k <= nz; ++k) {
    const int x = (k - 1) * width + cell;
    const float dry = 1.0f / (1.0f - sqv(k));
    cldfrac_bl[x] = cover(k); qc_bl[x] = liquid(k) * dry; qi_bl[x] = ice(k) * dry;
  }
}
"""


#: The three searches of the boundary layer's depth and its level leave their loops by a break, the tropopause's by a
#: jump to the label behind it.
_DEPTH = "void f_get_pblh("
_BREAK = re.compile(r"\bbreak;((?:\s|//[^\n]*\n)*\}(?:\s|//[^\n]*\n)*\})")


def _one_way(column: str) -> str:
    """MYNN's column with these four searches ended by their loop's own test (one_way_out).

    THE BREAKAGE THIS PREVENTS (0.8.0's first packs, compute capability 9.0): columns that leave a search at different
    levels ran on apart, and the address of the work arrays, kept once for a group of 32, was moved once by each part."""
    before, name, rest = column.partition(_DEPTH)
    depth, after, others = rest.partition("\n__device__ ")
    jumps = iter(range(9))

    def jump(found):
        label = f"mynn_depth_{next(jumps)}"
        return f"goto {label};{found[1]}\n{label}: ;"

    depth, count = _BREAK.subn(jump, depth)
    text = one_way_out.flagged(before + name + depth + after + others)
    if count != 3 or "break;" in depth or "goto " in text:
        raise ValueError("MYNN-EDMF's searches are not where the cover of the start expects them")
    return text


def cuda_source(numerics: str | None = None) -> str:
    """MYNN's column in the run's form, with this kernel in the drivers' place."""
    from woof.hex.cuda_fp32 import CUDA_FTZ_HELPERS
    from woof.hex.mynn_glibc_math import mynn_fast_math_source, mynn_glibc_source
    from ..binary32_source import default_text, form
    from . import bl_mynnedmf_v611 as mynn
    fast = form(numerics) == "fast"
    column, driver, _ = mynn.MODULE_CUDA.partition(_DRIVER)
    if not driver:
        raise ValueError("MYNN-EDMF's launch code is not where the cover of the start expects it")
    head = ("#define HEX_MYNN_FAST_MATH 1\n" + CUDA_FTZ_HELPERS + mynn_fast_math_source() + mynn.fast_array_support()
            if fast else CUDA_FTZ_HELPERS + mynn_glibc_source() + mynn.ARRAY_SUPPORT)
    return default_text(head + _one_way(column) + SOURCE, numerics)


def compile_options(numerics: str | None = None) -> tuple[str, ...]:
    from . import bl_mynnedmf_v611 as mynn
    return tuple(_hex_numerics.options(mynn.CUDA_OPTIONS, numerics=numerics))


@lru_cache(maxsize=None)
def _module(device: int, form: str):
    import cupy as cp
    from cupy.cuda import compiler, function
    from woof.hex.cuda_backend.aot import direct_image
    with cp.cuda.Device(device):
        module = function.Module()
        module.load(direct_image(cuda_source(), compile_options(), compiler._get_arch()))
        return module


def launch(state: Mapping[str, Any], diag: Mapping[str, Any], xland: Any, *, cells: int, cloudpdf: int = 2,
           closure: float = 2.6) -> None:
    """Write ``cldfrac_bl``, ``qc_bl`` and ``qi_bl`` of the first ``cells`` columns of a level-first state."""
    import cupy as cp
    nz, width = state["qv"].shape
    arrays = {name: state[name] for name in STATE} | {name: diag[name][:nz] for name in ("qsq", *COVER)}
    for name, a in arrays.items():
        if a.shape != (nz, width) or a.dtype != cp.float32 or not a.flags.c_contiguous:
            raise ValueError(f"{name}: the cover of the start needs level-first float32 arrays of one shape")
    if not 0 < cells <= width:
        raise ValueError("the cover of the start needs at least one solve column inside the arrays")
    kernel = _module(state["qv"].device.id, _hex_numerics.mode()).get_function(KERNEL)
    stride = 4 * WORK_ARRAYS * (nz + 2)
    batch = min(cells, BATCH)
    room = cp.empty((batch + 31) // 32 * 32 * stride, cp.uint8)
    for first in range(0, cells, batch):
        count = min(batch, cells - first)
        kernel(((count + 127) // 128,), (128,),
               (*(arrays[name] for name in (*STATE, "qsq")), xland, diag["hpbl"], diag["ust"],
                *(arrays[name] for name in COVER), room, np.uint64(stride), np.int32(first), np.int32(count),
                np.int32(nz), np.int32(width), np.int32(cloudpdf), np.float32(closure)))


def wanted(call: Any, *, fresh_start: bool, analysis: bool) -> bool:
    """The first radiation call of a fresh start, or of a restart that took an analysis, before MYNN has run on that air.

    A plain restart keeps the cover it carries: it is MYNN's own of the same air."""
    return (call.scheme == "cld_fraction_mynn" and FINDING in (getattr(call, "corrections", None) or ())
            and not getattr(call, "boundary_layer_ran", True)
            and (analysis or (fresh_start and call.itimestep == 1)))


def bind(provider: Any, call: Any, *, fresh_start: bool, analysis: bool) -> dict[str, Any] | None:
    if not wanted(call, fresh_start=fresh_start, analysis=analysis):
        return None
    nz = int(provider.session.layout.dimensions["nVertLevels"])
    diag, options = provider["diag_physics"], call.options
    return dict(state={name: provider.prepared(name + "_p")[:nz] for name in ("pi", "dz")},
                diag={name: diag[name] for name in ("qsq", "hpbl", "ust", *COVER)},
                cloudpdf=int(options.get("config_mynn_cloudpdf", 2)), closure=float(options.get("config_mynn_closure", 2.6)))


def fill(bound: Mapping[str, Any] | None, prepared: Mapping[str, Any], xland: Any, cells: int) -> bool:
    if bound is None:
        return False
    state = {**bound["state"], **{name: prepared[name] for name in STATE if name not in bound["state"]}}
    launch(state, bound["diag"], xland, cells=cells, cloudpdf=bound["cloudpdf"], closure=bound["closure"])
    return True
