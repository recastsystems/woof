"""Fast legacy RRTMG (``ra_physics = 4``, the WRF RRTMG legacy lane): ``GPUWM_RRTMG_FAST``.

On by default in fast numerics since 3.0.13 for the legacy lane (woof.core.regional_speed.
FAST_DEFAULT_ENVS); ``GPUWM_RRTMG_FAST=0`` or ``WOOF_FAST_DEFAULTS=0`` turns it off.  It changes
forecast values at the rounding level.  Strict numerics (``--numerics strict``),
``GPUWM_WRF_EXACT=1`` and the regional adjoint keep the ordinary modules; asked for by name it is
refused there.  Its RRTMGP reach is experimental and opt-in: RRTMGP takes its fast form only with
``GPUWM_RRTMG_FAST=1`` set.  ``GPUWM_FWD_SPEED=1`` does not turn it on: that switch gathers the six
regional switches docs/regional-fast.md lists, and legacy RRTMG is not one of them.

With the switch on, the legacy shortwave and longwave engines compile a second module each,
built at source-assembly time from the ordinary one; no ``.cu`` file on disk changes and the
ordinary modules, their cache entries and their manifest rows are untouched:

* shortwave (``kernels/rrtmg_sw.cu`` + ``kernels/rrtmg_fast_sw.cu``): the spectral solver and the
  band sums run as one kernel, ``rsw_spcvmc_fused_b`` -- one block per column, the 112 g-points
  in one block, the upward sweep kept in shared memory, the band sums reduced across the block
  -- in place of ``rsw_spcvmc_gpt_b`` (with its per-thread global workspace and six per-g-point
  flux slabs) and ``rsw_spc_accum_b``.  A column with no subcolumn cloud returns after its clear
  pass.  Used when the two shared profiles fit (``2 * (nlayers + 1) * 112 * 4`` bytes, at most
  96 KiB); deeper columns keep the ordinary pair.
* longwave (``rrtmg_lw.cu`` and its parts + ``kernels/rrtmg_fast_lw.cu``): the radiance march and
  the g-point sums run as one kernel, ``rlw_rtrn_march_accum_fused`` -- one block per column, the
  140 g-points in one block, the band-weighted sums reduced across the block -- in place of
  ``rlw_rtrn_march_inline`` (with its seven per-g-point radiance slabs) and
  ``rlw_rtrn_accum_rows``.  Used for the inline march with at most 64 layers.
* in both modules the round-to-nearest arithmetic words (``__fadd_rn`` and friends) become
  plain operators the compiler may contract into FMAs, IEEE division becomes ``__fdividef`` in
  the shortwave and plain ``/`` in the longwave, the software binary64 ``logf``/``expf``/``powf``
  transcriptions become CUDA's binary32 ``logf``/``expf``/``powf``, and the shortwave's
  exponential table lookups become ``__expf``.  The longwave's generated per-g-point band
  helpers index in 32 bits (address arithmetic only).

What it changes: radiative fluxes and heating rates round differently (sums in another order,
contracted products, hardware exponentials), so every forecast field moves.
"""
from __future__ import annotations

from pathlib import Path

ENV = "GPUWM_RRTMG_FAST"


_KDIR = Path(__file__).resolve().parent / "kernels"

#: Largest dynamic shared memory the shortwave kernel asks for (two (nlayers+1, 112) float
#: profiles).  A card may grant less: :func:`sw_fused_limit` reads what this card grants a
#: block on request, and columns whose profiles do not fit keep the ordinary solver pair.
SW_FUSED_SMEM_LIMIT = 98304

#: Static shared memory of ``rsw_spcvmc_fused_b`` (its block reduction), which a block's
#: shared-memory ceiling counts beside the dynamic profiles.
SW_FUSED_STATIC_SMEM = 160

#: Dynamic shared memory every launch gets without asking (48 KiB less the static part).
SW_DEFAULT_DYNAMIC_SMEM = 48 * 1024 - SW_FUSED_STATIC_SMEM

_SW_LIMITS = {}

#: Deepest column the fused longwave kernel holds in its per-thread layer arrays.
LW_FUSED_MAXLAY = 64


def enabled(*, rrtmgp: bool = False) -> bool:
    """True when ``GPUWM_RRTMG_FAST=1``, or (legacy lane only) by the fast numerics default.

    Asked for by name it is refused under strict numerics and WRF-exact.  On by default
    (regional_speed.FAST_DEFAULT_ENVS) it covers the legacy RRTMG lane only: ``rrtmgp=True``
    callers (the RRTMGP walk) take their fast form only when the switch is set by name, and
    strict numerics, WRF-exact and the adjoint keep the ordinary modules without a word.  Asking
    never freezes the process's numerics selection unless the switch is set by name.
    """
    from woof.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return not rrtmgp and regional_speed.fast_default_holds(ENV)
    regional_speed.refuse_under_wrf_exact(f"{by}=1")
    from woof import numerics
    if numerics.mode() == "strict":
        raise ValueError(f"{by}=1 is refused under strict numerics (--numerics strict / GPUWM_WRF_EXACT=1)")
    return True


def legacy_fused(nlayers_sw: int, nlayers_lw: int) -> tuple[bool, bool]:
    """Whether a legacy RRTMG call in this process runs the fused shortwave and longwave kernels, as
    the memory price asks it: from the environment and the numerics mode alone, recording nothing as
    taken and asking no card.  The shortwave counts as fused only where its two profiles fit the shared
    memory every card grants a launch without asking (:data:`SW_DEFAULT_DYNAMIC_SMEM`); a deeper
    column is priced at the ordinary solver, which is never the lower price.  Strict numerics,
    ``GPUWM_WRF_EXACT=1`` and an attached adjoint keep the ordinary modules, and so their price."""
    from woof.core import regional_speed
    if regional_speed.requested_by(ENV) is None:
        return False, False
    if (regional_speed.wrf_exact_requested() or regional_speed._mode_now() == "strict"
            or regional_speed._adjoint_attached()):
        return False, False
    return (sw_fused_fits(nlayers_sw, limit=SW_DEFAULT_DYNAMIC_SMEM),
            int(nlayers_lw) <= LW_FUSED_MAXLAY)


def sw_fused_limit_for(optin_bytes: int) -> int:
    """Dynamic shared memory the fused shortwave kernel may take on a card whose per-block
    ceiling on request is ``optin_bytes``: that ceiling less the static part, at most
    :data:`SW_FUSED_SMEM_LIMIT`, and never less than what a launch gets without asking."""
    return max(SW_DEFAULT_DYNAMIC_SMEM,
               min(SW_FUSED_SMEM_LIMIT, int(optin_bytes) - SW_FUSED_STATIC_SMEM))


def _optin_shared_bytes(device: int) -> int:
    import cupy as cp
    attribute = getattr(cp.cuda.runtime, "cudaDevAttrMaxSharedMemoryPerBlockOptin", 97)
    return int(cp.cuda.runtime.deviceGetAttribute(attribute, device))


def sw_fused_limit(device: int | None = None) -> int:
    """:func:`sw_fused_limit_for` this card (the current one by default), read once per card.

    BREAKAGE PREVENTED: a request above the card's ceiling fails the attribute call, so the
    switch died at its first shortwave call on cards of compute capability 7.5 (64 KiB per
    block on request), even at 50 layers, which need 45,696 bytes and no request at all."""
    if device is None:
        import cupy as cp
        device = int(cp.cuda.Device().id)
    limit = _SW_LIMITS.get(device)
    if limit is None:
        limit = _SW_LIMITS[device] = sw_fused_limit_for(_optin_shared_bytes(device))
    return limit


def sw_fused_fits(nlayers: int, limit: int | None = None) -> bool:
    """True when the fused shortwave kernel's two profiles fit this card's limit."""
    if limit is None:
        limit = min(sw_fused_limit(), SW_FUSED_SMEM_LIMIT)
    return 2 * (int(nlayers) + 1) * 112 * 4 <= limit


def _replace_once(text: str, old: str, new: str, what: str) -> str:
    n = text.count(old)
    if n != 1:
        # The anchor moved in the ordinary source: assembling the fast module from a guess
        # would compile a module whose arithmetic nobody read.
        raise RuntimeError(f"{ENV}: {what}: anchor found {n} times in the ordinary source, expected 1")
    return text.replace(old, new)


def _insert_after(text: str, anchor: str, insert: str, what: str) -> str:
    return _replace_once(text, anchor, anchor + insert, what)


_SW_FAST_WORDS = """#undef AD
#undef SU
#undef MU
#undef DV
#define AD(a, b) ((a) + (b))
#define SU(a, b) ((a) - (b))
#define MU(a, b) ((a) * (b))
#define DV(a, b) __fdividef((a), (b))
"""

_SW_ZEM_FAST = """        zem1 = __expf(-fminf(ze1, 16.0f));
        zep1 = 1.0f / zem1;
        zem2 = __expf(-fminf(ze2, 16.0f));
        zep2 = 1.0f / zem2;
"""


def sw_fast_source(code: str, *, fast_math: bool = True) -> str:
    """The fast shortwave module's source from the ordinary one (tables' defines + rrtmg_sw.cu)."""
    out = code
    if fast_math:
        out = _insert_after(out, "#define DV(a, b) __fdiv_rn((a), (b))\n", _SW_FAST_WORDS,
                            "shortwave arithmetic words")
        out = _insert_after(out, "__device__ real rsw_log(real x)\n{\n", "    return logf(x);\n",
                            "rsw_log")
        out = _insert_after(out, "__device__ real rsw_exp(real x)\n{\n", "    return expf(x);\n",
                            "rsw_exp")
        out = _insert_after(out,
                            "__device__ real rsw_etbl(const real* __restrict__ exp_tbl, real ze1)\n{\n",
                            "    (void)exp_tbl;\n"
                            "    return (ze1 <= 0.0f) ? 1.0f : __expf(-fminf(ze1, 80.0f));\n",
                            "rsw_etbl")
        start = "        real zem1, zep1, zem2, zep2;\n"
        end = "\n        real zdenr = AD(MU(zr4, zep1), MU(zr5, zem1));"
        if out.count(start) != 1 or out.count(end) != 1:
            raise RuntimeError(f"{ENV}: reftra exponentials: anchors moved in the ordinary source")
        i = out.index(start) + len(start)
        j = out.index(end)
        out = out[:i] + _SW_ZEM_FAST + out[j:]
    return out + "\n" + (_KDIR / "rrtmg_fast_sw.cu").read_text(encoding="utf-8")


_LW_FAST_WORDS = """#undef RLW_AD
#undef RLW_SU
#undef RLW_MU
#undef RLW_DV
#define RLW_AD(a, b) ((a) + (b))
#define RLW_SU(a, b) ((a) - (b))
#define RLW_MU(a, b) ((a) * (b))
#define RLW_DV(a, b) ((a) / (b))
"""

_LW_PROLOGUE_64 = """#define TAUGB_GPOINT_PROLOGUE \\
    long long element = (long long)blockIdx.x * blockDim.x + threadIdx.x; \\
    long long tid = element / 16; \\
    int gpoint = (int)(element % 16) + 1; \\
    if (tid >= (long long)ncol * nl) return; \\
    int col = (int)(tid / nl); \\
    int lay = (int)(tid % nl) + 1; \\
"""

_LW_PROLOGUE_32 = """#define TAUGB_GPOINT_PROLOGUE \\
    unsigned int element = (unsigned int)blockIdx.x * (unsigned int)blockDim.x + (unsigned int)threadIdx.x; \\
    unsigned int tid_u = element >> 4; \\
    int gpoint = (int)(element & 15u) + 1; \\
    if (tid_u >= (unsigned int)ncol * (unsigned int)nl) return; \\
    int col = (int)(tid_u / (unsigned int)nl); \\
    int lay = (int)(tid_u - (unsigned int)col * (unsigned int)nl) + 1; \\
"""

#: Most (column, layer, g-point) elements the 32-bit band helpers address: past it the
#: element index wraps.  The longwave engine refuses a chunk this large by name before its
#: first fast-module launch (gpu_rrtmg_lw_batched_device); a smaller column_chunk runs.
LW_INT32_ELEMENTS = 2 ** 32


def lw_fast_source(source: str, *, fast_math: bool = True, int32_prologue: bool = True) -> str:
    """The fast longwave module's source from the ordinary assembled one (rrtmg_lw._gpu_source)."""
    out = source
    if fast_math:
        out = _insert_after(out, "#define RLW_DV(a, b) __fdiv_rn((a), (b))\n", _LW_FAST_WORDS,
                            "longwave arithmetic words")
        out = _insert_after(out, "__device__ float rlw_log(float x)\n{\n", "    return logf(x);\n",
                            "rlw_log")
        out = _insert_after(out, "__device__ float rlw_exp(float x)\n{\n", "    return expf(x);\n",
                            "rlw_exp")
        out = _insert_after(out, "__device__ float rlw_pow(float x, float y)\n{\n",
                            "    return powf(x, y);\n", "rlw_pow")
    if int32_prologue:
        out = _replace_once(out, _LW_PROLOGUE_64, _LW_PROLOGUE_32, "band helper prologue")
    return out + "\n" + (_KDIR / "rrtmg_fast_lw.cu").read_text(encoding="utf-8")
