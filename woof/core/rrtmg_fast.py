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
  plain operators the compiler may contract into FMAs (division stays IEEE, plain ``/`` in the
  longwave: CUDA's quick one put the reflected sun 0.0016 W/m2 too high on average), the software
  binary64 ``logf``/``expf``/``powf`` transcriptions become CUDA's binary32 ones, and the shortwave's
  exponential table lookups become ``__expf`` (the ordinary form's 1 - x + x*x/2 for a thin
  layer stays).  The longwave's generated per-g-point band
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
    """True when ``GPUWM_RRTMG_FAST=1``, or by the fast numerics default.

    Asked for by name it is refused under strict numerics and WRF-exact.  On by default
    (regional_speed.FAST_DEFAULT_ENVS) it covers the legacy RRTMG lane and, since 3.0.20, the RRTMGP walk
    (``rrtmgp=True``); strict numerics, WRF-exact and the adjoint keep the ordinary modules without a word.  Asking
    never freezes the process's numerics selection unless the switch is set by name.
    """
    from woof.core import regional_speed
    by = regional_speed.requested_by(ENV)
    if by is None:
        return False
    if by == regional_speed.BY_DEFAULT:
        return regional_speed.fast_default_holds(ENV)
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
#define DV(a, b) __fdiv_rn((a), (b))
"""

#: The two-stream layer's direct-beam reflectance and transmittance in the fast module, from ``zrp`` to ``ptra``.
#: RRTMG's text divides by 1 - (k mu0)^2, and where the sun's cosine meets a layer's 1/k the exponentials' errors (the
#: ordinary module's table, binary32 here) come out multiplied by its inverse: with the table, a diffuse transmittance
#: of -0.009 for 0.120 at k mu0 = 1 - 1e-4. The factor is divided out on paper instead, so no layer is special.
_SW_DIRECT_FAST = """        // Meador and Weaver's (1980) direct beam with the factor (1 - k mu0) divided out by hand: both numerators
        // hold it once. As written in the ordinary text it is divided out in the arithmetic, and near k mu0 = 1 what
        // is left is the difference of the two exponentials' own errors over next to nothing.
        real zrkg = zrk + zgamma1;
        real zrk2 = 2.0f * zrk;
        real zbeta = DV(SU(zgamma1, zrk), zrkg);
        real zr = zrk * prmuz;
        real zq = 1.0f - zr;
        real ze1 = fminf(zrk * zto1, 500.0f);
        real ze2 = fminf(DV(zto1, prmuz), 500.0f);
        real zem1 = rsw_etbl(exp_tbl, ze1);    // the module's own transmission, WRF's 1 - x + x*x/2 in thin layers
        real zem0 = rsw_etbl(exp_tbl, ze2);
        // (exp(-k tau) - exp(-tau / mu0)) / (1 - k mu0), smooth through 1: the series of (1 - exp(-x)) / x where the
        // two exponentials are close; in thin layers the same quotient of WRF's 1 - x + x*x/2, which is exact.
        real zx = ze2 * zq;
        bool zt1 = ze1 <= RSW_C_OD_LO, zt2 = ze2 <= RSW_C_OD_LO;
        real zd = (zt1 && zt2) ? ze2 * (1.0f - 0.5f * (ze1 + ze2))
            : (fabsf(zx) < 0.25f && (zt1 == zt2 || fabsf(zq) < 0.1f)) ? zem1 * ze2 * (1.0f - zx * (1.0f / 2.0f - zx * (1.0f / 6.0f - zx * (1.0f / 24.0f
                  - zx * (1.0f / 120.0f - zx * (1.0f / 720.0f))))))
            : DV(zem1 - zem0, zq);
        real zsq = zem1 * zem1;
        real zkg3 = zrk * zgamma3;
        real zkg4 = zrk * zgamma4;
        real zden = (1.0f + zr) * (zrkg + (zrk - zgamma1) * zsq);
        real zdir = zem0;
        if (zden > eps) {
            real zi = DV(zw, zden);
            pref = zi * ((za2 + zkg3) * (1.0f - zsq) + 2.0f * (zkg3 - za2 * zr) * zem1 * zd);
            ptra = zdir - zi * ((za1 - zkg4) * (zem1 - zem0 * zsq) - (1.0f + zr) * (za1 + zkg4) * zd);
        } else {
            pref = eps;
            ptra = zdir;
        }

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
                            "    if (ze1 > RSW_C_OD_LO) return __expf(-fminf(ze1, 80.0f));\n",
                            "rsw_etbl")
        start = "        real zrp = MU(zrk, prmuz);\n"
        end = "        real zemm = MU(zem1, zem1);\n"
        if out.count(start) != 1 or out.count(end) != 1 or out.index(end) < out.index(start):
            raise RuntimeError(f"{ENV}: reftra direct beam: anchors moved in the ordinary source")
        out = out[:out.index(start)] + _SW_DIRECT_FAST + out[out.index(end):]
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
