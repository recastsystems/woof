"""WOOF-ArWen+'s slow tendencies and small-step finish (``ARWEN_PLUS=1``): experimental, opt-in, off by default.

* the tendencies held for the whole step (mixing, the sixth-order filter, physics) are added up once before the
  Runge-Kutta loop, and each stage starts from that sum in one launch;
* the horizontal pressure gradient, the buoyancy and the Coriolis and curvature terms are one launch, and the
  geopotential forcing is the fast unit's (woof.core.dycore_fast);
* the small-step finish is one sweep over the levels and one over the column mass.

The kernels are this module's _CUDA behind dycore.cu's own text.
"""
from __future__ import annotations

import threading

import numpy as np

from woof.core import arwen_plus

PART = "ARWEN_PLUS_RK3_SLOW"

_MOD_CACHE: dict = {}
_MOD_LOCK = threading.Lock()
_BLOCK = (32, 8, 1)


def enabled(cfg=None) -> bool:
    return arwen_plus.on(PART, cfg)


def _module():
    import cupy as cp
    from woof.core import dycore_fast, kernels as kmod
    dev = int(cp.cuda.Device().id)
    key = ("rk3_slow", dev)
    mod = _MOD_CACHE.get(key)
    if mod is not None:
        return mod
    with _MOD_LOCK:
        mod = _MOD_CACHE.get(key)
        if mod is None:
            src = kmod.module_source("dycore") + "\n" + _CUDA
            # No contraction: a block's edge cells are formed twice (woof.numerics.effective_options).
            mod = kmod._load_module_preserving_subnormals(
                "arwen_plus_rk3_slow", src, (*dycore_fast.FAST_UNIT_OPTIONS, "-fmad=false", "-DGPUWM_BLOCK_EDGES_NO_CONTRACTION=1"),
            )
            _MOD_CACHE[key] = mod
    return mod


def get_kernel(name: str):
    return _module().get_function(name)


def slow_applies(state, cfg) -> bool:
    """Whether the fused pressure gradient, buoyancy, Coriolis and geopotential forcing cover this domain."""
    from woof.core import dycore as _dy
    from woof.core.regional_speed import note_slow_path
    why = ("no map factors" if not state.has_msf else
           "use_theta_m = 1" if getattr(cfg, "use_theta_m", 0) else
           f"h_sca_adv_order = {cfg.h_sca_adv_order}" if int(cfg.h_sca_adv_order) != 5 else
           "open boundaries" if (cfg.open_x or cfg.open_y) and not _dy._boundary_forced(cfg) else None)
    if why:
        note_slow_path("ARWEN_PLUS_RK3_SLOW", why)
        return False
    return True


def prefold_applies(state, cfg, physics_tendencies) -> bool:
    """Whether the held dry and physics tendencies can be added up before the Runge-Kutta loop."""
    from woof.core import dycore as _dy
    from woof.core.regional_speed import note_slow_path
    if _dy.WRF_EXACT:
        return False
    why = ("use_theta_m = 1" if getattr(cfg, "use_theta_m", 0) else
           "the digital filter's diagnostics are being gathered"
           if getattr(state, "_dfi_diagnostics", None) is not None else
           f"held tendencies of type {type(physics_tendencies).__name__}"
           if physics_tendencies is not None and type(physics_tendencies).__name__ != "PhysicsTendencies" else None)
    if why:
        note_slow_path("ARWEN_PLUS_RK3_SLOW (held tendencies)", why)
        return False
    if getattr(state, "_dfi_diagnostics", None) is not None:
        return False
    # Another tendency object (a strict stage) may hold dry terms this sum has no row for.
    if physics_tendencies is not None:
        if type(physics_tendencies).__name__ != "PhysicsTendencies":
            return False
    return True


def prefold_dry_fixed(state, cfg, physics_tendencies):
    """Add up the held mixing, filter and physics tendencies once, before the Runge-Kutta loop.

    Returns ``(fix_ru, fix_rv, fix_rw, fix_rth, has_fix)`` living in ``state.scratch``.
    """
    from woof.core import dycore as _dy
    nz, ny, nx = state.p.shape
    has_smag = bool(_dy.wrf_mixing_package_active(cfg) or cfg.diff_6th_opt > 0 or cfg.obs_nudge_opt)

    phy_ru = getattr(physics_tendencies, "ru", None) if physics_tendencies is not None else None
    phy_rv = getattr(physics_tendencies, "rv", None) if physics_tendencies is not None else None
    phy_rw = getattr(physics_tendencies, "rw", None) if physics_tendencies is not None else None
    phy_rth = getattr(physics_tendencies, "rtheta", None) if physics_tendencies is not None else None

    mask = (1 if has_smag else 0)
    if phy_ru is not None:
        mask |= 2
    if phy_rv is not None:
        mask |= 4
    if phy_rw is not None:
        mask |= 8
    if phy_rth is not None:
        mask |= 16

    if mask == 0:
        return state.ru_t, state.rv_t, state.rw_t, state.rth_t, False

    out_ru = state.scratch(state.u.shape, "arwen_plus_fix_ru")
    out_rv = state.scratch(state.v.shape, "arwen_plus_fix_rv")
    out_rw = state.scratch(state.w.shape, "arwen_plus_fix_rw")
    out_rth = state.scratch(state.thp.shape, "arwen_plus_fix_rth")

    smag_ru = state.scratch(state.u.shape, "smag_ru") if has_smag else out_ru
    smag_rv = state.scratch(state.v.shape, "smag_rv") if has_smag else out_rv
    smag_rw = state.scratch(state.w.shape, "smag_rw") if has_smag else out_rw
    smag_rth = state.scratch(state.thp.shape, "smag_rth") if has_smag else out_rth

    grid = ((nx + 32) // 32, (ny + 8) // 8, nz + 1)
    get_kernel("arwen_plus_prefold_dry_fixed")(
        grid, _BLOCK,
        (out_ru, out_rv, out_rw, out_rth,
         smag_ru, smag_rv, smag_rw, smag_rth,
         phy_ru if phy_ru is not None else out_ru,
         phy_rv if phy_rv is not None else out_rv,
         phy_rw if phy_rw is not None else out_rw,
         phy_rth if phy_rth is not None else out_rth,
         np.int32(mask), np.int32(nz), np.int32(ny), np.int32(nx)),
    )
    return out_ru, out_rv, out_rw, out_rth, True


def held_after_advection(state, cfg, istage: int) -> bool:
    """Whether this stage's theta tendency must hold advection alone until a cumulus scheme's forcing is taken from it
    (dycore.capture_advective_theta_forcing: at the first stage, and at every stage for New Tiedtke's cu_physics = 16)."""
    return getattr(state, "rthften", None) is not None and (istage == 0 or cfg.cu_physics == 16)


def seed_stage_tendencies(state, cfg, prefolded, *, add: bool = False) -> None:
    """Start a stage's tendencies from the held sum, in one launch; with ``add``, add the sum to tendencies that hold
    the stage's own forcing already."""
    fix_ru, fix_rv, fix_rw, fix_rth, has_fix = prefolded
    nz, ny, nx = state.p.shape
    has_hdiab = int(cfg.mp_physics != 0)
    h_diab = state.h_diabatic if has_hdiab else state.p
    grid = ((nx + 32) // 32, (ny + 8) // 8, nz + 1)
    get_kernel("arwen_plus_add_stage_tendencies" if add else "arwen_plus_seed_stage_tendencies")(
        grid, _BLOCK,
        (state.ru_t, state.rv_t, state.rw_t, state.rth_t, state.rph_t, state.rmu_t,
         fix_ru, fix_rv, fix_rw, fix_rth,
         h_diab, state.mup, state.mub2d, state.c1h, state.c2h, state.msft,
         np.int32(has_fix), np.int32(has_hdiab), np.int32(state.has_msf),
         np.int32(nz), np.int32(ny), np.int32(nx)),
    )


def launch_slow_forcing_fused(state, cfg, ww, ru, rv, cq) -> None:
    """Pressure gradient, buoyancy, Coriolis and curvature in one launch, then the geopotential forcing."""
    from woof.core import dycore as _dy, dycore_fast as _df
    nz, ny, nx = state.p.shape
    cqu, cqv, cqw, use_cq = cq
    bx, by = int(_dy._boundary_x(cfg)), int(_dy._boundary_y(cfg))
    base3d = np.int32(state.phb.ndim == 3)
    rdx, rdy = 1.0 / cfg.dx, 1.0 / cfg.dy
    f32 = np.float32

    rotate = bool(state.rotational)
    f_arr, e_arr, sa_arr, ca_arr = (
        (state.f, state.e, state.sina, state.cosa) if rotate else (state.msft,) * 4
    )
    mode, qv, qc, qr, qi, qs, qg, qh = _df._buoyancy_species(state, cfg, bool(use_cq))

    get_kernel("arwen_plus_slow_pgf_buoy_cor")(
        ((nx + 31) // 32, (ny + 7) // 8, nz + 1), _BLOCK,
        (state.ru_t, state.rv_t, state.rw_t,
         ru, rv, state.u, state.v, state.w,
         state.p, state.pb, state.al, state.alt,
         state.php, state.phb, state.mup, state.mub2d,
         state.c1h, state.c2h, state.c1f, state.c2f,
         state.rdn, state.rdnw, state.fnm, state.fnp,
         state.cf1, state.cf2, state.cf3,
         np.int32(cfg.top_lid), state.cfn, state.cfn1,
         cqu, cqv, cqw, np.int32(use_cq),
         qv, qc, qr, qi, qs, qg, qh, np.int32(mode),
         state.msft, state.msfu, state.msfv,
         f_arr, e_arr, sa_arr, ca_arr,
         f32(rdx), f32(rdy), f32(0.5 * rdx), f32(0.5 * rdy),
         np.int32(rotate), np.int32(state.has_msf),
         np.int32(bx), np.int32(by), base3d,
         np.int32(nz), np.int32(ny), np.int32(nx)),
    )
    _df.get_kernel("dycore_slow_fast", "slow_geopotential_3d_fast")(
        ((nx + 31) // 32, (ny + 7) // 8, nz), _BLOCK,
        (state.rph_t, ww, state.w, state.u, state.v, state.php, state.phb,
         state.mup, state.mub2d, state.rdnw, state.fnm, state.fnp,
         state.c1f, state.c2f, state.cfn, state.cfn1,
         state.msft, state.msfu, state.msfv,
         f32(0.25 * rdx), f32(0.25 * rdy),
         np.int32(state.has_msf), np.int32(bx), np.int32(by),
         np.int32(_dy._boundary_forced(cfg)), np.int32(cfg.h_sca_adv_order),
         np.int32(1), np.int32(0), base3d,
         np.int32(nz), np.int32(ny), np.int32(nx)),
    )


def prepare_small_step_finish_fused(state, cfg, hdiab_dt: float = 0.0):
    """Bind the finish of one stage: winds, w, theta and geopotential in one sweep, then the column mass."""
    from woof.core import dycore as _dy
    nz, ny, nx = state.p.shape
    grid_3d = ((nx + 32) // 32, (ny + 8) // 8, nz + 1)
    st = ny * nx
    grid_2d = ((st + 255) // 256,)
    k_3d = get_kernel("arwen_plus_small_step_finish_3d")
    k_mup = get_kernel("arwen_plus_small_step_finish_mup_2d")
    remove_hdiab = int(bool(hdiab_dt))
    h_diab = state.h_diabatic if remove_hdiab else state.p
    args_3d = (
        state.u, state.v, state.w, state.thp, state.php, state.mup,
        state.u_pp, state.v_pp, state.w_pp, state.th_pp, state.ph_pp, state.mu_pp,
        state.mub2d, state.thb, state.c1h, state.c2h, state.c1f, state.c2f,
        state.msft, state.msfu, state.msfv, h_diab,
        np.float32(hdiab_dt), np.int32(remove_hdiab),
        np.int32(state.has_msf), np.int32(state.thb.ndim == 3),
        np.int32(_dy._boundary_x(cfg)), np.int32(_dy._boundary_y(cfg)),
        np.int32(nz), np.int32(ny), np.int32(nx),
    )
    args_mup = (state.mup, state.mu_pp, np.uint64(st))

    def launch() -> None:
        k_3d(grid_3d, _BLOCK, args_3d)
        k_mup(grid_2d, (256,), args_mup)

    return launch


#: The fused kernels, compiled after the base unit's own text (_module).  They live here, not in
#: woof/core/kernels/, so that folder holds the engine's own units only.
_CUDA = r"""
// ArWen+ slow tendencies and small-step finish (gpuwm/core/arwen_plus_rk3_slow.py): experimental, read only
// with ARWEN_PLUS=1.  Appended to dycore.cu, whose constants and index macros it uses.

// ---------------------------------------------------------------------------
// 1. Pre-fold held dry fixed tendencies + physics tendencies once before RK3:
//      ap_fix_ru  = (has_smag ? smag_ru  : 0) + (has_pru  ? phy_ru  : 0)
//      ap_fix_rv  = (has_smag ? smag_rv  : 0) + (has_prv  ? phy_rv  : 0)
//      ap_fix_rw  = (has_smag ? smag_rw  : 0) + (has_prw  ? phy_rw  : 0)
//      ap_fix_rth = (has_smag ? smag_rth : 0) + (has_prth ? phy_rth : 0)
//    Mask bits: 1=smag, 2=phy_ru, 4=phy_rv, 8=phy_rw, 16=phy_rth
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_prefold_dry_fixed(
    real* __restrict__ out_ru, real* __restrict__ out_rv,
    real* __restrict__ out_rw, real* __restrict__ out_rth,
    const real* __restrict__ smag_ru,  const real* __restrict__ smag_rv,
    const real* __restrict__ smag_rw,  const real* __restrict__ smag_rth,
    const real* __restrict__ phy_ru,   const real* __restrict__ phy_rv,
    const real* __restrict__ phy_rw,   const real* __restrict__ phy_rth,
    int mask, int nz, int ny, int nx)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    const int nxf = nx + 1, nyf = ny + 1;
    const bool has_smag = (mask & 1) != 0;

    if (k < nz && j < ny) {
        size_t uix = I3S(k, j, i, ny, nxf);
        real v = has_smag ? smag_ru[uix] : 0.0f;
        if (mask & 2) v += phy_ru[uix];
        out_ru[uix] = v;
    }
    if (k < nz && i < nx) {
        size_t vix = I3S(k, j, i, nyf, nx);
        real v = has_smag ? smag_rv[vix] : 0.0f;
        if (mask & 4) v += phy_rv[vix];
        out_rv[vix] = v;
    }
    if (i < nx && j < ny) {
        size_t wix = I3(k, j, i, ny, nx);
        real vw = has_smag ? smag_rw[wix] : 0.0f;
        if (mask & 8) vw += phy_rw[wix];
        out_rw[wix] = vw;
        if (k < nz) {
            real vt = has_smag ? smag_rth[wix] : 0.0f;
            if (mask & 16) vt += phy_rth[wix];
            out_rth[wix] = vt;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Single-launch RK-stage tendency seed:
//    Replaces zero_tendencies + physics.add_to_slow + add_fixed_dry_tendencies
//    + add_h_diabatic_tendency.
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_seed_stage_tendencies(
    real* __restrict__ ru_t, real* __restrict__ rv_t,
    real* __restrict__ rw_t, real* __restrict__ rth_t,
    real* __restrict__ rph_t, real* __restrict__ rmu_t,
    const real* __restrict__ fix_ru,  const real* __restrict__ fix_rv,
    const real* __restrict__ fix_rw,  const real* __restrict__ fix_rth,
    const real* __restrict__ h_diab,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ msft,
    int has_fix, int has_hdiab, int has_msf,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    const int nxf = nx + 1, nyf = ny + 1;
    if (k < nz && j < ny) {
        size_t uix = I3S(k, j, i, ny, nxf);
        ru_t[uix] = has_fix ? fix_ru[uix] : 0.0f;
    }
    if (k < nz && i < nx) {
        size_t vix = I3S(k, j, i, nyf, nx);
        rv_t[vix] = has_fix ? fix_rv[vix] : 0.0f;
    }
    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t ix = (size_t)k * ny * nx + c;
        if (k == 0) rmu_t[c] = 0.0f;
        rph_t[ix] = 0.0f;
        rw_t[ix] = has_fix ? fix_rw[ix] : 0.0f;
        if (k < nz) {
            real vt = has_fix ? fix_rth[ix] : 0.0f;
            if (has_hdiab) {
                real hd = (c1h[k] * (mub2d[c] + mup[c]) + c2h[k]) * h_diab[ix];
                if (has_msf) hd /= msft[c];
                vt += hd;
            }
            rth_t[ix] = vt;
        }
    }
}

// The same sum added to a stage's forcing (a cumulus scheme reads the theta advection first).
extern "C" __global__
void arwen_plus_add_stage_tendencies(
    real* __restrict__ ru_t, real* __restrict__ rv_t,
    real* __restrict__ rw_t, real* __restrict__ rth_t,
    real* __restrict__ rph_t, real* __restrict__ rmu_t,
    const real* __restrict__ fix_ru,  const real* __restrict__ fix_rv,
    const real* __restrict__ fix_rw,  const real* __restrict__ fix_rth,
    const real* __restrict__ h_diab,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ msft,
    int has_fix, int has_hdiab, int has_msf,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    const int nxf = nx + 1, nyf = ny + 1;
    if (k < nz && j < ny) {
        size_t uix = I3S(k, j, i, ny, nxf);
        if (has_fix) ru_t[uix] += fix_ru[uix];
    }
    if (k < nz && i < nx) {
        size_t vix = I3S(k, j, i, nyf, nx);
        if (has_fix) rv_t[vix] += fix_rv[vix];
    }
    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t ix = (size_t)k * ny * nx + c;
        if (has_fix) rw_t[ix] += fix_rw[ix];
        if (k < nz) {
            real vt = has_fix ? fix_rth[ix] : 0.0f;
            if (has_hdiab) {
                real hd = (c1h[k] * (mub2d[c] + mup[c]) + c2h[k]) * h_diab[ix];
                if (has_msf) hd /= msft[c];
                vt += hd;
            }
            rth_t[ix] += vt;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused Horizontal PGF + W Buoyancy (+ optional Coriolis/Curvature)
//    Reuses p - pb, mup, mub2d already in registers from PGF for w buoyancy
//    Eliminates duplicate reads of (p, pb, mup, mub2d) & duplicate RMW of (ru_t, rv_t)
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_slow_pgf_buoy_cor(
    real* __restrict__ ru_t, real* __restrict__ rv_t, real* __restrict__ rw_t,
    const real* __restrict__ ru, const real* __restrict__ rv,
    const real* __restrict__ u,  const real* __restrict__ v,  const real* __restrict__ w,
    const real* __restrict__ p,  const real* __restrict__ pb,
    const real* __restrict__ al, const real* __restrict__ alt,
    const real* __restrict__ php, const real* __restrict__ phb,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ rdn, const real* __restrict__ rdnw,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    real cf1, real cf2, real cf3,
    int top_lid, real cfn, real cfn1,
    const real* __restrict__ cqu, const real* __restrict__ cqv, const real* __restrict__ cqw,
    int use_cq,
    const real* __restrict__ qv, const real* __restrict__ qc, const real* __restrict__ qr,
    const real* __restrict__ qi, const real* __restrict__ qs, const real* __restrict__ qg,
    const real* __restrict__ qh,
    int buoy_mode,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ f_arr, const real* __restrict__ e_arr,
    const real* __restrict__ sa_arr, const real* __restrict__ ca_arr,
    real rdx, real rdy, real half_rdx, real half_rdy,
    int do_coriolis, int has_msf, int boundary_x, int boundary_y, int base3d,
    int nz, int ny, int nx)
{
    __shared__ real sc[8][9][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx;
    int j = blockIdx.y * 8 + ty;
    int k = blockIdx.z;  // 0..nz (k==nz handles top-level w buoyancy only)
    if (k > nz) return;

    const size_t st = (size_t)ny * nx;
    const int nxf = nx + 1, nyf = ny + 1;
    const bool in_x = (i < nx), in_y = (j < ny);

    auto qtot_at = [&](size_t h) -> real {
        real q = qv[h] + qc[h] + qr[h];
        if (buoy_mode >= 2) q += qi[h] + qs[h] + qg[h];
        if (buoy_mode == 3) q += qh[h];
        return q;
    };

    // Top w level (k == nz): buoyancy only
    if (k == nz) {
        if (in_x && in_y) {
            size_t c = (size_t)j * nx + i;
            size_t top_ix = (size_t)(nz - 1) * st + c;
            real pp_top = p[top_ix] - pb[base3d ? top_ix : (size_t)(nz - 1)];
            real term;
            if (buoy_mode != 0) {
                real cq1 = (buoy_mode < 0) ? cqw[top_ix]
                         : (1.0f / (1.0f + 0.5f * (qtot_at(top_ix) + qtot_at(top_ix - st))));
                real base_mass = c1f[nz] * mub2d[c] + c2f[nz];
                term = (cq1 * 2.0f * rdnw[nz - 1]) * (-pp_top) - c1f[nz] * mup[c] - (1.0f - cq1) * base_mass;
            } else {
                term = (2.0f * rdnw[nz - 1]) * (-pp_top) - c1f[nz] * mup[c];
            }
            real buoy = G * term;
            if (has_msf) buoy /= msft[c];
            rw_t[(size_t)nz * st + c] += buoy;
        }
        return;
    }

    const real c1k = c1h[k], c2k = c2h[k], rdnw_k = rdnw[k];
    real pp_below_A = 0.0f;

    auto load_cell = [&](int jj, int ii, bool save_below,
                         real& mass, real& ph_s, real& ph_h, real& pp_c,
                         real& qterm, real& alt_c, real& al_c, real& pb_c) {
        size_t c = (size_t)jj * nx + ii;
        size_t a = (size_t)k * st + c;
        mass = c1k * (mub2d[c] + mup[c]) + c2k;
        real php0 = php[a], php1 = php[a + st];
        ph_s = php0 + php1;
        size_t b0 = base3d ? a : (size_t)k;
        size_t b1 = base3d ? (a + st) : (size_t)(k + 1);
        ph_h = 0.5f * ((php0 + php1) + (phb[b0] + phb[b1]));
        pb_c = pb[b0];
        pp_c = p[a] - pb_c;
        alt_c = alt[a];
        al_c = al[a];

        auto pp_at = [&](int kk) -> real {
            size_t h = (size_t)kk * st + c;
            return p[h] - pb[base3d ? h : (size_t)kk];
        };
        real dpn_up, dpn_dn;
        if (k + 1 == nz) {
            dpn_up = top_lid ? (cfn * pp_c + cfn1 * pp_at(nz - 2)) : 0.0f;
        } else {
            dpn_up = fnm[k + 1] * pp_at(k + 1) + fnp[k + 1] * pp_c;
        }
        if (k == 0) {
            dpn_dn = cf1 * pp_c + cf2 * pp_at(1) + cf3 * pp_at(2);
        } else {
            real ppm1 = pp_at(k - 1);
            if (save_below) pp_below_A = ppm1;
            dpn_dn = fnm[k] * pp_c + fnp[k] * ppm1;
        }
        qterm = rdnw_k * (dpn_up - dpn_dn) - c1k * mup[c];
    };

    real mass_A=0, phs_A=0, phh_A=0, pp_A=0, qt_A=0, alt_A=0, al_A=0, pb_A=0;
    if (in_x && in_y) {
        load_cell(j, i, true, mass_A, phs_A, phh_A, pp_A, qt_A, alt_A, al_A, pb_A);
        sc[0][ty + 1][tx] = mass_A; sc[1][ty + 1][tx] = phs_A;
        sc[2][ty + 1][tx] = phh_A;  sc[3][ty + 1][tx] = pp_A;
        sc[4][ty + 1][tx] = qt_A;   sc[5][ty + 1][tx] = alt_A;
        sc[6][ty + 1][tx] = al_A;   sc[7][ty + 1][tx] = pb_A;
    }
    if (ty == 0 && in_x && j < ny) {
        int jb = (j == 0 ? ny - 1 : j - 1);
        real m0, s0, h0, p0, q0, at0, al0, pb0;
        load_cell(jb, i, false, m0, s0, h0, p0, q0, at0, al0, pb0);
        sc[0][0][tx] = m0; sc[1][0][tx] = s0; sc[2][0][tx] = h0;  sc[3][0][tx] = p0;
        sc[4][0][tx] = q0; sc[5][0][tx] = at0; sc[6][0][tx] = al0; sc[7][0][tx] = pb0;
    }
    __syncthreads();

    real mass_L = __shfl_up_sync(0xffffffffu, mass_A, 1);
    real phs_L  = __shfl_up_sync(0xffffffffu, phs_A,  1);
    real phh_L  = __shfl_up_sync(0xffffffffu, phh_A,  1);
    real pp_L   = __shfl_up_sync(0xffffffffu, pp_A,   1);
    real qt_L   = __shfl_up_sync(0xffffffffu, qt_A,   1);
    real alt_L  = __shfl_up_sync(0xffffffffu, alt_A,  1);
    real al_L   = __shfl_up_sync(0xffffffffu, al_A,   1);
    real pb_L   = __shfl_up_sync(0xffffffffu, pb_A,   1);

    real ru_add = 0.0f, rv_add = 0.0f;
    if (in_x && in_y) {
        if (tx == 0 && (!boundary_x || i > 0)) {
            int ib = (i == 0 ? nx - 1 : i - 1);
            load_cell(j, ib, false, mass_L, phs_L, phh_L, pp_L, qt_L, alt_L, al_L, pb_L);
        }
        if (!boundary_x || i > 0) {
            real term = 0.5f * half_rdx * (mass_A + mass_L)
                      * ((phs_A - phs_L) + (alt_A + alt_L) * (pp_A - pp_L) + (al_A + al_L) * (pb_A - pb_L))
                      + 0.5f * rdx * (phh_A - phh_L) * (qt_A + qt_L);
            if (use_cq) term = cqu[I3S(k, j, i, ny, nxf)] * term;
            ru_add = -term;
        }
        if (!boundary_y || j > 0) {
            real mS = sc[0][ty][tx], sS = sc[1][ty][tx], hS = sc[2][ty][tx], pS = sc[3][ty][tx];
            real qS = sc[4][ty][tx], atS = sc[5][ty][tx], alS = sc[6][ty][tx], pbS = sc[7][ty][tx];
            real term = 0.5f * half_rdy * (mass_A + mS)
                      * ((phs_A - sS) + (alt_A + atS) * (pp_A - pS) + (al_A + alS) * (pb_A - pbS))
                      + 0.5f * rdy * (phh_A - hS) * (qt_A + qS);
            if (use_cq) term = cqv[I3S(k, j, i, nyf, nx)] * term;
            rv_add = -term;
        }
    }

    // Optional Coriolis/curvature fused directly onto ru_add / rv_add (one RMW of ru_t, rv_t)
    if (do_coriolis) {
        __syncthreads(); // reuse sc[0..5] for Coriolis
        real c1k0 = c1f[k], c2k0 = c2f[k], c1k1 = c1f[k + 1], c2k1 = c2f[k + 1];
        auto cell_cor = [&](int jj, int ii, real& vx, real& rw_s, real& ru_s, real& rv_s,
                            real& fv, real& ev, real& sav, real& cav) {
            size_t c = (size_t)jj * nx + ii;
            real mut_c = mub2d[c] + mup[c];
            real inv_m = 1.0f / msft[c];
            size_t wk = (size_t)k * st + c;
            rw_s = ((c1k0 * mut_c + c2k0) * w[wk] + (c1k1 * mut_c + c2k1) * w[wk + st]) * inv_m;
            size_t u0 = I3S(k, jj, ii, ny, nxf);
            size_t v0 = I3S(k, jj, ii, nyf, nx);
            real ub = 0.5f * (u[u0] + u[u0 + 1]);
            real vb = 0.5f * (v[v0] + v[v0 + nx]);
            vx = ub * (msfv[(size_t)(jj + 1) * nx + ii] - msfv[(size_t)jj * nx + ii]) * rdy
               - vb * (msfu[(size_t)jj * nxf + ii + 1] - msfu[(size_t)jj * nxf + ii]) * rdx;
            ru_s = ru[u0] + ru[u0 + 1];
            rv_s = rv[v0] + rv[v0 + nx];
            fv = f_arr[c]; ev = e_arr[c]; sav = sa_arr[c]; cav = ca_arr[c];
        };
        real vxA=0, rwA=0, ruA=0, rvA=0, fA=0, eA=0, saA=0, caA=0;
        if (in_x && in_y) {
            cell_cor(j, i, vxA, rwA, ruA, rvA, fA, eA, saA, caA);
            sc[0][ty + 1][tx] = vxA; sc[1][ty + 1][tx] = rwA; sc[2][ty + 1][tx] = ruA;
            sc[3][ty + 1][tx] = fA;  sc[4][ty + 1][tx] = eA;  sc[5][ty + 1][tx] = saA;
        }
        if (ty == 0 && in_x && j < ny) {
            int jm = (j == 0 ? ny - 1 : j - 1);
            real vx0, rw0, ru0, rv0, f0, e0, sa0, ca0;
            cell_cor(jm, i, vx0, rw0, ru0, rv0, f0, e0, sa0, ca0);
            sc[0][0][tx] = vx0; sc[1][0][tx] = rw0; sc[2][0][tx] = ru0;
            sc[3][0][tx] = f0;  sc[4][0][tx] = e0;  sc[5][0][tx] = sa0;
        }
        __syncthreads();
        real vxL = __shfl_up_sync(0xffffffffu, vxA, 1);
        real rwL = __shfl_up_sync(0xffffffffu, rwA, 1);
        real rvL = __shfl_up_sync(0xffffffffu, rvA, 1);
        real fL  = __shfl_up_sync(0xffffffffu, fA,  1);
        real eL  = __shfl_up_sync(0xffffffffu, eA,  1);
        real caL = __shfl_up_sync(0xffffffffu, caA, 1);
        if (in_x && in_y) {
            if (tx == 0 && (!boundary_x || i > 0)) {
                int im = (i == 0 ? nx - 1 : i - 1);
                real ru_d, sa_d;
                cell_cor(j, im, vxL, rwL, ru_d, rvL, fL, eL, sa_d, caL);
            }
            if (!boundary_x || i > 0) {
                size_t out = I3S(k, j, i, ny, nxf);
                ru_add += (0.5f * (fA + fL) + 0.5f * (vxA + vxL)) * (0.25f * (rvA + rvL))
                        - (0.5f * (eA + eL) * (0.5f * (caA + caL)) + u[out] * RERADIUS) * (0.25f * (rwA + rwL));
            }
            if (!boundary_y || j > 0) {
                real vxS = sc[0][ty][tx], rwS = sc[1][ty][tx], ruS = sc[2][ty][tx];
                real fS  = sc[3][ty][tx], eS  = sc[4][ty][tx], saS = sc[5][ty][tx];
                size_t out = I3S(k, j, i, nyf, nx);
                rv_add += -(0.5f * (fA + fS) + 0.5f * (vxA + vxS)) * (0.25f * (ruA + ruS))
                        + (0.5f * (eA + eS) * (0.5f * (saA + saS)) - v[out] * RERADIUS) * (0.25f * (rwA + rwS));
            }
        }
    }

    // Write ru_t, rv_t once + W buoyancy/coriolis (reusing pp_A & pp_below_A already in regs)
    if (in_x && in_y) {
        if (!boundary_x || i > 0) {
            size_t out = I3S(k, j, i, ny, nxf);
            ru_t[out] += ru_add;
            if (!boundary_x && i == 0) ru_t[I3S(k, j, nx, ny, nxf)] += ru_add;
        }
        if (!boundary_y || j > 0) {
            size_t out = I3S(k, j, i, nyf, nx);
            rv_t[out] += rv_add;
            if (!boundary_y && j == 0) rv_t[I3S(k, ny, i, nyf, nx)] += rv_add;
        }
        if (k >= 1) {
            size_t c = (size_t)j * nx + i;
            size_t ix = (size_t)k * st + c;
            real dp = pp_A - pp_below_A;
            real term;
            if (buoy_mode != 0) {
                real cq1 = (buoy_mode < 0) ? cqw[ix]
                         : (1.0f / (1.0f + 0.5f * (qtot_at(ix) + qtot_at(ix - st))));
                real base_mass = c1f[k] * mub2d[c] + c2f[k];
                term = (cq1 * rdn[k]) * dp - c1f[k] * mup[c] - (1.0f - cq1) * base_mass;
            } else {
                term = rdn[k] * dp - c1f[k] * mup[c];
            }
            real rw_add = G * term;
            if (has_msf) rw_add /= msft[c];
            if (do_coriolis) {
                real fk = fnm[k], fkm = fnp[k];
                real ruf = 0.5f * (fk  * (ru[I3S(k, j, i, ny, nxf)]     + ru[I3S(k, j, i + 1, ny, nxf)])
                                 + fkm * (ru[I3S(k - 1, j, i, ny, nxf)] + ru[I3S(k - 1, j, i + 1, ny, nxf)]));
                real uf  = 0.5f * (fk  * (u[I3S(k, j, i, ny, nxf)]      + u[I3S(k, j, i + 1, ny, nxf)])
                                 + fkm * (u[I3S(k - 1, j, i, ny, nxf)]  + u[I3S(k - 1, j, i + 1, ny, nxf)]));
                real rvf = 0.5f * (fk  * (rv[I3S(k, j, i, nyf, nx)]     + rv[I3S(k, j + 1, i, nyf, nx)])
                                 + fkm * (rv[I3S(k - 1, j, i, nyf, nx)] + rv[I3S(k - 1, j + 1, i, nyf, nx)]));
                real vf  = 0.5f * (fk  * (v[I3S(k, j, i, nyf, nx)]      + v[I3S(k, j + 1, i, nyf, nx)])
                                 + fkm * (v[I3S(k - 1, j, i, nyf, nx)]  + v[I3S(k - 1, j + 1, i, nyf, nx)]));
                rw_add += e_arr[c] * (ca_arr[c] * ruf - sa_arr[c] * rvf) + RERADIUS * (ruf * uf + rvf * vf);
            }
            rw_t[ix] += rw_add;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Fused small_step_finish (u, v, w, thp, php) + 2D mup epilogue
//    Replaces small_step_finish_uv + small_step_finish_column_3d
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_small_step_finish_3d(
    real* __restrict__ u,   real* __restrict__ v,
    real* __restrict__ w,   real* __restrict__ thp, real* __restrict__ php,
    const real* __restrict__ mup,
    const real* __restrict__ u_pp, const real* __restrict__ v_pp,
    const real* __restrict__ w_pp, const real* __restrict__ th_pp,
    const real* __restrict__ ph_pp, const real* __restrict__ mu_pp,
    const real* __restrict__ mub2d, const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ h_diabatic,
    real hdiab_dt, int remove_hdiab,
    int has_msf, int base3d, int bx, int by,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    const size_t st = (size_t)ny * nx;
    const int nxf = nx + 1, nyf = ny + 1;

    if (k < nz) {
        real c1k = c1h[k], c2k = c2h[k];
        if (j < ny) {
            int ia = bx ? min(i, nx - 1) : (i == nx ? 0 : i);
            int ib = bx ? max(i - 1, 0)  : (i == 0 ? nx - 1 : i - 1);
            size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
            real mus_f = 0.5f * ((mub2d[ca] + mup[ca]) + (mub2d[cb] + mup[cb]));
            real mun_f = 0.5f * ((mub2d[ca] + mup[ca] + mu_pp[ca]) + (mub2d[cb] + mup[cb] + mu_pp[cb]));
            size_t uix = I3S(k, j, i, ny, nxf);
            real upp = u_pp[uix];
            if (has_msf) upp *= msfu[(size_t)j * nxf + i];
            u[uix] = ((c1k * mus_f + c2k) * u[uix] + upp) / (c1k * mun_f + c2k);
        }
        if (i < nx) {
            int ja = by ? min(j, ny - 1) : (j == ny ? 0 : j);
            int jb = by ? max(j - 1, 0)  : (j == 0 ? ny - 1 : j - 1);
            size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
            real mus_f = 0.5f * ((mub2d[ca] + mup[ca]) + (mub2d[cb] + mup[cb]));
            real mun_f = 0.5f * ((mub2d[ca] + mup[ca] + mu_pp[ca]) + (mub2d[cb] + mup[cb] + mu_pp[cb]));
            size_t vix = I3S(k, j, i, nyf, nx);
            real vpp = v_pp[vix];
            if (has_msf) vpp *= msfv[(size_t)j * nx + i];
            v[vix] = ((c1k * mus_f + c2k) * v[vix] + vpp) / (c1k * mun_f + c2k);
        }
    }

    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t f = (size_t)k * st + c;
        real mus = mub2d[c] + mup[c];
        real mun = mus + mu_pp[c];

        real ppw = w_pp[f];
        if (has_msf) ppw *= msft[c];
        w[f] = ((c1f[k] * mus + c2f[k]) * w[f] + ppw) / (c1f[k] * mun + c2f[k]);
        php[f] += ph_pp[f];

        if (k < nz) {
            real c1hk = c1h[k], c2hk = c2h[k];
            real cs = c1hk * mus + c2hk;
            real cn = c1hk * mun + c2hk;
            real thb_k = thb[base3d ? f : (size_t)k];
            real theta = thb_k + thp[f];
            real num = cs * theta + th_pp[f];
            if (remove_hdiab) {
                num -= (hdiab_dt * cs) * h_diabatic[f];
            }
            thp[f] = (num / cn) - thb_k;
        }
    }
}

extern "C" __global__
void arwen_plus_small_step_finish_mup_2d(
    real* __restrict__ mup, const real* __restrict__ mu_pp, size_t st)
{
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= st) return;
    mup[c] += mu_pp[c];
}
"""
