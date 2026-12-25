"""WOOF-ArWen+'s horizontal mixing (``ARWEN_PLUS=1``): experimental, opt-in, off by default.

Smagorinsky ``km_opt = 4`` on the full form (``diff_opt = 2``) and the sixth-order filter.  The geopotential
height and the density are formed once a step, the metric terms every scalar shares once, and each mass-point
scalar takes both operators in one launch.  The kernels are this module's _CUDA behind the ordinary
units' own text (smag2d.cu, diff6.cu).
"""
from __future__ import annotations


import numpy as np

from woof.core import arwen_plus

PART = "ARWEN_PLUS_MIXING"

_MOD_CACHE: dict = {}


def smag_enabled(cfg) -> bool:
    return (int(getattr(cfg, "diff_opt", 0)) == 2 and int(getattr(cfg, "km_opt", 0)) == 4
            and arwen_plus.on(PART, cfg))


def diff6_enabled(cfg) -> bool:
    return int(getattr(cfg, "diff_6th_opt", 0)) > 0 and arwen_plus.on(PART, cfg)


def _smag_module(index32: bool):
    import cupy as cp
    from woof.core import kernels as kmod
    dev = int(cp.cuda.Device().id)
    key = ("smag_v4", dev, bool(index32))
    mod = _MOD_CACHE.get(key)
    if mod is not None:
        return mod
    defines = (("GPUWM_SMAG_INDEX32", 1),) if index32 else ()
    base_src = (kmod.module_source_int_defines("smag2d", defines)
                if defines else kmod.module_source("smag2d"))
    extra_src = "\n#define ARWEN_PLUS_SMAG_SECTION 1\n" + _CUDA
    src = base_src + extra_src
    opts = kmod.module_options("smag2d")
    if "--ftz=false" in opts:
        mod = kmod._load_module_preserving_subnormals("arwen_plus_smag_v4", src, opts)
    else:
        from woof import numerics
        mod = cp.RawModule(code=src, options=numerics.effective_options(opts))
        mod.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.arwen_plus_mixing:smag", source=src,
                      options=numerics.effective_options(opts), module=mod)
    _MOD_CACHE[key] = mod
    return mod


def _diff6_module():
    import cupy as cp
    from woof.core import kernels as kmod
    dev = int(cp.cuda.Device().id)
    key = ("diff6_v4", dev)
    mod = _MOD_CACHE.get(key)
    if mod is not None:
        return mod
    base_src = kmod.module_source("diff6")
    extra_src = "\n#define ARWEN_PLUS_DIFF6_SECTION 1\n" + _CUDA
    src = base_src + extra_src
    opts = kmod.module_options("diff6")
    if "--ftz=false" in opts:
        mod = kmod._load_module_preserving_subnormals("arwen_plus_diff6_v4", src, opts)
    else:
        from woof import numerics
        mod = cp.RawModule(code=src, options=numerics.effective_options(opts))
        mod.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.arwen_plus_mixing:diff6", source=src,
                      options=numerics.effective_options(opts), module=mod)
    _MOD_CACHE[key] = mod
    return mod


def _prep_phi_rho(state, cfg, *, time_t: bool):
    """Precompute phi_w = phb + php and rho3d = (1+qv)/alt ONCE into state.scratch."""
    from woof.core import dycore as _dy
    nz, ny, nx = state.p.shape
    index32 = _dy.scalar_index32_fits(nz, ny, nx)
    mod = _smag_module(index32)
    php = state.php0 if time_t else state.php
    moist = state.qv is not None
    qv = (state.qv0 if time_t else state.qv) if moist else state.p
    phi_w = state.scratch((nz + 1, ny, nx), "arwen_plus_phiw")
    rho3d = state.scratch((nz, ny, nx), "arwen_plus_rho3d")
    mod.get_function("arwen_plus_smag_prep_phi_rho")(
        ((nx + 31) // 32, (ny + 7) // 8, nz + 1), (32, 8, 1),
        (php, state.phb, state.alt, qv, phi_w, rho3d,
         np.int32(state.phb.ndim == 3), np.int32(moist),
         np.int32(nz), np.int32(ny), np.int32(nx)),
    )
    return phi_w, rho3d


def compute_smag_deform_km_v4(state, cfg, km, kh, *, time_t: bool):
    """Deformation and eddy diffusivity; ``arwen_plus_phiw`` and ``arwen_plus_rho3d`` stay for the rest of the step."""
    from woof.core import dycore as _dy
    from woof.core.state import DTYPE

    nz, ny, nx = km.shape
    index32 = _dy.scalar_index32_fits(nz, ny, nx)
    mod = _smag_module(index32)
    phi_w, _rho3d = _prep_phi_rho(state, cfg, time_t=time_t)

    u = state.u0 if time_t else state.u
    v = state.v0 if time_t else state.v
    bx = int(_dy._boundary_x(cfg))
    by = int(_dy._boundary_y(cfg))
    rdx, rdy = DTYPE(1.0 / cfg.dx), DTYPE(1.0 / cfg.dy)

    # Match launch_wrf_smag2d_km's exact zero-alloc borrowed buffers for d11/d22/d12
    n = nz * ny * nx
    d11 = state.scratch((nz + 1, ny, nx), "smag_rw").ravel()[:n].reshape((nz, ny, nx))
    d22 = state.scratch((nz, ny, nx + 1), "smag_ru").ravel()[:n].reshape((nz, ny, nx))
    d12 = state.scratch((nz, ny + 1, nx), "smag_rv").ravel()[:n].reshape((nz, ny, nx))

    grid_m = ((nx + 31) // 32, (ny + 7) // 8, nz)
    block2d = (32, 8, 1)
    mod.get_function("arwen_plus_smag_deform_v4")(
        grid_m, block2d,
        (u, v, phi_w, state.msft, state.msfu, state.msfv,
         state.fnm, state.fnp, state.dn, state.dnw,
         rdx, rdy, DTYPE(state.cf1), DTYPE(state.cf2), DTYPE(state.cf3),
         d11, d22, d12,
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )
    mod.get_function("arwen_plus_smag_km_v4")(
        grid_m, block2d,
        (phi_w, state.msft, rdx, rdy, DTYPE(cfg.dx), DTYPE(cfg.dy),
         DTYPE(cfg.c_s), DTYPE(_dy._PRANDTL),
         d11, d22, d12, km, kh,
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )
    return (d11, d22, d12)


def compute_smag_hd_fast(state, cfg, km, kh, specs, deformation, *,
                         time_t: bool, mix2_exempt,
                         diff6_fuse_ctx: dict | None = None) -> set[str]:
    """Horizontal diffusion of the winds and every scalar row.

    With ``diff6_fuse_ctx`` the sixth-order filter of each mass-point scalar but theta goes into the same launch;
    the slots that took it are returned, and the caller filters the rest.
    """
    from woof.core import dycore as _dy
    from woof.core.state import DTYPE

    nz, ny, nx = km.shape
    index32 = _dy.scalar_index32_fits(nz, ny, nx)
    mod = _smag_module(index32)

    # compute_smag_deform_km_v4 formed both for this step.
    phi_w = state.scratch((nz + 1, ny, nx), "arwen_plus_phiw")
    rho3d = state.scratch((nz, ny, nx), "arwen_plus_rho3d")

    u = state.u0 if time_t else state.u
    v = state.v0 if time_t else state.v
    w = state.w0 if time_t else state.w
    bx = int(_dy._boundary_x(cfg))
    by = int(_dy._boundary_y(cfg))
    rdx = DTYPE(1.0 / cfg.dx)
    rdy = DTYPE(1.0 / cfg.dy)

    block2d = (32, 8, 1)
    grid_face = ((nx + 1 + 31) // 32, (ny + 1 + 7) // 8, nz)
    grid_u = ((nx + 1 + 31) // 32, (ny + 7) // 8, nz)
    grid_v = ((nx + 31) // 32, (ny + 1 + 7) // 8, nz)
    grid_w = ((nx + 31) // 32, (ny + 7) // 8, nz + 1)

    # --- 1. U and V stresses + horizontal divergence (phi_w & rho3d, zero `%`) ---
    d11, d22, d12 = deformation
    tau11 = state.scratch((nz, ny, nx), "arwen_plus_m0")
    tau22 = state.scratch((nz, ny, nx), "arwen_plus_m1")
    tau12 = state.scratch((nz, ny + 1, nx + 1), "arwen_plus_t12")

    mod.get_function("arwen_plus_smag_uv_tau_v4")(
        grid_face, block2d,
        (rho3d, km, d11, d22, d12, tau11, tau22, tau12,
         np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )
    ru_buf = state.scratch(specs[0][0].shape, specs[0][5])
    rv_buf = state.scratch(specs[1][0].shape, specs[1][5])
    mod.get_function("arwen_plus_smag_hd_u_v4")(
        grid_u, block2d,
        (phi_w, state.msfu, state.fnm, state.fnp, state.dnw, tau11, tau12, ru_buf,
         rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )
    mod.get_function("arwen_plus_smag_hd_v_v4")(
        grid_v, block2d,
        (phi_w, state.msfv, state.fnm, state.fnp, state.dnw, tau22, tau12, rv_buf,
         rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )

    # --- 2. W face stress precompute + fast divergence ---
    w_row = specs[2]
    w_buf = state.scratch(w_row[0].shape, w_row[5])
    if w_row[5] in mix2_exempt:
        w_buf[...] = 0
    else:
        w_km = w_row[2]
        tx = state.scratch((nz, ny, nx + 1), "diff6_x")
        ty = state.scratch((nz, ny + 1, nx), "diff6_y")
        mod.get_function("arwen_plus_smag_w_tau_v4")(
            grid_face, block2d,
            (u, v, w, phi_w, rho3d, w_km, state.msft, state.msfu, state.msfv,
             state.fnm, state.fnp, tx, ty,
             rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
        )
        mod.get_function("arwen_plus_smag_hd_w_v4")(
            grid_w, block2d,
            (phi_w, state.msft, state.dn, tx, ty, w_buf,
             rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
        )

    # --- 3. Collect active mass-point scalar rows ---
    scalar_rows = []
    for f, _tend, xk, c1, c2, slot, stag in specs[3:]:
        buf = state.scratch(f.shape, slot)
        if slot in mix2_exempt:
            buf[...] = 0
            continue
        if stag != "" or xk is not kh:
            buf[...] = 0
            _dy.launch_wrf_smag2d_hd(
                state, cfg, f, xk, buf, stagger=stag, time_t=time_t,
                full_theta=(slot == "smag_rth"),
            )
            _dy._zero_open_strips(buf, cfg, 1)
            continue
        scalar_rows.append((f, buf, slot == "smag_rth", slot, c1, c2))

    fused_d6_slots: set[str] = set()
    if not scalar_rows:
        return fused_d6_slots

    # Precompute all scalar-independent face/cell metrics once (v4 phi_w & rho3d)
    cx = state.scratch((nz, ny, nx + 1), "arwen_plus_cx")
    zfx = state.scratch((nz, ny, nx + 1), "arwen_plus_zfx")
    cy = state.scratch((nz, ny + 1, nx), "arwen_plus_cy")
    zfy = state.scratch((nz, ny + 1, nx), "arwen_plus_zfy")
    czxm = tau11  # arwen_plus_m0
    czym = tau22  # arwen_plus_m1
    cquot = state.scratch((nz, ny, nx), "arwen_plus_m2")

    mod.get_function("arwen_plus_smag_scalar_prep_v4")(
        grid_face, block2d,
        (phi_w, rho3d, kh, state.msft, state.msfu, state.msfv, state.dnw,
         cx, zfx, cy, zfy, czxm, czym, cquot,
         rdx, rdy, np.int32(nz), np.int32(ny), np.int32(nx), np.int32(bx), np.int32(by)),
    )

    # Configure optional in-kernel diff6 fusion for non-theta mass-point scalars
    d6_active = (diff6_fuse_ctx is not None and diff6_enabled(cfg)
                 and nx >= 8 and ny >= 8)
    if d6_active:
        d6_exempt = diff6_fuse_ctx["exempt"]
        mu_t = diff6_fuse_ctx["mu_t"]
        to_edge = bool(diff6_fuse_ctx["to_edge"])
        phb = state.phb
        d6_slopeopt = int(cfg.diff_6th_slopeopt) if (int(cfg.diff_6th_slopeopt) >= 1 and phb is not None and phb.ndim == 3) else 0
        d6_dzthr_x = DTYPE(float(cfg.diff_6th_thresh) * 9.81 * float(cfg.dx)) if d6_slopeopt >= 1 else DTYPE(1.0)
        d6_dzthr_y = DTYPE(float(cfg.diff_6th_thresh) * 9.81 * float(cfg.dy)) if d6_slopeopt >= 1 else DTYPE(1.0)
        d6_phb_arg = phb if d6_slopeopt >= 1 else mu_t
        d6_mono = int(cfg.diff_6th_opt)
        if to_edge:
            d6_ilo, d6_ihi, d6_jlo, d6_jhi = 0, nx - 1, 0, ny - 1
            d6_clamp = 1
        else:
            d6_ilo, d6_ihi, d6_jlo, d6_jhi = _dy.diff6_loop_bounds(nx, ny, nx, ny, bx, by)
            d6_clamp = 0
        dt_buf = mu_t
    else:
        d6_exempt = frozenset()
        mu_t = state.mub2d
        d6_phb_arg = state.mub2d
        dt_buf = state.mub2d
        d6_mono = 0
        d6_slopeopt = 0
        d6_dzthr_x = DTYPE(1.0)
        d6_dzthr_y = DTYPE(1.0)
        d6_ilo = d6_ihi = d6_jlo = d6_jhi = 0
        d6_clamp = 0

    cf1, cf2, cf3 = DTYPE(state.cf1), DTYPE(state.cf2), DTYPE(state.cf3)
    thb3d = int(state.thb.ndim == 3)

    desc_dtype = np.dtype(
        [("f_ptr", np.uint64, 32), ("t_ptr", np.uint64, 32),
         ("full_th", np.int32, 32), ("d6_coef", np.float32, 32),
         ("d6_dt_idx", np.int32, 32), ("count", np.int32)],
        align=True,
    )
    k_fused = mod.get_function("arwen_plus_smag_s_fused_all_v4")

    for base_idx in range(0, len(scalar_rows), 32):
        sub = scalar_rows[base_idx:base_idx + 32]
        n_sub = len(sub)
        desc = np.zeros(1, dtype=desc_dtype)
        for m, (f_arr, t_arr, is_fth, slot, c1, c2) in enumerate(sub):
            desc["f_ptr"][0, m] = np.uint64(f_arr.data.ptr)
            desc["t_ptr"][0, m] = np.uint64(t_arr.data.ptr)
            desc["full_th"][0, m] = np.int32(1 if is_fth else 0)
            # Fuse diff6 for all non-theta mass scalars sharing c1h/c2h & not exempt
            if (d6_active and not is_fth and slot not in d6_exempt
                    and c1 is state.c1h and c2 is state.c2h
                    and f_arr.shape == (nz, ny, nx)):
                fac = float(_dy._diff6_factor(cfg, slot))
                dt_val = float(_dy._diff6_dt(cfg, slot))
                if fac == 0.0:
                    desc["d6_dt_idx"][0, m] = np.int32(-2)
                    fused_d6_slots.add(slot)
                else:
                    coef = DTYPE(DTYPE(fac) * DTYPE(0.015625) / (DTYPE(2.0) * DTYPE(dt_val)))
                    desc["d6_coef"][0, m] = coef
                    dt_i = -1
                    desc["d6_dt_idx"][0, m] = np.int32(dt_i)
                    fused_d6_slots.add(slot)
            else:
                desc["d6_dt_idx"][0, m] = np.int32(-2)
        desc["count"][0] = np.int32(n_sub)
        desc_param = desc.view(np.dtype(("V", desc.nbytes)))

        # Transposed grid: (n_sub, nx_blk, ny_blk) -> all scalars share same (bx,by) tile in L2
        grid_fused = (n_sub, (nx + 31) // 32, (ny + 7) // 8)
        k_fused(
            grid_fused, block2d,
            (desc_param, state.msft, state.msfu, state.msfv,
             state.fnm, state.fnp, state.dn, state.dnw,
             state.thb, cx, zfx, cy, zfy, czxm, czym, cquot,
             mu_t, state.c1h, state.c2h, d6_phb_arg, dt_buf,
             np.int32(d6_mono), np.int32(d6_slopeopt), d6_dzthr_x, d6_dzthr_y,
             np.int32(d6_ilo), np.int32(d6_ihi), np.int32(d6_jlo), np.int32(d6_jhi),
             np.int32(d6_clamp),
             rdx, rdy, cf1, cf2, cf3,
             np.int32(thb3d), np.int32(nz), np.int32(ny), np.int32(nx),
             np.int32(bx), np.int32(by)),
        )

    return fused_d6_slots


def apply_diff6_rows_batched(state, cfg, diff6_rows, mu_t, *,
                             to_edge: bool, edge, maps: dict,
                             already_fused: set[str] | None = None) -> None:
    """Apply diff6 to all remaining ``diff6_rows`` not already fused into Smagorinsky."""
    from woof.core import dycore as _dy
    from woof.core.state import DTYPE

    nz, ny, nx = state.p.shape
    bx = _dy._boundary_x(cfg)
    by = _dy._boundary_y(cfg)
    skip = already_fused if already_fused is not None else ()

    mass_groups: dict[tuple, list] = {}
    fallback_rows = []
    for row in diff6_rows:
        f0, _tend, _xk, c1, c2, slot, stag = row
        if slot in skip:
            continue
        if stag != "" or slot == "smag_rtke" or f0.shape != (nz, ny, nx):
            fallback_rows.append(row)
            continue
        fac = float(_dy._diff6_factor(cfg, slot))
        dt_val = float(_dy._diff6_dt(cfg, slot))
        if fac == 0.0:
            continue
        key = (fac, dt_val, id(c1), id(c2))
        mass_groups.setdefault(key, []).append((f0, state.scratch(f0.shape, slot), c1, c2))

    for f0, _tend, _xk, c1, c2, slot, stag in fallback_rows:
        if slot == "smag_rtke":
            from woof.core import tke_budget
            budget_6 = tke_budget.term(state, cfg, "diffusion_6th")
            if budget_6 is not None:
                tmp = state.scratch(f0.shape, "diff6_m")
                tmp[...] = 0
                _dy.add_diff6_row(cfg, slot, f0, tmp, mu_t, c1, c2, stag, edge=edge, **maps)
                budget_6[...] = tmp
        _dy.add_diff6_row(cfg, slot, f0, state.scratch(f0.shape, slot),
                          mu_t, c1, c2, stag, edge=edge, **maps)

    if not mass_groups:
        return

    mod = _diff6_module()
    k_d6 = mod.get_function("arwen_plus_diff6_mass_batch4")
    block2d = (32, 8, 1)
    grid_m = ((nx + 31) // 32, (ny + 7) // 8, nz)

    phb = maps["phb"]
    msfu = maps["msfu"]
    msfv = maps["msfv"]
    msft = maps["msft"]
    slopeopt = int(cfg.diff_6th_slopeopt) if (int(cfg.diff_6th_slopeopt) >= 1 and phb is not None and phb.ndim == 3) else 0
    dzthr_x = DTYPE(float(cfg.diff_6th_thresh) * 9.81 * float(cfg.dx)) if slopeopt >= 1 else DTYPE(1.0)
    dzthr_y = DTYPE(float(cfg.diff_6th_thresh) * 9.81 * float(cfg.dy)) if slopeopt >= 1 else DTYPE(1.0)
    phb_arg = phb if slopeopt >= 1 else mu_t
    mono = int(cfg.diff_6th_opt)

    if to_edge:
        i_lo, i_hi, j_lo, j_hi = 0, nx - 1, 0, ny - 1
        clamp_edge = 1
    else:
        i_lo, i_hi, j_lo, j_hi = _dy.diff6_loop_bounds(nx, ny, nx, ny, bx, by)
        clamp_edge = 0

    for (fac, dt_val, _, _), items in mass_groups.items():
        coef = DTYPE(DTYPE(fac) * DTYPE(0.015625) / (DTYPE(2.0) * DTYPE(dt_val)))
        c1 = items[0][2]
        c2 = items[0][3]
        dt_buf = mu_t
        dt_idx = -1
        for start in range(0, len(items), 4):
            chunk = items[start:start + 4]
            cnt = len(chunk)
            f_arrs = [chunk[m][0] if m < cnt else chunk[0][0] for m in range(4)]
            t_arrs = [chunk[m][1] if m < cnt else chunk[0][1] for m in range(4)]
            k_d6(
                grid_m, block2d,
                (f_arrs[0], t_arrs[0], f_arrs[1], t_arrs[1],
                 f_arrs[2], t_arrs[2], f_arrs[3], t_arrs[3],
                 mu_t, c1, c2, phb_arg, msfu, msfv, msft,
                 coef, dt_buf, np.int32(dt_idx),
                 np.int32(mono), np.int32(slopeopt),
                 dzthr_x, dzthr_y,
                 np.int32(nz), np.int32(ny), np.int32(nx),
                 np.int32(i_lo), np.int32(i_hi), np.int32(j_lo), np.int32(j_hi),
                 np.int32(clamp_edge), np.int32(cnt)),
            )


#: The fused kernels, compiled after the base unit's own text (_smag_module and _diff6_module).  They live here, not in
#: woof/core/kernels/, so that folder holds the engine's own units only.
_CUDA = r"""
// ArWen+ horizontal mixing (gpuwm/core/arwen_plus_mixing.py): experimental, read only with ARWEN_PLUS=1.
//
// Appended to the ordinary unit it stands beside, so its constants, index types and limiter are that unit's:
// ARWEN_PLUS_SMAG_SECTION to smag2d.cu, ARWEN_PLUS_DIFF6_SECTION to diff6.cu.
//   - phi_w = phb + php and rho = (1 + qv)/alt are formed once a step and read by every kernel below;
//   - periodic and clamped neighbours are found without an integer division;
//   - every mass-point scalar takes its Smagorinsky flux divergence and, where its row has one, the
//     sixth-order filter in one launch and one write.

#ifdef ARWEN_PLUS_SMAG_SECTION

#ifndef WRF_SMAG_GRID_ARGS
#define WRF_SMAG_GRID_ARGS                                                     \
    const real* u, const real* v, const real* w,                              \
    const real* php, const real* phb, const real* alt, const real* qv,        \
    const real* msft, const real* msfu, const real* msfv,                     \
    const real* fnm, const real* fnp, const real* dn, const real* dnw,         \
    real rdx, real rdy, real dx, real dy, real cf1, real cf2, real cf3,        \
    int moist
#endif

// Branchless periodic/clamped index helpers
__device__ __forceinline__ int ap_wrap1(int a, int n) {
    return a < 0 ? a + n : (a >= n ? a - n : a);
}
__device__ __forceinline__ int ap_wrap3(int a, int n) {
    while (a < 0) a += n;
    while (a >= n) a -= n;
    return a;
}
__device__ __forceinline__ int ap_ix(int ii, int nx, int bx) {
    return bx ? (ii < 0 ? 0 : (ii >= nx ? nx - 1 : ii)) : ap_wrap1(ii, nx);
}
__device__ __forceinline__ int ap_iy(int jj, int ny, int by) {
    return by ? (jj < 0 ? 0 : (jj >= ny ? ny - 1 : jj)) : ap_wrap1(jj, ny);
}
__device__ __forceinline__ int ap_ix3(int ii, int nx, int bx) {
    return bx ? (ii < 0 ? 0 : (ii >= nx ? nx - 1 : ii)) : ap_wrap3(ii, nx);
}
__device__ __forceinline__ int ap_iy3(int jj, int ny, int by) {
    return by ? (jj < 0 ? 0 : (jj >= ny ? ny - 1 : jj)) : ap_wrap3(jj, ny);
}
__device__ __forceinline__ int ap_iu(int ii, int nx, int bx) {
    return bx ? (ii < 0 ? 0 : (ii > nx ? nx : ii)) : ap_wrap1(ii, nx);
}
__device__ __forceinline__ int ap_jv(int jj, int ny, int by) {
    return by ? (jj < 0 ? 0 : (jj > ny ? ny : jj)) : ap_wrap1(jj, ny);
}

// ---------------------------------------------------------------------------
// 0. Precompute phi_w(k,j,i) = phb + php and rho3d = (1+qv)/alt
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_smag_prep_phi_rho(
    const real* __restrict__ php, const real* __restrict__ phb,
    const real* __restrict__ alt, const real* __restrict__ qv,
    real* __restrict__ phi_w,     // (nz+1, ny, nx)
    real* __restrict__ rho3d,     // (nz, ny, nx)
    int phb3d, int moist,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k > nz) return;
    SmagIndex idx = I3(k, j, i, ny, nx);
    real phb_v = phb3d ? phb[idx] : phb[k];
    phi_w[idx] = phb_v + php[idx];
    if (k < nz) {
        rho3d[idx] = moist ? ((1.0f + qv[idx]) / alt[idx]) : (1.0f / alt[idx]);
    }
}

// Fast phi_w-based metric helpers
__device__ __forceinline__
real ap_phi(const real* __restrict__ phi_w, int kw, int j, int i, int ny, int nx, int bx, int by) {
    return phi_w[I3(kw, ap_iy(j, ny, by), ap_ix(i, nx, bx), ny, nx)];
}
__device__ __forceinline__
real ap_zx(const real* __restrict__ phi_w, real rdxG, int kw, int j, int iface, int ny, int nx, int bx, int by) {
    if (bx && iface <= 0) return 0.0f;
    if (bx && iface >= nx) iface = nx - 1;
    int jj = ap_iy(j, ny, by);
    int ip = ap_ix(iface, nx, bx), im = ap_ix(iface - 1, nx, bx);
    return rdxG * (phi_w[I3(kw, jj, ip, ny, nx)] - phi_w[I3(kw, jj, im, ny, nx)]);
}
__device__ __forceinline__
real ap_zy(const real* __restrict__ phi_w, real rdyG, int kw, int jface, int i, int ny, int nx, int bx, int by) {
    if (by && jface <= 0) return 0.0f;
    if (by && jface >= ny) jface = ny - 1;
    int ii = ap_ix(i, nx, bx);
    int jp = ap_iy(jface, ny, by), jm = ap_iy(jface - 1, ny, by);
    return rdyG * (phi_w[I3(kw, jp, ii, ny, nx)] - phi_w[I3(kw, jm, ii, ny, nx)]);
}
__device__ __forceinline__
real ap_rdzw(const real* __restrict__ phi_w, int k, int j, int i, int ny, int nx, int bx, int by) {
    int jj = ap_iy(j, ny, by), ii = ap_ix(i, nx, bx);
    return G / (phi_w[I3(k + 1, jj, ii, ny, nx)] - phi_w[I3(k, jj, ii, ny, nx)]);
}
__device__ __forceinline__
real ap_rdz(const real* __restrict__ phi_w, int kw, int j, int i, int nz, int ny, int nx, int bx, int by) {
    int jj = ap_iy(j, ny, by), ii = ap_ix(i, nx, bx);
    int k_hi = (kw <= 0) ? 1 : (kw >= nz ? nz : kw + 1);
    int k_lo = (kw <= 0) ? 0 : (kw >= nz ? nz - 1 : kw - 1);
    return (2.0f * G) / (phi_w[I3(k_hi, jj, ii, ny, nx)] - phi_w[I3(k_lo, jj, ii, ny, nx)]);
}

// ---------------------------------------------------------------------------
// 1. Deformation + Km/Kh
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_smag_deform_v4(
    const real* __restrict__ u, const real* __restrict__ v,
    const real* __restrict__ phi_w,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ dn, const real* __restrict__ dnw,
    real rdx, real rdy, real cf1, real cf2, real cf3,
    real* __restrict__ d11, real* __restrict__ d22, real* __restrict__ d12,
    int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const int nxf = nx + 1, nyf = ny + 1;
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG;
    const real rdyG = rdy * invG;

    auto uhat = [&](int kk, int jj, int iface) -> real {
        int rj = ap_iy(jj, ny, by), ri = ap_iu(iface, nx, bx);
        return u[I3S(kk, rj, ri, ny, nxf)] / msfu[(SmagIndex)rj * nxf + ri];
    };
    auto vhat = [&](int kk, int jface, int ii) -> real {
        int rj = ap_jv(jface, ny, by), ri = ap_ix(ii, nx, bx);
        return v[I3S(kk, rj, ri, nyf, nx)] / msfv[(SmagIndex)rj * nx + ri];
    };
    auto full_interp = [&](int kw, auto pair_fn) -> real {
        if (kw <= 0)
            return 0.5f * __fmaf_rn(cf3, pair_fn(2), __fmaf_rn(cf1, pair_fn(0), __fmul_rn(cf2, pair_fn(1))));
        if (kw >= nz) {
            real cft2 = __fdiv_rn(__fmul_rn(-0.5f, dnw[nz - 1]), dn[nz - 1]);
            return 0.5f * __fmaf_rn(cft2, pair_fn(nz - 2), __fmul_rn(__fsub_rn(1.0f, cft2), pair_fn(nz - 1)));
        }
        return 0.5f * __fmaf_rn(fnm[kw], pair_fn(kw), __fmul_rn(fnp[kw], pair_fn(kw - 1)));
    };

    real rdzw_c = ap_rdzw(phi_w, k, j, i, ny, nx, bx, by);
    real mm = msft[(SmagIndex)j * nx + i];
    real two_mm2 = 2.0f * mm * mm;

    real tmpzx11 = 0.25f * (ap_zx(phi_w, rdxG, k, j, i, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k, j, i + 1, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k + 1, j, i, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k + 1, j, i + 1, ny, nx, bx, by));
    auto ux_pair = [&](int kk) -> real { return uhat(kk, j, i) + uhat(kk, j, i + 1); };
    real slope11 = (full_interp(k + 1, ux_pair) - full_interp(k, ux_pair)) * tmpzx11 * rdzw_c;
    real out11 = two_mm2 * (rdx * (uhat(k, j, i + 1) - uhat(k, j, i)) - slope11);

    real tmpzy22 = 0.25f * (ap_zy(phi_w, rdyG, k, j, i, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k, j + 1, i, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k + 1, j, i, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k + 1, j + 1, i, ny, nx, bx, by));
    auto vy_pair = [&](int kk) -> real { return vhat(kk, j, i) + vhat(kk, j + 1, i); };
    real slope22 = (full_interp(k + 1, vy_pair) - full_interp(k, vy_pair)) * tmpzy22 * rdzw_c;
    real out22 = two_mm2 * (rdy * (vhat(k, j + 1, i) - vhat(k, j, i)) - slope22);

    int i12 = bx ? (i <= 0 ? (nx > 1 ? 1 : 0) : (i >= nx ? nx - 1 : i)) : i;
    int j12 = by ? (j <= 0 ? (ny > 1 ? 1 : 0) : (j >= ny ? ny - 1 : j)) : j;
    int i12u = ap_iu(i12, nx, bx), jm = ap_iy(j12 - 1, ny, by), jc = ap_iy(j12, ny, by);
    int i12v = ap_ix(i12, nx, bx), im = ap_ix(i12 - 1, nx, bx), j12v = ap_jv(j12, ny, by);
    real mm12 = 0.25f * (msfu[(SmagIndex)jm * nxf + i12u] + msfu[(SmagIndex)jc * nxf + i12u])
                      * (msfv[(SmagIndex)j12v * nx + im] + msfv[(SmagIndex)j12v * nx + i12v]);
    real rr = ((i12 == i && j12 == j) ? rdzw_c : ap_rdzw(phi_w, k, j12, i12, ny, nx, bx, by))
            + ap_rdzw(phi_w, k, j12, i12 - 1, ny, nx, bx, by)
            + ap_rdzw(phi_w, k, j12 - 1, i12 - 1, ny, nx, bx, by)
            + ap_rdzw(phi_w, k, j12 - 1, i12, ny, nx, bx, by);
    real tmpzy12 = 0.25f * (ap_zy(phi_w, rdyG, k, j12, i12 - 1, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k, j12, i12, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k + 1, j12, i12 - 1, ny, nx, bx, by)
                          + ap_zy(phi_w, rdyG, k + 1, j12, i12, ny, nx, bx, by));
    auto uc_pair = [&](int kk) -> real { return uhat(kk, j12 - 1, i12) + uhat(kk, j12, i12); };
    real uslope = (full_interp(k + 1, uc_pair) - full_interp(k, uc_pair)) * 0.25f * tmpzy12 * rr;
    real tmpzx12 = 0.25f * (ap_zx(phi_w, rdxG, k, j12 - 1, i12, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k, j12, i12, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k + 1, j12 - 1, i12, ny, nx, bx, by)
                          + ap_zx(phi_w, rdxG, k + 1, j12, i12, ny, nx, bx, by));
    auto vc_pair = [&](int kk) -> real { return vhat(kk, j12, i12 - 1) + vhat(kk, j12, i12); };
    real vslope = (full_interp(k + 1, vc_pair) - full_interp(k, vc_pair)) * 0.25f * tmpzx12 * rr;
    real out12 = mm12 * (rdy * (uhat(k, j12, i12) - uhat(k, j12 - 1, i12)) - uslope
                       + rdx * (vhat(k, j12, i12) - vhat(k, j12, i12 - 1)) - vslope);

    SmagIndex idx = I3(k, j, i, ny, nx);
    d11[idx] = out11;
    d22[idx] = out22;
    d12[idx] = out12;
}

extern "C" __global__
void arwen_plus_smag_km_v4(
    const real* __restrict__ phi_w, const real* __restrict__ msft,
    real rdx, real rdy, real dx, real dy, real c_s, real prandtl,
    const real* __restrict__ d11a, const real* __restrict__ d22a, const real* __restrict__ d12a,
    real* __restrict__ xkmh, real* __restrict__ xkhh,
    int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    SmagIndex idx = I3(k, j, i, ny, nx);
    if ((bx && (i == 0 || i == nx - 1)) || (by && (j == 0 || j == ny - 1))) {
        xkmh[idx] = 0.0f;
        xkhh[idx] = 0.0f;
        return;
    }
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG;
    const real rdyG = rdy * invG;
    int ip = ap_ix(i + 1, nx, bx), jp = ap_iy(j + 1, ny, by);
    real d11 = d11a[idx], d22 = d22a[idx];
    real d12 = 0.25f * (d12a[idx] + d12a[I3(k, jp, i, ny, nx)]
                      + d12a[I3(k, j, ip, ny, nx)] + d12a[I3(k, jp, ip, ny, nx)]);
    real strain = sqrtf(0.25f * (d11 - d22) * (d11 - d22) + d12 * d12);
    real map = msft[(SmagIndex)j * nx + i];
    real dxm = dx / map, dym = dy / map;
    real mlen = sqrtf(dxm * dym);
    real km = fminf(c_s * c_s * mlen * mlen * strain, 10.0f * mlen);

    real rdzw = ap_rdzw(phi_w, k, j, i, ny, nx, bx, by);
    real sx = 0.25f * (fabsf(ap_zx(phi_w, rdxG, k, j, i, ny, nx, bx, by))
                     + fabsf(ap_zx(phi_w, rdxG, k, j, i + 1, ny, nx, bx, by))
                     + fabsf(ap_zx(phi_w, rdxG, k + 1, j, i, ny, nx, bx, by))
                     + fabsf(ap_zx(phi_w, rdxG, k + 1, j, i + 1, ny, nx, bx, by))) * rdzw * dxm;
    real sy = 0.25f * (fabsf(ap_zy(phi_w, rdyG, k, j, i, ny, nx, bx, by))
                     + fabsf(ap_zy(phi_w, rdyG, k, j + 1, i, ny, nx, bx, by))
                     + fabsf(ap_zy(phi_w, rdyG, k + 1, j, i, ny, nx, bx, by))
                     + fabsf(ap_zy(phi_w, rdyG, k + 1, j + 1, i, ny, nx, bx, by))) * rdzw * dym;
    real alpha = fmaxf(sqrtf(sx * sx + sy * sy), 1.0f);
    real def_limit = fmaxf(10.0f / mlen, 1.0e-3f);
    km /= strain > def_limit ? alpha * alpha : alpha;
    xkmh[idx] = km;
    xkhh[idx] = km / prandtl;
}

// ---------------------------------------------------------------------------
// 2. U/V/W Stresses & Divergences (uses precomputed phi_w & rho3d)
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_smag_uv_tau_v4(
    const real* __restrict__ rho3d, const real* __restrict__ km,
    const real* __restrict__ d11, const real* __restrict__ d22, const real* __restrict__ d12,
    real* __restrict__ tau11, real* __restrict__ tau22, real* __restrict__ tau12,
    int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (k >= nz || i > nx || j > ny) return;
    if (i < nx && j < ny) {
        SmagIndex at = I3(k, j, i, ny, nx);
        real rk = -rho3d[at] * km[at];
        tau11[at] = rk * d11[at];
        tau22[at] = rk * d22[at];
    }
    int ic = ap_ix(i, nx, bx), im = ap_ix(i - 1, nx, bx);
    int jc = ap_iy(j, ny, by), jm = ap_iy(j - 1, ny, by);
    SmagIndex a00 = I3(k, jc, ic, ny, nx), a01 = I3(k, jc, im, ny, nx);
    SmagIndex a10 = I3(k, jm, ic, ny, nx), a11 = I3(k, jm, im, ny, nx);
    real rhoavg = 0.25f * (rho3d[a00] + rho3d[a01] + rho3d[a11] + rho3d[a10]);
    real kavg   = 0.25f * (km[a00]    + km[a01]    + km[a11]    + km[a10]);
    tau12[I3S(k, j, i, ny + 1, nx + 1)] = -rhoavg * kavg * d12[a00];
}

__device__ __forceinline__
real ap_t12_at_v4(const real* __restrict__ tau12, int k, int j, int i, int ny, int nx, int bx, int by) {
    int jj = by ? (j < 0 ? 0 : (j > ny ? ny : j)) : ap_wrap1(j, ny);
    int ii = bx ? (i < 0 ? 0 : (i > nx ? nx : i)) : ap_wrap1(i, nx);
    return tau12[I3S(k, jj, ii, ny + 1, nx + 1)];
}

extern "C" __global__
void arwen_plus_smag_hd_u_v4(
    const real* __restrict__ phi_w, const real* __restrict__ msfu,
    const real* __restrict__ fnm, const real* __restrict__ fnp, const real* __restrict__ dnw,
    const real* __restrict__ tau11, const real* __restrict__ tau12,
    real* __restrict__ tend,
    real rdx, real rdy, int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx + 1 || j >= ny || k >= nz) return;
    SmagIndex out_idx = I3S(k, j, i, ny, nx + 1);
    if ((bx && (i == 0 || i == nx)) || (by && (j == 0 || j == ny - 1))) {
        tend[out_idx] = 0.0f;
        return;
    }
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG, rdyG = rdy * invG;
    int ic = ap_ix(i, nx, bx), im = ap_ix(i - 1, nx, bx);
    int iu = ap_iu(i, nx, bx), jj = ap_iy(j, ny, by);
    real msf = msfu[(SmagIndex)jj * (nx + 1) + iu];
    real dz_ic = (phi_w[I3(k + 1, jj, ic, ny, nx)] - phi_w[I3(k, jj, ic, ny, nx)]) * invG;
    real dz_im = (phi_w[I3(k + 1, jj, im, ny, nx)] - phi_w[I3(k, jj, im, ny, nx)]) * invG;
    real tmpdz = 0.5f * (dz_ic + dz_im);
    real zx_u = 0.5f * (ap_zx(phi_w, rdxG, k, j, i, ny, nx, bx, by)
                      + ap_zx(phi_w, rdxG, k + 1, j, i, ny, nx, bx, by));
    real zy_u = 0.125f * (
        ap_zy(phi_w, rdyG, k, j, im, ny, nx, bx, by)     + ap_zy(phi_w, rdyG, k, j, ic, ny, nx, bx, by)
      + ap_zy(phi_w, rdyG, k, j + 1, im, ny, nx, bx, by) + ap_zy(phi_w, rdyG, k, j + 1, ic, ny, nx, bx, by)
      + ap_zy(phi_w, rdyG, k + 1, j, im, ny, nx, bx, by) + ap_zy(phi_w, rdyG, k + 1, j, ic, ny, nx, bx, by)
      + ap_zy(phi_w, rdyG, k + 1, j + 1, im, ny, nx, bx, by) + ap_zy(phi_w, rdyG, k + 1, j + 1, ic, ny, nx, bx, by));

    real t11_ic = tau11[I3(k, jj, ic, ny, nx)], t11_im = tau11[I3(k, jj, im, ny, nx)];
    real t12_p  = ap_t12_at_v4(tau12, k, j + 1, i, ny, nx, bx, by);
    real t12_c  = ap_t12_at_v4(tau12, k, j, i, ny, nx, bx, by);
    real divh = msf * rdx * (t11_ic - t11_im) + msf * rdy * (t12_p - t12_c);

    real first = 0.0f;
    if (zx_u != 0.0f) {
        real cur_s = t11_im + t11_ic;
        real hi = (k + 1 < nz) ? 0.5f * (fnm[k + 1] * (tau11[I3(k + 1, jj, im, ny, nx)] + tau11[I3(k + 1, jj, ic, ny, nx)]) + fnp[k + 1] * cur_s) : 0.0f;
        real lo = (k > 0)      ? 0.5f * (fnm[k] * cur_s + fnp[k] * (tau11[I3(k - 1, jj, im, ny, nx)] + tau11[I3(k - 1, jj, ic, ny, nx)])) : 0.0f;
        first = __fdiv_rn(msf * zx_u * (hi - lo), tmpdz);
    }
    real second = 0.0f;
    if (zy_u != 0.0f) {
        real cur_s = t12_p + t12_c;
        real hi = (k + 1 < nz) ? 0.5f * (fnm[k + 1] * (ap_t12_at_v4(tau12, k + 1, j + 1, i, ny, nx, bx, by) + ap_t12_at_v4(tau12, k + 1, j, i, ny, nx, bx, by)) + fnp[k + 1] * cur_s) : 0.0f;
        real lo = (k > 0)      ? 0.5f * (fnm[k] * cur_s + fnp[k] * (ap_t12_at_v4(tau12, k - 1, j + 1, i, ny, nx, bx, by) + ap_t12_at_v4(tau12, k - 1, j, i, ny, nx, bx, by))) : 0.0f;
        second = __fdiv_rn(msf * zy_u * (hi - lo), tmpdz);
    }
    tend[out_idx] = __fdiv_rn(G * tmpdz, dnw[k]) * ((divh - first) - second);
}

extern "C" __global__
void arwen_plus_smag_hd_v_v4(
    const real* __restrict__ phi_w, const real* __restrict__ msfv,
    const real* __restrict__ fnm, const real* __restrict__ fnp, const real* __restrict__ dnw,
    const real* __restrict__ tau22, const real* __restrict__ tau12,
    real* __restrict__ tend,
    real rdx, real rdy, int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny + 1 || k >= nz) return;
    SmagIndex out_idx = I3S(k, j, i, ny + 1, nx);
    if ((bx && (i == 0 || i == nx - 1)) || (by && (j == 0 || j == ny))) {
        tend[out_idx] = 0.0f;
        return;
    }
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG, rdyG = rdy * invG;
    int jc = ap_iy(j, ny, by), jm = ap_iy(j - 1, ny, by);
    int jv = ap_jv(j, ny, by), ii = ap_ix(i, nx, bx);
    real msf = msfv[(SmagIndex)jv * nx + ii];
    real dz_jc = (phi_w[I3(k + 1, jc, ii, ny, nx)] - phi_w[I3(k, jc, ii, ny, nx)]) * invG;
    real dz_jm = (phi_w[I3(k + 1, jm, ii, ny, nx)] - phi_w[I3(k, jm, ii, ny, nx)]) * invG;
    real tmpdz = 0.5f * (dz_jc + dz_jm);
    real zx_v = 0.125f * (
        ap_zx(phi_w, rdxG, k, jc, i, ny, nx, bx, by)     + ap_zx(phi_w, rdxG, k, jc, i + 1, ny, nx, bx, by)
      + ap_zx(phi_w, rdxG, k, jm, i, ny, nx, bx, by)     + ap_zx(phi_w, rdxG, k, jm, i + 1, ny, nx, bx, by)
      + ap_zx(phi_w, rdxG, k + 1, jc, i, ny, nx, bx, by) + ap_zx(phi_w, rdxG, k + 1, jc, i + 1, ny, nx, bx, by)
      + ap_zx(phi_w, rdxG, k + 1, jm, i, ny, nx, bx, by) + ap_zx(phi_w, rdxG, k + 1, jm, i + 1, ny, nx, bx, by));
    real zy_v = 0.5f * (ap_zy(phi_w, rdyG, k, j, i, ny, nx, bx, by)
                      + ap_zy(phi_w, rdyG, k + 1, j, i, ny, nx, bx, by));

    real t22_jc = tau22[I3(k, jc, ii, ny, nx)], t22_jm = tau22[I3(k, jm, ii, ny, nx)];
    real t12_p  = ap_t12_at_v4(tau12, k, j, i + 1, ny, nx, bx, by);
    real t12_c  = ap_t12_at_v4(tau12, k, j, i, ny, nx, bx, by);
    real divh = msf * rdy * (t22_jc - t22_jm) + msf * rdx * (t12_p - t12_c);

    real first = 0.0f;
    if (zx_v != 0.0f) {
        real cur_s = t12_p + t12_c;
        real hi = (k + 1 < nz) ? 0.5f * (fnm[k + 1] * (ap_t12_at_v4(tau12, k + 1, j, i + 1, ny, nx, bx, by) + ap_t12_at_v4(tau12, k + 1, j, i, ny, nx, bx, by)) + fnp[k + 1] * cur_s) : 0.0f;
        real lo = (k > 0)      ? 0.5f * (fnm[k] * cur_s + fnp[k] * (ap_t12_at_v4(tau12, k - 1, j, i + 1, ny, nx, bx, by) + ap_t12_at_v4(tau12, k - 1, j, i, ny, nx, bx, by))) : 0.0f;
        first = __fdiv_rn(msf * zx_v * (hi - lo), tmpdz);
    }
    real second = 0.0f;
    if (zy_v != 0.0f) {
        real cur_s = t22_jm + t22_jc;
        real hi = (k + 1 < nz) ? 0.5f * (fnm[k + 1] * (tau22[I3(k + 1, jm, ii, ny, nx)] + tau22[I3(k + 1, jc, ii, ny, nx)]) + fnp[k + 1] * cur_s) : 0.0f;
        real lo = (k > 0)      ? 0.5f * (fnm[k] * cur_s + fnp[k] * (tau22[I3(k - 1, jm, ii, ny, nx)] + tau22[I3(k - 1, jc, ii, ny, nx)])) : 0.0f;
        second = __fdiv_rn(msf * zy_v * (hi - lo), tmpdz);
    }
    tend[out_idx] = __fdiv_rn(G * tmpdz, dnw[k]) * ((divh - first) - second);
}

extern "C" __global__
void arwen_plus_smag_w_tau_v4(
    const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w,
    const real* __restrict__ phi_w, const real* __restrict__ rho3d, const real* __restrict__ km,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    real* __restrict__ tx, real* __restrict__ ty,
    real rdx, real rdy, int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int kw = blockIdx.z;
    if (kw >= nz || i > nx || j > ny) return;
    if (kw == 0) {
        if (i <= nx && j < ny) tx[I3S(0, j, i, ny, nx + 1)] = 0.0f;
        if (i < nx && j <= ny) ty[I3S(0, j, i, ny + 1, nx)] = 0.0f;
        return;
    }
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG, rdyG = rdy * invG;
    const real fnmk = fnm[kw], fnpk = fnp[kw];

    auto what = [&](int kk, int jj, int ii) -> real {
        int rj = ap_iy(jj, ny, by), ri = ap_ix(ii, nx, bx);
        return w[I3(kk, rj, ri, ny, nx)] / msft[(SmagIndex)rj * nx + ri];
    };

    if (i <= nx && j < ny) {
        int ic = ap_ix(i, nx, bx), im = ap_ix(i - 1, nx, bx), jj = ap_iy(j, ny, by);
        real rhoavg = 0.5f * (fnmk * (rho3d[I3(kw, jj, im, ny, nx)] + rho3d[I3(kw, jj, ic, ny, nx)])
                            + fnpk * (rho3d[I3(kw - 1, jj, im, ny, nx)] + rho3d[I3(kw - 1, jj, ic, ny, nx)]));
        real kavg   = 0.5f * (fnmk * (km[I3(kw, jj, im, ny, nx)] + km[I3(kw, jj, ic, ny, nx)])
                            + fnpk * (km[I3(kw - 1, jj, im, ny, nx)] + km[I3(kw - 1, jj, ic, ny, nx)]));
        int id = bx ? (i <= 0 ? (nx > 1 ? 1 : 0) : (i >= nx ? nx - 1 : i)) : i;
        int jd = by ? (j <= 0 ? (ny > 1 ? 1 : 0) : (j >= ny ? ny - 1 : j)) : j;
        int jdj = ap_iy(jd, ny, by), iu = ap_iu(id, nx, bx);
        real msf = msfu[(SmagIndex)jdj * (nx + 1) + iu];
        real rz = 0.5f * (ap_rdz(phi_w, kw, jd, id, nz, ny, nx, bx, by)
                        + ap_rdz(phi_w, kw, jd, id - 1, nz, ny, nx, bx, by));
        real w_c1 = what(kw, jd, id), w_c0 = what(kw, jd, id - 1);
        real w_u1 = what(kw + 1, jd, id), w_u0 = what(kw + 1, jd, id - 1);
        real w_d1 = what(kw - 1, jd, id), w_d0 = what(kw - 1, jd, id - 1);
        real slope = 0.25f * ((w_u1 + w_u0) - (w_d1 + w_d0)) * ap_zx(phi_w, rdxG, kw, jd, id, ny, nx, bx, by) * rz;
        real dwdx = msf * msf * (rdx * (w_c1 - w_c0) - slope);
        real dudz = (u[I3S(kw, jdj, iu, ny, nx + 1)] - u[I3S(kw - 1, jdj, iu, ny, nx + 1)]) * rz;
        tx[I3S(kw, j, i, ny, nx + 1)] = -rhoavg * kavg * (dwdx + dudz);
    }
    if (i < nx && j <= ny) {
        int jc = ap_iy(j, ny, by), jm = ap_iy(j - 1, ny, by), ii = ap_ix(i, nx, bx);
        real rhoavg = 0.5f * (fnmk * (rho3d[I3(kw, jm, ii, ny, nx)] + rho3d[I3(kw, jc, ii, ny, nx)])
                            + fnpk * (rho3d[I3(kw - 1, jm, ii, ny, nx)] + rho3d[I3(kw - 1, jc, ii, ny, nx)]));
        real kavg   = 0.5f * (fnmk * (km[I3(kw, jm, ii, ny, nx)] + km[I3(kw, jc, ii, ny, nx)])
                            + fnpk * (km[I3(kw - 1, jm, ii, ny, nx)] + km[I3(kw - 1, jc, ii, ny, nx)]));
        int id = bx ? (i <= 0 ? (nx > 1 ? 1 : 0) : (i >= nx ? nx - 1 : i)) : i;
        int jd = by ? (j <= 0 ? (ny > 1 ? 1 : 0) : (j >= ny ? ny - 1 : j)) : j;
        int jv = ap_jv(jd, ny, by), idi = ap_ix(id, nx, bx);
        real msf = msfv[(SmagIndex)jv * nx + idi];
        real rz = 0.5f * (ap_rdz(phi_w, kw, jd, id, nz, ny, nx, bx, by)
                        + ap_rdz(phi_w, kw, jd - 1, id, nz, ny, nx, bx, by));
        real w_c1 = what(kw, jd, id), w_c0 = what(kw, jd - 1, id);
        real w_u1 = what(kw + 1, jd, id), w_u0 = what(kw + 1, jd - 1, id);
        real w_d1 = what(kw - 1, jd, id), w_d0 = what(kw - 1, jd - 1, id);
        real slope = 0.25f * ((w_u1 + w_u0) - (w_d1 + w_d0)) * ap_zy(phi_w, rdyG, kw, jd, id, ny, nx, bx, by) * rz;
        real dwdy = msf * msf * (rdy * (w_c1 - w_c0) - slope);
        real dvdz = (v[I3S(kw, jv, idi, ny + 1, nx)] - v[I3S(kw - 1, jv, idi, ny + 1, nx)]) * rz;
        ty[I3S(kw, j, i, ny + 1, nx)] = -rhoavg * kavg * (dwdy + dvdz);
    }
}

extern "C" __global__
void arwen_plus_smag_hd_w_v4(
    const real* __restrict__ phi_w, const real* __restrict__ msft, const real* __restrict__ dn,
    const real* __restrict__ tx, const real* __restrict__ ty,
    real* __restrict__ tend,
    real rdx, real rdy, int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int kw = blockIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1) return;
    SmagIndex out_idx = I3(kw, j, i, ny, nx);
    if (kw == 0 || kw == nz
        || (bx && (i == 0 || i == nx - 1))
        || (by && (j == 0 || j == ny - 1))) {
        tend[out_idx] = 0.0f;
        return;
    }
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG, rdyG = rdy * invG;
    real map = msft[(SmagIndex)j * nx + i];
    real zx_w = 0.5f * (ap_zx(phi_w, rdxG, kw, j, i, ny, nx, bx, by)
                      + ap_zx(phi_w, rdxG, kw, j, i + 1, ny, nx, bx, by));
    real zy_w = 0.5f * (ap_zy(phi_w, rdyG, kw, j, i, ny, nx, bx, by)
                      + ap_zy(phi_w, rdyG, kw, j + 1, i, ny, nx, bx, by));
    real rz = ap_rdz(phi_w, kw, j, i, nz, ny, nx, bx, by);
    int iu0 = ap_iu(i, nx, bx), iu1 = ap_iu(i + 1, nx, bx);
    int jv0 = ap_jv(j, ny, by), jv1 = ap_jv(j + 1, ny, by);
    real tx_r = tx[I3S(kw, j, iu1, ny, nx + 1)], tx_l = tx[I3S(kw, j, iu0, ny, nx + 1)];
    real ty_t = ty[I3S(kw, jv1, i, ny + 1, nx)], ty_b = ty[I3S(kw, jv0, i, ny + 1, nx)];
    real divh = map * rdx * (tx_r - tx_l) + map * rdy * (ty_t - ty_b);
    real divz = 0.0f;
    if (zx_w != 0.0f || zy_w != 0.0f) {
        real tx_d = 0.0f;
        if (zx_w != 0.0f) {
            real hi = (kw + 1 < nz) ? (tx[I3S(kw + 1, j, iu0, ny, nx + 1)] + tx[I3S(kw + 1, j, iu1, ny, nx + 1)]) : 0.0f;
            real lo = (kw - 1 > 0)  ? (tx[I3S(kw - 1, j, iu0, ny, nx + 1)] + tx[I3S(kw - 1, j, iu1, ny, nx + 1)]) : 0.0f;
            tx_d = zx_w * 0.25f * (hi - lo);
        }
        real ty_d = 0.0f;
        if (zy_w != 0.0f) {
            real hi = (kw + 1 < nz) ? (ty[I3S(kw + 1, jv0, i, ny + 1, nx)] + ty[I3S(kw + 1, jv1, i, ny + 1, nx)]) : 0.0f;
            real lo = (kw - 1 > 0)  ? (ty[I3S(kw - 1, jv0, i, ny + 1, nx)] + ty[I3S(kw - 1, jv1, i, ny + 1, nx)]) : 0.0f;
            ty_d = zy_w * 0.25f * (hi - lo);
        }
        divz = map * rz * (tx_d + ty_d);
    }
    tend[out_idx] = __fdiv_rn(G, dn[kw] * rz) * (divh - divz);
}

// ---------------------------------------------------------------------------
// 3. Scalar Metric Prep (phi_w & rho3d)
// ---------------------------------------------------------------------------
extern "C" __global__
void arwen_plus_smag_scalar_prep_v4(
    const real* __restrict__ phi_w, const real* __restrict__ rho3d,
    const real* __restrict__ kh,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ dnw,
    real* __restrict__ cx, real* __restrict__ zfx,
    real* __restrict__ cy, real* __restrict__ zfy,
    real* __restrict__ czxm, real* __restrict__ czym, real* __restrict__ cquot,
    real rdx, real rdy, int nz, int ny, int nx, int bx, int by)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (k >= nz || i > nx || j > ny) return;
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG, rdyG = rdy * invG;

    if (i <= nx && j < ny) {
        int ic = ap_ix(i, nx, bx), im = ap_ix(i - 1, nx, bx), jj = ap_iy(j, ny, by);
        SmagIndex a_c = I3(k, jj, ic, ny, nx), a_m = I3(k, jj, im, ny, nx);
        real rhoavg = 0.5f * (rho3d[a_m] + rho3d[a_c]);
        real kavg   = 0.5f * (kh[a_m] + kh[a_c]);
        real tmpzx  = 0.5f * (ap_zx(phi_w, rdxG, k, j, i, ny, nx, bx, by)
                            + ap_zx(phi_w, rdxG, k + 1, j, i, ny, nx, bx, by));
        real dz_c = (phi_w[I3(k + 1, jj, ic, ny, nx)] - phi_w[a_c]) * invG;
        real dz_m = (phi_w[I3(k + 1, jj, im, ny, nx)] - phi_w[a_m]) * invG;
        real rdzu = 2.0f / (dz_c + dz_m);
        int iu = ap_iu(i, nx, bx);
        real map = msfu[(SmagIndex)jj * (nx + 1) + iu];
        SmagIndex idx_u = I3S(k, j, i, ny, nx + 1);
        cx[idx_u]  = __fmul_rn(__fmul_rn(-map, rhoavg), kavg);
        zfx[idx_u] = tmpzx * rdzu;
    }
    if (i < nx && j <= ny) {
        int jc = ap_iy(j, ny, by), jm = ap_iy(j - 1, ny, by), ii = ap_ix(i, nx, bx);
        SmagIndex a_c = I3(k, jc, ii, ny, nx), a_m = I3(k, jm, ii, ny, nx);
        real rhoavg = 0.5f * (rho3d[a_m] + rho3d[a_c]);
        real kavg   = 0.5f * (kh[a_m] + kh[a_c]);
        real tmpzy  = 0.5f * (ap_zy(phi_w, rdyG, k, j, i, ny, nx, bx, by)
                            + ap_zy(phi_w, rdyG, k + 1, j, i, ny, nx, bx, by));
        real dz_c = (phi_w[I3(k + 1, jc, ii, ny, nx)] - phi_w[a_c]) * invG;
        real dz_m = (phi_w[I3(k + 1, jm, ii, ny, nx)] - phi_w[a_m]) * invG;
        real rdzv = 2.0f / (dz_c + dz_m);
        int jv = ap_jv(j, ny, by);
        real map = msfv[(SmagIndex)jv * nx + ii];
        SmagIndex idx_v = I3S(k, j, i, ny + 1, nx);
        cy[idx_v]  = __fmul_rn(__fmul_rn(-map, rhoavg), kavg);
        zfy[idx_v] = tmpzy * rdzv;
    }
    if (i < nx && j < ny) {
        real map = msft[(SmagIndex)j * nx + i];
        real zx_m = 0.25f * (ap_zx(phi_w, rdxG, k, j, i, ny, nx, bx, by)
                           + ap_zx(phi_w, rdxG, k, j, i + 1, ny, nx, bx, by)
                           + ap_zx(phi_w, rdxG, k + 1, j, i, ny, nx, bx, by)
                           + ap_zx(phi_w, rdxG, k + 1, j, i + 1, ny, nx, bx, by));
        real zy_m = 0.25f * (ap_zy(phi_w, rdyG, k, j, i, ny, nx, bx, by)
                           + ap_zy(phi_w, rdyG, k, j + 1, i, ny, nx, bx, by)
                           + ap_zy(phi_w, rdyG, k + 1, j, i, ny, nx, bx, by)
                           + ap_zy(phi_w, rdyG, k + 1, j + 1, i, ny, nx, bx, by));
        real rz = ap_rdzw(phi_w, k, j, i, ny, nx, bx, by);
        SmagIndex idx_m = I3(k, j, i, ny, nx);
        czxm[idx_m]  = map * zx_m * rz;
        czym[idx_m]  = map * zy_m * rz;
        cquot[idx_m] = __fdiv_rn(G, dnw[k] * rz);
    }
}

// ---------------------------------------------------------------------------
// 4. Fused Scalar Smagorinsky + the monotonic sixth-order filter in the same pass
//    Grid = (n_sub, nx_blk, ny_blk): all scalars for the SAME (bx, by) tile
//    run together, so the shared metric rows stay in cache
//    Uses sh_f[2][14][38] (4.26 KB) + sh_fx[3][8][33] + sh_fy[3][9][32] = 10.6 KB SMEM.
//    When do_d6[sid] != 0 (all non-exempt moist scalars), computes exact WRF diff6
//    right from sh_f[f_cur] and writes (smag + d6_x) + d6_y once to t_arr
// ---------------------------------------------------------------------------
struct ApScalarDescV4 {
    unsigned long long f_ptr[32];
    unsigned long long t_ptr[32];
    int full_th[32];
    real d6_coef[32];
    int d6_dt_idx[32];   // -2 = skip diff6, -1 = use d6_coef[sid], >=0 = dt_buf[idx]
    int count;
};

__device__ __forceinline__
real ap_scalar_val_v4(const real* __restrict__ f_arr, const real* __restrict__ thb,
                      int is_fth, int thb3d, int k, int j, int i,
                      int ny, int nx, int bx, int by)
{
    int jj = ap_iy3(j, ny, by), ii = ap_ix3(i, nx, bx);
    SmagIndex idx = I3(k, jj, ii, ny, nx);
    real v = f_arr[idx];
    if (is_fth) v += thb3d ? thb[idx] : thb[k];
    return v;
}

extern "C" __global__ __launch_bounds__(256, 3)
void arwen_plus_smag_s_fused_all_v4(
    ApScalarDescV4 desc,
    const real* __restrict__ msft,
    const real* __restrict__ msfu,  const real* __restrict__ msfv,
    const real* __restrict__ fnm,   const real* __restrict__ fnp,
    const real* __restrict__ dn,    const real* __restrict__ dnw,
    const real* __restrict__ thb,
    const real* __restrict__ cx,    const real* __restrict__ zfx,
    const real* __restrict__ cy,    const real* __restrict__ zfy,
    const real* __restrict__ czxm,  const real* __restrict__ czym,
    const real* __restrict__ cquot,
    // Diff6 auxiliary inputs (only read when d6_dt_idx[sid] != -2)
    const real* __restrict__ mut,
    const real* __restrict__ c1h,   const real* __restrict__ c2h,
    const real* __restrict__ phb,
    const real* __restrict__ dt_buf,
    int d6_mono, int d6_slopeopt,
    real d6_dzthr_x, real d6_dzthr_y,
    int d6_ilo, int d6_ihi, int d6_jlo, int d6_jhi,
    int d6_clamp_edge,
    real rdx, real rdy, real cf1, real cf2, real cf3,
    int thb3d, int nz, int ny, int nx,
    int bx, int by)
{
    // 10.6 KB shared memory
    // sh_f holds [-3..+3] halo for both Smagorinsky ([-1..+1]) and Diff6 ([-3..+3])
    __shared__ real sh_f[2][14][38];
    __shared__ real sh_fx[3][8][33];
    __shared__ real sh_fy[3][9][32];

    // Transposed grid: blockIdx.x = scalar_id (fastest), blockIdx.y = tile_x, blockIdx.z = tile_y
    int sid = blockIdx.x;
    if (sid >= desc.count) return;

    const real* f_arr = reinterpret_cast<const real*>(desc.f_ptr[sid]);
    real* t_arr       = reinterpret_cast<real*>(desc.t_ptr[sid]);
    int is_fth        = desc.full_th[sid];
    int dt_idx        = desc.d6_dt_idx[sid];
    bool do_d6        = (dt_idx != -2);

    int tx  = threadIdx.x; // 0..31
    int ty  = threadIdx.y; // 0..7
    int tid = ty * 32 + tx;
    int i0  = blockIdx.y * 32;
    int j0  = blockIdx.z * 8;
    int i   = i0 + tx;
    int j   = j0 + ty;

    bool in_cell = (i < nx && j < ny);
    bool strip_zero = in_cell && ((bx && (i == 0 || i == nx - 1))
                               || (by && (j == 0 || j == ny - 1)));
    bool in_d6 = do_d6 && in_cell && (i >= d6_ilo && i <= d6_ihi && j >= d6_jlo && j <= d6_jhi);

    bool do_fx0 = (i <= nx && j < ny);
    bool do_fxR = (tx == 31 && (i + 1) <= nx && j < ny);
    bool do_fy0 = (i < nx && j <= ny);
    bool do_fyT = (ty == 7 && i < nx && (j + 1) <= ny);

    real map = in_cell ? msft[(SmagIndex)j * nx + i] : 0.0f;
    real m_rdx = map * rdx;
    real m_rdy = map * rdy;

    // Preload 2D diff6 mass/msf factors once per thread before the k-loop
    real d6_coef_map = 0.0f;
    real d6_mut_c = 0.0f, d6_mut_xm = 0.0f, d6_mut_xp = 0.0f, d6_mut_ym = 0.0f, d6_mut_yp = 0.0f;
    real d6_msfu0 = 1.0f, d6_msfu1 = 1.0f, d6_msfv0 = 1.0f, d6_msfv1 = 1.0f;
    int d6_im1 = 0, d6_ip1 = 0, d6_jm1 = 0, d6_jp1 = 0;
    if (in_d6) {
        real coef_val = (dt_idx >= 0) ? dt_buf[dt_idx] : desc.d6_coef[sid];
        d6_coef_map = __fmul_rn(coef_val, map);
        d6_im1 = ap_ix(i - 1, nx, d6_clamp_edge);
        d6_ip1 = ap_ix(i + 1, nx, d6_clamp_edge);
        d6_jm1 = ap_iy(j - 1, ny, d6_clamp_edge);
        d6_jp1 = ap_iy(j + 1, ny, d6_clamp_edge);
        d6_mut_c  = mut[(SmagIndex)j * nx + i];
        d6_mut_xm = mut[(SmagIndex)j * nx + d6_im1];
        d6_mut_xp = mut[(SmagIndex)j * nx + d6_ip1];
        d6_mut_ym = mut[(SmagIndex)d6_jm1 * nx + i];
        d6_mut_yp = mut[(SmagIndex)d6_jp1 * nx + i];
        if (d6_slopeopt >= 1) {
            int ixu0 = d6_clamp_edge ? (i < 0 ? 0 : (i > nx ? nx : i)) : ap_wrap1(i, nx);
            int ixu1 = d6_clamp_edge ? ((i + 1) > nx ? nx : (i + 1))   : ap_wrap1(i + 1, nx);
            int iyv0 = d6_clamp_edge ? (j < 0 ? 0 : (j > ny ? ny : j)) : ap_wrap1(j, ny);
            int iyv1 = d6_clamp_edge ? ((j + 1) > ny ? ny : (j + 1))   : ap_wrap1(j + 1, ny);
            d6_msfu0 = msfu[(SmagIndex)j * (nx + 1) + ixu0];
            d6_msfu1 = msfu[(SmagIndex)j * (nx + 1) + ixu1];
            d6_msfv0 = msfv[(SmagIndex)iyv0 * nx + i];
            d6_msfv1 = msfv[(SmagIndex)iyv1 * nx + i];
        }
    }

    // Tile halo loading for sh_f:
    //   When do_d6: 14 x 38 = 532 elements (2.08 loads/thread -> up to 3 iterations: tid, tid+256, tid+512)
    //   When !do_d6: 10 x 34 = 340 elements centered at [+2..+11, +2..+35]
    int n_tile = do_d6 ? 532 : 340;
    int tw = do_d6 ? 38 : 34;
    int off_s = do_d6 ? 0 : 2;
    int halo_r = do_d6 ? 3 : 1;

    auto load_sh_f = [&](int slot, int kk) {
        for (int p = tid; p < n_tile; p += 256) {
            int sy = p / tw;
            int sx = p - sy * tw;
            int jg = j0 + sy - halo_r;
            int ig = i0 + sx - halo_r;
            sh_f[slot][sy + off_s][sx + off_s] = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, kk, jg, ig, ny, nx, bx, by);
        }
    };

    // Preload k = 0 into sh_f[0]
    load_sh_f(0, 0);

    // Bottom boundary w-face values at kw = 0 (uses k=0,1,2 once)
    auto fw_x0 = [&](int jj, int ii) -> real {
        real s0 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 0, jj, ii - 1, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 0, jj, ii,     ny, nx, bx, by);
        real s1 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 1, jj, ii - 1, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 1, jj, ii,     ny, nx, bx, by);
        real s2 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 2, jj, ii - 1, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 2, jj, ii,     ny, nx, bx, by);
        return 0.5f * __fmaf_rn(cf3, s2, __fmaf_rn(cf1, s0, __fmul_rn(cf2, s1)));
    };
    auto fw_y0 = [&](int jj, int ii) -> real {
        real s0 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 0, jj - 1, ii, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 0, jj,     ii, ny, nx, bx, by);
        real s1 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 1, jj - 1, ii, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 1, jj,     ii, ny, nx, bx, by);
        real s2 = ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 2, jj - 1, ii, ny, nx, bx, by)
                + ap_scalar_val_v4(f_arr, thb, is_fth, thb3d, 2, jj,     ii, ny, nx, bx, by);
        return 0.5f * __fmaf_rn(cf3, s2, __fmaf_rn(cf1, s0, __fmul_rn(cf2, s1)));
    };

    real fwx0_lo = do_fx0 ? fw_x0(j, i)     : 0.0f;
    real fwxR_lo = do_fxR ? fw_x0(j, i + 1) : 0.0f;
    real fwy0_lo = do_fy0 ? fw_y0(j, i)     : 0.0f;
    real fwyT_lo = do_fyT ? fw_y0(j + 1, i) : 0.0f;

    real top_num = 0.5f * dnw[nz - 1];
    real top_den = dn[nz - 1];
    real d6_prev_x = 0.0f, d6_prev_y = 0.0f;

    // Cell center in sh_f is always [ty + 3][tx + 3]
    const int cy_s = ty + 3;
    const int cx_s = tx + 3;

    for (int k = 0; k < nz; ++k) {
        int cur = k % 3;
        int f_cur = k & 1;
        int f_oth = f_cur ^ 1;

        if (k + 1 < nz) {
            load_sh_f(f_oth, k + 1);
        }
        __syncthreads();

        // 0. Compute diff6 for level k directly from sh_f[f_cur] (no extra scalar global loads)
        real d6_cur_x = 0.0f, d6_cur_y = 0.0f;
        if (in_d6) {
            real c1k = c1h[k], c2k = c2h[k];
            real cm_c  = __fmul_rn(c1k, d6_mut_c)  + c2k;
            real cm_xm = __fmul_rn(c1k, d6_mut_xm) + c2k;
            real cm_xp = __fmul_rn(c1k, d6_mut_xp) + c2k;
            real cm_ym = __fmul_rn(c1k, d6_mut_ym) + c2k;
            real cm_yp = __fmul_rn(c1k, d6_mut_yp) + c2k;
            real wx0 = 0.5f * (cm_xm + cm_c);
            real wx1 = 0.5f * (cm_c  + cm_xp);
            real wy0 = 0.5f * (cm_ym + cm_c);
            real wy1 = 0.5f * (cm_c  + cm_yp);
            if (d6_slopeopt >= 1) {
                SmagIndex kbase = (SmagIndex)k * (SmagIndex)ny * (SmagIndex)nx;
                real ph_c = phb[kbase + (SmagIndex)j * nx + i];
                real dzx0 = fabsf(ph_c - phb[kbase + (SmagIndex)j * nx + d6_im1]) * d6_msfu0;
                real dzx1 = fabsf(phb[kbase + (SmagIndex)j * nx + d6_ip1] - ph_c) * d6_msfu1;
                real dzy0 = fabsf(ph_c - phb[kbase + (SmagIndex)d6_jm1 * nx + i]) * d6_msfv0;
                real dzy1 = fabsf(phb[kbase + (SmagIndex)d6_jp1 * nx + i] - ph_c) * d6_msfv1;
                wx0 = __fmul_rn(fmaxf(1.0f - __fdiv_rn(dzx0, d6_dzthr_x), 0.0f), wx0);
                wx1 = __fmul_rn(fmaxf(1.0f - __fdiv_rn(dzx1, d6_dzthr_x), 0.0f), wx1);
                wy0 = __fmul_rn(fmaxf(1.0f - __fdiv_rn(dzy0, d6_dzthr_y), 0.0f), wy0);
                wy1 = __fmul_rn(fmaxf(1.0f - __fdiv_rn(dzy1, d6_dzthr_y), 0.0f), wy1);
            }
            real fm3 = sh_f[f_cur][cy_s][cx_s - 3], fm2 = sh_f[f_cur][cy_s][cx_s - 2];
            real fm1 = sh_f[f_cur][cy_s][cx_s - 1], f0v = sh_f[f_cur][cy_s][cx_s];
            real fp1 = sh_f[f_cur][cy_s][cx_s + 1], fp2 = sh_f[f_cur][cy_s][cx_s + 2];
            real fp3 = sh_f[f_cur][cy_s][cx_s + 3];
            real dfx0 = __fmul_rn(10.0f, (f0v - fm1)) - __fmul_rn(5.0f, (fp1 - fm2)) + (fp2 - fm3);
            real dfx1 = __fmul_rn(10.0f, (fp1 - f0v)) - __fmul_rn(5.0f, (fp2 - fm1)) + (fp3 - fm2);
            if (d6_mono == 2) {
                if (dfx0 * (f0v - fm1) <= 0.0f) dfx0 = 0.0f;
                if (dfx1 * (fp1 - f0v) <= 0.0f) dfx1 = 0.0f;
            }
            d6_cur_x = __fmul_rn(d6_coef_map, (__fmul_rn(wx1, dfx1) - __fmul_rn(wx0, dfx0)));

            real ym3 = sh_f[f_cur][cy_s - 3][cx_s], ym2 = sh_f[f_cur][cy_s - 2][cx_s];
            real ym1 = sh_f[f_cur][cy_s - 1][cx_s];
            real yp1 = sh_f[f_cur][cy_s + 1][cx_s], yp2 = sh_f[f_cur][cy_s + 2][cx_s];
            real yp3 = sh_f[f_cur][cy_s + 3][cx_s];
            real dfy0 = __fmul_rn(10.0f, (f0v - ym1)) - __fmul_rn(5.0f, (yp1 - ym2)) + (yp2 - ym3);
            real dfy1 = __fmul_rn(10.0f, (yp1 - f0v)) - __fmul_rn(5.0f, (yp2 - ym1)) + (yp3 - ym2);
            if (d6_mono == 2) {
                if (dfy0 * (f0v - ym1) <= 0.0f) dfy0 = 0.0f;
                if (dfy1 * (yp1 - f0v) <= 0.0f) dfy1 = 0.0f;
            }
            d6_cur_y = __fmul_rn(d6_coef_map, (__fmul_rn(wy1, dfy1) - __fmul_rn(wy0, dfy0)));
        }

        // 1. Compute Smagorinsky fx(k) and fy(k) from sh_f into sh_fx[cur], sh_fy[cur]
        real w_hi_fnm = (k + 1 < nz) ? fnm[k + 1] : 0.0f;
        real w_hi_fnp = (k + 1 < nz) ? fnp[k + 1] : 0.0f;

        if (do_fx0) {
            SmagIndex idx_u = I3S(k, j, i, ny, nx + 1);
            real cv = cx[idx_u], zfv = zfx[idx_u];
            real fc_r = sh_f[f_cur][cy_s][cx_s];
            real fc_l = sh_f[f_cur][cy_s][cx_s - 1];
            real grad = rdx * (fc_r - fc_l);
            real fwx_hi;
            if (k + 1 < nz) {
                real fo_r = sh_f[f_oth][cy_s][cx_s];
                real fo_l = sh_f[f_oth][cy_s][cx_s - 1];
                fwx_hi = 0.5f * (w_hi_fnm * (fo_l + fo_r) + w_hi_fnp * (fc_l + fc_r));
            } else {
                real fp_r = sh_f[f_oth][cy_s][cx_s];
                real fp_l = sh_f[f_oth][cy_s][cx_s - 1];
                fwx_hi = 0.5f * (fc_r + __fdiv_rn((fc_r - fp_r) * top_num, top_den)
                               + fc_l + __fdiv_rn((fc_l - fp_l) * top_num, top_den));
            }
            if (zfv != 0.0f) grad -= zfv * (fwx_hi - fwx0_lo);
            fwx0_lo = fwx_hi;
            sh_fx[cur][ty][tx] = cv * grad;
        }
        if (do_fxR) {
            SmagIndex idx_u = I3S(k, j, i + 1, ny, nx + 1);
            real cv = cx[idx_u], zfv = zfx[idx_u];
            real fc_r = sh_f[f_cur][cy_s][35];
            real fc_l = sh_f[f_cur][cy_s][34];
            real grad = rdx * (fc_r - fc_l);
            real fwx_hi;
            if (k + 1 < nz) {
                real fo_r = sh_f[f_oth][cy_s][35];
                real fo_l = sh_f[f_oth][cy_s][34];
                fwx_hi = 0.5f * (w_hi_fnm * (fo_l + fo_r) + w_hi_fnp * (fc_l + fc_r));
            } else {
                real fp_r = sh_f[f_oth][cy_s][35];
                real fp_l = sh_f[f_oth][cy_s][34];
                fwx_hi = 0.5f * (fc_r + __fdiv_rn((fc_r - fp_r) * top_num, top_den)
                               + fc_l + __fdiv_rn((fc_l - fp_l) * top_num, top_den));
            }
            if (zfv != 0.0f) grad -= zfv * (fwx_hi - fwxR_lo);
            fwxR_lo = fwx_hi;
            sh_fx[cur][ty][32] = cv * grad;
        }
        if (do_fy0) {
            SmagIndex idx_v = I3S(k, j, i, ny + 1, nx);
            real cv = cy[idx_v], zfv = zfy[idx_v];
            real fc_t = sh_f[f_cur][cy_s][cx_s];
            real fc_b = sh_f[f_cur][cy_s - 1][cx_s];
            real grad = rdy * (fc_t - fc_b);
            real fwy_hi;
            if (k + 1 < nz) {
                real fo_t = sh_f[f_oth][cy_s][cx_s];
                real fo_b = sh_f[f_oth][cy_s - 1][cx_s];
                fwy_hi = 0.5f * (w_hi_fnm * (fo_b + fo_t) + w_hi_fnp * (fc_b + fc_t));
            } else {
                real fp_t = sh_f[f_oth][cy_s][cx_s];
                real fp_b = sh_f[f_oth][cy_s - 1][cx_s];
                fwy_hi = 0.5f * (fc_t + __fdiv_rn((fc_t - fp_t) * top_num, top_den)
                               + fc_b + __fdiv_rn((fc_b - fp_b) * top_num, top_den));
            }
            if (zfv != 0.0f) grad -= zfv * (fwy_hi - fwy0_lo);
            fwy0_lo = fwy_hi;
            sh_fy[cur][ty][tx] = cv * grad;
        }
        if (do_fyT) {
            SmagIndex idx_v = I3S(k, j + 1, i, ny + 1, nx);
            real cv = cy[idx_v], zfv = zfy[idx_v];
            real fc_t = sh_f[f_cur][11][cx_s];
            real fc_b = sh_f[f_cur][10][cx_s];
            real grad = rdy * (fc_t - fc_b);
            real fwy_hi;
            if (k + 1 < nz) {
                real fo_t = sh_f[f_oth][11][cx_s];
                real fo_b = sh_f[f_oth][10][cx_s];
                fwy_hi = 0.5f * (w_hi_fnm * (fo_b + fo_t) + w_hi_fnp * (fc_b + fc_t));
            } else {
                real fp_t = sh_f[f_oth][11][cx_s];
                real fp_b = sh_f[f_oth][10][cx_s];
                fwy_hi = 0.5f * (fc_t + __fdiv_rn((fc_t - fp_t) * top_num, top_den)
                               + fc_b + __fdiv_rn((fc_b - fp_b) * top_num, top_den));
            }
            if (zfv != 0.0f) grad -= zfv * (fwy_hi - fwyT_lo);
            fwyT_lo = fwy_hi;
            sh_fy[cur][8][tx] = cv * grad;
        }
        __syncthreads();

        // 2. Finalize level km = k - 1 (combining Smagorinsky + diff6 in one global write)
        if (k >= 1 && in_cell) {
            int km = k - 1;
            SmagIndex at = I3(km, j, i, ny, nx);
            real val = 0.0f;
            if (!strip_zero) {
                int s_cur = km % 3;
                int s_hi  = cur;
                int s_lo  = (km + 2) % 3;
                real zxm_rz = czxm[at];
                real zym_rz = czym[at];
                real quot   = cquot[at];

                real fxl = sh_fx[s_cur][ty][tx];
                real fxr = sh_fx[s_cur][ty][tx + 1];
                real fyl = sh_fy[s_cur][ty][tx];
                real fyr = sh_fy[s_cur][ty + 1][tx];
                real divh = m_rdx * (fxr - fxl) + m_rdy * (fyr - fyl);

                real first = 0.0f;
                if (zxm_rz != 0.0f) {
                    real sum_c = fxr + fxl;
                    real sum_u = sh_fx[s_hi][ty][tx + 1] + sh_fx[s_hi][ty][tx];
                    real mavg_hi = 0.5f * (fnm[k] * sum_u + fnp[k] * sum_c);
                    real mavg_lo = 0.0f;
                    if (km > 0) {
                        real sum_d = sh_fx[s_lo][ty][tx + 1] + sh_fx[s_lo][ty][tx];
                        mavg_lo = 0.5f * (fnm[km] * sum_c + fnp[km] * sum_d);
                    }
                    first = zxm_rz * (mavg_hi - mavg_lo);
                }
                real second = 0.0f;
                if (zym_rz != 0.0f) {
                    real sum_c = fyr + fyl;
                    real sum_u = sh_fy[s_hi][ty + 1][tx] + sh_fy[s_hi][ty][tx];
                    real mavg_hi = 0.5f * (fnm[k] * sum_u + fnp[k] * sum_c);
                    real mavg_lo = 0.0f;
                    if (km > 0) {
                        real sum_d = sh_fy[s_lo][ty + 1][tx] + sh_fy[s_lo][ty][tx];
                        mavg_lo = 0.5f * (fnm[km] * sum_c + fnp[km] * sum_d);
                    }
                    second = zym_rz * (mavg_hi - mavg_lo);
                }
                val = quot * ((divh - first) - second);
            }
            if (in_d6) {
                val = (val + d6_prev_x) + d6_prev_y;
            }
            t_arr[at] = val;
        }
        d6_prev_x = d6_cur_x;
        d6_prev_y = d6_cur_y;
    }

    // 3. Finalize top level km = nz - 1
    if (in_cell) {
        int km = nz - 1;
        SmagIndex at = I3(km, j, i, ny, nx);
        real val = 0.0f;
        if (!strip_zero) {
            int s_cur = km % 3;
            int s_lo  = (km + 2) % 3;
            real zxm_rz = czxm[at];
            real zym_rz = czym[at];
            real quot   = cquot[at];

            real fxl = sh_fx[s_cur][ty][tx];
            real fxr = sh_fx[s_cur][ty][tx + 1];
            real fyl = sh_fy[s_cur][ty][tx];
            real fyr = sh_fy[s_cur][ty + 1][tx];
            real divh = m_rdx * (fxr - fxl) + m_rdy * (fyr - fyl);

            real first = 0.0f;
            if (zxm_rz != 0.0f && km > 0) {
                real sum_c = fxr + fxl;
                real sum_d = sh_fx[s_lo][ty][tx + 1] + sh_fx[s_lo][ty][tx];
                real mavg_lo = 0.5f * (fnm[km] * sum_c + fnp[km] * sum_d);
                first = zxm_rz * (-mavg_lo);
            }
            real second = 0.0f;
            if (zym_rz != 0.0f && km > 0) {
                real sum_c = fyr + fyl;
                real sum_d = sh_fy[s_lo][ty + 1][tx] + sh_fy[s_lo][ty][tx];
                real mavg_lo = 0.5f * (fnm[km] * sum_c + fnp[km] * sum_d);
                second = zym_rz * (-mavg_lo);
            }
            val = quot * ((divh - first) - second);
        }
        if (in_d6) {
            val = (val + d6_prev_x) + d6_prev_y;
        }
        t_arr[at] = val;
    }
}

#endif // ARWEN_PLUS_SMAG_SECTION


#ifdef ARWEN_PLUS_DIFF6_SECTION

// ---------------------------------------------------------------------------
// 5. 4-scalar mass-point diff6 (for diff6-only or exempt)
//
// ---------------------------------------------------------------------------
__device__ __forceinline__ int ap_d6_idx(int m, int n, int clamp_edge)
{
    if (clamp_edge) {
        return m < 0 ? 0 : (m >= n ? n - 1 : m);
    }
    if (m < 0) m += n;
    else if (m >= n) m -= n;
    return m;
}

__device__ __forceinline__ int ap_d6_msfx(int m, int nx, int clamp_edge)
{
    if (clamp_edge) {
        return m < 0 ? 0 : (m > nx ? nx : m);
    }
    if (m < 0) m += nx;
    else if (m >= nx) m -= nx;
    return m;
}

__device__ __forceinline__ int ap_d6_msfy(int m, int ny, int clamp_edge)
{
    if (clamp_edge) {
        return m < 0 ? 0 : (m > ny ? ny : m);
    }
    if (m < 0) m += ny;
    else if (m >= ny) m -= ny;
    return m;
}

__device__ __forceinline__
void ap_d6_apply_one(
    const real* __restrict__ f,
    real* __restrict__ tend,
    int k, int j, int i, int ny, int nx,
    int im3, int im2, int im1, int ip1, int ip2, int ip3,
    int jm3, int jm2, int jm1, int jp1, int jp2, int jp3,
    real coef_map, real wx0, real wx1, real wy0, real wy1, int mono)
{
    size_t row = ((size_t)k * ny + j) * nx;
    real fx_m3 = f[row + im3];
    real fx_m2 = f[row + im2];
    real fx_m1 = f[row + im1];
    real fx_0  = f[row + i];
    real fx_p1 = f[row + ip1];
    real fx_p2 = f[row + ip2];
    real fx_p3 = f[row + ip3];

    real dflux_x_p0 = __fmul_rn(10.0f, (fx_0 - fx_m1)) - __fmul_rn(5.0f, (fx_p1 - fx_m2)) + (fx_p2 - fx_m3);
    real dflux_x_p1 = __fmul_rn(10.0f, (fx_p1 - fx_0)) - __fmul_rn(5.0f, (fx_p2 - fx_m1)) + (fx_p3 - fx_m2);
    if (mono == 2) {
        if (dflux_x_p0 * (fx_0 - fx_m1) <= 0.0f) dflux_x_p0 = 0.0f;
        if (dflux_x_p1 * (fx_p1 - fx_0) <= 0.0f) dflux_x_p1 = 0.0f;
    }
    real tendency_x = __fmul_rn(coef_map, (__fmul_rn(wx1, dflux_x_p1) - __fmul_rn(wx0, dflux_x_p0)));

    size_t kbase = (size_t)k * ny * nx;
    real fy_m3 = f[kbase + (size_t)jm3 * nx + i];
    real fy_m2 = f[kbase + (size_t)jm2 * nx + i];
    real fy_m1 = f[kbase + (size_t)jm1 * nx + i];
    real fy_p1 = f[kbase + (size_t)jp1 * nx + i];
    real fy_p2 = f[kbase + (size_t)jp2 * nx + i];
    real fy_p3 = f[kbase + (size_t)jp3 * nx + i];

    real dflux_y_p0 = __fmul_rn(10.0f, (fx_0 - fy_m1)) - __fmul_rn(5.0f, (fy_p1 - fy_m2)) + (fy_p2 - fy_m3);
    real dflux_y_p1 = __fmul_rn(10.0f, (fy_p1 - fx_0)) - __fmul_rn(5.0f, (fy_p2 - fy_m1)) + (fy_p3 - fy_m2);
    if (mono == 2) {
        if (dflux_y_p0 * (fx_0 - fy_m1) <= 0.0f) dflux_y_p0 = 0.0f;
        if (dflux_y_p1 * (fy_p1 - fx_0) <= 0.0f) dflux_y_p1 = 0.0f;
    }
    real tendency_y = __fmul_rn(coef_map, (__fmul_rn(wy1, dflux_y_p1) - __fmul_rn(wy0, dflux_y_p0)));

    size_t idx = row + i;
    tend[idx] = (tend[idx] + tendency_x) + tendency_y;
}

extern "C" __global__
void arwen_plus_diff6_mass_batch4(
    const real* __restrict__ f0, real* __restrict__ t0,
    const real* __restrict__ f1, real* __restrict__ t1,
    const real* __restrict__ f2, real* __restrict__ t2,
    const real* __restrict__ f3, real* __restrict__ t3,
    const real* __restrict__ mut,
    const real* __restrict__ c1,
    const real* __restrict__ c2,
    const real* __restrict__ phb,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    const real* __restrict__ msft,
    real coef, const real* __restrict__ dt_buf, int dt_idx,
    int mono, int slopeopt,
    real dzthr_x, real dzthr_y,
    int nlev, int ny, int nx,
    int i_lo, int i_hi, int j_lo, int j_hi,
    int clamp_edge, int count)
{
    int i = blockIdx.x * 32 + threadIdx.x;
    int j = blockIdx.y * 8 + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nlev) return;
    if (i < i_lo || i > i_hi || j < j_lo || j > j_hi) return;
    if (dt_idx >= 0) coef = dt_buf[dt_idx];

    int im3 = ap_d6_idx(i - 3, nx, clamp_edge);
    int im2 = ap_d6_idx(i - 2, nx, clamp_edge);
    int im1 = ap_d6_idx(i - 1, nx, clamp_edge);
    int ip1 = ap_d6_idx(i + 1, nx, clamp_edge);
    int ip2 = ap_d6_idx(i + 2, nx, clamp_edge);
    int ip3 = ap_d6_idx(i + 3, nx, clamp_edge);

    int jm3 = ap_d6_idx(j - 3, ny, clamp_edge);
    int jm2 = ap_d6_idx(j - 2, ny, clamp_edge);
    int jm1 = ap_d6_idx(j - 1, ny, clamp_edge);
    int jp1 = ap_d6_idx(j + 1, ny, clamp_edge);
    int jp2 = ap_d6_idx(j + 2, ny, clamp_edge);
    int jp3 = ap_d6_idx(j + 3, ny, clamp_edge);

    real c1k = c1[k], c2k = c2[k];
    real cm_c  = __fmul_rn(c1k, mut[(size_t)j * nx + i]) + c2k;
    real cm_xm = __fmul_rn(c1k, mut[(size_t)j * nx + im1]) + c2k;
    real cm_xp = __fmul_rn(c1k, mut[(size_t)j * nx + ip1]) + c2k;
    real cm_ym = __fmul_rn(c1k, mut[(size_t)jm1 * nx + i]) + c2k;
    real cm_yp = __fmul_rn(c1k, mut[(size_t)jp1 * nx + i]) + c2k;

    real mu_x_p0 = 0.5f * (cm_xm + cm_c);
    real mu_x_p1 = 0.5f * (cm_c + cm_xp);
    real mu_y_p0 = 0.5f * (cm_ym + cm_c);
    real mu_y_p1 = 0.5f * (cm_c + cm_yp);

    real sdx_p0 = 1.0f, sdx_p1 = 1.0f, sdy_p0 = 1.0f, sdy_p1 = 1.0f;
    if (slopeopt >= 1) {
        size_t kbase = (size_t)k * ny * nx;
        real ph_c = phb[kbase + (size_t)j * nx + i];
        real dzx0 = fabsf(ph_c - phb[kbase + (size_t)j * nx + im1])
                  * msfu[(size_t)j * (nx + 1) + ap_d6_msfx(i, nx, clamp_edge)];
        real dzx1 = fabsf(phb[kbase + (size_t)j * nx + ip1] - ph_c)
                  * msfu[(size_t)j * (nx + 1) + ap_d6_msfx(i + 1, nx, clamp_edge)];
        sdx_p0 = fmaxf(1.0f - __fdiv_rn(dzx0, dzthr_x), 0.0f);
        sdx_p1 = fmaxf(1.0f - __fdiv_rn(dzx1, dzthr_x), 0.0f);

        real dzy0 = fabsf(ph_c - phb[kbase + (size_t)jm1 * nx + i])
                  * msfv[(size_t)ap_d6_msfy(j, ny, clamp_edge) * nx + i];
        real dzy1 = fabsf(phb[kbase + (size_t)jp1 * nx + i] - ph_c)
                  * msfv[(size_t)ap_d6_msfy(j + 1, ny, clamp_edge) * nx + i];
        sdy_p0 = fmaxf(1.0f - __fdiv_rn(dzy0, dzthr_y), 0.0f);
        sdy_p1 = fmaxf(1.0f - __fdiv_rn(dzy1, dzthr_y), 0.0f);
    }

    real coef_map = __fmul_rn(coef, msft[(size_t)j * nx + i]);
    real wx0 = __fmul_rn(sdx_p0, mu_x_p0);
    real wx1 = __fmul_rn(sdx_p1, mu_x_p1);
    real wy0 = __fmul_rn(sdy_p0, mu_y_p0);
    real wy1 = __fmul_rn(sdy_p1, mu_y_p1);

    ap_d6_apply_one(f0, t0, k, j, i, ny, nx,
                    im3, im2, im1, ip1, ip2, ip3, jm3, jm2, jm1, jp1, jp2, jp3,
                    coef_map, wx0, wx1, wy0, wy1, mono);
    if (count >= 2) {
        ap_d6_apply_one(f1, t1, k, j, i, ny, nx,
                        im3, im2, im1, ip1, ip2, ip3, jm3, jm2, jm1, jp1, jp2, jp3,
                        coef_map, wx0, wx1, wy0, wy1, mono);
    }
    if (count >= 3) {
        ap_d6_apply_one(f2, t2, k, j, i, ny, nx,
                        im3, im2, im1, ip1, ip2, ip3, jm3, jm2, jm1, jp1, jp2, jp3,
                        coef_map, wx0, wx1, wy0, wy1, mono);
    }
    if (count >= 4) {
        ap_d6_apply_one(f3, t3, k, j, i, ny, nx,
                        im3, im2, im1, ip1, ip2, ip3, jm3, jm2, jm1, jp1, jp2, jp3,
                        coef_map, wx0, wx1, wy0, wy1, mono);
    }
}

#endif // ARWEN_PLUS_DIFF6_SECTION
"""
