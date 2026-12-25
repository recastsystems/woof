// GPUWM_DYCORE_FAST_SLOW=1 (experimental, opt-in; gpuwm/core/dycore_fast.py).
//
// The large-step forcing of an RK stage and the stage's acoustic seed, as fused kernels on a 32 x 8 block:
//   slow_pgf_shfl_fast        WRF horizontal_pressure_gradient (kernels/dycore.cu slow_pgf): each cell's
//                             mass, geopotential, pressure and vertical-gradient terms formed once, shared
//                             with the x neighbour by warp shuffle and with the y neighbour through shared memory.
//   coriolis_buoy_shfl_fast   WRF pg_buoy_w (slow_buoyancy) and coriolis + curvature (coriolis_map.cu
//                             coriolis_curvature) in one pass, the cell terms shared the same way; with a moist
//                             state and the stage's cq the w loading reads cqw instead of the species.
//   slow_geopotential_3d_fast WRF rhs_ph (slow_geopotential) on a 3-D grid, one thread per w point.
//   small_step_zero_pp_3d_fast / small_step_init_3d_fast
//                             WRF small_step_prep (small_step_init_uv + small_step_init_column) on one 3-D grid;
//                             on the first RK stage, where the time-t copies are the stage state, every
//                             perturbation is written as zero without reading anything.
// The sums are added in another order than the ordinary kernels' (and rounded once where those round each
// operator), so the forcing moves at the rounding level and the forecast with it.  Appended to the dycore
// unit (its macros, real, G, GAMMA, RERADIUS, I3 and I3S) and never compiled alone.
static __device__ __forceinline__ int dsf_wrap(int a, int n) {
    if (a < 0) a += n;
    else if (a >= n) a -= n;
    return a;
}
// Shared-cell warp-shfl + smem slow_pgf (4x fewer DRAM loads per face!)
extern "C" __global__
void slow_pgf_shfl_fast(
    real* __restrict__ ru_t, real* __restrict__ rv_t,
    const real* __restrict__ p, const real* __restrict__ pb,
    const real* __restrict__ al, const real* __restrict__ alt,
    const real* __restrict__ php, const real* __restrict__ phb,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ rdnw,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    real cf1, real cf2, real cf3,
    int top_lid, real cfn, real cfn1,
    const real* __restrict__ cqu, const real* __restrict__ cqv, int use_cq,
    real rdx, real rdy, real half_rdx, real half_rdy,
    int boundary_x, int boundary_y, int base3d,
    int nz, int ny, int nx)
{
    // 8 cell scalars cached across Y in smem (9 rows x 32 cols x 8 floats = 9 KB)
    __shared__ real sc[8][9][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx;
    int j = blockIdx.y * 8 + ty;
    int k = blockIdx.z;
    int nyf = ny + 1, nxf = nx + 1;
    if (k >= nz) return;
    const size_t st = (size_t)ny * nx;
    const real c1k = c1h[k], c2k = c2h[k], rdnw_k = rdnw[k];

    auto load_cell = [&](int jj, int ii,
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
            dpn_dn = fnm[k] * pp_c + fnp[k] * pp_at(k - 1);
        }
        qterm = rdnw_k * (dpn_up - dpn_dn) - c1k * mup[c];
    };

    bool in_x = (i < nx), in_y = (j < ny);
    real mass_A=0, phs_A=0, phh_A=0, pp_A=0, qt_A=0, alt_A=0, al_A=0, pb_A=0;
    if (in_x && in_y) {
        load_cell(j, i, mass_A, phs_A, phh_A, pp_A, qt_A, alt_A, al_A, pb_A);
        sc[0][ty + 1][tx] = mass_A; sc[1][ty + 1][tx] = phs_A;
        sc[2][ty + 1][tx] = phh_A;  sc[3][ty + 1][tx] = pp_A;
        sc[4][ty + 1][tx] = qt_A;   sc[5][ty + 1][tx] = alt_A;
        sc[6][ty + 1][tx] = al_A;   sc[7][ty + 1][tx] = pb_A;
    }
    if (ty == 0 && in_x && j < ny) {
        int jb = (j == 0 ? ny - 1 : j - 1);
        real m0, s0, h0, p0, q0, at0, al0, pb0;
        load_cell(jb, i, m0, s0, h0, p0, q0, at0, al0, pb0);
        sc[0][0][tx] = m0; sc[1][0][tx] = s0; sc[2][0][tx] = h0;  sc[3][0][tx] = p0;
        sc[4][0][tx] = q0; sc[5][0][tx] = at0; sc[6][0][tx] = al0; sc[7][0][tx] = pb0;
    }
    __syncthreads();

    // Warp shuffle X neighbor (j, i-1) for interior i < nx!
    real mass_L = __shfl_up_sync(0xffffffffu, mass_A, 1);
    real phs_L  = __shfl_up_sync(0xffffffffu, phs_A,  1);
    real phh_L  = __shfl_up_sync(0xffffffffu, phh_A,  1);
    real pp_L   = __shfl_up_sync(0xffffffffu, pp_A,   1);
    real qt_L   = __shfl_up_sync(0xffffffffu, qt_A,   1);
    real alt_L  = __shfl_up_sync(0xffffffffu, alt_A,  1);
    real al_L   = __shfl_up_sync(0xffffffffu, al_A,   1);
    real pb_L   = __shfl_up_sync(0xffffffffu, pb_A,   1);

    if (in_x && in_y) {
        if (tx == 0 && (!boundary_x || i > 0)) {
            int ib = (i == 0 ? nx - 1 : i - 1);
            load_cell(j, ib, mass_L, phs_L, phh_L, pp_L, qt_L, alt_L, al_L, pb_L);
        }
        // U-face (k, j, i)
        if (!boundary_x || i > 0) {
            real term = 0.5f * half_rdx * (mass_A + mass_L)
                      * ((phs_A - phs_L) + (alt_A + alt_L) * (pp_A - pp_L) + (al_A + al_L) * (pb_A - pb_L))
                      + 0.5f * rdx * (phh_A - phh_L) * (qt_A + qt_L);
            size_t out = I3S(k, j, i, ny, nxf);
            if (use_cq) term = cqu[out] * term;
            ru_t[out] -= term;
            if (!boundary_x && i == 0) {
                size_t out_e = I3S(k, j, nx, ny, nxf);
                real term_e = term;
                if (use_cq) {
                    // cqu[nx] == cqu[0] in periodic!
                }
                ru_t[out_e] -= term_e;
            }
        }
        // V-face (k, j, i)
        if (!boundary_y || j > 0) {
            real mS = sc[0][ty][tx], sS = sc[1][ty][tx], hS = sc[2][ty][tx], pS = sc[3][ty][tx];
            real qS = sc[4][ty][tx], atS = sc[5][ty][tx], alS = sc[6][ty][tx], pbS = sc[7][ty][tx];
            real term = 0.5f * half_rdy * (mass_A + mS)
                      * ((phs_A - sS) + (alt_A + atS) * (pp_A - pS) + (al_A + alS) * (pb_A - pbS))
                      + 0.5f * rdy * (phh_A - hS) * (qt_A + qS);
            size_t out = I3S(k, j, i, nyf, nx);
            if (use_cq) term = cqv[out] * term;
            rv_t[out] -= term;
            if (!boundary_y && j == 0) {
                rv_t[I3S(k, ny, i, nyf, nx)] -= term;
            }
        }
    }
}

// Shared-cell warp-shfl + smem Fused Coriolis + Slow Buoyancy (0 moist loads, 4x fewer vxgm/rw loads!)
extern "C" __global__
void coriolis_buoy_shfl_fast(
    const real* __restrict__ ru, const real* __restrict__ rv,
    const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w,
    const real* __restrict__ p, const real* __restrict__ pb,
    const real* __restrict__ mup, const real* __restrict__ mub2d,
    const real* __restrict__ cqw,
    const real* __restrict__ qv, const real* __restrict__ qc, const real* __restrict__ qr,
    const real* __restrict__ qi, const real* __restrict__ qs, const real* __restrict__ qg,
    const real* __restrict__ qh,
    int buoy_mode,  // 0=dry, -1=fast cqw path, 1/2/3=explicit moist_mode (matches slow_buoyancy)
    const real* __restrict__ rdn, const real* __restrict__ rdnw,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ f, const real* __restrict__ e,
    const real* __restrict__ sina, const real* __restrict__ cosa,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ fzm, const real* __restrict__ fzp,
    real rdx, real rdy,
    real* __restrict__ ru_t, real* __restrict__ rv_t, real* __restrict__ rw_t,
    int do_coriolis, int has_msf, int base3d,
    int boundary_x, int boundary_y,
    int nz, int ny, int nx)
{
    __shared__ real sy[6][9][32];  // [vxgm, rw_s, ru_s, f, e_sa, unused]
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx;
    int j = blockIdx.y * 8 + ty;
    int k = blockIdx.z;  // 0..nz
    if (k > nz) return;

    const size_t st = (size_t)ny * nx;
    const int nxf = nx + 1, nyf = ny + 1;
    bool in_x = (i < nx), in_y = (j < ny);

    if (do_coriolis && k < nz) {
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
            fv = f[c]; ev = e[c]; sav = sina[c]; cav = cosa[c];
        };

        real vxA=0, rwA=0, ruA=0, rvA=0, fA=0, eA=0, saA=0, caA=0;
        if (in_x && in_y) {
            cell_cor(j, i, vxA, rwA, ruA, rvA, fA, eA, saA, caA);
            sy[0][ty + 1][tx] = vxA; sy[1][ty + 1][tx] = rwA; sy[2][ty + 1][tx] = ruA;
            sy[3][ty + 1][tx] = fA;  sy[4][ty + 1][tx] = eA;  sy[5][ty + 1][tx] = saA;
        }
        if (ty == 0 && in_x && j < ny) {
            int jm = (j == 0 ? ny - 1 : j - 1);
            real vx0, rw0, ru0, rv0, f0, e0, sa0, ca0;
            cell_cor(jm, i, vx0, rw0, ru0, rv0, f0, e0, sa0, ca0);
            sy[0][0][tx] = vx0; sy[1][0][tx] = rw0; sy[2][0][tx] = ru0;
            sy[3][0][tx] = f0;  sy[4][0][tx] = e0;  sy[5][0][tx] = sa0;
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
                real rv4 = 0.25f * (rvA + rvL);
                real rw4 = 0.25f * (rwA + rwL);
                size_t out = I3S(k, j, i, ny, nxf);
                real t = (0.5f * (fA + fL) + 0.5f * (vxA + vxL)) * rv4
                       - (0.5f * (eA + eL) * (0.5f * (caA + caL)) + u[out] * RERADIUS) * rw4;
                ru_t[out] += t;
                if (!boundary_x && i == 0) {
                    size_t oe = I3S(k, j, nx, ny, nxf);
                    ru_t[oe] += t;
                }
            }
            if (!boundary_y || j > 0) {
                real vxS = sy[0][ty][tx], rwS = sy[1][ty][tx], ruS = sy[2][ty][tx];
                real fS  = sy[3][ty][tx], eS  = sy[4][ty][tx], saS = sy[5][ty][tx];
                real ru4 = 0.25f * (ruA + ruS);
                real rw4 = 0.25f * (rwA + rwS);
                size_t out = I3S(k, j, i, nyf, nx);
                real t = -(0.5f * (fA + fS) + 0.5f * (vxA + vxS)) * ru4
                       + (0.5f * (eA + eS) * (0.5f * (saA + saS)) - v[out] * RERADIUS) * rw4;
                rv_t[out] += t;
                if (!boundary_y && j == 0) {
                    rv_t[I3S(k, ny, i, nyf, nx)] += t;
                }
            }
        }
    }

    // W tendency: buoyancy (k=1..nz) + coriolis/curvature (k=1..nz-1)
    if (in_x && in_y && k >= 1) {
        size_t c = (size_t)j * nx + i;
        size_t ix = (size_t)k * st + c;
        real rw_add = 0.0f;

        auto qtot_at = [&](size_t h) -> real {
            real q = qv[h] + qc[h] + qr[h];
            if (buoy_mode >= 2) q += qi[h] + qs[h] + qg[h];
            if (buoy_mode == 3) q += qh[h];
            return q;
        };
        real term;
        if (k == nz) {
            size_t top_ix = (size_t)(nz - 1) * st + c;
            real pp_top = p[top_ix] - pb[base3d ? top_ix : (size_t)(nz - 1)];
            if (buoy_mode != 0) {
                real cq1 = (buoy_mode < 0) ? cqw[top_ix]
                         : (1.0f / (1.0f + 0.5f * (qtot_at(top_ix) + qtot_at(top_ix - st))));
                real base_mass = c1f[nz] * mub2d[c] + c2f[nz];
                term = (cq1 * 2.0f * rdnw[nz - 1]) * (-pp_top) - c1f[nz] * mup[c] - (1.0f - cq1) * base_mass;
            } else {
                term = (2.0f * rdnw[nz - 1]) * (-pp_top) - c1f[nz] * mup[c];
            }
        } else {
            size_t im = ix - st;
            real dp = (p[ix] - pb[base3d ? ix : (size_t)k]) - (p[im] - pb[base3d ? im : (size_t)(k - 1)]);
            if (buoy_mode != 0) {
                real cq1 = (buoy_mode < 0) ? cqw[ix]
                         : (1.0f / (1.0f + 0.5f * (qtot_at(ix) + qtot_at(im))));
                real base_mass = c1f[k] * mub2d[c] + c2f[k];
                term = (cq1 * rdn[k]) * dp - c1f[k] * mup[c] - (1.0f - cq1) * base_mass;
            } else {
                term = rdn[k] * dp - c1f[k] * mup[c];
            }
        }
        real buoy = G * term;
        if (has_msf) buoy = buoy / msft[c];
        rw_add += buoy;

        if (do_coriolis && k < nz) {
            real fk = fzm[k], fkm = fzp[k];
            real ruf = 0.5f * (fk  * (ru[I3S(k, j, i, ny, nxf)]     + ru[I3S(k, j, i + 1, ny, nxf)])
                             + fkm * (ru[I3S(k - 1, j, i, ny, nxf)] + ru[I3S(k - 1, j, i + 1, ny, nxf)]));
            real uf  = 0.5f * (fk  * (u[I3S(k, j, i, ny, nxf)]      + u[I3S(k, j, i + 1, ny, nxf)])
                             + fkm * (u[I3S(k - 1, j, i, ny, nxf)]  + u[I3S(k - 1, j, i + 1, ny, nxf)]));
            real rvf = 0.5f * (fk  * (rv[I3S(k, j, i, nyf, nx)]     + rv[I3S(k, j + 1, i, nyf, nx)])
                             + fkm * (rv[I3S(k - 1, j, i, nyf, nx)] + rv[I3S(k - 1, j + 1, i, nyf, nx)]));
            real vf  = 0.5f * (fk  * (v[I3S(k, j, i, nyf, nx)]      + v[I3S(k, j + 1, i, nyf, nx)])
                             + fkm * (v[I3S(k - 1, j, i, nyf, nx)]  + v[I3S(k - 1, j + 1, i, nyf, nx)]));
            rw_add += e[c] * (cosa[c] * ruf - sina[c] * rvf) + RERADIUS * (ruf * uf + rvf * vf);
        }
        rw_t[ix] += rw_add;
    }
}

extern "C" __global__
void slow_geopotential_3d_fast(
    real* __restrict__ rph_t,
    const real* __restrict__ ww,
    const real* __restrict__ w,
    const real* __restrict__ u,
    const real* __restrict__ v,
    const real* __restrict__ php,
    const real* __restrict__ phb,
    const real* __restrict__ mup,
    const real* __restrict__ mub2d,
    const real* __restrict__ rdnw,
    const real* __restrict__ fnm,
    const real* __restrict__ fnp,
    const real* __restrict__ c1f,
    const real* __restrict__ c2f,
    real cfn, real cfn1,
    const real* __restrict__ msft,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    real quarter_rdx, real quarter_rdy,
    int has_msf, int boundary_x, int boundary_y,
    int specified, int order, int add_vertical, int overwrite,
    int base3d, int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z + 1;
    if (i >= nx || j >= ny || k > nz) return;

    size_t st = (size_t)ny * nx;
    size_t c = (size_t)j * nx + i;
    size_t ix = (size_t)k * st + c;
    int top = (k == nz);

    if (k == 1 && overwrite) {
        rph_t[c] = 0.0f;
    }

    real tendency = (overwrite || (top && add_vertical)) ? 0.0f : rph_t[ix];
    if (top) {
        quarter_rdx *= 2.0f;
        quarter_rdy *= 2.0f;
    }
    auto ph_tot = [&](int kk, int jj, int ii) -> real {
        size_t h = (size_t)kk * st + (size_t)jj * nx + ii;
        return php[h] + (base3d ? phb[h] : phb[kk]);
    };

    if (add_vertical) {
        if (!top) {
            real ph_km = ph_tot(k - 1, j, i);
            real ph_k  = ph_tot(k, j, i);
            real ph_kp = ph_tot(k + 1, j, i);
            real wd_lo = 0.5f * (ww[ix] + ww[ix - st]) * rdnw[k - 1] * (ph_k - ph_km);
            real wd_hi = 0.5f * (ww[ix + st] + ww[ix]) * rdnw[k]     * (ph_kp - ph_k);
            tendency -= (fnm[k] * wd_hi + fnp[k] * wd_lo);
        }
        real mass = c1f[k] * (mub2d[c] + mup[c]) + c2f[k];
        real gw = mass * G * w[ix];
        if (has_msf) gw = gw / msft[c];
        tendency += gw;
    }

    auto fcx = [&](int iface) -> real {
        int ia = (iface == nx ? 0 : iface), ib = (iface == 0 ? nx - 1 : iface - 1);
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        real muf = 0.5f * ((mub2d[ca] + mup[ca]) + (mub2d[cb] + mup[cb]));
        real mass = c1f[k] * muf + c2f[k];
        real uface;
        if (top) {
            uface = cfn * u[I3S(nz - 1, j, iface, ny, nx + 1)]
                  + cfn1 * u[I3S(nz - 2, j, iface, ny, nx + 1)];
        } else {
            uface = u[I3S(k, j, iface, ny, nx + 1)] + u[I3S(k - 1, j, iface, ny, nx + 1)];
        }
        real val = mass * uface;
        if (has_msf) val = val * msfu[(size_t)j * (nx + 1) + iface];   // the ordinary fcx_value multiplies
        return val;
    };
    auto fcy = [&](int jface) -> real {
        int ja = (jface == ny ? 0 : jface), jb = (jface == 0 ? ny - 1 : jface - 1);
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        real muf = 0.5f * ((mub2d[ca] + mup[ca]) + (mub2d[cb] + mup[cb]));
        real mass = c1f[k] * muf + c2f[k];
        real vface;
        if (top) {
            vface = cfn * v[I3S(nz - 1, jface, i, ny + 1, nx)]
                  + cfn1 * v[I3S(nz - 2, jface, i, ny + 1, nx)];
        } else {
            vface = v[I3S(k, jface, i, ny + 1, nx)] + v[I3S(k - 1, jface, i, ny + 1, nx)];
        }
        real val = mass * vface;
        if (has_msf) val = val * msfv[(size_t)jface * nx + i];   // the ordinary fcy_value multiplies
        return val;
    };

    real hx = 0.0f;
    if (!boundary_x || (i > 0 && i < nx - 1)) {
        if (order == 2 || (specified && (i == 1 || i == nx - 2))) {
            int im = (i == 0 ? nx - 1 : i - 1), ip = (i + 1 == nx ? 0 : i + 1);
            real pc = ph_tot(k, j, i);
            hx = quarter_rdx * (fcx(i + 1) * (ph_tot(k, j, ip) - pc) + fcx(i) * (pc - ph_tot(k, j, im)));
        } else if (specified && (i == 2 || i == nx - 3)) {
            // The fourth-order arm y has below.  WRF's rhs_ph asks for open_xs/open_xe alone here, so its third
            // column from a specified edge has no x advection; strict numerics keeps that (slow_geopotential).
            real csx = fcx(i) + fcx(i + 1);
            real d = (8.0f * (ph_tot(k, j, i + 1) - ph_tot(k, j, i - 1))
                    - (ph_tot(k, j, i + 2) - ph_tot(k, j, i - 2))) * 0.0833333358168602f;
            hx = (quarter_rdx * csx) * d;
        } else if (!specified || (i >= 3 && i < nx - 3)) {
            real csx = fcx(i) + fcx(i + 1);
            real d = (45.0f * (ph_tot(k, j, dsf_wrap(i + 1, nx)) - ph_tot(k, j, dsf_wrap(i - 1, nx)))
                     - 9.0f * (ph_tot(k, j, dsf_wrap(i + 2, nx)) - ph_tot(k, j, dsf_wrap(i - 2, nx)))
                     +        (ph_tot(k, j, dsf_wrap(i + 3, nx)) - ph_tot(k, j, dsf_wrap(i - 3, nx)))) * 0.01666666753590107f;
            hx = (quarter_rdx * csx) * d;
        }
    }

    real hy = 0.0f;
    if (!boundary_y || (j > 0 && j < ny - 1)) {
        if (order == 2 || (specified && (j == 1 || j == ny - 2))) {
            int jm = (j == 0 ? ny - 1 : j - 1), jp = (j + 1 == ny ? 0 : j + 1);
            real pc = ph_tot(k, j, i);
            hy = quarter_rdy * (fcy(j + 1) * (ph_tot(k, jp, i) - pc) + fcy(j) * (pc - ph_tot(k, jm, i)));
        } else if (specified && (j == 2 || j == ny - 3)) {
            real csy = fcy(j) + fcy(j + 1);
            real d = (8.0f * (ph_tot(k, j + 1, i) - ph_tot(k, j - 1, i))
                    - (ph_tot(k, j + 2, i) - ph_tot(k, j - 2, i))) * 0.0833333358168602f;
            hy = (quarter_rdy * csy) * d;
        } else if (!specified || (j >= 3 && j < ny - 3)) {
            real csy = fcy(j) + fcy(j + 1);
            real d = (45.0f * (ph_tot(k, dsf_wrap(j + 1, ny), i) - ph_tot(k, dsf_wrap(j - 1, ny), i))
                     - 9.0f * (ph_tot(k, dsf_wrap(j + 2, ny), i) - ph_tot(k, dsf_wrap(j - 2, ny), i))
                     +        (ph_tot(k, dsf_wrap(j + 3, ny), i) - ph_tot(k, dsf_wrap(j - 3, ny), i))) * 0.01666666753590107f;
            hy = (quarter_rdy * csy) * d;
        }
    }

    if (has_msf) {
        real inv_m = 1.0f / msft[c];
        hx *= inv_m;
        hy *= inv_m;
    }
    rph_t[ix] = tendency - (hx + hy);
}

// Fast Stage-0 zero-init of all 9 acoustic _pp arrays (0 DRAM reads!)
extern "C" __global__
void small_step_zero_pp_3d_fast(
    real* __restrict__ u_pp, real* __restrict__ v_pp,
    real* __restrict__ w_pp, real* __restrict__ th_pp, real* __restrict__ ph_pp,
    real* __restrict__ mu_pp, real* __restrict__ al_pp,
    real* __restrict__ p_pp, real* __restrict__ p_pp_old,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;
    if (k < nz && j < ny) u_pp[I3S(k, j, i, ny, nx + 1)] = 0.0f;
    if (k < nz && i < nx) v_pp[I3S(k, j, i, ny + 1, nx)] = 0.0f;
    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t f = (size_t)k * ny * nx + c;
        if (k == 0) mu_pp[c] = 0.0f;
        w_pp[f] = 0.0f;
        ph_pp[f] = 0.0f;
        if (k < nz) {
            th_pp[f] = 0.0f;
            al_pp[f] = 0.0f;
            p_pp[f] = 0.0f;
            p_pp_old[f] = 0.0f;
        }
    }
}

extern "C" __global__
void small_step_init_3d_fast(
    real* __restrict__ u_pp, real* __restrict__ v_pp,
    real* __restrict__ w_pp, real* __restrict__ th_pp, real* __restrict__ ph_pp,
    real* __restrict__ mu_pp, real* __restrict__ al_pp,
    real* __restrict__ p_pp, real* __restrict__ p_pp_old,
    const real* __restrict__ u0, const real* __restrict__ v0,
    const real* __restrict__ u,  const real* __restrict__ v,
    const real* __restrict__ w0, const real* __restrict__ w,
    const real* __restrict__ thp0, const real* __restrict__ thp,
    const real* __restrict__ php0, const real* __restrict__ php,
    const real* __restrict__ p, const real* __restrict__ alt,
    const real* __restrict__ mup0, const real* __restrict__ mup,
    const real* __restrict__ mub2d, const real* __restrict__ thb,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ rdnw,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    int has_msf, int base3d, int bx, int by,
    int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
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
            real mu_t = 0.5f * ((mub2d[ca] + mup0[ca]) + (mub2d[cb] + mup0[cb]));
            real mu_s = 0.5f * ((mub2d[ca] + mup[ca])  + (mub2d[cb] + mup[cb]));
            size_t uix = I3S(k, j, i, ny, nxf);
            real val = (c1k * mu_t + c2k) * u0[uix] - (c1k * mu_s + c2k) * u[uix];
            if (has_msf) val = val / msfu[(size_t)j * nxf + i];
            u_pp[uix] = val;
        }
        if (i < nx) {
            int ja = by ? min(j, ny - 1) : (j == ny ? 0 : j);
            int jb = by ? max(j - 1, 0)  : (j == 0 ? ny - 1 : j - 1);
            size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
            real mu_t = 0.5f * ((mub2d[ca] + mup0[ca]) + (mub2d[cb] + mup0[cb]));
            real mu_s = 0.5f * ((mub2d[ca] + mup[ca])  + (mub2d[cb] + mup[cb]));
            size_t vix = I3S(k, j, i, nyf, nx);
            real val = (c1k * mu_t + c2k) * v0[vix] - (c1k * mu_s + c2k) * v[vix];
            if (has_msf) val = val / msfv[(size_t)j * nx + i];
            v_pp[vix] = val;
        }
    }

    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t f = (size_t)k * st + c;
        real mut = mub2d[c] + mup0[c];
        real mus = mub2d[c] + mup[c];
        real mupp = mup0[c] - mup[c];
        if (k == 0) mu_pp[c] = mupp;

        real cft = c1f[k] * mut + c2f[k];
        real cfs = c1f[k] * mus + c2f[k];
        real wval = cft * w0[f] - cfs * w[f];
        if (has_msf) wval = wval / msft[c];
        w_pp[f] = wval;
        real ph_k = php0[f] - php[f];
        ph_pp[f] = ph_k;

        if (k < nz) {
            real ph_kp1 = php0[f + st] - php[f + st];
            real cht = c1h[k] * mut + c2h[k];
            real chs = c1h[k] * mus + c2h[k];
            size_t b = base3d ? f : (size_t)k;
            real thb_v = thb[b];
            real tht = thb_v + thp0[f];
            real ths = thb_v + thp[f];
            real thpp = cht * tht - chs * ths;
            th_pp[f] = thpp;

            real alt_v = alt[f];
            real c2a = (GAMMA * p[f]) / alt_v;
            real al_v = -(alt_v * (c1h[k] * mupp) + rdnw[k] * (ph_kp1 - ph_k)) / cht;
            al_pp[f] = al_v;

            real pnew = c2a * ((alt_v * (thpp - (c1h[k] * mupp) * ths)) / (cht * ths) - al_v);
            p_pp[f] = pnew;
            p_pp_old[f] = pnew;
        }
    }
}
