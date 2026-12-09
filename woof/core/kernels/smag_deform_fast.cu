// GPUWM_DYCORE_FAST_DEFORMATION=1 (experimental, opt-in; gpuwm/core/dycore_fast.py).
//
// wrf_smag_deform_fast: WRF's cal_deform_and_div deformation tensors D11, D22 and D12 for the
// Smagorinsky coefficient, one thread per mass cell on a 32 x 8 block.  The same stencils as
// kernels/smag2d.cu's wrf_smag_deform, but each slope's 1/g is folded into rdx/g and rdy/g once
// per thread, the vertical interpolation pairs are formed lazily, and the unit is compiled with
// the ordinary route's contracted multiply-adds and flushed subnormals: the tensors move at the
// 1e-6 relative level, so the forecast moves.  Appended to the smag2d unit (its macros, real,
// G, I3, I3S, IDX3 and SmagIndex) and never compiled alone.
extern "C" __global__
void wrf_smag_deform_fast(
    const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w,
    const real* __restrict__ php, const real* __restrict__ phb, const real* __restrict__ alt,
    const real* __restrict__ qv,
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ fnm, const real* __restrict__ fnp,
    const real* __restrict__ dn, const real* __restrict__ dnw,
    real rdx, real rdy, real dx, real dy,
    real cf1, real cf2, real cf3,
    int moist,
    real* __restrict__ d11, real* __restrict__ d22, real* __restrict__ d12,
    int nz, int ny, int nx, int phb3d,
    int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;

    const int nxf = nx + 1;
    const real invG = 1.0f / G;
    const real rdxG = rdx * invG;
    const real rdyG = rdy * invG;

    auto ix = [&](int ii) -> int { return boundary_x ? (ii < 0 ? 0 : (ii >= nx ? nx - 1 : ii)) : ((ii % nx) + nx) % nx; };
    auto iy = [&](int jj) -> int { return boundary_y ? (jj < 0 ? 0 : (jj >= ny ? ny - 1 : jj)) : ((jj % ny) + ny) % ny; };
    auto iu = [&](int ii) -> int { return boundary_x ? (ii < 0 ? 0 : (ii > nx ? nx : ii)) : ((ii % nx) + nx) % nx; };
    auto jv = [&](int jj) -> int { return boundary_y ? (jj < 0 ? 0 : (jj > ny ? ny : jj)) : ((jj % ny) + ny) % ny; };

    auto phi_at = [&](int kw, int jj, int ii) -> real {
        int rj = iy(jj), ri = ix(ii);
        SmagIndex h = I3(kw, rj, ri, ny, nx);
        return (phb3d ? phb[h] : phb[kw]) + php[h];
    };
    auto zx_at = [&](int kw, int jj, int iface) -> real {
        if (boundary_x && iface <= 0) return 0.0f;
        if (boundary_x && iface >= nx) iface = nx - 1;
        return rdxG * (phi_at(kw, jj, iface) - phi_at(kw, jj, iface - 1));
    };
    auto zy_at = [&](int kw, int jface, int ii) -> real {
        if (boundary_y && jface <= 0) return 0.0f;
        if (boundary_y && jface >= ny) jface = ny - 1;
        return rdyG * (phi_at(kw, jface, ii) - phi_at(kw, jface - 1, ii));
    };
    auto rdzw_at = [&](int jj, int ii) -> real {
        return G / (phi_at(k + 1, jj, ii) - phi_at(k, jj, ii));
    };
    auto uhat = [&](int kk, int jj, int iface) -> real {
        int rj = iy(jj), ri = iu(iface);
        return u[I3S(kk, rj, ri, ny, nxf)] / msfu[(SmagIndex)rj * nxf + ri];
    };
    auto vhat = [&](int kk, int jface, int ii) -> real {
        int rj = jv(jface), ri = ix(ii);
        return v[I3S(kk, rj, ri, ny + 1, nx)] / msfv[(SmagIndex)rj * nx + ri];
    };
    auto full_interp = [&](int kw, auto pair_fn) -> real {
        if (kw <= 0) {
            return 0.5f * __fmaf_rn(cf3, pair_fn(2), __fmaf_rn(cf1, pair_fn(0), __fmul_rn(cf2, pair_fn(1))));
        }
        if (kw >= nz) {
            real cft2 = __fdiv_rn(__fmul_rn(-0.5f, dnw[nz - 1]), dn[nz - 1]);
            return 0.5f * __fmaf_rn(cft2, pair_fn(nz - 2), __fmul_rn(__fsub_rn(1.0f, cft2), pair_fn(nz - 1)));
        }
        return 0.5f * __fmaf_rn(fnm[kw], pair_fn(kw), __fmul_rn(fnp[kw], pair_fn(kw - 1)));
    };

    real rdzw_c = rdzw_at(j, i);
    real mm = msft[(SmagIndex)j * nx + i];
    real two_mm2 = 2.0f * mm * mm;

    // d11
    real tmpzx11 = 0.25f * (zx_at(k, j, i) + zx_at(k, j, i + 1)
                          + zx_at(k + 1, j, i) + zx_at(k + 1, j, i + 1));
    auto ux_pair = [&](int kk) -> real { return uhat(kk, j, i) + uhat(kk, j, i + 1); };
    real slope11 = (full_interp(k + 1, ux_pair) - full_interp(k, ux_pair)) * tmpzx11 * rdzw_c;
    real out11 = two_mm2 * (rdx * (uhat(k, j, i + 1) - uhat(k, j, i)) - slope11);

    // d22
    real tmpzy22 = 0.25f * (zy_at(k, j, i) + zy_at(k, j + 1, i)
                          + zy_at(k + 1, j, i) + zy_at(k + 1, j + 1, i));
    auto vy_pair = [&](int kk) -> real { return vhat(kk, j, i) + vhat(kk, j + 1, i); };
    real slope22 = (full_interp(k + 1, vy_pair) - full_interp(k, vy_pair)) * tmpzy22 * rdzw_c;
    real out22 = two_mm2 * (rdy * (vhat(k, j + 1, i) - vhat(k, j, i)) - slope22);

    // d12
    int i12 = boundary_x ? (i <= 0 ? (nx > 1 ? 1 : 0) : (i >= nx ? nx - 1 : i)) : i;
    int j12 = boundary_y ? (j <= 0 ? (ny > 1 ? 1 : 0) : (j >= ny ? ny - 1 : j)) : j;
    int i12u = iu(i12), jm = iy(j12 - 1), jc = iy(j12);
    int i12v = ix(i12), im = ix(i12 - 1), j12v = jv(j12);
    real mm12 = 0.25f * (msfu[(SmagIndex)jm * nxf + i12u] + msfu[(SmagIndex)jc * nxf + i12u])
                      * (msfv[(SmagIndex)j12v * nx + im] + msfv[(SmagIndex)j12v * nx + i12v]);
    real rr = ((i12 == i && j12 == j) ? rdzw_c : rdzw_at(j12, i12))
            + rdzw_at(j12, i12 - 1) + rdzw_at(j12 - 1, i12 - 1) + rdzw_at(j12 - 1, i12);
    real tmpzy12 = 0.25f * (zy_at(k, j12, i12 - 1) + zy_at(k, j12, i12)
                          + zy_at(k + 1, j12, i12 - 1) + zy_at(k + 1, j12, i12));
    auto uc_pair = [&](int kk) -> real { return uhat(kk, j12 - 1, i12) + uhat(kk, j12, i12); };
    real uslope = (full_interp(k + 1, uc_pair) - full_interp(k, uc_pair)) * 0.25f * tmpzy12 * rr;
    real tmpzx12 = 0.25f * (zx_at(k, j12 - 1, i12) + zx_at(k, j12, i12)
                          + zx_at(k + 1, j12 - 1, i12) + zx_at(k + 1, j12, i12));
    auto vc_pair = [&](int kk) -> real { return vhat(kk, j12, i12 - 1) + vhat(kk, j12, i12); };
    real vslope = (full_interp(k + 1, vc_pair) - full_interp(k, vc_pair)) * 0.25f * tmpzx12 * rr;
    real out12 = mm12 * (rdy * (uhat(k, j12, i12) - uhat(k, j12 - 1, i12)) - uslope
                       + rdx * (vhat(k, j12, i12) - vhat(k, j12, i12 - 1)) - vslope);

    SmagIndex idx = IDX3(k, j, i);
    d11[idx] = out11;
    d22[idx] = out22;
    d12[idx] = out12;
}
