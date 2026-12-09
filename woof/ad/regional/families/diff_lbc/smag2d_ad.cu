// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's 6th-order filter, 2-D Smagorinsky and specified-boundary kernels (diff6.cu, diff6_seam.cu, smag2d.cu, lbc_state.cu, lbc_flow.cu).
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// Reverse-Mode Adjoint & Exact Dual<double> JVP CUDA Kernels
// for ALL 8 gpuwm smag2d.cu kernels:
//   1. wrf_smag_deform
//   2. wrf_smag2d_km
//   3. wrf_smag_km_bc
//   4. wrf_smag_hd_u
//   5. wrf_smag_hd_v
//   6. wrf_smag_hd_w
//   7. wrf_smag_flux_s
//   8. wrf_smag_hd_s
//
// ZERO floating-point atomicAdd: deterministic gather-transpose in FP64.
// Matches GPUWM_WRF_EXACT_C_DIFFUSION=1 (the live gpuwm compilation mode).

// NVRTC built-in math & size_t used directly (no standard C headers needed)

#define I3(k, j, i, ny, nx)   ((size_t)(k) * (ny) * (nx) + (size_t)(j) * (nx) + (i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (ny) * (nxs) + (size_t)(j) * (nxs) + (i))
#define PERIODIC(i, n)        ((((i) % (n)) + (n)) % (n))

typedef float real;
static constexpr double SMAG_G = 9.81;
static constexpr double INV_SMAG_G = 1.0 / 9.81;

// ============================================================================
// Dual<double> for exact Gate 2 JVP verification
// ============================================================================
struct D2 {
    double v, d;
    __device__ __forceinline__ D2() : v(0.0), d(0.0) {}
    __device__ __forceinline__ D2(double vv) : v(vv), d(0.0) {}
    __device__ __forceinline__ D2(double vv, double dd) : v(vv), d(dd) {}
    __device__ __forceinline__ D2 operator-() const { return D2(-v, -d); }
};
__device__ __forceinline__ D2 operator+(D2 a, D2 b) { return D2(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ D2 operator-(D2 a, D2 b) { return D2(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ D2 operator*(D2 a, D2 b) { return D2(a.v * b.v, a.d * b.v + a.v * b.d); }
__device__ __forceinline__ D2 operator/(D2 a, D2 b) {
    double inv = 1.0 / b.v;
    return D2(a.v * inv, (a.d * b.v - a.v * b.d) * inv * inv);
}
__device__ __forceinline__ D2 operator*(double s, D2 a) { return D2(s * a.v, s * a.d); }
__device__ __forceinline__ D2 operator*(D2 a, double s) { return D2(a.v * s, a.d * s); }
__device__ __forceinline__ D2 operator/(D2 a, double s) { return D2(a.v / s, a.d / s); }
__device__ __forceinline__ D2 operator/(double s, D2 b) {
    double inv = 1.0 / b.v;
    return D2(s * inv, -s * b.d * inv * inv);
}
__device__ __forceinline__ D2 d2_sqrt(D2 a) {
    double s = sqrt(a.v);
    return D2(s, (s > 0.0) ? (0.5 * a.d / s) : 0.0);
}
__device__ __forceinline__ D2 d2_fabs(D2 a) {
    return D2(fabs(a.v), (a.v > 0.0) ? a.d : ((a.v < 0.0) ? -a.d : 0.0));
}

// ============================================================================
// Shared Grid Struct & Primal Helpers (FP64)
// ============================================================================
struct SmagGrid {
    const real *u, *v, *w, *php, *phb, *alt, *qv;
    const real *msft, *msfu, *msfv;
    const real *fnm, *fnp, *dn, *dnw;
    double rdx, rdy, dx, dy, cf1, cf2, cf3;
    int nz, ny, nx, phb3d, boundary_x, boundary_y, moist;
};

#define SMAG_GRID_PARAMS \
    const real* __restrict__ u, const real* __restrict__ v, const real* __restrict__ w, \
    const real* __restrict__ php, const real* __restrict__ phb, const real* __restrict__ alt, \
    const real* __restrict__ qv, \
    const real* __restrict__ msft, const real* __restrict__ msfu, const real* __restrict__ msfv, \
    const real* __restrict__ fnm, const real* __restrict__ fnp, \
    const real* __restrict__ dn, const real* __restrict__ dnw, \
    real rdx, real rdy, real dx, real dy, real cf1, real cf2, real cf3, int moist

#define MAKE_SMAG_GRID \
    SmagGrid q = {u, v, w, php, phb, alt, qv, msft, msfu, msfv, fnm, fnp, dn, dnw, \
                  (double)rdx, (double)rdy, (double)dx, (double)dy, \
                  (double)cf1, (double)cf2, (double)cf3, \
                  nz, ny, nx, phb3d, boundary_x, boundary_y, moist}

__device__ __forceinline__ int sg_ix(const SmagGrid& q, int i) {
    if (!q.boundary_x) return PERIODIC(i, q.nx);
    return i < 0 ? 0 : (i >= q.nx ? q.nx - 1 : i);
}
__device__ __forceinline__ int sg_iy(const SmagGrid& q, int j) {
    if (!q.boundary_y) return PERIODIC(j, q.ny);
    return j < 0 ? 0 : (j >= q.ny ? q.ny - 1 : j);
}
__device__ __forceinline__ int sg_iu(const SmagGrid& q, int i) {
    if (!q.boundary_x) return PERIODIC(i, q.nx);
    return i < 0 ? 0 : (i > q.nx ? q.nx : i);
}
__device__ __forceinline__ int sg_jv(const SmagGrid& q, int j) {
    if (!q.boundary_y) return PERIODIC(j, q.ny);
    return j < 0 ? 0 : (j > q.ny ? q.ny : j);
}

__device__ __forceinline__ double sg_phi(const SmagGrid& q, int kw, int j, int i) {
    int ii = sg_ix(q, i), jj = sg_iy(q, j);
    kw = kw < 0 ? 0 : (kw > q.nz ? q.nz : kw);
    double base = q.phb3d ? (double)q.phb[I3(kw, jj, ii, q.ny, q.nx)] : (double)q.phb[kw];
    return base + (double)q.php[I3(kw, jj, ii, q.ny, q.nx)];
}
__device__ __forceinline__ double sg_rdzw(const SmagGrid& q, int k, int j, int i) {
    k = k < 0 ? 0 : (k >= q.nz ? q.nz - 1 : k);
    return SMAG_G / (sg_phi(q, k + 1, j, i) - sg_phi(q, k, j, i));
}
__device__ __forceinline__ double sg_rdz(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0) return 2.0 * SMAG_G / (sg_phi(q, 1, j, i) - sg_phi(q, 0, j, i));
    if (kw >= q.nz) return 0.0; // GPUWM_WRF_EXACT_C_DIFFUSION=1
    return 2.0 * SMAG_G / (sg_phi(q, kw + 1, j, i) - sg_phi(q, kw - 1, j, i));
}
__device__ __forceinline__ double sg_zx(const SmagGrid& q, int kw, int j, int iface) {
    if (q.boundary_x && iface <= 0) return 0.0;
    if (q.boundary_x && iface >= q.nx) iface = q.nx - 1;
    return q.rdx * (sg_phi(q, kw, j, iface) - sg_phi(q, kw, j, iface - 1)) * INV_SMAG_G;
}
__device__ __forceinline__ double sg_zy(const SmagGrid& q, int kw, int jface, int i) {
    if (q.boundary_y && jface <= 0) return 0.0;
    if (q.boundary_y && jface >= q.ny) jface = q.ny - 1;
    return q.rdy * (sg_phi(q, kw, jface, i) - sg_phi(q, kw, jface - 1, i)) * INV_SMAG_G;
}
__device__ __forceinline__ double sg_rho(const SmagGrid& q, int k, int j, int i) {
    int jj = sg_iy(q, j), ii = sg_ix(q, i);
    size_t h = I3(k, jj, ii, q.ny, q.nx);
    return q.moist ? ((1.0 + (double)q.qv[h]) / (double)q.alt[h]) : (1.0 / (double)q.alt[h]);
}
__device__ __forceinline__ double sg_uhat(const SmagGrid& q, int k, int j, int iface) {
    int jj = sg_iy(q, j), ii = sg_iu(q, iface);
    return (double)q.u[I3S(k, jj, ii, q.ny, q.nx + 1)] / (double)q.msfu[(size_t)jj * (q.nx + 1) + ii];
}
__device__ __forceinline__ double sg_vhat(const SmagGrid& q, int k, int jface, int i) {
    int jj = sg_jv(q, jface), ii = sg_ix(q, i);
    return (double)q.v[I3S(k, jj, ii, q.ny + 1, q.nx)] / (double)q.msfv[(size_t)jj * q.nx + ii];
}
__device__ __forceinline__ double sg_what(const SmagGrid& q, int kw, int j, int i) {
    int jj = sg_iy(q, j), ii = sg_ix(q, i);
    return (double)q.w[I3(kw, jj, ii, q.ny, q.nx)] / (double)q.msft[(size_t)jj * q.nx + ii];
}
__device__ __forceinline__ double sg_k(const SmagGrid& q, const real* xk, int k, int j, int i) {
    return (double)xk[I3(k, sg_iy(q, j), sg_ix(q, i), q.ny, q.nx)];
}
__device__ __forceinline__ double sg_d(const SmagGrid& q, const real* d, int k, int j, int i) {
    return (double)d[I3(k, sg_iy(q, j), sg_ix(q, i), q.ny, q.nx)];
}
__device__ __forceinline__ double sg_full_weights(const SmagGrid& q, int kw,
    double p0, double p1, double p2, double pl, double pp, double pc, double pb) {
    if (kw <= 0) return q.cf1 * p0 + q.cf2 * p1 + q.cf3 * p2;
    if (kw >= q.nz) {
        double cft2 = -0.5 * (double)q.dnw[q.nz - 1] / (double)q.dn[q.nz - 1];
        return (1.0 - cft2) * pl + cft2 * pp;
    }
    return (double)q.fnm[kw] * pc + (double)q.fnp[kw] * pb;
}
__device__ __forceinline__ double sg_fw_coeff(const SmagGrid& q, int kw, int k0) {
    if (kw <= 0) {
        if (k0 == 0) return q.cf1;
        if (k0 == 1) return q.cf2;
        if (k0 == 2) return q.cf3;
        return 0.0;
    }
    if (kw >= q.nz) {
        double cft2 = -0.5 * (double)q.dnw[q.nz - 1] / (double)q.dn[q.nz - 1];
        if (k0 == q.nz - 1) return 1.0 - cft2;
        if (k0 == q.nz - 2) return cft2;
        return 0.0;
    }
    if (k0 == kw) return (double)q.fnm[kw];
    if (k0 == kw - 1) return (double)q.fnp[kw];
    return 0.0;
}
__device__ __forceinline__ double sg_u_w_xcenter(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_uhat(q,0,j,i)+sg_uhat(q,0,j,i+1);
        double p1 = sg_uhat(q,1,j,i)+sg_uhat(q,1,j,i+1);
        double p2 = sg_uhat(q,2,j,i)+sg_uhat(q,2,j,i+1);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_uhat(q,q.nz-1,j,i)+sg_uhat(q,q.nz-1,j,i+1);
        double pp = sg_uhat(q,q.nz-2,j,i)+sg_uhat(q,q.nz-2,j,i+1);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_uhat(q,kw,j,i)+sg_uhat(q,kw,j,i+1);
    double pb = sg_uhat(q,kw-1,j,i)+sg_uhat(q,kw-1,j,i+1);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}
__device__ __forceinline__ double sg_v_w_ycenter(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_vhat(q,0,j,i)+sg_vhat(q,0,j+1,i);
        double p1 = sg_vhat(q,1,j,i)+sg_vhat(q,1,j+1,i);
        double p2 = sg_vhat(q,2,j,i)+sg_vhat(q,2,j+1,i);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_vhat(q,q.nz-1,j,i)+sg_vhat(q,q.nz-1,j+1,i);
        double pp = sg_vhat(q,q.nz-2,j,i)+sg_vhat(q,q.nz-2,j+1,i);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_vhat(q,kw,j,i)+sg_vhat(q,kw,j+1,i);
    double pb = sg_vhat(q,kw-1,j,i)+sg_vhat(q,kw-1,j+1,i);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}
__device__ __forceinline__ double sg_u_w_corner(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_uhat(q,0,j-1,i)+sg_uhat(q,0,j,i);
        double p1 = sg_uhat(q,1,j-1,i)+sg_uhat(q,1,j,i);
        double p2 = sg_uhat(q,2,j-1,i)+sg_uhat(q,2,j,i);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_uhat(q,q.nz-1,j-1,i)+sg_uhat(q,q.nz-1,j,i);
        double pp = sg_uhat(q,q.nz-2,j-1,i)+sg_uhat(q,q.nz-2,j,i);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_uhat(q,kw,j-1,i)+sg_uhat(q,kw,j,i);
    double pb = sg_uhat(q,kw-1,j-1,i)+sg_uhat(q,kw-1,j,i);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}
__device__ __forceinline__ double sg_v_w_corner(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_vhat(q,0,j,i-1)+sg_vhat(q,0,j,i);
        double p1 = sg_vhat(q,1,j,i-1)+sg_vhat(q,1,j,i);
        double p2 = sg_vhat(q,2,j,i-1)+sg_vhat(q,2,j,i);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_vhat(q,q.nz-1,j,i-1)+sg_vhat(q,q.nz-1,j,i);
        double pp = sg_vhat(q,q.nz-2,j,i-1)+sg_vhat(q,q.nz-2,j,i);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_vhat(q,kw,j,i-1)+sg_vhat(q,kw,j,i);
    double pb = sg_vhat(q,kw-1,j,i-1)+sg_vhat(q,kw-1,j,i);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}

__device__ __forceinline__ double sg_tau11(const SmagGrid& q, const real* km, const real* d11, int k, int j, int i) {
    return -sg_rho(q,k,j,i) * sg_k(q,km,k,j,i) * sg_d(q,d11,k,j,i);
}
__device__ __forceinline__ double sg_tau22(const SmagGrid& q, const real* km, const real* d22, int k, int j, int i) {
    return -sg_rho(q,k,j,i) * sg_k(q,km,k,j,i) * sg_d(q,d22,k,j,i);
}
__device__ __forceinline__ double sg_tau12(const SmagGrid& q, const real* km, const real* d12, int k, int j, int i) {
    double rhoavg = 0.25 * (sg_rho(q,k,j,i) + sg_rho(q,k,j,i-1) + sg_rho(q,k,j-1,i-1) + sg_rho(q,k,j-1,i));
    double kavg   = 0.25 * (sg_k(q,km,k,j,i) + sg_k(q,km,k,j,i-1) + sg_k(q,km,k,j-1,i-1) + sg_k(q,km,k,j-1,i));
    return -rhoavg * kavg * sg_d(q,d12,k,j,i);
}
__device__ __forceinline__ double sg_tau11_uavg(const SmagGrid& q, const real* km, const real* d11, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw] * (sg_tau11(q,km,d11,kw,j,i-1) + sg_tau11(q,km,d11,kw,j,i))
                + (double)q.fnp[kw] * (sg_tau11(q,km,d11,kw-1,j,i-1) + sg_tau11(q,km,d11,kw-1,j,i)));
}
__device__ __forceinline__ double sg_tau12_uavg(const SmagGrid& q, const real* km, const real* d12, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw] * (sg_tau12(q,km,d12,kw,j+1,i) + sg_tau12(q,km,d12,kw,j,i))
                + (double)q.fnp[kw] * (sg_tau12(q,km,d12,kw-1,j+1,i) + sg_tau12(q,km,d12,kw-1,j,i)));
}
__device__ __forceinline__ double sg_tau12_vavg(const SmagGrid& q, const real* km, const real* d12, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw] * (sg_tau12(q,km,d12,kw,j,i+1) + sg_tau12(q,km,d12,kw,j,i))
                + (double)q.fnp[kw] * (sg_tau12(q,km,d12,kw-1,j,i+1) + sg_tau12(q,km,d12,kw-1,j,i)));
}
__device__ __forceinline__ double sg_tau22_vavg(const SmagGrid& q, const real* km, const real* d22, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw] * (sg_tau22(q,km,d22,kw,j-1,i) + sg_tau22(q,km,d22,kw,j,i))
                + (double)q.fnp[kw] * (sg_tau22(q,km,d22,kw-1,j-1,i) + sg_tau22(q,km,d22,kw-1,j,i)));
}
__device__ __forceinline__ double sg_w_xavg(const SmagGrid& q, int k, int j, int i) {
    return 0.25 * (sg_what(q,k,j,i) + sg_what(q,k+1,j,i) + sg_what(q,k,j,i-1) + sg_what(q,k+1,j,i-1));
}
__device__ __forceinline__ double sg_w_yavg(const SmagGrid& q, int k, int j, int i) {
    return 0.25 * (sg_what(q,k,j,i) + sg_what(q,k+1,j,i) + sg_what(q,k,j-1,i) + sg_what(q,k+1,j-1,i));
}
__device__ __forceinline__ double sg_defor13(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    if (q.boundary_x) i = i <= 0 ? (q.nx > 1 ? 1 : 0) : (i >= q.nx ? q.nx - 1 : i);
    if (q.boundary_y) j = j <= 0 ? (q.ny > 1 ? 1 : 0) : (j >= q.ny ? q.ny - 1 : j);
    int jj = sg_iy(q, j), iu = sg_iu(q, i);
    double msf = (double)q.msfu[(size_t)jj * (q.nx + 1) + iu];
    double rz = 0.5 * (sg_rdz(q,kw,j,i) + sg_rdz(q,kw,j,i-1));
    double slope = (sg_w_xavg(q,kw,j,i) - sg_w_xavg(q,kw-1,j,i)) * sg_zx(q,kw,j,i) * rz;
    double dwdx = msf * msf * (q.rdx * (sg_what(q,kw,j,i) - sg_what(q,kw,j,i-1)) - slope);
    double dudz = ((double)q.u[I3S(kw,jj,iu,q.ny,q.nx+1)] - (double)q.u[I3S(kw-1,jj,iu,q.ny,q.nx+1)]) * rz;
    return dwdx + dudz;
}
__device__ __forceinline__ double sg_defor23(const SmagGrid& q, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    if (q.boundary_x) i = i <= 0 ? (q.nx > 1 ? 1 : 0) : (i >= q.nx ? q.nx - 1 : i);
    if (q.boundary_y) j = j <= 0 ? (q.ny > 1 ? 1 : 0) : (j >= q.ny ? q.ny - 1 : j);
    int jv = sg_jv(q, j), ii = sg_ix(q, i);
    double msf = (double)q.msfv[(size_t)jv * q.nx + ii];
    double rz = 0.5 * (sg_rdz(q,kw,j,i) + sg_rdz(q,kw,j-1,i));
    double slope = (sg_w_yavg(q,kw,j,i) - sg_w_yavg(q,kw-1,j,i)) * sg_zy(q,kw,j,i) * rz;
    double dwdy = msf * msf * (q.rdy * (sg_what(q,kw,j,i) - sg_what(q,kw,j-1,i)) - slope);
    double dvdz = ((double)q.v[I3S(kw,jv,ii,q.ny+1,q.nx)] - (double)q.v[I3S(kw-1,jv,ii,q.ny+1,q.nx)]) * rz;
    return dwdy + dvdz;
}
__device__ __forceinline__ double sg_tau13(const SmagGrid& q, const real* km, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    double rhoavg = 0.5 * ((double)q.fnm[kw]*(sg_rho(q,kw,j,i-1)+sg_rho(q,kw,j,i))
                         + (double)q.fnp[kw]*(sg_rho(q,kw-1,j,i-1)+sg_rho(q,kw-1,j,i)));
    double kavg   = 0.5 * ((double)q.fnm[kw]*(sg_k(q,km,kw,j,i-1)+sg_k(q,km,kw,j,i))
                         + (double)q.fnp[kw]*(sg_k(q,km,kw-1,j,i-1)+sg_k(q,km,kw-1,j,i)));
    return -rhoavg * kavg * sg_defor13(q, kw, j, i);
}
__device__ __forceinline__ double sg_tau23(const SmagGrid& q, const real* km, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    double rhoavg = 0.5 * ((double)q.fnm[kw]*(sg_rho(q,kw,j-1,i)+sg_rho(q,kw,j,i))
                         + (double)q.fnp[kw]*(sg_rho(q,kw-1,j-1,i)+sg_rho(q,kw-1,j,i)));
    double kavg   = 0.5 * ((double)q.fnm[kw]*(sg_k(q,km,kw,j-1,i)+sg_k(q,km,kw,j,i))
                         + (double)q.fnp[kw]*(sg_k(q,km,kw-1,j-1,i)+sg_k(q,km,kw-1,j,i)));
    return -rhoavg * kavg * sg_defor23(q, kw, j, i);
}
__device__ __forceinline__ double sg_tau13_mavg(const SmagGrid& q, const real* km, int k, int j, int i) {
    return 0.25 * (sg_tau13(q,km,k,j,i) + sg_tau13(q,km,k,j,i+1)
                 + sg_tau13(q,km,k+1,j,i) + sg_tau13(q,km,k+1,j,i+1));
}
__device__ __forceinline__ double sg_tau23_mavg(const SmagGrid& q, const real* km, int k, int j, int i) {
    return 0.25 * (sg_tau23(q,km,k,j,i) + sg_tau23(q,km,k,j+1,i)
                 + sg_tau23(q,km,k+1,j,i) + sg_tau23(q,km,k+1,j+1,i));
}

// Scalar helpers
__device__ __forceinline__ double sg_scalar(const SmagGrid& q, const real* f, const real* thb,
                                            int full_theta, int thb3d, int k, int j, int i) {
    int jj = sg_iy(q, j), ii = sg_ix(q, i);
    double v = (double)f[I3(k, jj, ii, q.ny, q.nx)];
    if (full_theta) {
        size_t h = thb3d ? I3(k, jj, ii, q.ny, q.nx) : (size_t)k;
        v += (double)thb[h] - 300.0;
    }
    return v;
}
__device__ __forceinline__ double sg_scalar_w_xface(const SmagGrid& q, const real* f, const real* thb,
                                                    int full_theta, int thb3d, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_scalar(q,f,thb,full_theta,thb3d,0,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,0,j,i);
        double p1 = sg_scalar(q,f,thb,full_theta,thb3d,1,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,1,j,i);
        double p2 = sg_scalar(q,f,thb,full_theta,thb3d,2,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,2,j,i);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_scalar(q,f,thb,full_theta,thb3d,q.nz-1,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,q.nz-1,j,i);
        double pp = sg_scalar(q,f,thb,full_theta,thb3d,q.nz-2,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,q.nz-2,j,i);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_scalar(q,f,thb,full_theta,thb3d,kw,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,kw,j,i);
    double pb = sg_scalar(q,f,thb,full_theta,thb3d,kw-1,j,i-1)+sg_scalar(q,f,thb,full_theta,thb3d,kw-1,j,i);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}
__device__ __forceinline__ double sg_scalar_w_yface(const SmagGrid& q, const real* f, const real* thb,
                                                    int full_theta, int thb3d, int kw, int j, int i) {
    if (kw <= 0) {
        double p0 = sg_scalar(q,f,thb,full_theta,thb3d,0,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,0,j,i);
        double p1 = sg_scalar(q,f,thb,full_theta,thb3d,1,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,1,j,i);
        double p2 = sg_scalar(q,f,thb,full_theta,thb3d,2,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,2,j,i);
        return 0.5 * sg_full_weights(q, kw, p0, p1, p2, 0, 0, 0, 0);
    }
    if (kw >= q.nz) {
        double pl = sg_scalar(q,f,thb,full_theta,thb3d,q.nz-1,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,q.nz-1,j,i);
        double pp = sg_scalar(q,f,thb,full_theta,thb3d,q.nz-2,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,q.nz-2,j,i);
        return 0.5 * sg_full_weights(q, kw, 0, 0, 0, pl, pp, 0, 0);
    }
    double pc = sg_scalar(q,f,thb,full_theta,thb3d,kw,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,kw,j,i);
    double pb = sg_scalar(q,f,thb,full_theta,thb3d,kw-1,j-1,i)+sg_scalar(q,f,thb,full_theta,thb3d,kw-1,j,i);
    return 0.5 * sg_full_weights(q, kw, 0, 0, 0, 0, 0, pc, pb);
}
__device__ __forceinline__ double sg_fx(const SmagGrid& q, const real* fx, int k, int j, int i) {
    return (double)fx[I3S(k, sg_iy(q, j), sg_iu(q, i), q.ny, q.nx + 1)];
}
__device__ __forceinline__ double sg_fy(const SmagGrid& q, const real* fy, int k, int j, int i) {
    return (double)fy[I3S(k, sg_jv(q, j), sg_ix(q, i), q.ny + 1, q.nx)];
}
__device__ __forceinline__ double sg_h1_mavg(const SmagGrid& q, const real* fx, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw]*(sg_fx(q,fx,kw,j,i+1)+sg_fx(q,fx,kw,j,i))
                + (double)q.fnp[kw]*(sg_fx(q,fx,kw-1,j,i+1)+sg_fx(q,fx,kw-1,j,i)));
}
__device__ __forceinline__ double sg_h2_mavg(const SmagGrid& q, const real* fy, int kw, int j, int i) {
    if (kw <= 0 || kw >= q.nz) return 0.0;
    return 0.5 * ((double)q.fnm[kw]*(sg_fy(q,fy,kw,j+1,i)+sg_fy(q,fy,kw,j,i))
                + (double)q.fnp[kw]*(sg_fy(q,fy,kw-1,j+1,i)+sg_fy(q,fy,kw-1,j,i)));
}

// ============================================================================
// SHARED BACKWARD PRIMITIVE KERNELS (0 atomics!)
//   1. smag_bwd_metrics_to_php: adj_zx, adj_zy, adj_rdzw, adj_rdz -> grad_php
//   2. smag_bwd_rho_to_alt_qv:  adj_rho -> grad_alt, grad_qv
// ============================================================================

extern "C" __global__
void smag_bwd_metrics_to_php(
    SMAG_GRID_PARAMS,
    const double* __restrict__ adj_zx,   // (nz+1, ny, nx+1) or nullptr
    const double* __restrict__ adj_zy,   // (nz+1, ny+1, nx) or nullptr
    const double* __restrict__ adj_rdzw, // (nz, ny, nx) or nullptr
    const double* __restrict__ adj_rdz,  // (nz+1, ny, nx) or nullptr
    double* __restrict__ grad_php,       // (nz+1, ny, nx) +=
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i0 >= nx || j0 >= ny || kw >= nz + 1) return;
    MAKE_SMAG_GRID;

    double acc = 0.0;

    // 1. From adj_zx[kw, j0, iface] (iface in 0..nx)
    if (adj_zx) {
        double c = q.rdx * INV_SMAG_G;
        if (boundary_x) {
            // iface = 0 -> 0; 1<=iface<=nx-1 -> phi(iface)-phi(iface-1); iface=nx -> phi(nx-1)-phi(nx-2)
            if (i0 >= 1 && i0 <= nx - 1) acc +=  c * adj_zx[I3S(kw, j0, i0, ny, nx + 1)];
            if (i0 >= 0 && i0 <= nx - 2) acc += -c * adj_zx[I3S(kw, j0, i0 + 1, ny, nx + 1)];
            if (i0 == nx - 1)            acc +=  c * adj_zx[I3S(kw, j0, nx, ny, nx + 1)];
            if (i0 == nx - 2)            acc += -c * adj_zx[I3S(kw, j0, nx, ny, nx + 1)];
        } else {
            acc +=  c * adj_zx[I3S(kw, j0, i0, ny, nx + 1)];
            if (i0 == 0) acc += c * adj_zx[I3S(kw, j0, nx, ny, nx + 1)];
            acc += -c * adj_zx[I3S(kw, j0, (i0 + 1) % nx, ny, nx + 1)];
            if (i0 == nx - 1) acc += -c * adj_zx[I3S(kw, j0, nx, ny, nx + 1)];
        }
    }

    // 2. From adj_zy[kw, jface, i0] (jface in 0..ny)
    if (adj_zy) {
        double c = q.rdy * INV_SMAG_G;
        if (boundary_y) {
            if (j0 >= 1 && j0 <= ny - 1) acc +=  c * adj_zy[I3S(kw, j0, i0, ny + 1, nx)];
            if (j0 >= 0 && j0 <= ny - 2) acc += -c * adj_zy[I3S(kw, j0 + 1, i0, ny + 1, nx)];
            if (j0 == ny - 1)            acc +=  c * adj_zy[I3S(kw, ny, i0, ny + 1, nx)];
            if (j0 == ny - 2)            acc += -c * adj_zy[I3S(kw, ny, i0, ny + 1, nx)];
        } else {
            acc +=  c * adj_zy[I3S(kw, j0, i0, ny + 1, nx)];
            if (j0 == 0) acc += c * adj_zy[I3S(kw, ny, i0, ny + 1, nx)];
            acc += -c * adj_zy[I3S(kw, (j0 + 1) % ny, i0, ny + 1, nx)];
            if (j0 == ny - 1) acc += -c * adj_zy[I3S(kw, ny, i0, ny + 1, nx)];
        }
    }

    // 3. From adj_rdzw[k, j0, i0]: rdzw(k) = G / (phi(k+1) - phi(k))
    if (adj_rdzw) {
        if (kw > 0) {
            double r = sg_rdzw(q, kw - 1, j0, i0);
            acc += adj_rdzw[I3(kw - 1, j0, i0, ny, nx)] * (-r * r * INV_SMAG_G);
        }
        if (kw < nz) {
            double r = sg_rdzw(q, kw, j0, i0);
            acc += adj_rdzw[I3(kw, j0, i0, ny, nx)] * (r * r * INV_SMAG_G);
        }
    }

    // 4. From adj_rdz[k0, j0, i0]:
    //    k0 == 0: 2G / (phi(1) - phi(0))
    //    1 <= k0 <= nz - 1: 2G / (phi(k0+1) - phi(k0-1))
    //    k0 == nz: 0.0
    if (adj_rdz) {
        double inv2G = 1.0 / (2.0 * SMAG_G);
        if (kw == 0) {
            double r0 = sg_rdz(q, 0, j0, i0);
            acc += adj_rdz[I3(0, j0, i0, ny, nx)] * (r0 * r0 * inv2G);
            if (nz > 1) {
                double r1 = sg_rdz(q, 1, j0, i0);
                acc += adj_rdz[I3(1, j0, i0, ny, nx)] * (r1 * r1 * inv2G);
            }
        } else if (kw == 1) {
            double r0 = sg_rdz(q, 0, j0, i0);
            acc += adj_rdz[I3(0, j0, i0, ny, nx)] * (-r0 * r0 * inv2G);
            if (nz > 2) {
                double r2 = sg_rdz(q, 2, j0, i0);
                acc += adj_rdz[I3(2, j0, i0, ny, nx)] * (r2 * r2 * inv2G);
            }
        } else if (kw <= nz - 2) {
            double rm = sg_rdz(q, kw - 1, j0, i0);
            acc += adj_rdz[I3(kw - 1, j0, i0, ny, nx)] * (-rm * rm * inv2G);
            double rp = sg_rdz(q, kw + 1, j0, i0);
            acc += adj_rdz[I3(kw + 1, j0, i0, ny, nx)] * (rp * rp * inv2G);
        } else if (kw == nz - 1) {
            if (nz >= 3) {
                double rm = sg_rdz(q, nz - 2, j0, i0);
                acc += adj_rdz[I3(nz - 2, j0, i0, ny, nx)] * (-rm * rm * inv2G);
            }
        } else if (kw == nz) {
            if (nz >= 2) {
                double rm = sg_rdz(q, nz - 1, j0, i0);
                acc += adj_rdz[I3(nz - 1, j0, i0, ny, nx)] * (-rm * rm * inv2G);
            }
        }
    }

    grad_php[I3(kw, j0, i0, ny, nx)] += acc;
}

extern "C" __global__
void smag_bwd_rho_to_alt_qv(
    const real* __restrict__ alt,
    const real* __restrict__ qv,
    const double* __restrict__ adj_rho,
    double* __restrict__ grad_alt,
    double* __restrict__ grad_qv,
    int moist, int nz, int ny, int nx)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    size_t h = I3(k, j, i, ny, nx);
    double ar = adj_rho[h];
    if (ar == 0.0) return;
    double a = (double)alt[h];
    double rho = moist ? ((1.0 + (double)qv[h]) / a) : (1.0 / a);
    grad_alt[h] += ar * (-rho / a);
    if (moist && grad_qv) grad_qv[h] += ar / a;
}

// ============================================================================
// KERNEL 1: wrf_smag_km_bc (backward & JVP)
// ============================================================================
extern "C" __global__
void wrf_smag_km_bc_bwd(
    const double* __restrict__ cot_xkmh,
    const double* __restrict__ cot_xkhh,
    double* __restrict__ grad_xkmh,
    double* __restrict__ grad_xkhh,
    int nz, int ny, int nx, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    bool zeroed = (boundary_x && (i == 0 || i == nx - 1))
               || (boundary_y && (j == 0 || j == ny - 1));
    if (!zeroed) {
        size_t id = I3(k, j, i, ny, nx);
        if (cot_xkmh && grad_xkmh) grad_xkmh[id] += cot_xkmh[id];
        if (cot_xkhh && grad_xkhh) grad_xkhh[id] += cot_xkhh[id];
    }
}

extern "C" __global__
void wrf_smag_km_bc_jvp(
    const double* __restrict__ dxkmh_in,
    const double* __restrict__ dxkhh_in,
    double* __restrict__ dxkmh_out,
    double* __restrict__ dxkhh_out,
    int nz, int ny, int nx, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    bool zeroed = (boundary_x && (i == 0 || i == nx - 1))
               || (boundary_y && (j == 0 || j == ny - 1));
    size_t id = I3(k, j, i, ny, nx);
    dxkmh_out[id] = zeroed ? 0.0 : dxkmh_in[id];
    dxkhh_out[id] = zeroed ? 0.0 : dxkhh_in[id];
}

// ============================================================================
// KERNEL 2: wrf_smag2d_km (backward & JVP)
// ============================================================================
extern "C" __global__
void wrf_smag2d_km_bwd_stage1(
    SMAG_GRID_PARAMS,
    real c_s, real prandtl,
    const real* __restrict__ d11a, const real* __restrict__ d22a, const real* __restrict__ d12a,
    const unsigned char* __restrict__ branches,
    const double* __restrict__ cot_xkmh, const double* __restrict__ cot_xkhh,
    double* __restrict__ grad_d11, double* __restrict__ grad_d22,
    double* __restrict__ adj_d12_cell,
    double* __restrict__ adj_rdzw,
    double* __restrict__ adj_sx_cell,
    double* __restrict__ adj_sy_cell,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;

    size_t idx = I3(k, j, i, ny, nx);
    double ckm = (cot_xkmh ? cot_xkmh[idx] : 0.0)
               + (cot_xkhh ? cot_xkhh[idx] / (double)prandtl : 0.0);

    double d11 = sg_d(q, d11a, k, j, i);
    double d22 = sg_d(q, d22a, k, j, i);
    double d12 = 0.25 * (sg_d(q, d12a, k, j, i) + sg_d(q, d12a, k, j+1, i)
                       + sg_d(q, d12a, k, j, i+1) + sg_d(q, d12a, k, j+1, i+1));
    double strain = sqrt(0.25 * (d11 - d22) * (d11 - d22) + d12 * d12);

    double map = (double)msft[(size_t)j * nx + i];
    double dxm = q.dx / map, dym = q.dy / map;
    double mlen = sqrt(dxm * dym);
    double cs2_ml2 = (double)c_s * (double)c_s * mlen * mlen;
    double km_unclamped = cs2_ml2 * strain;
    double km_cap = 10.0 * mlen;
    // the forward's own binary32 decisions (gpuwm.ad.regional.smag_branches): bit 0 the viscosity cap,
    // bit 1 the slope factor alpha > 1, bit 2 strain > def_limit.  Re-deciding them here in binary64
    // took the other branch at a tie (def_limit's 1e-3 is below the forward's 1e-3f).
    const unsigned char br = branches[idx];
    bool capped = (br & 1) != 0;
    double km_raw = capped ? km_cap : km_unclamped;

    double rdzw_c = sg_rdzw(q, k, j, i);
    double sx_sum = fabs(sg_zx(q,k,j,i)) + fabs(sg_zx(q,k,j,i+1))
                  + fabs(sg_zx(q,k+1,j,i)) + fabs(sg_zx(q,k+1,j,i+1));
    double sy_sum = fabs(sg_zy(q,k,j,i)) + fabs(sg_zy(q,k,j+1,i))
                  + fabs(sg_zy(q,k+1,j,i)) + fabs(sg_zy(q,k+1,j+1,i));
    double sx = 0.25 * sx_sum * rdzw_c * dxm;
    double sy = 0.25 * sy_sum * rdzw_c * dym;
    double snorm = sqrt(sx * sx + sy * sy);
    bool alpha_active = (br & 2) != 0;
    double alpha = alpha_active ? snorm : 1.0;

    bool high_strain = (br & 4) != 0;
    double denom = high_strain ? (alpha * alpha) : alpha;

    double cot_km_raw = ckm / denom;
    double cot_alpha = high_strain ? (-2.0 * ckm * km_raw / (alpha * alpha * alpha))
                                   : (-ckm * km_raw / (alpha * alpha));
    double cot_strain = capped ? 0.0 : (cot_km_raw * cs2_ml2);

    if (strain > 0.0) {
        double ds_dd = 0.25 * (d11 - d22) / strain;
        grad_d11[idx] += cot_strain * ds_dd;
        grad_d22[idx] += -cot_strain * ds_dd;
        adj_d12_cell[idx] = 0.25 * cot_strain * (d12 / strain);
    } else {
        adj_d12_cell[idx] = 0.0;
    }

    if (alpha_active && snorm > 0.0) {
        double cot_sx = cot_alpha * (sx / snorm);
        double cot_sy = cot_alpha * (sy / snorm);
        adj_rdzw[idx] = cot_sx * (0.25 * sx_sum * dxm) + cot_sy * (0.25 * sy_sum * dym);
        adj_sx_cell[idx] = cot_sx * (0.25 * rdzw_c * dxm);
        adj_sy_cell[idx] = cot_sy * (0.25 * rdzw_c * dym);
    } else {
        adj_rdzw[idx] = 0.0;
        adj_sx_cell[idx] = 0.0;
        adj_sy_cell[idx] = 0.0;
    }
}

extern "C" __global__
void wrf_smag2d_km_bwd_gather(
    SMAG_GRID_PARAMS,
    const double* __restrict__ adj_d12_cell,
    const double* __restrict__ adj_sx_cell,
    const double* __restrict__ adj_sy_cell,
    double* __restrict__ grad_d12,
    double* __restrict__ adj_zx,
    double* __restrict__ adj_zy,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. Gather grad_d12[k0, j0, i0] for k0 < nz, j0 < ny, i0 < nx
    if (k0 < nz && j0 < ny && i0 < nx) {
        double acc = 0.0;
        for (int jo = j0 - 1; jo <= j0; ++jo) {
            int j_cand = boundary_y ? jo : PERIODIC(jo, ny);
            if (boundary_y && (j_cand < 0 || j_cand >= ny)) continue;
            for (int io = i0 - 1; io <= i0; ++io) {
                int i_cand = boundary_x ? io : PERIODIC(io, nx);
                if (boundary_x && (i_cand < 0 || i_cand >= nx)) continue;
                int cnt = 0;
                for (int dj = 0; dj <= 1; ++dj)
                    for (int di = 0; di <= 1; ++di)
                        if (sg_iy(q, j_cand + dj) == j0 && sg_ix(q, i_cand + di) == i0)
                            cnt++;
                if (cnt > 0) acc += (double)cnt * adj_d12_cell[I3(k0, j_cand, i_cand, ny, nx)];
            }
        }
        grad_d12[I3(k0, j0, i0, ny, nx)] += acc;
    }

    // 2. Gather adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double zxv = sg_zx(q, k0, j0, i0);
        double sgn = (zxv > 0.0) ? 1.0 : ((zxv < 0.0) ? -1.0 : 0.0);
        double acc = 0.0;
        if (sgn != 0.0) {
            for (int dk = -1; dk <= 0; ++dk) {
                int ko = k0 + dk;
                if (ko < 0 || ko >= nz) continue;
                for (int di = -1; di <= 0; ++di) {
                    int io = i0 + di;
                    if (io < 0 || io >= nx) continue;
                    acc += adj_sx_cell[I3(ko, j0, io, ny, nx)];
                }
            }
        }
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = sgn * acc;
    }

    // 3. Gather adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double zyv = sg_zy(q, k0, j0, i0);
        double sgn = (zyv > 0.0) ? 1.0 : ((zyv < 0.0) ? -1.0 : 0.0);
        double acc = 0.0;
        if (sgn != 0.0) {
            for (int dk = -1; dk <= 0; ++dk) {
                int ko = k0 + dk;
                if (ko < 0 || ko >= nz) continue;
                for (int dj = -1; dj <= 0; ++dj) {
                    int jo = j0 + dj;
                    if (jo < 0 || jo >= ny) continue;
                    acc += adj_sy_cell[I3(ko, jo, i0, ny, nx)];
                }
            }
        }
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = sgn * acc;
    }
}

// Dual helpers for JVP kernels
__device__ __forceinline__ D2 d2_phi(const SmagGrid& q, const double* dphp, int kw, int j, int i) {
    int ii = sg_ix(q, i), jj = sg_iy(q, j);
    kw = kw < 0 ? 0 : (kw > q.nz ? q.nz : kw);
    double base = q.phb3d ? (double)q.phb[I3(kw, jj, ii, q.ny, q.nx)] : (double)q.phb[kw];
    size_t h = I3(kw, jj, ii, q.ny, q.nx);
    return D2(base + (double)q.php[h], dphp ? dphp[h] : 0.0);
}
__device__ __forceinline__ D2 d2_rdzw(const SmagGrid& q, const double* dphp, int k, int j, int i) {
    k = k < 0 ? 0 : (k >= q.nz ? q.nz - 1 : k);
    return SMAG_G / (d2_phi(q, dphp, k + 1, j, i) - d2_phi(q, dphp, k, j, i));
}
__device__ __forceinline__ D2 d2_rdz(const SmagGrid& q, const double* dphp, int kw, int j, int i) {
    if (kw <= 0) return (2.0 * SMAG_G) / (d2_phi(q, dphp, 1, j, i) - d2_phi(q, dphp, 0, j, i));
    if (kw >= q.nz) return D2(0.0, 0.0);
    return (2.0 * SMAG_G) / (d2_phi(q, dphp, kw + 1, j, i) - d2_phi(q, dphp, kw - 1, j, i));
}
__device__ __forceinline__ D2 d2_zx(const SmagGrid& q, const double* dphp, int kw, int j, int iface) {
    if (q.boundary_x && iface <= 0) return D2(0.0, 0.0);
    if (q.boundary_x && iface >= q.nx) iface = q.nx - 1;
    return (q.rdx * INV_SMAG_G) * (d2_phi(q, dphp, kw, j, iface) - d2_phi(q, dphp, kw, j, iface - 1));
}
__device__ __forceinline__ D2 d2_zy(const SmagGrid& q, const double* dphp, int kw, int jface, int i) {
    if (q.boundary_y && jface <= 0) return D2(0.0, 0.0);
    if (q.boundary_y && jface >= q.ny) jface = q.ny - 1;
    return (q.rdy * INV_SMAG_G) * (d2_phi(q, dphp, kw, jface, i) - d2_phi(q, dphp, kw, jface - 1, i));
}
__device__ __forceinline__ D2 d2_rho(const SmagGrid& q, const double* dalt, const double* dqv, int k, int j, int i) {
    int jj = sg_iy(q, j), ii = sg_ix(q, i);
    size_t h = I3(k, jj, ii, q.ny, q.nx);
    D2 a((double)q.alt[h], dalt ? dalt[h] : 0.0);
    if (q.moist) {
        D2 qvv((double)q.qv[h], dqv ? dqv[h] : 0.0);
        return (D2(1.0) + qvv) / a;
    }
    return D2(1.0) / a;
}
__device__ __forceinline__ D2 d2_arr(const SmagGrid& q, const real* a, const double* da, int k, int j, int i) {
    size_t h = I3(k, sg_iy(q, j), sg_ix(q, i), q.ny, q.nx);
    return D2((double)a[h], da ? da[h] : 0.0);
}
__device__ __forceinline__ D2 d2_uhat(const SmagGrid& q, const double* du, int k, int j, int iface) {
    int jj = sg_iy(q, j), ii = sg_iu(q, iface);
    size_t h = I3S(k, jj, ii, q.ny, q.nx + 1);
    double inv_m = 1.0 / (double)q.msfu[(size_t)jj * (q.nx + 1) + ii];
    return D2((double)q.u[h] * inv_m, (du ? du[h] : 0.0) * inv_m);
}
__device__ __forceinline__ D2 d2_vhat(const SmagGrid& q, const double* dv, int k, int jface, int i) {
    int jj = sg_jv(q, jface), ii = sg_ix(q, i);
    size_t h = I3S(k, jj, ii, q.ny + 1, q.nx);
    double inv_m = 1.0 / (double)q.msfv[(size_t)jj * q.nx + ii];
    return D2((double)q.v[h] * inv_m, (dv ? dv[h] : 0.0) * inv_m);
}
__device__ __forceinline__ D2 d2_what(const SmagGrid& q, const double* dw, int kw, int j, int i) {
    int jj = sg_iy(q, j), ii = sg_ix(q, i);
    size_t h = I3(kw, jj, ii, q.ny, q.nx);
    double inv_m = 1.0 / (double)q.msft[(size_t)jj * q.nx + ii];
    return D2((double)q.w[h] * inv_m, (dw ? dw[h] : 0.0) * inv_m);
}
__device__ __forceinline__ D2 d2_full_w(const SmagGrid& q, int kw,
    D2 p0, D2 p1, D2 p2, D2 pl, D2 pp, D2 pc, D2 pb) {
    if (kw <= 0) return q.cf1 * p0 + q.cf2 * p1 + q.cf3 * p2;
    if (kw >= q.nz) {
        double cft2 = -0.5 * (double)q.dnw[q.nz - 1] / (double)q.dn[q.nz - 1];
        return (1.0 - cft2) * pl + cft2 * pp;
    }
    return (double)q.fnm[kw] * pc + (double)q.fnp[kw] * pb;
}

extern "C" __global__
void wrf_smag2d_km_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ dphp,
    real c_s, real prandtl,
    const real* __restrict__ d11a, const double* __restrict__ dd11a,
    const real* __restrict__ d22a, const double* __restrict__ dd22a,
    const real* __restrict__ d12a, const double* __restrict__ dd12a,
    const unsigned char* __restrict__ branches,
    double* __restrict__ dxkmh_out, double* __restrict__ dxkhh_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;

    D2 d11 = d2_arr(q, d11a, dd11a, k, j, i);
    D2 d22 = d2_arr(q, d22a, dd22a, k, j, i);
    D2 d12 = 0.25 * (d2_arr(q, d12a, dd12a, k, j, i) + d2_arr(q, d12a, dd12a, k, j+1, i)
                   + d2_arr(q, d12a, dd12a, k, j, i+1) + d2_arr(q, d12a, dd12a, k, j+1, i+1));
    D2 diff = d11 - d22;
    D2 strain = d2_sqrt(0.25 * diff * diff + d12 * d12);

    double map = (double)msft[(size_t)j * nx + i];
    double dxm = q.dx / map, dym = q.dy / map;
    double mlen = sqrt(dxm * dym);
    double cs2_ml2 = (double)c_s * (double)c_s * mlen * mlen;
    const unsigned char br = branches[I3(k, j, i, ny, nx)];   // the forward's decisions, as in the reverse
    D2 km_raw = (br & 1) ? D2(10.0 * mlen, 0.0) : (cs2_ml2 * strain);

    D2 rdzw_c = d2_rdzw(q, dphp, k, j, i);
    D2 sx = 0.25 * (d2_fabs(d2_zx(q,dphp,k,j,i)) + d2_fabs(d2_zx(q,dphp,k,j,i+1))
                  + d2_fabs(d2_zx(q,dphp,k+1,j,i)) + d2_fabs(d2_zx(q,dphp,k+1,j,i+1))) * rdzw_c * dxm;
    D2 sy = 0.25 * (d2_fabs(d2_zy(q,dphp,k,j,i)) + d2_fabs(d2_zy(q,dphp,k,j+1,i))
                  + d2_fabs(d2_zy(q,dphp,k+1,j,i)) + d2_fabs(d2_zy(q,dphp,k+1,j+1,i))) * rdzw_c * dym;
    D2 snorm = d2_sqrt(sx * sx + sy * sy);
    D2 alpha = (br & 2) ? snorm : D2(1.0, 0.0);
    D2 km = (br & 4) ? (km_raw / (alpha * alpha)) : (km_raw / alpha);
    size_t idx = I3(k, j, i, ny, nx);
    dxkmh_out[idx] = km.d;
    dxkhh_out[idx] = km.d / (double)prandtl;
}

// ============================================================================
// KERNEL 3: wrf_smag_deform (backward & JVP)
// ============================================================================
extern "C" __global__
void wrf_smag_deform_bwd_stage1(
    SMAG_GRID_PARAMS,
    const double* __restrict__ cot_d11,
    const double* __restrict__ cot_d22,
    const double* __restrict__ cot_d12,
    double* __restrict__ adj_uhat_d11,    // (nz, ny, nx) -> weight on (uhat(i+1) - uhat(i))
    double* __restrict__ adj_vhat_d22,    // (nz, ny, nx) -> weight on (vhat(j+1) - vhat(j))
    double* __restrict__ adj_uhat_d12,    // (nz, ny, nx) -> weight on (uhat(j) - uhat(j-1))
    double* __restrict__ adj_vhat_d12,    // (nz, ny, nx) -> weight on (vhat(i) - vhat(i-1))
    double* __restrict__ adj_uw_xc_cell,  // (nz, ny, nx) -> weight on (u_w_xcenter(k+1) - u_w_xcenter(k))
    double* __restrict__ adj_vw_yc_cell,  // (nz, ny, nx) -> weight on (v_w_ycenter(k+1) - v_w_ycenter(k))
    double* __restrict__ adj_uw_co_cell,  // (nz, ny, nx) -> weight on (u_w_corner(k+1) - u_w_corner(k))
    double* __restrict__ adj_vw_co_cell,  // (nz, ny, nx) -> weight on (v_w_corner(k+1) - v_w_corner(k))
    double* __restrict__ adj_tmpzx_11,    // (nz, ny, nx)
    double* __restrict__ adj_tmpzy_22,    // (nz, ny, nx)
    double* __restrict__ adj_tmpzy_12,    // (nz, ny, nx)
    double* __restrict__ adj_tmpzx_12,    // (nz, ny, nx)
    double* __restrict__ adj_rdzw_1122,   // (nz, ny, nx)
    double* __restrict__ adj_rr_12,       // (nz, ny, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t idx = I3(k, j, i, ny, nx);

    double mm = (double)msft[(size_t)j * nx + i];
    double mm2 = 2.0 * mm * mm;
    double rdzw_c = sg_rdzw(q, k, j, i);

    // --- d11 ---
    double c11 = cot_d11 ? cot_d11[idx] : 0.0;
    double tmpzx11 = 0.25 * (sg_zx(q,k,j,i) + sg_zx(q,k,j,i+1) + sg_zx(q,k+1,j,i) + sg_zx(q,k+1,j,i+1));
    double du_w = sg_u_w_xcenter(q,k+1,j,i) - sg_u_w_xcenter(q,k,j,i);
    adj_uhat_d11[idx]   = c11 * mm2 * q.rdx;
    double c_slope11    = -c11 * mm2;
    adj_uw_xc_cell[idx] = c_slope11 * tmpzx11 * rdzw_c;
    adj_tmpzx_11[idx]   = c_slope11 * du_w * rdzw_c;
    double a_rdzw       = c_slope11 * du_w * tmpzx11;

    // --- d22 ---
    double c22 = cot_d22 ? cot_d22[idx] : 0.0;
    double tmpzy22 = 0.25 * (sg_zy(q,k,j,i) + sg_zy(q,k,j+1,i) + sg_zy(q,k+1,j,i) + sg_zy(q,k+1,j+1,i));
    double dv_w = sg_v_w_ycenter(q,k+1,j,i) - sg_v_w_ycenter(q,k,j,i);
    adj_vhat_d22[idx]   = c22 * mm2 * q.rdy;
    double c_slope22    = -c22 * mm2;
    adj_vw_yc_cell[idx] = c_slope22 * tmpzy22 * rdzw_c;
    adj_tmpzy_22[idx]   = c_slope22 * dv_w * rdzw_c;
    a_rdzw             += c_slope22 * dv_w * tmpzy22;
    adj_rdzw_1122[idx]  = a_rdzw;

    // --- d12 (fold boundary clamping i==0 -> 1, j==0 -> 1 first!) ---
    double c12 = 0.0;
    if (cot_d12) {
        if ((boundary_x && nx > 1 && i == 0) || (boundary_y && ny > 1 && j == 0)) {
            c12 = 0.0;
        } else {
            c12 = cot_d12[idx];
            if (boundary_x && nx > 1 && i == 1) c12 += cot_d12[I3(k, j, 0, ny, nx)];
            if (boundary_y && ny > 1 && j == 1) c12 += cot_d12[I3(k, 0, i, ny, nx)];
            if (boundary_x && nx > 1 && i == 1 && boundary_y && ny > 1 && j == 1)
                c12 += cot_d12[I3(k, 0, 0, ny, nx)];
        }
    }
    if (c12 == 0.0) {
        adj_uhat_d12[idx] = 0.0; adj_vhat_d12[idx] = 0.0;
        adj_uw_co_cell[idx] = 0.0; adj_vw_co_cell[idx] = 0.0;
        adj_tmpzy_12[idx] = 0.0; adj_tmpzx_12[idx] = 0.0;
        adj_rr_12[idx] = 0.0;
        return;
    }

    int iu = sg_iu(q, i), jm = sg_iy(q, j - 1), jc = sg_iy(q, j);
    int iv = sg_ix(q, i), im = sg_ix(q, i - 1), jv = sg_jv(q, j);
    double mm12 = 0.25 * ((double)msfu[(size_t)jm*(nx+1)+iu] + (double)msfu[(size_t)jc*(nx+1)+iu])
                       * ((double)msfv[(size_t)jv*nx+im] + (double)msfv[(size_t)jv*nx+iv]);
    double rr = sg_rdzw(q,k,j,i) + sg_rdzw(q,k,j,i-1) + sg_rdzw(q,k,j-1,i-1) + sg_rdzw(q,k,j-1,i);
    double tmpzy12 = 0.25 * (sg_zy(q,k,j,i-1) + sg_zy(q,k,j,i) + sg_zy(q,k+1,j,i-1) + sg_zy(q,k+1,j,i));
    double tmpzx12 = 0.25 * (sg_zx(q,k,j-1,i) + sg_zx(q,k,j,i) + sg_zx(q,k+1,j-1,i) + sg_zx(q,k+1,j,i));
    double duc = sg_u_w_corner(q,k+1,j,i) - sg_u_w_corner(q,k,j,i);
    double dvc = sg_v_w_corner(q,k+1,j,i) - sg_v_w_corner(q,k,j,i);

    double cm12 = c12 * mm12;
    adj_uhat_d12[idx]   = cm12 * q.rdy;
    adj_vhat_d12[idx]   = cm12 * q.rdx;
    adj_uw_co_cell[idx] = -cm12 * 0.25 * tmpzy12 * rr;
    adj_vw_co_cell[idx] = -cm12 * 0.25 * tmpzx12 * rr;
    adj_tmpzy_12[idx]   = -cm12 * 0.25 * duc * rr;
    adj_tmpzx_12[idx]   = -cm12 * 0.25 * dvc * rr;
    adj_rr_12[idx]      = -cm12 * 0.25 * (duc * tmpzy12 + dvc * tmpzx12);
}

// Gather grad_u, grad_v, adj_zx, adj_zy, adj_rdzw for wrf_smag_deform
extern "C" __global__
void wrf_smag_deform_bwd_gather_uv(
    SMAG_GRID_PARAMS,
    const double* __restrict__ adj_uhat_d11,
    const double* __restrict__ adj_vhat_d22,
    const double* __restrict__ adj_uhat_d12,
    const double* __restrict__ adj_vhat_d12,
    const double* __restrict__ adj_uw_xc_cell,
    const double* __restrict__ adj_vw_yc_cell,
    const double* __restrict__ adj_uw_co_cell,
    const double* __restrict__ adj_vw_co_cell,
    double* __restrict__ grad_u, // (nz, ny, nx+1) +=
    double* __restrict__ grad_v, // (nz, ny+1, nx) +=
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    if (k0 >= nz) return;
    MAKE_SMAG_GRID;

    // --- grad_u[k0, j0, i0] for j0 < ny, i0 < nx+1 ---
    if (j0 < ny && i0 < nx + 1) {
        double acc_uhat = 0.0;
        // 1. Direct from d11: uhat(k0, j0, i+1) - uhat(k0, j0, i)
        for (int io = i0 - 1; io <= i0; ++io) {
            int ic = boundary_x ? io : PERIODIC(io, nx);
            if (boundary_x && (ic < 0 || ic >= nx)) continue;
            if (sg_iu(q, ic + 1) == i0) acc_uhat +=  adj_uhat_d11[I3(k0, j0, ic, ny, nx)];
            if (sg_iu(q, ic)     == i0) acc_uhat += -adj_uhat_d11[I3(k0, j0, ic, ny, nx)];
        }
        // 2. Direct from d12: uhat(k0, j, i) - uhat(k0, j-1, i)
        if (i0 < nx) {
            for (int jo = j0; jo <= j0 + 1; ++jo) {
                int jc = boundary_y ? jo : PERIODIC(jo, ny);
                if (boundary_y && (jc < 0 || jc >= ny)) continue;
                if (sg_iy(q, jc)     == j0) acc_uhat +=  adj_uhat_d12[I3(k0, jc, i0, ny, nx)];
                if (sg_iy(q, jc - 1) == j0) acc_uhat += -adj_uhat_d12[I3(k0, jc, i0, ny, nx)];
            }
        }
        // 3. Via u_w_xcenter(kw, j0, io): kw in {0 (if k0<=2), k0, k0+1, nz (if k0>=nz-2)}
        //    Each cell ko reads u_w_xcenter(ko+1) - u_w_xcenter(ko)
        auto add_uw_xc = [&](int kw) {
            double c = 0.5 * sg_fw_coeff(q, kw, k0);
            if (c == 0.0) return;
            for (int io = i0 - 1; io <= i0; ++io) {
                int ic = boundary_x ? io : PERIODIC(io, nx);
                if (boundary_x && (ic < 0 || ic >= nx)) continue;
                int mult = (sg_iu(q, ic) == i0 ? 1 : 0) + (sg_iu(q, ic + 1) == i0 ? 1 : 0);
                if (mult == 0) continue;
                double a = 0.0;
                if (kw - 1 >= 0 && kw - 1 < nz) a +=  adj_uw_xc_cell[I3(kw - 1, j0, ic, ny, nx)];
                if (kw >= 0 && kw < nz)         a += -adj_uw_xc_cell[I3(kw,     j0, ic, ny, nx)];
                acc_uhat += c * (double)mult * a;
            }
        };
        if (k0 <= 2)      add_uw_xc(0);
        if (k0 >= 1)      add_uw_xc(k0);
        if (k0 + 1 < nz)  add_uw_xc(k0 + 1);
        if (k0 >= nz - 2) add_uw_xc(nz);

        // 4. Via u_w_corner(kw, jc, i0) (only io = i0 < nx reads sg_iu(q, io) == i0!)
        if (i0 < nx) {
            auto add_uw_co = [&](int kw) {
                double c = 0.5 * sg_fw_coeff(q, kw, k0);
                if (c == 0.0) return;
                for (int jo = j0; jo <= j0 + 1; ++jo) {
                    int jc = boundary_y ? jo : PERIODIC(jo, ny);
                    if (boundary_y && (jc < 0 || jc >= ny)) continue;
                    int mult = (sg_iy(q, jc - 1) == j0 ? 1 : 0) + (sg_iy(q, jc) == j0 ? 1 : 0);
                    if (mult == 0) continue;
                    double a = 0.0;
                    if (kw - 1 >= 0 && kw - 1 < nz) a +=  adj_uw_co_cell[I3(kw - 1, jc, i0, ny, nx)];
                    if (kw >= 0 && kw < nz)         a += -adj_uw_co_cell[I3(kw,     jc, i0, ny, nx)];
                    acc_uhat += c * (double)mult * a;
                }
            };
            if (k0 <= 2)      add_uw_co(0);
            if (k0 >= 1)      add_uw_co(k0);
            if (k0 + 1 < nz)  add_uw_co(k0 + 1);
            if (k0 >= nz - 2) add_uw_co(nz);
        }

        grad_u[I3S(k0, j0, i0, ny, nx + 1)] += acc_uhat / (double)msfu[(size_t)j0 * (nx + 1) + i0];
    }

    // --- grad_v[k0, j0, i0] for j0 < ny+1, i0 < nx ---
    if (j0 < ny + 1 && i0 < nx) {
        double acc_vhat = 0.0;
        // 1. Direct from d22: vhat(k0, j+1, i0) - vhat(k0, j, i0)
        for (int jo = j0 - 1; jo <= j0; ++jo) {
            int jc = boundary_y ? jo : PERIODIC(jo, ny);
            if (boundary_y && (jc < 0 || jc >= ny)) continue;
            if (sg_jv(q, jc + 1) == j0) acc_vhat +=  adj_vhat_d22[I3(k0, jc, i0, ny, nx)];
            if (sg_jv(q, jc)     == j0) acc_vhat += -adj_vhat_d22[I3(k0, jc, i0, ny, nx)];
        }
        // 2. Direct from d12: vhat(k0, j0, i) - vhat(k0, j0, i-1)
        if (j0 < ny) {
            for (int io = i0; io <= i0 + 1; ++io) {
                int ic = boundary_x ? io : PERIODIC(io, nx);
                if (boundary_x && (ic < 0 || ic >= nx)) continue;
                if (sg_ix(q, ic)     == i0) acc_vhat +=  adj_vhat_d12[I3(k0, j0, ic, ny, nx)];
                if (sg_ix(q, ic - 1) == i0) acc_vhat += -adj_vhat_d12[I3(k0, j0, ic, ny, nx)];
            }
        }
        // 3. Via v_w_ycenter(kw, jo, i0)
        auto add_vw_yc = [&](int kw) {
            double c = 0.5 * sg_fw_coeff(q, kw, k0);
            if (c == 0.0) return;
            for (int jo = j0 - 1; jo <= j0; ++jo) {
                int jc = boundary_y ? jo : PERIODIC(jo, ny);
                if (boundary_y && (jc < 0 || jc >= ny)) continue;
                int mult = (sg_jv(q, jc) == j0 ? 1 : 0) + (sg_jv(q, jc + 1) == j0 ? 1 : 0);
                if (mult == 0) continue;
                double a = 0.0;
                if (kw - 1 >= 0 && kw - 1 < nz) a +=  adj_vw_yc_cell[I3(kw - 1, jc, i0, ny, nx)];
                if (kw >= 0 && kw < nz)         a += -adj_vw_yc_cell[I3(kw,     jc, i0, ny, nx)];
                acc_vhat += c * (double)mult * a;
            }
        };
        if (k0 <= 2)      add_vw_yc(0);
        if (k0 >= 1)      add_vw_yc(k0);
        if (k0 + 1 < nz)  add_vw_yc(k0 + 1);
        if (k0 >= nz - 2) add_vw_yc(nz);

        // 4. Via v_w_corner(kw, j0, ic)
        if (j0 < ny) {
            auto add_vw_co = [&](int kw) {
                double c = 0.5 * sg_fw_coeff(q, kw, k0);
                if (c == 0.0) return;
                for (int io = i0; io <= i0 + 1; ++io) {
                    int ic = boundary_x ? io : PERIODIC(io, nx);
                    if (boundary_x && (ic < 0 || ic >= nx)) continue;
                    int mult = (sg_ix(q, ic - 1) == i0 ? 1 : 0) + (sg_ix(q, ic) == i0 ? 1 : 0);
                    if (mult == 0) continue;
                    double a = 0.0;
                    if (kw - 1 >= 0 && kw - 1 < nz) a +=  adj_vw_co_cell[I3(kw - 1, j0, ic, ny, nx)];
                    if (kw >= 0 && kw < nz)         a += -adj_vw_co_cell[I3(kw,     j0, ic, ny, nx)];
                    acc_vhat += c * (double)mult * a;
                }
            };
            if (k0 <= 2)      add_vw_co(0);
            if (k0 >= 1)      add_vw_co(k0);
            if (k0 + 1 < nz)  add_vw_co(k0 + 1);
            if (k0 >= nz - 2) add_vw_co(nz);
        }

        grad_v[I3S(k0, j0, i0, ny + 1, nx)] += acc_vhat / (double)msfv[(size_t)j0 * nx + i0];
    }
}

extern "C" __global__
void wrf_smag_deform_bwd_gather_metrics(
    const double* __restrict__ adj_tmpzx_11,
    const double* __restrict__ adj_tmpzy_22,
    const double* __restrict__ adj_tmpzy_12,
    const double* __restrict__ adj_tmpzx_12,
    const double* __restrict__ adj_rdzw_1122,
    const double* __restrict__ adj_rr_12,
    double* __restrict__ adj_zx,   // (nz+1, ny, nx+1)
    double* __restrict__ adj_zy,   // (nz+1, ny+1, nx)
    double* __restrict__ adj_rdzw, // (nz, ny, nx)
    int nz, int ny, int nx, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;

    auto ix_f = [&](int i) -> int { return boundary_x ? (i < 0 ? 0 : (i >= nx ? nx - 1 : i)) : PERIODIC(i, nx); };
    auto iy_f = [&](int j) -> int { return boundary_y ? (j < 0 ? 0 : (j >= ny ? ny - 1 : j)) : PERIODIC(j, ny); };

    // 1. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double acc = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            // From tmpzx_11: zx(k..k+1, j, i..i+1)
            for (int di = -1; di <= 0; ++di) {
                int io = i0 + di;
                if (io >= 0 && io < nx) acc += 0.25 * adj_tmpzx_11[I3(ko, j0, io, ny, nx)];
            }
            // From tmpzx_12: zx(k..k+1, j-1..j, i) (only for i0 < nx)
            if (i0 < nx) {
                for (int jo = j0; jo <= j0 + 1; ++jo) {
                    int jc = boundary_y ? jo : PERIODIC(jo, ny);
                    if (boundary_y && (jc < 0 || jc >= ny)) continue;
                    int cnt = (iy_f(jc - 1) == j0 ? 1 : 0) + (iy_f(jc) == j0 ? 1 : 0);
                    if (cnt > 0) acc += 0.25 * (double)cnt * adj_tmpzx_12[I3(ko, jc, i0, ny, nx)];
                }
            }
        }
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = acc;
    }

    // 2. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double acc = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            // From tmpzy_22: zy(k..k+1, j..j+1, i)
            for (int dj = -1; dj <= 0; ++dj) {
                int jo = j0 + dj;
                if (jo >= 0 && jo < ny) acc += 0.25 * adj_tmpzy_22[I3(ko, jo, i0, ny, nx)];
            }
            // From tmpzy_12: zy(k..k+1, j, i-1..i) (only for j0 < ny)
            if (j0 < ny) {
                for (int io = i0; io <= i0 + 1; ++io) {
                    int ic = boundary_x ? io : PERIODIC(io, nx);
                    if (boundary_x && (ic < 0 || ic >= nx)) continue;
                    int cnt = (ix_f(ic - 1) == i0 ? 1 : 0) + (ix_f(ic) == i0 ? 1 : 0);
                    if (cnt > 0) acc += 0.25 * (double)cnt * adj_tmpzy_12[I3(ko, j0, ic, ny, nx)];
                }
            }
        }
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = acc;
    }

    // 3. adj_rdzw[k0, j0, i0] for k0 < nz, j0 < ny, i0 < nx
    if (k0 < nz && j0 < ny && i0 < nx) {
        double acc = adj_rdzw_1122[I3(k0, j0, i0, ny, nx)];
        for (int jo = j0; jo <= j0 + 1; ++jo) {
            int jc = boundary_y ? jo : PERIODIC(jo, ny);
            if (boundary_y && (jc < 0 || jc >= ny)) continue;
            for (int io = i0; io <= i0 + 1; ++io) {
                int ic = boundary_x ? io : PERIODIC(io, nx);
                if (boundary_x && (ic < 0 || ic >= nx)) continue;
                int cnt = 0;
                for (int dj = -1; dj <= 0; ++dj)
                    for (int di = -1; di <= 0; ++di)
                        if (iy_f(jc + dj) == j0 && ix_f(ic + di) == i0) cnt++;
                if (cnt > 0) acc += (double)cnt * adj_rr_12[I3(k0, jc, ic, ny, nx)];
            }
        }
        adj_rdzw[I3(k0, j0, i0, ny, nx)] = acc;
    }
}

extern "C" __global__
void wrf_smag_deform_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ du,
    const double* __restrict__ dv,
    const double* __restrict__ dphp,
    double* __restrict__ dd11_out,
    double* __restrict__ dd22_out,
    double* __restrict__ dd12_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;

    auto uw_xc = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = d2_uhat(q,du,0,jj,ii)+d2_uhat(q,du,0,jj,ii+1);
        D2 p1 = d2_uhat(q,du,1,jj,ii)+d2_uhat(q,du,1,jj,ii+1);
        D2 p2 = d2_uhat(q,du,2,jj,ii)+d2_uhat(q,du,2,jj,ii+1);
        D2 pl = d2_uhat(q,du,nz-1,jj,ii)+d2_uhat(q,du,nz-1,jj,ii+1);
        D2 pp = d2_uhat(q,du,nz-2,jj,ii)+d2_uhat(q,du,nz-2,jj,ii+1);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = d2_uhat(q,du,kc,jj,ii)+d2_uhat(q,du,kc,jj,ii+1);
        D2 pb = d2_uhat(q,du,kb,jj,ii)+d2_uhat(q,du,kb,jj,ii+1);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };
    auto vw_yc = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = d2_vhat(q,dv,0,jj,ii)+d2_vhat(q,dv,0,jj+1,ii);
        D2 p1 = d2_vhat(q,dv,1,jj,ii)+d2_vhat(q,dv,1,jj+1,ii);
        D2 p2 = d2_vhat(q,dv,2,jj,ii)+d2_vhat(q,dv,2,jj+1,ii);
        D2 pl = d2_vhat(q,dv,nz-1,jj,ii)+d2_vhat(q,dv,nz-1,jj+1,ii);
        D2 pp = d2_vhat(q,dv,nz-2,jj,ii)+d2_vhat(q,dv,nz-2,jj+1,ii);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = d2_vhat(q,dv,kc,jj,ii)+d2_vhat(q,dv,kc,jj+1,ii);
        D2 pb = d2_vhat(q,dv,kb,jj,ii)+d2_vhat(q,dv,kb,jj+1,ii);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };
    auto uw_co = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = d2_uhat(q,du,0,jj-1,ii)+d2_uhat(q,du,0,jj,ii);
        D2 p1 = d2_uhat(q,du,1,jj-1,ii)+d2_uhat(q,du,1,jj,ii);
        D2 p2 = d2_uhat(q,du,2,jj-1,ii)+d2_uhat(q,du,2,jj,ii);
        D2 pl = d2_uhat(q,du,nz-1,jj-1,ii)+d2_uhat(q,du,nz-1,jj,ii);
        D2 pp = d2_uhat(q,du,nz-2,jj-1,ii)+d2_uhat(q,du,nz-2,jj,ii);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = d2_uhat(q,du,kc,jj-1,ii)+d2_uhat(q,du,kc,jj,ii);
        D2 pb = d2_uhat(q,du,kb,jj-1,ii)+d2_uhat(q,du,kb,jj,ii);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };
    auto vw_co = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = d2_vhat(q,dv,0,jj,ii-1)+d2_vhat(q,dv,0,jj,ii);
        D2 p1 = d2_vhat(q,dv,1,jj,ii-1)+d2_vhat(q,dv,1,jj,ii);
        D2 p2 = d2_vhat(q,dv,2,jj,ii-1)+d2_vhat(q,dv,2,jj,ii);
        D2 pl = d2_vhat(q,dv,nz-1,jj,ii-1)+d2_vhat(q,dv,nz-1,jj,ii);
        D2 pp = d2_vhat(q,dv,nz-2,jj,ii-1)+d2_vhat(q,dv,nz-2,jj,ii);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = d2_vhat(q,dv,kc,jj,ii-1)+d2_vhat(q,dv,kc,jj,ii);
        D2 pb = d2_vhat(q,dv,kb,jj,ii-1)+d2_vhat(q,dv,kb,jj,ii);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };

    double mm = (double)msft[(size_t)j * nx + i];
    D2 tmpzx = 0.25 * (d2_zx(q,dphp,k,j,i)+d2_zx(q,dphp,k,j,i+1)+d2_zx(q,dphp,k+1,j,i)+d2_zx(q,dphp,k+1,j,i+1));
    D2 d11 = (2.0*mm*mm) * (q.rdx * (d2_uhat(q,du,k,j,i+1) - d2_uhat(q,du,k,j,i))
             - (uw_xc(k+1,j,i) - uw_xc(k,j,i)) * tmpzx * d2_rdzw(q,dphp,k,j,i));
    D2 tmpzy = 0.25 * (d2_zy(q,dphp,k,j,i)+d2_zy(q,dphp,k,j+1,i)+d2_zy(q,dphp,k+1,j,i)+d2_zy(q,dphp,k+1,j+1,i));
    D2 d22 = (2.0*mm*mm) * (q.rdy * (d2_vhat(q,dv,k,j+1,i) - d2_vhat(q,dv,k,j,i))
             - (vw_yc(k+1,j,i) - vw_yc(k,j,i)) * tmpzy * d2_rdzw(q,dphp,k,j,i));

    int ie = boundary_x ? (i <= 0 ? (nx > 1 ? 1 : 0) : (i >= nx ? nx - 1 : i)) : i;
    int je = boundary_y ? (j <= 0 ? (ny > 1 ? 1 : 0) : (j >= ny ? ny - 1 : j)) : j;
    int iu = sg_iu(q, ie), jm = sg_iy(q, je-1), jc = sg_iy(q, je);
    int iv = sg_ix(q, ie), im = sg_ix(q, ie-1), jv = sg_jv(q, je);
    double mm12 = 0.25 * ((double)msfu[(size_t)jm*(nx+1)+iu]+(double)msfu[(size_t)jc*(nx+1)+iu])
                       * ((double)msfv[(size_t)jv*nx+im]+(double)msfv[(size_t)jv*nx+iv]);
    D2 rr = d2_rdzw(q,dphp,k,je,ie) + d2_rdzw(q,dphp,k,je,ie-1) + d2_rdzw(q,dphp,k,je-1,ie-1) + d2_rdzw(q,dphp,k,je-1,ie);
    D2 tzy12 = 0.25*(d2_zy(q,dphp,k,je,ie-1)+d2_zy(q,dphp,k,je,ie)+d2_zy(q,dphp,k+1,je,ie-1)+d2_zy(q,dphp,k+1,je,ie));
    D2 tzx12 = 0.25*(d2_zx(q,dphp,k,je-1,ie)+d2_zx(q,dphp,k,je,ie)+d2_zx(q,dphp,k+1,je-1,ie)+d2_zx(q,dphp,k+1,je,ie));
    D2 uslope = (uw_co(k+1,je,ie) - uw_co(k,je,ie)) * 0.25 * tzy12 * rr;
    D2 vslope = (vw_co(k+1,je,ie) - vw_co(k,je,ie)) * 0.25 * tzx12 * rr;
    D2 d12 = mm12 * (q.rdy*(d2_uhat(q,du,k,je,ie)-d2_uhat(q,du,k,je-1,ie)) - uslope
                   + q.rdx*(d2_vhat(q,dv,k,je,ie)-d2_vhat(q,dv,k,je,ie-1)) - vslope);

    size_t idx = I3(k, j, i, ny, nx);
    dd11_out[idx] = d11.d;
    dd22_out[idx] = d22.d;
    dd12_out[idx] = d12.d;
}

// ============================================================================
// KERNEL 4 & 5: wrf_smag_hd_u & wrf_smag_hd_v (backward & JVP)
// ============================================================================
// Shared helper: backprop adj_tau12_slot[k, jc, ic] (nz, ny+1, nx+1) ->
//   adj_d12_slot, adj_rhoavg_slot, adj_kavg_slot, then gather into grad_d12, grad_km, adj_rho
extern "C" __global__
void smag_bwd_tau12_slot_to_fields(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const real* __restrict__ d12,
    const double* __restrict__ adj_tau12_slot, // (nz, ny+1, nx+1)
    double* __restrict__ adj_d12_slot,         // (nz, ny+1, nx+1)
    double* __restrict__ adj_rhoavg_slot,      // (nz, ny+1, nx+1)
    double* __restrict__ adj_kavg_slot,        // (nz, ny+1, nx+1)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int ic = blockIdx.x * blockDim.x + threadIdx.x;
    int jc = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (ic >= nx + 1 || jc >= ny + 1 || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t sid = I3S(k, jc, ic, ny + 1, nx + 1);
    double at = adj_tau12_slot[sid];
    if (at == 0.0) {
        adj_d12_slot[sid] = 0.0; adj_rhoavg_slot[sid] = 0.0; adj_kavg_slot[sid] = 0.0;
        return;
    }
    double rhoavg = 0.25 * (sg_rho(q,k,jc,ic) + sg_rho(q,k,jc,ic-1) + sg_rho(q,k,jc-1,ic-1) + sg_rho(q,k,jc-1,ic));
    double kavg   = 0.25 * (sg_k(q,km,k,jc,ic) + sg_k(q,km,k,jc,ic-1) + sg_k(q,km,k,jc-1,ic-1) + sg_k(q,km,k,jc-1,ic));
    double dv     = sg_d(q, d12, k, jc, ic);
    adj_d12_slot[sid]    = at * (-rhoavg * kavg);
    adj_rhoavg_slot[sid] = at * (-kavg * dv);
    adj_kavg_slot[sid]   = at * (-rhoavg * dv);
}

extern "C" __global__
void smag_bwd_gather_tau_normal_and_12(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const real* __restrict__ dnorm,           // d11 (for u) or d22 (for v)
    const double* __restrict__ adj_taunorm,   // (nz, ny, nx)
    const double* __restrict__ adj_d12_slot,  // (nz, ny+1, nx+1)
    const double* __restrict__ adj_rhoavg_slot,
    const double* __restrict__ adj_kavg_slot,
    double* __restrict__ grad_dnorm,          // (nz, ny, nx) +=
    double* __restrict__ grad_d12,            // (nz, ny, nx) +=
    double* __restrict__ grad_km,             // (nz, ny, nx) +=
    double* __restrict__ adj_rho,             // (nz, ny, nx) =
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k  = blockIdx.z * blockDim.z + threadIdx.z;
    if (i0 >= nx || j0 >= ny || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t idx = I3(k, j0, i0, ny, nx);

    // 1. From adj_taunorm (pointwise)
    double atn = adj_taunorm[idx];
    double rho_c = sg_rho(q, k, j0, i0);
    double km_c  = (double)km[idx];
    double dn_c  = (double)dnorm[idx];
    double g_dn  = atn * (-rho_c * km_c);
    double g_km  = atn * (-rho_c * dn_c);
    double g_rho = atn * (-km_c * dn_c);

    // 2. From adj_d12_slot (check jc in {j0, ny if boundary_y&&j0==ny-1, ny if !boundary_y&&j0==0}, same for ic)
    double g_d12 = 0.0;
    for (int jp = 0; jp < 2; ++jp) {
        int jc = (jp == 0) ? j0 : ((boundary_y && j0 == ny - 1) || (!boundary_y && j0 == 0) ? ny : -1);
        if (jc < 0) continue;
        for (int ip = 0; ip < 2; ++ip) {
            int ic = (ip == 0) ? i0 : ((boundary_x && i0 == nx - 1) || (!boundary_x && i0 == 0) ? nx : -1);
            if (ic < 0) continue;
            if (sg_iy(q, jc) == j0 && sg_ix(q, ic) == i0)
                g_d12 += adj_d12_slot[I3S(k, jc, ic, ny + 1, nx + 1)];
        }
    }

    // 3. From adj_rhoavg_slot & adj_kavg_slot (jc in 0..ny, ic in 0..nx reading (jc+dj, ic+di) for dj,di in {-1,0})
    for (int jc_base = j0; jc_base <= j0 + 1; ++jc_base) {
        for (int jp = 0; jp < 2; ++jp) {
            int jc;
            if (jp == 0) {
                if (boundary_y) { if (jc_base < 0 || jc_base > ny) continue; jc = jc_base; }
                else { jc = PERIODIC(jc_base, ny); }
            } else {
                if (!boundary_y && PERIODIC(jc_base, ny) == 0) jc = ny;
                else continue;
            }
            for (int ic_base = i0; ic_base <= i0 + 1; ++ic_base) {
                for (int ip = 0; ip < 2; ++ip) {
                    int ic;
                    if (ip == 0) {
                        if (boundary_x) { if (ic_base < 0 || ic_base > nx) continue; ic = ic_base; }
                        else { ic = PERIODIC(ic_base, nx); }
                    } else {
                        if (!boundary_x && PERIODIC(ic_base, nx) == 0) ic = nx;
                        else continue;
                    }
                    int cnt = 0;
                    for (int dj = -1; dj <= 0; ++dj)
                        for (int di = -1; di <= 0; ++di)
                            if (sg_iy(q, jc + dj) == j0 && sg_ix(q, ic + di) == i0) cnt++;
                    if (cnt > 0) {
                        size_t sid = I3S(k, jc, ic, ny + 1, nx + 1);
                        g_rho += 0.25 * (double)cnt * adj_rhoavg_slot[sid];
                        g_km  += 0.25 * (double)cnt * adj_kavg_slot[sid];
                    }
                }
            }
        }
    }

    grad_dnorm[idx] += g_dn;
    grad_d12[idx]   += g_d12;
    grad_km[idx]    += g_km;
    adj_rho[idx]     = g_rho;
}

// --- wrf_smag_hd_u Stage 1 ---
extern "C" __global__
void wrf_smag_hd_u_bwd_stage1(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const real* __restrict__ d11,
    const real* __restrict__ d12,
    const double* __restrict__ cot_tend,     // (nz, ny, nx+1)
    double* __restrict__ cot_divh_u,         // (nz, ny, nx+1) -> cot_tend * G*tmpdz/dnw[k] * msf
    double* __restrict__ cot_t11_uavg_diff,  // (nz, ny, nx+1) -> cot on (tau11_uavg(k+1) - tau11_uavg(k))
    double* __restrict__ cot_t12_uavg_diff,  // (nz, ny, nx+1) -> cot on (tau12_uavg(k+1) - tau12_uavg(k))
    double* __restrict__ cot_zx_u,           // (nz, ny, nx+1)
    double* __restrict__ cot_zy_u,           // (nz, ny, nx+1)
    double* __restrict__ cot_tmpdz_u,        // (nz, ny, nx+1)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx + 1 || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t oid = I3S(k, j, i, ny, nx + 1);
    double ct = cot_tend[oid];

    int ic = sg_ix(q, i), im = sg_ix(q, i - 1);
    int iu = sg_iu(q, i), jj = sg_iy(q, j);
    double msf = (double)msfu[(size_t)jj * (nx + 1) + iu];
    double tmpdz = 0.5 * (1.0 / sg_rdzw(q, k, j, ic) + 1.0 / sg_rdzw(q, k, j, im));
    double zx_u = 0.5 * (sg_zx(q, k, j, i) + sg_zx(q, k + 1, j, i));
    double zy_u = 0.125 * (sg_zy(q,k,j,im)+sg_zy(q,k,j,ic)+sg_zy(q,k,j+1,im)+sg_zy(q,k,j+1,ic)
                         + sg_zy(q,k+1,j,im)+sg_zy(q,k+1,j,ic)+sg_zy(q,k+1,j+1,im)+sg_zy(q,k+1,j+1,ic));

    double divh = msf * q.rdx * (sg_tau11(q,km,d11,k,j,ic) - sg_tau11(q,km,d11,k,j,im))
                + msf * q.rdy * (sg_tau12(q,km,d12,k,j+1,i) - sg_tau12(q,km,d12,k,j,i));
    double dt11 = sg_tau11_uavg(q,km,d11,k+1,j,i) - sg_tau11_uavg(q,km,d11,k,j,i);
    double dt12 = sg_tau12_uavg(q,km,d12,k+1,j,i) - sg_tau12_uavg(q,km,d12,k,j,i);
    double divz = (msf * zx_u * dt11 + msf * zy_u * dt12) / tmpdz;

    // tend += (G * tmpdz / dnw[k]) * (divh - divz)
    // Note: (G * tmpdz / dnw[k]) * divz = (G / dnw[k]) * (msf*zx_u*dt11 + msf*zy_u*dt12) (independent of tmpdz!)
    double fac = SMAG_G * tmpdz / (double)dnw[k];
    double c_divh = ct * fac;
    double c_divz = -ct * fac;

    cot_divh_u[oid]        = c_divh * msf;
    cot_t11_uavg_diff[oid] = c_divz * (msf * zx_u / tmpdz);
    cot_t12_uavg_diff[oid] = c_divz * (msf * zy_u / tmpdz);
    cot_zx_u[oid]          = c_divz * (msf * dt11 / tmpdz);
    cot_zy_u[oid]          = c_divz * (msf * dt12 / tmpdz);
    // d/d(tmpdz) of [G*tmpdz/dnw*(divh - divz)]:
    //   G/dnw*(divh - divz) + G*tmpdz/dnw * (+divz / tmpdz) = G/dnw * divh!
    cot_tmpdz_u[oid]       = ct * (SMAG_G / (double)dnw[k]) * divh;
}

// --- wrf_smag_hd_u Stage 2: gather adj_tau11, adj_tau12_slot, adj_zx, adj_zy, adj_rdzw ---
extern "C" __global__
void wrf_smag_hd_u_bwd_stage2(
    SMAG_GRID_PARAMS,
    const double* __restrict__ cot_divh_u,
    const double* __restrict__ cot_t11_uavg_diff,
    const double* __restrict__ cot_t12_uavg_diff,
    const double* __restrict__ cot_zx_u,
    const double* __restrict__ cot_zy_u,
    const double* __restrict__ cot_tmpdz_u,
    double* __restrict__ adj_tau11,      // (nz, ny, nx)
    double* __restrict__ adj_tau12_slot, // (nz, ny+1, nx+1)
    double* __restrict__ adj_zx,         // (nz+1, ny, nx+1)
    double* __restrict__ adj_zy,         // (nz+1, ny+1, nx)
    double* __restrict__ adj_rdzw,       // (nz, ny, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. adj_tau11[k0, j0, i0] and adj_rdzw[k0, j0, i0] for k0 < nz, j0 < ny, i0 < nx
    if (k0 < nz && j0 < ny && i0 < nx) {
        double a_t11 = 0.0;
        double a_rdzw = 0.0;
        double rdzw_c = sg_rdzw(q, k0, j0, i0);
        double d_invr = -1.0 / (rdzw_c * rdzw_c);
        // Check face i in {i0, i0+1} (plus i=nx if !boundary_x && i0==0 or boundary_x && i0==nx-1)
        for (int io_base = i0; io_base <= i0 + 1; ++io_base) {
            for (int ip = 0; ip < 2; ++ip) {
                int io;
                if (ip == 0) {
                    if (boundary_x) { if (io_base < 0 || io_base > nx) continue; io = io_base; }
                    else { io = PERIODIC(io_base, nx); }
                } else {
                    if (!boundary_x && PERIODIC(io_base, nx) == 0) io = nx;
                    else continue;
                }
                int ic = sg_ix(q, io), im = sg_ix(q, io - 1);
                size_t oid = I3S(k0, j0, io, ny, nx + 1);
                if (ic == i0) a_t11 +=  q.rdx * cot_divh_u[oid];
                if (im == i0) a_t11 += -q.rdx * cot_divh_u[oid];
                int rcnt = (ic == i0 ? 1 : 0) + (im == i0 ? 1 : 0);
                if (rcnt > 0) a_rdzw += 0.5 * (double)rcnt * d_invr * cot_tmpdz_u[oid];

                // From tau11_uavg(kw, j0, io) where kw in {k0, k0+1} (and 1<=kw<=nz-1):
                if (rcnt > 0) {
                    // kw = k0 (weight fnm[k0]*0.5)
                    if (k0 >= 1 && k0 <= nz - 1) {
                        double c_uavg = cot_t11_uavg_diff[I3S(k0 - 1, j0, io, ny, nx + 1)]
                                      - cot_t11_uavg_diff[I3S(k0,     j0, io, ny, nx + 1)];
                        a_t11 += 0.5 * (double)rcnt * (double)fnm[k0] * c_uavg;
                    }
                    // kw = k0 + 1 (weight fnp[k0+1]*0.5)
                    if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                        double c_uavg = cot_t11_uavg_diff[I3S(k0,     j0, io, ny, nx + 1)]
                                      - cot_t11_uavg_diff[I3S(k0 + 1, j0, io, ny, nx + 1)];
                        a_t11 += 0.5 * (double)rcnt * (double)fnp[k0 + 1] * c_uavg;
                    }
                }
            }
        }
        adj_tau11[I3(k0, j0, i0, ny, nx)] = a_t11;
        adj_rdzw[I3(k0, j0, i0, ny, nx)]  = a_rdzw;
    }

    // 2. adj_tau12_slot[k0, j0, i0] for k0 < nz, j0 <= ny, i0 <= nx
    if (k0 < nz && j0 <= ny && i0 <= nx) {
        double a_t12 = 0.0;
        // Direct divh: cell (k0, j, i0) uses tau12(j+1, i0) - tau12(j, i0)
        if (j0 - 1 >= 0 && j0 - 1 < ny) a_t12 +=  q.rdy * cot_divh_u[I3S(k0, j0 - 1, i0, ny, nx + 1)];
        if (j0 >= 0 && j0 < ny)         a_t12 += -q.rdy * cot_divh_u[I3S(k0, j0,     i0, ny, nx + 1)];
        // From tau12_uavg(kw, jo, i0): jo in {j0-1, j0} within [0..ny-1]
        for (int jo = j0 - 1; jo <= j0; ++jo) {
            if (jo < 0 || jo >= ny) continue;
            if (k0 >= 1 && k0 <= nz - 1) {
                double c_uavg = cot_t12_uavg_diff[I3S(k0 - 1, jo, i0, ny, nx + 1)]
                              - cot_t12_uavg_diff[I3S(k0,     jo, i0, ny, nx + 1)];
                a_t12 += 0.5 * (double)fnm[k0] * c_uavg;
            }
            if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                double c_uavg = cot_t12_uavg_diff[I3S(k0,     jo, i0, ny, nx + 1)]
                              - cot_t12_uavg_diff[I3S(k0 + 1, jo, i0, ny, nx + 1)];
                a_t12 += 0.5 * (double)fnp[k0 + 1] * c_uavg;
            }
        }
        adj_tau12_slot[I3S(k0, j0, i0, ny + 1, nx + 1)] = a_t12;
    }

    // 3. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double a = 0.0;
        if (k0 - 1 >= 0 && k0 - 1 < nz) a += 0.5 * cot_zx_u[I3S(k0 - 1, j0, i0, ny, nx + 1)];
        if (k0 >= 0 && k0 < nz)         a += 0.5 * cot_zx_u[I3S(k0,     j0, i0, ny, nx + 1)];
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = a;
    }

    // 4. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double a = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            for (int dj = -1; dj <= 0; ++dj) {
                int jo = j0 + dj;
                if (jo < 0 || jo >= ny) continue;
                for (int io_base = i0; io_base <= i0 + 1; ++io_base) {
                    for (int ip = 0; ip < 2; ++ip) {
                        int io;
                        if (ip == 0) {
                            if (boundary_x) { if (io_base < 0 || io_base > nx) continue; io = io_base; }
                            else { io = PERIODIC(io_base, nx); }
                        } else {
                            if (!boundary_x && PERIODIC(io_base, nx) == 0) io = nx;
                            else continue;
                        }
                        int cnt = (sg_ix(q, io) == i0 ? 1 : 0) + (sg_ix(q, io - 1) == i0 ? 1 : 0);
                        if (cnt > 0) a += 0.125 * (double)cnt * cot_zy_u[I3S(ko, jo, io, ny, nx + 1)];
                    }
                }
            }
        }
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = a;
    }
}

// --- wrf_smag_hd_v Stage 1 ---
extern "C" __global__
void wrf_smag_hd_v_bwd_stage1(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const real* __restrict__ d22,
    const real* __restrict__ d12,
    const double* __restrict__ cot_tend,     // (nz, ny+1, nx)
    double* __restrict__ cot_divh_v,         // (nz, ny+1, nx)
    double* __restrict__ cot_t22_vavg_diff,  // (nz, ny+1, nx)
    double* __restrict__ cot_t12_vavg_diff,  // (nz, ny+1, nx)
    double* __restrict__ cot_zx_v,           // (nz, ny+1, nx)
    double* __restrict__ cot_zy_v,           // (nz, ny+1, nx)
    double* __restrict__ cot_tmpdz_v,        // (nz, ny+1, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny + 1 || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t oid = I3S(k, j, i, ny + 1, nx);
    double ct = cot_tend[oid];

    int jc = sg_iy(q, j), jm = sg_iy(q, j - 1);
    int jv = sg_jv(q, j), ii = sg_ix(q, i);
    double msf = (double)msfv[(size_t)jv * nx + ii];
    double tmpdz = 0.5 * (1.0 / sg_rdzw(q, k, jc, i) + 1.0 / sg_rdzw(q, k, jm, i));
    double zx_v = 0.125 * (sg_zx(q,k,jc,i)+sg_zx(q,k,jc,i+1)+sg_zx(q,k,jm,i)+sg_zx(q,k,jm,i+1)
                         + sg_zx(q,k+1,jc,i)+sg_zx(q,k+1,jc,i+1)+sg_zx(q,k+1,jm,i)+sg_zx(q,k+1,jm,i+1));
    double zy_v = 0.5 * (sg_zy(q, k, j, i) + sg_zy(q, k + 1, j, i));

    double divh = msf * q.rdy * (sg_tau22(q,km,d22,k,jc,i) - sg_tau22(q,km,d22,k,jm,i))
                + msf * q.rdx * (sg_tau12(q,km,d12,k,j,i+1) - sg_tau12(q,km,d12,k,j,i));
    double dt12 = sg_tau12_vavg(q,km,d12,k+1,j,i) - sg_tau12_vavg(q,km,d12,k,j,i);
    double dt22 = sg_tau22_vavg(q,km,d22,k+1,j,i) - sg_tau22_vavg(q,km,d22,k,j,i);

    double fac = SMAG_G * tmpdz / (double)dnw[k];
    double c_divh = ct * fac;
    double c_divz = -ct * fac;

    cot_divh_v[oid]        = c_divh * msf;
    cot_t12_vavg_diff[oid] = c_divz * (msf * zx_v / tmpdz);
    cot_t22_vavg_diff[oid] = c_divz * (msf * zy_v / tmpdz);
    cot_zx_v[oid]          = c_divz * (msf * dt12 / tmpdz);
    cot_zy_v[oid]          = c_divz * (msf * dt22 / tmpdz);
    cot_tmpdz_v[oid]       = ct * (SMAG_G / (double)dnw[k]) * divh;
}

// --- wrf_smag_hd_v Stage 2 ---
extern "C" __global__
void wrf_smag_hd_v_bwd_stage2(
    SMAG_GRID_PARAMS,
    const double* __restrict__ cot_divh_v,
    const double* __restrict__ cot_t22_vavg_diff,
    const double* __restrict__ cot_t12_vavg_diff,
    const double* __restrict__ cot_zx_v,
    const double* __restrict__ cot_zy_v,
    const double* __restrict__ cot_tmpdz_v,
    double* __restrict__ adj_tau22,      // (nz, ny, nx)
    double* __restrict__ adj_tau12_slot, // (nz, ny+1, nx+1)
    double* __restrict__ adj_zx,         // (nz+1, ny, nx+1)
    double* __restrict__ adj_zy,         // (nz+1, ny+1, nx)
    double* __restrict__ adj_rdzw,       // (nz, ny, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. adj_tau22[k0, j0, i0] & adj_rdzw[k0, j0, i0]
    if (k0 < nz && j0 < ny && i0 < nx) {
        double a_t22 = 0.0, a_rdzw = 0.0;
        double rdzw_c = sg_rdzw(q, k0, j0, i0);
        double d_invr = -1.0 / (rdzw_c * rdzw_c);
        for (int jo_base = j0; jo_base <= j0 + 1; ++jo_base) {
            for (int jp = 0; jp < 2; ++jp) {
                int jo;
                if (jp == 0) {
                    if (boundary_y) { if (jo_base < 0 || jo_base > ny) continue; jo = jo_base; }
                    else { jo = PERIODIC(jo_base, ny); }
                } else {
                    if (!boundary_y && PERIODIC(jo_base, ny) == 0) jo = ny;
                    else continue;
                }
                int jc = sg_iy(q, jo), jm = sg_iy(q, jo - 1);
                size_t oid = I3S(k0, jo, i0, ny + 1, nx);
                if (jc == j0) a_t22 +=  q.rdy * cot_divh_v[oid];
                if (jm == j0) a_t22 += -q.rdy * cot_divh_v[oid];
                int rcnt = (jc == j0 ? 1 : 0) + (jm == j0 ? 1 : 0);
                if (rcnt > 0) {
                    a_rdzw += 0.5 * (double)rcnt * d_invr * cot_tmpdz_v[oid];
                    if (k0 >= 1 && k0 <= nz - 1) {
                        double c_vavg = cot_t22_vavg_diff[I3S(k0 - 1, jo, i0, ny + 1, nx)]
                                      - cot_t22_vavg_diff[I3S(k0,     jo, i0, ny + 1, nx)];
                        a_t22 += 0.5 * (double)rcnt * (double)fnm[k0] * c_vavg;
                    }
                    if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                        double c_vavg = cot_t22_vavg_diff[I3S(k0,     jo, i0, ny + 1, nx)]
                                      - cot_t22_vavg_diff[I3S(k0 + 1, jo, i0, ny + 1, nx)];
                        a_t22 += 0.5 * (double)rcnt * (double)fnp[k0 + 1] * c_vavg;
                    }
                }
            }
        }
        adj_tau22[I3(k0, j0, i0, ny, nx)] = a_t22;
        adj_rdzw[I3(k0, j0, i0, ny, nx)]  = a_rdzw;
    }

    // 2. adj_tau12_slot[k0, j0, i0]
    if (k0 < nz && j0 <= ny && i0 <= nx) {
        double a_t12 = 0.0;
        if (i0 - 1 >= 0 && i0 - 1 < nx) a_t12 +=  q.rdx * cot_divh_v[I3S(k0, j0, i0 - 1, ny + 1, nx)];
        if (i0 >= 0 && i0 < nx)         a_t12 += -q.rdx * cot_divh_v[I3S(k0, j0, i0,     ny + 1, nx)];
        for (int io = i0 - 1; io <= i0; ++io) {
            if (io < 0 || io >= nx) continue;
            if (k0 >= 1 && k0 <= nz - 1) {
                double c_vavg = cot_t12_vavg_diff[I3S(k0 - 1, j0, io, ny + 1, nx)]
                              - cot_t12_vavg_diff[I3S(k0,     j0, io, ny + 1, nx)];
                a_t12 += 0.5 * (double)fnm[k0] * c_vavg;
            }
            if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                double c_vavg = cot_t12_vavg_diff[I3S(k0,     j0, io, ny + 1, nx)]
                              - cot_t12_vavg_diff[I3S(k0 + 1, j0, io, ny + 1, nx)];
                a_t12 += 0.5 * (double)fnp[k0 + 1] * c_vavg;
            }
        }
        adj_tau12_slot[I3S(k0, j0, i0, ny + 1, nx + 1)] = a_t12;
    }

    // 3. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double a = 0.0;
        if (k0 - 1 >= 0 && k0 - 1 < nz) a += 0.5 * cot_zy_v[I3S(k0 - 1, j0, i0, ny + 1, nx)];
        if (k0 >= 0 && k0 < nz)         a += 0.5 * cot_zy_v[I3S(k0,     j0, i0, ny + 1, nx)];
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = a;
    }

    // 4. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double a = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            for (int di = -1; di <= 0; ++di) {
                int io = i0 + di;
                if (io < 0 || io >= nx) continue;
                for (int jo_base = j0; jo_base <= j0 + 1; ++jo_base) {
                    for (int jp = 0; jp < 2; ++jp) {
                        int jo;
                        if (jp == 0) {
                            if (boundary_y) { if (jo_base < 0 || jo_base > ny) continue; jo = jo_base; }
                            else { jo = PERIODIC(jo_base, ny); }
                        } else {
                            if (!boundary_y && PERIODIC(jo_base, ny) == 0) jo = ny;
                            else continue;
                        }
                        int cnt = (sg_iy(q, jo) == j0 ? 1 : 0) + (sg_iy(q, jo - 1) == j0 ? 1 : 0);
                        if (cnt > 0) a += 0.125 * (double)cnt * cot_zx_v[I3S(ko, jo, io, ny + 1, nx)];
                    }
                }
            }
        }
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = a;
    }
}

// --- JVP for wrf_smag_hd_u and wrf_smag_hd_v ---
extern "C" __global__
void wrf_smag_hd_u_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ dphp, const double* __restrict__ dalt, const double* __restrict__ dqv,
    const real* __restrict__ km, const double* __restrict__ dkm,
    const real* __restrict__ d11, const double* __restrict__ dd11,
    const real* __restrict__ d12, const double* __restrict__ dd12,
    const double* __restrict__ dtend_in, double* __restrict__ dtend_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx + 1 || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;

    auto t11 = [&](int kk, int jj, int ii) -> D2 {
        return -d2_rho(q,dalt,dqv,kk,jj,ii) * d2_arr(q,km,dkm,kk,jj,ii) * d2_arr(q,d11,dd11,kk,jj,ii);
    };
    auto t12 = [&](int kk, int jj, int ii) -> D2 {
        D2 ra = 0.25*(d2_rho(q,dalt,dqv,kk,jj,ii)+d2_rho(q,dalt,dqv,kk,jj,ii-1)+d2_rho(q,dalt,dqv,kk,jj-1,ii-1)+d2_rho(q,dalt,dqv,kk,jj-1,ii));
        D2 ka = 0.25*(d2_arr(q,km,dkm,kk,jj,ii)+d2_arr(q,km,dkm,kk,jj,ii-1)+d2_arr(q,km,dkm,kk,jj-1,ii-1)+d2_arr(q,km,dkm,kk,jj-1,ii));
        return -ra * ka * d2_arr(q,d12,dd12,kk,jj,ii);
    };
    auto t11_ua = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(t11(kw,jj,ii-1)+t11(kw,jj,ii)) + (double)fnp[kw]*(t11(kw-1,jj,ii-1)+t11(kw-1,jj,ii)));
    };
    auto t12_ua = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(t12(kw,jj+1,ii)+t12(kw,jj,ii)) + (double)fnp[kw]*(t12(kw-1,jj+1,ii)+t12(kw-1,jj,ii)));
    };

    int ic = sg_ix(q, i), im = sg_ix(q, i - 1), iu = sg_iu(q, i), jj = sg_iy(q, j);
    double msf = (double)msfu[(size_t)jj*(nx+1)+iu];
    D2 tmpdz = 0.5 * (1.0 / d2_rdzw(q,dphp,k,j,ic) + 1.0 / d2_rdzw(q,dphp,k,j,im));
    D2 zx_u = 0.5 * (d2_zx(q,dphp,k,j,i) + d2_zx(q,dphp,k+1,j,i));
    D2 zy_u = 0.125 * (d2_zy(q,dphp,k,j,im)+d2_zy(q,dphp,k,j,ic)+d2_zy(q,dphp,k,j+1,im)+d2_zy(q,dphp,k,j+1,ic)
                     + d2_zy(q,dphp,k+1,j,im)+d2_zy(q,dphp,k+1,j,ic)+d2_zy(q,dphp,k+1,j+1,im)+d2_zy(q,dphp,k+1,j+1,ic));
    D2 divh = (msf*q.rdx)*(t11(k,j,ic)-t11(k,j,im)) + (msf*q.rdy)*(t12(k,j+1,i)-t12(k,j,i));
    D2 divz = (msf*zx_u*(t11_ua(k+1,j,i)-t11_ua(k,j,i)) + msf*zy_u*(t12_ua(k+1,j,i)-t12_ua(k,j,i))) / tmpdz;
    D2 inc = (SMAG_G / (double)dnw[k]) * tmpdz * (divh - divz);
    size_t oid = I3S(k, j, i, ny, nx + 1);
    dtend_out[oid] = (dtend_in ? dtend_in[oid] : 0.0) + inc.d;
}

extern "C" __global__
void wrf_smag_hd_v_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ dphp, const double* __restrict__ dalt, const double* __restrict__ dqv,
    const real* __restrict__ km, const double* __restrict__ dkm,
    const real* __restrict__ d22, const double* __restrict__ dd22,
    const real* __restrict__ d12, const double* __restrict__ dd12,
    const double* __restrict__ dtend_in, double* __restrict__ dtend_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny + 1 || k >= nz) return;
    MAKE_SMAG_GRID;

    auto t22 = [&](int kk, int jj, int ii) -> D2 {
        return -d2_rho(q,dalt,dqv,kk,jj,ii) * d2_arr(q,km,dkm,kk,jj,ii) * d2_arr(q,d22,dd22,kk,jj,ii);
    };
    auto t12 = [&](int kk, int jj, int ii) -> D2 {
        D2 ra = 0.25*(d2_rho(q,dalt,dqv,kk,jj,ii)+d2_rho(q,dalt,dqv,kk,jj,ii-1)+d2_rho(q,dalt,dqv,kk,jj-1,ii-1)+d2_rho(q,dalt,dqv,kk,jj-1,ii));
        D2 ka = 0.25*(d2_arr(q,km,dkm,kk,jj,ii)+d2_arr(q,km,dkm,kk,jj,ii-1)+d2_arr(q,km,dkm,kk,jj-1,ii-1)+d2_arr(q,km,dkm,kk,jj-1,ii));
        return -ra * ka * d2_arr(q,d12,dd12,kk,jj,ii);
    };
    auto t12_va = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(t12(kw,jj,ii+1)+t12(kw,jj,ii)) + (double)fnp[kw]*(t12(kw-1,jj,ii+1)+t12(kw-1,jj,ii)));
    };
    auto t22_va = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(t22(kw,jj-1,ii)+t22(kw,jj,ii)) + (double)fnp[kw]*(t22(kw-1,jj-1,ii)+t22(kw-1,jj,ii)));
    };

    int jc = sg_iy(q, j), jm = sg_iy(q, j - 1), jv = sg_jv(q, j), ii = sg_ix(q, i);
    double msf = (double)msfv[(size_t)jv*nx+ii];
    D2 tmpdz = 0.5 * (1.0 / d2_rdzw(q,dphp,k,jc,i) + 1.0 / d2_rdzw(q,dphp,k,jm,i));
    D2 zx_v = 0.125 * (d2_zx(q,dphp,k,jc,i)+d2_zx(q,dphp,k,jc,i+1)+d2_zx(q,dphp,k,jm,i)+d2_zx(q,dphp,k,jm,i+1)
                     + d2_zx(q,dphp,k+1,jc,i)+d2_zx(q,dphp,k+1,jc,i+1)+d2_zx(q,dphp,k+1,jm,i)+d2_zx(q,dphp,k+1,jm,i+1));
    D2 zy_v = 0.5 * (d2_zy(q,dphp,k,j,i) + d2_zy(q,dphp,k+1,j,i));
    D2 divh = (msf*q.rdy)*(t22(k,jc,i)-t22(k,jm,i)) + (msf*q.rdx)*(t12(k,j,i+1)-t12(k,j,i));
    D2 divz = (msf*zx_v*(t12_va(k+1,j,i)-t12_va(k,j,i)) + msf*zy_v*(t22_va(k+1,j,i)-t22_va(k,j,i))) / tmpdz;
    D2 inc = (SMAG_G / (double)dnw[k]) * tmpdz * (divh - divz);
    size_t oid = I3S(k, j, i, ny + 1, nx);
    dtend_out[oid] = (dtend_in ? dtend_in[oid] : 0.0) + inc.d;
}

// ============================================================================
// KERNEL 6: wrf_smag_hd_w (backward & JVP)

extern "C" __global__
void wrf_smag_hd_w_pre_tau(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    double* __restrict__ tau13_buf, // (nz+1, ny, nx+1)
    double* __restrict__ tau23_buf, // (nz+1, ny+1, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (kw >= nz + 1) return;
    MAKE_SMAG_GRID;
    if (j < ny && i <= nx) {
        tau13_buf[I3S(kw, j, i, ny, nx + 1)] = sg_tau13(q, km, kw, j, i);
    }
    if (j <= ny && i < nx) {
        tau23_buf[I3S(kw, j, i, ny + 1, nx)] = sg_tau23(q, km, kw, j, i);
    }
}

extern "C" __global__
void wrf_smag_hd_w_bwd_stage1_pretau(
    SMAG_GRID_PARAMS,
    const double* __restrict__ tau13_buf, // (nz+1, ny, nx+1)
    const double* __restrict__ tau23_buf, // (nz+1, ny+1, nx)
    const double* __restrict__ cot_tend,  // (nz+1, ny, nx)
    double* __restrict__ cot_divh_w,
    double* __restrict__ cot_t13_mdiff,
    double* __restrict__ cot_t23_mdiff,
    double* __restrict__ cot_zx_w,
    double* __restrict__ cot_zy_w,
    double* __restrict__ adj_rdz_direct,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1) return;
    size_t idx = I3(kw, j, i, ny, nx);
    double ct = cot_tend[idx];
    if (kw == 0 || kw == nz || ct == 0.0) {
        cot_divh_w[idx] = 0.0; cot_t13_mdiff[idx] = 0.0; cot_t23_mdiff[idx] = 0.0;
        cot_zx_w[idx] = 0.0; cot_zy_w[idx] = 0.0; adj_rdz_direct[idx] = 0.0;
        return;
    }
    MAKE_SMAG_GRID;
    double map = (double)msft[(size_t)j * nx + i];
    double zx_w = 0.5 * (sg_zx(q, kw, j, i) + sg_zx(q, kw, j, i + 1));
    double zy_w = 0.5 * (sg_zy(q, kw, j, i) + sg_zy(q, kw, j + 1, i));
    double rz = sg_rdz(q, kw, j, i);

    double t13_l = tau13_buf[I3S(kw, j, i,     ny, nx + 1)];
    double t13_r = tau13_buf[I3S(kw, j, i + 1, ny, nx + 1)];
    double t23_s = tau23_buf[I3S(kw, j,     i, ny + 1, nx)];
    double t23_n = tau23_buf[I3S(kw, j + 1, i, ny + 1, nx)];

    double divh = map * q.rdx * (t13_r - t13_l) + map * q.rdy * (t23_n - t23_s);

    // mavg(kw) - mavg(kw-1) = 0.25*(t(kw+1,l)+t(kw+1,r) - t(kw-1,l)-t(kw-1,r))
    // (the kw terms cancel algebraically! Keep exact 0.25*(mavg(kw) - mavg(kw-1)) for FP64 match)
    double t13_m1 = 0.25 * (t13_l + t13_r + tau13_buf[I3S(kw + 1, j, i, ny, nx + 1)] + tau13_buf[I3S(kw + 1, j, i + 1, ny, nx + 1)]);
    double t13_m0 = 0.25 * (tau13_buf[I3S(kw - 1, j, i, ny, nx + 1)] + tau13_buf[I3S(kw - 1, j, i + 1, ny, nx + 1)] + t13_l + t13_r);
    double dt13 = t13_m1 - t13_m0;

    double t23_m1 = 0.25 * (t23_s + t23_n + tau23_buf[I3S(kw + 1, j, i, ny + 1, nx)] + tau23_buf[I3S(kw + 1, j + 1, i, ny + 1, nx)]);
    double t23_m0 = 0.25 * (tau23_buf[I3S(kw - 1, j, i, ny + 1, nx)] + tau23_buf[I3S(kw - 1, j + 1, i, ny + 1, nx)] + t23_s + t23_n);
    double dt23 = t23_m1 - t23_m0;

    double g_dn = SMAG_G / (double)dn[kw];
    double inv_rz = 1.0 / rz;
    cot_divh_w[idx]     = ct * (g_dn * inv_rz) * map;
    cot_t13_mdiff[idx]  = -ct * g_dn * map * zx_w;
    cot_t23_mdiff[idx]  = -ct * g_dn * map * zy_w;
    cot_zx_w[idx]       = -ct * g_dn * map * dt13;
    cot_zy_w[idx]       = -ct * g_dn * map * dt23;
    adj_rdz_direct[idx] = ct * (-g_dn * inv_rz * inv_rz) * divh;
}

// ============================================================================
extern "C" __global__
void wrf_smag_hd_w_bwd_stage1(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const double* __restrict__ cot_tend, // (nz+1, ny, nx)
    double* __restrict__ cot_divh_w,     // (nz+1, ny, nx) -> cot_divh * map
    double* __restrict__ cot_t13_mdiff,  // (nz+1, ny, nx) -> cot on (tau13_mavg(kw) - tau13_mavg(kw-1))
    double* __restrict__ cot_t23_mdiff,  // (nz+1, ny, nx) -> cot on (tau23_mavg(kw) - tau23_mavg(kw-1))
    double* __restrict__ cot_zx_w,       // (nz+1, ny, nx)
    double* __restrict__ cot_zy_w,       // (nz+1, ny, nx)
    double* __restrict__ adj_rdz_direct, // (nz+1, ny, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1) return;
    size_t idx = I3(kw, j, i, ny, nx);
    if (kw == 0 || kw == nz) {
        cot_divh_w[idx] = 0.0; cot_t13_mdiff[idx] = 0.0; cot_t23_mdiff[idx] = 0.0;
        cot_zx_w[idx] = 0.0; cot_zy_w[idx] = 0.0; adj_rdz_direct[idx] = 0.0;
        return;
    }
    MAKE_SMAG_GRID;
    double ct = cot_tend[idx];
    double map = (double)msft[(size_t)j * nx + i];
    double zx_w = 0.5 * (sg_zx(q, kw, j, i) + sg_zx(q, kw, j, i + 1));
    double zy_w = 0.5 * (sg_zy(q, kw, j, i) + sg_zy(q, kw, j + 1, i));
    double rz = sg_rdz(q, kw, j, i);
    double divh = map * q.rdx * (sg_tau13(q,km,kw,j,i+1) - sg_tau13(q,km,kw,j,i))
                + map * q.rdy * (sg_tau23(q,km,kw,j+1,i) - sg_tau23(q,km,kw,j,i));
    double dt13 = sg_tau13_mavg(q,km,kw,j,i) - sg_tau13_mavg(q,km,kw-1,j,i);
    double dt23 = sg_tau23_mavg(q,km,kw,j,i) - sg_tau23_mavg(q,km,kw-1,j,i);

    // tend += G / (dn[kw] * rz) * divh - (G / dn[kw]) * map * (zx_w*dt13 + zy_w*dt23)
    double g_dn = SMAG_G / (double)dn[kw];
    cot_divh_w[idx]     = ct * (g_dn / rz) * map;
    cot_t13_mdiff[idx]  = -ct * g_dn * map * zx_w;
    cot_t23_mdiff[idx]  = -ct * g_dn * map * zy_w;
    cot_zx_w[idx]       = -ct * g_dn * map * dt13;
    cot_zy_w[idx]       = -ct * g_dn * map * dt23;
    adj_rdz_direct[idx] = ct * (-g_dn / (rz * rz)) * divh;
}

// Stage 2: gather adj_tau13, adj_tau23 -> adj_def13/23, adj_rhoavg13/23, adj_kavg13/23
extern "C" __global__
void wrf_smag_hd_w_bwd_stage2(
    SMAG_GRID_PARAMS,
    const real* __restrict__ km,
    const double* __restrict__ cot_divh_w,
    const double* __restrict__ cot_t13_mdiff,
    const double* __restrict__ cot_t23_mdiff,
    double* __restrict__ adj_def13,    // (nz+1, ny, nx+1)
    double* __restrict__ adj_ravg13,   // (nz+1, ny, nx+1)
    double* __restrict__ adj_kavg13,   // (nz+1, ny, nx+1)
    double* __restrict__ adj_def23,    // (nz+1, ny+1, nx)
    double* __restrict__ adj_ravg23,   // (nz+1, ny+1, nx)
    double* __restrict__ adj_kavg23,   // (nz+1, ny+1, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (kw >= nz + 1) return;
    MAKE_SMAG_GRID;

    // --- tau13(kw, j0, i0) for j0 < ny, i0 <= nx ---
    if (j0 < ny && i0 <= nx) {
        size_t s13 = I3S(kw, j0, i0, ny, nx + 1);
        if (kw <= 0 || kw >= nz) {
            adj_def13[s13] = 0.0; adj_ravg13[s13] = 0.0; adj_kavg13[s13] = 0.0;
        } else {
            double at13 = 0.0;
            // divh: cell (kw, j0, io) uses tau13(kw, j0, io+1) - tau13(kw, j0, io)
            if (i0 - 1 >= 0 && i0 - 1 < nx) at13 +=  q.rdx * cot_divh_w[I3(kw, j0, i0 - 1, ny, nx)];
            if (i0 >= 0 && i0 < nx)         at13 += -q.rdx * cot_divh_w[I3(kw, j0, i0,     ny, nx)];
            // tau13_mavg(km, j0, io) = 0.25*(tau13(km,i)+tau13(km,i+1)+tau13(km+1,i)+tau13(km+1,i+1))
            // Cell (kout, j0, io) uses mavg(kout) - mavg(kout-1)
            // So tau13(kw, j0, i0) contributes to mavg(kw) (weight 0.25) and mavg(kw-1) (weight 0.25)
            // For each io in {i0-1, i0} within [0..nx-1]:
            //   cot_mavg(m) = cot_t13_mdiff(m) - cot_t13_mdiff(m+1)
            for (int io = i0 - 1; io <= i0; ++io) {
                if (io < 0 || io >= nx) continue;
                // m = kw: kout = kw (+1) and kout = kw + 1 (-1)
                double cm_kw   = cot_t13_mdiff[I3(kw, j0, io, ny, nx)]
                               - (kw + 1 <= nz ? cot_t13_mdiff[I3(kw + 1, j0, io, ny, nx)] : 0.0);
                // m = kw - 1: kout = kw - 1 (+1) and kout = kw (-1)
                double cm_kwm1 = (kw - 1 >= 0 ? cot_t13_mdiff[I3(kw - 1, j0, io, ny, nx)] : 0.0)
                               - cot_t13_mdiff[I3(kw, j0, io, ny, nx)];
                at13 += 0.25 * (cm_kw + cm_kwm1);
            }
            double rhoavg = 0.5*((double)fnm[kw]*(sg_rho(q,kw,j0,i0-1)+sg_rho(q,kw,j0,i0))
                               + (double)fnp[kw]*(sg_rho(q,kw-1,j0,i0-1)+sg_rho(q,kw-1,j0,i0)));
            double kavg   = 0.5*((double)fnm[kw]*(sg_k(q,km,kw,j0,i0-1)+sg_k(q,km,kw,j0,i0))
                               + (double)fnp[kw]*(sg_k(q,km,kw-1,j0,i0-1)+sg_k(q,km,kw-1,j0,i0)));
            double defv   = sg_defor13(q, kw, j0, i0);
            adj_def13[s13]  = at13 * (-rhoavg * kavg);
            adj_ravg13[s13] = at13 * (-kavg * defv);
            adj_kavg13[s13] = at13 * (-rhoavg * defv);
        }
    }

    // --- tau23(kw, j0, i0) for j0 <= ny, i0 < nx ---
    if (j0 <= ny && i0 < nx) {
        size_t s23 = I3S(kw, j0, i0, ny + 1, nx);
        if (kw <= 0 || kw >= nz) {
            adj_def23[s23] = 0.0; adj_ravg23[s23] = 0.0; adj_kavg23[s23] = 0.0;
        } else {
            double at23 = 0.0;
            if (j0 - 1 >= 0 && j0 - 1 < ny) at23 +=  q.rdy * cot_divh_w[I3(kw, j0 - 1, i0, ny, nx)];
            if (j0 >= 0 && j0 < ny)         at23 += -q.rdy * cot_divh_w[I3(kw, j0,     i0, ny, nx)];
            for (int jo = j0 - 1; jo <= j0; ++jo) {
                if (jo < 0 || jo >= ny) continue;
                double cm_kw   = cot_t23_mdiff[I3(kw, jo, i0, ny, nx)]
                               - (kw + 1 <= nz ? cot_t23_mdiff[I3(kw + 1, jo, i0, ny, nx)] : 0.0);
                double cm_kwm1 = (kw - 1 >= 0 ? cot_t23_mdiff[I3(kw - 1, jo, i0, ny, nx)] : 0.0)
                               - cot_t23_mdiff[I3(kw, jo, i0, ny, nx)];
                at23 += 0.25 * (cm_kw + cm_kwm1);
            }
            double rhoavg = 0.5*((double)fnm[kw]*(sg_rho(q,kw,j0-1,i0)+sg_rho(q,kw,j0,i0))
                               + (double)fnp[kw]*(sg_rho(q,kw-1,j0-1,i0)+sg_rho(q,kw-1,j0,i0)));
            double kavg   = 0.5*((double)fnm[kw]*(sg_k(q,km,kw,j0-1,i0)+sg_k(q,km,kw,j0,i0))
                               + (double)fnp[kw]*(sg_k(q,km,kw-1,j0-1,i0)+sg_k(q,km,kw-1,j0,i0)));
            double defv   = sg_defor23(q, kw, j0, i0);
            adj_def23[s23]  = at23 * (-rhoavg * kavg);
            adj_ravg23[s23] = at23 * (-kavg * defv);
            adj_kavg23[s23] = at23 * (-rhoavg * defv);
        }
    }
}

// Fold boundary clamps of defor13/23 and compute per-face intermediate cotangents
extern "C" __global__
void wrf_smag_hd_w_bwd_stage3_def(
    SMAG_GRID_PARAMS,
    const double* __restrict__ adj_def13, // (nz+1, ny, nx+1)
    const double* __restrict__ adj_def23, // (nz+1, ny+1, nx)
    double* __restrict__ c13_eff,         // (nz+1, ny, nx+1) folded adj_def13
    double* __restrict__ c13_rz,          // (nz+1, ny, nx+1)
    double* __restrict__ c13_zx,          // (nz+1, ny, nx+1)
    double* __restrict__ c13_wavg,        // (nz+1, ny, nx+1) -> cot on (w_xavg(kw) - w_xavg(kw-1))
    double* __restrict__ c13_what,        // (nz+1, ny, nx+1) -> cot on (what(kw,j,i) - what(kw,j,i-1))
    double* __restrict__ c23_eff,         // (nz+1, ny+1, nx) folded adj_def23
    double* __restrict__ c23_rz,          // (nz+1, ny+1, nx)
    double* __restrict__ c23_zy,          // (nz+1, ny+1, nx)
    double* __restrict__ c23_wavg,        // (nz+1, ny+1, nx)
    double* __restrict__ c23_what,        // (nz+1, ny+1, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (kw >= nz + 1) return;
    MAKE_SMAG_GRID;

    // --- defor13 (j < ny, i <= nx) ---
    if (j < ny && i <= nx) {
        size_t s13 = I3S(kw, j, i, ny, nx + 1);
        double c = 0.0;
        if (kw > 0 && kw < nz) {
            bool skip = (boundary_x && nx > 1 && (i == 0 || i == nx))
                     || (boundary_y && ny > 1 && j == 0);
            if (!skip) {
                int i_list[2] = {i, -1}, ni = 1;
                if (boundary_x && nx > 1 && i == 1)      { i_list[1] = 0;  ni = 2; }
                if (boundary_x && nx > 1 && i == nx - 1) { i_list[1] = nx; ni = 2; }
                int j_list[2] = {j, -1}, nj = 1;
                if (boundary_y && ny > 1 && j == 1)      { j_list[1] = 0;  nj = 2; }
                for (int jj = 0; jj < nj; ++jj)
                    for (int ii = 0; ii < ni; ++ii)
                        c += adj_def13[I3S(kw, j_list[jj], i_list[ii], ny, nx + 1)];
            }
        }
        c13_eff[s13] = c;
        if (c == 0.0) {
            c13_rz[s13] = 0.0; c13_zx[s13] = 0.0; c13_wavg[s13] = 0.0; c13_what[s13] = 0.0;
        } else {
            int jj = sg_iy(q, j), iu = sg_iu(q, i);
            double msf2 = (double)msfu[(size_t)jj*(nx+1)+iu];
            msf2 = msf2 * msf2;
            double rz = 0.5 * (sg_rdz(q,kw,j,i) + sg_rdz(q,kw,j,i-1));
            double dwavg = sg_w_xavg(q,kw,j,i) - sg_w_xavg(q,kw-1,j,i);
            double zxv = sg_zx(q,kw,j,i);
            double du = (double)u[I3S(kw,jj,iu,ny,nx+1)] - (double)u[I3S(kw-1,jj,iu,ny,nx+1)];
            c13_what[s13] = c * msf2 * q.rdx;
            c13_wavg[s13] = -c * msf2 * zxv * rz;
            c13_zx[s13]   = -c * msf2 * dwavg * rz;
            c13_rz[s13]   = c * (du - msf2 * dwavg * zxv);
        }
    }

    // --- defor23 (j <= ny, i < nx) ---
    if (j <= ny && i < nx) {
        size_t s23 = I3S(kw, j, i, ny + 1, nx);
        double c = 0.0;
        if (kw > 0 && kw < nz) {
            bool skip = (boundary_x && nx > 1 && i == 0)
                     || (boundary_y && ny > 1 && (j == 0 || j == ny));
            if (!skip) {
                int i_list[2] = {i, -1}, ni = 1;
                if (boundary_x && nx > 1 && i == 1)      { i_list[1] = 0;  ni = 2; }
                int j_list[2] = {j, -1}, nj = 1;
                if (boundary_y && ny > 1 && j == 1)      { j_list[1] = 0;  nj = 2; }
                if (boundary_y && ny > 1 && j == ny - 1) { j_list[1] = ny; nj = 2; }
                for (int jj = 0; jj < nj; ++jj)
                    for (int ii = 0; ii < ni; ++ii)
                        c += adj_def23[I3S(kw, j_list[jj], i_list[ii], ny + 1, nx)];
            }
        }
        c23_eff[s23] = c;
        if (c == 0.0) {
            c23_rz[s23] = 0.0; c23_zy[s23] = 0.0; c23_wavg[s23] = 0.0; c23_what[s23] = 0.0;
        } else {
            int jv = sg_jv(q, j), ii = sg_ix(q, i);
            double msf2 = (double)msfv[(size_t)jv*nx+ii];
            msf2 = msf2 * msf2;
            double rz = 0.5 * (sg_rdz(q,kw,j,i) + sg_rdz(q,kw,j-1,i));
            double dwavg = sg_w_yavg(q,kw,j,i) - sg_w_yavg(q,kw-1,j,i);
            double zyv = sg_zy(q,kw,j,i);
            double dv = (double)v[I3S(kw,jv,ii,ny+1,nx)] - (double)v[I3S(kw-1,jv,ii,ny+1,nx)];
            c23_what[s23] = c * msf2 * q.rdy;
            c23_wavg[s23] = -c * msf2 * zyv * rz;
            c23_zy[s23]   = -c * msf2 * dwavg * rz;
            c23_rz[s23]   = c * (dv - msf2 * dwavg * zyv);
        }
    }
}

// Stage 4: Gather grad_u, grad_v, grad_w, grad_km, adj_rho, adj_zx, adj_zy, adj_rdz
extern "C" __global__
void wrf_smag_hd_w_bwd_stage4_gather(
    SMAG_GRID_PARAMS,
    const double* __restrict__ cot_zx_w,
    const double* __restrict__ cot_zy_w,
    const double* __restrict__ adj_rdz_direct,
    const double* __restrict__ adj_ravg13, const double* __restrict__ adj_kavg13,
    const double* __restrict__ adj_ravg23, const double* __restrict__ adj_kavg23,
    const double* __restrict__ c13_eff, const double* __restrict__ c13_rz,
    const double* __restrict__ c13_zx,  const double* __restrict__ c13_wavg,
    const double* __restrict__ c13_what,
    const double* __restrict__ c23_eff, const double* __restrict__ c23_rz,
    const double* __restrict__ c23_zy,  const double* __restrict__ c23_wavg,
    const double* __restrict__ c23_what,
    double* __restrict__ grad_u,   // (nz, ny, nx+1) +=
    double* __restrict__ grad_v,   // (nz, ny+1, nx) +=
    double* __restrict__ grad_w,   // (nz+1, ny, nx) +=
    double* __restrict__ grad_km,  // (nz, ny, nx) +=
    double* __restrict__ adj_rho,  // (nz, ny, nx) =
    double* __restrict__ adj_zx,   // (nz+1, ny, nx+1) =
    double* __restrict__ adj_zy,   // (nz+1, ny+1, nx) =
    double* __restrict__ adj_rdz,  // (nz+1, ny, nx) =
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. grad_u[k0, j0, i0] for k0 < nz, j0 < ny, i0 <= nx
    if (k0 < nz && j0 < ny && i0 <= nx) {
        double gu = 0.0;
        // defor13(kw, j0, i0) reads (u[kw] - u[kw-1]) * rz
        // Check io such that sg_iu(q, io) == i0 (for boundary_x, io == i0; for periodic, i0==0 -> io in {0, nx})
        for (int ip = 0; ip < 2; ++ip) {
            int io = (ip == 0) ? i0 : ((!boundary_x && i0 == 0) ? nx : -1);
            if (io < 0 || sg_iu(q, io) != i0) continue;
            if (k0 >= 1 && k0 < nz) {
                double rz = 0.5 * (sg_rdz(q,k0,j0,io) + sg_rdz(q,k0,j0,io-1));
                gu += c13_eff[I3S(k0, j0, io, ny, nx + 1)] * rz;
            }
            if (k0 + 1 >= 1 && k0 + 1 < nz) {
                double rz = 0.5 * (sg_rdz(q,k0+1,j0,io) + sg_rdz(q,k0+1,j0,io-1));
                gu -= c13_eff[I3S(k0 + 1, j0, io, ny, nx + 1)] * rz;
            }
        }
        grad_u[I3S(k0, j0, i0, ny, nx + 1)] += gu;
    }

    // 2. grad_v[k0, j0, i0] for k0 < nz, j0 <= ny, i0 < nx
    if (k0 < nz && j0 <= ny && i0 < nx) {
        double gv = 0.0;
        for (int jp = 0; jp < 2; ++jp) {
            int jo = (jp == 0) ? j0 : ((!boundary_y && j0 == 0) ? ny : -1);
            if (jo < 0 || sg_jv(q, jo) != j0) continue;
            if (k0 >= 1 && k0 < nz) {
                double rz = 0.5 * (sg_rdz(q,k0,jo,i0) + sg_rdz(q,k0,jo-1,i0));
                gv += c23_eff[I3S(k0, jo, i0, ny + 1, nx)] * rz;
            }
            if (k0 + 1 >= 1 && k0 + 1 < nz) {
                double rz = 0.5 * (sg_rdz(q,k0+1,jo,i0) + sg_rdz(q,k0+1,jo-1,i0));
                gv -= c23_eff[I3S(k0 + 1, jo, i0, ny + 1, nx)] * rz;
            }
        }
        grad_v[I3S(k0, j0, i0, ny + 1, nx)] += gv;
    }

    // 3. grad_w[k0, j0, i0] & adj_rdz[k0, j0, i0] for k0 <= nz, j0 < ny, i0 < nx
    if (k0 <= nz && j0 < ny && i0 < nx) {
        double gwhat = 0.0;
        double ardz = adj_rdz_direct[I3(k0, j0, i0, ny, nx)];

        // From c13 (j == j0, io in {i0, i0+1} with sg_ix check)
        for (int io_base = i0; io_base <= i0 + 1; ++io_base) {
            for (int ip = 0; ip < 2; ++ip) {
                int io;
                if (ip == 0) {
                    if (boundary_x) { if (io_base < 0 || io_base > nx) continue; io = io_base; }
                    else { io = PERIODIC(io_base, nx); }
                } else {
                    if (!boundary_x && PERIODIC(io_base, nx) == 0) io = nx;
                    else continue;
                }
                int ic = sg_ix(q, io), im = sg_ix(q, io - 1);
                if (ic == i0) gwhat +=  c13_what[I3S(k0, j0, io, ny, nx + 1)];
                if (im == i0) gwhat += -c13_what[I3S(k0, j0, io, ny, nx + 1)];
                int rcnt = (ic == i0 ? 1 : 0) + (im == i0 ? 1 : 0);
                if (rcnt > 0) {
                    ardz += 0.5 * (double)rcnt * c13_rz[I3S(k0, j0, io, ny, nx + 1)];
                    // w_xavg(kw) - w_xavg(kw-1) = 0.25*(what(kw+1) - what(kw-1)) summed over {ic, im}
                    if (k0 - 1 >= 1 && k0 - 1 < nz)
                        gwhat +=  0.25 * (double)rcnt * c13_wavg[I3S(k0 - 1, j0, io, ny, nx + 1)];
                    if (k0 + 1 >= 1 && k0 + 1 < nz)
                        gwhat += -0.25 * (double)rcnt * c13_wavg[I3S(k0 + 1, j0, io, ny, nx + 1)];
                }
            }
        }

        // From c23 (i == i0, jo in {j0, j0+1} with sg_iy check)
        for (int jo_base = j0; jo_base <= j0 + 1; ++jo_base) {
            for (int jp = 0; jp < 2; ++jp) {
                int jo;
                if (jp == 0) {
                    if (boundary_y) { if (jo_base < 0 || jo_base > ny) continue; jo = jo_base; }
                    else { jo = PERIODIC(jo_base, ny); }
                } else {
                    if (!boundary_y && PERIODIC(jo_base, ny) == 0) jo = ny;
                    else continue;
                }
                int jc = sg_iy(q, jo), jm = sg_iy(q, jo - 1);
                if (jc == j0) gwhat +=  c23_what[I3S(k0, jo, i0, ny + 1, nx)];
                if (jm == j0) gwhat += -c23_what[I3S(k0, jo, i0, ny + 1, nx)];
                int rcnt = (jc == j0 ? 1 : 0) + (jm == j0 ? 1 : 0);
                if (rcnt > 0) {
                    ardz += 0.5 * (double)rcnt * c23_rz[I3S(k0, jo, i0, ny + 1, nx)];
                    if (k0 - 1 >= 1 && k0 - 1 < nz)
                        gwhat +=  0.25 * (double)rcnt * c23_wavg[I3S(k0 - 1, jo, i0, ny + 1, nx)];
                    if (k0 + 1 >= 1 && k0 + 1 < nz)
                        gwhat += -0.25 * (double)rcnt * c23_wavg[I3S(k0 + 1, jo, i0, ny + 1, nx)];
                }
            }
        }

        grad_w[I3(k0, j0, i0, ny, nx)] += gwhat / (double)msft[(size_t)j0 * nx + i0];
        adj_rdz[I3(k0, j0, i0, ny, nx)] = ardz;
    }

    // 4. grad_km & adj_rho for k0 < nz, j0 < ny, i0 < nx
    if (k0 < nz && j0 < ny && i0 < nx) {
        double gkm = 0.0, grho = 0.0;
        // From tau13 (io in {i0, i0+1} -> sg_ix)
        for (int io_base = i0; io_base <= i0 + 1; ++io_base) {
            for (int ip = 0; ip < 2; ++ip) {
                int io;
                if (ip == 0) {
                    if (boundary_x) { if (io_base < 0 || io_base > nx) continue; io = io_base; }
                    else { io = PERIODIC(io_base, nx); }
                } else {
                    if (!boundary_x && PERIODIC(io_base, nx) == 0) io = nx;
                    else continue;
                }
                int rcnt = (sg_ix(q, io) == i0 ? 1 : 0) + (sg_ix(q, io - 1) == i0 ? 1 : 0);
                if (rcnt == 0) continue;
                if (k0 >= 1 && k0 < nz) {
                    double w = 0.5 * (double)rcnt * (double)fnm[k0];
                    size_t s = I3S(k0, j0, io, ny, nx + 1);
                    grho += w * adj_ravg13[s];
                    gkm  += w * adj_kavg13[s];
                }
                if (k0 + 1 >= 1 && k0 + 1 < nz) {
                    double w = 0.5 * (double)rcnt * (double)fnp[k0 + 1];
                    size_t s = I3S(k0 + 1, j0, io, ny, nx + 1);
                    grho += w * adj_ravg13[s];
                    gkm  += w * adj_kavg13[s];
                }
            }
        }
        // From tau23 (jo in {j0, j0+1} -> sg_iy)
        for (int jo_base = j0; jo_base <= j0 + 1; ++jo_base) {
            for (int jp = 0; jp < 2; ++jp) {
                int jo;
                if (jp == 0) {
                    if (boundary_y) { if (jo_base < 0 || jo_base > ny) continue; jo = jo_base; }
                    else { jo = PERIODIC(jo_base, ny); }
                } else {
                    if (!boundary_y && PERIODIC(jo_base, ny) == 0) jo = ny;
                    else continue;
                }
                int rcnt = (sg_iy(q, jo) == j0 ? 1 : 0) + (sg_iy(q, jo - 1) == j0 ? 1 : 0);
                if (rcnt == 0) continue;
                if (k0 >= 1 && k0 < nz) {
                    double w = 0.5 * (double)rcnt * (double)fnm[k0];
                    size_t s = I3S(k0, jo, i0, ny + 1, nx);
                    grho += w * adj_ravg23[s];
                    gkm  += w * adj_kavg23[s];
                }
                if (k0 + 1 >= 1 && k0 + 1 < nz) {
                    double w = 0.5 * (double)rcnt * (double)fnp[k0 + 1];
                    size_t s = I3S(k0 + 1, jo, i0, ny + 1, nx);
                    grho += w * adj_ravg23[s];
                    gkm  += w * adj_kavg23[s];
                }
            }
        }
        grad_km[I3(k0, j0, i0, ny, nx)] += gkm;
        adj_rho[I3(k0, j0, i0, ny, nx)]  = grho;
    }

    // 5. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double a = c13_zx[I3S(k0, j0, i0, ny, nx + 1)];
        if (i0 - 1 >= 0 && i0 - 1 < nx) a += 0.5 * cot_zx_w[I3(k0, j0, i0 - 1, ny, nx)];
        if (i0 >= 0 && i0 < nx)         a += 0.5 * cot_zx_w[I3(k0, j0, i0,     ny, nx)];
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = a;
    }

    // 6. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double a = c23_zy[I3S(k0, j0, i0, ny + 1, nx)];
        if (j0 - 1 >= 0 && j0 - 1 < ny) a += 0.5 * cot_zy_w[I3(k0, j0 - 1, i0, ny, nx)];
        if (j0 >= 0 && j0 < ny)         a += 0.5 * cot_zy_w[I3(k0, j0,     i0, ny, nx)];
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = a;
    }
}

extern "C" __global__
void wrf_smag_hd_w_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ du, const double* __restrict__ dv, const double* __restrict__ dw,
    const double* __restrict__ dphp, const double* __restrict__ dalt, const double* __restrict__ dqv,
    const real* __restrict__ km, const double* __restrict__ dkm,
    const double* __restrict__ dtend_in, double* __restrict__ dtend_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int kw = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || kw >= nz + 1) return;
    size_t idx = I3(kw, j, i, ny, nx);
    double tin = dtend_in ? dtend_in[idx] : 0.0;
    if (kw == 0 || kw == nz) { dtend_out[idx] = tin; return; }
    MAKE_SMAG_GRID;

    auto wx = [&](int kk, int jj, int ii) -> D2 {
        return 0.25*(d2_what(q,dw,kk,jj,ii)+d2_what(q,dw,kk+1,jj,ii)+d2_what(q,dw,kk,jj,ii-1)+d2_what(q,dw,kk+1,jj,ii-1));
    };
    auto wy = [&](int kk, int jj, int ii) -> D2 {
        return 0.25*(d2_what(q,dw,kk,jj,ii)+d2_what(q,dw,kk+1,jj,ii)+d2_what(q,dw,kk,jj-1,ii)+d2_what(q,dw,kk+1,jj-1,ii));
    };
    auto def13 = [&](int kk, int jj, int ii) -> D2 {
        if (kk <= 0 || kk >= nz) return D2(0.0);
        if (boundary_x) ii = ii <= 0 ? (nx > 1 ? 1 : 0) : (ii >= nx ? nx - 1 : ii);
        if (boundary_y) jj = jj <= 0 ? (ny > 1 ? 1 : 0) : (jj >= ny ? ny - 1 : jj);
        int jc = sg_iy(q, jj), iu = sg_iu(q, ii);
        double msf = (double)msfu[(size_t)jc*(nx+1)+iu];
        D2 rz = 0.5*(d2_rdz(q,dphp,kk,jj,ii)+d2_rdz(q,dphp,kk,jj,ii-1));
        D2 slope = (wx(kk,jj,ii)-wx(kk-1,jj,ii)) * d2_zx(q,dphp,kk,jj,ii) * rz;
        D2 dwdx = (msf*msf)*(q.rdx*(d2_what(q,dw,kk,jj,ii)-d2_what(q,dw,kk,jj,ii-1)) - slope);
        size_t hu1 = I3S(kk,jc,iu,ny,nx+1), hu0 = I3S(kk-1,jc,iu,ny,nx+1);
        D2 u1((double)u[hu1], du ? du[hu1] : 0.0), u0((double)u[hu0], du ? du[hu0] : 0.0);
        return dwdx + (u1 - u0) * rz;
    };
    auto def23 = [&](int kk, int jj, int ii) -> D2 {
        if (kk <= 0 || kk >= nz) return D2(0.0);
        if (boundary_x) ii = ii <= 0 ? (nx > 1 ? 1 : 0) : (ii >= nx ? nx - 1 : ii);
        if (boundary_y) jj = jj <= 0 ? (ny > 1 ? 1 : 0) : (jj >= ny ? ny - 1 : jj);
        int jv = sg_jv(q, jj), ic = sg_ix(q, ii);
        double msf = (double)msfv[(size_t)jv*nx+ic];
        D2 rz = 0.5*(d2_rdz(q,dphp,kk,jj,ii)+d2_rdz(q,dphp,kk,jj-1,ii));
        D2 slope = (wy(kk,jj,ii)-wy(kk-1,jj,ii)) * d2_zy(q,dphp,kk,jj,ii) * rz;
        D2 dwdy = (msf*msf)*(q.rdy*(d2_what(q,dw,kk,jj,ii)-d2_what(q,dw,kk,jj-1,ii)) - slope);
        size_t hv1 = I3S(kk,jv,ic,ny+1,nx), hv0 = I3S(kk-1,jv,ic,ny+1,nx);
        D2 v1((double)v[hv1], dv ? dv[hv1] : 0.0), v0((double)v[hv0], dv ? dv[hv0] : 0.0);
        return dwdy + (v1 - v0) * rz;
    };
    auto t13 = [&](int kk, int jj, int ii) -> D2 {
        if (kk <= 0 || kk >= nz) return D2(0.0);
        D2 ra = 0.5*((double)fnm[kk]*(d2_rho(q,dalt,dqv,kk,jj,ii-1)+d2_rho(q,dalt,dqv,kk,jj,ii))
                   + (double)fnp[kk]*(d2_rho(q,dalt,dqv,kk-1,jj,ii-1)+d2_rho(q,dalt,dqv,kk-1,jj,ii)));
        D2 ka = 0.5*((double)fnm[kk]*(d2_arr(q,km,dkm,kk,jj,ii-1)+d2_arr(q,km,dkm,kk,jj,ii))
                   + (double)fnp[kk]*(d2_arr(q,km,dkm,kk-1,jj,ii-1)+d2_arr(q,km,dkm,kk-1,jj,ii)));
        return -ra * ka * def13(kk,jj,ii);
    };
    auto t23 = [&](int kk, int jj, int ii) -> D2 {
        if (kk <= 0 || kk >= nz) return D2(0.0);
        D2 ra = 0.5*((double)fnm[kk]*(d2_rho(q,dalt,dqv,kk,jj-1,ii)+d2_rho(q,dalt,dqv,kk,jj,ii))
                   + (double)fnp[kk]*(d2_rho(q,dalt,dqv,kk-1,jj-1,ii)+d2_rho(q,dalt,dqv,kk-1,jj,ii)));
        D2 ka = 0.5*((double)fnm[kk]*(d2_arr(q,km,dkm,kk,jj-1,ii)+d2_arr(q,km,dkm,kk,jj,ii))
                   + (double)fnp[kk]*(d2_arr(q,km,dkm,kk-1,jj-1,ii)+d2_arr(q,km,dkm,kk-1,jj,ii)));
        return -ra * ka * def23(kk,jj,ii);
    };
    auto t13m = [&](int kk, int jj, int ii) -> D2 {
        return 0.25*(t13(kk,jj,ii)+t13(kk,jj,ii+1)+t13(kk+1,jj,ii)+t13(kk+1,jj,ii+1));
    };
    auto t23m = [&](int kk, int jj, int ii) -> D2 {
        return 0.25*(t23(kk,jj,ii)+t23(kk,jj+1,ii)+t23(kk+1,jj,ii)+t23(kk+1,jj+1,ii));
    };

    double map = (double)msft[(size_t)j*nx+i];
    D2 zxw = 0.5*(d2_zx(q,dphp,kw,j,i)+d2_zx(q,dphp,kw,j,i+1));
    D2 zyw = 0.5*(d2_zy(q,dphp,kw,j,i)+d2_zy(q,dphp,kw,j+1,i));
    D2 rz = d2_rdz(q,dphp,kw,j,i);
    D2 divh = (map*q.rdx)*(t13(kw,j,i+1)-t13(kw,j,i)) + (map*q.rdy)*(t23(kw,j+1,i)-t23(kw,j,i));
    D2 divz = map * rz * (zxw*(t13m(kw,j,i)-t13m(kw-1,j,i)) + zyw*(t23m(kw,j,i)-t23m(kw-1,j,i)));
    D2 inc = (SMAG_G / ((double)dn[kw] * rz)) * (divh - divz);
    dtend_out[idx] = tin + inc.d;
}

// ============================================================================
// KERNEL 7: wrf_smag_flux_s (backward & JVP)
// ============================================================================
extern "C" __global__
void wrf_smag_flux_s_bwd_stage1(
    SMAG_GRID_PARAMS,
    const real* __restrict__ f, const real* __restrict__ kh, const real* __restrict__ thb,
    int full_theta, int thb3d,
    const double* __restrict__ cot_fx, // (nz, ny, nx+1)
    const double* __restrict__ cot_fy, // (nz, ny+1, nx)
    double* __restrict__ ax_ravg, double* __restrict__ ax_kavg,
    double* __restrict__ ax_tmpzx, double* __restrict__ ax_rdzu,
    double* __restrict__ ax_sdiff, double* __restrict__ ax_swdiff,
    double* __restrict__ ay_ravg, double* __restrict__ ay_kavg,
    double* __restrict__ ay_tmpzy, double* __restrict__ ay_rdzv,
    double* __restrict__ ay_sdiff, double* __restrict__ ay_swdiff,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (k >= nz) return;
    MAKE_SMAG_GRID;

    if (i < nx + 1 && j < ny) {
        size_t sid = I3S(k, j, i, ny, nx + 1);
        double c = cot_fx ? cot_fx[sid] : 0.0;
        if (c == 0.0) {
            ax_ravg[sid] = 0.0; ax_kavg[sid] = 0.0; ax_tmpzx[sid] = 0.0;
            ax_rdzu[sid] = 0.0; ax_sdiff[sid] = 0.0; ax_swdiff[sid] = 0.0;
        } else {
            double rhoavg = 0.5*(sg_rho(q,k,j,i-1)+sg_rho(q,k,j,i));
            double kavg   = 0.5*(sg_k(q,kh,k,j,i-1)+sg_k(q,kh,k,j,i));
            double tmpzx  = 0.5*(sg_zx(q,k,j,i)+sg_zx(q,k+1,j,i));
            double rdzu   = (2.0 * SMAG_G) / ((sg_phi(q,k+1,j,i) - sg_phi(q,k,j,i)) + (sg_phi(q,k+1,j,i-1) - sg_phi(q,k,j,i-1)));
            int jj = sg_iy(q, j), iu = sg_iu(q, i);
            double map = (double)msfu[(size_t)jj*(nx+1)+iu];
            double sdiff  = sg_scalar(q,f,thb,full_theta,thb3d,k,j,i) - sg_scalar(q,f,thb,full_theta,thb3d,k,j,i-1);
            double swdiff = sg_scalar_w_xface(q,f,thb,full_theta,thb3d,k+1,j,i) - sg_scalar_w_xface(q,f,thb,full_theta,thb3d,k,j,i);
            double grad   = q.rdx * sdiff - tmpzx * swdiff * rdzu;
            double cm = -c * map;
            ax_ravg[sid]   = cm * kavg * grad;
            ax_kavg[sid]   = cm * rhoavg * grad;
            double cgrad   = cm * rhoavg * kavg;
            ax_sdiff[sid]  = cgrad * q.rdx;
            ax_swdiff[sid] = -cgrad * tmpzx * rdzu;
            ax_tmpzx[sid]  = -cgrad * swdiff * rdzu;
            ax_rdzu[sid]   = -cgrad * tmpzx * swdiff;
        }
    }

    if (i < nx && j < ny + 1) {
        size_t sid = I3S(k, j, i, ny + 1, nx);
        double c = cot_fy ? cot_fy[sid] : 0.0;
        if (c == 0.0) {
            ay_ravg[sid] = 0.0; ay_kavg[sid] = 0.0; ay_tmpzy[sid] = 0.0;
            ay_rdzv[sid] = 0.0; ay_sdiff[sid] = 0.0; ay_swdiff[sid] = 0.0;
        } else {
            double rhoavg = 0.5*(sg_rho(q,k,j-1,i)+sg_rho(q,k,j,i));
            double kavg   = 0.5*(sg_k(q,kh,k,j-1,i)+sg_k(q,kh,k,j,i));
            double tmpzy  = 0.5*(sg_zy(q,k,j,i)+sg_zy(q,k+1,j,i));
            double rdzv   = (2.0 * SMAG_G) / ((sg_phi(q,k+1,j,i) - sg_phi(q,k,j,i)) + (sg_phi(q,k+1,j-1,i) - sg_phi(q,k,j-1,i)));
            int jv = sg_jv(q, j), ii = sg_ix(q, i);
            double map = (double)msfv[(size_t)jv*nx+ii];
            double sdiff  = sg_scalar(q,f,thb,full_theta,thb3d,k,j,i) - sg_scalar(q,f,thb,full_theta,thb3d,k,j-1,i);
            double swdiff = sg_scalar_w_yface(q,f,thb,full_theta,thb3d,k+1,j,i) - sg_scalar_w_yface(q,f,thb,full_theta,thb3d,k,j,i);
            double grad   = q.rdy * sdiff - tmpzy * swdiff * rdzv;
            double cm = -c * map;
            ay_ravg[sid]   = cm * kavg * grad;
            ay_kavg[sid]   = cm * rhoavg * grad;
            double cgrad   = cm * rhoavg * kavg;
            ay_sdiff[sid]  = cgrad * q.rdy;
            ay_swdiff[sid] = -cgrad * tmpzy * rdzv;
            ay_tmpzy[sid]  = -cgrad * swdiff * rdzv;
            ay_rdzv[sid]   = -cgrad * tmpzy * swdiff;
        }
    }
}

extern "C" __global__
void wrf_smag_flux_s_bwd_stage2(
    SMAG_GRID_PARAMS,
    const double* __restrict__ ax_ravg, const double* __restrict__ ax_kavg,
    const double* __restrict__ ax_tmpzx, const double* __restrict__ ax_rdzu,
    const double* __restrict__ ax_sdiff, const double* __restrict__ ax_swdiff,
    const double* __restrict__ ay_ravg, const double* __restrict__ ay_kavg,
    const double* __restrict__ ay_tmpzy, const double* __restrict__ ay_rdzv,
    const double* __restrict__ ay_sdiff, const double* __restrict__ ay_swdiff,
    double* __restrict__ grad_f,   // (nz, ny, nx) +=
    double* __restrict__ grad_kh,  // (nz, ny, nx) +=
    double* __restrict__ adj_rho,  // (nz, ny, nx) =
    double* __restrict__ adj_rdzw, // (nz, ny, nx) =
    double* __restrict__ adj_zx,   // (nz+1, ny, nx+1) =
    double* __restrict__ adj_zy,   // (nz+1, ny+1, nx) =
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. grad_f, grad_kh, adj_rho, adj_rdzw for k0 < nz, j0 < ny, i0 < nx
    if (k0 < nz && j0 < ny && i0 < nx) {
        double gf = 0.0, gkh = 0.0, grho = 0.0, ardzw = 0.0;
        double dphi0 = sg_phi(q, k0 + 1, j0, i0) - sg_phi(q, k0, j0, i0);

        // X faces io in {i0, i0+1}
        for (int io_base = i0; io_base <= i0 + 1; ++io_base) {
            for (int ip = 0; ip < 2; ++ip) {
                int io;
                if (ip == 0) {
                    if (boundary_x) { if (io_base < 0 || io_base > nx) continue; io = io_base; }
                    else { io = PERIODIC(io_base, nx); }
                } else {
                    if (!boundary_x && PERIODIC(io_base, nx) == 0) io = nx;
                    else continue;
                }
                int ic = sg_ix(q, io), im = sg_ix(q, io - 1);
                size_t sx = I3S(k0, j0, io, ny, nx + 1);
                if (ic == i0) gf +=  ax_sdiff[sx];
                if (im == i0) gf += -ax_sdiff[sx];
                int cnt = (ic == i0 ? 1 : 0) + (im == i0 ? 1 : 0);
                if (cnt > 0) {
                    grho += 0.5 * (double)cnt * ax_ravg[sx];
                    gkh  += 0.5 * (double)cnt * ax_kavg[sx];
                    double arx = ax_rdzu[sx];
                    if (arx != 0.0) {
                        double dpa = sg_phi(q, k0 + 1, j0, io) - sg_phi(q, k0, j0, io);
                        double dpb = sg_phi(q, k0 + 1, j0, io - 1) - sg_phi(q, k0, j0, io - 1);
                        double ratio = (2.0 * dphi0) / (dpa + dpb);
                        ardzw += 0.5 * (double)cnt * ratio * ratio * arx;
                    }

                    auto add_sw_x = [&](int kw) {
                        double c = 0.5 * sg_fw_coeff(q, kw, k0);
                        if (c == 0.0) return;
                        double a = 0.0;
                        if (kw - 1 >= 0 && kw - 1 < nz) a +=  ax_swdiff[I3S(kw - 1, j0, io, ny, nx + 1)];
                        if (kw >= 0 && kw < nz)         a += -ax_swdiff[I3S(kw,     j0, io, ny, nx + 1)];
                        gf += c * (double)cnt * a;
                    };
                    if (k0 <= 2)      add_sw_x(0);
                    if (k0 >= 1)      add_sw_x(k0);
                    if (k0 + 1 < nz)  add_sw_x(k0 + 1);
                    if (k0 >= nz - 2) add_sw_x(nz);
                }
            }
        }

        // Y faces jo in {j0, j0+1}
        for (int jo_base = j0; jo_base <= j0 + 1; ++jo_base) {
            for (int jp = 0; jp < 2; ++jp) {
                int jo;
                if (jp == 0) {
                    if (boundary_y) { if (jo_base < 0 || jo_base > ny) continue; jo = jo_base; }
                    else { jo = PERIODIC(jo_base, ny); }
                } else {
                    if (!boundary_y && PERIODIC(jo_base, ny) == 0) jo = ny;
                    else continue;
                }
                int jc = sg_iy(q, jo), jm = sg_iy(q, jo - 1);
                size_t sy = I3S(k0, jo, i0, ny + 1, nx);
                if (jc == j0) gf +=  ay_sdiff[sy];
                if (jm == j0) gf += -ay_sdiff[sy];
                int cnt = (jc == j0 ? 1 : 0) + (jm == j0 ? 1 : 0);
                if (cnt > 0) {
                    grho += 0.5 * (double)cnt * ay_ravg[sy];
                    gkh  += 0.5 * (double)cnt * ay_kavg[sy];
                    double ary = ay_rdzv[sy];
                    if (ary != 0.0) {
                        double dpa = sg_phi(q, k0 + 1, jo, i0) - sg_phi(q, k0, jo, i0);
                        double dpb = sg_phi(q, k0 + 1, jo - 1, i0) - sg_phi(q, k0, jo - 1, i0);
                        double ratio = (2.0 * dphi0) / (dpa + dpb);
                        ardzw += 0.5 * (double)cnt * ratio * ratio * ary;
                    }

                    auto add_sw_y = [&](int kw) {
                        double c = 0.5 * sg_fw_coeff(q, kw, k0);
                        if (c == 0.0) return;
                        double a = 0.0;
                        if (kw - 1 >= 0 && kw - 1 < nz) a +=  ay_swdiff[I3S(kw - 1, jo, i0, ny + 1, nx)];
                        if (kw >= 0 && kw < nz)         a += -ay_swdiff[I3S(kw,     jo, i0, ny + 1, nx)];
                        gf += c * (double)cnt * a;
                    };
                    if (k0 <= 2)      add_sw_y(0);
                    if (k0 >= 1)      add_sw_y(k0);
                    if (k0 + 1 < nz)  add_sw_y(k0 + 1);
                    if (k0 >= nz - 2) add_sw_y(nz);
                }
            }
        }

        size_t id = I3(k0, j0, i0, ny, nx);
        grad_f[id]  += gf;
        grad_kh[id] += gkh;
        adj_rho[id]  = grho;
        adj_rdzw[id] = ardzw;
    }

    // 2. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double a = 0.0;
        if (k0 - 1 >= 0 && k0 - 1 < nz) a += 0.5 * ax_tmpzx[I3S(k0 - 1, j0, i0, ny, nx + 1)];
        if (k0 >= 0 && k0 < nz)         a += 0.5 * ax_tmpzx[I3S(k0,     j0, i0, ny, nx + 1)];
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = a;
    }

    // 3. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double a = 0.0;
        if (k0 - 1 >= 0 && k0 - 1 < nz) a += 0.5 * ay_tmpzy[I3S(k0 - 1, j0, i0, ny + 1, nx)];
        if (k0 >= 0 && k0 < nz)         a += 0.5 * ay_tmpzy[I3S(k0,     j0, i0, ny + 1, nx)];
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = a;
    }
}

extern "C" __global__
void wrf_smag_flux_s_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ dphp, const double* __restrict__ dalt, const double* __restrict__ dqv,
    const real* __restrict__ f, const double* __restrict__ df,
    const real* __restrict__ kh, const double* __restrict__ dkh,
    const real* __restrict__ thb, int full_theta, int thb3d,
    double* __restrict__ dfx_out, double* __restrict__ dfy_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (k >= nz) return;
    MAKE_SMAG_GRID;

    auto sc = [&](int kk, int jj, int ii) -> D2 {
        int jc = sg_iy(q, jj), ic = sg_ix(q, ii);
        size_t h = I3(kk, jc, ic, ny, nx);
        double val = (double)f[h];
        if (full_theta) {
            size_t ht = thb3d ? h : (size_t)kk;
            val += (double)thb[ht] - 300.0;
        }
        return D2(val, df ? df[h] : 0.0);
    };
    auto swx = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = sc(0,jj,ii-1)+sc(0,jj,ii), p1 = sc(1,jj,ii-1)+sc(1,jj,ii), p2 = sc(2,jj,ii-1)+sc(2,jj,ii);
        D2 pl = sc(nz-1,jj,ii-1)+sc(nz-1,jj,ii), pp = sc(nz-2,jj,ii-1)+sc(nz-2,jj,ii);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = sc(kc,jj,ii-1)+sc(kc,jj,ii), pb = sc(kb,jj,ii-1)+sc(kb,jj,ii);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };
    auto swy = [&](int kw, int jj, int ii) -> D2 {
        D2 p0 = sc(0,jj-1,ii)+sc(0,jj,ii), p1 = sc(1,jj-1,ii)+sc(1,jj,ii), p2 = sc(2,jj-1,ii)+sc(2,jj,ii);
        D2 pl = sc(nz-1,jj-1,ii)+sc(nz-1,jj,ii), pp = sc(nz-2,jj-1,ii)+sc(nz-2,jj,ii);
        int kc = kw >= nz ? nz - 1 : kw, kb = kc > 0 ? kc - 1 : 0;
        D2 pc = sc(kc,jj-1,ii)+sc(kc,jj,ii), pb = sc(kb,jj-1,ii)+sc(kb,jj,ii);
        return 0.5 * d2_full_w(q, kw, p0, p1, p2, pl, pp, pc, pb);
    };

    if (i < nx + 1 && j < ny) {
        D2 ra = 0.5*(d2_rho(q,dalt,dqv,k,j,i-1)+d2_rho(q,dalt,dqv,k,j,i));
        D2 ka = 0.5*(d2_arr(q,kh,dkh,k,j,i-1)+d2_arr(q,kh,dkh,k,j,i));
        D2 tzx = 0.5*(d2_zx(q,dphp,k,j,i)+d2_zx(q,dphp,k+1,j,i));
        D2 rdzu = 2.0 / (1.0/d2_rdzw(q,dphp,k,j,i) + 1.0/d2_rdzw(q,dphp,k,j,i-1));
        double map = (double)msfu[(size_t)sg_iy(q,j)*(nx+1)+sg_iu(q,i)];
        D2 grad = q.rdx*(sc(k,j,i)-sc(k,j,i-1)) - tzx*(swx(k+1,j,i)-swx(k,j,i))*rdzu;
        D2 h1 = -map * ra * ka * grad;
        dfx_out[I3S(k, j, i, ny, nx + 1)] = h1.d;
    }
    if (i < nx && j < ny + 1) {
        D2 ra = 0.5*(d2_rho(q,dalt,dqv,k,j-1,i)+d2_rho(q,dalt,dqv,k,j,i));
        D2 ka = 0.5*(d2_arr(q,kh,dkh,k,j-1,i)+d2_arr(q,kh,dkh,k,j,i));
        D2 tzy = 0.5*(d2_zy(q,dphp,k,j,i)+d2_zy(q,dphp,k+1,j,i));
        D2 rdzv = 2.0 / (1.0/d2_rdzw(q,dphp,k,j,i) + 1.0/d2_rdzw(q,dphp,k,j-1,i));
        double map = (double)msfv[(size_t)sg_jv(q,j)*nx+sg_ix(q,i)];
        D2 grad = q.rdy*(sc(k,j,i)-sc(k,j-1,i)) - tzy*(swy(k+1,j,i)-swy(k,j,i))*rdzv;
        D2 h2 = -map * ra * ka * grad;
        dfy_out[I3S(k, j, i, ny + 1, nx)] = h2.d;
    }
}

// ============================================================================
// KERNEL 8: wrf_smag_hd_s (backward & JVP)
// ============================================================================
extern "C" __global__
void wrf_smag_hd_s_bwd_stage1(
    SMAG_GRID_PARAMS,
    const real* __restrict__ fx, const real* __restrict__ fy,
    const double* __restrict__ cot_tend, // (nz, ny, nx)
    double* __restrict__ cot_divh_s,     // (nz, ny, nx) -> cot_divh * map
    double* __restrict__ cot_h1_diff,    // (nz, ny, nx)
    double* __restrict__ cot_h2_diff,    // (nz, ny, nx)
    double* __restrict__ cot_zx_m,       // (nz, ny, nx)
    double* __restrict__ cot_zy_m,       // (nz, ny, nx)
    double* __restrict__ adj_rdzw,       // (nz, ny, nx)
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;
    size_t idx = I3(k, j, i, ny, nx);
    double ct = cot_tend[idx];
    if (ct == 0.0) {
        cot_divh_s[idx] = 0.0; cot_h1_diff[idx] = 0.0; cot_h2_diff[idx] = 0.0;
        cot_zx_m[idx] = 0.0; cot_zy_m[idx] = 0.0; adj_rdzw[idx] = 0.0;
        return;
    }

    double map = (double)msft[(size_t)j*nx+i];
    double zx_m = 0.25*(sg_zx(q,k,j,i)+sg_zx(q,k,j,i+1)+sg_zx(q,k+1,j,i)+sg_zx(q,k+1,j,i+1));
    double zy_m = 0.25*(sg_zy(q,k,j,i)+sg_zy(q,k,j+1,i)+sg_zy(q,k+1,j,i)+sg_zy(q,k+1,j+1,i));
    double rz = sg_rdzw(q, k, j, i);
    double inv_rz = 1.0 / rz;
    double divh = map*q.rdx*(sg_fx(q,fx,k,j,i+1)-sg_fx(q,fx,k,j,i))
                + map*q.rdy*(sg_fy(q,fy,k,j+1,i)-sg_fy(q,fy,k,j,i));
    double dh1 = sg_h1_mavg(q,fx,k+1,j,i) - sg_h1_mavg(q,fx,k,j,i);
    double dh2 = sg_h2_mavg(q,fy,k+1,j,i) - sg_h2_mavg(q,fy,k,j,i);

    // tend += (G / (dnw[k]*rz))*divh - (G / dnw[k])*map*(zx_m*dh1 + zy_m*dh2)
    double g_dnw = SMAG_G / (double)dnw[k];
    cot_divh_s[idx]  = ct * (g_dnw * inv_rz) * map;
    cot_h1_diff[idx] = -ct * g_dnw * map * zx_m;
    cot_h2_diff[idx] = -ct * g_dnw * map * zy_m;
    cot_zx_m[idx]    = -ct * g_dnw * map * dh1;
    cot_zy_m[idx]    = -ct * g_dnw * map * dh2;
    adj_rdzw[idx]    = ct * (-g_dnw * inv_rz * inv_rz) * divh;
}

extern "C" __global__
void wrf_smag_hd_s_bwd_stage2(
    SMAG_GRID_PARAMS,
    const double* __restrict__ cot_divh_s,
    const double* __restrict__ cot_h1_diff,
    const double* __restrict__ cot_h2_diff,
    const double* __restrict__ cot_zx_m,
    const double* __restrict__ cot_zy_m,
    double* __restrict__ grad_fx, // (nz, ny, nx+1) +=
    double* __restrict__ grad_fy, // (nz, ny+1, nx) +=
    double* __restrict__ adj_zx,  // (nz+1, ny, nx+1) =
    double* __restrict__ adj_zy,  // (nz+1, ny+1, nx) =
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    int j0 = blockIdx.y * blockDim.y + threadIdx.y;
    int k0 = blockIdx.z * blockDim.z + threadIdx.z;
    MAKE_SMAG_GRID;

    // 1. grad_fx[k0, j0, i0] for k0 < nz, j0 < ny, i0 <= nx
    if (k0 < nz && j0 < ny && i0 <= nx) {
        double gfx = 0.0;
        for (int io_base = i0 - 1; io_base <= i0; ++io_base) {
            int io = boundary_x ? io_base : PERIODIC(io_base, nx);
            if (boundary_x && (io < 0 || io >= nx)) continue;
            if (sg_iu(q, io + 1) == i0) gfx +=  q.rdx * cot_divh_s[I3(k0, j0, io, ny, nx)];
            if (sg_iu(q, io)     == i0) gfx += -q.rdx * cot_divh_s[I3(k0, j0, io, ny, nx)];
            int cnt = (sg_iu(q, io + 1) == i0 ? 1 : 0) + (sg_iu(q, io) == i0 ? 1 : 0);
            if (cnt > 0) {
                if (k0 >= 1 && k0 <= nz - 1) {
                    double cm = cot_h1_diff[I3(k0 - 1, j0, io, ny, nx)] - cot_h1_diff[I3(k0, j0, io, ny, nx)];
                    gfx += 0.5 * (double)cnt * (double)fnm[k0] * cm;
                }
                if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                    double cm = cot_h1_diff[I3(k0, j0, io, ny, nx)] - cot_h1_diff[I3(k0 + 1, j0, io, ny, nx)];
                    gfx += 0.5 * (double)cnt * (double)fnp[k0 + 1] * cm;
                }
            }
        }
        grad_fx[I3S(k0, j0, i0, ny, nx + 1)] += gfx;
    }

    // 2. grad_fy[k0, j0, i0] for k0 < nz, j0 <= ny, i0 < nx
    if (k0 < nz && j0 <= ny && i0 < nx) {
        double gfy = 0.0;
        for (int jo_base = j0 - 1; jo_base <= j0; ++jo_base) {
            int jo = boundary_y ? jo_base : PERIODIC(jo_base, ny);
            if (boundary_y && (jo < 0 || jo >= ny)) continue;
            if (sg_jv(q, jo + 1) == j0) gfy +=  q.rdy * cot_divh_s[I3(k0, jo, i0, ny, nx)];
            if (sg_jv(q, jo)     == j0) gfy += -q.rdy * cot_divh_s[I3(k0, jo, i0, ny, nx)];
            int cnt = (sg_jv(q, jo + 1) == j0 ? 1 : 0) + (sg_jv(q, jo) == j0 ? 1 : 0);
            if (cnt > 0) {
                if (k0 >= 1 && k0 <= nz - 1) {
                    double cm = cot_h2_diff[I3(k0 - 1, jo, i0, ny, nx)] - cot_h2_diff[I3(k0, jo, i0, ny, nx)];
                    gfy += 0.5 * (double)cnt * (double)fnm[k0] * cm;
                }
                if (k0 + 1 >= 1 && k0 + 1 <= nz - 1) {
                    double cm = cot_h2_diff[I3(k0, jo, i0, ny, nx)] - cot_h2_diff[I3(k0 + 1, jo, i0, ny, nx)];
                    gfy += 0.5 * (double)cnt * (double)fnp[k0 + 1] * cm;
                }
            }
        }
        grad_fy[I3S(k0, j0, i0, ny + 1, nx)] += gfy;
    }

    // 3. adj_zx[k0, j0, i0] for k0 <= nz, j0 < ny, i0 <= nx
    if (k0 <= nz && j0 < ny && i0 <= nx) {
        double a = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            for (int di = -1; di <= 0; ++di) {
                int io = i0 + di;
                if (io >= 0 && io < nx) a += 0.25 * cot_zx_m[I3(ko, j0, io, ny, nx)];
            }
        }
        adj_zx[I3S(k0, j0, i0, ny, nx + 1)] = a;
    }

    // 4. adj_zy[k0, j0, i0] for k0 <= nz, j0 <= ny, i0 < nx
    if (k0 <= nz && j0 <= ny && i0 < nx) {
        double a = 0.0;
        for (int dk = -1; dk <= 0; ++dk) {
            int ko = k0 + dk;
            if (ko < 0 || ko >= nz) continue;
            for (int dj = -1; dj <= 0; ++dj) {
                int jo = j0 + dj;
                if (jo >= 0 && jo < ny) a += 0.25 * cot_zy_m[I3(ko, jo, i0, ny, nx)];
            }
        }
        adj_zy[I3S(k0, j0, i0, ny + 1, nx)] = a;
    }
}

extern "C" __global__
void wrf_smag_hd_s_jvp(
    SMAG_GRID_PARAMS,
    const double* __restrict__ dphp,
    const real* __restrict__ fx, const double* __restrict__ dfx,
    const real* __restrict__ fy, const double* __restrict__ dfy,
    const double* __restrict__ dtend_in, double* __restrict__ dtend_out,
    int nz, int ny, int nx, int phb3d, int boundary_x, int boundary_y)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z * blockDim.z + threadIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    MAKE_SMAG_GRID;

    auto fx_d = [&](int kk, int jj, int ii) -> D2 {
        size_t h = I3S(kk, sg_iy(q, jj), sg_iu(q, ii), ny, nx + 1);
        return D2((double)fx[h], dfx ? dfx[h] : 0.0);
    };
    auto fy_d = [&](int kk, int jj, int ii) -> D2 {
        size_t h = I3S(kk, sg_jv(q, jj), sg_ix(q, ii), ny + 1, nx);
        return D2((double)fy[h], dfy ? dfy[h] : 0.0);
    };
    auto h1m = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(fx_d(kw,jj,ii+1)+fx_d(kw,jj,ii)) + (double)fnp[kw]*(fx_d(kw-1,jj,ii+1)+fx_d(kw-1,jj,ii)));
    };
    auto h2m = [&](int kw, int jj, int ii) -> D2 {
        if (kw <= 0 || kw >= nz) return D2(0.0);
        return 0.5*((double)fnm[kw]*(fy_d(kw,jj+1,ii)+fy_d(kw,jj,ii)) + (double)fnp[kw]*(fy_d(kw-1,jj+1,ii)+fy_d(kw-1,jj,ii)));
    };

    double map = (double)msft[(size_t)j*nx+i];
    D2 zxm = 0.25*(d2_zx(q,dphp,k,j,i)+d2_zx(q,dphp,k,j,i+1)+d2_zx(q,dphp,k+1,j,i)+d2_zx(q,dphp,k+1,j,i+1));
    D2 zym = 0.25*(d2_zy(q,dphp,k,j,i)+d2_zy(q,dphp,k,j+1,i)+d2_zy(q,dphp,k+1,j,i)+d2_zy(q,dphp,k+1,j+1,i));
    D2 rz = d2_rdzw(q, dphp, k, j, i);
    D2 divh = (map*q.rdx)*(fx_d(k,j,i+1)-fx_d(k,j,i)) + (map*q.rdy)*(fy_d(k,j+1,i)-fy_d(k,j,i));
    D2 divz = (map*zxm*(h1m(k+1,j,i)-h1m(k,j,i)) + map*zym*(h2m(k+1,j,i)-h2m(k,j,i))) * rz;
    D2 inc = (SMAG_G / ((double)dnw[k] * rz)) * (divh - divz);
    size_t idx = I3(k, j, i, ny, nx);
    dtend_out[idx] = (dtend_in ? dtend_in[idx] : 0.0) + inc.d;
}
