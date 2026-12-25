// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's dycore kernels (dycore.cu, diagnostics.cu, coriolis_map.cu, face_mass.cu, held_heating.cu, surface_w.cu, openbc.cu, rk_bookkeeping.cu, tendency_coupling.py).
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// Exact Forward-Mode JVP (Tangent-Linear) CUDA Kernels
// Family 1: dycore_core
//
// Used for Gate 2 exact dot-product identity verification: <J*dx, dy> == <dx, J^T*dy>
// Every JVP kernel runs in FP64 internal precision matching the exact linearized
// forward mathematics of the real gpuwm CUDA kernels.

// NVRTC built-in size_t and CUDA math intrinsics (no host headers required).

#define I3(k, j, i, ny, nx)   ((size_t)(k) * (size_t)(ny) * (size_t)(nx) + (size_t)(j) * (size_t)(nx) + (size_t)(i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (size_t)(ny) * (size_t)(nxs) + (size_t)(j) * (size_t)(nxs) + (size_t)(i))

static __device__ __forceinline__ double C_G()        { return (double)(9.81f); }
static __device__ __forceinline__ double C_RD()       { return (double)(287.0f); }
static __device__ __forceinline__ double C_P0()       { return (double)(100000.0f); }
static __device__ __forceinline__ double C_GAMMA()    { return (double)(1.4f); }
static __device__ __forceinline__ double C_RVOVRD()   { return (double)(1.6083624362945557f); }
static __device__ __forceinline__ double C_RERADIUS() { return (double)(1.5698587127158556e-07f); }
static __device__ __forceinline__ double C_WDAMP_A()  { return (double)(0.3f); }
static __device__ __forceinline__ double C_PI()       { return 3.141592653589793; }

static __device__ __forceinline__ double base_val(const float* field, int k, size_t c, size_t st, int base3d) {
    return (double)field[base3d ? (size_t)k * st + c : (size_t)k];
}

// ============================================================================
// 1. calc_p_alpha_jvp
// ============================================================================
extern "C" __global__
void calc_p_alpha_jvp(
    const float* __restrict__ thp, const float* __restrict__ php,
    const float* __restrict__ mup, const float* __restrict__ thb,
    const float* __restrict__ phb, const float* __restrict__ dphbr,
    const float* __restrict__ alb, const float* __restrict__ rdnw,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c3h, const float* __restrict__ c4h,
    const float* __restrict__ c3f, const float* __restrict__ c4f,
    const float* __restrict__ dc3f, const float* __restrict__ dc4f,
    const float* __restrict__ mub, const float* __restrict__ qv,
    float p_top_f, int hypso, int moist, int base3d,
    int nz, int ny, int nx, int j0, int i0, int nyw, int nxw,
    const double* __restrict__ d_thp, const double* __restrict__ d_php,
    const double* __restrict__ d_mup, const double* __restrict__ d_qv,
    const double* __restrict__ d_p_in, const double* __restrict__ d_al_in, const double* __restrict__ d_alt_in,
    double* __restrict__ d_p, double* __restrict__ d_al, double* __restrict__ d_alt)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    size_t st = (size_t)ny * nx;
    if (!(j >= j0 && j < j0 + nyw && i >= i0 && i < i0 + nxw)) {
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + col;
            d_p[h]   = d_p_in   ? d_p_in[h]   : 0.0;
            d_al[h]  = d_al_in  ? d_al_in[h]  : 0.0;
            d_alt[h] = d_alt_in ? d_alt_in[h] : 0.0;
        }
        return;
    }
    size_t kstr = base3d ? st : 1;
    size_t coff = base3d ? (size_t)col : 0;
    double mu = (double)mub[col] + (double)mup[col];
    double dmu = d_mup[col];
    double p_top = (double)p_top_f;
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + col;
        size_t hp = (size_t)(k + 1) * st + col;
        size_t b = (size_t)k * kstr + coff;
        size_t bp = (size_t)(k + 1) * kstr + coff;

        double th0 = (double)thb[b] + (double)thp[h];
        double qfac = moist ? (1.0 + C_RVOVRD() * (double)qv[h]) : 1.0;
        double th = th0 * qfac;
        double dth = d_thp[h] * qfac + (moist && d_qv ? th0 * C_RVOVRD() * d_qv[h] : 0.0);

        double dphb = ((double)phb[bp] - (double)phb[b]) + (double)dphbr[b];
        double dph = dphb + ((double)php[hp] - (double)php[h]);
        double ddph = d_php[hp] - d_php[h];

        double a, da;
        if (hypso == 2) {
            double pfu = (double)c3f[k + 1] * mu + (double)c4f[k + 1] + p_top;
            double dpf = (double)dc3f[k] * mu + (double)dc4f[k];
            double phm = (double)c3h[k] * mu + (double)c4h[k] + p_top;
            double L = log1p(dpf / pfu);
            a = dph / (phm * L);
            double dL_dmu = ((double)dc3f[k] * pfu - dpf * (double)c3f[k + 1]) / (pfu * (pfu + dpf));
            da = ddph / (phm * L) - a * ((double)c3h[k] / phm + dL_dmu / L) * dmu;
        } else {
            double denom = (double)c1h[k] * mu + (double)c2h[k];
            a = -dph * (double)rdnw[k] / denom;
            da = (-ddph * (double)rdnw[k] - a * (double)c1h[k] * dmu) / denom;
        }
        double ratio = (C_RD() * th) / (C_P0() * a);
        double pval = C_P0() * pow(ratio, C_GAMMA());
        d_alt[h] = da;
        d_al[h]  = da;
        d_p[h]   = C_GAMMA() * pval * (dth / th - da / a);
    }
}

// ============================================================================
// 2. average_mass_faces_jvp
// ============================================================================
extern "C" __global__
void average_mass_faces_jvp(
    const double* __restrict__ d_mu, double* __restrict__ d_out,
    int ny, int nx, int yface)
{
    int at = blockIdx.x * blockDim.x + threadIdx.x;
    int width = nx + (yface ? 0 : 1);
    int height = ny + (yface ? 1 : 0);
    if (at >= width * height) return;
    int j = at / width;
    int i = at - j * width;
    int jj = j % ny;
    int ii = i % nx;
    int oj = yface ? (jj + ny - 1) % ny : jj;
    int oi = yface ? ii : (ii + nx - 1) % nx;
    d_out[at] = 0.5 * (d_mu[jj * nx + ii] + d_mu[oj * nx + oi]);
}

// ============================================================================
// 3. glue_total_theta_jvp
// ============================================================================
extern "C" __global__
void glue_total_theta_jvp(
    const double* __restrict__ d_thb, const double* __restrict__ d_thp,
    double* __restrict__ d_dst, unsigned long long n, int ncol, int full)
{
    unsigned long long at = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    d_dst[at] = (d_thb ? d_thb[full ? at : (at / (unsigned long long)ncol)] : 0.0) + d_thp[at];
}

// ============================================================================
// 4. add_held_heating_jvp
// ============================================================================
extern "C" __global__
void add_held_heating_jvp(
    const float* __restrict__ hd, const float* __restrict__ mub, const float* __restrict__ mup,
    const float* __restrict__ c1, const float* __restrict__ c2, const float* __restrict__ msft,
    const double* __restrict__ d_rth_in, const double* __restrict__ d_hd, const double* __restrict__ d_mup,
    double* __restrict__ d_rth_out, unsigned long long n, int ncol, int mapped)
{
    unsigned long long at = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    int col = (int)(at % (unsigned long long)ncol);
    int k   = (int)(at / (unsigned long long)ncol);
    double mu = (double)mub[col] + (double)mup[col];
    double coupling = (double)c1[k] * mu + (double)c2[k];
    double d_coupling = (double)c1[k] * d_mup[col];
    double inv_msf = mapped ? (1.0 / (double)msft[col]) : 1.0;
    double d_heat = (d_coupling * (double)hd[at] + coupling * d_hd[at]) * inv_msf;
    d_rth_out[at] = (d_rth_in ? d_rth_in[at] : 0.0) + d_heat;
}

// ============================================================================
// 5. w_damp_jvp
// ============================================================================
extern "C" __global__
void w_damp_jvp(
    const float* __restrict__ ww, const float* __restrict__ w,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ rdnw,
    float dt_f, float w_damp_on_f, float w_crit_cfl_f,
    int nz, int ny, int nx,
    const double* __restrict__ d_rw_t_in, const double* __restrict__ d_ww, const double* __restrict__ d_mup,
    double* __restrict__ d_rw_t_out)
{
    int plane = ny * nx;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (nz + 1) * plane) return;
    int k = tid / plane;
    int c = tid - k * plane;
    double val = d_rw_t_in ? d_rw_t_in[tid] : 0.0;
    if (k >= 1 && k < nz) {
        float m_f = __fadd_rn(__fmul_rn(c1f[k], __fadd_rn(mub2d[c], mup[c])), c2f[k]);
        float raw_f = __fmul_rn(__fmul_rn(__fdiv_rn(ww[tid], m_f), rdnw[k]), dt_f);
        if (fabsf(raw_f) > w_damp_on_f) {
            double sgn_w = (double)copysignf(1.0f, w[tid]);
            double sgn_raw = (double)copysignf(1.0f, raw_f);
            double d_term = sgn_w * C_WDAMP_A() * (sgn_raw * (double)rdnw[k] * (double)dt_f * d_ww[tid]
                          - (double)w_crit_cfl_f * (double)c1f[k] * d_mup[c]);
            val -= d_term;
        }
    }
    d_rw_t_out[tid] = val;
}

// ============================================================================
// 6. set_surface_w_jvp
// ============================================================================
extern "C" __global__
void set_surface_w_jvp(
    const float* __restrict__ ht, const float* __restrict__ msft,
    float cf1, float cf2, float cf3, float half_rdx, float half_rdy,
    int mapped, int bx, int by, int nz, int ny, int nx,
    const double* __restrict__ d_u, const double* __restrict__ d_v, const double* __restrict__ d_w_in,
    double* __restrict__ d_w_out)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)(nz + 1) * st) return;
    if (tid >= st) {
        d_w_out[tid] = d_w_in ? d_w_in[tid] : 0.0;
        return;
    }
    int col = (int)tid;
    int j = col / nx, i = col - j * nx;
    int uplane = ny * (nx + 1);
    int vplane = (ny + 1) * nx;
    int ul = j * (nx + 1) + i;
    int vb = j * nx + i;
    double duc0 = (double)cf1 * d_u[ul]     + (double)cf2 * d_u[uplane + ul]     + (double)cf3 * d_u[2 * uplane + ul];
    double duc1 = (double)cf1 * d_u[ul + 1] + (double)cf2 * d_u[uplane + ul + 1] + (double)cf3 * d_u[2 * uplane + ul + 1];
    double dvc0 = (double)cf1 * d_v[vb]      + (double)cf2 * d_v[vplane + vb]      + (double)cf3 * d_v[2 * vplane + vb];
    double dvc1 = (double)cf1 * d_v[vb + nx] + (double)cf2 * d_v[vplane + vb + nx] + (double)cf3 * d_v[2 * vplane + vb + nx];
    double dyn = (double)ht[((j + 1) % ny) * nx + i] - (double)ht[col];
    double dys = (double)ht[col] - (double)ht[((j + ny - 1) % ny) * nx + i];
    double dxe = (double)ht[j * nx + (i + 1) % nx] - (double)ht[col];
    double dxw = (double)ht[col] - (double)ht[j * nx + (i + nx - 1) % nx];
    if (by && j == 0) dys = 0.0;
    if (by && j == ny - 1) dyn = 0.0;
    if (bx && i == 0) dxw = 0.0;
    if (bx && i == nx - 1) dxe = 0.0;
    double out = (double)half_rdy * (dyn * dvc1 + dys * dvc0) + (double)half_rdx * (dxe * duc1 + dxw * duc0);
    if (mapped) out *= (double)msft[col];
    d_w_out[col] = out;
}

// ============================================================================
// 7. couple_mass_rates_jvp & couple_faces_jvp
// ============================================================================
extern "C" __global__
void couple_mass_rates_jvp(
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ in0, const float* __restrict__ in1,
    const float* __restrict__ in2, const float* __restrict__ in3,
    const float* __restrict__ in4, const float* __restrict__ in5,
    const double* __restrict__ d_mut,
    const double* __restrict__ din0, const double* __restrict__ din1,
    const double* __restrict__ din2, const double* __restrict__ din3,
    const double* __restrict__ din4, const double* __restrict__ din5,
    double* __restrict__ dout0, double* __restrict__ dout1,
    double* __restrict__ dout2, double* __restrict__ dout3,
    double* __restrict__ dout4, double* __restrict__ dout5,
    const unsigned int present, const unsigned int wanted,
    const int nslot, const int theta_slot,
    const float* __restrict__ du, const float* __restrict__ dv,
    const double* __restrict__ d_du, const double* __restrict__ d_dv,
    double* __restrict__ d_mu, double* __restrict__ d_mv,
    const int momentum, const int mask_ring, const int has_msf,
    const long long nz, const long long ny, const long long nx)
{
    const long long plane = ny * nx;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nz * plane) return;
    const long long k = idx / plane;
    const long long cell = idx - k * plane;
    const long long j = cell / nx;
    const long long i = cell - j * nx;
    const double chm = (double)c1h[k] * (double)mut[cell] + (double)c2h[k];
    const double dchm = (double)c1h[k] * d_mut[cell];
    if (momentum) {
        d_mu[idx] = dchm * (double)du[idx] + chm * d_du[idx];
        d_mv[idx] = dchm * (double)dv[idx] + chm * d_dv[idx];
    }
    const bool ring = mask_ring && (j == 0 || j == ny - 1 || i == 0 || i == nx - 1);
    const float* const ins[6]   = {in0, in1, in2, in3, in4, in5};
    const double* const dins[6] = {din0, din1, din2, din3, din4, din5};
    double* const douts[6]      = {dout0, dout1, dout2, dout3, dout4, dout5};
    for (int s = 0; s < nslot; ++s) {
        if (!((wanted >> s) & 1u)) continue;
        double val = 0.0;
        if (!ring && ((present >> s) & 1u)) {
            val = dchm * (double)ins[s][idx] + chm * dins[s][idx];
            if (s == theta_slot && has_msf) val /= (double)msft[cell];
        }
        douts[s][idx] = val;
    }
}

extern "C" __global__
void couple_faces_jvp(
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    const double* __restrict__ d_mu, const double* __restrict__ d_mv,
    double* __restrict__ d_ru, double* __restrict__ d_rv,
    const int mask_ring, const int open_x, const int open_y, const int has_msf,
    const long long nz, const long long ny, const long long nx)
{
    const long long nu = nz * ny * (nx + 1);
    const long long nv = nz * (ny + 1) * nx;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nu) {
        const long long row = nx + 1;
        const long long k = idx / (ny * row);
        const long long r = idx - k * ny * row;
        const long long j = r / row;
        const long long f = r - j * row;
        const long long e = (f == nx) ? 0 : f;
        const long long w = (e == 0) ? nx - 1 : e - 1;
        const long long base = (k * ny + j) * nx;
        double val = 0.5 * (d_mu[base + e] + d_mu[base + w]);
        if (mask_ring) {
            if (j == 0 || j == ny - 1 || f == 0 || f == nx) val = 0.0;
        } else if (open_x) {
            if (f == 0 || f == nx) val = 0.0;
        }
        if (has_msf) {
            bool closed = !(mask_ring || open_x) && (f == nx);
            val /= (double)msfu[j * row + (closed ? 0 : f)];
        }
        d_ru[idx] = val;
        return;
    }
    const long long t = idx - nu;
    if (t >= nv) return;
    const long long k = t / ((ny + 1) * nx);
    const long long r = t - k * (ny + 1) * nx;
    const long long g = r / nx;
    const long long i = r - g * nx;
    const long long e = (g == ny) ? 0 : g;
    const long long s = (e == 0) ? ny - 1 : e - 1;
    const long long base = k * ny * nx;
    double val = 0.5 * (d_mv[base + e * nx + i] + d_mv[base + s * nx + i]);
    if (mask_ring) {
        if (g == 0 || g == ny || i == 0 || i == nx - 1) val = 0.0;
    } else if (open_y) {
        if (g == 0 || g == ny) val = 0.0;
    }
    if (has_msf) {
        bool closed = !(mask_ring || open_y) && (g == ny);
        val /= (double)msfv[(closed ? 0 : g) * nx + i];
    }
    d_rv[t] = val;
}

// ============================================================================
// 8. slow_buoyancy_jvp
// ============================================================================
static __device__ __forceinline__
double q_tot_f(const float* qv, const float* qc, const float* qr,
               const float* qi, const float* qs, const float* qg, const float* qh,
               size_t ix, int mm)
{
    double q = (double)qv[ix] + (double)qc[ix] + (double)qr[ix];
    if (mm >= 2) q += (double)qi[ix] + (double)qs[ix] + (double)qg[ix];
    if (mm == 3) q += (double)qh[ix];
    return q;
}

static __device__ __forceinline__
double q_tot_d(const double* qv, const double* qc, const double* qr,
               const double* qi, const double* qs, const double* qg, const double* qh,
               size_t ix, int mm)
{
    double q = qv[ix] + qc[ix] + qr[ix];
    if (mm >= 2) q += qi[ix] + qs[ix] + qg[ix];
    if (mm == 3) q += qh[ix];
    return q;
}

extern "C" __global__
void slow_buoyancy_jvp(
    const float* __restrict__ p, const float* __restrict__ pb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ qv, const float* __restrict__ qc, const float* __restrict__ qr,
    const float* __restrict__ qi, const float* __restrict__ qs, const float* __restrict__ qg, const float* __restrict__ qh,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ c1f, const float* __restrict__ c2f, const float* __restrict__ msft,
    int moist_mode, int has_msf, int base3d, int nz, int ny, int nx,
    const double* __restrict__ d_rw_t_in, const double* __restrict__ d_p, const double* __restrict__ d_mup,
    const double* __restrict__ d_qv, const double* __restrict__ d_qc, const double* __restrict__ d_qr,
    const double* __restrict__ d_qi, const double* __restrict__ d_qs, const double* __restrict__ d_qg, const double* __restrict__ d_qh,
    double* __restrict__ d_rw_t_out)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)(nz + 1) * st) return;
    int k = (int)(tid / st);
    size_t c = tid - (size_t)k * st;
    if (k == 0) {
        d_rw_t_out[tid] = d_rw_t_in ? d_rw_t_in[tid] : 0.0;
        return;
    }
    double scale = has_msf ? (C_G() / (double)msft[c]) : C_G();
    double d_term = -(double)c1f[k] * d_mup[c];
    if (k == nz) {
        size_t top = (size_t)(nz - 1) * st + c;
        size_t below = top - st;
        double cqw = 0.0, dcqw = 0.0;
        if (moist_mode) {
            cqw  = 0.5 * (q_tot_f(qv, qc, qr, qi, qs, qg, qh, top, moist_mode) + q_tot_f(qv, qc, qr, qi, qs, qg, qh, below, moist_mode));
            dcqw = 0.5 * (q_tot_d(d_qv, d_qc, d_qr, d_qi, d_qs, d_qg, d_qh, top, moist_mode) + q_tot_d(d_qv, d_qc, d_qr, d_qi, d_qs, d_qg, d_qh, below, moist_mode));
        }
        double cq1 = 1.0 / (1.0 + cqw);
        double dcq1 = -cq1 * cq1 * dcqw;
        double pp_top = (double)p[top] - base_val(pb, nz - 1, c, st, base3d);
        d_term += dcq1 * 2.0 * (double)rdnw[nz - 1] * (-pp_top) + cq1 * 2.0 * (double)rdnw[nz - 1] * (-d_p[top]);
        if (moist_mode) {
            double base_mass = (double)c1f[nz] * (double)mub2d[c] + (double)c2f[nz];
            d_term -= (cq1 * cq1 * dcqw) * base_mass;
        }
    } else {
        size_t im = tid - st;
        double dp  = ((double)p[tid] - base_val(pb, k, c, st, base3d)) - ((double)p[im] - base_val(pb, k - 1, c, st, base3d));
        double ddp = d_p[tid] - d_p[im];
        if (moist_mode) {
            double cqw  = 0.5 * (q_tot_f(qv, qc, qr, qi, qs, qg, qh, tid, moist_mode) + q_tot_f(qv, qc, qr, qi, qs, qg, qh, im, moist_mode));
            double dcqw = 0.5 * (q_tot_d(d_qv, d_qc, d_qr, d_qi, d_qs, d_qg, d_qh, tid, moist_mode) + q_tot_d(d_qv, d_qc, d_qr, d_qi, d_qs, d_qg, d_qh, im, moist_mode));
            double cq1 = 1.0 / (1.0 + cqw);
            double dcq1 = -cq1 * cq1 * dcqw;
            d_term += (dcq1 * dp + cq1 * ddp) * (double)rdn[k];
            double base_mass = (double)c1f[k] * (double)mub2d[c] + (double)c2f[k];
            d_term -= (cq1 * cq1 * dcqw) * base_mass;
        } else {
            d_term += (double)rdn[k] * ddp;
        }
    }
    d_rw_t_out[tid] = (d_rw_t_in ? d_rw_t_in[tid] : 0.0) + scale * d_term;
}

// ============================================================================
// 9. small_step_init_column_jvp
// ============================================================================
extern "C" __global__
void small_step_init_column_jvp(
    const float* __restrict__ w0, const float* __restrict__ w,
    const float* __restrict__ thp0, const float* __restrict__ thp,
    const float* __restrict__ php0, const float* __restrict__ php,
    const float* __restrict__ p, const float* __restrict__ alt,
    const float* __restrict__ mup0, const float* __restrict__ mup,
    const float* __restrict__ mub2d, const float* __restrict__ thb,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ rdnw, const float* __restrict__ msft,
    int has_msf, int base3d, int nz, int ny, int nx,
    const double* __restrict__ d_w0, const double* __restrict__ d_w,
    const double* __restrict__ d_thp0, const double* __restrict__ d_thp,
    const double* __restrict__ d_php0, const double* __restrict__ d_php,
    const double* __restrict__ d_p, const double* __restrict__ d_alt,
    const double* __restrict__ d_mup0, const double* __restrict__ d_mup,
    double* __restrict__ d_w_pp, double* __restrict__ d_th_pp,
    double* __restrict__ d_ph_pp, double* __restrict__ d_mu_pp,
    double* __restrict__ d_al_pp, double* __restrict__ d_p_pp, double* __restrict__ d_p_pp_old)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mut = (double)mub2d[c] + (double)mup0[c];
    double mus = (double)mub2d[c] + (double)mup[c];
    double mupp = (double)mup0[c] - (double)mup[c];
    double dmut = d_mup0[c];
    double dmus = d_mup[c];
    double dmupp = d_mup0[c] - d_mup[c];
    d_mu_pp[c] = dmupp;
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;

    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double cft = (double)c1f[k] * mut + (double)c2f[k];
        double cfs = (double)c1f[k] * mus + (double)c2f[k];
        double dcft = (double)c1f[k] * dmut;
        double dcfs = (double)c1f[k] * dmus;
        d_w_pp[f] = ((dcft * (double)w0[f] + cft * d_w0[f]) - (dcfs * (double)w[f] + cfs * d_w[f])) * inv_msf;
        d_ph_pp[f] = d_php0[f] - d_php[f];
    }
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        size_t hp = h + st;
        size_t b = (size_t)k * bstr + boff;
        double cht = (double)c1h[k] * mut + (double)c2h[k];
        double chs = (double)c1h[k] * mus + (double)c2h[k];
        double dcht = (double)c1h[k] * dmut;
        double dchs = (double)c1h[k] * dmus;
        double tht = (double)thb[b] + (double)thp0[h];
        double ths = (double)thb[b] + (double)thp[h];
        double thpp = cht * tht - chs * ths;
        double dthpp = (dcht * tht + cht * d_thp0[h]) - (dchs * ths + chs * d_thp[h]);
        d_th_pp[h] = dthpp;

        double alt_v = (double)alt[h], dalt_v = d_alt[h];
        double p_v = (double)p[h], dp_v = d_p[h];
        double c2a = C_GAMMA() * p_v / alt_v;
        double dc2a = C_GAMMA() * (dp_v * alt_v - p_v * dalt_v) / (alt_v * alt_v);

        double al0 = (double)c1h[k] * mupp, dal0 = (double)c1h[k] * dmupp;
        double al1 = alt_v * al0, dal1 = dalt_v * al0 + alt_v * dal0;
        double dph = ((double)php0[hp] - (double)php[hp]) - ((double)php0[h] - (double)php[h]);
        double ddph = d_ph_pp[hp] - d_ph_pp[h];
        double al2 = (double)rdnw[k] * dph, dal2 = (double)rdnw[k] * ddph;
        double al = -(al1 + al2) / cht;
        double dal = (-(dal1 + dal2) - al * dcht) / cht;
        d_al_pp[h] = dal;

        double p1 = al0 * ths, dp1 = dal0 * ths + al0 * d_thp[h];
#ifdef AD_SINGLE
        // the same form as small_step_init_column_bwd's
        double dth = (double)thp0[h] - (double)thp[h];
        double p2 = cht * dth, dp2 = dthpp - dp1;
        double dp3 = dalt_v * p2 + alt_v * dp2;
        double p4 = cht * ths, dp4 = dcht * ths + cht * d_thp[h];
        double p5 = alt_v * dth / ths, dp5 = (dp3 - p5 * dp4) / p4;
#else
        double p2 = thpp - p1, dp2 = dthpp - dp1;
        double p3 = alt_v * p2, dp3 = dalt_v * p2 + alt_v * dp2;
        double p4 = cht * ths, dp4 = dcht * ths + cht * d_thp[h];
        double p5 = p3 / p4, dp5 = (dp3 - p5 * dp4) / p4;
#endif
        double p6 = p5 - al, dp6 = dp5 - dal;
        double dpnew = dc2a * p6 + c2a * dp6;
        d_p_pp[h] = dpnew;
        d_p_pp_old[h] = dpnew;
    }
}

// ============================================================================
// 10. small_step_finish_column_jvp
// ============================================================================
extern "C" __global__
void small_step_finish_column_jvp(
    const float* __restrict__ w_pre, const float* __restrict__ thp_pre, const float* __restrict__ mup_pre,
    const float* __restrict__ w_pp, const float* __restrict__ th_pp, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d, const float* __restrict__ thb,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ msft, const float* __restrict__ h_diabatic,
    float hdiab_dt_f, int remove_hdiab, int has_msf, int base3d, int nz, int ny, int nx,
    const double* __restrict__ d_w_in, const double* __restrict__ d_thp_in,
    const double* __restrict__ d_php_in, const double* __restrict__ d_mup_in,
    const double* __restrict__ d_w_pp, const double* __restrict__ d_th_pp,
    const double* __restrict__ d_ph_pp, const double* __restrict__ d_mu_pp,
    const double* __restrict__ d_hdiab,
    double* __restrict__ d_w_out, double* __restrict__ d_thp_out,
    double* __restrict__ d_php_out, double* __restrict__ d_mup_out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;
    double mus = (double)mub2d[c] + (double)mup_pre[c];
    double mun = mus + (double)mu_pp[c];
    double dmus = d_mup_in[c];
    double dmun = dmus + d_mu_pp[c];
    double msf = has_msf ? (double)msft[c] : 1.0;
    double hdiab_dt = (double)hdiab_dt_f;

    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + c;
        double cs = (double)c1f[k] * mus + (double)c2f[k];
        double cn = (double)c1f[k] * mun + (double)c2f[k];
        double dcs = (double)c1f[k] * dmus;
        double dcn = (double)c1f[k] * dmun;
        double pp = (double)w_pp[f] * msf, dpp = d_w_pp[f] * msf;
        double w_out = (cs * (double)w_pre[f] + pp) / cn;
        d_w_out[f] = ((dcs * (double)w_pre[f] + cs * d_w_in[f] + dpp) - w_out * dcn) / cn;
        d_php_out[f] = d_php_in[f] + d_ph_pp[f];
    }
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + c;
        size_t b = (size_t)k * bstr + boff;
        double cs = (double)c1h[k] * mus + (double)c2h[k];
        double cn = (double)c1h[k] * mun + (double)c2h[k];
        double dcs = (double)c1h[k] * dmus;
        double dcn = (double)c1h[k] * dmun;
        double theta = (double)thb[b] + (double)thp_pre[h];
        double num = cs * theta + (double)th_pp[h];
        double dnum = dcs * theta + cs * d_thp_in[h] + d_th_pp[h];
        if (remove_hdiab) {
            num  -= hdiab_dt * cs * (double)h_diabatic[h];
            dnum -= hdiab_dt * (dcs * (double)h_diabatic[h] + cs * (d_hdiab ? d_hdiab[h] : 0.0));
        }
        double quot = num / cn;
        d_thp_out[h] = (dnum - quot * dcn) / cn;
    }
    d_mup_out[c] = d_mup_in[c] + d_mu_pp[c];
}

// ============================================================================
// 11. small_step_init_uv_jvp
// ============================================================================
extern "C" __global__
void small_step_init_uv_jvp(
    const float* __restrict__ u0, const float* __restrict__ v0,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup0, const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ d_u0, const double* __restrict__ d_v0,
    const double* __restrict__ d_u, const double* __restrict__ d_v,
    const double* __restrict__ d_mup0, const double* __restrict__ d_mup,
    double* __restrict__ d_u_pp, double* __restrict__ d_v_pp)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf, i = r - j * nxf;
    if (j < ny) {
        int ia = boundary_x ? min(i, nx - 1) : (i % nx);
        int ib = boundary_x ? max(i - 1, 0)  : ((i - 1 + nx) % nx);
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        double mtf = 0.5 * (((double)mub2d[ca] + (double)mup0[ca]) + ((double)mub2d[cb] + (double)mup0[cb]));
        double msf = 0.5 * (((double)mub2d[ca] + (double)mup[ca])  + ((double)mub2d[cb] + (double)mup[cb]));
        double dmtf = 0.5 * (d_mup0[ca] + d_mup0[cb]);
        double dmsf = 0.5 * (d_mup[ca]  + d_mup[cb]);
        double ct = (double)c1h[k] * mtf + (double)c2h[k], dct = (double)c1h[k] * dmtf;
        double cs = (double)c1h[k] * msf + (double)c2h[k], dcs = (double)c1h[k] * dmsf;
        size_t ix = I3S(k, j, i, ny, nxf);
        double val = (dct * (double)u0[ix] + ct * d_u0[ix]) - (dcs * (double)u[ix] + cs * d_u[ix]);
        if (has_msf) val /= (double)msfu[(size_t)j * nxf + i];
        d_u_pp[ix] = val;
    }
    if (i < nx) {
        int ja = boundary_y ? min(j, ny - 1) : (j % ny);
        int jb = boundary_y ? max(j - 1, 0)  : ((j - 1 + ny) % ny);
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        double mtf = 0.5 * (((double)mub2d[ca] + (double)mup0[ca]) + ((double)mub2d[cb] + (double)mup0[cb]));
        double msf = 0.5 * (((double)mub2d[ca] + (double)mup[ca])  + ((double)mub2d[cb] + (double)mup[cb]));
        double dmtf = 0.5 * (d_mup0[ca] + d_mup0[cb]);
        double dmsf = 0.5 * (d_mup[ca]  + d_mup[cb]);
        double ct = (double)c1h[k] * mtf + (double)c2h[k], dct = (double)c1h[k] * dmtf;
        double cs = (double)c1h[k] * msf + (double)c2h[k], dcs = (double)c1h[k] * dmsf;
        size_t ix = I3S(k, j, i, nyf, nx);
        double val = (dct * (double)v0[ix] + ct * d_v0[ix]) - (dcs * (double)v[ix] + cs * d_v[ix]);
        if (has_msf) val /= (double)msfv[(size_t)j * nx + i];
        d_v_pp[ix] = val;
    }
}

// ============================================================================
// 12. small_step_finish_uv_jvp
// ============================================================================
extern "C" __global__
void small_step_finish_uv_jvp(
    const float* __restrict__ u_pre, const float* __restrict__ v_pre,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ mup, const float* __restrict__ mu_pp, const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ d_u_in, const double* __restrict__ d_v_in,
    const double* __restrict__ d_u_pp, const double* __restrict__ d_v_pp,
    const double* __restrict__ d_mup, const double* __restrict__ d_mu_pp,
    double* __restrict__ d_u_out, double* __restrict__ d_v_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf, i = r - j * nxf;
    if (j < ny) {
        int ia = boundary_x ? min(i, nx - 1) : (i % nx);
        int ib = boundary_x ? max(i - 1, 0)  : ((i - 1 + nx) % nx);
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        double msa = (double)mub2d[ca] + (double)mup[ca], msb = (double)mub2d[cb] + (double)mup[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * ((msa + (double)mu_pp[ca]) + (msb + (double)mu_pp[cb]));
        double dmsf = 0.5 * (d_mup[ca] + d_mup[cb]);
        double dmnf = dmsf + 0.5 * (d_mu_pp[ca] + d_mu_pp[cb]);
        double cs = (double)c1h[k] * msf + (double)c2h[k], dcs = (double)c1h[k] * dmsf;
        double cn = (double)c1h[k] * mnf + (double)c2h[k], dcn = (double)c1h[k] * dmnf;
        size_t ix = I3S(k, j, i, ny, nxf);
        double ms = has_msf ? (double)msfu[(size_t)j * nxf + i] : 1.0;
        double pp = (double)u_pp[ix] * ms, dpp = d_u_pp[ix] * ms;
        double u_out = (cs * (double)u_pre[ix] + pp) / cn;
        d_u_out[ix] = ((dcs * (double)u_pre[ix] + cs * d_u_in[ix] + dpp) - u_out * dcn) / cn;
    }
    if (i < nx) {
        int ja = boundary_y ? min(j, ny - 1) : (j % ny);
        int jb = boundary_y ? max(j - 1, 0)  : ((j - 1 + ny) % ny);
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        double msa = (double)mub2d[ca] + (double)mup[ca], msb = (double)mub2d[cb] + (double)mup[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * ((msa + (double)mu_pp[ca]) + (msb + (double)mu_pp[cb]));
        double dmsf = 0.5 * (d_mup[ca] + d_mup[cb]);
        double dmnf = dmsf + 0.5 * (d_mu_pp[ca] + d_mu_pp[cb]);
        double cs = (double)c1h[k] * msf + (double)c2h[k], dcs = (double)c1h[k] * dmsf;
        double cn = (double)c1h[k] * mnf + (double)c2h[k], dcn = (double)c1h[k] * dmnf;
        size_t ix = I3S(k, j, i, nyf, nx);
        double ms = has_msf ? (double)msfv[(size_t)j * nx + i] : 1.0;
        double pp = (double)v_pp[ix] * ms, dpp = d_v_pp[ix] * ms;
        double v_out = (cs * (double)v_pre[ix] + pp) / cn;
        d_v_out[ix] = ((dcs * (double)v_pre[ix] + cs * d_v_in[ix] + dpp) - v_out * dcn) / cn;
    }
}

// ============================================================================
// 13. slow_pgf_jvp
// ============================================================================
static __device__ __forceinline__
double jvp_pp(const float* p, const float* pb, int k, size_t c, size_t st, int base3d) {
    return (double)p[(size_t)k * st + c] - base_val(pb, k, c, st, base3d);
}
static __device__ __forceinline__
double jvp_dpn(const float* p, const float* pb, int kf, size_t c, size_t st, int nz, int base3d,
               const float* fnm, const float* fnp, double cf1, double cf2, double cf3, int top_lid, double cfn, double cfn1)
{
    if (kf == nz) return top_lid ? (cfn * jvp_pp(p, pb, nz - 1, c, st, base3d) + cfn1 * jvp_pp(p, pb, nz - 2, c, st, base3d)) : 0.0;
    if (kf == 0)  return cf1 * jvp_pp(p, pb, 0, c, st, base3d) + cf2 * jvp_pp(p, pb, 1, c, st, base3d) + cf3 * jvp_pp(p, pb, 2, c, st, base3d);
    return (double)fnm[kf] * jvp_pp(p, pb, kf, c, st, base3d) + (double)fnp[kf] * jvp_pp(p, pb, kf - 1, c, st, base3d);
}
static __device__ __forceinline__
double jvp_ddpn(const double* dp, int kf, size_t c, size_t st, int nz,
                const float* fnm, const float* fnp, double cf1, double cf2, double cf3, int top_lid, double cfn, double cfn1)
{
    if (kf == nz) return top_lid ? (cfn * dp[(size_t)(nz - 1) * st + c] + cfn1 * dp[(size_t)(nz - 2) * st + c]) : 0.0;
    if (kf == 0)  return cf1 * dp[c] + cf2 * dp[st + c] + cf3 * dp[2 * st + c];
    return (double)fnm[kf] * dp[(size_t)kf * st + c] + (double)fnp[kf] * dp[(size_t)(kf - 1) * st + c];
}
static __device__ __forceinline__
void pgf_face_jvp_pair(
    size_t c_a, size_t c_b, int k, size_t st, int nz, double rd, double half_rd,
    const float* p, const float* pb, const float* al, const float* alt,
    const float* php, const float* phb, const float* mup, const float* mub2d,
    const float* c1h, const float* c2h, const float* rdnw, const float* fnm, const float* fnp,
    double cf1, double cf2, double cf3, int base3d, int top_lid, double cfn, double cfn1,
    const double* dp, const double* dal, const double* dalt, const double* dphp_a, const double* dmup,
    double& term, double& dterm)
{
    size_t a = (size_t)k * st + c_a, b = (size_t)k * st + c_b;
    double muf = 0.5 * (((double)mub2d[c_a] + (double)mup[c_a]) + ((double)mub2d[c_b] + (double)mup[c_b]));
    double dmu = 0.5 * ((double)mup[c_a] + (double)mup[c_b]);
    double dmuf = 0.5 * (dmup[c_a] + dmup[c_b]);
    double ddmu = dmuf;
    double lm = (double)c1h[k] * muf + (double)c2h[k], dlm = (double)c1h[k] * dmuf;

    double br = ((double)php[a + st] - (double)php[b + st]) + ((double)php[a] - (double)php[b]);
    double dbr = (dphp_a[a + st] - dphp_a[b + st]) + (dphp_a[a] - dphp_a[b]);
    double alt_s = (double)alt[a] + (double)alt[b], dalt_s = dalt[a] + dalt[b];
    double dpp = jvp_pp(p, pb, k, c_a, st, base3d) - jvp_pp(p, pb, k, c_b, st, base3d);
    double ddpp = dp[a] - dp[b];
    br  += alt_s * dpp;
    dbr += dalt_s * dpp + alt_s * ddpp;
    double al_s = (double)al[a] + (double)al[b], dal_s = dal[a] + dal[b];
    double dpb = base_val(pb, k, c_a, st, base3d) - base_val(pb, k, c_b, st, base3d);
    br  += al_s * dpb;
    dbr += dal_s * dpb;
    double left  = half_rd * lm * br;
    double dleft = half_rd * (dlm * br + lm * dbr);

    double phh_a = 0.5 * ((double)php[a] + (double)php[a + st] + (base3d ? ((double)phb[a] + (double)phb[a + st]) : 0.0));
    double phh_b = 0.5 * ((double)php[b] + (double)php[b + st] + (base3d ? ((double)phb[b] + (double)phb[b + st]) : 0.0));
    double dphh = phh_a - phh_b;
    double ddphh = 0.5 * ((dphp_a[a] + dphp_a[a + st]) - (dphp_a[b] + dphp_a[b + st]));

    double dpf_hi  = 0.5 * (jvp_dpn(p, pb, k + 1, c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                          + jvp_dpn(p, pb, k + 1, c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double dpf_lo  = 0.5 * (jvp_dpn(p, pb, k,     c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                          + jvp_dpn(p, pb, k,     c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double ddpf_hi = 0.5 * (jvp_ddpn(dp, k + 1, c_a, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                          + jvp_ddpn(dp, k + 1, c_b, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double ddpf_lo = 0.5 * (jvp_ddpn(dp, k,     c_a, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                          + jvp_ddpn(dp, k,     c_b, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double vert  = (double)rdnw[k] * (dpf_hi - dpf_lo) - (double)c1h[k] * dmu;
    double dvert = (double)rdnw[k] * (ddpf_hi - ddpf_lo) - (double)c1h[k] * ddmu;

    double right  = rd * dphh * vert;
    double dright = rd * (ddphh * vert + dphh * dvert);
    term  = left + right;
    dterm = dleft + dright;
}

extern "C" __global__
void slow_pgf_jvp(
    const float* __restrict__ p, const float* __restrict__ pb,
    const float* __restrict__ al, const float* __restrict__ alt,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    float cf1, float cf2, float cf3, int top_lid, float cfn, float cfn1,
    const float* __restrict__ cqu, const float* __restrict__ cqv, int use_cq,
    float rdx, float rdy, float half_rdx, float half_rdy,
    int boundary_x, int boundary_y, int base3d, int nz, int ny, int nx,
    const double* __restrict__ d_ru_t_in, const double* __restrict__ d_rv_t_in,
    const double* __restrict__ d_p, const double* __restrict__ d_al, const double* __restrict__ d_alt,
    const double* __restrict__ d_php, const double* __restrict__ d_mup,
    const double* __restrict__ d_cqu, const double* __restrict__ d_cqv,
    double* __restrict__ d_ru_t_out, double* __restrict__ d_rv_t_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int rem = tid - k * nyf * nxf;
    int j = rem / nxf, i = rem - j * nxf;
    size_t st = (size_t)ny * nx;

    if (j < ny) {
        size_t out = I3S(k, j, i, ny, nxf);
        double res = d_ru_t_in ? d_ru_t_in[out] : 0.0;
        if ((!boundary_x && i <= nx) || (boundary_x && i > 0 && i < nx)) {
            int ia = (i == nx) ? 0 : i, ib = (i == 0) ? nx - 1 : i - 1;
            double term, dterm;
            pgf_face_jvp_pair((size_t)j * nx + ia, (size_t)j * nx + ib, k, st, nz, (double)rdx, (double)half_rdx,
                p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
                (double)cf1, (double)cf2, (double)cf3, base3d, top_lid, (double)cfn, (double)cfn1,
                d_p, d_al, d_alt, d_php, d_mup, term, dterm);
            if (use_cq) dterm = (d_cqu ? d_cqu[out] : 0.0) * term + (double)cqu[out] * dterm;
            res -= dterm;
        }
        d_ru_t_out[out] = res;
    }
    if (i < nx) {
        size_t out = I3S(k, j, i, nyf, nx);
        double res = d_rv_t_in ? d_rv_t_in[out] : 0.0;
        if ((!boundary_y && j <= ny) || (boundary_y && j > 0 && j < ny)) {
            int ja = (j == ny) ? 0 : j, jb = (j == 0) ? ny - 1 : j - 1;
            double term, dterm;
            pgf_face_jvp_pair((size_t)ja * nx + i, (size_t)jb * nx + i, k, st, nz, (double)rdy, (double)half_rdy,
                p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
                (double)cf1, (double)cf2, (double)cf3, base3d, top_lid, (double)cfn, (double)cfn1,
                d_p, d_al, d_alt, d_php, d_mup, term, dterm);
            if (use_cq) dterm = (d_cqv ? d_cqv[out] : 0.0) * term + (double)cqv[out] * dterm;
            res -= dterm;
        }
        d_rv_t_out[out] = res;
    }
}

#ifdef AD_SINGLE
// the total geopotential as its two parts (kernels_bwd.cu, PhTot)
struct PhTot { double base, pert; };
static __device__ __forceinline__
double operator-(const PhTot& a, const PhTot& b) { return (a.base - b.base) + (a.pert - b.pert); }
#endif

// ============================================================================
// 14. slow_geopotential_jvp
// ============================================================================
static __device__ __forceinline__
void fcx_jvp(int face, int j, int k, int ny, int nx,
             const float* u, const float* mup, const float* mub2d,
             const float* c1f, const float* c2f, const float* msfu,
             int has_msf, int top, double cfn, double cfn1,
             const double* du, const double* dmup, double& val, double& dval)
{
    int fidx = (face == nx) ? 0 : (face % nx);
    int ia = fidx, ib = (fidx == 0) ? nx - 1 : fidx - 1;
    size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double davg_m = 0.5 * (dmup[ca] + dmup[cb]);
    double mass = (double)c1f[k] * avg_m + (double)c2f[k];
    double dmass = (double)c1f[k] * davg_m;
    size_t f = I3S(k - 1, j, fidx, ny, nx + 1);
    double wind, dwind;
    if (top) {
        size_t fm = I3S(k - 2, j, fidx, ny, nx + 1);
        wind  = cfn * (double)u[f] + cfn1 * (double)u[fm];
        dwind = cfn * du[f] + cfn1 * du[fm];
    } else {
        size_t fp = I3S(k, j, fidx, ny, nx + 1);
        wind  = (double)u[fp] + (double)u[f];
        dwind = du[fp] + du[f];
    }
    double ms = has_msf ? (double)msfu[(size_t)j * (nx + 1) + fidx] : 1.0;
    val  = mass * wind * ms;
    dval = (dmass * wind + mass * dwind) * ms;
}

static __device__ __forceinline__
void fcy_jvp(int row, int i, int k, int ny, int nx,
             const float* v, const float* mup, const float* mub2d,
             const float* c1f, const float* c2f, const float* msfv,
             int has_msf, int top, double cfn, double cfn1,
             const double* dv, const double* dmup, double& val, double& dval)
{
    int ridx = (row == ny) ? 0 : (row % ny);
    int ja = ridx, jb = (ridx == 0) ? ny - 1 : ridx - 1;
    size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double davg_m = 0.5 * (dmup[ca] + dmup[cb]);
    double mass = (double)c1f[k] * avg_m + (double)c2f[k];
    double dmass = (double)c1f[k] * davg_m;
    size_t f = I3S(k - 1, ridx, i, ny + 1, nx);
    double wind, dwind;
    if (top) {
        size_t fm = I3S(k - 2, ridx, i, ny + 1, nx);
        wind  = cfn * (double)v[f] + cfn1 * (double)v[fm];
        dwind = cfn * dv[f] + cfn1 * dv[fm];
    } else {
        size_t fp = I3S(k, ridx, i, ny + 1, nx);
        wind  = (double)v[fp] + (double)v[f];
        dwind = dv[fp] + dv[f];
    }
    double ms = has_msf ? (double)msfv[(size_t)ridx * nx + i] : 1.0;
    val  = mass * wind * ms;
    dval = (dmass * wind + mass * dwind) * ms;
}

extern "C" __global__
void slow_geopotential_jvp(
    const float* __restrict__ ww, const float* __restrict__ w,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    float cfn_f, float cfn1_f,
    const float* __restrict__ msft, const float* __restrict__ msfu, const float* __restrict__ msfv,
    float qrdx_f, float qrdy_f,
    int has_msf, int boundary_x, int boundary_y, int specified, int order, int add_vertical, int base3d,
    int nz, int ny, int nx,
    const double* __restrict__ d_rph_t_in, const double* __restrict__ d_ww, const double* __restrict__ d_w,
    const double* __restrict__ d_u, const double* __restrict__ d_v,
    const double* __restrict__ d_php, const double* __restrict__ d_mup,
    double* __restrict__ d_rph_t_out)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)(nz + 1) * st) return;
    int k = (int)(tid / st);
    size_t c = tid - (size_t)k * st;
    if (k == 0) {
        d_rph_t_out[tid] = d_rph_t_in ? d_rph_t_in[tid] : 0.0;
        return;
    }
    int j = (int)(c / nx), i = (int)(c - (size_t)j * nx);
    int top = (k == nz);
    double dtend = (top && add_vertical) ? 0.0 : (d_rph_t_in ? d_rph_t_in[tid] : 0.0);
    double qrdx = top ? (2.0 * (double)qrdx_f) : (double)qrdx_f;
    double qrdy = top ? (2.0 * (double)qrdy_f) : (double)qrdy_f;
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;

    if (add_vertical) {
        if (!top) {
            double ph_km = base_val(phb, k - 1, c, st, base3d) + (double)php[tid - st];
            double ph_k  = base_val(phb, k,     c, st, base3d) + (double)php[tid];
            double ph_kp = base_val(phb, k + 1, c, st, base3d) + (double)php[tid + st];
            double wlo = 0.5 * ((double)ww[tid] + (double)ww[tid - st]);
            double dwlo = 0.5 * (d_ww[tid] + d_ww[tid - st]);
            double whi = 0.5 * ((double)ww[tid + st] + (double)ww[tid]);
            double dwhi = 0.5 * (d_ww[tid + st] + d_ww[tid]);
            double d_wd_lo = (dwlo * (ph_k - ph_km) + wlo * (d_php[tid] - d_php[tid - st])) * (double)rdnw[k - 1];
            double d_wd_hi = (dwhi * (ph_kp - ph_k) + whi * (d_php[tid + st] - d_php[tid])) * (double)rdnw[k];
            dtend -= (double)fnm[k] * d_wd_hi + (double)fnp[k] * d_wd_lo;
        }
        double mass = (double)c1f[k] * ((double)mub2d[c] + (double)mup[c]) + (double)c2f[k];
        double dmass = (double)c1f[k] * d_mup[c];
        dtend += (dmass * (double)w[tid] + mass * d_w[tid]) * C_G() * inv_msf;
    }

#ifdef AD_SINGLE
    auto ph_t = [&](int kk, size_t cc) -> PhTot {
        return {base_val(phb, kk, cc, st, base3d), (double)php[(size_t)kk * st + cc]};
    };
#else
    auto ph_t = [&](int kk, size_t cc) { return base_val(phb, kk, cc, st, base3d) + (double)php[(size_t)kk * st + cc]; };
#endif
    double dhx = 0.0, dhy = 0.0;
    if (order == 2) {
        if (!(boundary_x && (i == 0 || i == nx - 1))) {
            int im = (i - 1 + nx) % nx, ip = (i + 1) % nx;
            size_t cm = (size_t)j * nx + im, cp = (size_t)j * nx + ip;
            double f0, df0, f1, df1;
            fcx_jvp(i,     j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f0, df0);
            fcx_jvp(i + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f1, df1);
            double d0 = ph_t(k, c) - ph_t(k, cm), dd0 = d_php[(size_t)k * st + c] - d_php[(size_t)k * st + cm];
            double d1 = ph_t(k, cp) - ph_t(k, c), dd1 = d_php[(size_t)k * st + cp] - d_php[(size_t)k * st + c];
            dhx = qrdx * ((df0 * d0 + f0 * dd0) + (df1 * d1 + f1 * dd1)) * inv_msf;
        }
        if (!(boundary_y && (j == 0 || j == ny - 1))) {
            int jm = (j - 1 + ny) % ny, jp = (j + 1) % ny;
            size_t cm = (size_t)jm * nx + i, cp = (size_t)jp * nx + i;
            double f0, df0, f1, df1;
            fcy_jvp(j,     i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f0, df0);
            fcy_jvp(j + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f1, df1);
            double d0 = ph_t(k, c) - ph_t(k, cm), dd0 = d_php[(size_t)k * st + c] - d_php[(size_t)k * st + cm];
            double d1 = ph_t(k, cp) - ph_t(k, c), dd1 = d_php[(size_t)k * st + cp] - d_php[(size_t)k * st + c];
            dhy = qrdy * ((df0 * d0 + f0 * dd0) + (df1 * d1 + f1 * dd1)) * inv_msf;
        }
    } else {
        if (specified && (i < 3 || i >= nx - 3)) {
            if (i == 1 || i == nx - 2) {
                int im = (i - 1 + nx) % nx, ip = (i + 1) % nx;
                size_t cm = (size_t)j * nx + im, cp = (size_t)j * nx + ip;
                double f0, df0, f1, df1;
                fcx_jvp(i,     j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f0, df0);
                fcx_jvp(i + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f1, df1);
                double d0 = ph_t(k, c) - ph_t(k, cm), dd0 = d_php[(size_t)k * st + c] - d_php[(size_t)k * st + cm];
                double d1 = ph_t(k, cp) - ph_t(k, c), dd1 = d_php[(size_t)k * st + cp] - d_php[(size_t)k * st + c];
                dhx = qrdx * ((df0 * d0 + f0 * dd0) + (df1 * d1 + f1 * dd1)) * inv_msf;
            } else if (specified == 2 && (i == 2 || i == nx - 3)) {
                double f0, df0, f1, df1;
                fcx_jvp(i,     j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f0, df0);
                fcx_jvp(i + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f1, df1);
                double csx = f0 + f1, dcsx = df0 + df1;
                size_t row = (size_t)j * nx;
                double diff  = (8.0 * (ph_t(k, row + i + 1) - ph_t(k, row + i - 1))
                              - 1.0 * (ph_t(k, row + i + 2) - ph_t(k, row + i - 2))) / 12.0;
                double ddiff = (8.0 * (d_php[(size_t)k * st + row + i + 1] - d_php[(size_t)k * st + row + i - 1])
                              - 1.0 * (d_php[(size_t)k * st + row + i + 2] - d_php[(size_t)k * st + row + i - 2])) / 12.0;
                dhx = qrdx * (dcsx * diff + csx * ddiff) * inv_msf;
            }
        } else {
            double f0, df0, f1, df1;
            fcx_jvp(i,     j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f0, df0);
            fcx_jvp(i + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn_f, (double)cfn1_f, d_u, d_mup, f1, df1);
            double csx = f0 + f1, dcsx = df0 + df1;
            int ip1 = (i + 1) % nx, im1 = (i - 1 + nx) % nx, ip2 = (i + 2) % nx, im2 = (i - 2 + nx) % nx, ip3 = (i + 3) % nx, im3 = (i - 3 + nx) % nx;
            double diff  = (45.0 * (ph_t(k, (size_t)j * nx + ip1) - ph_t(k, (size_t)j * nx + im1))
                          -  9.0 * (ph_t(k, (size_t)j * nx + ip2) - ph_t(k, (size_t)j * nx + im2))
                          +  1.0 * (ph_t(k, (size_t)j * nx + ip3) - ph_t(k, (size_t)j * nx + im3))) / 60.0;
            double ddiff = (45.0 * (d_php[(size_t)k * st + (size_t)j * nx + ip1] - d_php[(size_t)k * st + (size_t)j * nx + im1])
                          -  9.0 * (d_php[(size_t)k * st + (size_t)j * nx + ip2] - d_php[(size_t)k * st + (size_t)j * nx + im2])
                          +  1.0 * (d_php[(size_t)k * st + (size_t)j * nx + ip3] - d_php[(size_t)k * st + (size_t)j * nx + im3])) / 60.0;
            dhx = qrdx * (dcsx * diff + csx * ddiff) * inv_msf;
        }
        if (specified && (j < 3 || j >= ny - 3)) {
            if (j == 1 || j == ny - 2) {
                int jm = (j - 1 + ny) % ny, jp = (j + 1) % ny;
                size_t cm = (size_t)jm * nx + i, cp = (size_t)jp * nx + i;
                double f0, df0, f1, df1;
                fcy_jvp(j,     i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f0, df0);
                fcy_jvp(j + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f1, df1);
                double d0 = ph_t(k, c) - ph_t(k, cm), dd0 = d_php[(size_t)k * st + c] - d_php[(size_t)k * st + cm];
                double d1 = ph_t(k, cp) - ph_t(k, c), dd1 = d_php[(size_t)k * st + cp] - d_php[(size_t)k * st + c];
                dhy = qrdy * ((df0 * d0 + f0 * dd0) + (df1 * d1 + f1 * dd1)) * inv_msf;
            } else if (j == 2 || j == ny - 3) {
                double f0, df0, f1, df1;
                fcy_jvp(j,     i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f0, df0);
                fcy_jvp(j + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f1, df1);
                double csy = f0 + f1, dcsy = df0 + df1;
                int jp1 = (j + 1) % ny, jm1 = (j - 1 + ny) % ny, jp2 = (j + 2) % ny, jm2 = (j - 2 + ny) % ny;
                double diff  = (8.0 * (ph_t(k, (size_t)jp1 * nx + i) - ph_t(k, (size_t)jm1 * nx + i))
                              - 1.0 * (ph_t(k, (size_t)jp2 * nx + i) - ph_t(k, (size_t)jm2 * nx + i))) / 12.0;
                double ddiff = (8.0 * (d_php[(size_t)k * st + (size_t)jp1 * nx + i] - d_php[(size_t)k * st + (size_t)jm1 * nx + i])
                              - 1.0 * (d_php[(size_t)k * st + (size_t)jp2 * nx + i] - d_php[(size_t)k * st + (size_t)jm2 * nx + i])) / 12.0;
                dhy = qrdy * (dcsy * diff + csy * ddiff) * inv_msf;
            }
        } else {
            double f0, df0, f1, df1;
            fcy_jvp(j,     i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f0, df0);
            fcy_jvp(j + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn_f, (double)cfn1_f, d_v, d_mup, f1, df1);
            double csy = f0 + f1, dcsy = df0 + df1;
            int jp1 = (j + 1) % ny, jm1 = (j - 1 + ny) % ny, jp2 = (j + 2) % ny, jm2 = (j - 2 + ny) % ny, jp3 = (j + 3) % ny, jm3 = (j - 3 + ny) % ny;
            double diff  = (45.0 * (ph_t(k, (size_t)jp1 * nx + i) - ph_t(k, (size_t)jm1 * nx + i))
                          -  9.0 * (ph_t(k, (size_t)jp2 * nx + i) - ph_t(k, (size_t)jm2 * nx + i))
                          +  1.0 * (ph_t(k, (size_t)jp3 * nx + i) - ph_t(k, (size_t)jm3 * nx + i))) / 60.0;
            double ddiff = (45.0 * (d_php[(size_t)k * st + (size_t)jp1 * nx + i] - d_php[(size_t)k * st + (size_t)jm1 * nx + i])
                          -  9.0 * (d_php[(size_t)k * st + (size_t)jp2 * nx + i] - d_php[(size_t)k * st + (size_t)jm2 * nx + i])
                          +  1.0 * (d_php[(size_t)k * st + (size_t)jp3 * nx + i] - d_php[(size_t)k * st + (size_t)jm3 * nx + i])) / 60.0;
            dhy = qrdy * (dcsy * diff + csy * ddiff) * inv_msf;
        }
    }
    d_rph_t_out[tid] = dtend - dhx - dhy;
}

// ============================================================================
// 15. coriolis_curvature_jvp
// ============================================================================
static __device__ __forceinline__
void rw_jvp(const float* w, const float* mut, const float* msft, const float* c1f, const float* c2f,
            const double* dw, const double* dmut, int kf, size_t c, size_t st, double& val, double& dval)
{
    double mass = (double)c1f[kf] * (double)mut[c] + (double)c2f[kf];
    double dmass = (double)c1f[kf] * dmut[c];
    double inv_m = 1.0 / (double)msft[c];
    size_t ix = (size_t)kf * st + c;
    val  = mass * (double)w[ix] * inv_m;
    dval = (dmass * (double)w[ix] + mass * dw[ix]) * inv_m;
}

static __device__ __forceinline__
void vxgm_jvp(const float* u, const float* v, const float* msfu, const float* msfv,
              const double* du, const double* dv, double rdx, double rdy,
              int k, int j, int i, int ny, int nx, double& val, double& dval)
{
    int nxf = nx + 1;
    double ub  = 0.5 * ((double)u[I3S(k, j, i, ny, nxf)] + (double)u[I3S(k, j, i + 1, ny, nxf)]);
    double dub = 0.5 * (du[I3S(k, j, i, ny, nxf)] + du[I3S(k, j, i + 1, ny, nxf)]);
    double vb  = 0.5 * ((double)v[I3S(k, j, i, ny + 1, nx)] + (double)v[I3S(k, j + 1, i, ny + 1, nx)]);
    double dvb = 0.5 * (dv[I3S(k, j, i, ny + 1, nx)] + dv[I3S(k, j + 1, i, ny + 1, nx)]);
    double cy = ((double)msfv[(size_t)(j + 1) * nx + i] - (double)msfv[(size_t)j * nx + i]) * rdy;
    double cx = ((double)msfu[(size_t)j * nxf + i + 1]  - (double)msfu[(size_t)j * nxf + i]) * rdx;
    val  = ub * cy - vb * cx;
    dval = dub * cy - dvb * cx;
}

extern "C" __global__
void coriolis_curvature_jvp(
    const float* __restrict__ ru, const float* __restrict__ rv,
    const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ w,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    const float* __restrict__ f, const float* __restrict__ e,
    const float* __restrict__ sina, const float* __restrict__ cosa,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    float rdx_f, float rdy_f, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ d_ru, const double* __restrict__ d_rv,
    const double* __restrict__ d_u, const double* __restrict__ d_v, const double* __restrict__ d_w,
    const double* __restrict__ d_mut,
    const double* __restrict__ d_ru_t_in, const double* __restrict__ d_rv_t_in, const double* __restrict__ d_rw_t_in,
    double* __restrict__ d_ru_t_out, double* __restrict__ d_rv_t_out, double* __restrict__ d_rw_t_out)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= (nz + 1) * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf, i = r - j * nxf;
    size_t st = (size_t)ny * nx;
    double rdx = (double)rdx_f, rdy = (double)rdy_f;

    if (k < nz && j < ny) {
        size_t out = I3S(k, j, i, ny, nxf);
        double res = d_ru_t_in ? d_ru_t_in[out] : 0.0;
        if (!boundary_x || (i > 0 && i < nx)) {
            int ic = (i == nx) ? 0 : i, imc = (i == 0) ? nx - 1 : i - 1;
            size_t cA = (size_t)j * nx + ic, cB = (size_t)j * nx + imc;
            double rv4  = 0.25 * ((double)rv[I3S(k, j, imc, nyf, nx)] + (double)rv[I3S(k, j, ic, nyf, nx)]
                                + (double)rv[I3S(k, j + 1, imc, nyf, nx)] + (double)rv[I3S(k, j + 1, ic, nyf, nx)]);
            double drv4 = 0.25 * (d_rv[I3S(k, j, imc, nyf, nx)] + d_rv[I3S(k, j, ic, nyf, nx)]
                                + d_rv[I3S(k, j + 1, imc, nyf, nx)] + d_rv[I3S(k, j + 1, ic, nyf, nx)]);
            double r0, dr0, r1, dr1, r2, dr2, r3, dr3;
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k,     cB, st, r0, dr0);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k + 1, cB, st, r1, dr1);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k,     cA, st, r2, dr2);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k + 1, cA, st, r3, dr3);
            double rw4 = 0.25 * (r0 + r1 + r2 + r3), drw4 = 0.25 * (dr0 + dr1 + dr2 + dr3);
            double vA, dvA, vB, dvB;
            vxgm_jvp(u, v, msfu, msfv, d_u, d_v, rdx, rdy, k, j, ic,  ny, nx, vA, dvA);
            vxgm_jvp(u, v, msfu, msfv, d_u, d_v, rdx, rdy, k, j, imc, ny, nx, vB, dvB);
            double vx = 0.5 * (vA + vB), dvx = 0.5 * (dvA + dvB);
            double fc = 0.5 * ((double)f[cA] + (double)f[cB]);
            double ec = 0.5 * ((double)e[cA] + (double)e[cB]) * (0.5 * ((double)cosa[cA] + (double)cosa[cB]));
            res += fc * drv4 - ec * drw4 + (dvx * rv4 + vx * drv4) - C_RERADIUS() * (d_u[out] * rw4 + (double)u[out] * drw4);
        }
        d_ru_t_out[out] = res;
    }

    if (k < nz && i < nx) {
        size_t out = I3S(k, j, i, nyf, nx);
        double res = d_rv_t_in ? d_rv_t_in[out] : 0.0;
        if (!boundary_y || (j > 0 && j < ny)) {
            int jc = (j == ny) ? 0 : j, jmc = (j == 0) ? ny - 1 : j - 1;
            size_t cA = (size_t)jc * nx + i, cB = (size_t)jmc * nx + i;
            double ru4  = 0.25 * ((double)ru[I3S(k, jc, i, ny, nxf)] + (double)ru[I3S(k, jc, i + 1, ny, nxf)]
                                + (double)ru[I3S(k, jmc, i, ny, nxf)] + (double)ru[I3S(k, jmc, i + 1, ny, nxf)]);
            double dru4 = 0.25 * (d_ru[I3S(k, jc, i, ny, nxf)] + d_ru[I3S(k, jc, i + 1, ny, nxf)]
                                + d_ru[I3S(k, jmc, i, ny, nxf)] + d_ru[I3S(k, jmc, i + 1, ny, nxf)]);
            double r0, dr0, r1, dr1, r2, dr2, r3, dr3;
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k,     cB, st, r0, dr0);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k + 1, cB, st, r1, dr1);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k,     cA, st, r2, dr2);
            rw_jvp(w, mut, msft, c1f, c2f, d_w, d_mut, k + 1, cA, st, r3, dr3);
            double rw4 = 0.25 * (r0 + r1 + r2 + r3), drw4 = 0.25 * (dr0 + dr1 + dr2 + dr3);
            double vA, dvA, vB, dvB;
            vxgm_jvp(u, v, msfu, msfv, d_u, d_v, rdx, rdy, k, jc,  i, ny, nx, vA, dvA);
            vxgm_jvp(u, v, msfu, msfv, d_u, d_v, rdx, rdy, k, jmc, i, ny, nx, vB, dvB);
            double vx = 0.5 * (vA + vB), dvx = 0.5 * (dvA + dvB);
            double fc = 0.5 * ((double)f[cA] + (double)f[cB]);
            double es = 0.5 * ((double)e[cA] + (double)e[cB]) * (0.5 * ((double)sina[cA] + (double)sina[cB]));
            res += -fc * dru4 - (dvx * ru4 + vx * dru4) - C_RERADIUS() * (d_v[out] * rw4 + (double)v[out] * drw4) + es * drw4;
        }
        d_rv_t_out[out] = res;
    }

    if (i < nx && j < ny) {
        size_t c = (size_t)j * nx + i;
        size_t out = (size_t)k * st + c;
        double res = d_rw_t_in ? d_rw_t_in[out] : 0.0;
        if (k >= 1 && k < nz) {
            double ruf  = 0.5 * ((double)fzm[k] * ((double)ru[I3S(k, j, i, ny, nxf)] + (double)ru[I3S(k, j, i + 1, ny, nxf)])
                               + (double)fzp[k] * ((double)ru[I3S(k - 1, j, i, ny, nxf)] + (double)ru[I3S(k - 1, j, i + 1, ny, nxf)]));
            double druf = 0.5 * ((double)fzm[k] * (d_ru[I3S(k, j, i, ny, nxf)] + d_ru[I3S(k, j, i + 1, ny, nxf)])
                               + (double)fzp[k] * (d_ru[I3S(k - 1, j, i, ny, nxf)] + d_ru[I3S(k - 1, j, i + 1, ny, nxf)]));
            double uf   = 0.5 * ((double)fzm[k] * ((double)u[I3S(k, j, i, ny, nxf)] + (double)u[I3S(k, j, i + 1, ny, nxf)])
                               + (double)fzp[k] * ((double)u[I3S(k - 1, j, i, ny, nxf)] + (double)u[I3S(k - 1, j, i + 1, ny, nxf)]));
            double duf  = 0.5 * ((double)fzm[k] * (d_u[I3S(k, j, i, ny, nxf)] + d_u[I3S(k, j, i + 1, ny, nxf)])
                               + (double)fzp[k] * (d_u[I3S(k - 1, j, i, ny, nxf)] + d_u[I3S(k - 1, j, i + 1, ny, nxf)]));
            double rvf  = 0.5 * ((double)fzm[k] * ((double)rv[I3S(k, j, i, nyf, nx)] + (double)rv[I3S(k, j + 1, i, nyf, nx)])
                               + (double)fzp[k] * ((double)rv[I3S(k - 1, j, i, nyf, nx)] + (double)rv[I3S(k - 1, j + 1, i, nyf, nx)]));
            double drvf = 0.5 * ((double)fzm[k] * (d_rv[I3S(k, j, i, nyf, nx)] + d_rv[I3S(k, j + 1, i, nyf, nx)])
                               + (double)fzp[k] * (d_rv[I3S(k - 1, j, i, nyf, nx)] + d_rv[I3S(k - 1, j + 1, i, nyf, nx)]));
            double vf   = 0.5 * ((double)fzm[k] * ((double)v[I3S(k, j, i, nyf, nx)] + (double)v[I3S(k, j + 1, i, nyf, nx)])
                               + (double)fzp[k] * ((double)v[I3S(k - 1, j, i, nyf, nx)] + (double)v[I3S(k - 1, j + 1, i, nyf, nx)]));
            double dvf  = 0.5 * ((double)fzm[k] * (d_v[I3S(k, j, i, nyf, nx)] + d_v[I3S(k, j + 1, i, nyf, nx)])
                               + (double)fzp[k] * (d_v[I3S(k - 1, j, i, nyf, nx)] + d_v[I3S(k - 1, j + 1, i, nyf, nx)]));
            res += (double)e[c] * ((double)cosa[c] * druf - (double)sina[c] * drvf)
                 + C_RERADIUS() * (druf * uf + ruf * duf + drvf * vf + rvf * dvf);
        }
        d_rw_t_out[out] = res;
    }
}

// ============================================================================
// 16. hail_prepare_jvp, hail_duration_jvp, hail_psd_jvp
// ============================================================================
extern "C" __global__
void hail_prepare_jvp(
    const float* __restrict__ theta, const float* __restrict__ p,
    const float* __restrict__ alt, const float* __restrict__ qv,
    int nx, int ny, int nz,
    const double* __restrict__ d_theta, const double* __restrict__ d_p,
    const double* __restrict__ d_alt, const double* __restrict__ d_qv,
    const double* __restrict__ d_php,
    double* __restrict__ d_t, double* __restrict__ d_z, double* __restrict__ d_rho)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int n = nx * ny;
    if (c >= n) return;
    double kappa = (double)(287.0f / 1004.0f);
    double inv_g = 0.5 / (double)(9.81f);
    for (int k = 0; k < nz; ++k) {
        int i = k * n + c;
        double pv = (double)p[i];
        double exner = pow(pv / 100000.0, kappa);
        d_t[i]   = d_theta[i] * exner + (double)theta[i] * exner * kappa * d_p[i] / pv;
        double av = (double)alt[i];
        d_rho[i] = d_qv[i] / av - (1.0 + (double)qv[i]) * d_alt[i] / (av * av);
        d_z[i]   = inv_g * (d_php[i] + d_php[i + n]);
    }
}

extern "C" __global__
void hail_duration_jvp(
    const float* __restrict__ mask, const float* __restrict__ oldmask,
    const float* __restrict__ olddur, int nx, int ny, int periodic_x, int periodic_y,
    const double* __restrict__ d_olddur, double* __restrict__ d_dur)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int n = nx * ny;
    if (c >= n) return;
    int x = c % nx, y = c / nx;
    d_dur[c] = 0.0;
    if ((!periodic_x && (x == 0 || x == nx - 1)) || (!periodic_y && (y == 0 || y == ny - 1))) return;
    float seen = mask[c], longest = 0.0f;
    int best_idx = -1;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = (x + dx + nx) % nx, yy = (y + dy + ny) % ny, j = yy * nx + xx;
            seen = fmaxf(seen, oldmask[j]);
            if (olddur[j] > longest) { longest = olddur[j]; best_idx = j; }
        }
    }
    if (seen == 1.0f && best_idx >= 0) d_dur[c] = d_olddur[best_idx];
}

static __device__ double jvp_hail_tail(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (a == 1.0) return exp(-x);
    if (a == 2.0) return exp(-x) * (1.0 + x);
    double logterm = a * log(x) - x - lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int j = 1; j <= 160; ++j) {
            term *= x / (a + j); sum += term;
            if (fabs(term) < fabs(sum) * 1.e-13) break;
        }
        return fmax(0.0, 1.0 - sum * exp(logterm));
    }
    double b = x + 1.0 - a, cc = 1.e300, dd = 1.0 / b, h = dd;
    for (int j = 1; j <= 160; ++j) {
        double an = -j * (j - a); b += 2.0;
        dd = an * dd + b; if (fabs(dd) < 1.e-300) dd = 1.e-300;
        cc = b + an / cc; if (fabs(cc) < 1.e-300) cc = 1.e-300;
        dd = 1.0 / dd; double delta = dd * cc; h *= delta;
        if (fabs(delta - 1.0) < 1.e-13) break;
    }
    return fmax(0.0, h * exp(logterm));
}

static __device__
float jvp_hail_psd_size(double mass, double number, double density, double alpha,
                        double dmass, double dnumber, double ddensity, double& dsize)
{
    dsize = 0.0;
    if (!(mass > 1.e-6 && number > 0.0005 && density > 0.0 && alpha > -1.0)) return 0.0f;
    double lambda = cbrt(C_PI() / 6.0 * density * (alpha + 1.0) * (alpha + 2.0) * (alpha + 3.0) * number / mass);
    double target = 0.0005 / number;
    double x, dx_dnum;
    if (alpha == 0.0) {
        x = -log(target);
        dx_dnum = 1.0 / number;
    } else {
        double lo = 0.0, hi = fmax(64.0, alpha * 4.0 + 64.0);
        for (int j = 0; j < 40; ++j) {
            double mid = 0.5 * (lo + hi);
            if (jvp_hail_tail(alpha + 1.0, mid) > target) lo = mid; else hi = mid;
        }
        x = 0.5 * (lo + hi);
        double dQ_dx = -exp(alpha * log(x) - x - lgamma(alpha + 1.0));
        dx_dnum = (-target / number) / dQ_dx;
    }
    double size = x / lambda;
    dsize = ((size / 3.0) / mass) * dmass
          - ((size / 3.0) / density) * ddensity
          + (dx_dnum / lambda - (size / 3.0) / number) * dnumber;
    return (float)size;
}

extern "C" __global__
void hail_psd_jvp(
    const float* __restrict__ rho, const float* __restrict__ qg,
    const float* __restrict__ ng, const float* __restrict__ vg,
    const float* __restrict__ qh, const float* __restrict__ nh, const float* __restrict__ vh,
    const float* __restrict__ lowest_pre, const float* __restrict__ column_pre,
    const float* __restrict__ runlowest_pre, const float* __restrict__ runcolumn_pre,
    int nx, int ny, int nz,
    int number_g, int volume_g, int number_h, int volume_h, int thompson,
    float density_g, float density_h, float alpha_g, float alpha_h,
    float intercept, float intercept_h,
    const double* __restrict__ d_rho, const double* __restrict__ d_qg,
    const double* __restrict__ d_ng, const double* __restrict__ d_vg,
    const double* __restrict__ d_qh, const double* __restrict__ d_nh, const double* __restrict__ d_vh,
    const double* __restrict__ d_lowest_in, const double* __restrict__ d_column_in,
    const double* __restrict__ d_runlowest_in, const double* __restrict__ d_runcolumn_in,
    double* __restrict__ d_lowest_out, double* __restrict__ d_column_out,
    double* __restrict__ d_runlowest_out, double* __restrict__ d_runcolumn_out)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int n = nx * ny;
    if (c >= n) return;
    float mx = 0.0f, low = 0.0f;
    double dmx = 0.0, dlow = 0.0;
    for (int k = 0; k < nz; ++k) {
        int i = k * n + c;
        double mg = (double)fmaxf(qg[i], 0.0f) * (double)rho[i];
        double dmg = (qg[i] > 0.0f) ? (d_qg[i] * (double)rho[i] + (double)qg[i] * d_rho[i]) : 0.0;
        double dg = (volume_g && vg[i] > 0.0f) ? ((double)qg[i] / (double)vg[i]) : (double)density_g;
        double ddg = (volume_g && vg[i] > 0.0f) ? (d_qg[i] / (double)vg[i] - (double)qg[i] * (d_vg ? d_vg[i] : 0.0) / ((double)vg[i] * (double)vg[i])) : 0.0;
        double numg = number_g ? ((double)fmaxf(ng[i], 0.0f) * (double)rho[i]) : 0.0;
        double dnumg = (number_g && ng[i] > 0.0f) ? ((d_ng ? d_ng[i] : 0.0) * (double)rho[i] + (double)ng[i] * d_rho[i]) : 0.0;
        if (!number_g && mg > 1.e-6) {
            double n0 = (double)intercept, dn0 = 0.0;
            if (thompson) {
                float lg = log10f(fmaxf(1.e-9f, (float)mg));
                float raw_exp = 3.f + 2.f / 7.f * (lg + 8.f);
                float exponent = fmaxf(2.f, fminf(6.f, raw_exp));
                n0 = (double)powf(10.f, exponent);
                if (raw_exp > 2.f && raw_exp < 6.f && (float)mg > 1.e-9f) dn0 = (2.0 / 7.0) * n0 / mg * dmg;
            }
            double lam = pow(n0 * C_PI() * dg / mg, 0.25);
            numg = n0 / lam;
            dnumg = numg * (0.75 * (dn0 / n0) + 0.25 * dmg / mg - 0.25 * ddg / dg);
        }
        double dsz;
        float sz = jvp_hail_psd_size(mg, numg, dg, (double)alpha_g, dmg, dnumg, ddg, dsz);
        if (number_h || intercept_h > 0.0f) {
            double mh = (double)fmaxf(qh[i], 0.0f) * (double)rho[i];
            double dmh = (qh[i] > 0.0f) ? ((d_qh ? d_qh[i] : 0.0) * (double)rho[i] + (double)qh[i] * d_rho[i]) : 0.0;
            double dh = (volume_h && vh[i] > 0.0f) ? ((double)qh[i] / (double)vh[i]) : (double)density_h;
            double ddh = (volume_h && vh[i] > 0.0f) ? ((d_qh ? d_qh[i] : 0.0) / (double)vh[i] - (double)qh[i] * (d_vh ? d_vh[i] : 0.0) / ((double)vh[i] * (double)vh[i])) : 0.0;
            double numh = number_h ? ((double)fmaxf(nh[i], 0.0f) * (double)rho[i]) : 0.0;
            double dnumh = (number_h && nh[i] > 0.0f) ? ((d_nh ? d_nh[i] : 0.0) * (double)rho[i] + (double)nh[i] * d_rho[i]) : 0.0;
            if (!number_h && mh > 1.e-6) {
                double lamh = pow((double)intercept_h * C_PI() * dh / mh, 0.25);
                numh = (double)intercept_h / lamh;
                dnumh = numh * (0.25 * dmh / mh - 0.25 * ddh / dh);
            }
            double dszh;
            float szh = jvp_hail_psd_size(mh, numh, dh, (double)alpha_h, dmh, dnumh, ddh, dszh);
            if (szh > sz) { sz = szh; dsz = dszh; }
        }
        if (sz > mx) { mx = sz; dmx = dsz; }
        if (k == 0)  { low = sz; dlow = dsz; }
    }
    d_lowest_out[c]    = (low > lowest_pre[c])    ? dlow : (d_lowest_in    ? d_lowest_in[c]    : 0.0);
    d_column_out[c]    = (mx  > column_pre[c])    ? dmx  : (d_column_in    ? d_column_in[c]    : 0.0);
    d_runlowest_out[c] = (low > runlowest_pre[c]) ? dlow : (d_runlowest_in ? d_runlowest_in[c] : 0.0);
    d_runcolumn_out[c] = (mx  > runcolumn_pre[c]) ? dmx  : (d_runcolumn_in ? d_runcolumn_in[c] : 0.0);
}
