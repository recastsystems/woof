// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's dycore kernels (dycore.cu, diagnostics.cu, coriolis_map.cu, face_mass.cu, held_heating.cu, surface_w.cu, openbc.cu, rk_bookkeeping.cu, tendency_coupling.py).
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
// Reverse-Mode Adjoint (VJP) CUDA Kernels for ArWen Regional (gpuwm)
// Family 1: dycore_core
//
// Design invariants:
//   1. ZERO non-deterministic floating-point atomicAdd — every kernel is column-local or
//      gather-transpose so each thread owns its output elements (Gate 4: 0 differing bytes).
//   2. FP64 accumulation into grads_in (double*) from FP64 cotangents_out (const double*)
//      using pre-kernel FP32 state inputs (const float*).
//   3. Exact INOUT & partial-overwrite semantics: every overwritten output receives 0 pass-through,
//      while every INOUT or untouched slice/element passes cotangent straight through into grads_in.

// NVRTC built-in size_t and CUDA math intrinsics (no host headers required).

#define I3(k, j, i, ny, nx)   ((size_t)(k) * (size_t)(ny) * (size_t)(nx) + (size_t)(j) * (size_t)(nx) + (size_t)(i))
#define I3S(k, j, i, ny, nxs) ((size_t)(k) * (size_t)(ny) * (size_t)(nxs) + (size_t)(j) * (size_t)(nxs) + (size_t)(i))

// Match exact float32 constants used by gpuwm/core/constants.py CUDA_DEFINES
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
// 1. diagnostics.cu :: calc_p_alpha_bwd (column-local, handles windowed launch)
// ============================================================================
extern "C" __global__
void calc_p_alpha_bwd(
    const float* __restrict__ thp,
    const float* __restrict__ php,
    const float* __restrict__ mup,
    const float* __restrict__ thb,
    const float* __restrict__ phb,
    const float* __restrict__ dphbr,
    const float* __restrict__ alb,
    const float* __restrict__ rdnw,
    const float* __restrict__ c1h,
    const float* __restrict__ c2h,
    const float* __restrict__ c3h,
    const float* __restrict__ c4h,
    const float* __restrict__ c3f,
    const float* __restrict__ c4f,
    const float* __restrict__ dc3f,
    const float* __restrict__ dc4f,
    const float* __restrict__ mub,
    const float* __restrict__ qv,
    float p_top_f, int hypso, int moist, int base3d,
    int nz, int ny, int nx,
    int j0, int i0, int nyw, int nxw,
    const double* __restrict__ cot_p,
    const double* __restrict__ cot_al,
    const double* __restrict__ cot_alt,
    double* __restrict__ g_thp,
    double* __restrict__ g_php,
    double* __restrict__ g_mup,
    double* __restrict__ g_qv,
    double* __restrict__ g_p_pass,
    double* __restrict__ g_al_pass,
    double* __restrict__ g_alt_pass)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    size_t st = (size_t)ny * nx;

    bool in_win = (j >= j0 && j < j0 + nyw && i >= i0 && i < i0 + nxw);
    if (!in_win) {
        // Untouched column outside window: pass through output cotangents
        for (int k = 0; k < nz; ++k) {
            size_t h = (size_t)k * st + (size_t)col;
            if (g_p_pass)   g_p_pass[h]   += cot_p[h];
            if (g_al_pass)  g_al_pass[h]  += cot_al[h];
            if (g_alt_pass) g_alt_pass[h] += cot_alt[h];
        }
        return;
    }

    size_t kstr = base3d ? st : 1;
    size_t coff = base3d ? (size_t)col : 0;
    double mu = (double)mub[col] + (double)mup[col];
    double p_top = (double)p_top_f;
    double gmup = 0.0;

    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + (size_t)col;
        size_t hp = (size_t)(k + 1) * st + (size_t)col;
        size_t b = (size_t)k * kstr + coff;
        size_t bp = (size_t)(k + 1) * kstr + coff;

        double th0 = (double)thb[b] + (double)thp[h];
        double qfac = moist ? (1.0 + C_RVOVRD() * (double)qv[h]) : 1.0;
        double th = th0 * qfac;

        double dphb = ((double)phb[bp] - (double)phb[b]) + (double)dphbr[b];
        double dph = dphb + ((double)php[hp] - (double)php[h]);

        double a, da_ddph, da_dmu;
        if (hypso == 2) {
            double pfu = (double)c3f[k + 1] * mu + (double)c4f[k + 1] + p_top;
            double dpf = (double)dc3f[k] * mu + (double)dc4f[k];
            double phm = (double)c3h[k] * mu + (double)c4h[k] + p_top;
            double L = log1p(dpf / pfu);
            a = dph / (phm * L);
            da_ddph = 1.0 / (phm * L);
            double dL_dmu = ((double)dc3f[k] * pfu - dpf * (double)c3f[k + 1]) / (pfu * (pfu + dpf));
            da_dmu = -a * ((double)c3h[k] / phm + dL_dmu / L);
        } else {
            double denom = (double)c1h[k] * mu + (double)c2h[k];
            a = -dph * (double)rdnw[k] / denom;
            da_ddph = -(double)rdnw[k] / denom;
            da_dmu = -a * (double)c1h[k] / denom;
        }

        double ratio = (C_RD() * th) / (C_P0() * a);
        double pval = C_P0() * pow(ratio, C_GAMMA());

        double cp_v = cot_p[h];
        double cal_v = cot_al[h];
        double calt_v = cot_alt[h];

        double dp_dth = C_GAMMA() * pval / th;
        double dp_da  = -C_GAMMA() * pval / a;

        double ga = calt_v + cal_v + cp_v * dp_da;
        double gth = cp_v * dp_dth;

        g_thp[h] += gth * qfac;
        if (moist && g_qv) {
            g_qv[h] += gth * th0 * C_RVOVRD();
        }
        double gdph = ga * da_ddph;
        g_php[hp] += gdph;
        g_php[h]  -= gdph;
        gmup += ga * da_dmu;
    }
    g_mup[col] += gmup;
}

// ============================================================================
// 2. face_mass.cu :: average_mass_faces_bwd (gather-transpose, ZERO atomics)
// ============================================================================
extern "C" __global__
void average_mass_faces_bwd(
    const double* __restrict__ cot_out,
    double* __restrict__ g_mu,
    int ny, int nx, int yface)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    double acc = 0.0;
    if (!yface) {
        int width = nx + 1;
        // out[j, f] reads mu[j, f%nx] and mu[j, (f%nx + nx - 1)%nx]
        // Candidate faces f in {i, (i+1)%nx, nx}
        acc += 0.5 * cot_out[(size_t)j * width + i];
        acc += 0.5 * cot_out[(size_t)j * width + ((i + 1) % nx)];
        if (i == 0)      acc += 0.5 * cot_out[(size_t)j * width + nx];
        if (i == nx - 1) acc += 0.5 * cot_out[(size_t)j * width + nx];
    } else {
        int width = nx;
        acc += 0.5 * cot_out[(size_t)j * width + i];
        acc += 0.5 * cot_out[(size_t)((j + 1) % ny) * width + i];
        if (j == 0)      acc += 0.5 * cot_out[(size_t)ny * width + i];
        if (j == ny - 1) acc += 0.5 * cot_out[(size_t)ny * width + i];
    }
    g_mu[col] += acc;
}

// ============================================================================
// 3. bandwidth_glue.cu :: glue_total_theta_bwd (deterministic per-k reduction)
// ============================================================================
extern "C" __global__
void glue_total_theta_bwd_thp(
    const double* __restrict__ cot_dst,
    double* __restrict__ g_thp,
    unsigned long long n)
{
    unsigned long long at = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= n) return;
    g_thp[at] += cot_dst[at];
}

extern "C" __global__
void glue_total_theta_bwd_thb(
    const double* __restrict__ cot_dst,
    double* __restrict__ g_thb,
    unsigned long long n, int ncol, int full)
{
    if (full) {
        unsigned long long at = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (at >= n) return;
        g_thb[at] += cot_dst[at];
    } else {
        unsigned long long nz = n / (unsigned long long)ncol;
        unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (k >= nz) return;
        double acc = 0.0;
        unsigned long long base = k * (unsigned long long)ncol;
        for (int c = 0; c < ncol; ++c) {
            acc += cot_dst[base + (unsigned long long)c];
        }
        g_thb[k] += acc;
    }
}

// ============================================================================
// 4. held_heating.cu :: add_held_heating_bwd (column-local, INOUT on rth)
// ============================================================================
extern "C" __global__
void add_held_heating_bwd(
    const float* __restrict__ hd,
    const float* __restrict__ mub,
    const float* __restrict__ mup,
    const float* __restrict__ c1,
    const float* __restrict__ c2,
    const float* __restrict__ msft,
    const double* __restrict__ cot_rth,
    double* __restrict__ g_rth,
    double* __restrict__ g_hd,
    double* __restrict__ g_mup,
    unsigned long long n, int ncol, int mapped)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ncol) return;
    int nz = (int)(n / (unsigned long long)ncol);
    double mu = (double)mub[col] + (double)mup[col];
    double inv_msf = mapped ? (1.0 / (double)msft[col]) : 1.0;
    double gmup = 0.0;
    for (int k = 0; k < nz; ++k) {
        unsigned long long at = (unsigned long long)k * (unsigned long long)ncol + (unsigned long long)col;
        double cot = cot_rth[at];
        g_rth[at] += cot; // INOUT pass-through
        double coupling = (double)c1[k] * mu + (double)c2[k];
        g_hd[at] += cot * coupling * inv_msf;
        gmup += cot * (double)c1[k] * (double)hd[at] * inv_msf;
    }
    g_mup[col] += gmup;
}

// ============================================================================
// 5. openbc.cu :: w_damp_bwd (column-local, exact FP32 threshold branch)
// ============================================================================
extern "C" __global__
void w_damp_bwd(
    const float* __restrict__ ww,
    const float* __restrict__ w,
    const float* __restrict__ mup,
    const float* __restrict__ mub2d,
    const float* __restrict__ c1f,
    const float* __restrict__ c2f,
    const float* __restrict__ rdnw,
    float dt_f, float w_damp_on_f, float w_crit_cfl_f,
    int nz, int ny, int nx,
    const double* __restrict__ cot_rw_t,
    double* __restrict__ g_rw_t,
    double* __restrict__ g_ww,
    double* __restrict__ g_mup)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int plane = ny * nx;
    if (c >= plane) return;

    // Pass-through for all k = 0..nz (k=0 and k=nz untouched; interior INOUT)
    for (int k = 0; k <= nz; ++k) {
        size_t ix = (size_t)k * plane + c;
        g_rw_t[ix] += cot_rw_t[ix];
    }

    double gmup = 0.0;
    double dt = (double)dt_f;
    double w_crit = (double)w_crit_cfl_f;
    for (int k = 1; k < nz; ++k) {
        size_t ix = (size_t)k * plane + c;
        // Exact FP32 branch matching openbc.cu:2891-2894
        float m_f = __fadd_rn(__fmul_rn(c1f[k], __fadd_rn(mub2d[c], mup[c])), c2f[k]);
        float raw_f = __fmul_rn(__fmul_rn(__fdiv_rn(ww[ix], m_f), rdnw[k]), dt_f);
        float vert_cfl_f = fabsf(raw_f);
        if (vert_cfl_f > w_damp_on_f) {
            double sgn_w = (double)copysignf(1.0f, w[ix]);
            double sgn_raw = (double)copysignf(1.0f, raw_f);
            double cot = cot_rw_t[ix];
            // rw_t -= sgn_w * alpha * (|ww/m * rdnw * dt| - w_crit) * m
            // d(damp*m)/d(ww) = sgn_w * alpha * sgn_raw * rdnw[k] * dt
            // d(damp*m)/d(m)  = -sgn_w * alpha * w_crit
            g_ww[ix] += -cot * sgn_w * C_WDAMP_A() * sgn_raw * (double)rdnw[k] * dt;
            gmup += cot * sgn_w * C_WDAMP_A() * w_crit * (double)c1f[k];
        }
    }
    g_mup[c] += gmup;
}

// ============================================================================
// 6. surface_w.cu :: set_surface_w_bwd (gather-transpose + partial-overwrite pass-through)
// ============================================================================
static __device__ __forceinline__
void surface_w_slopes(const float* ht, int j, int i, int ny, int nx, int bx, int by,
                      double& dyn, double& dys, double& dxe, double& dxw)
{
    int col = j * nx + i;
    dyn = (double)ht[((j + 1) % ny) * nx + i] - (double)ht[col];
    dys = (double)ht[col] - (double)ht[((j + ny - 1) % ny) * nx + i];
    dxe = (double)ht[j * nx + (i + 1) % nx] - (double)ht[col];
    dxw = (double)ht[col] - (double)ht[j * nx + (i + nx - 1) % nx];
    if (by && j == 0)      dys = 0.0;
    if (by && j == ny - 1) dyn = 0.0;
    if (bx && i == 0)      dxw = 0.0;
    if (bx && i == nx - 1) dxe = 0.0;
}

extern "C" __global__
void set_surface_w_bwd_u(
    const float* __restrict__ ht,
    const float* __restrict__ msft,
    const double* __restrict__ cot_w,
    double* __restrict__ g_u,
    float cf1, float cf2, float cf3, float half_rdx,
    int mapped, int bx, int by, int ny, int nx)
{
    int nxf = nx + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 3 * ny * nxf) return;
    int k = tid / (ny * nxf);
    int rem = tid - k * ny * nxf;
    int j = rem / nxf;
    int iu = rem - j * nxf;
    double cf = (k == 0) ? (double)cf1 : ((k == 1) ? (double)cf2 : (double)cf3);
    double acc = 0.0;
    // Cell (j, iu) reads u[k, j, iu] via uc0 * dxw
    if (iu < nx) {
        double dyn, dys, dxe, dxw;
        surface_w_slopes(ht, j, iu, ny, nx, bx, by, dyn, dys, dxe, dxw);
        double msf = mapped ? (double)msft[j * nx + iu] : 1.0;
        acc += cot_w[j * nx + iu] * msf * (double)half_rdx * dxw * cf;
    }
    // Cell (j, iu-1) reads u[k, j, iu] via uc1 * dxe
    if (iu > 0) {
        double dyn, dys, dxe, dxw;
        surface_w_slopes(ht, j, iu - 1, ny, nx, bx, by, dyn, dys, dxe, dxw);
        double msf = mapped ? (double)msft[j * nx + (iu - 1)] : 1.0;
        acc += cot_w[j * nx + (iu - 1)] * msf * (double)half_rdx * dxe * cf;
    }
    g_u[I3S(k, j, iu, ny, nxf)] += acc;
}

extern "C" __global__
void set_surface_w_bwd_v(
    const float* __restrict__ ht,
    const float* __restrict__ msft,
    const double* __restrict__ cot_w,
    double* __restrict__ g_v,
    float cf1, float cf2, float cf3, float half_rdy,
    int mapped, int bx, int by, int ny, int nx)
{
    int nyf = ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= 3 * nyf * nx) return;
    int k = tid / (nyf * nx);
    int rem = tid - k * nyf * nx;
    int jv = rem / nx;
    int i = rem - jv * nx;
    double cf = (k == 0) ? (double)cf1 : ((k == 1) ? (double)cf2 : (double)cf3);
    double acc = 0.0;
    // Cell (jv, i) reads v[k, jv, i] via vc0 * dys
    if (jv < ny) {
        double dyn, dys, dxe, dxw;
        surface_w_slopes(ht, jv, i, ny, nx, bx, by, dyn, dys, dxe, dxw);
        double msf = mapped ? (double)msft[jv * nx + i] : 1.0;
        acc += cot_w[jv * nx + i] * msf * (double)half_rdy * dys * cf;
    }
    // Cell (jv-1, i) reads v[k, jv, i] via vc1 * dyn
    if (jv > 0) {
        double dyn, dys, dxe, dxw;
        surface_w_slopes(ht, jv - 1, i, ny, nx, bx, by, dyn, dys, dxe, dxw);
        double msf = mapped ? (double)msft[(jv - 1) * nx + i] : 1.0;
        acc += cot_w[(jv - 1) * nx + i] * msf * (double)half_rdy * dyn * cf;
    }
    g_v[I3S(k, jv, i, nyf, nx)] += acc;
}

extern "C" __global__
void set_surface_w_bwd_w_pass(
    const double* __restrict__ cot_w,
    double* __restrict__ g_w,
    int nz, int ny, int nx)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz * st) return;
    // k = 1 .. nz are untouched by set_surface_w -> pass straight through!
    size_t ix = tid + st;
    g_w[ix] += cot_w[ix];
}

// ============================================================================
// 7. tendency_coupling.py :: couple_mass_rates_bwd & couple_faces_bwd
// ============================================================================
extern "C" __global__
void couple_mass_rates_bwd(
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ in0, const float* __restrict__ in1,
    const float* __restrict__ in2, const float* __restrict__ in3,
    const float* __restrict__ in4, const float* __restrict__ in5,
    const double* __restrict__ cot0, const double* __restrict__ cot1,
    const double* __restrict__ cot2, const double* __restrict__ cot3,
    const double* __restrict__ cot4, const double* __restrict__ cot5,
    double* __restrict__ gin0, double* __restrict__ gin1,
    double* __restrict__ gin2, double* __restrict__ gin3,
    double* __restrict__ gin4, double* __restrict__ gin5,
    const unsigned int present, const unsigned int wanted,
    const int nslot, const int theta_slot,
    const float* __restrict__ du, const float* __restrict__ dv,
    const double* __restrict__ cot_mu, const double* __restrict__ cot_mv,
    double* __restrict__ g_du, double* __restrict__ g_dv,
    double* __restrict__ g_mut,
    const int momentum, const int mask_ring, const int has_msf,
    const long long nz, const long long ny, const long long nx)
{
    const long long plane = ny * nx;
    const long long cell = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= plane) return;
    const long long j = cell / nx;
    const long long i = cell - j * nx;
    const bool ring = mask_ring && (j == 0 || j == ny - 1 || i == 0 || i == nx - 1);
    const double mut_v = (double)mut[cell];
    const double inv_msf = has_msf ? (1.0 / (double)msft[cell]) : 1.0;

    const float* const ins[6]   = {in0, in1, in2, in3, in4, in5};
    const double* const cots[6] = {cot0, cot1, cot2, cot3, cot4, cot5};
    double* const gins[6]       = {gin0, gin1, gin2, gin3, gin4, gin5};

    double gmut_acc = 0.0;
    for (long long k = 0; k < nz; ++k) {
        const long long idx = k * plane + cell;
        const double chm = (double)c1h[k] * mut_v + (double)c2h[k];
        double g_chm = 0.0;
        if (momentum) {
            double cmu = cot_mu[idx];
            double cmv = cot_mv[idx];
            g_du[idx] += cmu * chm;
            g_dv[idx] += cmv * chm;
            g_chm += cmu * (double)du[idx] + cmv * (double)dv[idx];
        }
        if (!ring) {
            for (int s = 0; s < nslot; ++s) {
                if (!((wanted >> s) & 1u)) continue;
                if (!((present >> s) & 1u)) continue;
                double gval = cots[s][idx];
                if (s == theta_slot && has_msf) gval *= inv_msf;
                gins[s][idx] += gval * chm;
                g_chm += gval * (double)ins[s][idx];
            }
        }
        gmut_acc += g_chm * (double)c1h[k];
    }
    g_mut[cell] += gmut_acc;
}

extern "C" __global__
void couple_faces_bwd(
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    const double* __restrict__ cot_ru, const double* __restrict__ cot_rv,
    double* __restrict__ g_mass_u, double* __restrict__ g_mass_v,
    const int mask_ring, const int open_x, const int open_y, const int has_msf,
    const long long nz, const long long ny, const long long nx)
{
    const long long plane = ny * nx;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nz * plane) return;
    const long long k = idx / plane;
    const long long cell = idx - k * plane;
    const long long j = cell / nx;
    const long long i = cell - j * nx;

    // Gather from ru[k, j, f] for candidate f in {i, (i+1)%nx, nx}
    {
        const long long row = nx + 1;
        long long cands[4] = {i, (i + 1) % nx, nx, -1};
        double acc = 0.0;
        for (int m = 0; m < 3; ++m) {
            long long f = cands[m];
            bool dup = false;
            for (int p = 0; p < m; ++p) if (cands[p] == f) dup = true;
            if (dup) continue;
            if (mask_ring) {
                if (j == 0 || j == ny - 1 || f == 0 || f == nx) continue;
            } else if (open_x) {
                if (f == 0 || f == nx) continue;
            }
            long long e = (f == nx) ? 0 : f;
            long long w = (e == 0) ? nx - 1 : e - 1;
            int mult = (e == i ? 1 : 0) + (w == i ? 1 : 0);
            if (mult == 0) continue;
            double scale = 0.5 * (double)mult;
            if (has_msf) {
                bool closed = !(mask_ring || open_x) && (f == nx);
                scale /= (double)msfu[j * row + (closed ? 0 : f)];
            }
            acc += cot_ru[(k * ny + j) * row + f] * scale;
        }
        g_mass_u[idx] += acc;
    }

    // Gather from rv[k, g, i] for candidate g in {j, (j+1)%ny, ny}
    {
        const long long nyf = ny + 1;
        long long cands[4] = {j, (j + 1) % ny, ny, -1};
        double acc = 0.0;
        for (int m = 0; m < 3; ++m) {
            long long g = cands[m];
            bool dup = false;
            for (int p = 0; p < m; ++p) if (cands[p] == g) dup = true;
            if (dup) continue;
            if (mask_ring) {
                if (g == 0 || g == ny || i == 0 || i == nx - 1) continue;
            } else if (open_y) {
                if (g == 0 || g == ny) continue;
            }
            long long e = (g == ny) ? 0 : g;
            long long s = (e == 0) ? ny - 1 : e - 1;
            int mult = (e == j ? 1 : 0) + (s == j ? 1 : 0);
            if (mult == 0) continue;
            double scale = 0.5 * (double)mult;
            if (has_msf) {
                bool closed = !(mask_ring || open_y) && (g == ny);
                scale /= (double)msfv[(closed ? 0 : g) * nx + i];
            }
            acc += cot_rv[(k * nyf + g) * nx + i] * scale;
        }
        g_mass_v[idx] += acc;
    }
}

// ============================================================================
// 8. dycore.cu :: slow_buoyancy_bwd (column-local, ZERO atomics)
// ============================================================================
static __device__ __forceinline__
double q_tot_d(const float* qv, const float* qc, const float* qr,
               const float* qi, const float* qs, const float* qg,
               const float* qh, size_t ix, int moist_mode)
{
    double q = (double)qv[ix] + (double)qc[ix] + (double)qr[ix];
    if (moist_mode >= 2) q += (double)qi[ix] + (double)qs[ix] + (double)qg[ix];
    if (moist_mode == 3) q += (double)qh[ix];
    return q;
}

extern "C" __global__
void slow_buoyancy_bwd(
    const float* __restrict__ p, const float* __restrict__ pb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ qv, const float* __restrict__ qc,
    const float* __restrict__ qr, const float* __restrict__ qi,
    const float* __restrict__ qs, const float* __restrict__ qg,
    const float* __restrict__ qh,
    const float* __restrict__ rdn, const float* __restrict__ rdnw,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ msft,
    int moist_mode, int has_msf, int base3d, int nz, int ny, int nx,
    const double* __restrict__ cot_rw_t,
    double* __restrict__ g_rw_t,
    double* __restrict__ g_p,
    double* __restrict__ g_mup,
    double* __restrict__ g_qv, double* __restrict__ g_qc, double* __restrict__ g_qr,
    double* __restrict__ g_qi, double* __restrict__ g_qs, double* __restrict__ g_qg,
    double* __restrict__ g_qh)
{
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t st = (size_t)ny * nx;
    if (c >= st) return;

    // Pass-through for rw_t[0..nz]
    for (int k = 0; k <= nz; ++k) {
        size_t ix = (size_t)k * st + c;
        g_rw_t[ix] += cot_rw_t[ix];
    }

    double scale = has_msf ? (C_G() / (double)msft[c]) : C_G();
    double gmup = 0.0;

    for (int k = 1; k <= nz; ++k) {
        size_t ix = (size_t)k * st + c;
        double g_term = cot_rw_t[ix] * scale;
        gmup -= g_term * (double)c1f[k];

        if (k == nz) {
            size_t top = (size_t)(nz - 1) * st + c;
            size_t below = top - st;
            double cqw = 0.0;
            if (moist_mode) {
                cqw = 0.5 * (q_tot_d(qv, qc, qr, qi, qs, qg, qh, top, moist_mode)
                           + q_tot_d(qv, qc, qr, qi, qs, qg, qh, below, moist_mode));
            }
            double cq1 = 1.0 / (1.0 + cqw);
            double pp_top = (double)p[top] - base_val(pb, nz - 1, c, st, base3d);
            g_p[top] += g_term * (-cq1 * 2.0 * (double)rdnw[nz - 1]);
            if (moist_mode) {
                double base_mass = (double)c1f[nz] * (double)mub2d[c] + (double)c2f[nz];
                double dterm_dcqw = (-cq1 * cq1) * (2.0 * (double)rdnw[nz - 1] * (-pp_top))
                                  - (cq1 * cq1) * base_mass;
                double gq = 0.5 * g_term * dterm_dcqw;
                g_qv[top] += gq; g_qv[below] += gq;
                g_qc[top] += gq; g_qc[below] += gq;
                g_qr[top] += gq; g_qr[below] += gq;
                if (moist_mode >= 2) {
                    g_qi[top] += gq; g_qi[below] += gq;
                    g_qs[top] += gq; g_qs[below] += gq;
                    g_qg[top] += gq; g_qg[below] += gq;
                }
                if (moist_mode == 3) {
                    g_qh[top] += gq; g_qh[below] += gq;
                }
            }
        } else {
            size_t im = ix - st;
            double dp = ((double)p[ix] - base_val(pb, k, c, st, base3d))
                      - ((double)p[im] - base_val(pb, k - 1, c, st, base3d));
            if (moist_mode) {
                double cqw = 0.5 * (q_tot_d(qv, qc, qr, qi, qs, qg, qh, ix, moist_mode)
                                  + q_tot_d(qv, qc, qr, qi, qs, qg, qh, im, moist_mode));
                double cq1 = 1.0 / (1.0 + cqw);
                double gdp = g_term * cq1 * (double)rdn[k];
                g_p[ix] += gdp;
                g_p[im] -= gdp;
                double base_mass = (double)c1f[k] * (double)mub2d[c] + (double)c2f[k];
                double dterm_dcqw = (-cq1 * cq1) * ((double)rdn[k] * dp) - (cq1 * cq1) * base_mass;
                double gq = 0.5 * g_term * dterm_dcqw;
                g_qv[ix] += gq; g_qv[im] += gq;
                g_qc[ix] += gq; g_qc[im] += gq;
                g_qr[ix] += gq; g_qr[im] += gq;
                if (moist_mode >= 2) {
                    g_qi[ix] += gq; g_qi[im] += gq;
                    g_qs[ix] += gq; g_qs[im] += gq;
                    g_qg[ix] += gq; g_qg[im] += gq;
                }
                if (moist_mode == 3) {
                    g_qh[ix] += gq; g_qh[im] += gq;
                }
            } else {
                double gdp = g_term * (double)rdn[k];
                g_p[ix] += gdp;
                g_p[im] -= gdp;
            }
        }
    }
    g_mup[c] += gmup;
}

// ============================================================================
// 9. dycore.cu :: small_step_init_column_bwd (column-local, ZERO atomics)
// ============================================================================
extern "C" __global__
void small_step_init_column_bwd(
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
    const double* __restrict__ cot_w_pp,
    const double* __restrict__ cot_th_pp,
    const double* __restrict__ cot_ph_pp,
    const double* __restrict__ cot_mu_pp,
    const double* __restrict__ cot_al_pp,
    const double* __restrict__ cot_p_pp,
    const double* __restrict__ cot_p_pp_old,
    double* __restrict__ g_w0, double* __restrict__ g_w,
    double* __restrict__ g_thp0, double* __restrict__ g_thp,
    double* __restrict__ g_php0, double* __restrict__ g_php,
    double* __restrict__ g_p, double* __restrict__ g_alt,
    double* __restrict__ g_mup0, double* __restrict__ g_mup)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;

    double mut = (double)mub2d[c] + (double)mup0[c];
    double mus = (double)mub2d[c] + (double)mup[c];
    double mupp = (double)mup0[c] - (double)mup[c];
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;

    double g_mut = 0.0;
    double g_mus = 0.0;
    double g_mupp = cot_mu_pp[c];

    // First accumulate direct cot_ph_pp into g_php0 / g_php and w_pp terms
    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + (size_t)c;
        double cft = (double)c1f[k] * mut + (double)c2f[k];
        double cfs = (double)c1f[k] * mus + (double)c2f[k];
        double gw = cot_w_pp[f] * inv_msf;
        g_w0[f] += gw * cft;
        g_w[f]  -= gw * cfs;
        g_mut   += gw * (double)w0[f] * (double)c1f[k];
        g_mus   -= gw * (double)w[f]  * (double)c1f[k];

        double gph = cot_ph_pp[f];
        g_php0[f] += gph;
        g_php[f]  -= gph;
    }

    // Now reverse half-level k = 0..nz-1 (including ph_pp -> al_pp -> p_pp path!)
    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + (size_t)c;
        size_t hp = h + st;
        size_t b = (size_t)k * bstr + boff;

        double cht = (double)c1h[k] * mut + (double)c2h[k];
        double chs = (double)c1h[k] * mus + (double)c2h[k];
        double tht = (double)thb[b] + (double)thp0[h];
        double ths = (double)thb[b] + (double)thp[h];
        double thpp = cht * tht - chs * ths;

        double alt_v = (double)alt[h];
        double p_v = (double)p[h];
        double c2a = C_GAMMA() * p_v / alt_v;
        double al0 = (double)c1h[k] * mupp;
        double al1 = alt_v * al0;
        double phpp_k  = (double)php0[h]  - (double)php[h];
        double phpp_kp = (double)php0[hp] - (double)php[hp];
        double dph = phpp_kp - phpp_k;
        double al2 = (double)rdnw[k] * dph;
        double al = -(al1 + al2) / cht;

        double p1 = al0 * ths;
#ifdef AD_SINGLE
        // thpp - al0 ths is cht (thp0 - thp): taken as that, not as a difference of column masses times temperatures
        double dth = (double)thp0[h] - (double)thp[h];
        double p2 = cht * dth;
        double p4 = cht * ths;
        double p5 = alt_v * dth / ths;
#else
        double p2 = thpp - p1;
        double p3 = alt_v * p2;
        double p4 = cht * ths;
        double p5 = p3 / p4;
#endif
        double p6 = p5 - al;

        double g_pnew = cot_p_pp[h] + cot_p_pp_old[h];
        double g_c2a = g_pnew * p6;
        double g_p6 = g_pnew * c2a;

        g_p[h] += g_c2a * (C_GAMMA() / alt_v);
        double g_alt_v = g_c2a * (-c2a / alt_v);

        double g_p5 = g_p6;
        double g_al = cot_al_pp[h] - g_p6;

        double g_p3 = g_p5 / p4;
        double g_p4 = -g_p5 * p5 / p4;
        g_alt_v += g_p3 * p2;
        double g_p2 = g_p3 * alt_v;

        double g_cht = g_p4 * ths;
        double g_ths = g_p4 * cht;

        double g_thpp = cot_th_pp[h] + g_p2;
        double g_p1 = -g_p2;
        g_mupp += g_p1 * (double)c1h[k] * ths;
        g_ths  += g_p1 * al0;

        // Reverse al = -(al1 + al2) / cht
        double g_al_num = -g_al / cht;
        g_cht   += -g_al * al / cht;
        g_alt_v += g_al_num * al0;
        g_mupp  += g_al_num * alt_v * (double)c1h[k];
        double g_dph = g_al_num * (double)rdnw[k];
        // dph = (php0[hp] - php[hp]) - (php0[h] - php[h])
        g_php0[hp] += g_dph;
        g_php[hp]  -= g_dph;
        g_php0[h]  -= g_dph;
        g_php[h]   += g_dph;

        g_alt[h] += g_alt_v;

        // Reverse thpp = cht * tht - chs * ths
        g_cht += g_thpp * tht;
        double g_tht = g_thpp * cht;
        double g_chs = -g_thpp * ths;
        g_ths += -g_thpp * chs;

        g_thp0[h] += g_tht;
        g_thp[h]  += g_ths;
        g_mut += g_cht * (double)c1h[k];
        g_mus += g_chs * (double)c1h[k];
    }

    g_mup0[c] += g_mut + g_mupp;
    g_mup[c]  += g_mus - g_mupp;
}

// ============================================================================
// 10. dycore.cu :: small_step_finish_column_bwd (column-local, INOUT on 0..3)
// ============================================================================
extern "C" __global__
void small_step_finish_column_bwd(
    const float* __restrict__ w_pre,
    const float* __restrict__ thp_pre,
    const float* __restrict__ mup_pre,
    const float* __restrict__ w_pp,
    const float* __restrict__ th_pp,
    const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ thb,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ msft,
    const float* __restrict__ h_diabatic,
    float hdiab_dt_f, int remove_hdiab, int has_msf, int base3d,
    int nz, int ny, int nx,
    const double* __restrict__ cot_w,
    const double* __restrict__ cot_thp,
    const double* __restrict__ cot_php,
    const double* __restrict__ cot_mup,
    double* __restrict__ g_w,
    double* __restrict__ g_thp,
    double* __restrict__ g_php,
    double* __restrict__ g_mup,
    double* __restrict__ g_w_pp,
    double* __restrict__ g_th_pp,
    double* __restrict__ g_ph_pp,
    double* __restrict__ g_mu_pp,
    double* __restrict__ g_hdiab)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ny * nx) return;
    size_t st = (size_t)ny * nx;
    size_t bstr = base3d ? st : 1;
    size_t boff = base3d ? (size_t)c : 0;

    double mus = (double)mub2d[c] + (double)mup_pre[c];
    double mun = mus + (double)mu_pp[c];
    double msf = has_msf ? (double)msft[c] : 1.0;
    double hdiab_dt = (double)hdiab_dt_f;

    double g_mus = 0.0;
    double g_mun = 0.0;

    for (int k = 0; k <= nz; ++k) {
        size_t f = (size_t)k * st + (size_t)c;
        double cs = (double)c1f[k] * mus + (double)c2f[k];
        double cn = (double)c1f[k] * mun + (double)c2f[k];
        double pp = (double)w_pp[f] * msf;
        double w_out = (cs * (double)w_pre[f] + pp) / cn;

        double gw = cot_w[f];
        double g_num = gw / cn;
        double g_cn  = -gw * w_out / cn;
        g_w[f]    += g_num * cs;
        g_w_pp[f] += g_num * msf;
        double g_cs = g_num * (double)w_pre[f];
        g_mus += g_cs * (double)c1f[k];
        g_mun += g_cn * (double)c1f[k];

        double gph = cot_php[f];
        g_php[f]   += gph;
        g_ph_pp[f] += gph;
    }

    for (int k = 0; k < nz; ++k) {
        size_t h = (size_t)k * st + (size_t)c;
        size_t b = (size_t)k * bstr + boff;
        double cs = (double)c1h[k] * mus + (double)c2h[k];
        double cn = (double)c1h[k] * mun + (double)c2h[k];
        double theta = (double)thb[b] + (double)thp_pre[h];
        double num = cs * theta + (double)th_pp[h];
        if (remove_hdiab) num -= hdiab_dt * cs * (double)h_diabatic[h];
        double quot = num / cn;

        double gth = cot_thp[h];
        double g_num = gth / cn;
        double g_cn  = -gth * quot / cn;
        g_thp[h]   += g_num * cs;
        g_th_pp[h] += g_num;
        double g_cs = g_num * theta;
        if (remove_hdiab) {
            g_cs -= g_num * hdiab_dt * (double)h_diabatic[h];
            if (g_hdiab) g_hdiab[h] -= g_num * hdiab_dt * cs;
        }
        g_mus += g_cs * (double)c1h[k];
        g_mun += g_cn * (double)c1h[k];
    }

    double g_mup_c = cot_mup[c] + g_mus + g_mun;
    double g_mupp_c = cot_mup[c] + g_mun;
    g_mup[c]   += g_mup_c;
    g_mu_pp[c] += g_mupp_c;
}

// ============================================================================
// 11. dycore.cu :: small_step_init_uv_bwd (2 passes, ZERO atomics)
// ============================================================================
extern "C" __global__
void small_step_init_uv_bwd_vel(
    const float* __restrict__ mup0, const float* __restrict__ mup,
    const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_u_pp, const double* __restrict__ cot_v_pp,
    double* __restrict__ g_u0, double* __restrict__ g_v0,
    double* __restrict__ g_u, double* __restrict__ g_v)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf;
    int i = r - j * nxf;

    if (j < ny) {
        int ia = boundary_x ? min(i, nx - 1) : (i % nx);
        int ib = boundary_x ? max(i - 1, 0)  : ((i - 1 + nx) % nx);
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        double mtf = 0.5 * (((double)mub2d[ca] + (double)mup0[ca]) + ((double)mub2d[cb] + (double)mup0[cb]));
        double msf = 0.5 * (((double)mub2d[ca] + (double)mup[ca])  + ((double)mub2d[cb] + (double)mup[cb]));
        double ct = (double)c1h[k] * mtf + (double)c2h[k];
        double cs = (double)c1h[k] * msf + (double)c2h[k];
        size_t ix = I3S(k, j, i, ny, nxf);
        double gv = cot_u_pp[ix] / (has_msf ? (double)msfu[(size_t)j * nxf + i] : 1.0);
        g_u0[ix] += gv * ct;
        g_u[ix]  -= gv * cs;
    }
    if (i < nx) {
        int ja = boundary_y ? min(j, ny - 1) : (j % ny);
        int jb = boundary_y ? max(j - 1, 0)  : ((j - 1 + ny) % ny);
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        double mtf = 0.5 * (((double)mub2d[ca] + (double)mup0[ca]) + ((double)mub2d[cb] + (double)mup0[cb]));
        double msf = 0.5 * (((double)mub2d[ca] + (double)mup[ca])  + ((double)mub2d[cb] + (double)mup[cb]));
        double ct = (double)c1h[k] * mtf + (double)c2h[k];
        double cs = (double)c1h[k] * msf + (double)c2h[k];
        size_t ix = I3S(k, j, i, nyf, nx);
        double gv = cot_v_pp[ix] / (has_msf ? (double)msfv[(size_t)j * nx + i] : 1.0);
        g_v0[ix] += gv * ct;
        g_v[ix]  -= gv * cs;
    }
}

extern "C" __global__
void small_step_init_uv_bwd_mu(
    const float* __restrict__ u0, const float* __restrict__ v0,
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ c1h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_u_pp, const double* __restrict__ cot_v_pp,
    double* __restrict__ g_mup0, double* __restrict__ g_mup)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    int nyf = ny + 1, nxf = nx + 1;

    double gm0 = 0.0, gm = 0.0;

    // Gather from u-faces iu in unique {i, i+1, 0, nx}
    int u_cands[4] = {i, i + 1, 0, nx};
    for (int m = 0; m < 4; ++m) {
        int iu = u_cands[m];
        if (iu < 0 || iu > nx) continue;
        bool dup = false;
        for (int p = 0; p < m; ++p) if (u_cands[p] == iu) dup = true;
        if (dup) continue;
        int ia = boundary_x ? min(iu, nx - 1) : (iu % nx);
        int ib = boundary_x ? max(iu - 1, 0)  : ((iu - 1 + nx) % nx);
        int mult = (ia == i ? 1 : 0) + (ib == i ? 1 : 0);
        if (mult == 0) continue;
        double wface = 0.5 * (double)mult / (has_msf ? (double)msfu[(size_t)j * nxf + iu] : 1.0);
        for (int k = 0; k < nz; ++k) {
            size_t ix = I3S(k, j, iu, ny, nxf);
            double gv = cot_u_pp[ix] * wface * (double)c1h[k];
            gm0 += gv * (double)u0[ix];
            gm  -= gv * (double)u[ix];
        }
    }

    // Gather from v-faces jv in unique {j, j+1, 0, ny}
    int v_cands[4] = {j, j + 1, 0, ny};
    for (int m = 0; m < 4; ++m) {
        int jv = v_cands[m];
        if (jv < 0 || jv > ny) continue;
        bool dup = false;
        for (int p = 0; p < m; ++p) if (v_cands[p] == jv) dup = true;
        if (dup) continue;
        int ja = boundary_y ? min(jv, ny - 1) : (jv % ny);
        int jb = boundary_y ? max(jv - 1, 0)  : ((jv - 1 + ny) % ny);
        int mult = (ja == j ? 1 : 0) + (jb == j ? 1 : 0);
        if (mult == 0) continue;
        double wface = 0.5 * (double)mult / (has_msf ? (double)msfv[(size_t)jv * nx + i] : 1.0);
        for (int k = 0; k < nz; ++k) {
            size_t ix = I3S(k, jv, i, nyf, nx);
            double gv = cot_v_pp[ix] * wface * (double)c1h[k];
            gm0 += gv * (double)v0[ix];
            gm  -= gv * (double)v[ix];
        }
    }

    g_mup0[col] += gm0;
    g_mup[col]  += gm;
}

// ============================================================================
// 12. dycore.cu :: small_step_finish_uv_bwd (2 passes, INOUT on u,v, ZERO atomics)
// ============================================================================
extern "C" __global__
void small_step_finish_uv_bwd_vel(
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_u, const double* __restrict__ cot_v,
    double* __restrict__ g_u, double* __restrict__ g_v,
    double* __restrict__ g_u_pp, double* __restrict__ g_v_pp)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf;
    int i = r - j * nxf;

    if (j < ny) {
        int ia = boundary_x ? min(i, nx - 1) : (i % nx);
        int ib = boundary_x ? max(i - 1, 0)  : ((i - 1 + nx) % nx);
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        double msa = (double)mub2d[ca] + (double)mup[ca];
        double msb = (double)mub2d[cb] + (double)mup[cb];
        double mna = msa + (double)mu_pp[ca];
        double mnb = msb + (double)mu_pp[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * (mna + mnb);
        double cs = (double)c1h[k] * msf + (double)c2h[k];
        double cn = (double)c1h[k] * mnf + (double)c2h[k];
        size_t ix = I3S(k, j, i, ny, nxf);
        double g_num = cot_u[ix] / cn;
        g_u[ix]    += g_num * cs;
        g_u_pp[ix] += g_num * (has_msf ? (double)msfu[(size_t)j * nxf + i] : 1.0);
    }
    if (i < nx) {
        int ja = boundary_y ? min(j, ny - 1) : (j % ny);
        int jb = boundary_y ? max(j - 1, 0)  : ((j - 1 + ny) % ny);
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        double msa = (double)mub2d[ca] + (double)mup[ca];
        double msb = (double)mub2d[cb] + (double)mup[cb];
        double mna = msa + (double)mu_pp[ca];
        double mnb = msb + (double)mu_pp[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * (mna + mnb);
        double cs = (double)c1h[k] * msf + (double)c2h[k];
        double cn = (double)c1h[k] * mnf + (double)c2h[k];
        size_t ix = I3S(k, j, i, nyf, nx);
        double g_num = cot_v[ix] / cn;
        g_v[ix]    += g_num * cs;
        g_v_pp[ix] += g_num * (has_msf ? (double)msfv[(size_t)j * nx + i] : 1.0);
    }
}

extern "C" __global__
void small_step_finish_uv_bwd_mu(
    const float* __restrict__ u_pre, const float* __restrict__ v_pre,
    const float* __restrict__ u_pp, const float* __restrict__ v_pp,
    const float* __restrict__ mup, const float* __restrict__ mu_pp,
    const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    int has_msf, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_u, const double* __restrict__ cot_v,
    double* __restrict__ g_mup, double* __restrict__ g_mu_pp)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= ny * nx) return;
    int j = col / nx;
    int i = col - j * nx;
    int nyf = ny + 1, nxf = nx + 1;

    double gm = 0.0, gmpp = 0.0;

    int u_cands[4] = {i, i + 1, 0, nx};
    for (int m = 0; m < 4; ++m) {
        int iu = u_cands[m];
        if (iu < 0 || iu > nx) continue;
        bool dup = false;
        for (int p = 0; p < m; ++p) if (u_cands[p] == iu) dup = true;
        if (dup) continue;
        int ia = boundary_x ? min(iu, nx - 1) : (iu % nx);
        int ib = boundary_x ? max(iu - 1, 0)  : ((iu - 1 + nx) % nx);
        int mult = (ia == i ? 1 : 0) + (ib == i ? 1 : 0);
        if (mult == 0) continue;
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        double msa = (double)mub2d[ca] + (double)mup[ca];
        double msb = (double)mub2d[cb] + (double)mup[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * ((msa + (double)mu_pp[ca]) + (msb + (double)mu_pp[cb]));
        double wface = 0.5 * (double)mult;
        double msf_u = has_msf ? (double)msfu[(size_t)j * nxf + iu] : 1.0;
        for (int k = 0; k < nz; ++k) {
            double cs = (double)c1h[k] * msf + (double)c2h[k];
            double cn = (double)c1h[k] * mnf + (double)c2h[k];
            size_t ix = I3S(k, j, iu, ny, nxf);
            double pp = (double)u_pp[ix] * msf_u;
            double u_out = (cs * (double)u_pre[ix] + pp) / cn;
            double g_num = cot_u[ix] / cn;
            double g_cs = g_num * (double)u_pre[ix];
            double g_cn = -g_num * u_out;
            double g_msf = g_cs * (double)c1h[k];
            double g_mnf = g_cn * (double)c1h[k];
            gm   += wface * (g_msf + g_mnf);
            gmpp += wface * g_mnf;
        }
    }

    int v_cands[4] = {j, j + 1, 0, ny};
    for (int m = 0; m < 4; ++m) {
        int jv = v_cands[m];
        if (jv < 0 || jv > ny) continue;
        bool dup = false;
        for (int p = 0; p < m; ++p) if (v_cands[p] == jv) dup = true;
        if (dup) continue;
        int ja = boundary_y ? min(jv, ny - 1) : (jv % ny);
        int jb = boundary_y ? max(jv - 1, 0)  : ((jv - 1 + ny) % ny);
        int mult = (ja == j ? 1 : 0) + (jb == j ? 1 : 0);
        if (mult == 0) continue;
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        double msa = (double)mub2d[ca] + (double)mup[ca];
        double msb = (double)mub2d[cb] + (double)mup[cb];
        double msf = 0.5 * (msa + msb);
        double mnf = 0.5 * ((msa + (double)mu_pp[ca]) + (msb + (double)mu_pp[cb]));
        double wface = 0.5 * (double)mult;
        double msf_v = has_msf ? (double)msfv[(size_t)jv * nx + i] : 1.0;
        for (int k = 0; k < nz; ++k) {
            double cs = (double)c1h[k] * msf + (double)c2h[k];
            double cn = (double)c1h[k] * mnf + (double)c2h[k];
            size_t ix = I3S(k, jv, i, nyf, nx);
            double pp = (double)v_pp[ix] * msf_v;
            double v_out = (cs * (double)v_pre[ix] + pp) / cn;
            double g_num = cot_v[ix] / cn;
            double g_cs = g_num * (double)v_pre[ix];
            double g_cn = -g_num * v_out;
            double g_msf = g_cs * (double)c1h[k];
            double g_mnf = g_cn * (double)c1h[k];
            gm   += wface * (g_msf + g_mnf);
            gmpp += wface * g_mnf;
        }
    }

    g_mup[col]   += gm;
    g_mu_pp[col] += gmpp;
}

// ============================================================================
// 13. dycore.cu :: slow_pgf_bwd (2 passes: face pass + column gather, ZERO atomics!)
// ============================================================================
static __device__ __forceinline__
double pp_val_d(const float* p, const float* pb, int k, size_t c, size_t st, int base3d) {
    return (double)p[(size_t)k * st + c] - base_val(pb, k, c, st, base3d);
}

static __device__ __forceinline__
double dpn_val_d(const float* p, const float* pb, int kf, size_t c, size_t st, int nz, int base3d,
                 const float* fnm, const float* fnp, double cf1, double cf2, double cf3,
                 int top_lid, double cfn, double cfn1)
{
    if (kf == nz) {
        if (!top_lid) return 0.0;
        return cfn * pp_val_d(p, pb, nz - 1, c, st, base3d) + cfn1 * pp_val_d(p, pb, nz - 2, c, st, base3d);
    }
    if (kf == 0) {
        return cf1 * pp_val_d(p, pb, 0, c, st, base3d)
             + cf2 * pp_val_d(p, pb, 1, c, st, base3d)
             + cf3 * pp_val_d(p, pb, 2, c, st, base3d);
    }
    return (double)fnm[kf] * pp_val_d(p, pb, kf, c, st, base3d)
         + (double)fnp[kf] * pp_val_d(p, pb, kf - 1, c, st, base3d);
}

static __device__ __forceinline__
void accum_dpn_adj(double g_dpn, int kf, size_t c, size_t st, int nz,
                   const float* fnm, const float* fnp, double cf1, double cf2, double cf3,
                   int top_lid, double cfn, double cfn1, double* g_p)
{
    if (kf == nz) {
        if (!top_lid) return;
        g_p[(size_t)(nz - 1) * st + c] += g_dpn * cfn;
        g_p[(size_t)(nz - 2) * st + c] += g_dpn * cfn1;
        return;
    }
    if (kf == 0) {
        g_p[(size_t)0 * st + c] += g_dpn * cf1;
        g_p[(size_t)1 * st + c] += g_dpn * cf2;
        g_p[(size_t)2 * st + c] += g_dpn * cf3;
        return;
    }
    g_p[(size_t)kf * st + c]       += g_dpn * (double)fnm[kf];
    g_p[(size_t)(kf - 1) * st + c] += g_dpn * (double)fnp[kf];
}

static __device__ __forceinline__
double php_half_d(const float* php, const float* phb, int k, size_t c, size_t st, int base3d) {
    double pert = (double)php[(size_t)k * st + c] + (double)php[(size_t)(k + 1) * st + c];
    if (!base3d) return 0.5 * pert;
    double base = (double)phb[(size_t)k * st + c] + (double)phb[(size_t)(k + 1) * st + c];
    return 0.5 * (base + pert);
}

static __device__
double pgf_face_fwd_d(size_t c_a, size_t c_b, int k, size_t st, int nz,
                      double rd, double half_rd,
                      const float* p, const float* pb, const float* al, const float* alt,
                      const float* php, const float* phb, const float* mup, const float* mub2d,
                      const float* c1h, const float* c2h, const float* rdnw,
                      const float* fnm, const float* fnp,
                      double cf1, double cf2, double cf3, int base3d,
                      int top_lid, double cfn, double cfn1)
{
    size_t a = (size_t)k * st + c_a;
    size_t b = (size_t)k * st + c_b;
    double muf = 0.5 * (((double)mub2d[c_a] + (double)mup[c_a]) + ((double)mub2d[c_b] + (double)mup[c_b]));
    double dmu = 0.5 * ((double)mup[c_a] + (double)mup[c_b]);
    double layer_mass = (double)c1h[k] * muf + (double)c2h[k];

    double bracket = ((double)php[a + st] - (double)php[b + st]) + ((double)php[a] - (double)php[b]);
    double alt_sum = (double)alt[a] + (double)alt[b];
    double dpp = pp_val_d(p, pb, k, c_a, st, base3d) - pp_val_d(p, pb, k, c_b, st, base3d);
    bracket += alt_sum * dpp;
    double al_sum = (double)al[a] + (double)al[b];
    double dpb = base_val(pb, k, c_a, st, base3d) - base_val(pb, k, c_b, st, base3d);
    bracket += al_sum * dpb;
    double left = half_rd * layer_mass * bracket;

    double dphp = php_half_d(php, phb, k, c_a, st, base3d) - php_half_d(php, phb, k, c_b, st, base3d);
    double dpf_hi = 0.5 * (dpn_val_d(p, pb, k + 1, c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                         + dpn_val_d(p, pb, k + 1, c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double dpf_lo = 0.5 * (dpn_val_d(p, pb, k,     c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                         + dpn_val_d(p, pb, k,     c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double vertical = (double)rdnw[k] * (dpf_hi - dpf_lo) - (double)c1h[k] * dmu;
    double right = rd * dphp * vertical;
    return left + right;
}

static __device__
void pgf_face_adj_for_col(
    double g_term, size_t col, size_t c_a, size_t c_b, int k, size_t st, int nz,
    double rd, double half_rd,
    const float* p, const float* pb, const float* al, const float* alt,
    const float* php, const float* phb, const float* mup, const float* mub2d,
    const float* c1h, const float* c2h, const float* rdnw,
    const float* fnm, const float* fnp,
    double cf1, double cf2, double cf3, int base3d,
    int top_lid, double cfn, double cfn1,
    double* g_p, double* g_al, double* g_alt, double* g_php, double& g_mup_acc)
{
    bool is_a = (c_a == col);
    bool is_b = (c_b == col);
    if (!is_a && !is_b) return;

    size_t a = (size_t)k * st + c_a;
    size_t b = (size_t)k * st + c_b;
    double muf = 0.5 * (((double)mub2d[c_a] + (double)mup[c_a]) + ((double)mub2d[c_b] + (double)mup[c_b]));
    double dmu = 0.5 * ((double)mup[c_a] + (double)mup[c_b]);
    double layer_mass = (double)c1h[k] * muf + (double)c2h[k];

    double bracket = ((double)php[a + st] - (double)php[b + st]) + ((double)php[a] - (double)php[b]);
    double alt_sum = (double)alt[a] + (double)alt[b];
    double dpp = pp_val_d(p, pb, k, c_a, st, base3d) - pp_val_d(p, pb, k, c_b, st, base3d);
    bracket += alt_sum * dpp;
    double al_sum = (double)al[a] + (double)al[b];
    double dpb = base_val(pb, k, c_a, st, base3d) - base_val(pb, k, c_b, st, base3d);
    bracket += al_sum * dpb;

    double dphp = php_half_d(php, phb, k, c_a, st, base3d) - php_half_d(php, phb, k, c_b, st, base3d);
    double dpf_hi = 0.5 * (dpn_val_d(p, pb, k + 1, c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                         + dpn_val_d(p, pb, k + 1, c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double dpf_lo = 0.5 * (dpn_val_d(p, pb, k,     c_a, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1)
                         + dpn_val_d(p, pb, k,     c_b, st, nz, base3d, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1));
    double vertical = (double)rdnw[k] * (dpf_hi - dpf_lo) - (double)c1h[k] * dmu;

    // Adjoints of left = half_rd * layer_mass * bracket
    double g_layer_mass = g_term * half_rd * bracket;
    double g_bracket    = g_term * half_rd * layer_mass;

    // Adjoints of right = rd * dphp * vertical
    double g_dphp     = g_term * rd * vertical;
    double g_vertical = g_term * rd * dphp;

    double g_muf = g_layer_mass * (double)c1h[k];
    double g_dmu = -g_vertical * (double)c1h[k];
    double mult_sum = (is_a ? 1.0 : 0.0) + (is_b ? 1.0 : 0.0);
    double mult_dif = (is_a ? 1.0 : 0.0) - (is_b ? 1.0 : 0.0);

    g_mup_acc += 0.5 * mult_sum * (g_muf + g_dmu);

    size_t ix = (size_t)k * st + col;
    // bracket: (php[a+st]-php[b+st]) + (php[a]-php[b]) + alt_sum*dpp + al_sum*dpb
    // dphp: 0.5*(php[a]+php[a+st]) - 0.5*(php[b]+php[b+st])
    double g_php_both = mult_dif * (g_bracket + 0.5 * g_dphp);
    g_php[ix]      += g_php_both;
    g_php[ix + st] += g_php_both;

    g_alt[ix] += mult_sum * g_bracket * dpp;
    g_p[ix]   += mult_dif * g_bracket * alt_sum;
    g_al[ix]  += mult_sum * g_bracket * dpb;

    // vertical: rdnw[k] * 0.5 * (dpn(k+1,a)+dpn(k+1,b) - dpn(k,a)-dpn(k,b))
    double g_dpn_hi =  0.5 * mult_sum * g_vertical * (double)rdnw[k];
    double g_dpn_lo = -0.5 * mult_sum * g_vertical * (double)rdnw[k];
    accum_dpn_adj(g_dpn_hi, k + 1, col, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1, g_p);
    accum_dpn_adj(g_dpn_lo, k,     col, st, nz, fnm, fnp, cf1, cf2, cf3, top_lid, cfn, cfn1, g_p);
}

extern "C" __global__
void slow_pgf_bwd_face(
    const float* __restrict__ p, const float* __restrict__ pb,
    const float* __restrict__ al, const float* __restrict__ alt,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1h, const float* __restrict__ c2h,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    float cf1, float cf2, float cf3, int top_lid, float cfn, float cfn1,
    int use_cq, float rdx, float rdy, float half_rdx, float half_rdy,
    int boundary_x, int boundary_y, int base3d, int nz, int ny, int nx,
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    double* __restrict__ g_ru_t, double* __restrict__ g_rv_t,
    double* __restrict__ g_cqu, double* __restrict__ g_cqv)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int rem = tid - k * nyf * nxf;
    int j = rem / nxf;
    int i = rem - j * nxf;
    size_t st = (size_t)ny * nx;

    if (j < ny) {
        size_t out = I3S(k, j, i, ny, nxf);
        g_ru_t[out] += cot_ru_t[out]; // INOUT pass-through
        if (use_cq && g_cqu && ((!boundary_x && i <= nx) || (boundary_x && i > 0 && i < nx))) {
            int ia = (i == nx) ? 0 : i;
            int ib = (i == 0) ? nx - 1 : i - 1;
            double term = pgf_face_fwd_d((size_t)j * nx + ia, (size_t)j * nx + ib, k, st, nz,
                (double)rdx, (double)half_rdx, p, pb, al, alt, php, phb, mup, mub2d,
                c1h, c2h, rdnw, fnm, fnp, (double)cf1, (double)cf2, (double)cf3, base3d,
                top_lid, (double)cfn, (double)cfn1);
            g_cqu[out] += -cot_ru_t[out] * term;
        }
    }
    if (i < nx) {
        size_t out = I3S(k, j, i, nyf, nx);
        g_rv_t[out] += cot_rv_t[out]; // INOUT pass-through
        if (use_cq && g_cqv && ((!boundary_y && j <= ny) || (boundary_y && j > 0 && j < ny))) {
            int ja = (j == ny) ? 0 : j;
            int jb = (j == 0) ? ny - 1 : j - 1;
            double term = pgf_face_fwd_d((size_t)ja * nx + i, (size_t)jb * nx + i, k, st, nz,
                (double)rdy, (double)half_rdy, p, pb, al, alt, php, phb, mup, mub2d,
                c1h, c2h, rdnw, fnm, fnp, (double)cf1, (double)cf2, (double)cf3, base3d,
                top_lid, (double)cfn, (double)cfn1);
            g_cqv[out] += -cot_rv_t[out] * term;
        }
    }
}

extern "C" __global__
void slow_pgf_bwd_col(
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
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    double* __restrict__ g_p, double* __restrict__ g_al, double* __restrict__ g_alt,
    double* __restrict__ g_php, double* __restrict__ g_mup)
{
    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t st = (size_t)ny * nx;
    if (col >= st) return;
    int j = (int)(col / nx);
    int i = (int)(col - (size_t)j * nx);
    int nyf = ny + 1, nxf = nx + 1;
    double gmup = 0.0;

    // Gather from all active u-faces touching column (j, i)
    int u_cands[4] = {i, (i + 1) % nx, nx, 0};
    for (int m = 0; m < 4; ++m) {
        int iu = u_cands[m];
        bool dup = false;
        for (int q = 0; q < m; ++q) if (u_cands[q] == iu) dup = true;
        if (dup) continue;
        bool active = (!boundary_x && iu <= nx) || (boundary_x && iu > 0 && iu < nx);
        if (!active) continue;
        int ia = (iu == nx) ? 0 : iu;
        int ib = (iu == 0) ? nx - 1 : iu - 1;
        if (ia != i && ib != i) continue;
        size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
        for (int k = 0; k < nz; ++k) {
            size_t out = I3S(k, j, iu, ny, nxf);
            double g_term = -cot_ru_t[out] * (use_cq ? (double)cqu[out] : 1.0);
            pgf_face_adj_for_col(g_term, col, ca, cb, k, st, nz, (double)rdx, (double)half_rdx,
                p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
                (double)cf1, (double)cf2, (double)cf3, base3d, top_lid, (double)cfn, (double)cfn1,
                g_p, g_al, g_alt, g_php, gmup);
        }
    }

    // Gather from all active v-faces touching column (j, i)
    int v_cands[4] = {j, (j + 1) % ny, ny, 0};
    for (int m = 0; m < 4; ++m) {
        int jv = v_cands[m];
        bool dup = false;
        for (int q = 0; q < m; ++q) if (v_cands[q] == jv) dup = true;
        if (dup) continue;
        bool active = (!boundary_y && jv <= ny) || (boundary_y && jv > 0 && jv < ny);
        if (!active) continue;
        int ja = (jv == ny) ? 0 : jv;
        int jb = (jv == 0) ? ny - 1 : jv - 1;
        if (ja != j && jb != j) continue;
        size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
        for (int k = 0; k < nz; ++k) {
            size_t out = I3S(k, jv, i, nyf, nx);
            double g_term = -cot_rv_t[out] * (use_cq ? (double)cqv[out] : 1.0);
            pgf_face_adj_for_col(g_term, col, ca, cb, k, st, nz, (double)rdy, (double)half_rdy,
                p, pb, al, alt, php, phb, mup, mub2d, c1h, c2h, rdnw, fnm, fnp,
                (double)cf1, (double)cf2, (double)cf3, base3d, top_lid, (double)cfn, (double)cfn1,
                g_p, g_al, g_alt, g_php, gmup);
        }
    }

    g_mup[col] += gmup;
}

// ============================================================================
// 14. dycore.cu :: slow_geopotential_bwd (5 zero-atomic gather passes)
// ============================================================================
#ifdef AD_SINGLE
// Single precision: the total geopotential as its two parts, so that the difference between two columns is taken part
// by part.  Summed first, a base value of 1e5 leaves the difference between neighbours three digits.
struct PhTot {
    double base, pert;
    __device__ __forceinline__ operator double() const { return base + pert; }
};
static __device__ __forceinline__
double operator-(const PhTot& a, const PhTot& b) { return (a.base - b.base) + (a.pert - b.pert); }
static __device__ __forceinline__
PhTot ph_tot_d(const float* php, const float* phb, int k, size_t c, size_t st, int base3d) {
    return {base_val(phb, k, c, st, base3d), (double)php[(size_t)k * st + c]};
}
#else
static __device__ __forceinline__
double ph_tot_d(const float* php, const float* phb, int k, size_t c, size_t st, int base3d) {
    return base_val(phb, k, c, st, base3d) + (double)php[(size_t)k * st + c];
}
#endif

static __device__ __forceinline__
double fcx_val_d(int face, int j, int k, int ny, int nx,
                 const float* u, const float* mup, const float* mub2d,
                 const float* c1f, const float* c2f, const float* msfu,
                 int has_msf, int top, double cfn, double cfn1)
{
    int fidx = (face == nx) ? 0 : (face % nx);
    int ia = fidx, ib = (fidx == 0) ? nx - 1 : fidx - 1;
    size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double mass = (double)c1f[k] * avg_m + (double)c2f[k];
    size_t f = I3S(k - 1, j, fidx, ny, nx + 1);
    double wind;
    if (top) {
        size_t fm = I3S(k - 2, j, fidx, ny, nx + 1);
        wind = cfn * (double)u[f] + cfn1 * (double)u[fm];
    } else {
        size_t fp = I3S(k, j, fidx, ny, nx + 1);
        wind = (double)u[fp] + (double)u[f];
    }
    double val = mass * wind;
    if (has_msf) val *= (double)msfu[(size_t)j * (nx + 1) + fidx];
    return val;
}

static __device__ __forceinline__
double fcy_val_d(int row, int i, int k, int ny, int nx,
                 const float* v, const float* mup, const float* mub2d,
                 const float* c1f, const float* c2f, const float* msfv,
                 int has_msf, int top, double cfn, double cfn1)
{
    int ridx = (row == ny) ? 0 : (row % ny);
    int ja = ridx, jb = (ridx == 0) ? ny - 1 : ridx - 1;
    size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double mass = (double)c1f[k] * avg_m + (double)c2f[k];
    size_t f = I3S(k - 1, ridx, i, ny + 1, nx);
    double wind;
    if (top) {
        size_t fm = I3S(k - 2, ridx, i, ny + 1, nx);
        wind = cfn * (double)v[f] + cfn1 * (double)v[fm];
    } else {
        size_t fp = I3S(k, ridx, i, ny + 1, nx);
        wind = (double)v[fp] + (double)v[f];
    }
    double val = mass * wind;
    if (has_msf) val *= (double)msfv[(size_t)ridx * nx + i];
    return val;
}

static __device__ __forceinline__
double centered_x_d(int i, int j, int k, size_t st, int nx,
                    const float* php, const float* phb, int base3d,
                    double w1, double w2, double w3, double denom)
{
    int ip1 = (i + 1) % nx, im1 = (i - 1 + nx) % nx;
    int ip2 = (i + 2) % nx, im2 = (i - 2 + nx) % nx;
    int ip3 = (i + 3) % nx, im3 = (i - 3 + nx) % nx;
    double d1 = ph_tot_d(php, phb, k, (size_t)j * nx + ip1, st, base3d) - ph_tot_d(php, phb, k, (size_t)j * nx + im1, st, base3d);
    double d2 = ph_tot_d(php, phb, k, (size_t)j * nx + ip2, st, base3d) - ph_tot_d(php, phb, k, (size_t)j * nx + im2, st, base3d);
    double d3 = ph_tot_d(php, phb, k, (size_t)j * nx + ip3, st, base3d) - ph_tot_d(php, phb, k, (size_t)j * nx + im3, st, base3d);
    return (w1 * d1 + w2 * d2 + w3 * d3) / denom;
}

static __device__ __forceinline__
double centered_y_d(int j, int i, int k, size_t st, int ny, int nx,
                    const float* php, const float* phb, int base3d,
                    double w1, double w2, double w3, double denom)
{
    int jp1 = (j + 1) % ny, jm1 = (j - 1 + ny) % ny;
    int jp2 = (j + 2) % ny, jm2 = (j - 2 + ny) % ny;
    int jp3 = (j + 3) % ny, jm3 = (j - 3 + ny) % ny;
    double d1 = ph_tot_d(php, phb, k, (size_t)jp1 * nx + i, st, base3d) - ph_tot_d(php, phb, k, (size_t)jm1 * nx + i, st, base3d);
    double d2 = ph_tot_d(php, phb, k, (size_t)jp2 * nx + i, st, base3d) - ph_tot_d(php, phb, k, (size_t)jm2 * nx + i, st, base3d);
    double d3 = ph_tot_d(php, phb, k, (size_t)jp3 * nx + i, st, base3d) - ph_tot_d(php, phb, k, (size_t)jm3 * nx + i, st, base3d);
    return (w1 * d1 + w2 * d2 + w3 * d3) / denom;
}

// Compute d(-hx(k, j, ic)) / d(fcx_value(face, j, k)) where face is either ic (is_right=0) or ic+1 (is_right=1).
static __device__ __forceinline__
double geopot_dhx_dfcx(int ic, int is_right, int j, int k, size_t st, int nz, int ny, int nx,
                       const float* php, const float* phb, const float* msft,
                       double quarter_rdx, int has_msf, int boundary_x, int specified, int order, int base3d)
{
    int top = (k == nz);
    double qrd = top ? (2.0 * quarter_rdx) : quarter_rdx;
    size_t c = (size_t)j * nx + ic;
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;

    if (order == 2) {
        if (boundary_x && (ic == 0 || ic == nx - 1)) return 0.0;
        double dph;
        if (!is_right) {
            int im = (ic - 1 + nx) % nx;
            dph = ph_tot_d(php, phb, k, c, st, base3d) - ph_tot_d(php, phb, k, (size_t)j * nx + im, st, base3d);
        } else {
            int ip = (ic + 1) % nx;
            dph = ph_tot_d(php, phb, k, (size_t)j * nx + ip, st, base3d) - ph_tot_d(php, phb, k, c, st, base3d);
        }
        return -qrd * dph * inv_msf;
    } else {
        if (specified && (ic < 3 || ic >= nx - 3)) {
            if (ic == 1 || ic == nx - 2) {
                double dph;
                if (!is_right) {
                    int im = (ic - 1 + nx) % nx;
                    dph = ph_tot_d(php, phb, k, c, st, base3d) - ph_tot_d(php, phb, k, (size_t)j * nx + im, st, base3d);
                } else {
                    int ip = (ic + 1) % nx;
                    dph = ph_tot_d(php, phb, k, (size_t)j * nx + ip, st, base3d) - ph_tot_d(php, phb, k, c, st, base3d);
                }
                return -qrd * dph * inv_msf;
            } else if (specified == 2 && (ic == 2 || ic == nx - 3)) {
                double diff = centered_x_d(ic, j, k, st, nx, php, phb, base3d, 8.0, -1.0, 0.0, 12.0);
                return -qrd * diff * inv_msf;
            }
            return 0.0;
        }
        double diff = centered_x_d(ic, j, k, st, nx, php, phb, base3d, 45.0, -9.0, 1.0, 60.0);
        return -qrd * diff * inv_msf;
    }
}

// Compute d(-hy(k, jc, i)) / d(fcy_value(row, i, k)) where row is either jc (is_north=0) or jc+1 (is_north=1).
static __device__ __forceinline__
double geopot_dhy_dfcy(int jc, int is_north, int i, int k, size_t st, int nz, int ny, int nx,
                       const float* php, const float* phb, const float* msft,
                       double quarter_rdy, int has_msf, int boundary_y, int specified, int order, int base3d)
{
    int top = (k == nz);
    double qrd = top ? (2.0 * quarter_rdy) : quarter_rdy;
    size_t c = (size_t)jc * nx + i;
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;

    if (order == 2) {
        if (boundary_y && (jc == 0 || jc == ny - 1)) return 0.0;
        double dph;
        if (!is_north) {
            int jm = (jc - 1 + ny) % ny;
            dph = ph_tot_d(php, phb, k, c, st, base3d) - ph_tot_d(php, phb, k, (size_t)jm * nx + i, st, base3d);
        } else {
            int jp = (jc + 1) % ny;
            dph = ph_tot_d(php, phb, k, (size_t)jp * nx + i, st, base3d) - ph_tot_d(php, phb, k, c, st, base3d);
        }
        return -qrd * dph * inv_msf;
    } else {
        if (specified && (jc < 3 || jc >= ny - 3)) {
            if (jc == 1 || jc == ny - 2) {
                double dph;
                if (!is_north) {
                    int jm = (jc - 1 + ny) % ny;
                    dph = ph_tot_d(php, phb, k, c, st, base3d) - ph_tot_d(php, phb, k, (size_t)jm * nx + i, st, base3d);
                } else {
                    int jp = (jc + 1) % ny;
                    dph = ph_tot_d(php, phb, k, (size_t)jp * nx + i, st, base3d) - ph_tot_d(php, phb, k, c, st, base3d);
                }
                return -qrd * dph * inv_msf;
            } else if (jc == 2 || jc == ny - 3) {
                double diff = centered_y_d(jc, i, k, st, ny, nx, php, phb, base3d, 8.0, -1.0, 0.0, 12.0);
                return -qrd * diff * inv_msf;
            }
            return 0.0;
        }
        double diff = centered_y_d(jc, i, k, st, ny, nx, php, phb, base3d, 45.0, -9.0, 1.0, 60.0);
        return -qrd * diff * inv_msf;
    }
}

extern "C" __global__
void slow_geopotential_bwd_vert(
    const float* __restrict__ ww, const float* __restrict__ w,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ rdnw, const float* __restrict__ fnm, const float* __restrict__ fnp,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ msft,
    int has_msf, int add_vertical, int base3d, int nz, int ny, int nx,
    const double* __restrict__ cot_rph_t,
    double* __restrict__ g_rph_t,
    double* __restrict__ g_ww,
    double* __restrict__ g_w,
    double* __restrict__ g_php,
    double* __restrict__ g_mup)
{
    size_t c = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t st = (size_t)ny * nx;
    if (c >= st) return;

    // k = 0 untouched -> pass through
    g_rph_t[c] += cot_rph_t[c];
    double inv_msf = has_msf ? (1.0 / (double)msft[c]) : 1.0;
    double gmup = 0.0;

    for (int k = 1; k <= nz; ++k) {
        size_t ix = (size_t)k * st + c;
        double cot = cot_rph_t[ix];
        int top = (k == nz);
        if (!(top && add_vertical)) {
            g_rph_t[ix] += cot; // INOUT pass-through (except top when add_vertical overwrites!)
        }
        if (add_vertical) {
            if (!top) {
                double ph_km = ph_tot_d(php, phb, k - 1, c, st, base3d);
                double ph_k  = ph_tot_d(php, phb, k,     c, st, base3d);
                double ph_kp = ph_tot_d(php, phb, k + 1, c, st, base3d);
                double wlo_avg = 0.5 * ((double)ww[ix] + (double)ww[ix - st]);
                double whi_avg = 0.5 * ((double)ww[ix + st] + (double)ww[ix]);
                double g_wd_hi = -cot * (double)fnm[k];
                double g_wd_lo = -cot * (double)fnp[k];
                // wd_lo = wlo_avg * rdnw[k-1] * (ph_k - ph_km)
                double g_wlo = g_wd_lo * (double)rdnw[k - 1] * (ph_k - ph_km) * 0.5;
                g_ww[ix]      += g_wlo;
                g_ww[ix - st] += g_wlo;
                double g_dph_lo = g_wd_lo * wlo_avg * (double)rdnw[k - 1];
                g_php[ix]      += g_dph_lo;
                g_php[ix - st] -= g_dph_lo;
                // wd_hi = whi_avg * rdnw[k] * (ph_kp - ph_k)
                double g_whi = g_wd_hi * (double)rdnw[k] * (ph_kp - ph_k) * 0.5;
                g_ww[ix + st] += g_whi;
                g_ww[ix]      += g_whi;
                double g_dph_hi = g_wd_hi * whi_avg * (double)rdnw[k];
                g_php[ix + st] += g_dph_hi;
                g_php[ix]      -= g_dph_hi;
            }
            double mass = (double)c1f[k] * ((double)mub2d[c] + (double)mup[c]) + (double)c2f[k];
            g_w[ix] += cot * mass * C_G() * inv_msf;
            gmup    += cot * (double)c1f[k] * C_G() * (double)w[ix] * inv_msf;
        }
    }
    g_mup[c] += gmup;
}

extern "C" __global__
void slow_geopotential_bwd_php(
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    float cfn, float cfn1,
    const float* __restrict__ msft, const float* __restrict__ msfu, const float* __restrict__ msfv,
    float quarter_rdx, float quarter_rdy,
    int has_msf, int boundary_x, int boundary_y, int specified, int order,
    int nz, int ny, int nx,
    const double* __restrict__ cot_rph_t,
    double* __restrict__ g_php)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz * st) return;
    int k = (int)(tid / st) + 1; // k = 1..nz
    size_t c = tid - (size_t)(k - 1) * st;
    int j = (int)(c / nx);
    int i = (int)(c - (size_t)j * nx);
    int top = (k == nz);
    double qrdx = top ? (2.0 * (double)quarter_rdx) : (double)quarter_rdx;
    double qrdy = top ? (2.0 * (double)quarter_rdy) : (double)quarter_rdy;
    double acc = 0.0;

    // X-direction gather from neighbor cells ic = (i + di + nx) % nx, di in [-3, 3]
    for (int di = -3; di <= 3; ++di) {
        int ic = (i + di + nx) % nx;
        // Avoid duplicate ic if nx < 7
        bool dup = false;
        for (int q = -3; q < di; ++q) if (((i + q + nx) % nx) == ic) dup = true;
        if (dup) continue;
        size_t cc = (size_t)j * nx + ic;
        double cot = cot_rph_t[(size_t)k * st + cc];
        double inv_msf = has_msf ? (1.0 / (double)msft[cc]) : 1.0;

        if (order == 2) {
            if (boundary_x && (ic == 0 || ic == nx - 1)) continue;
            int im = (ic - 1 + nx) % nx;
            int ip = (ic + 1) % nx;
            double coeff = 0.0;
            if (ic == i || im == i) {
                double f0 = fcx_val_d(ic, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                if (ic == i) coeff += f0;
                if (im == i) coeff -= f0;
            }
            if (ip == i || ic == i) {
                double f1 = fcx_val_d(ic + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                if (ip == i) coeff += f1;
                if (ic == i) coeff -= f1;
            }
            acc += -cot * qrdx * coeff * inv_msf;
        } else {
            if (specified && (ic < 3 || ic >= nx - 3)) {
                if (ic == 1 || ic == nx - 2) {
                    int im = (ic - 1 + nx) % nx;
                    int ip = (ic + 1) % nx;
                    double coeff = 0.0;
                    if (ic == i || im == i) {
                        double f0 = fcx_val_d(ic, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                        if (ic == i) coeff += f0;
                        if (im == i) coeff -= f0;
                    }
                    if (ip == i || ic == i) {
                        double f1 = fcx_val_d(ic + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                        if (ip == i) coeff += f1;
                        if (ic == i) coeff -= f1;
                    }
                    acc += -cot * qrdx * coeff * inv_msf;
                } else if (specified == 2 && (ic == 2 || ic == nx - 3)) {
                    double w = 0.0;
                    if (((ic + 1) % nx) == i)      w +=  8.0 / 12.0;
                    if (((ic - 1 + nx) % nx) == i) w -=  8.0 / 12.0;
                    if (((ic + 2) % nx) == i)      w += -1.0 / 12.0;
                    if (((ic - 2 + nx) % nx) == i) w -= -1.0 / 12.0;
                    if (w != 0.0) {
                        double csx = fcx_val_d(ic, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1)
                                   + fcx_val_d(ic + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                        acc += -cot * qrdx * csx * w * inv_msf;
                    }
                }
            } else {
                double w = 0.0;
                if (((ic + 1) % nx) == i)      w +=  45.0 / 60.0;
                if (((ic - 1 + nx) % nx) == i) w -=  45.0 / 60.0;
                if (((ic + 2) % nx) == i)      w +=  -9.0 / 60.0;
                if (((ic - 2 + nx) % nx) == i) w -=  -9.0 / 60.0;
                if (((ic + 3) % nx) == i)      w +=   1.0 / 60.0;
                if (((ic - 3 + nx) % nx) == i) w -=   1.0 / 60.0;
                if (w != 0.0) {
                    double csx = fcx_val_d(ic, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1)
                               + fcx_val_d(ic + 1, j, k, ny, nx, u, mup, mub2d, c1f, c2f, msfu, has_msf, top, (double)cfn, (double)cfn1);
                    acc += -cot * qrdx * csx * w * inv_msf;
                }
            }
        }
    }

    // Y-direction gather from neighbor cells jc = (j + dj + ny) % ny, dj in [-3, 3]
    for (int dj = -3; dj <= 3; ++dj) {
        int jc = (j + dj + ny) % ny;
        bool dup = false;
        for (int q = -3; q < dj; ++q) if (((j + q + ny) % ny) == jc) dup = true;
        if (dup) continue;
        size_t cc = (size_t)jc * nx + i;
        double cot = cot_rph_t[(size_t)k * st + cc];
        double inv_msf = has_msf ? (1.0 / (double)msft[cc]) : 1.0;

        if (order == 2) {
            if (boundary_y && (jc == 0 || jc == ny - 1)) continue;
            int jm = (jc - 1 + ny) % ny;
            int jp = (jc + 1) % ny;
            double coeff = 0.0;
            if (jc == j || jm == j) {
                double f0 = fcy_val_d(jc, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                if (jc == j) coeff += f0;
                if (jm == j) coeff -= f0;
            }
            if (jp == j || jc == j) {
                double f1 = fcy_val_d(jc + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                if (jp == j) coeff += f1;
                if (jc == j) coeff -= f1;
            }
            acc += -cot * qrdy * coeff * inv_msf;
        } else {
            if (specified && (jc < 3 || jc >= ny - 3)) {
                if (jc == 1 || jc == ny - 2) {
                    int jm = (jc - 1 + ny) % ny;
                    int jp = (jc + 1) % ny;
                    double coeff = 0.0;
                    if (jc == j || jm == j) {
                        double f0 = fcy_val_d(jc, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                        if (jc == j) coeff += f0;
                        if (jm == j) coeff -= f0;
                    }
                    if (jp == j || jc == j) {
                        double f1 = fcy_val_d(jc + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                        if (jp == j) coeff += f1;
                        if (jc == j) coeff -= f1;
                    }
                    acc += -cot * qrdy * coeff * inv_msf;
                } else if (jc == 2 || jc == ny - 3) {
                    double w = 0.0;
                    if (((jc + 1) % ny) == j)      w +=  8.0 / 12.0;
                    if (((jc - 1 + ny) % ny) == j) w -=  8.0 / 12.0;
                    if (((jc + 2) % ny) == j)      w += -1.0 / 12.0;
                    if (((jc - 2 + ny) % ny) == j) w -= -1.0 / 12.0;
                    if (w != 0.0) {
                        double csy = fcy_val_d(jc, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1)
                                   + fcy_val_d(jc + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                        acc += -cot * qrdy * csy * w * inv_msf;
                    }
                }
            } else {
                double w = 0.0;
                if (((jc + 1) % ny) == j)      w +=  45.0 / 60.0;
                if (((jc - 1 + ny) % ny) == j) w -=  45.0 / 60.0;
                if (((jc + 2) % ny) == j)      w +=  -9.0 / 60.0;
                if (((jc - 2 + ny) % ny) == j) w -=  -9.0 / 60.0;
                if (((jc + 3) % ny) == j)      w +=   1.0 / 60.0;
                if (((jc - 3 + ny) % ny) == j) w -=   1.0 / 60.0;
                if (w != 0.0) {
                    double csy = fcy_val_d(jc, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1)
                               + fcy_val_d(jc + 1, i, k, ny, nx, v, mup, mub2d, c1f, c2f, msfv, has_msf, top, (double)cfn, (double)cfn1);
                    acc += -cot * qrdy * csy * w * inv_msf;
                }
            }
        }
    }

    g_php[(size_t)k * st + c] += acc;
}

extern "C" __global__
void slow_geopotential_bwd_u(
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    float cfn, float cfn1,
    const float* __restrict__ msft, const float* __restrict__ msfu,
    float quarter_rdx, int has_msf, int boundary_x, int specified, int order, int base3d,
    int nz, int ny, int nx,
    const double* __restrict__ cot_rph_t,
    double* __restrict__ g_u)
{
    int nxf = nx + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * ny * nxf) return;
    int ku = tid / (ny * nxf);
    int rem = tid - ku * ny * nxf;
    int j = rem / nxf;
    int iu = rem - j * nxf;
    if (iu == nx) return; // fcx_value always uses fidx = face % nx in [0, nx-1]

    size_t st = (size_t)ny * nx;
    int ia = iu, ib = (iu == 0) ? nx - 1 : iu - 1;
    size_t ca = (size_t)j * nx + ia, cb = (size_t)j * nx + ib;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double msf_u = has_msf ? (double)msfu[(size_t)j * nxf + iu] : 1.0;

    // Cells using face iu: ic0 = iu (as left face, is_right=0) and ic1 = (iu-1+nx)%nx (as right face, is_right=1)
    int ic0 = iu;
    int ic1 = (iu - 1 + nx) % nx;
    double acc = 0.0;

    // Candidate full levels k in {ku, ku+1, nz}
    int kcands[3] = {ku, ku + 1, nz};
    for (int m = 0; m < 3; ++m) {
        int kf = kcands[m];
        if (kf < 1 || kf > nz) continue;
        bool dup = false;
        for (int q = 0; q < m; ++q) if (kcands[q] == kf) dup = true;
        if (dup) continue;
        double dw_du = 0.0;
        if (kf == nz) {
            if (ku == nz - 1) dw_du += (double)cfn;
            if (ku == nz - 2) dw_du += (double)cfn1;
        } else {
            if (ku == kf)     dw_du += 1.0;
            if (ku == kf - 1) dw_du += 1.0;
        }
        if (dw_du == 0.0) continue;
        double dfcx_du = ((double)c1f[kf] * avg_m + (double)c2f[kf]) * msf_u * dw_du;
        double g_fcx = cot_rph_t[(size_t)kf * st + (size_t)j * nx + ic0]
                     * geopot_dhx_dfcx(ic0, 0, j, kf, st, nz, ny, nx, php, phb, msft, (double)quarter_rdx, has_msf, boundary_x, specified, order, base3d)
                     + cot_rph_t[(size_t)kf * st + (size_t)j * nx + ic1]
                     * geopot_dhx_dfcx(ic1, 1, j, kf, st, nz, ny, nx, php, phb, msft, (double)quarter_rdx, has_msf, boundary_x, specified, order, base3d);
        acc += g_fcx * dfcx_du;
    }
    g_u[I3S(ku, j, iu, ny, nxf)] += acc;
}

extern "C" __global__
void slow_geopotential_bwd_v(
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ mup, const float* __restrict__ mub2d,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    float cfn, float cfn1,
    const float* __restrict__ msft, const float* __restrict__ msfv,
    float quarter_rdy, int has_msf, int boundary_y, int specified, int order, int base3d,
    int nz, int ny, int nx,
    const double* __restrict__ cot_rph_t,
    double* __restrict__ g_v)
{
    int nyf = ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * nyf * nx) return;
    int kv = tid / (nyf * nx);
    int rem = tid - kv * nyf * nx;
    int jv = rem / nx;
    int i = rem - jv * nx;
    if (jv == ny) return; // fcy_value always uses ridx = row % ny in [0, ny-1]

    size_t st = (size_t)ny * nx;
    int ja = jv, jb = (jv == 0) ? ny - 1 : jv - 1;
    size_t ca = (size_t)ja * nx + i, cb = (size_t)jb * nx + i;
    double avg_m = 0.5 * (((double)mub2d[ca] + (double)mup[ca]) + ((double)mub2d[cb] + (double)mup[cb]));
    double msf_v = has_msf ? (double)msfv[(size_t)jv * nx + i] : 1.0;

    int jc0 = jv;
    int jc1 = (jv - 1 + ny) % ny;
    double acc = 0.0;

    int kcands[3] = {kv, kv + 1, nz};
    for (int m = 0; m < 3; ++m) {
        int kf = kcands[m];
        if (kf < 1 || kf > nz) continue;
        bool dup = false;
        for (int q = 0; q < m; ++q) if (kcands[q] == kf) dup = true;
        if (dup) continue;
        double dw_dv = 0.0;
        if (kf == nz) {
            if (kv == nz - 1) dw_dv += (double)cfn;
            if (kv == nz - 2) dw_dv += (double)cfn1;
        } else {
            if (kv == kf)     dw_dv += 1.0;
            if (kv == kf - 1) dw_dv += 1.0;
        }
        if (dw_dv == 0.0) continue;
        double dfcy_dv = ((double)c1f[kf] * avg_m + (double)c2f[kf]) * msf_v * dw_dv;
        double g_fcy = cot_rph_t[(size_t)kf * st + (size_t)jc0 * nx + i]
                     * geopot_dhy_dfcy(jc0, 0, i, kf, st, nz, ny, nx, php, phb, msft, (double)quarter_rdy, has_msf, boundary_y, specified, order, base3d)
                     + cot_rph_t[(size_t)kf * st + (size_t)jc1 * nx + i]
                     * geopot_dhy_dfcy(jc1, 1, i, kf, st, nz, ny, nx, php, phb, msft, (double)quarter_rdy, has_msf, boundary_y, specified, order, base3d);
        acc += g_fcy * dfcy_dv;
    }
    g_v[I3S(kv, jv, i, nyf, nx)] += acc;
}

extern "C" __global__
void slow_geopotential_bwd_mup(
    const float* __restrict__ u, const float* __restrict__ v,
    const float* __restrict__ php, const float* __restrict__ phb,
    const float* __restrict__ c1f, float cfn, float cfn1,
    const float* __restrict__ msft, const float* __restrict__ msfu, const float* __restrict__ msfv,
    float quarter_rdx, float quarter_rdy,
    int has_msf, int boundary_x, int boundary_y, int specified, int order, int base3d,
    int nz, int ny, int nx,
    const double* __restrict__ cot_rph_t,
    double* __restrict__ g_mup)
{
    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t st = (size_t)ny * nx;
    if (col >= st) return;
    int j = (int)(col / nx);
    int i = (int)(col - (size_t)j * nx);
    double gmup = 0.0;

    // X-faces referencing column (j, i): f0 = i (as ia) and f1 = (i+1)%nx (as ib)
    int xfaces[2] = {i, (i + 1) % nx};
    for (int f = 0; f < 2; ++f) {
        int face = xfaces[f];
        int ic0 = face;
        int ic1 = (face - 1 + nx) % nx;
        double msf_u = has_msf ? (double)msfu[(size_t)j * (nx + 1) + face] : 1.0;
        for (int k = 1; k <= nz; ++k) {
            int top = (k == nz);
            size_t fu = I3S(k - 1, j, face, ny, nx + 1);
            double wind = top
                ? ((double)cfn * (double)u[fu] + (double)cfn1 * (double)u[I3S(k - 2, j, face, ny, nx + 1)])
                : ((double)u[I3S(k, j, face, ny, nx + 1)] + (double)u[fu]);
            double dfcx_dmup = 0.5 * (double)c1f[k] * wind * msf_u;
            double g_fcx = cot_rph_t[(size_t)k * st + (size_t)j * nx + ic0]
                         * geopot_dhx_dfcx(ic0, 0, j, k, st, nz, ny, nx, php, phb, msft, (double)quarter_rdx, has_msf, boundary_x, specified, order, base3d)
                         + cot_rph_t[(size_t)k * st + (size_t)j * nx + ic1]
                         * geopot_dhx_dfcx(ic1, 1, j, k, st, nz, ny, nx, php, phb, msft, (double)quarter_rdx, has_msf, boundary_x, specified, order, base3d);
            gmup += g_fcx * dfcx_dmup;
        }
    }

    // Y-faces referencing column (j, i): r0 = j (as ja) and r1 = (j+1)%ny (as jb)
    int yfaces[2] = {j, (j + 1) % ny};
    for (int f = 0; f < 2; ++f) {
        int row = yfaces[f];
        int jc0 = row;
        int jc1 = (row - 1 + ny) % ny;
        double msf_v = has_msf ? (double)msfv[(size_t)row * nx + i] : 1.0;
        for (int k = 1; k <= nz; ++k) {
            int top = (k == nz);
            size_t fv = I3S(k - 1, row, i, ny + 1, nx);
            double wind = top
                ? ((double)cfn * (double)v[fv] + (double)cfn1 * (double)v[I3S(k - 2, row, i, ny + 1, nx)])
                : ((double)v[I3S(k, row, i, ny + 1, nx)] + (double)v[fv]);
            double dfcy_dmup = 0.5 * (double)c1f[k] * wind * msf_v;
            double g_fcy = cot_rph_t[(size_t)k * st + (size_t)jc0 * nx + i]
                         * geopot_dhy_dfcy(jc0, 0, i, k, st, nz, ny, nx, php, phb, msft, (double)quarter_rdy, has_msf, boundary_y, specified, order, base3d)
                         + cot_rph_t[(size_t)k * st + (size_t)jc1 * nx + i]
                         * geopot_dhy_dfcy(jc1, 1, i, k, st, nz, ny, nx, php, phb, msft, (double)quarter_rdy, has_msf, boundary_y, specified, order, base3d);
            gmup += g_fcy * dfcy_dmup;
        }
    }

    g_mup[col] += gmup;
}

// ============================================================================
// 15. coriolis_map.cu :: coriolis_curvature_bwd (gather-transpose, ZERO atomics!)
// ============================================================================
static __device__ __forceinline__
double rw_at_d(const float* w, const float* mut, const float* msft,
               const float* c1f, const float* c2f, int kf, size_t c, size_t st)
{
    return ((double)c1f[kf] * (double)mut[c] + (double)c2f[kf]) * (double)w[(size_t)kf * st + c] / (double)msft[c];
}

static __device__ __forceinline__
double vxgm_at_d(const float* u, const float* v, const float* msfu, const float* msfv,
                 double rdx, double rdy, int k, int j, int i, int ny, int nx)
{
    int nxf = nx + 1;
    double ub = 0.5 * ((double)u[I3S(k, j, i, ny, nxf)] + (double)u[I3S(k, j, i + 1, ny, nxf)]);
    double vb = 0.5 * ((double)v[I3S(k, j, i, ny + 1, nx)] + (double)v[I3S(k, j + 1, i, ny + 1, nx)]);
    return ub * ((double)msfv[(size_t)(j + 1) * nx + i] - (double)msfv[(size_t)j * nx + i]) * rdy
         - vb * ((double)msfu[(size_t)j * nxf + i + 1]  - (double)msfu[(size_t)j * nxf + i]) * rdx;
}

// Pass 1: Compute g_vxgm(nz,ny,nx) and g_rw(nz+1,ny,nx) directly by gather (ZERO atomics),
// plus pass through INOUT cot_ru_t, cot_rv_t, cot_rw_t!
extern "C" __global__
void coriolis_bwd_vxgm(
    const float* __restrict__ ru, const float* __restrict__ rv,
    int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    double* __restrict__ g_vxgm)
{
    size_t st = (size_t)ny * nx;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz * st) return;
    int k = (int)(tid / st);
    size_t c = tid - (size_t)k * st;
    int j = (int)(c / nx);
    int i = (int)(c - (size_t)j * nx);
    int nyf = ny + 1, nxf = nx + 1;
    double acc = 0.0;

    // From ru_t[k, j, iu] where ic(iu)==i or imc(iu)==i
    int u_cands[4] = {i, (i + 1) % nx, nx, 0};
    for (int m = 0; m < 4; ++m) {
        int iu = u_cands[m];
        bool dup = false;
        for (int q = 0; q < m; ++q) if (u_cands[q] == iu) dup = true;
        if (dup) continue;
        if (boundary_x && (iu == 0 || iu == nx)) continue;
        int ic = (iu == nx) ? 0 : iu;
        int imc = (iu == 0) ? nx - 1 : iu - 1;
        int mult = (ic == i ? 1 : 0) + (imc == i ? 1 : 0);
        if (mult == 0) continue;
        double rv4 = 0.25 * ((double)rv[I3S(k, j, imc, nyf, nx)] + (double)rv[I3S(k, j, ic, nyf, nx)]
                           + (double)rv[I3S(k, j + 1, imc, nyf, nx)] + (double)rv[I3S(k, j + 1, ic, nyf, nx)]);
        acc += 0.5 * (double)mult * cot_ru_t[I3S(k, j, iu, ny, nxf)] * rv4;
    }

    // From rv_t[k, jv, i] where jc(jv)==j or jmc(jv)==j
    int v_cands[4] = {j, (j + 1) % ny, ny, 0};
    for (int m = 0; m < 4; ++m) {
        int jv = v_cands[m];
        bool dup = false;
        for (int q = 0; q < m; ++q) if (v_cands[q] == jv) dup = true;
        if (dup) continue;
        if (boundary_y && (jv == 0 || jv == ny)) continue;
        int jc = (jv == ny) ? 0 : jv;
        int jmc = (jv == 0) ? ny - 1 : jv - 1;
        int mult = (jc == j ? 1 : 0) + (jmc == j ? 1 : 0);
        if (mult == 0) continue;
        double ru4 = 0.25 * ((double)ru[I3S(k, jc, i, ny, nxf)] + (double)ru[I3S(k, jc, i + 1, ny, nxf)]
                           + (double)ru[I3S(k, jmc, i, ny, nxf)] + (double)ru[I3S(k, jmc, i + 1, ny, nxf)]);
        acc += -0.5 * (double)mult * cot_rv_t[I3S(k, jv, i, nyf, nx)] * ru4;
    }

    g_vxgm[tid] = acc;
}

extern "C" __global__
void coriolis_bwd_w_mut(
    const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ w,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ e, const float* __restrict__ sina, const float* __restrict__ cosa,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    const double* __restrict__ cot_rw_t,
    double* __restrict__ g_w, double* __restrict__ g_mut, double* __restrict__ g_rw_t)
{
    size_t st = (size_t)ny * nx;
    size_t col = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= st) return;
    int j = (int)(col / nx);
    int i = (int)(col - (size_t)j * nx);
    int nyf = ny + 1, nxf = nx + 1;
    double inv_msf = 1.0 / (double)msft[col];
    double mut_v = (double)mut[col];
    double gmut_acc = 0.0;

    int u_cands[4] = {i, (i + 1) % nx, nx, 0};
    int v_cands[4] = {j, (j + 1) % ny, ny, 0};

    for (int kf = 0; kf <= nz; ++kf) {
        size_t wix = (size_t)kf * st + col;
        g_rw_t[wix] += cot_rw_t[wix]; // INOUT pass-through for all k=0..nz

        double g_rw = 0.0;
        // rw_at(kf, j, i) is read by k_layer in {kf - 1, kf} intersected with [0, nz-1]
        for (int dk = -1; dk <= 0; ++dk) {
            int k = kf + dk;
            if (k < 0 || k >= nz) continue;
            // From ru_t[k, j, iu]
            for (int m = 0; m < 4; ++m) {
                int iu = u_cands[m];
                bool dup = false;
                for (int q = 0; q < m; ++q) if (u_cands[q] == iu) dup = true;
                if (dup) continue;
                if (boundary_x && (iu == 0 || iu == nx)) continue;
                int ic = (iu == nx) ? 0 : iu;
                int imc = (iu == 0) ? nx - 1 : iu - 1;
                int mult = (ic == i ? 1 : 0) + (imc == i ? 1 : 0);
                if (mult == 0) continue;
                size_t cA = (size_t)j * nx + ic, cB = (size_t)j * nx + imc;
                size_t out = I3S(k, j, iu, ny, nxf);
                double ec = 0.5 * ((double)e[cA] + (double)e[cB]) * (0.5 * ((double)cosa[cA] + (double)cosa[cB]));
                double g_rw4 = -cot_ru_t[out] * (ec + (double)u[out] * C_RERADIUS());
                g_rw += 0.25 * (double)mult * g_rw4;
            }
            // From rv_t[k, jv, i]
            for (int m = 0; m < 4; ++m) {
                int jv = v_cands[m];
                bool dup = false;
                for (int q = 0; q < m; ++q) if (v_cands[q] == jv) dup = true;
                if (dup) continue;
                if (boundary_y && (jv == 0 || jv == ny)) continue;
                int jc = (jv == ny) ? 0 : jv;
                int jmc = (jv == 0) ? ny - 1 : jv - 1;
                int mult = (jc == j ? 1 : 0) + (jmc == j ? 1 : 0);
                if (mult == 0) continue;
                size_t cA = (size_t)jc * nx + i, cB = (size_t)jmc * nx + i;
                size_t out = I3S(k, jv, i, nyf, nx);
                double es = 0.5 * ((double)e[cA] + (double)e[cB]) * (0.5 * ((double)sina[cA] + (double)sina[cB]));
                double g_rw4 = cot_rv_t[out] * (es - (double)v[out] * C_RERADIUS());
                g_rw += 0.25 * (double)mult * g_rw4;
            }
        }
        g_w[wix] += g_rw * ((double)c1f[kf] * mut_v + (double)c2f[kf]) * inv_msf;
        gmut_acc += g_rw * (double)c1f[kf] * (double)w[wix] * inv_msf;
    }
    g_mut[col] += gmut_acc;
}

extern "C" __global__
void coriolis_bwd_u_ru(
    const float* __restrict__ ru, const float* __restrict__ u,
    const float* __restrict__ v, const float* __restrict__ w,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    const float* __restrict__ f, const float* __restrict__ e, const float* __restrict__ cosa,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    float rdx_f, float rdy_f, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ g_vxgm,
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    const double* __restrict__ cot_rw_t,
    double* __restrict__ g_ru, double* __restrict__ g_u, double* __restrict__ g_ru_t)
{
    int nxf = nx + 1, nyf = ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * ny * nxf) return;
    int k = tid / (ny * nxf);
    int rem = tid - k * ny * nxf;
    int j = rem / nxf;
    int iu = rem - j * nxf;
    size_t st = (size_t)ny * nx;
    size_t uix = I3S(k, j, iu, ny, nxf);
    double rdx = (double)rdx_f, rdy = (double)rdy_f;

    g_ru_t[uix] += cot_ru_t[uix]; // INOUT pass-through

    double gu = 0.0, gru = 0.0;

    // 1. Direct term in ru_t[k, j, iu]: -u[k,j,iu] * RERADIUS * rw4
    if (!boundary_x || (iu > 0 && iu < nx)) {
        int ic = (iu == nx) ? 0 : iu;
        int imc = (iu == 0) ? nx - 1 : iu - 1;
        size_t cA = (size_t)j * nx + ic, cB = (size_t)j * nx + imc;
        double rw4 = 0.25 * (rw_at_d(w, mut, msft, c1f, c2f, k, cB, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k + 1, cB, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k, cA, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k + 1, cA, st));
        gu += -cot_ru_t[uix] * C_RERADIUS() * rw4;
    }

    // 2. From vxgm(k, j, ic) and rw_t(kf, j, ic) and rv_t(k, jv, ic) for ic in {iu, iu-1}
    for (int side = 0; side < 2; ++side) {
        int ic = iu - side;
        if (ic < 0 || ic >= nx) continue;
        size_t cell = (size_t)j * nx + ic;

        // 2a. vxgm(k, j, ic) reads ub = 0.5*(u[k,j,ic] + u[k,j,ic+1])
        double dmsfv = ((double)msfv[(size_t)(j + 1) * nx + ic] - (double)msfv[(size_t)j * nx + ic]) * rdy;
        gu += g_vxgm[(size_t)k * st + cell] * 0.5 * dmsfv;

        // 2b. rw_t(kf, j, ic) for kf in {k, k+1} with 1 <= kf < nz
        for (int dk = 0; dk <= 1; ++dk) {
            int kf = k + dk;
            if (kf < 1 || kf >= nz) continue;
            double wt = 0.5 * (dk == 0 ? (double)fzm[kf] : (double)fzp[kf]);
            double ruf = 0.5 * ((double)fzm[kf] * ((double)ru[I3S(kf, j, ic, ny, nxf)] + (double)ru[I3S(kf, j, ic + 1, ny, nxf)])
                              + (double)fzp[kf] * ((double)ru[I3S(kf - 1, j, ic, ny, nxf)] + (double)ru[I3S(kf - 1, j, ic + 1, ny, nxf)]));
            double uf  = 0.5 * ((double)fzm[kf] * ((double)u[I3S(kf, j, ic, ny, nxf)] + (double)u[I3S(kf, j, ic + 1, ny, nxf)])
                              + (double)fzp[kf] * ((double)u[I3S(kf - 1, j, ic, ny, nxf)] + (double)u[I3S(kf - 1, j, ic + 1, ny, nxf)]));
            double cotw = cot_rw_t[(size_t)kf * st + cell];
            gu  += cotw * C_RERADIUS() * ruf * wt;
            gru += cotw * ((double)e[cell] * (double)cosa[cell] + C_RERADIUS() * uf) * wt;
        }

        // 2c. rv_t(k, jv, ic) where jc(jv)==j or jmc(jv)==j reads ru4
        int v_cands[4] = {j, (j + 1) % ny, ny, 0};
        for (int m = 0; m < 4; ++m) {
            int jv = v_cands[m];
            bool dup = false;
            for (int q = 0; q < m; ++q) if (v_cands[q] == jv) dup = true;
            if (dup) continue;
            if (boundary_y && (jv == 0 || jv == ny)) continue;
            int jc = (jv == ny) ? 0 : jv;
            int jmc = (jv == 0) ? ny - 1 : jv - 1;
            int mult = (jc == j ? 1 : 0) + (jmc == j ? 1 : 0);
            if (mult == 0) continue;
            size_t cA = (size_t)jc * nx + ic, cB = (size_t)jmc * nx + ic;
            double vx = 0.5 * (vxgm_at_d(u, v, msfu, msfv, rdx, rdy, k, jc, ic, ny, nx)
                             + vxgm_at_d(u, v, msfu, msfv, rdx, rdy, k, jmc, ic, ny, nx));
            double g_ru4 = cot_rv_t[I3S(k, jv, ic, nyf, nx)] * (-0.5 * ((double)f[cA] + (double)f[cB]) - vx);
            gru += 0.25 * (double)mult * g_ru4;
        }
    }

    g_u[uix]  += gu;
    g_ru[uix] += gru;
}

extern "C" __global__
void coriolis_bwd_v_rv(
    const float* __restrict__ rv, const float* __restrict__ u,
    const float* __restrict__ v, const float* __restrict__ w,
    const float* __restrict__ mut, const float* __restrict__ msft,
    const float* __restrict__ msfu, const float* __restrict__ msfv,
    const float* __restrict__ f, const float* __restrict__ e, const float* __restrict__ sina,
    const float* __restrict__ c1f, const float* __restrict__ c2f,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    float rdx_f, float rdy_f, int boundary_x, int boundary_y, int nz, int ny, int nx,
    const double* __restrict__ g_vxgm,
    const double* __restrict__ cot_ru_t, const double* __restrict__ cot_rv_t,
    const double* __restrict__ cot_rw_t,
    double* __restrict__ g_rv, double* __restrict__ g_v, double* __restrict__ g_rv_t)
{
    int nxf = nx + 1, nyf = ny + 1;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * nyf * nx) return;
    int k = tid / (nyf * nx);
    int rem = tid - k * nyf * nx;
    int jv = rem / nx;
    int i = rem - jv * nx;
    size_t st = (size_t)ny * nx;
    size_t vix = I3S(k, jv, i, nyf, nx);
    double rdx = (double)rdx_f, rdy = (double)rdy_f;

    g_rv_t[vix] += cot_rv_t[vix]; // INOUT pass-through

    double gv = 0.0, grv = 0.0;

    // 1. Direct term in rv_t[k, jv, i]: -v[k,jv,i] * RERADIUS * rw4
    if (!boundary_y || (jv > 0 && jv < ny)) {
        int jc = (jv == ny) ? 0 : jv;
        int jmc = (jv == 0) ? ny - 1 : jv - 1;
        size_t cA = (size_t)jc * nx + i, cB = (size_t)jmc * nx + i;
        double rw4 = 0.25 * (rw_at_d(w, mut, msft, c1f, c2f, k, cB, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k + 1, cB, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k, cA, st)
                           + rw_at_d(w, mut, msft, c1f, c2f, k + 1, cA, st));
        gv += -cot_rv_t[vix] * C_RERADIUS() * rw4;
    }

    // 2. From vxgm(k, jc, i), rw_t(kf, jc, i), ru_t(k, jc, iu) for jc in {jv, jv-1}
    for (int side = 0; side < 2; ++side) {
        int jc = jv - side;
        if (jc < 0 || jc >= ny) continue;
        size_t cell = (size_t)jc * nx + i;

        // 2a. vxgm(k, jc, i) has -vb * (msfu[jc,i+1] - msfu[jc,i]) * rdx
        double dmsfu = ((double)msfu[(size_t)jc * nxf + i + 1] - (double)msfu[(size_t)jc * nxf + i]) * rdx;
        gv += -g_vxgm[(size_t)k * st + cell] * 0.5 * dmsfu;

        // 2b. rw_t(kf, jc, i) for kf in {k, k+1} with 1 <= kf < nz
        for (int dk = 0; dk <= 1; ++dk) {
            int kf = k + dk;
            if (kf < 1 || kf >= nz) continue;
            double wt = 0.5 * (dk == 0 ? (double)fzm[kf] : (double)fzp[kf]);
            double rvf = 0.5 * ((double)fzm[kf] * ((double)rv[I3S(kf, jc, i, nyf, nx)] + (double)rv[I3S(kf, jc + 1, i, nyf, nx)])
                              + (double)fzp[kf] * ((double)rv[I3S(kf - 1, jc, i, nyf, nx)] + (double)rv[I3S(kf - 1, jc + 1, i, nyf, nx)]));
            double vf  = 0.5 * ((double)fzm[kf] * ((double)v[I3S(kf, jc, i, nyf, nx)] + (double)v[I3S(kf, jc + 1, i, nyf, nx)])
                              + (double)fzp[kf] * ((double)v[I3S(kf - 1, jc, i, nyf, nx)] + (double)v[I3S(kf - 1, jc + 1, i, nyf, nx)]));
            double cotw = cot_rw_t[(size_t)kf * st + cell];
            gv  += cotw * C_RERADIUS() * rvf * wt;
            grv += cotw * (-(double)e[cell] * (double)sina[cell] + C_RERADIUS() * vf) * wt;
        }

        // 2c. ru_t(k, jc, iu) where ic(iu)==i or imc(iu)==i reads rv4
        int u_cands[4] = {i, (i + 1) % nx, nx, 0};
        for (int m = 0; m < 4; ++m) {
            int iu = u_cands[m];
            bool dup = false;
            for (int q = 0; q < m; ++q) if (u_cands[q] == iu) dup = true;
            if (dup) continue;
            if (boundary_x && (iu == 0 || iu == nx)) continue;
            int ic = (iu == nx) ? 0 : iu;
            int imc = (iu == 0) ? nx - 1 : iu - 1;
            int mult = (ic == i ? 1 : 0) + (imc == i ? 1 : 0);
            if (mult == 0) continue;
            size_t cA = (size_t)jc * nx + ic, cB = (size_t)jc * nx + imc;
            double vx = 0.5 * (vxgm_at_d(u, v, msfu, msfv, rdx, rdy, k, jc, ic, ny, nx)
                             + vxgm_at_d(u, v, msfu, msfv, rdx, rdy, k, jc, imc, ny, nx));
            double g_rv4 = cot_ru_t[I3S(k, jc, iu, ny, nxf)] * (0.5 * ((double)f[cA] + (double)f[cB]) + vx);
            grv += 0.25 * (double)mult * g_rv4;
        }
    }

    g_v[vix]  += gv;
    g_rv[vix] += grv;
}

// ============================================================================
// 16. hail.cu :: hail_prepare_bwd, hail_duration_bwd, hail_psd_bwd, hailcast_bwd
// ============================================================================
extern "C" __global__
void hail_prepare_bwd(
    const float* __restrict__ theta, const float* __restrict__ p,
    const float* __restrict__ alt, const float* __restrict__ qv,
    int nx, int ny, int nz,
    const double* __restrict__ cot_t,
    const double* __restrict__ cot_z,
    const double* __restrict__ cot_rho,
    double* __restrict__ g_theta,
    double* __restrict__ g_p,
    double* __restrict__ g_alt,
    double* __restrict__ g_qv,
    double* __restrict__ g_php)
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
        double ct = cot_t[i];
        g_theta[i] += ct * exner;
        g_p[i]     += ct * (double)theta[i] * exner * kappa / pv;

        double cr = cot_rho[i];
        double av = (double)alt[i];
        g_qv[i]  += cr / av;
        g_alt[i] += -cr * (1.0 + (double)qv[i]) / (av * av);

        double cz = cot_z[i] * inv_g;
        g_php[i]     += cz;
        g_php[i + n] += cz;
    }
}

extern "C" __global__
void hail_duration_bwd(
    const float* __restrict__ mask,
    const float* __restrict__ oldmask,
    const float* __restrict__ olddur,
    int nx, int ny, int periodic_x, int periodic_y,
    const double* __restrict__ cot_dur,
    double* __restrict__ g_olddur)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int n = nx * ny;
    if (c >= n) return;
    int x = c % nx, y = c / nx;
    double acc = 0.0;
    // Gather from all 3x3 cells (xx, yy) whose stencil includes (x, y)
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = (x + dx + nx) % nx;
            int yy = (y + dy + ny) % ny;
            if ((!periodic_x && (xx == 0 || xx == nx - 1)) || (!periodic_y && (yy == 0 || yy == ny - 1)))
                continue;
            int jc = yy * nx + xx;
            // Recompute seen and argmax of olddur over 3x3 around (xx, yy) matching hail.cu:3251-3256
            float seen = mask[jc];
            float longest = 0.0f;
            int best_idx = -1;
            for (int sy = -1; sy <= 1; ++sy) {
                for (int sx = -1; sx <= 1; ++sx) {
                    int nx_i = (xx + sx + nx) % nx;
                    int ny_i = (yy + sy + ny) % ny;
                    int idx = ny_i * nx + nx_i;
                    seen = fmaxf(seen, oldmask[idx]);
                    if (olddur[idx] > longest) {
                        longest = olddur[idx];
                        best_idx = idx;
                    }
                }
            }
            if (seen == 1.0f && best_idx == c) {
                acc += cot_dur[jc];
            }
        }
    }
    g_olddur[c] += acc;
}

static __device__ double hail_tail_d(double a, double x) {
    if (x <= 0.0) return 1.0;
    if (a == 1.0) return exp(-x);
    if (a == 2.0) return exp(-x) * (1.0 + x);
    double logterm = a * log(x) - x - lgamma(a);
    if (x < a + 1.0) {
        double term = 1.0 / a, sum = term;
        for (int j = 1; j <= 160; ++j) {
            term *= x / (a + j);
            sum += term;
            if (fabs(term) < fabs(sum) * 1.e-13) break;
        }
        return fmax(0.0, 1.0 - sum * exp(logterm));
    }
    double b = x + 1.0 - a, cc = 1.e300, dd = 1.0 / b, h = dd;
    for (int j = 1; j <= 160; ++j) {
        double an = -j * (j - a);
        b += 2.0;
        dd = an * dd + b; if (fabs(dd) < 1.e-300) dd = 1.e-300;
        cc = b + an / cc; if (fabs(cc) < 1.e-300) cc = 1.e-300;
        dd = 1.0 / dd;
        double delta = dd * cc;
        h *= delta;
        if (fabs(delta - 1.0) < 1.e-13) break;
    }
    return fmax(0.0, h * exp(logterm));
}

static __device__
float hail_psd_size_val_grad(double mass, double number, double density, double alpha,
                             double& d_mass, double& d_number, double& d_density)
{
    d_mass = d_number = d_density = 0.0;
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
            if (hail_tail_d(alpha + 1.0, mid) > target) lo = mid; else hi = mid;
        }
        x = 0.5 * (lo + hi);
        double dQ_dx = -exp(alpha * log(x) - x - lgamma(alpha + 1.0));
        dx_dnum = (-target / number) / dQ_dx;
    }
    double size = x / lambda;
    d_mass    =  (size / 3.0) / mass;
    d_density = -(size / 3.0) / density;
    d_number  = dx_dnum / lambda - (size / 3.0) / number;
    return (float)size;
}

extern "C" __global__
void hail_psd_bwd(
    const float* __restrict__ rho, const float* __restrict__ qg,
    const float* __restrict__ ng, const float* __restrict__ vg,
    const float* __restrict__ qh, const float* __restrict__ nh, const float* __restrict__ vh,
    const float* __restrict__ lowest_pre, const float* __restrict__ column_pre,
    const float* __restrict__ runlowest_pre, const float* __restrict__ runcolumn_pre,
    int nx, int ny, int nz,
    int number_g, int volume_g, int number_h, int volume_h, int thompson,
    float density_g, float density_h, float alpha_g, float alpha_h,
    float intercept, float intercept_h,
    const double* __restrict__ cot_lowest, const double* __restrict__ cot_column,
    const double* __restrict__ cot_runlowest, const double* __restrict__ cot_runcolumn,
    double* __restrict__ g_rho, double* __restrict__ g_qg,
    double* __restrict__ g_ng, double* __restrict__ g_vg,
    double* __restrict__ g_qh, double* __restrict__ g_nh, double* __restrict__ g_vh,
    double* __restrict__ g_lowest, double* __restrict__ g_column,
    double* __restrict__ g_runlowest, double* __restrict__ g_runcolumn)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    int n = nx * ny;
    if (c >= n) return;

    float mx = 0.0f, low = 0.0f;
    int k_max = -1;
    for (int k = 0; k < nz; ++k) {
        int i = k * n + c;
        double m = (double)fmaxf(qg[i], 0.0f) * (double)rho[i];
        double dens = (volume_g && vg[i] > 0.0f) ? ((double)qg[i] / (double)vg[i]) : (double)density_g;
        double num = number_g ? ((double)fmaxf(ng[i], 0.0f) * (double)rho[i]) : 0.0;
        if (!number_g && m > 1.e-6) {
            double n0 = (double)intercept;
            if (thompson) {
                float lg = log10f(fmaxf(1.e-9f, (float)m));
                float exponent = fmaxf(2.f, fminf(6.f, 3.f + 2.f / 7.f * (lg + 8.f)));
                n0 = (double)powf(10.f, exponent);
            }
            double lam = pow(n0 * C_PI() * dens / m, 0.25);
            num = n0 / lam;
        }
        double dm, dn, dd;
        float sz = hail_psd_size_val_grad(m, num, dens, (double)alpha_g, dm, dn, dd);
        if (number_h || intercept_h > 0.0f) {
            double mh = (double)fmaxf(qh[i], 0.0f) * (double)rho[i];
            double dh = (volume_h && vh[i] > 0.0f) ? ((double)qh[i] / (double)vh[i]) : (double)density_h;
            double numh = number_h ? ((double)fmaxf(nh[i], 0.0f) * (double)rho[i]) : 0.0;
            if (!number_h && mh > 1.e-6) {
                double lamh = pow((double)intercept_h * C_PI() * dh / mh, 0.25);
                numh = (double)intercept_h / lamh;
            }
            float szh = hail_psd_size_val_grad(mh, numh, dh, (double)alpha_h, dm, dn, dd);
            sz = fmaxf(sz, szh);
        }
        if (sz > mx) { mx = sz; k_max = k; }
        if (k == 0) low = sz;
    }

    double g_low = 0.0, g_mx = 0.0;
    if (low > lowest_pre[c])       g_low += cot_lowest[c];    else g_lowest[c]    += cot_lowest[c];
    if (mx  > column_pre[c])       g_mx  += cot_column[c];    else g_column[c]    += cot_column[c];
    if (low > runlowest_pre[c])    g_low += cot_runlowest[c]; else g_runlowest[c] += cot_runlowest[c];
    if (mx  > runcolumn_pre[c])    g_mx  += cot_runcolumn[c]; else g_runcolumn[c] += cot_runcolumn[c];

    // Backprop for active levels (k=0 and/or k=k_max)
    int ks[2] = {0, k_max};
    double gs[2] = {g_low, g_mx};
    for (int p = 0; p < 2; ++p) {
        int k = ks[p];
        double g_sz = gs[p];
        if (k < 0 || g_sz == 0.0) continue;
        int i = k * n + c;

        // Recompute graupel branch
        double mg = (double)fmaxf(qg[i], 0.0f) * (double)rho[i];
        double dg = (volume_g && vg[i] > 0.0f) ? ((double)qg[i] / (double)vg[i]) : (double)density_g;
        double numg = number_g ? ((double)fmaxf(ng[i], 0.0f) * (double)rho[i]) : 0.0;
        double dnumg_dm = 0.0, dnumg_dd = 0.0;
        if (!number_g && mg > 1.e-6) {
            double n0 = (double)intercept;
            double dn0_dm = 0.0;
            if (thompson) {
                float lg = log10f(fmaxf(1.e-9f, (float)mg));
                float raw_exp = 3.f + 2.f / 7.f * (lg + 8.f);
                float exponent = fmaxf(2.f, fminf(6.f, raw_exp));
                n0 = (double)powf(10.f, exponent);
                if (raw_exp > 2.f && raw_exp < 6.f && (float)mg > 1.e-9f) {
                    dn0_dm = (2.0 / 7.0) * n0 / mg;
                }
            }
            double lam = pow(n0 * C_PI() * dg / mg, 0.25);
            numg = n0 / lam;
            dnumg_dm = numg * (0.75 * (dn0_dm / n0) + 0.25 / mg);
            dnumg_dd = -0.25 * numg / dg;
        }
        double dmg, dng, ddg;
        float szg = hail_psd_size_val_grad(mg, numg, dg, (double)alpha_g, dmg, dng, ddg);

        bool use_hail = false;
        double mh = 0.0, dh = 0.0, numh = 0.0, dmh = 0.0, dnh = 0.0, ddh = 0.0;
        double dnumh_dm = 0.0, dnumh_dd = 0.0;
        if (number_h || intercept_h > 0.0f) {
            mh = (double)fmaxf(qh[i], 0.0f) * (double)rho[i];
            dh = (volume_h && vh[i] > 0.0f) ? ((double)qh[i] / (double)vh[i]) : (double)density_h;
            numh = number_h ? ((double)fmaxf(nh[i], 0.0f) * (double)rho[i]) : 0.0;
            if (!number_h && mh > 1.e-6) {
                double lamh = pow((double)intercept_h * C_PI() * dh / mh, 0.25);
                numh = (double)intercept_h / lamh;
                dnumh_dm = 0.25 * numh / mh;
                dnumh_dd = -0.25 * numh / dh;
            }
            float szh = hail_psd_size_val_grad(mh, numh, dh, (double)alpha_h, dmh, dnh, ddh);
            if (szh > szg) use_hail = true;
        }

        if (!use_hail) {
            double g_m = g_sz * (dmg + dng * dnumg_dm);
            double g_d = g_sz * (ddg + dng * dnumg_dd);
            if (qg[i] > 0.0f) {
                g_qg[i]  += g_m * (double)rho[i];
                g_rho[i] += g_m * (double)qg[i];
            }
            if (volume_g && vg[i] > 0.0f && g_vg) {
                g_qg[i] += g_d / (double)vg[i];
                g_vg[i] += -g_d * (double)qg[i] / ((double)vg[i] * (double)vg[i]);
            }
            if (number_g && ng[i] > 0.0f && g_ng) {
                double g_num = g_sz * dng;
                g_ng[i]  += g_num * (double)rho[i];
                g_rho[i] += g_num * (double)ng[i];
            }
        } else {
            double g_m = g_sz * (dmh + dnh * dnumh_dm);
            double g_d = g_sz * (ddh + dnh * dnumh_dd);
            if (qh[i] > 0.0f && g_qh) {
                g_qh[i]  += g_m * (double)rho[i];
                g_rho[i] += g_m * (double)qh[i];
            }
            if (volume_h && vh[i] > 0.0f && g_vh && g_qh) {
                g_qh[i] += g_d / (double)vh[i];
                g_vh[i] += -g_d * (double)qh[i] / ((double)vh[i] * (double)vh[i]);
            }
            if (number_h && nh[i] > 0.0f && g_nh) {
                double g_num = g_sz * dnh;
                g_nh[i]  += g_num * (double)rho[i];
                g_rho[i] += g_num * (double)nh[i];
            }
        }
    }
}

extern "C" __global__
void hailcast_columns_wrf39_bwd_pass(
    const float* __restrict__ dur,
    const double* __restrict__ cot_out,
    double* __restrict__ g_out,
    int nx, int ny)
{
    int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= nx * ny) return;
    if (dur[c] <= 900.0f) {
        g_out[c] += cot_out[c];
    }
}
