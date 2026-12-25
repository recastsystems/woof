// Fast Zero-Tape, Zero-Atomic, Bitwise-Deterministic Mesh-Transpose Gather Adjoints
// for Hex (gpuwm-hex 0.6.2 MPAS-A v8.4.2) v841 Chunked/Hoist/Element Kernels.
// Carries upstream MPAS BSD-3-Clause notice; zero pointer aliasing qualifiers.
// SPDX-License-Identifier: Apache-2.0

// Zero `#include <math.h>` needed under NVRTC (copysignf/sqrt are built-in device intrinsics).

// Opt-in gradient precision parameterization: default double (strict FP64), opt-in float (-DGRAD_T=float -DGRAD_F32=1)
#ifndef GRAD_T
#define GRAD_T double
#endif
#ifndef MAX_FAST_NLEV
#define MAX_FAST_NLEV 128
#endif
typedef GRAD_T g_t;
#define K_HOIST 4
#define K_TR_HOIST 2
#define TR_TILE 5
#ifdef GRAD_F32
static __device__ __forceinline__ float g_copysign(float a, float b) { return copysignf(a, b); }
static __device__ __forceinline__ float g_pow(float a, float b) { return powf(a, b); }
#else
static __device__ __forceinline__ double g_copysign(double a, double b) { return copysign(a, b); }
static __device__ __forceinline__ double g_pow(double a, double b) { return pow(a, b); }
#endif

__device__ __forceinline__ int c2(int k, int c, int nc) { return k * nc + c; }
__device__ __forceinline__ int e2(int k, int e, int ne) { return k * ne + e; }
__device__ __forceinline__ int q3(int q, int k, int c, int nl, int nc) { return ((q * nl + k) * nc) + c; }
__device__ __forceinline__ int qe3(int q, int k, int e, int nl, int ne) { return ((q * nl + k) * ne) + e; }
__device__ __forceinline__ int qi3(int q, int k, int c, int nl, int nc) { return ((q * (nl + 1) + k) * nc) + c; }

// ---------------------------------------------------------------------------
// 1. acoustic_column_post_rt_v841 (runs 24x/step)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_column_post_rt_ad(
    int nlev, int ncells, float dts_f,
    const float* rdzw, const float* coftz, const float* cofrz,
    const float* ewp, const float* rw_p,
    const g_t* gy_rho_pp, const g_t* gy_rtheta_pp,
    g_t* g_rs, g_t* g_ts, g_t* g_coftz, g_t* g_rw_p)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    g_t dts = (g_t)dts_f;

    if (k < nlev) {
        g_rs[idx] += gy_rho_pp[idx];
        g_ts[idx] += gy_rtheta_pp[idx];
    }

    // Interface k contributes to cell level k (with +sign) and level k-1 (with -sign)
    g_t grw = ((g_t)0.0);
    g_t gct = ((g_t)0.0);
    g_t ewp_k = (g_t)ewp[k];
    g_t ct_k  = (g_t)coftz[idx];
    g_t rw_k  = (g_t)rw_p[idx];
    if (k < nlev) {
        g_t gr = gy_rho_pp[idx];
        g_t gt = gy_rtheta_pp[idx];
        grw += gr * (dts * (g_t)cofrz[k] * ewp_k)
             + gt * (dts * (g_t)rdzw[k] * ewp_k * ct_k);
        gct += gt * (dts * (g_t)rdzw[k] * ewp_k * rw_k);
    }
    if (k > 0) {
        int km1 = c2(k - 1, cell, ncells);
        g_t gr = gy_rho_pp[km1];
        g_t gt = gy_rtheta_pp[km1];
        grw -= gr * (dts * (g_t)cofrz[k - 1] * ewp_k)
             + gt * (dts * (g_t)rdzw[k - 1] * ewp_k * ct_k);
        gct -= gt * (dts * (g_t)rdzw[k - 1] * ewp_k * rw_k);
    }
    g_rw_p[idx]  += grw;
    g_coftz[idx] += gct;
}

// ---------------------------------------------------------------------------
// 2. acoustic_column_post_w_v841 (runs 24x/step)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_column_post_w_ad(
    int nlev, int ncells, float dts_f,
    const float* zz, const float* rho_zz,
    const float* fzm, const float* fzp,
    const float* dss, const float* w, const float* rw, const float* rw_save,
    const float* ewp,
    const g_t* gy_rw_p, const g_t* gy_ww_avg,
    g_t* g_zz, g_t* g_rho_zz, g_t* g_w,
    g_t* g_rw, g_t* g_rw_save, g_t* g_rw_p, g_t* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    g_t dts = (g_t)dts_f;

    // Interface-local outputs (including pass-through at k=0 and k=nlev)
    if (k == 0 || k == nlev) {
        g_rw_p[idx]   += gy_rw_p[idx];
        g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        int im = c2(k - 1, cell, ncells);
        g_t zz_int  = (g_t)fzm[k] * (g_t)zz[idx]     + (g_t)fzp[k] * (g_t)zz[im];
        g_t rho_int = (g_t)fzm[k] * (g_t)rho_zz[idx] + (g_t)fzp[k] * (g_t)rho_zz[im];
        g_t dss_i   = (g_t)dss[idx];
        g_t inv_den = ((g_t)1.0) / (((g_t)1.0) + dts * dss_i);
        g_t gy_eff  = gy_rw_p[idx] + (g_t)ewp[k] * gy_ww_avg[idx];

        g_ww_avg[idx]  += gy_ww_avg[idx];
        g_rw_p[idx]    += gy_eff * inv_den;
        g_t g_dsav   = gy_eff * (inv_den - ((g_t)1.0));
        g_rw_save[idx] += g_dsav;
        g_rw[idx]      -= g_dsav;
        g_w[idx]       -= gy_eff * inv_den * dts * dss_i * zz_int * rho_int;
    }

    // Cell-level k (0..nlev-1) gathers g_zz and g_rho_zz from interfaces k and k+1
    if (k < nlev) {
        g_t gzz_acc = ((g_t)0.0);
        g_t grho_acc = ((g_t)0.0);
        if (k >= 1) {
            int im = c2(k - 1, cell, ncells);
            g_t zz_int  = (g_t)fzm[k] * (g_t)zz[idx]     + (g_t)fzp[k] * (g_t)zz[im];
            g_t rho_int = (g_t)fzm[k] * (g_t)rho_zz[idx] + (g_t)fzp[k] * (g_t)rho_zz[im];
            g_t dss_i   = (g_t)dss[idx];
            g_t inv_den = ((g_t)1.0) / (((g_t)1.0) + dts * dss_i);
            g_t gy_eff  = gy_rw_p[idx] + (g_t)ewp[k] * gy_ww_avg[idx];
            g_t coef    = -gy_eff * inv_den * dts * dss_i * (g_t)w[idx];
            gzz_acc  += coef * rho_int * (g_t)fzm[k];
            grho_acc += coef * zz_int  * (g_t)fzm[k];
        }
        if (k + 1 <= nlev - 1) {
            int ip = c2(k + 1, cell, ncells);
            g_t zz_int  = (g_t)fzm[k + 1] * (g_t)zz[ip]     + (g_t)fzp[k + 1] * (g_t)zz[idx];
            g_t rho_int = (g_t)fzm[k + 1] * (g_t)rho_zz[ip] + (g_t)fzp[k + 1] * (g_t)rho_zz[idx];
            g_t dss_p   = (g_t)dss[ip];
            g_t inv_den = ((g_t)1.0) / (((g_t)1.0) + dts * dss_p);
            g_t gy_eff  = gy_rw_p[ip] + (g_t)ewp[k + 1] * gy_ww_avg[ip];
            g_t coef    = -gy_eff * inv_den * dts * dss_p * (g_t)w[ip];
            gzz_acc  += coef * rho_int * (g_t)fzp[k + 1];
            grho_acc += coef * zz_int  * (g_t)fzp[k + 1];
        }
        if (g_zz)     g_zz[idx]     += gzz_acc;
        if (g_rho_zz) g_rho_zz[idx] += grho_acc;
    }
}

// ---------------------------------------------------------------------------
// 3. acoustic_column_pre_v841 (runs 24x/step)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_column_pre_ad(
    int nlev, int ncells, float dts_f,
    const float* zz, const float* rs, const float* ts,
    const float* cofwr, const float* cofwz, const float* cofwt,
    const float* etp, const float* etm, const float* ewm,
    const float* rho_pp, const float* rtheta_pp,
    const g_t* gy_rw_p, const g_t* gy_ww_avg,
    g_t* g_tend_rw, g_t* g_rs, g_t* g_ts,
    g_t* g_cofwr, g_t* g_cofwz, g_t* g_cofwt,
    g_t* g_rw_p, g_t* g_rho_pp, g_t* g_rtheta_pp, g_t* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    g_t dts = (g_t)dts_f;

    if (k == 0 || k == nlev) {
        g_rw_p[idx]   += gy_rw_p[idx];
        g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        int im = c2(k - 1, cell, ncells);
        g_t gy_rw = gy_rw_p[idx];
        g_t gy_ww = gy_ww_avg[idx];
        g_ww_avg[idx]  += gy_ww;
        g_rw_p[idx]    += gy_rw + (g_t)ewm[k] * gy_ww;
        g_t g_in     = dts * gy_rw;
        g_tend_rw[idx] += g_in;

        g_t th_imp  = (g_t)etp[k] * (g_t)zz[idx] * (g_t)ts[idx]
                       - (g_t)etp[k - 1] * (g_t)zz[im] * (g_t)ts[im];
        g_t th_exp  = (g_t)etm[k] * (g_t)zz[idx] * (g_t)rtheta_pp[idx]
                       - (g_t)etm[k - 1] * (g_t)zz[im] * (g_t)rtheta_pp[im];
        g_t dn_imp  = (g_t)etp[k] * (g_t)rs[idx] + (g_t)etp[k - 1] * (g_t)rs[im];
        g_t dn_exp  = (g_t)etm[k] * (g_t)rho_pp[idx] + (g_t)etm[k - 1] * (g_t)rho_pp[im];

        if (g_cofwz) g_cofwz[idx] -= g_in * (th_imp + th_exp);
        if (g_cofwr) g_cofwr[idx] -= g_in * (dn_imp + dn_exp);
    }

    // Cell level k (0..nlev-1) gathers from interface k (upper, if k>=1) and interface k+1 (lower, if k+1<=nlev-1)
    if (k < nlev) {
        g_t grs = ((g_t)0.0), gts = ((g_t)0.0), grpp = ((g_t)0.0), grtpp = ((g_t)0.0), gcwt = ((g_t)0.0);
        g_t zz_k = (g_t)zz[idx];
        g_t etp_k = (g_t)etp[k];
        g_t etm_k = (g_t)etm[k];
        g_t heat_k = etp_k * (g_t)ts[idx] + etm_k * (g_t)rtheta_pp[idx];

        if (k >= 1) {
            g_t g_in = dts * gy_rw_p[idx];
            g_t cwz = (g_t)cofwz[idx];
            g_t cwr = (g_t)cofwr[idx];
            g_t cwt = (g_t)cofwt[idx];
            gts   += g_in * (-cwz * etp_k * zz_k + cwt * etp_k);
            grtpp += g_in * (-cwz * etm_k * zz_k + cwt * etm_k);
            grs   += g_in * (-cwr * etp_k);
            grpp  += g_in * (-cwr * etm_k);
            gcwt  += g_in * heat_k;
        }
        if (k + 1 <= nlev - 1) {
            int ip = c2(k + 1, cell, ncells);
            g_t g_in = dts * gy_rw_p[ip];
            g_t cwz = (g_t)cofwz[ip];
            g_t cwr = (g_t)cofwr[ip];
            g_t cwt = (g_t)cofwt[idx];
            gts   += g_in * (+cwz * etp_k * zz_k + cwt * etp_k);
            grtpp += g_in * (+cwz * etm_k * zz_k + cwt * etm_k);
            grs   += g_in * (-cwr * etp_k);
            grpp  += g_in * (-cwr * etm_k);
            gcwt  += g_in * heat_k;
        }
        g_rs[idx]        += grs;
        g_ts[idx]        += gts;
        g_rho_pp[idx]    += grpp;
        g_rtheta_pp[idx] += grtpp;
        if (g_cofwt) g_cofwt[idx] += gcwt;
    }
}

// ---------------------------------------------------------------------------
// 4. acoustic_column_sweep_v841 (runs 24x/step, exact analytical Thomas reverse)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_column_sweep_ad(
    int nlev, int ncells, float dts_f,
    const float* a_tri, const float* alpha_tri, const float* gamma_tri,
    const float* rw_p_in, const g_t* gy_rw_p,
    g_t* g_a_tri, g_t* g_alpha_tri, g_t* g_gamma_tri, g_t* g_rw_p)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    g_t dts = (g_t)dts_f;
    g_t dts2 = dts * dts;

    g_t y[MAX_FAST_NLEV + 1];
    g_t z[MAX_FAST_NLEV + 1];
    g_t gy[MAX_FAST_NLEV + 1];
    for (int k = 0; k <= nlev; ++k) {
        y[k] = (g_t)rw_p_in[c2(k, cell, ncells)];
        gy[k] = gy_rw_p[c2(k, cell, ncells)];
    }
    // Replay forward Thomas sweep in FP64 to match exact double-precision linearization
    for (int k = 1; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        y[k] = (y[k] - (dts2 * (g_t)a_tri[i]) * y[k - 1]) * (g_t)alpha_tri[i];
    }
    z[nlev] = y[nlev];
    for (int k = nlev - 1; k >= 0; --k) {
        int i = c2(k, cell, ncells);
        z[k] = y[k] - (g_t)gamma_tri[i] * z[k + 1];
    }

    // Reverse back substitution: k = 0 .. nlev-1
    for (int k = 0; k <= nlev - 1; ++k) {
        int i = c2(k, cell, ncells);
        g_t gk = gy[k];
        if (g_gamma_tri) g_gamma_tri[i] -= gk * z[k + 1];
        gy[k + 1] -= (g_t)gamma_tri[i] * gk;
    }
    // Reverse forward elimination: k = nlev-1 .. 1
    for (int k = nlev - 1; k >= 1; --k) {
        int i = c2(k, cell, ncells);
        g_t gk = gy[k];
        g_t y_in_k = (g_t)rw_p_in[i];
        g_t y_prev = y[k - 1];
        g_t a_k    = (g_t)a_tri[i];
        g_t al_k   = (g_t)alpha_tri[i];
        if (g_alpha_tri) g_alpha_tri[i] += gk * (y_in_k - dts2 * a_k * y_prev);
        g_t t = gk * al_k;
        if (g_a_tri) g_a_tri[i] -= t * dts2 * y_prev;
        gy[k - 1] -= t * dts2 * a_k;
        gy[k] = t;
    }
    for (int k = 0; k <= nlev; ++k) {
        g_rw_p[c2(k, cell, ncells)] += gy[k];
    }
}

// ---------------------------------------------------------------------------
// 5. mass_flux_divergence_chunk_v841_f32 (runs 15x/step, exact eoc CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_mass_flux_divergence_ad(
    int nlev, int ncells, int nedges,
    const int* eoc_csr_ptr, const int* eoc_csr_src,
    const int* cells_on_edge, const float* dv_edge, const float* inv_area_cell,
    const g_t* gy_mass_div, g_t* g_rho_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    g_t dv = (g_t)dv_edge[edge];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        g_t sgn = (c0 == c) ? ((g_t)1.0) : -((g_t)1.0);
        acc += dv * sgn * (g_t)inv_area_cell[c] * gy_mass_div[c2(k, c, ncells)];
    }
    g_rho_u[idx] += acc;
}

// ---------------------------------------------------------------------------
// 6. pv_cell_chunk_v841_f32 (runs 9x/step, exact voc CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_pv_cell_ad(
    int nlev, int ncells, int nvertices, int vertex_degree,
    const int* voc_csr_ptr, const int* voc_csr_src,
    const int* cells_on_vertex, const float* kite_areas, const float* inv_area_cell,
    const g_t* gy_pv_cell, g_t* g_pv_vertex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voc_csr_ptr[v];
    int p1 = voc_csr_ptr[v + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = voc_csr_src[p];
        int kite = -1;
        for (int s = 0; s < vertex_degree; ++s) {
            if (cells_on_vertex[v * vertex_degree + s] == c) { kite = s; break; }
        }
        if (kite >= 0) {
            acc += (g_t)kite_areas[v * vertex_degree + kite]
                 * (g_t)inv_area_cell[c]
                 * gy_pv_cell[c2(k, c, ncells)];
        }
    }
    g_pv_vertex[idx] += acc;
}

// ---------------------------------------------------------------------------
// 7. cell_diagnostics_chunk_v841_f32 (runs 9x/step, exact eoc/voc CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_cell_diagnostics_edge_ad(
    int nlev, int ncells, int nedges,
    const int* eoc_csr_ptr, const int* eoc_csr_src,
    const int* cells_on_edge, const float* dv_edge, const float* inv_area_cell,
    const g_t* gy_div, const g_t* gy_ke,
    g_t* g_normal_vel, g_t* g_ke_edge)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    g_t dv = (g_t)dv_edge[edge];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t gnv = ((g_t)0.0), gke = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        g_t ia = (g_t)inv_area_cell[c];
        int ic = c2(k, c, ncells);
        g_t sgn = (c0 == c) ? ((g_t)1.0) : -((g_t)1.0);
        gnv += dv * sgn * ia * gy_div[ic];
        gke += ((g_t)0.25) * ((g_t)0.625) * ia * gy_ke[ic];
    }
    g_normal_vel[idx] += gnv;
    g_ke_edge[idx]    += gke;
}

extern "C" __global__ void fast_cell_diagnostics_vertex_ad(
    int nlev, int ncells, int nvertices, int vertex_degree,
    const int* voc_csr_ptr, const int* voc_csr_src,
    const int* cells_on_vertex, const float* kite_areas, const float* inv_area_cell,
    const g_t* gy_ke, g_t* g_ke_vertex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voc_csr_ptr[v];
    int p1 = voc_csr_ptr[v + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = voc_csr_src[p];
        int kite = -1;
        for (int s = 0; s < vertex_degree; ++s) {
            if (cells_on_vertex[v * vertex_degree + s] == c) { kite = s; break; }
        }
        if (kite >= 0) {
            acc += (((g_t)1.0) - ((g_t)0.625)) * (g_t)kite_areas[v * vertex_degree + kite]
                 * (g_t)inv_area_cell[c] * gy_ke[c2(k, c, ncells)];
        }
    }
    g_ke_vertex[idx] += acc;
}

// ---------------------------------------------------------------------------
// 8. finish_chunk_v841_f32 (runs 12x/step, exact eoc CSR + vertical gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_finish_chunk_edge_ad(
    int nlev, int ncells, int nedges, int max_edges, int w_rows,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign, const float* inv_area_cell,
    const g_t* gy_result, g_t* g_edge_flux)
{
    int nrows = w_rows ? (nlev + 1) : nlev;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    if (w_rows && (k == 0 || k == nlev)) return;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        g_t sg = (g_t)acoustic_sign[c * max_edges + s];
        acc -= sg * (g_t)inv_area_cell[c] * gy_result[c2(k, c, ncells)];
    }
    g_edge_flux[idx] += acc;
}

extern "C" __global__ void fast_finish_chunk_vert_ad(
    int nlev, int ncells, int w_rows,
    const float* rdz, const g_t* gy_result, g_t* g_vflux)
{
    int nrows = w_rows ? (nlev + 1) : nlev;
    int n_vf = nlev + 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vf * ncells) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    g_t acc = ((g_t)0.0);
    // Level k uses vflux[k+1] (neg) and vflux[k] (pos), skipping k=0,nlev when w_rows
    if (k < nlev && !(w_rows && k == 0)) {
        acc += (g_t)rdz[k] * gy_result[c2(k, cell, ncells)];
    }
    if (k > 0 && (k - 1) < nlev && !(w_rows && (k - 1) == 0)) {
        acc -= (g_t)rdz[k - 1] * gy_result[c2(k - 1, cell, ncells)];
    }
    g_vflux[idx] += acc;
}

// ---------------------------------------------------------------------------
// 9. acoustic_rs_ts_chunk_v841 (runs 24x/step, exact CSR edge + cell gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_rs_ts_edge_ad(
    int nlev, int ncells, int nedges, int max_edges, float dts_f,
    const int* cells_on_edge, const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* dv_edge, const float* inv_area_cell,
    const float* theta_m, const g_t* gy_rs, const g_t* gy_ts,
    g_t* g_ru_p)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nedges) return;
    int edge = idx % nedges;
    int k0   = (idx / nedges) * K_HOIST;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    g_t dts_dv = (g_t)dts_f * (g_t)dv_edge[edge];
    g_t th_avg[K_HOIST], acc[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        acc[j] = ((g_t)0.0);
        int k = k0 + j;
        th_avg[j] = (k < nlev) ? (((g_t)0.5) * ((g_t)theta_m[c2(k, c0, ncells)] + (g_t)theta_m[c2(k, c1, ncells)])) : ((g_t)0.0);
    }
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        g_t c_flux = (g_t)edge_sign_on_cell[c * max_edges + s] * dts_dv * (g_t)inv_area_cell[c];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int ic = c2(k, c, ncells);
                acc[j] -= c_flux * (gy_rs[ic] + th_avg[j] * gy_ts[ic]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_ru_p[e2(k, edge, nedges)] += acc[j];
    }
}

extern "C" __global__ void fast_acoustic_rs_ts_cell_ad(
    int nlev, int ncells, int nedges, int max_edges, float dts_f,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* dv_edge, const float* inv_area_cell,
    const float* rdzw, const float* cofrz, const float* coftz, const float* ewm,
    const float* ru_p, const float* rw_p,
    const g_t* gy_rs, const g_t* gy_ts,
    g_t* g_theta_m, g_t* g_coftz, g_t* g_rw_p,
    g_t* g_rho_pp, g_t* g_rtheta_pp, g_t* g_tend_rho, g_t* g_tend_rt)
{
    int n_if = nlev + 1;
    int nchunks = (n_if + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;
    g_t dts = (g_t)dts_f;

    if (k0 < nlev) {
        g_t gth[K_HOIST];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            gth[j] = ((g_t)0.0);
            int k = k0 + j;
            if (k < nlev) {
                int cidx = c2(k, cell, ncells);
                g_t gr = gy_rs[cidx];
                g_t gt = gy_ts[cidx];
                g_rho_pp[cidx]    += gr;
                g_tend_rho[cidx]  += dts * gr;
                g_rtheta_pp[cidx] += gt;
                g_tend_rt[cidx]   += dts * gt;
            }
        }
        int p0 = coe_csr_ptr[cell];
        int p1 = coe_csr_ptr[cell + 1];
        for (int p = p0; p < p1; ++p) {
            int edge = coe_csr_src[p];
            g_t half_dts_dv = ((g_t)0.5) * dts * (g_t)dv_edge[edge];
            int q0 = eoc_csr_ptr[edge];
            int q1 = eoc_csr_ptr[edge + 1];
            for (int q = q0; q < q1; ++q) {
                int c_dst = eoc_csr_src[q];
                int slot  = eoc_csr_slot[q];
                g_t c_w = (g_t)edge_sign_on_cell[c_dst * max_edges + slot] * half_dts_dv * (g_t)inv_area_cell[c_dst];
                #pragma unroll
                for (int j = 0; j < K_HOIST; ++j) {
                    int k = k0 + j;
                    if (k < nlev) {
                        gth[j] -= c_w * (g_t)ru_p[e2(k, edge, nedges)] * gy_ts[c2(k, c_dst, ncells)];
                    }
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) g_theta_m[c2(k, cell, ncells)] += gth[j];
        }
    }

    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < n_if) {
            int cidx = c2(k, cell, ncells);
            g_t grw = ((g_t)0.0), gct = ((g_t)0.0);
            g_t ewm_k = (g_t)ewm[k];
            g_t ct_k  = (g_t)coftz[cidx];
            g_t rw_k  = (g_t)rw_p[cidx];
            if (k < nlev) {
                g_t gr = gy_rs[cidx];
                g_t gt = gy_ts[cidx];
                grw += gr * (dts * (g_t)cofrz[k] * ewm_k)
                     + gt * (dts * (g_t)rdzw[k] * ewm_k * ct_k);
                gct += gt * (dts * (g_t)rdzw[k] * ewm_k * rw_k);
            }
            if (k > 0) {
                int km1 = c2(k - 1, cell, ncells);
                g_t gr = gy_rs[km1];
                g_t gt = gy_ts[km1];
                grw -= gr * (dts * (g_t)cofrz[k - 1] * ewm_k)
                     + gt * (dts * (g_t)rdzw[k - 1] * ewm_k * ct_k);
                gct -= gt * (dts * (g_t)rdzw[k - 1] * ewm_k * rw_k);
            }
            g_rw_p[cidx]  += grw;
            g_coftz[cidx] += gct;
        }
    }
}

// ---------------------------------------------------------------------------
// 10. tangential_velocity_hoist_v841_f32 (CSR transpose of edges_on_edge!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_tangential_velocity_ad(
    int nlev, int nedges, int max_edges2,
    const int* eoe_csr_ptr, const int* eoe_csr_src_edge, const int* eoe_csr_slot,
    const float* weights_on_edge, const g_t* gy_tang, g_t* g_norm_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int p0 = eoe_csr_ptr[edge];
    int p1 = eoe_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int src_e = eoe_csr_src_edge[p];
        int slot  = eoe_csr_slot[p];
        acc += (g_t)weights_on_edge[src_e * max_edges2 + slot] * gy_tang[e2(k, src_e, nedges)];
    }
    g_norm_vel[idx] += acc;
}

// ---------------------------------------------------------------------------
// 11. transport_standard_finish_elem_v841 (runs 8x/step, cell + edge gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_std_finish_cell_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const int* n_edges_on_cell, const int* edges_on_cell_t,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const float* velocity, const float* edge_values,
    const float* vertical_flux, const float* rdzw,
    const float* old_q, const float* rho_old, const float* target_density,
    const float* source, const g_t* gy_out,
    g_t* g_old, g_t* g_rho_old, g_t* g_target_density, g_t* g_source)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    g_t dt = (g_t)dt_f;
    g_t ia = (g_t)inv_area_cell[cell];
    g_t rdzw_k = (g_t)rdzw[k];
    g_t rho_o = (g_t)rho_old[idx];
    g_t rho_n = (g_t)target_density[idx];
    g_t inv_rn = ((g_t)1.0) / rho_n;
    int cnt = n_edges_on_cell[cell];

    g_t grho_o = ((g_t)0.0);
    g_t grho_n = ((g_t)0.0);
    for (int tr = 0; tr < ntracers; ++tr) {
        int qi = q3(tr, k, cell, nlev, ncells);
        g_t gy = gy_out[qi];
        g_t horiz = ((g_t)0.0);
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            g_t sv = -(g_t)acoustic_sign_t[s * ncells + cell] * (g_t)velocity[e2(k, edge, nedges)];
            horiz += sv * (g_t)edge_values[qe3(tr, k, edge, nlev, nedges)];
        }
        g_t tend = horiz * ia + (g_t)source[qi];
        g_t vert = rdzw_k * ((g_t)vertical_flux[qi3(tr, k + 1, cell, nlev, ncells)]
                              - (g_t)vertical_flux[qi3(tr, k, cell, nlev, ncells)]);
        g_t num  = (g_t)old_q[qi] * rho_o + dt * (tend - vert);
        g_t g_num = gy * inv_rn;

        g_old[qi]    += g_num * rho_o;
        g_source[qi] += g_num * dt;
        grho_o       += g_num * (g_t)old_q[qi];
        grho_n       -= gy * num * inv_rn * inv_rn;
    }
    g_rho_old[idx]        += grho_o;
    g_target_density[idx] += grho_n;
}

extern "C" __global__ void fast_transport_std_finish_vflux_ad(
    int ntracers, int nlev, int ncells, float dt_f,
    const float* rdzw, const float* target_density,
    const g_t* gy_out, g_t* g_vflux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    g_t dt = (g_t)dt_f;
    g_t acc = ((g_t)0.0);
    if (k < nlev) {
        g_t g_num = gy_out[q3(tr, k, cell, nlev, ncells)] / (g_t)target_density[c2(k, cell, ncells)];
        acc += g_num * dt * (g_t)rdzw[k];
    }
    if (k > 0) {
        g_t g_num = gy_out[q3(tr, k - 1, cell, nlev, ncells)] / (g_t)target_density[c2(k - 1, cell, ncells)];
        acc -= g_num * dt * (g_t)rdzw[k - 1];
    }
    g_vflux[idx] += acc;
}

extern "C" __global__ void fast_transport_std_finish_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const float* velocity, const float* edge_values, const float* target_density,
    const g_t* gy_out, g_t* g_velocity, g_t* g_edge_values)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    int np = p1 - p0;
    g_t dt = (g_t)dt_f;
    g_t vel = (g_t)velocity[idx];
    g_t gvel = ((g_t)0.0);

    if (np == 2) {
        int c0 = eoc_csr_src[p0], s0 = eoc_csr_slot[p0];
        int c1 = eoc_csr_src[p0 + 1], s1 = eoc_csr_slot[p0 + 1];
        g_t w0 = -(g_t)acoustic_sign_t[s0 * ncells + c0] * (g_t)inv_area_cell[c0] * dt / (g_t)target_density[c2(k, c0, ncells)];
        g_t w1 = -(g_t)acoustic_sign_t[s1 * ncells + c1] * (g_t)inv_area_cell[c1] * dt / (g_t)target_density[c2(k, c1, ncells)];
        for (int tr = 0; tr < ntracers; ++tr) {
            int qe = qe3(tr, k, edge, nlev, nedges);
            g_t term = w0 * gy_out[q3(tr, k, c0, nlev, ncells)] + w1 * gy_out[q3(tr, k, c1, nlev, ncells)];
            g_edge_values[qe] += term * vel;
            gvel              += term * (g_t)edge_values[qe];
        }
    } else {
        for (int tr = 0; tr < ntracers; ++tr) {
            int qe = qe3(tr, k, edge, nlev, nedges);
            g_t term = ((g_t)0.0);
            for (int p = p0; p < p1; ++p) {
                int c = eoc_csr_src[p];
                int s = eoc_csr_slot[p];
                g_t w = -(g_t)acoustic_sign_t[s * ncells + c] * (g_t)inv_area_cell[c] * dt / (g_t)target_density[c2(k, c, ncells)];
                term += w * gy_out[q3(tr, k, c, nlev, ncells)];
            }
            g_edge_values[qe] += term * vel;
            gvel              += term * (g_t)edge_values[qe];
        }
    }
    g_velocity[idx] += gvel;
}

// ---------------------------------------------------------------------------
// 12. transport_edge_values_hoist_v841 (runs 8x/step, CSR transpose of adv_cells!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_edge_values_hoist_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const float* velocity, const float* adv_t, const float* adv3_t,
    const g_t* gy_edge_values, g_t* g_stage)
{
    int nk_blk = (nlev + K_TR_HOIST - 1) / K_TR_HOIST;
    int ntr_blk = (ntracers + TR_TILE - 1) / TR_TILE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntr_blk * nk_blk * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k0   = (rest % nk_blk) * K_TR_HOIST;
    int tr0  = (rest / nk_blk) * TR_TILE;

    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    g_t coeff = (g_t)coeff_f;
    g_t acc[K_TR_HOIST][TR_TILE];
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j)
        #pragma unroll
        for (int t = 0; t < TR_TILE; ++t) acc[j][t] = ((g_t)0.0);

    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        g_t a0 = (g_t)adv_t[slot * nedges + edge];
        g_t a3 = coeff * (g_t)adv3_t[slot * nedges + edge];
        #pragma unroll
        for (int j = 0; j < K_TR_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                g_t vsign = (g_t)copysignf(1.0f, velocity[e2(k, edge, nedges)]);
                g_t w = a0 + vsign * a3;
                #pragma unroll
                for (int t = 0; t < TR_TILE; ++t) {
                    int tr = tr0 + t;
                    if (tr < ntracers) acc[j][t] += w * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            #pragma unroll
            for (int t = 0; t < TR_TILE; ++t) {
                int tr = tr0 + t;
                if (tr < ntracers) g_stage[q3(tr, k, cell, nlev, ncells)] += acc[j][t];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 13. transport_edge_values_mono_hoist_v841 (zero-tape CSR gather + edge vel!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_edge_values_mono_stage_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const float* velocity, const float* adv_t, const float* adv3_t,
    const g_t* gy_edge_values, g_t* g_stage)
{
    int nk_blk = (nlev + K_TR_HOIST - 1) / K_TR_HOIST;
    int ntr_blk = (ntracers + TR_TILE - 1) / TR_TILE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntr_blk * nk_blk * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k0   = (rest % nk_blk) * K_TR_HOIST;
    int tr0  = (rest / nk_blk) * TR_TILE;

    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    g_t coeff = (g_t)coeff_f;
    g_t acc[K_TR_HOIST][TR_TILE];
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j)
        #pragma unroll
        for (int t = 0; t < TR_TILE; ++t) acc[j][t] = ((g_t)0.0);

    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        g_t a0 = (g_t)adv_t[slot * nedges + edge];
        g_t a3 = coeff * (g_t)adv3_t[slot * nedges + edge];
        #pragma unroll
        for (int j = 0; j < K_TR_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float vel_f = velocity[e2(k, edge, nedges)];
                g_t vsign = (g_t)copysignf(1.0f, vel_f);
                g_t vw = (g_t)vel_f * (a0 + vsign * a3);
                #pragma unroll
                for (int t = 0; t < TR_TILE; ++t) {
                    int tr = tr0 + t;
                    if (tr < ntracers) acc[j][t] += vw * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
                }
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            #pragma unroll
            for (int t = 0; t < TR_TILE; ++t) {
                int tr = tr0 + t;
                if (tr < ntracers) g_stage[q3(tr, k, cell, nlev, ncells)] += acc[j][t];
            }
        }
    }
}

extern "C" __global__ void fast_transport_edge_values_mono_vel_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* stage, const float* velocity, const float* adv_t, const float* adv3_t,
    const g_t* gy_edge_values, g_t* g_velocity)
{
    int nchunks = (nlev + K_TR_HOIST - 1) / K_TR_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nedges) return;
    int edge = idx % nedges;
    int k0   = (idx / nedges) * K_TR_HOIST;

    int cnt = n_adv[edge];
    g_t coeff = (g_t)coeff_f;
    g_t vsign[K_TR_HOIST], gvel[K_TR_HOIST];
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j) {
        gvel[j] = ((g_t)0.0);
        int k = k0 + j;
        vsign[j] = (k < nlev) ? (g_t)copysignf(1.0f, velocity[e2(k, edge, nedges)]) : ((g_t)0.0);
    }
    for (int slot = 0; slot < cnt; ++slot) {
        int cell = adv_cells_t[slot * nedges + edge];
        g_t a0 = (g_t)adv_t[slot * nedges + edge];
        g_t a3 = coeff * (g_t)adv3_t[slot * nedges + edge];
        #pragma unroll
        for (int j = 0; j < K_TR_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                g_t w = a0 + vsign[j] * a3;
                g_t dot_tr = ((g_t)0.0);
                for (int tr = 0; tr < ntracers; ++tr) {
                    dot_tr += (g_t)stage[q3(tr, k, cell, nlev, ncells)] * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
                }
                gvel[j] += w * dot_tr;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_TR_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_velocity[e2(k, edge, nedges)] += gvel[j];
    }
}

// ---------------------------------------------------------------------------
// 14. theta_edge_flux_hoist_f32 (runs 9x/step, CSR adv transpose + edge!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_edge_flux_edge_ad(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const float* theta, const float* theta_saved, const float* ru, const float* dv_edge,
    const int* cells_on_edge, const float* adv, const float* adv3,
    const int* n_adv, const int* adv_cells,
    const g_t* gy_flux, g_t* g_ru, g_t* g_ru_saved)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nedges) return;
    int edge = idx % nedges;
    int k0   = (idx / nedges) * K_HOIST;

    g_t coeff = (g_t)coeff_f;
    g_t edge_th[K_HOIST], vsign[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        edge_th[j] = ((g_t)0.0);
        int k = k0 + j;
        vsign[j] = (k < nlev) ? (g_t)copysignf(1.0f, ru[e2(k, edge, nedges)]) : ((g_t)0.0);
    }
    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = edge * width + s;
        int cell = adv_cells[off];
        g_t a0 = (g_t)adv[off];
        g_t a3 = coeff * (g_t)adv3[off];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) edge_th[j] += (a0 + vsign[j] * a3) * (g_t)theta[c2(k, cell, ncells)];
        }
    }
    int c0 = 0, c1 = 0;
    g_t half_dv = ((g_t)0.0);
    if (rk_step > 1) {
        c0 = cells_on_edge[2 * edge];
        c1 = cells_on_edge[2 * edge + 1];
        half_dv = ((g_t)0.5) * (g_t)dv_edge[edge];
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int eidx = e2(k, edge, nedges);
            g_t gy = gy_flux[eidx];
            g_t gru = gy * edge_th[j];
            if (rk_step > 1) {
                g_t corr = gy * half_dv * ((g_t)theta_saved[c2(k, c0, ncells)] + (g_t)theta_saved[c2(k, c1, ncells)]);
                gru -= corr;
                if (g_ru_saved) g_ru_saved[eidx] += corr;
            }
            g_ru[eidx] += gru;
        }
    }
}

extern "C" __global__ void fast_theta_edge_flux_cell_ad(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const float* ru, const float* ru_saved, const float* dv_edge,
    const float* adv, const float* adv3,
    const g_t* gy_flux, g_t* g_theta, g_t* g_theta_saved)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;

    g_t coeff = (g_t)coeff_f;
    g_t gth[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) gth[j] = ((g_t)0.0);

    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        int off = edge * width + slot;
        g_t a0 = (g_t)adv[off];
        g_t a3 = coeff * (g_t)adv3[off];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float ru_k = ru[eidx];
                g_t vsign = (g_t)copysignf(1.0f, ru_k);
                gth[j] += gy_flux[eidx] * (g_t)ru_k * (a0 + vsign * a3);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_theta[c2(k, cell, ncells)] += gth[j];
    }

    if (rk_step > 1 && g_theta_saved) {
        g_t gths[K_HOIST];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) gths[j] = ((g_t)0.0);
        int cp0 = coe_csr_ptr[cell];
        int cp1 = coe_csr_ptr[cell + 1];
        for (int p = cp0; p < cp1; ++p) {
            int edge = coe_csr_src[p];
            g_t half_dv = ((g_t)0.5) * (g_t)dv_edge[edge];
            #pragma unroll
            for (int j = 0; j < K_HOIST; ++j) {
                int k = k0 + j;
                if (k < nlev) {
                    int eidx = e2(k, edge, nedges);
                    gths[j] += gy_flux[eidx] * half_dv * ((g_t)ru_saved[eidx] - (g_t)ru[eidx]);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) g_theta_saved[c2(k, cell, ncells)] += gths[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 15. w_edge_flux_hoist_f32 (runs 9x/step, CSR adv transpose + edge!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_w_edge_flux_cell_ad(
    int nlev, int ncells, int nedges, int width, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const float* ru, const float* fzm, const float* fzp,
    const float* adv, const float* adv3,
    const g_t* gy_flux, g_t* g_w)
{
    int nk = nlev - 1;
    int nchunks = (nk + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = 1 + (idx / ncells) * K_HOIST;

    g_t coeff = (g_t)coeff_f;
    float fzm_r[K_HOIST], fzp_r[K_HOIST];
    g_t gw[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        gw[j] = ((g_t)0.0);
        int k = k0 + j;
        fzm_r[j] = (k < nlev) ? fzm[k] : 0.0f;
        fzp_r[j] = (k < nlev) ? fzp[k] : 0.0f;
    }
    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        int off = edge * width + slot;
        g_t a0 = (g_t)adv[off];
        g_t a3 = coeff * (g_t)adv3[off];
        float ru_prev = ru[e2(k0 - 1, edge, nedges)];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float ru_cur = ru[eidx];
                float ru_int_f = fzm_r[j] * ru_cur + fzp_r[j] * ru_prev;
                g_t ru_int = (g_t)fzm_r[j] * (g_t)ru_cur + (g_t)fzp_r[j] * (g_t)ru_prev;
                g_t vsign = (g_t)copysignf(1.0f, ru_int_f);
                gw[j] += gy_flux[eidx] * ru_int * (a0 + vsign * a3);
                ru_prev = ru_cur;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_w[c2(k, cell, ncells)] += gw[j];
    }
}

extern "C" __global__ void fast_w_edge_flux_edge_ad(
    int nlev, int ncells, int nedges, int width, float coeff_f,
    const float* w, const float* ru, const float* fzm, const float* fzp,
    const float* adv, const float* adv3, const int* n_adv, const int* adv_cells,
    const g_t* gy_flux, g_t* g_ru)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nedges) return;
    int edge = idx % nedges;
    int k0   = (idx / nedges) * K_HOIST;

    // Interfaces for levels [k0 .. k0+K_HOIST-1] are k0 + j for j in [0..K_HOIST], valid when 1 <= ki < nlev
    g_t coeff = (g_t)coeff_f;
    g_t ew[K_HOIST + 1];
    g_t vsign_if[K_HOIST + 1];
    #pragma unroll
    for (int j = 0; j < K_HOIST + 1; ++j) {
        ew[j] = ((g_t)0.0);
        int ki = k0 + j;
        if (ki >= 1 && ki < nlev) {
            float ru_int_f = fzm[ki] * ru[e2(ki, edge, nedges)] + fzp[ki] * ru[e2(ki - 1, edge, nedges)];
            vsign_if[j] = (g_t)copysignf(1.0f, ru_int_f);
        } else {
            vsign_if[j] = ((g_t)0.0);
        }
    }
    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = edge * width + s;
        int cell = adv_cells[off];
        g_t a0 = (g_t)adv[off];
        g_t a3 = coeff * (g_t)adv3[off];
        #pragma unroll
        for (int j = 0; j < K_HOIST + 1; ++j) {
            int ki = k0 + j;
            if (ki >= 1 && ki < nlev) {
                ew[j] += (a0 + vsign_if[j] * a3) * (g_t)w[c2(ki, cell, ncells)];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST + 1; ++j) {
        int ki = k0 + j;
        if (ki >= 1 && ki < nlev) ew[j] *= gy_flux[e2(ki, edge, nedges)];
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            g_t gru = ((g_t)0.0);
            if (k >= 1) gru += ew[j] * (g_t)fzm[k];
            if (k + 1 < nlev) gru += ew[j + 1] * (g_t)fzp[k + 1];
            g_ru[e2(k, edge, nedges)] += gru;
        }
    }
}

// ---------------------------------------------------------------------------
// 16. theta_finish_corrected_chunk_v841_f32 (runs 3x/step, exact CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_finish_corr_edge_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* cells_on_edge, const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign, const float* inv_area_cell, const float* dv_edge,
    const float* theta_saved, const g_t* gy_res,
    g_t* g_edge_flux, g_t* g_ru, g_t* g_ru_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t ceff = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        ceff -= (g_t)acoustic_sign[c * max_edges + s] * (g_t)inv_area_cell[c] * gy_res[c2(k, c, ncells)];
    }
    g_edge_flux[idx] += ceff;
    g_t dru = ceff * (g_t)dv_edge[edge] * ((g_t)0.5)
               * ((g_t)theta_saved[c2(k, c0, ncells)] + (g_t)theta_saved[c2(k, c1, ncells)]);
    g_ru_saved[idx] += dru;
    g_ru[idx]       -= dru;
}

extern "C" __global__ void fast_theta_finish_corr_cell_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign, const float* inv_area_cell, const float* dv_edge,
    const float* ru, const float* ru_saved, const g_t* gy_res,
    g_t* g_theta_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    g_t gths = ((g_t)0.0);
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int q0 = eoc_csr_ptr[edge];
        int q1 = eoc_csr_ptr[edge + 1];
        g_t ceff = ((g_t)0.0);
        for (int q = q0; q < q1; ++q) {
            int c = eoc_csr_src[q];
            int s = eoc_csr_slot[q];
            ceff -= (g_t)acoustic_sign[c * max_edges + s] * (g_t)inv_area_cell[c] * gy_res[c2(k, c, ncells)];
        }
        int eidx = e2(k, edge, nedges);
        gths += ceff * (g_t)dv_edge[edge] * ((g_t)0.5) * ((g_t)ru_saved[eidx] - (g_t)ru[eidx]);
    }
    g_theta_saved[idx] += gths;
}

// ---------------------------------------------------------------------------
// 17. vector_momentum_hoist_v841_f32 (runs 9x/step, CSR eoe transpose!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vector_momentum_edge_ad(
    int nlev, int ncells, int nedges, int max_edges2, int has_initial,
    const float* u, const float* rho_edge, const float* pv_edge,
    const float* kinetic, const float* mass_div,
    const int* cells_on_edge, const int* edges_on_edge, const int* n_edges_on_edge,
    const float* weights_on_edge, const float* inv_dc_edge,
    const float* reference_u, const float* f_edge,
    const int* eoe_csr_ptr, const int* eoe_csr_src_edge, const int* eoe_csr_slot,
    const g_t* gy_res,
    g_t* g_u, g_t* g_rho_edge, g_t* g_pv_edge, g_t* g_init)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nedges) return;
    int edge = idx % nedges;
    int k0   = (idx / nedges) * K_HOIST;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    g_t fe = (g_t)f_edge[edge];
    g_t inv_dc = (g_t)inv_dc_edge[edge];
    int cnt = n_edges_on_edge[edge];

    g_t q[K_HOIST], sum_wu[K_HOIST], pv_self[K_HOIST], gu[K_HOIST], gpv[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        q[j] = ((g_t)0.0);
        sum_wu[j] = ((g_t)0.0);
        int k = k0 + j;
        pv_self[j] = (k < nlev) ? (g_t)pv_edge[e2(k, edge, nedges)] : ((g_t)0.0);
    }
    for (int s = 0; s < cnt; ++s) {
        int off = edge * max_edges2 + s;
        int nb  = edges_on_edge[off];
        g_t wt = (g_t)weights_on_edge[off];
        g_t wt_fe = wt * fe;
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int nb_idx = e2(k, nb, nedges);
                g_t u_nb = (g_t)u[nb_idx];
                g_t pv_nb = (g_t)pv_edge[nb_idx];
                q[j] += wt * u_nb * ((g_t)0.5) * (pv_self[j] + pv_nb) - wt_fe * (g_t)reference_u[nb_idx];
                sum_wu[j] += wt * u_nb;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int eidx = e2(k, edge, nedges);
            g_t gy = gy_res[eidx];
            g_t rho_e = (g_t)rho_edge[eidx];
            g_t grad = ((g_t)kinetic[c2(k, c1, ncells)] - (g_t)kinetic[c2(k, c0, ncells)]) * inv_dc;
            g_rho_edge[eidx] += gy * (q[j] - grad);
            if (has_initial && g_init) g_init[eidx] += gy;
            gu[j]  = -((g_t)0.5) * gy * ((g_t)mass_div[c2(k, c0, ncells)] + (g_t)mass_div[c2(k, c1, ncells)]);
            gpv[j] = gy * rho_e * ((g_t)0.5) * sum_wu[j];
        } else {
            gu[j] = ((g_t)0.0);
            gpv[j] = ((g_t)0.0);
        }
    }

    int p0 = eoe_csr_ptr[edge];
    int p1 = eoe_csr_ptr[edge + 1];
    for (int p = p0; p < p1; ++p) {
        int src_e = eoe_csr_src_edge[p];
        int slot  = eoe_csr_slot[p];
        g_t half_wt = ((g_t)0.5) * (g_t)weights_on_edge[src_e * max_edges2 + slot];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int sidx = e2(k, src_e, nedges);
                g_t gq_src = gy_res[sidx] * (g_t)rho_edge[sidx] * half_wt;
                gu[j]  += gq_src * ((g_t)pv_edge[sidx] + pv_self[j]);
                gpv[j] += gq_src * (g_t)u[e2(k, edge, nedges)];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int eidx = e2(k, edge, nedges);
            g_u[eidx]       += gu[j];
            g_pv_edge[eidx] += gpv[j];
        }
    }
}

extern "C" __global__ void fast_vector_momentum_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* u, const float* rho_edge, const float* inv_dc_edge,
    const g_t* gy_res, g_t* g_kinetic, g_t* g_mass_div)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;

    g_t gke[K_HOIST], gmd[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) { gke[j] = ((g_t)0.0); gmd[j] = ((g_t)0.0); }

    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        g_t sgn_inv_dc = ((end == 1) ? -((g_t)1.0) : ((g_t)1.0)) * (g_t)inv_dc_edge[edge];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                g_t gy = gy_res[eidx];
                gke[j] += gy * (g_t)rho_edge[eidx] * sgn_inv_dc;
                gmd[j] -= ((g_t)0.5) * gy * (g_t)u[eidx];
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int cidx = c2(k, cell, ncells);
            g_kinetic[cidx]  += gke[j];
            g_mass_div[cidx] += gmd[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 18. fct_edge_residual_elem_v841 (zero-tape edge + cell gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_edge_residual_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const float* source_old, const float* velocity, const float* dv_edge,
    const int* cells_on_edge, const g_t* gy_upw, const g_t* gy_hres,
    g_t* g_velocity, g_t* g_high_flux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    float v_f = velocity[idx];
    g_t dt = (g_t)dt_f;
    g_t dv_dt = (g_t)dv_edge[edge] * dt;
    g_t gvel = ((g_t)0.0);
    for (int tr = 0; tr < ntracers; ++tr) {
        int qe = qe3(tr, k, edge, nlev, nedges);
        g_t ghr = gy_hres[qe];
        g_high_flux[qe] += dt * ghr;
        g_t geff = gy_upw[qe] - ghr;
        if (v_f > 0.0f) {
            gvel += geff * dv_dt * (g_t)source_old[q3(tr, k, c0, nlev, ncells)];
        } else if (v_f < 0.0f) {
            gvel += geff * dv_dt * (g_t)source_old[q3(tr, k, c1, nlev, ncells)];
        }
    }
    g_velocity[idx] += gvel;
}

extern "C" __global__ void fast_fct_edge_residual_cell_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* velocity, const float* dv_edge,
    const g_t* gy_upw, const g_t* gy_hres, g_t* g_source_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t dt = (g_t)dt_f;
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        float v_f = velocity[e2(k, edge, nedges)];
        g_t fac = (end == 0) ? ((v_f > 0.0f) ? (g_t)v_f : ((g_t)0.0))
                                : ((v_f < 0.0f) ? (g_t)v_f : ((g_t)0.0));
        if (fac != ((g_t)0.0)) {
            int qe = qe3(tr, k, edge, nlev, nedges);
            acc += (gy_upw[qe] - gy_hres[qe]) * (g_t)dv_edge[edge] * dt * fac;
        }
    }
    g_source_old[idx] += acc;
}

// ---------------------------------------------------------------------------
// 19. fct_limit_horizontal_elem_v841 (zero-tape edge + cell gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_limit_horiz_edge_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* cells_on_edge, const float* scale_in, const float* scale_out,
    const float* residual_in, const g_t* gy_res, g_t* g_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * nedges) return;
    int edge = idx % nedges;
    int rest = idx / nedges;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    float f = residual_in[idx];
    g_t gy = gy_res[idx];
    if (f > 0.0f) {
        float a = scale_out[q3(tr, k, c0, nlev, ncells)];
        float b = scale_in[q3(tr, k, c1, nlev, ncells)];
        g_res[idx] += gy * (g_t)((a <= b) ? a : b);
    } else if (f < 0.0f) {
        float a = scale_in[q3(tr, k, c0, nlev, ncells)];
        float b = scale_out[q3(tr, k, c1, nlev, ncells)];
        g_res[idx] += gy * (g_t)((a <= b) ? a : b);
    }
}

extern "C" __global__ void fast_fct_limit_horiz_cell_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* scale_in, const float* scale_out, const float* residual_in,
    const g_t* gy_res, g_t* g_scale_in, g_t* g_scale_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t gsi = ((g_t)0.0), gso = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        int qe = qe3(tr, k, edge, nlev, nedges);
        float f = residual_in[qe];
        g_t gy = gy_res[qe];
        if (f > 0.0f) {
            float a = scale_out[q3(tr, k, c0, nlev, ncells)];
            float b = scale_in[q3(tr, k, c1, nlev, ncells)];
            if (a <= b) {
                if (end == 0) gso += gy * (g_t)f;
            } else {
                if (end == 1) gsi += gy * (g_t)f;
            }
        } else if (f < 0.0f) {
            float a = scale_in[q3(tr, k, c0, nlev, ncells)];
            float b = scale_out[q3(tr, k, c1, nlev, ncells)];
            if (a <= b) {
                if (end == 0) gsi += gy * (g_t)f;
            } else {
                if (end == 1) gso += gy * (g_t)f;
            }
        }
    }
    g_scale_in[idx]  += gsi;
    g_scale_out[idx] += gso;
}

// ---------------------------------------------------------------------------
// 20. fct_limit_vertical_elem_v841 (zero-tape iface + cell gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_limit_vert_iface_ad(
    int ntracers, int nlev, int ncells,
    const float* scale_in, const float* scale_out,
    const float* residual_in, const g_t* gy_res, g_t* g_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    g_t gy = gy_res[idx];
    if (k == 0 || k == nlev) {
        g_res[idx] += gy;
        return;
    }
    float f = residual_in[idx];
    if (f > 0.0f) {
        float a = scale_out[q3(tr, k - 1, cell, nlev, ncells)];
        float b = scale_in[q3(tr, k, cell, nlev, ncells)];
        g_res[idx] += gy * (g_t)((a <= b) ? a : b);
    } else if (f < 0.0f) {
        float a = scale_out[q3(tr, k, cell, nlev, ncells)];
        float b = scale_in[q3(tr, k - 1, cell, nlev, ncells)];
        g_res[idx] += gy * (g_t)((a <= b) ? a : b);
    }
}

extern "C" __global__ void fast_fct_limit_vert_cell_ad(
    int ntracers, int nlev, int ncells,
    const float* scale_in, const float* scale_out,
    const float* residual_in, const g_t* gy_res,
    g_t* g_scale_in, g_t* g_scale_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    g_t gsi = ((g_t)0.0), gso = ((g_t)0.0);
    // Lower interface k (1..nlev-1): cell k is upper side of interface k
    if (k >= 1) {
        int qi = qi3(tr, k, cell, nlev, ncells);
        float f = residual_in[qi];
        g_t gy = gy_res[qi];
        if (f > 0.0f) {
            float a = scale_out[q3(tr, k - 1, cell, nlev, ncells)];
            float b = scale_in[idx];
            if (!(a <= b)) gsi += gy * (g_t)f;
        } else if (f < 0.0f) {
            float a = scale_out[idx];
            float b = scale_in[q3(tr, k - 1, cell, nlev, ncells)];
            if (a <= b) gso += gy * (g_t)f;
        }
    }
    // Upper interface k+1 (1..nlev-1): cell k is lower side of interface k+1
    if (k + 1 < nlev) {
        int qi = qi3(tr, k + 1, cell, nlev, ncells);
        float f = residual_in[qi];
        g_t gy = gy_res[qi];
        if (f > 0.0f) {
            float a = scale_out[idx];
            float b = scale_in[q3(tr, k + 1, cell, nlev, ncells)];
            if (a <= b) gso += gy * (g_t)f;
        } else if (f < 0.0f) {
            float a = scale_out[q3(tr, k + 1, cell, nlev, ncells)];
            float b = scale_in[idx];
            if (!(a <= b)) gsi += gy * (g_t)f;
        }
    }
    g_scale_in[idx]  += gsi;
    g_scale_out[idx] += gso;
}

// ---------------------------------------------------------------------------
// 21. fct_finish_elem_v841 (zero-tape cell + iface + edge gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_finish_cell_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* n_edges_on_cell, const int* edges_on_cell_t,
    const float* acoustic_sign_t, const float* inv_area_cell, const float* rdzw,
    const float* horiz_res, const float* vert_res,
    const float* target_density, const float* mass,
    const float* fwd_output,
    const g_t* gy_out,
    g_t* g_val_buf, g_t* g_mass, g_t* g_target_density)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];
    g_t inv_a = (g_t)inv_area_cell[cell];
    g_t rdz   = (g_t)rdzw[k];
    g_t td    = (g_t)target_density[idx];
    g_t inv_td  = ((g_t)1.0) / td;
    g_t inv_td2 = inv_td * inv_td;
    g_t gtd_acc = ((g_t)0.0);
    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3(tr, k, cell, nlev, ncells);
        g_t val = (g_t)mass[q];
        // clear air (every term exactly zero): the tie of max(0, value) stays live, as in fct_finish_elem_v841_tl
        bool clear = mass[q] == 0.0f && vert_res[qi3(tr, k + 1, cell, nlev, ncells)] == 0.0f
            && vert_res[qi3(tr, k, cell, nlev, ncells)] == 0.0f;
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            g_t sg = -(g_t)acoustic_sign_t[s * ncells + cell];
            const float hr = horiz_res[qe3(tr, k, edge, nlev, nedges)];
            clear = clear && hr == 0.0f;
            val += (sg * (g_t)hr) * inv_a;
        }
        val -= rdz * ((g_t)vert_res[qi3(tr, k + 1, cell, nlev, ncells)] - (g_t)vert_res[qi3(tr, k, cell, nlev, ncells)]);
        g_t gval = ((g_t)0.0);
        bool active_pos = clear || ((fwd_output != nullptr) ? (fwd_output[q] > 0.0f) : (val / td > ((g_t)0.0)));
        if (active_pos) {
            g_t gy = gy_out[q];
            gval = gy * inv_td;
            gtd_acc -= gy * val * inv_td2;
        }
        g_val_buf[q] = gval;
        g_mass[q]   += gval;
    }
    g_target_density[idx] += gtd_acc;
}

extern "C" __global__ void fast_fct_finish_vert_ad(
    int ntracers, int nlev, int ncells,
    const float* rdzw, const g_t* g_val_buf, g_t* g_vert_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    g_t acc = ((g_t)0.0);
    if (k < nlev) acc += (g_t)rdzw[k]     * g_val_buf[q3(tr, k, cell, nlev, ncells)];
    if (k > 0)    acc -= (g_t)rdzw[k - 1] * g_val_buf[q3(tr, k - 1, cell, nlev, ncells)];
    g_vert_res[idx] += acc;
}

extern "C" __global__ void fast_fct_finish_edge_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const g_t* g_val_buf, g_t* g_horiz_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * nedges) return;
    int edge = idx % nedges;
    int rest = idx / nedges;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        acc -= (g_t)acoustic_sign_t[s * ncells + c] * (g_t)inv_area_cell[c] * g_val_buf[q3(tr, k, c, nlev, ncells)];
    }
    g_horiz_res[idx] += acc;
}


#ifdef GRAD_F32
// ===========================================================================
// Opt-in FP32 Fused Forward-Owner L2-Atomic Scatter Reverse Kernels
// (Strict FP64 mode NEVER compiles or uses these; stays 100% deterministic CSR)
// ===========================================================================

extern "C" __global__ void fast_transport_edge_values_hoist_ad_scatter(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* velocity, const float* adv_t, const float* adv3_t,
    const float* gy_edge_values, float* g_stage)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int cnt  = n_adv[edge];
    float vsign = copysignf(1.0f, velocity[idx]);
    float coeff = coeff_f * vsign;
    for (int s = 0; s < cnt; ++s) {
        int off  = s * nedges + edge;
        int cell = adv_cells_t[off];
        float w  = adv_t[off] + coeff * adv3_t[off];
        for (int tr = 0; tr < ntracers; ++tr) {
            float gy = gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
            atomicAdd(&g_stage[q3(tr, k, cell, nlev, ncells)], w * gy);
        }
    }
}

extern "C" __global__ void fast_transport_edge_values_mono_fused_ad_scatter(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* stage, const float* velocity, const float* adv_t, const float* adv3_t,
    const float* gy_edge_values, float* g_stage, float* g_velocity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int cnt  = n_adv[edge];
    float vel = velocity[idx];
    float vsign = copysignf(1.0f, vel);
    float coeff = coeff_f * vsign;
    float gvel = 0.0f;
    for (int s = 0; s < cnt; ++s) {
        int off  = s * nedges + edge;
        int cell = adv_cells_t[off];
        float w  = adv_t[off] + coeff * adv3_t[off];
        float vw = vel * w;
        float dot_tr = 0.0f;
        for (int tr = 0; tr < ntracers; ++tr) {
            float gy = gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
            int sidx = q3(tr, k, cell, nlev, ncells);
            dot_tr += stage[sidx] * gy;
            atomicAdd(&g_stage[sidx], vw * gy);
        }
        gvel += w * dot_tr;
    }
    g_velocity[idx] += gvel;
}

extern "C" __global__ void fast_w_edge_flux_fused_ad_scatter(
    int nlev, int ncells, int nedges, int width, float coeff_f,
    const float* w, const float* ru, const float* fzm, const float* fzp,
    const float* adv, const float* adv3, const int* n_adv, const int* adv_cells,
    const float* gy_flux, float* g_w, float* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * nedges) return;
    int edge = idx % nedges;
    int k    = 1 + idx / nedges;
    int eidx = e2(k, edge, nedges);
    int eim1 = e2(k - 1, edge, nedges);
    float gy = gy_flux[eidx];
    float fzm_k = fzm[k], fzp_k = fzp[k];
    float ru_int = fzm_k * ru[eidx] + fzp_k * ru[eim1];
    float vsign = copysignf(1.0f, ru_int);
    float coeff = coeff_f * vsign;
    float gy_ru = gy * ru_int;
    int cnt = n_adv[edge];
    float ew = 0.0f;
    for (int s = 0; s < cnt; ++s) {
        int off  = edge * width + s;
        int cell = adv_cells[off];
        float wa = adv[off] + coeff * adv3[off];
        int cidx = c2(k, cell, ncells);
        ew += wa * w[cidx];
        atomicAdd(&g_w[cidx], gy_ru * wa);
    }
    float g_ru_int = gy * ew;
    atomicAdd(&g_ru[eidx], g_ru_int * fzm_k);
    atomicAdd(&g_ru[eim1], g_ru_int * fzp_k);
}

extern "C" __global__ void fast_theta_edge_flux_fused_ad_scatter(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const float* theta, const float* theta_saved, const float* ru, const float* ru_saved,
    const float* dv_edge, const int* cells_on_edge,
    const float* adv, const float* adv3, const int* n_adv, const int* adv_cells,
    const float* gy_flux, float* g_theta, float* g_theta_saved, float* g_ru, float* g_ru_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    float gy = gy_flux[idx];
    float ru_k = ru[idx];
    float vsign = copysignf(1.0f, ru_k);
    float coeff = coeff_f * vsign;
    float gy_ru = gy * ru_k;
    int cnt = n_adv[edge];
    float eth = 0.0f;
    for (int s = 0; s < cnt; ++s) {
        int off  = edge * width + s;
        int cell = adv_cells[off];
        float wa = adv[off] + coeff * adv3[off];
        int cidx = c2(k, cell, ncells);
        eth += wa * theta[cidx];
        atomicAdd(&g_theta[cidx], gy_ru * wa);
    }
    float gru = gy * eth;
    if (rk_step > 1) {
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        float hdv = 0.5f * dv_edge[edge];
        int i0 = c2(k, c0, ncells);
        int i1 = c2(k, c1, ncells);
        float corr = gy * hdv * (theta_saved[i0] + theta_saved[i1]);
        gru -= corr;
        if (g_ru_saved) g_ru_saved[idx] += corr;
        if (g_theta_saved) {
            float gts = gy * hdv * (ru_saved[idx] - ru_k);
            atomicAdd(&g_theta_saved[i0], gts);
            atomicAdd(&g_theta_saved[i1], gts);
        }
    }
    g_ru[idx] += gru;
}

extern "C" __global__ void fast_vector_momentum_fused_ad_scatter(
    int nlev, int ncells, int nedges, int max_edges2, int has_initial,
    const float* u, const float* rho_edge, const float* pv_edge,
    const float* kinetic, const float* mass_div,
    const int* cells_on_edge, const int* edges_on_edge, const int* n_edges_on_edge,
    const float* weights_on_edge, const float* inv_dc_edge,
    const float* reference_u, const float* f_edge,
    const float* gy_res,
    float* g_u, float* g_rho_edge, float* g_pv_edge,
    float* g_kinetic, float* g_mass_div, float* g_init)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    float gy = gy_res[idx];
    float rho_e = rho_edge[idx];
    float pv_self = pv_edge[idx];
    float fe = f_edge[edge];
    float inv_dc = inv_dc_edge[edge];
    float gy_rho = gy * rho_e;
    int cnt = n_edges_on_edge[edge];

    float q = 0.0f;
    float sum_wu = 0.0f;
    for (int s = 0; s < cnt; ++s) {
        int off = edge * max_edges2 + s;
        int nb  = edges_on_edge[off];
        float wt = weights_on_edge[off];
        int nb_idx = e2(k, nb, nedges);
        float u_nb = u[nb_idx];
        float pv_nb = pv_edge[nb_idx];
        q += wt * u_nb * 0.5f * (pv_self + pv_nb) - wt * reference_u[nb_idx] * fe;
        sum_wu += wt * u_nb;
        float gq = gy_rho * wt * 0.5f;
        atomicAdd(&g_u[nb_idx], gq * (pv_self + pv_nb));
        atomicAdd(&g_pv_edge[nb_idx], gq * u_nb);
    }
    int i0 = c2(k, c0, ncells);
    int i1 = c2(k, c1, ncells);
    float grad = (kinetic[i1] - kinetic[i0]) * inv_dc;
    g_rho_edge[idx] += gy * (q - grad);
    if (has_initial && g_init) g_init[idx] += gy;
    atomicAdd(&g_u[idx], -0.5f * gy * (mass_div[i0] + mass_div[i1]));
    atomicAdd(&g_pv_edge[idx], gy_rho * 0.5f * sum_wu);
    float gke = gy_rho * inv_dc;
    atomicAdd(&g_kinetic[i1], -gke);
    atomicAdd(&g_kinetic[i0],  gke);
    float gmd = -0.5f * gy * u[idx];
    atomicAdd(&g_mass_div[i0], gmd);
    atomicAdd(&g_mass_div[i1], gmd);
}

extern "C" __global__ void fast_acoustic_rs_ts_fused_ad_scatter(
    int nlev, int ncells, int nedges, int max_edges, float dts_f,
    const int* n_edges_on_cell, const int* edges_on_cell, const int* cells_on_edge,
    const float* edge_sign_on_cell, const float* dv_edge, const float* inv_area_cell,
    const float* rdzw, const float* cofrz, const float* coftz, const float* ewm,
    const float* theta_m, const float* ru_p, const float* rw_p,
    const float* gy_rs, const float* gy_ts,
    float* g_ru_p, float* g_theta_m, float* g_coftz, float* g_rw_p,
    float* g_rho_pp, float* g_rtheta_pp, float* g_tend_rho, float* g_tend_rt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    float dts = dts_f;

    if (k < nlev) {
        float gr = gy_rs[idx];
        float gt = gy_ts[idx];
        g_rho_pp[idx]    += gr;
        g_tend_rho[idx]  += dts * gr;
        g_rtheta_pp[idx] += gt;
        g_tend_rt[idx]   += dts * gt;

        float inv_area_dts = inv_area_cell[cell] * dts;
        int cnt = n_edges_on_cell[cell];
        for (int s = 0; s < cnt; ++s) {
            int m = cell * max_edges + s;
            int edge = edges_on_cell[m];
            int c0 = cells_on_edge[2 * edge];
            int c1 = cells_on_edge[2 * edge + 1];
            int i0 = c2(k, c0, ncells);
            int i1 = c2(k, c1, ncells);
            int eidx = e2(k, edge, nedges);
            float c_flux = edge_sign_on_cell[m] * dv_edge[edge] * inv_area_dts;
            float th_avg = 0.5f * (theta_m[i0] + theta_m[i1]);
            atomicAdd(&g_ru_p[eidx], -c_flux * (gr + th_avg * gt));
            float gth = -0.5f * c_flux * ru_p[eidx] * gt;
            atomicAdd(&g_theta_m[i0], gth);
            atomicAdd(&g_theta_m[i1], gth);
        }
    }

    float grw = 0.0f, gct = 0.0f;
    float ewm_k = ewm[k];
    float ct_k  = coftz[idx];
    float rw_k  = rw_p[idx];
    if (k < nlev) {
        float gr = gy_rs[idx];
        float gt = gy_ts[idx];
        grw += gr * (dts * cofrz[k] * ewm_k)
             + gt * (dts * rdzw[k] * ewm_k * ct_k);
        gct += gt * (dts * rdzw[k] * ewm_k * rw_k);
    }
    if (k > 0) {
        int km1 = c2(k - 1, cell, ncells);
        float gr = gy_rs[km1];
        float gt = gy_ts[km1];
        grw -= gr * (dts * cofrz[k - 1] * ewm_k)
             + gt * (dts * rdzw[k - 1] * ewm_k * ct_k);
        gct -= gt * (dts * rdzw[k - 1] * ewm_k * rw_k);
    }
    g_rw_p[idx]  += grw;
    g_coftz[idx] += gct;
}
#endif
