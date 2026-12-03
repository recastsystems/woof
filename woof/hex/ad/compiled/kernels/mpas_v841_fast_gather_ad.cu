// Fast Zero-Tape, Zero-Atomic, Bitwise-Deterministic Mesh-Transpose Gather Adjoints
// for Hex (gpuwm-hex 0.6.2 MPAS-A v8.4.2) v841 Chunked/Hoist/Element Kernels.
// Carries upstream MPAS BSD-3-Clause notice; zero pointer aliasing qualifiers.
// SPDX-License-Identifier: Apache-2.0

// Zero `#include <math.h>` needed under NVRTC (copysignf/sqrt are built-in device intrinsics).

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
    const double* gy_rho_pp, const double* gy_rtheta_pp,
    double* g_rs, double* g_ts, double* g_coftz, double* g_rw_p)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double dts = (double)dts_f;

    if (k < nlev) {
        g_rs[idx] += gy_rho_pp[idx];
        g_ts[idx] += gy_rtheta_pp[idx];
    }

    // Interface k contributes to cell level k (with +sign) and level k-1 (with -sign)
    double grw = 0.0;
    double gct = 0.0;
    double ewp_k = (double)ewp[k];
    double ct_k  = (double)coftz[idx];
    double rw_k  = (double)rw_p[idx];
    if (k < nlev) {
        double gr = gy_rho_pp[idx];
        double gt = gy_rtheta_pp[idx];
        grw += gr * (dts * (double)cofrz[k] * ewp_k)
             + gt * (dts * (double)rdzw[k] * ewp_k * ct_k);
        gct += gt * (dts * (double)rdzw[k] * ewp_k * rw_k);
    }
    if (k > 0) {
        int km1 = c2(k - 1, cell, ncells);
        double gr = gy_rho_pp[km1];
        double gt = gy_rtheta_pp[km1];
        grw -= gr * (dts * (double)cofrz[k - 1] * ewp_k)
             + gt * (dts * (double)rdzw[k - 1] * ewp_k * ct_k);
        gct -= gt * (dts * (double)rdzw[k - 1] * ewp_k * rw_k);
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
    const double* gy_rw_p, const double* gy_ww_avg,
    double* g_zz, double* g_rho_zz, double* g_w,
    double* g_rw, double* g_rw_save, double* g_rw_p, double* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double dts = (double)dts_f;

    // Interface-local outputs (including pass-through at k=0 and k=nlev)
    if (k == 0 || k == nlev) {
        g_rw_p[idx]   += gy_rw_p[idx];
        g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        int im = c2(k - 1, cell, ncells);
        double zz_int  = (double)fzm[k] * (double)zz[idx]     + (double)fzp[k] * (double)zz[im];
        double rho_int = (double)fzm[k] * (double)rho_zz[idx] + (double)fzp[k] * (double)rho_zz[im];
        double dss_i   = (double)dss[idx];
        double inv_den = 1.0 / (1.0 + dts * dss_i);
        double gy_eff  = gy_rw_p[idx] + (double)ewp[k] * gy_ww_avg[idx];

        g_ww_avg[idx]  += gy_ww_avg[idx];
        g_rw_p[idx]    += gy_eff * inv_den;
        double g_dsav   = gy_eff * (inv_den - 1.0);
        g_rw_save[idx] += g_dsav;
        g_rw[idx]      -= g_dsav;
        g_w[idx]       -= gy_eff * inv_den * dts * dss_i * zz_int * rho_int;
    }

    // Cell-level k (0..nlev-1) gathers g_zz and g_rho_zz from interfaces k and k+1
    if (k < nlev) {
        double gzz_acc = 0.0;
        double grho_acc = 0.0;
        if (k >= 1) {
            int im = c2(k - 1, cell, ncells);
            double zz_int  = (double)fzm[k] * (double)zz[idx]     + (double)fzp[k] * (double)zz[im];
            double rho_int = (double)fzm[k] * (double)rho_zz[idx] + (double)fzp[k] * (double)rho_zz[im];
            double dss_i   = (double)dss[idx];
            double inv_den = 1.0 / (1.0 + dts * dss_i);
            double gy_eff  = gy_rw_p[idx] + (double)ewp[k] * gy_ww_avg[idx];
            double coef    = -gy_eff * inv_den * dts * dss_i * (double)w[idx];
            gzz_acc  += coef * rho_int * (double)fzm[k];
            grho_acc += coef * zz_int  * (double)fzm[k];
        }
        if (k + 1 <= nlev - 1) {
            int ip = c2(k + 1, cell, ncells);
            double zz_int  = (double)fzm[k + 1] * (double)zz[ip]     + (double)fzp[k + 1] * (double)zz[idx];
            double rho_int = (double)fzm[k + 1] * (double)rho_zz[ip] + (double)fzp[k + 1] * (double)rho_zz[idx];
            double dss_p   = (double)dss[ip];
            double inv_den = 1.0 / (1.0 + dts * dss_p);
            double gy_eff  = gy_rw_p[ip] + (double)ewp[k + 1] * gy_ww_avg[ip];
            double coef    = -gy_eff * inv_den * dts * dss_p * (double)w[ip];
            gzz_acc  += coef * rho_int * (double)fzp[k + 1];
            grho_acc += coef * zz_int  * (double)fzp[k + 1];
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
    const double* gy_rw_p, const double* gy_ww_avg,
    double* g_tend_rw, double* g_rs, double* g_ts,
    double* g_cofwr, double* g_cofwz, double* g_cofwt,
    double* g_rw_p, double* g_rho_pp, double* g_rtheta_pp, double* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double dts = (double)dts_f;

    if (k == 0 || k == nlev) {
        g_rw_p[idx]   += gy_rw_p[idx];
        g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        int im = c2(k - 1, cell, ncells);
        double gy_rw = gy_rw_p[idx];
        double gy_ww = gy_ww_avg[idx];
        g_ww_avg[idx]  += gy_ww;
        g_rw_p[idx]    += gy_rw + (double)ewm[k] * gy_ww;
        double g_in     = dts * gy_rw;
        g_tend_rw[idx] += g_in;

        double th_imp  = (double)etp[k] * (double)zz[idx] * (double)ts[idx]
                       - (double)etp[k - 1] * (double)zz[im] * (double)ts[im];
        double th_exp  = (double)etm[k] * (double)zz[idx] * (double)rtheta_pp[idx]
                       - (double)etm[k - 1] * (double)zz[im] * (double)rtheta_pp[im];
        double dn_imp  = (double)etp[k] * (double)rs[idx] + (double)etp[k - 1] * (double)rs[im];
        double dn_exp  = (double)etm[k] * (double)rho_pp[idx] + (double)etm[k - 1] * (double)rho_pp[im];

        if (g_cofwz) g_cofwz[idx] -= g_in * (th_imp + th_exp);
        if (g_cofwr) g_cofwr[idx] -= g_in * (dn_imp + dn_exp);
    }

    // Cell level k (0..nlev-1) gathers from interface k (upper, if k>=1) and interface k+1 (lower, if k+1<=nlev-1)
    if (k < nlev) {
        double grs = 0.0, gts = 0.0, grpp = 0.0, grtpp = 0.0, gcwt = 0.0;
        double zz_k = (double)zz[idx];
        double etp_k = (double)etp[k];
        double etm_k = (double)etm[k];
        double heat_k = etp_k * (double)ts[idx] + etm_k * (double)rtheta_pp[idx];

        if (k >= 1) {
            double g_in = dts * gy_rw_p[idx];
            double cwz = (double)cofwz[idx];
            double cwr = (double)cofwr[idx];
            double cwt = (double)cofwt[idx];
            gts   += g_in * (-cwz * etp_k * zz_k + cwt * etp_k);
            grtpp += g_in * (-cwz * etm_k * zz_k + cwt * etm_k);
            grs   += g_in * (-cwr * etp_k);
            grpp  += g_in * (-cwr * etm_k);
            gcwt  += g_in * heat_k;
        }
        if (k + 1 <= nlev - 1) {
            int ip = c2(k + 1, cell, ncells);
            double g_in = dts * gy_rw_p[ip];
            double cwz = (double)cofwz[ip];
            double cwr = (double)cofwr[ip];
            double cwt = (double)cofwt[idx];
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
    const float* rw_p_in, const double* gy_rw_p,
    double* g_a_tri, double* g_alpha_tri, double* g_gamma_tri, double* g_rw_p)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    double dts = (double)dts_f;
    double dts2 = dts * dts;

    double y[128];
    double z[128];
    double gy[128];
    for (int k = 0; k <= nlev; ++k) {
        y[k] = (double)rw_p_in[c2(k, cell, ncells)];
        gy[k] = gy_rw_p[c2(k, cell, ncells)];
    }
    // Replay forward Thomas sweep in FP64 to match exact double-precision linearization
    for (int k = 1; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        y[k] = (y[k] - (dts2 * (double)a_tri[i]) * y[k - 1]) * (double)alpha_tri[i];
    }
    z[nlev] = y[nlev];
    for (int k = nlev - 1; k >= 0; --k) {
        int i = c2(k, cell, ncells);
        z[k] = y[k] - (double)gamma_tri[i] * z[k + 1];
    }

    // Reverse back substitution: k = 0 .. nlev-1
    for (int k = 0; k <= nlev - 1; ++k) {
        int i = c2(k, cell, ncells);
        double gk = gy[k];
        if (g_gamma_tri) g_gamma_tri[i] -= gk * z[k + 1];
        gy[k + 1] -= (double)gamma_tri[i] * gk;
    }
    // Reverse forward elimination: k = nlev-1 .. 1
    for (int k = nlev - 1; k >= 1; --k) {
        int i = c2(k, cell, ncells);
        double gk = gy[k];
        double y_in_k = (double)rw_p_in[i];
        double y_prev = y[k - 1];
        double a_k    = (double)a_tri[i];
        double al_k   = (double)alpha_tri[i];
        if (g_alpha_tri) g_alpha_tri[i] += gk * (y_in_k - dts2 * a_k * y_prev);
        double t = gk * al_k;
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
    const double* gy_mass_div, double* g_rho_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    double dv = (double)dv_edge[edge];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        double sgn = (c0 == c) ? 1.0 : -1.0;
        acc += dv * sgn * (double)inv_area_cell[c] * gy_mass_div[c2(k, c, ncells)];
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
    const double* gy_pv_cell, double* g_pv_vertex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voc_csr_ptr[v];
    int p1 = voc_csr_ptr[v + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = voc_csr_src[p];
        int kite = -1;
        for (int s = 0; s < vertex_degree; ++s) {
            if (cells_on_vertex[v * vertex_degree + s] == c) { kite = s; break; }
        }
        if (kite >= 0) {
            acc += (double)kite_areas[v * vertex_degree + kite]
                 * (double)inv_area_cell[c]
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
    const double* gy_div, const double* gy_ke,
    double* g_normal_vel, double* g_ke_edge)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    double dv = (double)dv_edge[edge];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double gnv = 0.0, gke = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        double ia = (double)inv_area_cell[c];
        int ic = c2(k, c, ncells);
        double sgn = (c0 == c) ? 1.0 : -1.0;
        gnv += dv * sgn * ia * gy_div[ic];
        gke += 0.25 * 0.625 * ia * gy_ke[ic];
    }
    g_normal_vel[idx] += gnv;
    g_ke_edge[idx]    += gke;
}

extern "C" __global__ void fast_cell_diagnostics_vertex_ad(
    int nlev, int ncells, int nvertices, int vertex_degree,
    const int* voc_csr_ptr, const int* voc_csr_src,
    const int* cells_on_vertex, const float* kite_areas, const float* inv_area_cell,
    const double* gy_ke, double* g_ke_vertex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voc_csr_ptr[v];
    int p1 = voc_csr_ptr[v + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = voc_csr_src[p];
        int kite = -1;
        for (int s = 0; s < vertex_degree; ++s) {
            if (cells_on_vertex[v * vertex_degree + s] == c) { kite = s; break; }
        }
        if (kite >= 0) {
            acc += (1.0 - 0.625) * (double)kite_areas[v * vertex_degree + kite]
                 * (double)inv_area_cell[c] * gy_ke[c2(k, c, ncells)];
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
    const double* gy_result, double* g_edge_flux)
{
    int nrows = w_rows ? (nlev + 1) : nlev;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nrows * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    if (w_rows && (k == 0 || k == nlev)) return;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        double sg = (double)acoustic_sign[c * max_edges + s];
        acc -= sg * (double)inv_area_cell[c] * gy_result[c2(k, c, ncells)];
    }
    g_edge_flux[idx] += acc;
}

extern "C" __global__ void fast_finish_chunk_vert_ad(
    int nlev, int ncells, int w_rows,
    const float* rdz, const double* gy_result, double* g_vflux)
{
    int nrows = w_rows ? (nlev + 1) : nlev;
    int n_vf = nlev + 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_vf * ncells) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double acc = 0.0;
    // Level k uses vflux[k+1] (neg) and vflux[k] (pos), skipping k=0,nlev when w_rows
    if (k < nlev && !(w_rows && k == 0)) {
        acc += (double)rdz[k] * gy_result[c2(k, cell, ncells)];
    }
    if (k > 0 && (k - 1) < nlev && !(w_rows && (k - 1) == 0)) {
        acc -= (double)rdz[k - 1] * gy_result[c2(k - 1, cell, ncells)];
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
    const float* theta_m, const double* gy_rs, const double* gy_ts,
    double* g_ru_p)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    double dts = (double)dts_f;
    double dv  = (double)dv_edge[edge];
    double th_avg = 0.5 * ((double)theta_m[c2(k, c0, ncells)] + (double)theta_m[c2(k, c1, ncells)]);
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        double c_flux = (double)edge_sign_on_cell[c * max_edges + s] * dts * dv * (double)inv_area_cell[c];
        int ic = c2(k, c, ncells);
        acc -= c_flux * (gy_rs[ic] + th_avg * gy_ts[ic]);
    }
    g_ru_p[idx] += acc;
}

extern "C" __global__ void fast_acoustic_rs_ts_cell_ad(
    int nlev, int ncells, int nedges, int max_edges, float dts_f,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* dv_edge, const float* inv_area_cell,
    const float* rdzw, const float* cofrz, const float* coftz, const float* ewm,
    const float* ru_p, const float* rw_p,
    const double* gy_rs, const double* gy_ts,
    double* g_theta_m, double* g_coftz, double* g_rw_p,
    double* g_rho_pp, double* g_rtheta_pp, double* g_tend_rho, double* g_tend_rt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double dts = (double)dts_f;

    if (k < nlev) {
        double gr = gy_rs[idx];
        double gt = gy_ts[idx];
        g_rho_pp[idx]    += gr;
        g_tend_rho[idx]  += dts * gr;
        g_rtheta_pp[idx] += gt;
        g_tend_rt[idx]   += dts * gt;

        // Exact CSR transpose: theta_m[k, cell] is read by every edge in coe_csr[cell],
        // and each such edge is read by every dst cell in eoc_csr[edge].
        double gth = 0.0;
        int p0 = coe_csr_ptr[cell];
        int p1 = coe_csr_ptr[cell + 1];
        for (int p = p0; p < p1; ++p) {
            int edge = coe_csr_src[p];
            double ru_e = (double)ru_p[e2(k, edge, nedges)];
            double dv   = (double)dv_edge[edge];
            int q0 = eoc_csr_ptr[edge];
            int q1 = eoc_csr_ptr[edge + 1];
            for (int q = q0; q < q1; ++q) {
                int c_dst = eoc_csr_src[q];
                int slot  = eoc_csr_slot[q];
                double flux_dst = (double)edge_sign_on_cell[c_dst * max_edges + slot]
                                * dts * dv * ru_e * (double)inv_area_cell[c_dst];
                gth -= 0.5 * flux_dst * gy_ts[c2(k, c_dst, ncells)];
            }
        }
        g_theta_m[idx] += gth;
    }

    // Interface k gathers g_rw_p and g_coftz from levels k and k-1
    double grw = 0.0, gct = 0.0;
    double ewm_k = (double)ewm[k];
    double ct_k  = (double)coftz[idx];
    double rw_k  = (double)rw_p[idx];
    if (k < nlev) {
        double gr = gy_rs[idx];
        double gt = gy_ts[idx];
        grw += gr * (dts * (double)cofrz[k] * ewm_k)
             + gt * (dts * (double)rdzw[k] * ewm_k * ct_k);
        gct += gt * (dts * (double)rdzw[k] * ewm_k * rw_k);
    }
    if (k > 0) {
        int km1 = c2(k - 1, cell, ncells);
        double gr = gy_rs[km1];
        double gt = gy_ts[km1];
        grw -= gr * (dts * (double)cofrz[k - 1] * ewm_k)
             + gt * (dts * (double)rdzw[k - 1] * ewm_k * ct_k);
        gct -= gt * (dts * (double)rdzw[k - 1] * ewm_k * rw_k);
    }
    g_rw_p[idx]  += grw;
    g_coftz[idx] += gct;
}

// ---------------------------------------------------------------------------
// 10. tangential_velocity_hoist_v841_f32 (CSR transpose of edges_on_edge!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_tangential_velocity_ad(
    int nlev, int nedges, int max_edges2,
    const int* eoe_csr_ptr, const int* eoe_csr_src_edge, const int* eoe_csr_slot,
    const float* weights_on_edge, const double* gy_tang, double* g_norm_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int p0 = eoe_csr_ptr[edge];
    int p1 = eoe_csr_ptr[edge + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int src_e = eoe_csr_src_edge[p];
        int slot  = eoe_csr_slot[p];
        acc += (double)weights_on_edge[src_e * max_edges2 + slot] * gy_tang[e2(k, src_e, nedges)];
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
    const float* source, const double* gy_out,
    double* g_old, double* g_rho_old, double* g_target_density, double* g_source)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k = idx / ncells;
    double dt = (double)dt_f;
    double ia = (double)inv_area_cell[cell];
    double rdzw_k = (double)rdzw[k];
    double rho_o = (double)rho_old[idx];
    double rho_n = (double)target_density[idx];
    double inv_rn = 1.0 / rho_n;
    int cnt = n_edges_on_cell[cell];

    double grho_o = 0.0;
    double grho_n = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        int qi = q3(tr, k, cell, nlev, ncells);
        double gy = gy_out[qi];
        double horiz = 0.0;
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            double sv = -(double)acoustic_sign_t[s * ncells + cell] * (double)velocity[e2(k, edge, nedges)];
            horiz += sv * (double)edge_values[qe3(tr, k, edge, nlev, nedges)];
        }
        double tend = horiz * ia + (double)source[qi];
        double vert = rdzw_k * ((double)vertical_flux[qi3(tr, k + 1, cell, nlev, ncells)]
                              - (double)vertical_flux[qi3(tr, k, cell, nlev, ncells)]);
        double num  = (double)old_q[qi] * rho_o + dt * (tend - vert);
        double g_num = gy * inv_rn;

        g_old[qi]    += g_num * rho_o;
        g_source[qi] += g_num * dt;
        grho_o       += g_num * (double)old_q[qi];
        grho_n       -= gy * num * inv_rn * inv_rn;
    }
    g_rho_old[idx]        += grho_o;
    g_target_density[idx] += grho_n;
}

extern "C" __global__ void fast_transport_std_finish_vflux_ad(
    int ntracers, int nlev, int ncells, float dt_f,
    const float* rdzw, const float* target_density,
    const double* gy_out, double* g_vflux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    double dt = (double)dt_f;
    double acc = 0.0;
    if (k < nlev) {
        double g_num = gy_out[q3(tr, k, cell, nlev, ncells)] / (double)target_density[c2(k, cell, ncells)];
        acc += g_num * dt * (double)rdzw[k];
    }
    if (k > 0) {
        double g_num = gy_out[q3(tr, k - 1, cell, nlev, ncells)] / (double)target_density[c2(k - 1, cell, ncells)];
        acc -= g_num * dt * (double)rdzw[k - 1];
    }
    g_vflux[idx] += acc;
}

extern "C" __global__ void fast_transport_std_finish_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const float* velocity, const float* edge_values, const float* target_density,
    const double* gy_out, double* g_velocity, double* g_edge_values)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double dt = (double)dt_f;
    double vel = (double)velocity[idx];
    double gvel = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        int qe = qe3(tr, k, edge, nlev, nedges);
        double term = 0.0;
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            double w = -(double)acoustic_sign_t[s * ncells + c] * (double)inv_area_cell[c] * dt
                     / (double)target_density[c2(k, c, ncells)];
            term += w * gy_out[q3(tr, k, c, nlev, ncells)];
        }
        g_edge_values[qe] += term * vel;
        gvel              += term * (double)edge_values[qe];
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
    const double* gy_edge_values, double* g_stage)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    double coeff = (double)coeff_f;
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        double vsign = (double)copysignf(1.0f, velocity[e2(k, edge, nedges)]);
        double w = (double)adv_t[slot * nedges + edge]
                 + coeff * vsign * (double)adv3_t[slot * nedges + edge];
        acc += w * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
    }
    g_stage[idx] += acc;
}

// ---------------------------------------------------------------------------
// 13. transport_edge_values_mono_hoist_v841 (zero-tape CSR gather + edge vel!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_edge_values_mono_stage_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const float* velocity, const float* adv_t, const float* adv3_t,
    const double* gy_edge_values, double* g_stage)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    double coeff = (double)coeff_f;
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        float vel_f = velocity[e2(k, edge, nedges)];
        double vsign = (double)copysignf(1.0f, vel_f);
        double w = (double)adv_t[slot * nedges + edge]
                 + coeff * vsign * (double)adv3_t[slot * nedges + edge];
        acc += (double)vel_f * w * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
    }
    g_stage[idx] += acc;
}

extern "C" __global__ void fast_transport_edge_values_mono_vel_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* stage, const float* velocity,
    const float* adv_t, const float* adv3_t,
    const double* gy_edge_values, double* g_velocity)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int cnt  = n_adv[edge];
    double coeff = (double)coeff_f;
    double vsign = (double)copysignf(1.0f, velocity[idx]);
    double gvel = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        double val = 0.0;
        for (int slot = 0; slot < cnt; ++slot) {
            int cell = adv_cells_t[slot * nedges + edge];
            double w = (double)adv_t[slot * nedges + edge]
                     + coeff * vsign * (double)adv3_t[slot * nedges + edge];
            val += w * (double)stage[q3(tr, k, cell, nlev, ncells)];
        }
        gvel += val * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
    }
    g_velocity[idx] += gvel;
}

// ---------------------------------------------------------------------------
// 14. theta_edge_flux_hoist_f32 (runs 9x/step, CSR adv transpose + edge!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_edge_flux_edge_ad(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const float* theta, const float* theta_saved, const float* ru, const float* dv_edge,
    const int* cells_on_edge, const float* adv, const float* adv3,
    const int* n_adv, const int* adv_cells,
    const double* gy_flux, double* g_ru, double* g_ru_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int cnt  = n_adv[edge];
    double coeff = (double)coeff_f;
    double vsign = (double)copysignf(1.0f, ru[idx]);
    double edge_th = 0.0;
    for (int s = 0; s < cnt; ++s) {
        int off  = edge * width + s;
        int cell = adv_cells[off];
        double w = (double)adv[off] + coeff * vsign * (double)adv3[off];
        edge_th += w * (double)theta[c2(k, cell, ncells)];
    }
    double gy = gy_flux[idx];
    double gru = gy * edge_th;
    if (rk_step > 1) {
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        double corr = gy * 0.5 * (double)dv_edge[edge]
                    * ((double)theta_saved[c2(k, c0, ncells)] + (double)theta_saved[c2(k, c1, ncells)]);
        gru -= corr;
        if (g_ru_saved) g_ru_saved[idx] += corr;
    }
    g_ru[idx] += gru;
}

extern "C" __global__ void fast_theta_edge_flux_cell_ad(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const int* adv_csr_ptr, const int* adv_csr_src_edge, const int* adv_csr_slot,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const float* ru, const float* ru_saved, const float* dv_edge,
    const float* adv, const float* adv3,
    const double* gy_flux, double* g_theta, double* g_theta_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    double coeff = (double)coeff_f;
    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    double gth = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        float ru_k = ru[eidx];
        double vsign = (double)copysignf(1.0f, ru_k);
        int off = edge * width + slot;
        double w = (double)adv[off] + coeff * vsign * (double)adv3[off];
        gth += gy_flux[eidx] * (double)ru_k * w;
    }
    g_theta[idx] += gth;
    if (rk_step > 1 && g_theta_saved) {
        int cp0 = coe_csr_ptr[cell];
        int cp1 = coe_csr_ptr[cell + 1];
        double gths = 0.0;
        for (int p = cp0; p < cp1; ++p) {
            int edge = coe_csr_src[p];
            int eidx = e2(k, edge, nedges);
            gths += gy_flux[eidx] * 0.5 * (double)dv_edge[edge]
                  * ((double)ru_saved[eidx] - (double)ru[eidx]);
        }
        g_theta_saved[idx] += gths;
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
    const double* gy_flux, double* g_w)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * ncells) return;
    int cell = idx % ncells;
    int k    = 1 + idx / ncells;
    double coeff = (double)coeff_f;
    double fzm_k = (double)fzm[k];
    double fzp_k = (double)fzp[k];
    int p0 = adv_csr_ptr[cell];
    int p1 = adv_csr_ptr[cell + 1];
    double gw = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = adv_csr_src_edge[p];
        int slot = adv_csr_slot[p];
        float ru_int_f = fzm[k] * ru[e2(k, edge, nedges)] + fzp[k] * ru[e2(k - 1, edge, nedges)];
        double ru_int  = fzm_k * (double)ru[e2(k, edge, nedges)] + fzp_k * (double)ru[e2(k - 1, edge, nedges)];
        double vsign   = (double)copysignf(1.0f, ru_int_f);
        int off = edge * width + slot;
        double w_adv = (double)adv[off] + coeff * vsign * (double)adv3[off];
        gw += gy_flux[e2(k, edge, nedges)] * ru_int * w_adv;
    }
    g_w[c2(k, cell, ncells)] += gw;
}

extern "C" __global__ void fast_w_edge_flux_edge_ad(
    int nlev, int ncells, int nedges, int width, float coeff_f,
    const float* w, const float* ru, const float* fzm, const float* fzp,
    const float* adv, const float* adv3, const int* n_adv, const int* adv_cells,
    const double* gy_flux, double* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int cnt  = n_adv[edge];
    double coeff = (double)coeff_f;
    double gru = 0.0;
    if (k >= 1) {
        float ru_int_f = fzm[k] * ru[e2(k, edge, nedges)] + fzp[k] * ru[e2(k - 1, edge, nedges)];
        double vsign = (double)copysignf(1.0f, ru_int_f);
        double ew = 0.0;
        for (int s = 0; s < cnt; ++s) {
            int off = edge * width + s;
            double wa = (double)adv[off] + coeff * vsign * (double)adv3[off];
            ew += wa * (double)w[c2(k, adv_cells[off], ncells)];
        }
        gru += gy_flux[e2(k, edge, nedges)] * ew * (double)fzm[k];
    }
    if (k + 1 < nlev) {
        int kp = k + 1;
        float ru_int_f = fzm[kp] * ru[e2(kp, edge, nedges)] + fzp[kp] * ru[e2(k, edge, nedges)];
        double vsign = (double)copysignf(1.0f, ru_int_f);
        double ew = 0.0;
        for (int s = 0; s < cnt; ++s) {
            int off = edge * width + s;
            double wa = (double)adv[off] + coeff * vsign * (double)adv3[off];
            ew += wa * (double)w[c2(kp, adv_cells[off], ncells)];
        }
        gru += gy_flux[e2(kp, edge, nedges)] * ew * (double)fzp[kp];
    }
    g_ru[idx] += gru;
}

// ---------------------------------------------------------------------------
// 16. theta_finish_corrected_chunk_v841_f32 (runs 3x/step, exact CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_finish_corr_edge_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* cells_on_edge, const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign, const float* inv_area_cell, const float* dv_edge,
    const float* theta_saved, const double* gy_res,
    double* g_edge_flux, double* g_ru, double* g_ru_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double ceff = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        ceff -= (double)acoustic_sign[c * max_edges + s] * (double)inv_area_cell[c] * gy_res[c2(k, c, ncells)];
    }
    g_edge_flux[idx] += ceff;
    double dru = ceff * (double)dv_edge[edge] * 0.5
               * ((double)theta_saved[c2(k, c0, ncells)] + (double)theta_saved[c2(k, c1, ncells)]);
    g_ru_saved[idx] += dru;
    g_ru[idx]       -= dru;
}

extern "C" __global__ void fast_theta_finish_corr_cell_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign, const float* inv_area_cell, const float* dv_edge,
    const float* ru, const float* ru_saved, const double* gy_res,
    double* g_theta_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    double gths = 0.0;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int q0 = eoc_csr_ptr[edge];
        int q1 = eoc_csr_ptr[edge + 1];
        double ceff = 0.0;
        for (int q = q0; q < q1; ++q) {
            int c = eoc_csr_src[q];
            int s = eoc_csr_slot[q];
            ceff -= (double)acoustic_sign[c * max_edges + s] * (double)inv_area_cell[c] * gy_res[c2(k, c, ncells)];
        }
        int eidx = e2(k, edge, nedges);
        gths += ceff * (double)dv_edge[edge] * 0.5 * ((double)ru_saved[eidx] - (double)ru[eidx]);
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
    const double* gy_res,
    double* g_u, double* g_rho_edge, double* g_pv_edge, double* g_init)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    double gy = gy_res[idx];
    double pv_self = (double)pv_edge[idx];
    double rho_e   = (double)rho_edge[idx];
    double fe      = (double)f_edge[edge];
    int cnt = n_edges_on_edge[edge];

    double q = 0.0;
    double sum_wu = 0.0;
    for (int s = 0; s < cnt; ++s) {
        int off = edge * max_edges2 + s;
        int nb  = edges_on_edge[off];
        double wt = (double)weights_on_edge[off];
        double u_nb = (double)u[e2(k, nb, nedges)];
        double pv_nb = (double)pv_edge[e2(k, nb, nedges)];
        q += wt * u_nb * 0.5 * (pv_self + pv_nb) - wt * (double)reference_u[e2(k, nb, nedges)] * fe;
        sum_wu += wt * u_nb;
    }
    double grad = ((double)kinetic[c2(k, c1, ncells)] - (double)kinetic[c2(k, c0, ncells)]) * (double)inv_dc_edge[edge];
    g_rho_edge[idx] += gy * (q - grad);
    if (has_initial && g_init) g_init[idx] += gy;

    double gu = -0.5 * gy * ((double)mass_div[c2(k, c0, ncells)] + (double)mass_div[c2(k, c1, ncells)]);
    double gpv = gy * rho_e * 0.5 * sum_wu;

    double u_self = (double)u[idx];
    int p0 = eoe_csr_ptr[edge];
    int p1 = eoe_csr_ptr[edge + 1];
    for (int p = p0; p < p1; ++p) {
        int src_e = eoe_csr_src_edge[p];
        int slot  = eoe_csr_slot[p];
        int sidx  = e2(k, src_e, nedges);
        double gq_src = gy_res[sidx] * (double)rho_edge[sidx] * (double)weights_on_edge[src_e * max_edges2 + slot];
        gu  += gq_src * 0.5 * ((double)pv_edge[sidx] + pv_self);
        gpv += gq_src * 0.5 * u_self;
    }
    g_u[idx]       += gu;
    g_pv_edge[idx] += gpv;
}

extern "C" __global__ void fast_vector_momentum_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* u, const float* rho_edge, const float* inv_dc_edge,
    const double* gy_res, double* g_kinetic, double* g_mass_div)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double gke = 0.0, gmd = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        double gy = gy_res[eidx];
        double sgn = (end == 1) ? -1.0 : 1.0;
        gke += gy * (double)rho_edge[eidx] * (double)inv_dc_edge[edge] * sgn;
        gmd -= 0.5 * gy * (double)u[eidx];
    }
    g_kinetic[idx]  += gke;
    g_mass_div[idx] += gmd;
}

// ---------------------------------------------------------------------------
// 18. fct_edge_residual_elem_v841 (zero-tape edge + cell gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_edge_residual_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const float* source_old, const float* velocity, const float* dv_edge,
    const int* cells_on_edge, const double* gy_upw, const double* gy_hres,
    double* g_velocity, double* g_high_flux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    float v_f = velocity[idx];
    double dt = (double)dt_f;
    double dv_dt = (double)dv_edge[edge] * dt;
    double gvel = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        int qe = qe3(tr, k, edge, nlev, nedges);
        double ghr = gy_hres[qe];
        g_high_flux[qe] += dt * ghr;
        double geff = gy_upw[qe] - ghr;
        if (v_f > 0.0f) {
            gvel += geff * dv_dt * (double)source_old[q3(tr, k, c0, nlev, ncells)];
        } else if (v_f < 0.0f) {
            gvel += geff * dv_dt * (double)source_old[q3(tr, k, c1, nlev, ncells)];
        }
    }
    g_velocity[idx] += gvel;
}

extern "C" __global__ void fast_fct_edge_residual_cell_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* velocity, const float* dv_edge,
    const double* gy_upw, const double* gy_hres, double* g_source_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double dt = (double)dt_f;
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        float v_f = velocity[e2(k, edge, nedges)];
        double fac = (end == 0) ? ((v_f > 0.0f) ? (double)v_f : 0.0)
                                : ((v_f < 0.0f) ? (double)v_f : 0.0);
        if (fac != 0.0) {
            int qe = qe3(tr, k, edge, nlev, nedges);
            acc += (gy_upw[qe] - gy_hres[qe]) * (double)dv_edge[edge] * dt * fac;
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
    const float* residual_in, const double* gy_res, double* g_res)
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
    double gy = gy_res[idx];
    if (f > 0.0f) {
        float a = scale_out[q3(tr, k, c0, nlev, ncells)];
        float b = scale_in[q3(tr, k, c1, nlev, ncells)];
        g_res[idx] += gy * (double)((a <= b) ? a : b);
    } else if (f < 0.0f) {
        float a = scale_in[q3(tr, k, c0, nlev, ncells)];
        float b = scale_out[q3(tr, k, c1, nlev, ncells)];
        g_res[idx] += gy * (double)((a <= b) ? a : b);
    }
}

extern "C" __global__ void fast_fct_limit_horiz_cell_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* scale_in, const float* scale_out, const float* residual_in,
    const double* gy_res, double* g_scale_in, double* g_scale_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double gsi = 0.0, gso = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        int qe = qe3(tr, k, edge, nlev, nedges);
        float f = residual_in[qe];
        double gy = gy_res[qe];
        if (f > 0.0f) {
            float a = scale_out[q3(tr, k, c0, nlev, ncells)];
            float b = scale_in[q3(tr, k, c1, nlev, ncells)];
            if (a <= b) {
                if (end == 0) gso += gy * (double)f;
            } else {
                if (end == 1) gsi += gy * (double)f;
            }
        } else if (f < 0.0f) {
            float a = scale_in[q3(tr, k, c0, nlev, ncells)];
            float b = scale_out[q3(tr, k, c1, nlev, ncells)];
            if (a <= b) {
                if (end == 0) gsi += gy * (double)f;
            } else {
                if (end == 1) gso += gy * (double)f;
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
    const float* residual_in, const double* gy_res, double* g_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    double gy = gy_res[idx];
    if (k == 0 || k == nlev) {
        g_res[idx] += gy;
        return;
    }
    float f = residual_in[idx];
    if (f > 0.0f) {
        float a = scale_out[q3(tr, k - 1, cell, nlev, ncells)];
        float b = scale_in[q3(tr, k, cell, nlev, ncells)];
        g_res[idx] += gy * (double)((a <= b) ? a : b);
    } else if (f < 0.0f) {
        float a = scale_out[q3(tr, k, cell, nlev, ncells)];
        float b = scale_in[q3(tr, k - 1, cell, nlev, ncells)];
        g_res[idx] += gy * (double)((a <= b) ? a : b);
    }
}

extern "C" __global__ void fast_fct_limit_vert_cell_ad(
    int ntracers, int nlev, int ncells,
    const float* scale_in, const float* scale_out,
    const float* residual_in, const double* gy_res,
    double* g_scale_in, double* g_scale_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    double gsi = 0.0, gso = 0.0;
    // Lower interface k (1..nlev-1): cell k is upper side of interface k
    if (k >= 1) {
        int qi = qi3(tr, k, cell, nlev, ncells);
        float f = residual_in[qi];
        double gy = gy_res[qi];
        if (f > 0.0f) {
            float a = scale_out[q3(tr, k - 1, cell, nlev, ncells)];
            float b = scale_in[idx];
            if (!(a <= b)) gsi += gy * (double)f;
        } else if (f < 0.0f) {
            float a = scale_out[idx];
            float b = scale_in[q3(tr, k - 1, cell, nlev, ncells)];
            if (a <= b) gso += gy * (double)f;
        }
    }
    // Upper interface k+1 (1..nlev-1): cell k is lower side of interface k+1
    if (k + 1 < nlev) {
        int qi = qi3(tr, k + 1, cell, nlev, ncells);
        float f = residual_in[qi];
        double gy = gy_res[qi];
        if (f > 0.0f) {
            float a = scale_out[idx];
            float b = scale_in[q3(tr, k + 1, cell, nlev, ncells)];
            if (a <= b) gso += gy * (double)f;
        } else if (f < 0.0f) {
            float a = scale_out[q3(tr, k + 1, cell, nlev, ncells)];
            float b = scale_in[idx];
            if (!(a <= b)) gsi += gy * (double)f;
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
    const double* gy_out,
    double* g_val_buf, double* g_mass, double* g_target_density)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];
    double inv_a = (double)inv_area_cell[cell];
    double rdz   = (double)rdzw[k];
    double td    = (double)target_density[idx];
    double inv_td  = 1.0 / td;
    double inv_td2 = inv_td * inv_td;
    double gtd_acc = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3(tr, k, cell, nlev, ncells);
        double val = (double)mass[q];
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            double sg = -(double)acoustic_sign_t[s * ncells + cell];
            val += (sg * (double)horiz_res[qe3(tr, k, edge, nlev, nedges)]) * inv_a;
        }
        val -= rdz * ((double)vert_res[qi3(tr, k + 1, cell, nlev, ncells)] - (double)vert_res[qi3(tr, k, cell, nlev, ncells)]);
        double gval = 0.0;
        bool active_pos = (fwd_output != nullptr) ? (fwd_output[q] > 0.0f) : (val / td > 0.0);
        if (active_pos) {
            double gy = gy_out[q];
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
    const float* rdzw, const double* g_val_buf, double* g_vert_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % (nlev + 1);
    int tr   = rest / (nlev + 1);
    double acc = 0.0;
    if (k < nlev) acc += (double)rdzw[k]     * g_val_buf[q3(tr, k, cell, nlev, ncells)];
    if (k > 0)    acc -= (double)rdzw[k - 1] * g_val_buf[q3(tr, k - 1, cell, nlev, ncells)];
    g_vert_res[idx] += acc;
}

extern "C" __global__ void fast_fct_finish_edge_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const double* g_val_buf, double* g_horiz_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * nedges) return;
    int edge = idx % nedges;
    int rest = idx / nedges;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        acc -= (double)acoustic_sign_t[s * ncells + c] * (double)inv_area_cell[c] * g_val_buf[q3(tr, k, c, nlev, ncells)];
    }
    g_horiz_res[idx] += acc;
}
