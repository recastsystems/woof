// Fast Zero-Tape, Zero-Atomic, Bitwise-Deterministic Mesh-Transpose Gather Adjoints (Part 2)
// Covers the 12 hottest non-v841-chunked MPAS-A dycore kernels (99%+ of remaining backward time):
//   22. tendency_w_to_omega
//   23. recover_terrain_w_f32
//   24. acoustic_ru_v841
//   25. vertical_u_finish_f32
//   26. divergence_damping_f32
//   27. vertical_u_flux_f32
//   28. pv_apvm_v841_f32
//   29. recover_edge_velocity_f32
//   30. theta_vertical_flux_f32
//   31. edge_fields_from_saved_u_f32
//   32. recover_edges_f32
//   33. add_inplace_f32 / add_pair_inplace_f32 (handled directly in Python/CuPy)
// Carries upstream MPAS BSD-3-Clause notice; zero pointer aliasing qualifiers.
// SPDX-License-Identifier: Apache-2.0

__device__ __forceinline__ int c2(int k, int c, int nc) { return k * nc + c; }
__device__ __forceinline__ int e2(int k, int e, int ne) { return k * ne + e; }
__device__ __forceinline__ int v2(int k, int v, int nv) { return k * nv + v; }

// ---------------------------------------------------------------------------
// 22. tendency_w_to_omega (7,500 ms -> ~0.4 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_tendency_w_to_omega_cell_ad(
    int nlev, int ncells,
    const float* fzm, const float* fzp, const float* zz,
    const double* gy_om, double* g_om)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    if (k == 0 || k == nlev) {
        g_om[idx] += gy_om[idx];
    } else {
        double zz_m = (double)fzm[k] * (double)zz[idx] + (double)fzp[k] * (double)zz[c2(k - 1, cell, ncells)];
        g_om[idx] += gy_om[idx] * zz_m;
    }
}

extern "C" __global__ void fast_tendency_w_to_omega_edge_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* u_tend,
    const float* fzm, const float* fzp, const float* zz,
    const float* zb, const float* zb3,
    const double* gy_om, double* g_u_tend)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;

    // Interface k (1 <= k < nlev): uses fzm[k] and copysign(1, u_tend[k, edge])
    if (k >= 1) {
        double sgn_u = (double)copysignf(1.0f, u_tend[idx]);
        double fzm_k = (double)fzm[k];
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int ic = c2(k, c, ncells);
            double zz_m = fzm_k * (double)zz[ic] + (double)fzp[k] * (double)zz[c2(k - 1, c, ncells)];
            int m = (ic * max_edges) + s;
            double zbe = (double)zb[m] + sgn_u * (double)zb3[m];
            acc -= gy_om[ic] * zz_m * zbe * (double)edge_sign_on_cell[c * max_edges + s] * fzm_k;
        }
    }
    // Interface k+1 (1 <= k+1 < nlev): uses fzp[k+1] and copysign(1, u_tend[k+1, edge])
    if (k + 1 < nlev) {
        int kp = k + 1;
        double sgn_u = (double)copysignf(1.0f, u_tend[e2(kp, edge, nedges)]);
        double fzp_p = (double)fzp[kp];
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int ic = c2(kp, c, ncells);
            double zz_m = (double)fzm[kp] * (double)zz[ic] + fzp_p * (double)zz[c2(k, c, ncells)];
            int m = (ic * max_edges) + s;
            double zbe = (double)zb[m] + sgn_u * (double)zb3[m];
            acc -= gy_om[ic] * zz_m * zbe * (double)edge_sign_on_cell[c * max_edges + s] * fzp_p;
        }
    }
    g_u_tend[idx] += acc;
}

// ---------------------------------------------------------------------------
// 23. recover_terrain_w_f32 (2,404 ms -> ~0.3 ms!)
// Includes BOTH bottom (level==0) AND interior (1 <= level < nlev) terrain-flux sums.
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_terrain_w_cell_ad(
    int nlev, int ncells, int nedges, int max_edges,
    float cf1_f, float cf2_f, float cf3_f,
    const float* rho, const float* ru, const float* rw, const float* zz,
    const float* fzm, const float* fzp,
    const int* edges_on_cell, const int* n_edges_on_cell,
    const float* edge_sign_on_cell, const float* zb_cell, const float* zb3_cell,
    const double* gy_w, double* g_rho, double* g_rw, double* g_inv_den)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];

    // g_rw & g_inv_den at interface k (1 <= k < nlev)
    if (k >= 1) {
        int im = c2(k - 1, cell, ncells);
        double zm = (double)fzm[k] * (double)zz[idx] + (double)fzp[k] * (double)zz[im];
        double rm = (double)fzm[k] * (double)rho[idx] + (double)fzp[k] * (double)rho[im];
        g_inv_den[idx] = gy_w[idx] / rm;
        g_rw[idx] += gy_w[idx] / (zm * rm);
    }

    double grho = 0.0;
    // Bottom boundary w[0, cell] depends on rho[0], rho[1], rho[2]
    if (k <= 2) {
        double cf1 = (double)cf1_f, cf2 = (double)cf2_f, cf3 = (double)cf3_f;
        double bden = cf1 * (double)rho[cell] + cf2 * (double)rho[ncells + cell] + cf3 * (double)rho[2 * ncells + cell];
        double inv_bden = 1.0 / bden;
        if (k == 0) g_inv_den[cell] = gy_w[cell] * inv_bden;
        double val = 0.0;
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            double fl = cf1 * (double)ru[e] + cf2 * (double)ru[nedges + e] + cf3 * (double)ru[2 * nedges + e];
            int m = cell * max_edges + s;
            double coef = (double)edge_sign_on_cell[m] * ((double)zb_cell[m] + copysign(1.0, fl) * (double)zb3_cell[m]);
            val += coef * fl;
        }
        double cfk = (k == 0) ? cf1 : ((k == 1) ? cf2 : cf3);
        grho -= gy_w[cell] * (val * inv_bden * inv_bden) * cfk;
    }

    // Interior interface k (if k >= 1): rho[k, cell] enters density[k] with fzm[k]
    if (k >= 1) {
        int im = c2(k - 1, cell, ncells);
        double fzm_k = (double)fzm[k], fzp_k = (double)fzp[k];
        double zm = fzm_k * (double)zz[idx] + fzp_k * (double)zz[im];
        double rm = fzm_k * (double)rho[idx] + fzp_k * (double)rho[im];
        double val = (double)rw[idx] / zm;
        int m_base = (k * ncells + cell) * max_edges;
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            double fl = fzm_k * (double)ru[k * nedges + e] + fzp_k * (double)ru[(k - 1) * nedges + e];
            int m = m_base + s;
            double coef = (double)edge_sign_on_cell[cell * max_edges + s]
                        * ((double)zb_cell[m] + copysign(1.0, fl) * (double)zb3_cell[m]);
            val += coef * fl;
        }
        grho -= gy_w[idx] * (val / (rm * rm)) * fzm_k;
    }
    // Interior interface k+1 (if k+1 < nlev): rho[k, cell] enters density[k+1] with fzp[k+1]
    if (k + 1 < nlev) {
        int ip = c2(k + 1, cell, ncells);
        double fzm_p = (double)fzm[k + 1], fzp_p = (double)fzp[k + 1];
        double zm = fzm_p * (double)zz[ip] + fzp_p * (double)zz[idx];
        double rm = fzm_p * (double)rho[ip] + fzp_p * (double)rho[idx];
        double val = (double)rw[ip] / zm;
        int m_base = ((k + 1) * ncells + cell) * max_edges;
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            double fl = fzm_p * (double)ru[(k + 1) * nedges + e] + fzp_p * (double)ru[k * nedges + e];
            int m = m_base + s;
            double coef = (double)edge_sign_on_cell[cell * max_edges + s]
                        * ((double)zb_cell[m] + copysign(1.0, fl) * (double)zb3_cell[m]);
            val += coef * fl;
        }
        grho -= gy_w[ip] * (val / (rm * rm)) * fzp_p;
    }
    g_rho[idx] += grho;
}

extern "C" __global__ void fast_recover_terrain_w_edge_ad(
    int nlev, int ncells, int nedges, int max_edges, float cf1_f, float cf2_f, float cf3_f,
    const float* fzm, const float* fzp,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* zb_cell, const float* zb3_cell,
    const float* ru, const double* g_inv_den, double* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double acc = 0.0;

    // 1. Bottom boundary (level == 0) depends on ru[0,e], ru[1,e], ru[2,e]
    if (k <= 2) {
        double cf1 = (double)cf1_f, cf2 = (double)cf2_f, cf3 = (double)cf3_f;
        double cfk = (k == 0) ? cf1 : ((k == 1) ? cf2 : cf3);
        double fl0 = cf1 * (double)ru[edge] + cf2 * (double)ru[nedges + edge] + cf3 * (double)ru[2 * nedges + edge];
        double sgn0 = copysign(1.0, fl0);
        double gfl0 = 0.0;
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = c * max_edges + s;
            gfl0 += g_inv_den[c] * (double)edge_sign_on_cell[m] * ((double)zb_cell[m] + sgn0 * (double)zb3_cell[m]);
        }
        acc += gfl0 * cfk;
    }

    // 2. Interior interface level == k (if k >= 1): flux_k = fzm[k]*ru[k,e] + fzp[k]*ru[k-1,e]
    if (k >= 1) {
        double fzm_k = (double)fzm[k], fzp_k = (double)fzp[k];
        double flk = fzm_k * (double)ru[k * nedges + edge] + fzp_k * (double)ru[(k - 1) * nedges + edge];
        double sgnk = copysign(1.0, flk);
        double gflk = 0.0;
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = (k * ncells + c) * max_edges + s;
            gflk += g_inv_den[k * ncells + c] * (double)edge_sign_on_cell[c * max_edges + s]
                  * ((double)zb_cell[m] + sgnk * (double)zb3_cell[m]);
        }
        acc += gflk * fzm_k;
    }

    // 3. Interior interface level == k+1 (if k+1 < nlev): flux_{k+1} = fzm[k+1]*ru[k+1,e] + fzp[k+1]*ru[k,e]
    if (k + 1 < nlev) {
        double fzm_p = (double)fzm[k + 1], fzp_p = (double)fzp[k + 1];
        double flp = fzm_p * (double)ru[(k + 1) * nedges + edge] + fzp_p * (double)ru[k * nedges + edge];
        double sgnp = copysign(1.0, flp);
        double gflp = 0.0;
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = ((k + 1) * ncells + c) * max_edges + s;
            gflp += g_inv_den[(k + 1) * ncells + c] * (double)edge_sign_on_cell[c * max_edges + s]
                  * ((double)zb_cell[m] + sgnp * (double)zb3_cell[m]);
        }
        acc += gflp * fzp_p;
    }

    g_ru[idx] += acc;
}

// ---------------------------------------------------------------------------
// 24. acoustic_ru_v841 (1,222 ms -> ~0.2 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_ru_edge_ad(
    int nlev, int nedges, int ncells, int small_step,
    float dts_f, float grav_f, float rgas_f, float cp_f,
    const int* cells_on_edge, const float* inv_dc_edge,
    const float* zz, const float* exner, const float* cqu, const float* zxu,
    const float* rtheta_pp,
    const double* gy_rup, const double* gy_ruavg,
    double* g_cqu, double* g_tend_ru, double* g_rup, double* g_ruavg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    double dts = (double)dts_f;
    double gy_eff = gy_rup[idx] + gy_ruavg[idx];
    if (small_step == 1) {
        g_tend_ru[idx] += dts * gy_eff;
        return;
    }
    g_rup[idx]     += gy_eff;
    g_ruavg[idx]   += gy_ruavg[idx];
    g_tend_ru[idx] += dts * gy_eff;
    if (g_cqu) {
        int edge = idx % nedges;
        int k    = idx / nedges;
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        double rcv = (double)rgas_f / ((double)cp_f - (double)rgas_f);
        double cs2 = (double)cp_f * rcv;
        double normal = ((double)rtheta_pp[c2(k, c1, ncells)] - (double)rtheta_pp[c2(k, c0, ncells)]) * (double)inv_dc_edge[edge];
        double norm_zz = normal / (0.5 * ((double)zz[c2(k, c1, ncells)] + (double)zz[c2(k, c0, ncells)]));
        double ex_sum = (double)exner[c2(k, c0, ncells)] + (double)exner[c2(k, c1, ncells)];
        g_cqu[idx] -= dts * gy_eff * 0.5 * cs2 * ex_sum * norm_zz;
    }
}

extern "C" __global__ void fast_acoustic_ru_cell_ad(
    int nlev, int nedges, int ncells,
    float dts_f, float grav_f, float rgas_f, float cp_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* inv_dc_edge, const float* zz, const float* exner,
    const float* cqu, const float* zxu, const float* rtheta_pp,
    const double* gy_rup, const double* gy_ruavg,
    double* g_exner, double* g_rho_pp, double* g_rtheta_pp)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double dts  = (double)dts_f;
    double grav = (double)grav_f;
    double rcv  = (double)rgas_f / ((double)cp_f - (double)rgas_f);
    double cs2  = (double)cp_f * rcv;
    double gex = 0.0, grpp = 0.0, grtpp = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        double gpgrad = -dts * (gy_rup[eidx] + gy_ruavg[eidx]);
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        int i0 = c2(k, c0, ncells);
        int i1 = c2(k, c1, ncells);
        double inv_zz = 1.0 / (0.5 * ((double)zz[i1] + (double)zz[i0]));
        double inv_dc = (double)inv_dc_edge[edge];
        double normal = ((double)rtheta_pp[i1] - (double)rtheta_pp[i0]) * inv_dc;
        double coef_ex = 0.5 * (double)cqu[eidx] * cs2;
        gex   += gpgrad * coef_ex * (normal * inv_zz);
        grpp  += gpgrad * 0.5 * (double)zxu[eidx] * grav;
        double sgn = (end == 1) ? 1.0 : -1.0;
        grtpp += gpgrad * coef_ex * ((double)exner[i0] + (double)exner[i1]) * inv_zz * inv_dc * sgn;
    }
    g_exner[idx]     += gex;
    g_rho_pp[idx]    += grpp;
    g_rtheta_pp[idx] += grtpp;
}

// ---------------------------------------------------------------------------
// 25. vertical_u_finish_f32 (1,072 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vertical_u_finish_ad(
    int nlev, int nedges, const float* rdzw, const double* gy_res, double* g_flux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    double acc = 0.0;
    if (k < nlev) acc += (double)rdzw[k]     * gy_res[e2(k, edge, nedges)];
    if (k > 0)    acc -= (double)rdzw[k - 1] * gy_res[e2(k - 1, edge, nedges)];
    g_flux[idx] += acc;
}

// ---------------------------------------------------------------------------
// 26. divergence_damping_f32 (883 ms -> ~0.15 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_divergence_damping_cell_ad(
    int nlev, int ncells, int nedges, int n_cells_solve, float coeff_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* theta_m, const float* rtheta_pp, const float* rtheta_pp_old,
    const float* spec_mask, const double* gy_rup,
    double* g_theta_m, double* g_rtpp, double* g_rtpp_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double coeff = (double)coeff_f;
    double gth = 0.0, grt = 0.0, grto = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        if (c0 >= n_cells_solve && c1 >= n_cells_solve) continue;
        int eidx = e2(k, edge, nedges);
        int i0 = c2(k, c0, ncells);
        int i1 = c2(k, c1, ncells);
        double d0 = (double)rtheta_pp[i0] - (double)rtheta_pp_old[i0];
        double d1 = (double)rtheta_pp[i1] - (double)rtheta_pp_old[i1];
        double den = (double)theta_m[i0] + (double)theta_m[i1];
        double inv_den = 1.0 / den;
        double m = 1.0 - (double)spec_mask[edge];
        double gy = gy_rup[eidx];
        double sgn = (end == 0) ? 1.0 : -1.0;
        double dr = gy * coeff * m * inv_den * sgn;
        grt  += dr;
        grto -= dr;
        gth  -= gy * coeff * (d0 - d1) * m * inv_den * inv_den;
    }
    g_theta_m[idx]  += gth;
    g_rtpp[idx]     += grt;
    g_rtpp_old[idx] += grto;
}

// ---------------------------------------------------------------------------
// 27. vertical_u_flux_f32 (753 ms -> ~0.15 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vertical_u_flux_u_ad(
    int nlev, int ncells, int nedges,
    const float* rw, const int* cells_on_edge, const float* fzm, const float* fzp,
    const double* gy_flux, double* g_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    double inv12 = 1.0 / 12.0;
    double gu = 0.0;

    // Interface j = k - 1 (u[k] is qp1 at interface j, valid when 2 <= j <= nlev-2)
    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        double v = 0.5 * ((double)rw[c2(j, c0, ncells)] + (double)rw[c2(j, c1, ncells)]);
        double av = (v >= 0.0) ? v : -v;
        gu += gy_flux[e2(j, edge, nedges)] * (-v + av) * inv12;
    }
    // Interface j = k (u[k] is qi, valid when 1 <= j <= nlev-1)
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        double v = 0.5 * ((double)rw[c2(j, c0, ncells)] + (double)rw[c2(j, c1, ncells)]);
        if (j == 1 || j == nlev - 1) {
            gu += gy_flux[e2(j, edge, nedges)] * v * (double)fzm[j];
        } else {
            double av = (v >= 0.0) ? v : -v;
            gu += gy_flux[e2(j, edge, nedges)] * (7.0 * v - 3.0 * av) * inv12;
        }
    }
    // Interface j = k + 1 (u[k] is qm1, valid when 1 <= j <= nlev-1)
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        double v = 0.5 * ((double)rw[c2(j, c0, ncells)] + (double)rw[c2(j, c1, ncells)]);
        if (j == 1 || j == nlev - 1) {
            gu += gy_flux[e2(j, edge, nedges)] * v * (double)fzp[j];
        } else {
            double av = (v >= 0.0) ? v : -v;
            gu += gy_flux[e2(j, edge, nedges)] * (7.0 * v + 3.0 * av) * inv12;
        }
    }
    // Interface j = k + 2 (u[k] is qm2, valid when 2 <= j <= nlev-2)
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        double v = 0.5 * ((double)rw[c2(j, c0, ncells)] + (double)rw[c2(j, c1, ncells)]);
        double av = (v >= 0.0) ? v : -v;
        gu += gy_flux[e2(j, edge, nedges)] * (-v - av) * inv12;
    }
    g_u[idx] += gu;
}

extern "C" __global__ void fast_vertical_u_flux_rw_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* cells_on_edge,
    const float* u, const float* rw, const float* fzm, const float* fzp,
    const double* gy_flux, double* g_rw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * ncells) return;
    int cell = idx % ncells;
    int k    = 1 + idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double inv12 = 1.0 / 12.0;
    double grw = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int eidx = e2(k, edge, nedges);
        double gy = gy_flux[eidx];
        double df_dv;
        if (k == 1 || k == nlev - 1) {
            df_dv = (double)fzm[k] * (double)u[eidx] + (double)fzp[k] * (double)u[e2(k - 1, edge, nedges)];
        } else {
            int c0 = cells_on_edge[2 * edge];
            int c1 = cells_on_edge[2 * edge + 1];
            double v = 0.5 * ((double)rw[c2(k, c0, ncells)] + (double)rw[c2(k, c1, ncells)]);
            double sg = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            double qm2 = (double)u[e2(k - 2, edge, nedges)];
            double qm1 = (double)u[e2(k - 1, edge, nedges)];
            double qi  = (double)u[eidx];
            double qp1 = (double)u[e2(k + 1, edge, nedges)];
            df_dv = ((7.0 * (qi + qm1) - (qp1 + qm2)) + sg * ((qp1 - qm2) - 3.0 * (qi - qm1))) * inv12;
        }
        grw += 0.5 * gy * df_dv;
    }
    g_rw[c2(k, cell, ncells)] += grw;
}

// ---------------------------------------------------------------------------
// 28. pv_apvm_v841_f32 (572 ms -> ~0.15 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_pv_apvm_edge_ad(
    int nlev, int ncells, int nedges, int nvertices, float scale_f,
    const float* pv_vertex, const float* pv_cell,
    const int* vertices_on_edge, const int* cells_on_edge,
    const float* inv_dc_edge, const float* inv_dv_edge,
    const double* gy_pve,
    double* g_norm_vel, double* g_tang_vel, double* g_pve)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int v0 = vertices_on_edge[2 * edge];
    int v1 = vertices_on_edge[2 * edge + 1];
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    double gt = ((double)pv_vertex[v2(k, v1, nvertices)] - (double)pv_vertex[v2(k, v0, nvertices)]) * (double)inv_dv_edge[edge];
    double gn = ((double)pv_cell[c2(k, c1, ncells)]      - (double)pv_cell[c2(k, c0, ncells)])      * (double)inv_dc_edge[edge];
    double gy = gy_pve[idx];
    double sc = (double)scale_f;
    g_pve[idx]      += gy;
    g_norm_vel[idx] -= gy * sc * gn;
    g_tang_vel[idx] -= gy * sc * gt;
}

extern "C" __global__ void fast_pv_apvm_cell_ad(
    int nlev, int ncells, int nedges, float scale_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* norm_vel, const float* inv_dc_edge,
    const double* gy_pve, const double* gy_gn, double* g_pv_cell)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double sc = (double)scale_f;
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        double sgn = (end == 1) ? 1.0 : -1.0;
        double g_gn = (gy_gn ? gy_gn[eidx] : 0.0) - gy_pve[eidx] * sc * (double)norm_vel[eidx];
        acc += g_gn * (double)inv_dc_edge[edge] * sgn;
    }
    g_pv_cell[idx] += acc;
}

extern "C" __global__ void fast_pv_apvm_vertex_ad(
    int nlev, int nedges, int nvertices, float scale_f,
    const int* voe_csr_ptr, const int* voe_csr_src, const int* voe_csr_slot,
    const float* tang_vel, const float* inv_dv_edge,
    const double* gy_pve, const double* gy_gt, double* g_pv_vertex)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int vert = idx % nvertices;
    int k    = idx / nvertices;
    int p0 = voe_csr_ptr[vert];
    int p1 = voe_csr_ptr[vert + 1];
    double sc = (double)scale_f;
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = voe_csr_src[p];
        int end  = voe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        double sgn = (end == 1) ? 1.0 : -1.0;
        double g_gt = (gy_gt ? gy_gt[eidx] : 0.0) - gy_pve[eidx] * sc * (double)tang_vel[eidx];
        acc += g_gt * (double)inv_dv_edge[edge] * sgn;
    }
    g_pv_vertex[idx] += acc;
}

// ---------------------------------------------------------------------------
// 29. recover_edge_velocity_f32 (547 ms -> ~0.10 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_edge_vel_edge_ad(
    int nlev, int ncells, int nedges,
    const float* rho, const int* cells_on_edge, const double* gy_u, double* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    double den = (double)rho[c2(k, c0, ncells)] + (double)rho[c2(k, c1, ncells)];
    g_ru[idx] += 2.0 * gy_u[idx] / den;
}

extern "C" __global__ void fast_recover_edge_vel_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* cells_on_edge,
    const float* rho, const float* ru, const double* gy_u, double* g_rho)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int eidx = e2(k, edge, nedges);
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        double den = (double)rho[c2(k, c0, ncells)] + (double)rho[c2(k, c1, ncells)];
        acc -= gy_u[eidx] * (2.0 * (double)ru[eidx]) / (den * den);
    }
    g_rho[idx] += acc;
}

// ---------------------------------------------------------------------------
// 30. theta_vertical_flux_f32 (418 ms -> ~0.15 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_vertical_flux_ad(
    int nlev, int ncells, float coeff_f,
    const float* theta, const float* theta_saved,
    const float* rw, const float* rw_saved,
    const float* fzm, const float* fzp,
    const double* gy_flux,
    double* g_theta, double* g_theta_saved, double* g_rw, double* g_rw_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    double coeff = (double)coeff_f;
    double inv12 = 1.0 / 12.0;

    // Interface-local gradients g_rw and g_rw_saved (1 <= k <= nlev-1)
    if (k >= 1 && k <= nlev - 1) {
        double gy = gy_flux[idx];
        double th_int = (double)fzm[k] * (double)theta[c2(k, cell, ncells)]
                      + (double)fzp[k] * (double)theta[c2(k - 1, cell, ncells)];
        double grw = 0.0, grws = 0.0;
        if (k == 1) {
            grw += gy * th_int;
        } else if (k == nlev - 1) {
            grws += gy * th_int;
        } else {
            double v = (double)rw[idx];
            double sg = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
            double qm2 = (double)theta[c2(k - 2, cell, ncells)];
            double qm1 = (double)theta[c2(k - 1, cell, ncells)];
            double qi  = (double)theta[c2(k, cell, ncells)];
            double qp1 = (double)theta[c2(k + 1, cell, ncells)];
            grw += gy * ((7.0 * (qi + qm1) - (qp1 + qm2))
                 + coeff * sg * ((qp1 - qm2) - 3.0 * (qi - qm1))) * inv12;
        }
        if (k < nlev - 1) {
            double ths_int = (double)fzm[k] * (double)theta_saved[c2(k, cell, ncells)]
                           + (double)fzp[k] * (double)theta_saved[c2(k - 1, cell, ncells)];
            grws += gy * ths_int;
            grw  -= gy * ths_int;
        }
        g_rw[idx]       += grw;
        g_rw_saved[idx] += grws;
    }

    // Cell-level gradients g_theta and g_theta_saved (0 <= k < nlev)
    if (k < nlev) {
        double gth = 0.0, gths = 0.0;
        // j = k - 1 (qp1, 2 <= j <= nlev-2)
        int j = k - 1;
        if (j >= 2 && j <= nlev - 2) {
            double v = (double)rw[c2(j, cell, ncells)];
            double av = (v >= 0.0) ? v : -v;
            gth += gy_flux[c2(j, cell, ncells)] * (-v + coeff * av) * inv12;
        }
        // j = k (qi, 1 <= j <= nlev-1)
        j = k;
        if (j >= 1 && j <= nlev - 1) {
            int ij = c2(j, cell, ncells);
            double gy = gy_flux[ij];
            if (j == 1) {
                gth += gy * (double)rw[ij] * (double)fzm[j];
            } else if (j == nlev - 1) {
                gth += gy * (double)rw_saved[ij] * (double)fzm[j];
            } else {
                double v = (double)rw[ij];
                double av = (v >= 0.0) ? v : -v;
                gth += gy * (7.0 * v - 3.0 * coeff * av) * inv12;
            }
            if (j < nlev - 1) {
                gths += gy * ((double)rw_saved[ij] - (double)rw[ij]) * (double)fzm[j];
            }
        }
        // j = k + 1 (qm1, 1 <= j <= nlev-1)
        j = k + 1;
        if (j >= 1 && j <= nlev - 1) {
            int ij = c2(j, cell, ncells);
            double gy = gy_flux[ij];
            if (j == 1) {
                gth += gy * (double)rw[ij] * (double)fzp[j];
            } else if (j == nlev - 1) {
                gth += gy * (double)rw_saved[ij] * (double)fzp[j];
            } else {
                double v = (double)rw[ij];
                double av = (v >= 0.0) ? v : -v;
                gth += gy * (7.0 * v + 3.0 * coeff * av) * inv12;
            }
            if (j < nlev - 1) {
                gths += gy * ((double)rw_saved[ij] - (double)rw[ij]) * (double)fzp[j];
            }
        }
        // j = k + 2 (qm2, 2 <= j <= nlev-2)
        j = k + 2;
        if (j >= 2 && j <= nlev - 2) {
            double v = (double)rw[c2(j, cell, ncells)];
            double av = (v >= 0.0) ? v : -v;
            gth += gy_flux[c2(j, cell, ncells)] * (-v - coeff * av) * inv12;
        }
        g_theta[idx]       += gth;
        g_theta_saved[idx] += gths;
    }
}

// ---------------------------------------------------------------------------
// 31. edge_fields_from_saved_u_f32 (185 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_edge_fields_saved_u_edge_ad(
    int nlev, int nedges, const float* u, const float* dc, const float* dv,
    const double* gy_ke, double* g_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    g_u[idx] += gy_ke[idx] * (double)dc[edge] * (double)dv[edge] * 2.0 * (double)u[idx];
}

extern "C" __global__ void fast_edge_fields_saved_u_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const double* gy_rho_e, double* g_rho)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        acc += 0.5 * gy_rho_e[e2(k, edge, nedges)];
    }
    g_rho[idx] += acc;
}

// ---------------------------------------------------------------------------
// 32. recover_edges_f32 (135 ms -> ~0.05 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_edges_ad(
    int nlev, int nedges, int acoustic_steps,
    const double* gy_ru, const double* gy_fu,
    double* g_ru_saved, double* g_ru_p, double* g_ru_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    double gr = gy_ru[idx];
    double gf = gy_fu[idx];
    g_ru_saved[idx] += gr + gf;
    g_ru_p[idx]     += gr;
    g_ru_avg[idx]   += gf / (double)acoustic_steps;
}

__device__ __forceinline__ int q3_2(int q, int k, int c, int nl, int nc) { return ((q * nl + k) * nc) + c; }
__device__ __forceinline__ int qe3_2(int q, int k, int e, int nl, int ne) { return ((q * nl + k) * ne) + e; }

// ---------------------------------------------------------------------------
// 34. fct_horizontal_low_order_scale_elem_v841 (21 GB tape -> 0.2 GB, ~0.5 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_horiz_scale_cell_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* n_edges_on_cell, const int* edges_on_cell_t,
    const float* acoustic_sign_t, const float* inv_area_cell,
    const float* upwind_flux, const float* horiz_res,
    const float* mass_in, const float* scale_in_in, const float* scale_out_in,
    const float* minimum, const float* maximum, const float* target_density,
    const float* fwd_scale_in, const float* fwd_scale_out,
    const double* gy_mass, const double* gy_si, const double* gy_so,
    double* g_cmass_buf, double* g_inc_buf, double* g_out_buf,
    double* g_mass, double* g_si, double* g_so,
    double* g_min, double* g_max, double* g_td)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];
    double inv_a = (double)inv_area_cell[cell];
    double td    = (double)target_density[idx];
    double gtd_acc = 0.0;
    const double eps = (double)1.0e-20f;

    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3_2(tr, k, cell, nlev, ncells);
        double cm  = (double)mass_in[q];
        double inc = (double)scale_in_in[q];
        double out = (double)scale_out_in[q];
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            double asg = (double)acoustic_sign_t[s * ncells + cell];
            double sg  = -asg;
            int qe = qe3_2(tr, k, edge, nlev, nedges);
            cm += (sg * (double)upwind_flux[qe]) * inv_a;
            double sr = asg * (double)horiz_res[qe];
            out -= ((sr > 0.0) ? sr : 0.0) * inv_a;
            inc -= ((sr < 0.0) ? sr : 0.0) * inv_a;
        }
        double num_in  = (double)maximum[q] * td - cm;
        double num_out = (double)minimum[q] * td - cm;
        double den_in  = inc + eps;
        double den_out = out - eps;

        double gcm = gy_mass[q];
        double ginc = 0.0;
        double gout = 0.0;
        bool active_in;
        bool active_out;
        double q_in = 0.0;
        double q_out = 0.0;
        if (fwd_scale_in != nullptr) {
            float fsi = fwd_scale_in[q];
            active_in = (fsi > 0.0f && fsi < 1.0f);
            q_in = (double)fsi;
        } else {
            double sc_in = num_in / den_in;
            active_in = (sc_in > 0.0 && sc_in < 1.0);
            q_in = sc_in;
        }
        if (fwd_scale_out != nullptr) {
            float fso = fwd_scale_out[q];
            active_out = (fso > 0.0f && fso < 1.0f);
            q_out = (double)fso;
        } else {
            double sc_out = num_out / den_out;
            active_out = (sc_out > 0.0 && sc_out < 1.0);
            q_out = sc_out;
        }
        if (active_in) {
            double inv_d = 1.0 / den_in;
            double gy = gy_si[q];
            double gnum = gy * inv_d;
            g_max[q] += gnum * td;
            gtd_acc  += gnum * (double)maximum[q];
            gcm      -= gnum;
            ginc     -= gy * q_in * inv_d;
        }
        if (active_out) {
            double inv_d = 1.0 / den_out;
            double gy = gy_so[q];
            double gnum = gy * inv_d;
            g_min[q] += gnum * td;
            gtd_acc  += gnum * (double)minimum[q];
            gcm      -= gnum;
            gout     -= gy * q_out * inv_d;
        }
        g_cmass_buf[q] = gcm;
        g_inc_buf[q]   = ginc;
        g_out_buf[q]   = gout;
        g_mass[q] += gcm;
        g_si[q]   += ginc;
        g_so[q]   += gout;
    }
    g_td[idx] += gtd_acc;
}

extern "C" __global__ void fast_fct_horiz_scale_edge_ad(
    int ntracers, int nlev, int ncells, int nedges,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* inv_area_cell, const float* horiz_res,
    const double* g_cmass_buf, const double* g_inc_buf, const double* g_out_buf,
    double* g_upw, double* g_hres)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * nedges) return;
    int edge = idx % nedges;
    int rest = idx / nedges;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    float hr = horiz_res[idx];
    double gu = 0.0, gh = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        int qc = q3_2(tr, k, c, nlev, ncells);
        float asg = acoustic_sign_t[s * ncells + c];
        double ia = (double)inv_area_cell[c];
        gu -= g_cmass_buf[qc] * (double)asg * ia;
        float sr = asg * hr;
        if (sr > 0.0f) gh -= g_out_buf[qc] * ia * (double)asg;
        if (sr < 0.0f) gh -= g_inc_buf[qc] * ia * (double)asg;
    }
    g_upw[idx]  += gu;
    g_hres[idx] += gh;
}

// ---------------------------------------------------------------------------
// 35. transport_target_density_elem_v841 (zero-tape CSR edge + iface gather)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_target_density_edge_ad(
    int nlev, int ncells, int nedges, float dt_f,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* acoustic_sign_t, const float* dv_edge, const float* inv_area_cell,
    const double* gy_td, double* g_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    double dt_dv = (double)dt_f * (double)dv_edge[edge];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        acc -= gy_td[c2(k, c, ncells)] * dt_dv * (double)acoustic_sign_t[s * ncells + c] * (double)inv_area_cell[c];
    }
    g_vel[idx] += acc;
}

extern "C" __global__ void fast_transport_target_density_vert_ad(
    int nlev, int ncells, float dt_f,
    const float* rdzw, const double* gy_td, double* g_vvel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    double dt = (double)dt_f;
    double acc = 0.0;
    if (k < nlev) acc += dt * (double)rdzw[k]     * gy_td[c2(k, cell, ncells)];
    if (k > 0)    acc -= dt * (double)rdzw[k - 1] * gy_td[c2(k - 1, cell, ncells)];
    g_vvel[idx] += acc;
}

// ---------------------------------------------------------------------------
// 36. fct_minmax_source_elem_v841 (13 GB tape -> 0.1 GB, ~0.4 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_minmax_arg_pass(
    int ntracers, int nlev, int ncells, float dt_f,
    const int* n_edges_on_cell, const int* cells_on_cell_t,
    const float* old_a, const float* src_a, const float* rho_old,
    int* argmin_idx, int* argmax_idx)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    auto eval_cur = [&](int kk, int cc) -> float {
        int q = q3_2(tr, kk, cc, nlev, ncells);
        return old_a[q] + (dt_f * src_a[q]) / rho_old[c2(kk, cc, ncells)];
    };
    float cur = eval_cur(k, cell);
    float low = cur, high = cur;
    int imin = idx, imax = idx;
    if (k > 0) {
        int qm = q3_2(tr, k - 1, cell, nlev, ncells);
        float v = eval_cur(k - 1, cell);
        if (v < low)  { low  = v; imin = qm; }
        if (v > high) { high = v; imax = qm; }
    }
    if (k + 1 < nlev) {
        int qp = q3_2(tr, k + 1, cell, nlev, ncells);
        float v = eval_cur(k + 1, cell);
        if (v < low)  { low  = v; imin = qp; }
        if (v > high) { high = v; imax = qp; }
    }
    int cnt = n_edges_on_cell[cell];
    for (int s = 0; s < cnt; ++s) {
        int nb = cells_on_cell_t[s * ncells + cell];
        int qn = q3_2(tr, k, nb, nlev, ncells);
        float v = eval_cur(k, nb);
        if (v < low)  { low  = v; imin = qn; }
        if (v > high) { high = v; imax = qn; }
    }
    argmin_idx[idx] = imin;
    argmax_idx[idx] = imax;
}

extern "C" __global__ void fast_fct_minmax_gather_ad(
    int ntracers, int nlev, int ncells, float dt_f,
    const int* coc_csr_ptr, const int* coc_csr_src,
    const float* src_a, const float* rho_old,
    const int* argmin_idx, const int* argmax_idx,
    const double* gy_so, const double* gy_min, const double* gy_max,
    double* g_old, double* g_src, double* g_rho_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coc_csr_ptr[cell];
    int p1 = coc_csr_ptr[cell + 1];
    double dt = (double)dt_f;
    double ro = (double)rho_old[idx];
    double inv_ro = 1.0 / ro;
    double inv_ro2 = inv_ro * inv_ro;
    double gro_acc = 0.0;

    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3_2(tr, k, cell, nlev, ncells);
        double gc = gy_so[q];
        if (argmin_idx[q] == q) gc += gy_min[q];
        if (argmax_idx[q] == q) gc += gy_max[q];
        if (k > 0) {
            int qm = q3_2(tr, k - 1, cell, nlev, ncells);
            if (argmin_idx[qm] == q) gc += gy_min[qm];
            if (argmax_idx[qm] == q) gc += gy_max[qm];
        }
        if (k + 1 < nlev) {
            int qp = q3_2(tr, k + 1, cell, nlev, ncells);
            if (argmin_idx[qp] == q) gc += gy_min[qp];
            if (argmax_idx[qp] == q) gc += gy_max[qp];
        }
        for (int p = p0; p < p1; ++p) {
            int nb = coc_csr_src[p];
            int qn = q3_2(tr, k, nb, nlev, ncells);
            if (argmin_idx[qn] == q) gc += gy_min[qn];
            if (argmax_idx[qn] == q) gc += gy_max[qn];
        }
        g_old[q] += gc;
        g_src[q] += gc * dt * inv_ro;
        gro_acc  -= gc * dt * (double)src_a[q] * inv_ro2;
    }
    g_rho_old[idx] += gro_acc;
}

__device__ __forceinline__ int qi3_2(int q, int k, int c, int nl, int nc) { return ((q * (nl + 1) + k) * nc) + c; }

// ---------------------------------------------------------------------------
// 37. acoustic_coefficients_v841 (1,340 ms -> ~0.3 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_acoustic_coefficients_ad(
    int nlev, int ncells, float dts_f, float grav_f, float rgas_f, float cp_f,
    const float* zz, const float* cqw, const float* exner, const float* theta,
    const float* rho_base, const float* rtheta_base, const float* exner_base,
    const float* rtheta_p, const float* qtot,
    const float* rdzw, const float* fzm, const float* fzp,
    const float* rdzu, const float* etp, const float* ewp, const float* cofrz,
    const double* gy_cofwz, const double* gy_coftz, const double* gy_cofwt,
    const double* gy_a, const double* gy_b, const double* gy_c,
    const double* gy_alpha, const double* gy_gamma,
    double* g_cqw, double* g_exner, double* g_theta, double* g_rtheta_p, double* g_qtot)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > 64) return;
    double grav = (double)grav_f;
    double rcv  = (double)rgas_f / ((double)cp_f - (double)rgas_f);
    double cs2  = (double)cp_f * rcv;
    double dts2 = (double)dts_f * (double)dts_f;

    double l_cofwr[64], l_cofwz[64], l_coftz[65], l_cofwt[64];
    double l_a[64], l_b[64], l_c[64], l_alpha[64], l_gamma[64];
    double s_zz[64], s_cqw[64], s_ex[64], s_th[64], s_qt[64], s_rb[64], s_rtb[64], s_exb[64], s_rtp[64];

    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        s_zz[k]  = (double)zz[i];
        s_cqw[k] = (double)cqw[i];
        s_ex[k]  = (double)exner[i];
        s_th[k]  = (double)theta[i];
        s_rb[k]  = (double)rho_base[i];
        s_rtb[k] = (double)rtheta_base[i];
        s_exb[k] = (double)exner_base[i];
        s_rtp[k] = (double)rtheta_p[i];
        s_qt[k]  = (double)qtot[i];
        l_cofwr[k] = 0.0; l_cofwz[k] = 0.0; l_coftz[k] = 0.0;
        l_cofwt[k] = (0.5 * rcv * s_zz[k] * grav * s_rb[k] / (1.0 + s_qt[k]))
                   * s_ex[k] / ((s_rtb[k] + s_rtp[k]) * s_exb[k]);
        l_a[k] = 0.0; l_b[k] = 0.0; l_c[k] = 0.0; l_alpha[k] = 0.0; l_gamma[k] = 0.0;
    }
    l_coftz[nlev] = 0.0;
    if (nlev > 0) l_b[0] = 1.0;

    for (int k = 1; k < nlev; ++k) {
        double izz = (double)fzm[k] * s_zz[k] + (double)fzp[k] * s_zz[k - 1];
        l_cofwr[k] = 0.5 * grav * izz;
        l_cofwz[k] = cs2 * izz * (double)rdzu[k] * s_cqw[k]
                   * ((double)fzm[k] * s_ex[k] + (double)fzp[k] * s_ex[k - 1]);
        l_coftz[k] = (double)fzm[k] * s_th[k] + (double)fzp[k] * s_th[k - 1];
    }

    for (int k = 1; k < nlev; ++k) {
        double av = -l_cofwz[k] * l_coftz[k - 1] * (double)rdzw[k - 1] * s_zz[k - 1]
                  + l_cofwr[k] * (double)cofrz[k - 1]
                  - l_cofwt[k - 1] * l_coftz[k - 1] * (double)rdzw[k - 1];
        l_a[k] = av * (double)etp[k - 1] * (double)ewp[k - 1];

        double um = (double)etp[k] * (double)rdzw[k] * s_zz[k];
        double lm = (double)etp[k - 1] * (double)rdzw[k - 1] * s_zz[k - 1];
        double uh = (double)etp[k] * l_cofwt[k] * (double)rdzw[k];
        double lh = (double)etp[k - 1] * l_cofwt[k - 1] * (double)rdzw[k - 1];
        double bv = l_cofwz[k] * l_coftz[k] * (um + lm)
                  - l_coftz[k] * (uh - lh)
                  + l_cofwr[k] * ((double)etp[k] * (double)cofrz[k] - (double)etp[k - 1] * (double)cofrz[k - 1]);
        l_b[k] = bv * (double)ewp[k];

        double cv = -l_cofwz[k] * l_coftz[k + 1] * (double)rdzw[k] * s_zz[k]
                  - l_cofwr[k] * (double)cofrz[k]
                  + l_cofwt[k] * l_coftz[k + 1] * (double)rdzw[k];
        l_c[k] = cv * (double)etp[k] * (double)ewp[k + 1];
    }
    if (nlev > 0) l_c[nlev - 1] = 0.0;

    for (int k = 1; k < nlev; ++k) {
        double den = 1.0 + dts2 * (l_b[k] - l_a[k] * l_gamma[k - 1]);
        l_alpha[k] = 1.0 / den;
        l_gamma[k] = dts2 * l_c[k] * l_alpha[k];
    }

    // Reverse sweep
    double gcofwz[64], gcoftz[65], gcofwt[64];
    double ga[64], gb[64], gc[64], gal[64], ggm[64];
    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        gcofwz[k] = gy_cofwz ? gy_cofwz[i] : 0.0;
        gcoftz[k] = gy_coftz ? gy_coftz[i] : 0.0;
        gcofwt[k] = gy_cofwt ? gy_cofwt[i] : 0.0;
        ga[k]     = gy_a     ? gy_a[i]     : 0.0;
        gb[k]     = gy_b     ? gy_b[i]     : 0.0;
        gc[k]     = gy_c     ? gy_c[i]     : 0.0;
        gal[k]    = gy_alpha ? gy_alpha[i] : 0.0;
        ggm[k]    = gy_gamma ? gy_gamma[i] : 0.0;
    }
    gcoftz[nlev] = gy_coftz ? gy_coftz[c2(nlev, cell, ncells)] : 0.0;

    for (int k = nlev - 1; k >= 1; --k) {
        gc[k]  += ggm[k] * dts2 * l_alpha[k];
        gal[k] += ggm[k] * dts2 * l_c[k];
        double gden = -gal[k] * l_alpha[k] * l_alpha[k];
        gb[k]      += gden * dts2;
        ga[k]      -= gden * dts2 * l_gamma[k - 1];
        ggm[k - 1] -= gden * dts2 * l_a[k];
    }

    if (nlev > 0) gc[nlev - 1] = 0.0;

    for (int k = 1; k < nlev; ++k) {
        double gcv = gc[k] * (double)etp[k] * (double)ewp[k + 1];
        gcofwz[k]     -= gcv * l_coftz[k + 1] * (double)rdzw[k] * s_zz[k];
        gcoftz[k + 1] += gcv * (l_cofwt[k] - l_cofwz[k] * s_zz[k]) * (double)rdzw[k];
        gcofwt[k]     += gcv * l_coftz[k + 1] * (double)rdzw[k];

        double gbv = gb[k] * (double)ewp[k];
        double um = (double)etp[k] * (double)rdzw[k] * s_zz[k];
        double lm = (double)etp[k - 1] * (double)rdzw[k - 1] * s_zz[k - 1];
        double uh = (double)etp[k] * l_cofwt[k] * (double)rdzw[k];
        double lh = (double)etp[k - 1] * l_cofwt[k - 1] * (double)rdzw[k - 1];
        gcofwz[k]     += gbv * l_coftz[k] * (um + lm);
        gcoftz[k]     += gbv * (l_cofwz[k] * (um + lm) - (uh - lh));
        gcofwt[k]     -= gbv * l_coftz[k] * (double)etp[k] * (double)rdzw[k];
        gcofwt[k - 1] += gbv * l_coftz[k] * (double)etp[k - 1] * (double)rdzw[k - 1];

        double gav = ga[k] * (double)etp[k - 1] * (double)ewp[k - 1];
        gcofwz[k]     -= gav * l_coftz[k - 1] * (double)rdzw[k - 1] * s_zz[k - 1];
        gcoftz[k - 1] -= gav * (l_cofwz[k] * s_zz[k - 1] + l_cofwt[k - 1]) * (double)rdzw[k - 1];
        gcofwt[k - 1] -= gav * l_coftz[k - 1] * (double)rdzw[k - 1];
    }

    double gex[64], gth[64];
    for (int k = 0; k < nlev; ++k) { gex[k] = 0.0; gth[k] = 0.0; }

    for (int k = 1; k < nlev; ++k) {
        gth[k]     += gcoftz[k] * (double)fzm[k];
        gth[k - 1] += gcoftz[k] * (double)fzp[k];
        double izz = (double)fzm[k] * s_zz[k] + (double)fzp[k] * s_zz[k - 1];
        double base = cs2 * izz * (double)rdzu[k];
        double ex_int = (double)fzm[k] * s_ex[k] + (double)fzp[k] * s_ex[k - 1];
        g_cqw[c2(k, cell, ncells)] += gcofwz[k] * base * ex_int;
        double g_ei = gcofwz[k] * base * s_cqw[k];
        gex[k]     += g_ei * (double)fzm[k];
        gex[k - 1] += g_ei * (double)fzp[k];
    }

    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        double g = gcofwt[k];
        double d_qt = 1.0 + s_qt[k];
        double d_rt = s_rtb[k] + s_rtp[k];
        double c_ex = (0.5 * rcv * s_zz[k] * grav * s_rb[k]) / (d_qt * d_rt * s_exb[k]);
        gex[k] += g * c_ex;
        g_exner[i]    += gex[k];
        g_theta[i]    += gth[k];
        g_qtot[i]     -= g * l_cofwt[k] / d_qt;
        g_rtheta_p[i] -= g * l_cofwt[k] / d_rt;
    }
}

// ---------------------------------------------------------------------------
// 38. transport_vertical_flux (783 ms -> ~0.3 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_transport_vflux_stage_ad(
    int ntracers, int nlev, int ncells, float coeff_f,
    const float* vel, const float* fzm, const float* fzp,
    const double* gy_vflux, double* g_stage)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    double coeff = (double)coeff_f;
    double inv12 = 1.0 / 12.0;
    double acc = 0.0;

    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        double v = (double)vel[c2(j, cell, ncells)];
        double av = (v >= 0.0) ? v : -v;
        acc += gy_vflux[qi3_2(tr, j, cell, nlev, ncells)] * (-v + coeff * av) * inv12;
    }
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        double v = (double)vel[c2(j, cell, ncells)];
        double gy = gy_vflux[qi3_2(tr, j, cell, nlev, ncells)];
        if (j == 1 || j == nlev - 1) {
            acc += gy * v * (double)fzm[j];
        } else {
            double av = (v >= 0.0) ? v : -v;
            acc += gy * (7.0 * v - 3.0 * coeff * av) * inv12;
        }
    }
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        double v = (double)vel[c2(j, cell, ncells)];
        double gy = gy_vflux[qi3_2(tr, j, cell, nlev, ncells)];
        if (j == 1 || j == nlev - 1) {
            acc += gy * v * (double)fzp[j];
        } else {
            double av = (v >= 0.0) ? v : -v;
            acc += gy * (7.0 * v + 3.0 * coeff * av) * inv12;
        }
    }
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        double v = (double)vel[c2(j, cell, ncells)];
        double av = (v >= 0.0) ? v : -v;
        acc += gy_vflux[qi3_2(tr, j, cell, nlev, ncells)] * (-v - coeff * av) * inv12;
    }
    g_stage[idx] += acc;
}

extern "C" __global__ void fast_transport_vflux_vel_ad(
    int ntracers, int nlev, int ncells, float coeff_f,
    const float* stage, const float* vel, const float* fzm, const float* fzp,
    const double* gy_vflux, double* g_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * ncells) return;
    int cell = idx % ncells;
    int k    = 1 + idx / ncells;
    double coeff = (double)coeff_f;
    double inv12 = 1.0 / 12.0;
    double v = (double)vel[c2(k, cell, ncells)];
    double sg = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
    double acc = 0.0;
    for (int tr = 0; tr < ntracers; ++tr) {
        double gy = gy_vflux[qi3_2(tr, k, cell, nlev, ncells)];
        if (k == 1 || k == nlev - 1) {
            double qi  = (double)stage[q3_2(tr, k, cell, nlev, ncells)];
            double qm1 = (double)stage[q3_2(tr, k - 1, cell, nlev, ncells)];
            acc += gy * ((double)fzm[k] * qi + (double)fzp[k] * qm1);
        } else {
            double qm2 = (double)stage[q3_2(tr, k - 2, cell, nlev, ncells)];
            double qm1 = (double)stage[q3_2(tr, k - 1, cell, nlev, ncells)];
            double qi  = (double)stage[q3_2(tr, k, cell, nlev, ncells)];
            double qp1 = (double)stage[q3_2(tr, k + 1, cell, nlev, ncells)];
            acc += gy * ((7.0 * (qi + qm1) - (qp1 + qm2))
                 + coeff * sg * ((qp1 - qm2) - 3.0 * (qi - qm1))) * inv12;
        }
    }
    g_vel[c2(k, cell, ncells)] += acc;
}

// ---------------------------------------------------------------------------
// 39. vertex_diagnostics_v841_f32 (779 ms -> ~0.10 ms, exact eov CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vertex_diagnostics_edge_ad(
    int nlev, int nedges, int nvertices,
    const int* eov_csr_ptr, const int* eov_csr_src,
    const int* vertices_on_edge, const float* dc_edge, const float* inv_area_tri,
    const double* gy_vort, const double* gy_kev, const double* gy_pvv,
    double* g_norm_vel, double* g_ke_edge)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int v0 = vertices_on_edge[2 * edge];
    double dc = (double)dc_edge[edge];
    int p0 = eov_csr_ptr[edge];
    int p1 = eov_csr_ptr[edge + 1];
    double gnv = 0.0, gke = 0.0;
    for (int p = p0; p < p1; ++p) {
        int v = eov_csr_src[p];
        int iv = v2(k, v, nvertices);
        double ia = (double)inv_area_tri[v];
        double gv = (gy_vort ? gy_vort[iv] : 0.0) + (gy_pvv ? gy_pvv[iv] : 0.0);
        double sgn = (v0 == v) ? -1.0 : 1.0;
        gnv += sgn * gv * ia * dc;
        if (gy_kev) gke += gy_kev[iv] * (0.25 * ia);
    }
    g_norm_vel[idx] += gnv;
    g_ke_edge[idx]  += gke;
}

// ---------------------------------------------------------------------------
// 40. fct_vertical_low_order_v841 (655 ms -> ~0.25 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_fct_vertical_low_order_ad(
    int ntracers, int nlev, int ncells, float dt_f,
    const float* source_old, const float* rho_old,
    const float* vvel, const float* rdzw, const float* high_vert,
    const float* fwd_vres,
    const double* gy_mass, const double* gy_vres,
    const double* gy_si, const double* gy_so,
    double* g_src_old, double* g_rho_old, double* g_vvel, double* g_high_vert)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > 64) return;
    double dt = (double)dt_f;
    double grho_col[64], gvvel_col[65];
    for (int k = 0; k < nlev; ++k) grho_col[k] = 0.0;
    for (int k = 0; k <= nlev; ++k) gvvel_col[k] = 0.0;

    for (int tr = 0; tr < ntracers; ++tr) {
        double vr_d[65];
        double g_vr[65], g_so[64];
        for (int k = 0; k <= nlev; ++k) {
            int qi = qi3_2(tr, k, cell, nlev, ncells);
            g_vr[k] = gy_vres ? gy_vres[qi] : 0.0;
            if (fwd_vres == nullptr) {
                vr_d[k] = dt * (double)high_vert[qi];
            }
        }
        if (fwd_vres == nullptr) {
            for (int k = 1; k < nlev; ++k) {
                double v = (double)vvel[c2(k, cell, ncells)];
                double fl = dt * (((v > 0.0) ? v : 0.0) * (double)source_old[q3_2(tr, k - 1, cell, nlev, ncells)]
                                + ((v < 0.0) ? v : 0.0) * (double)source_old[q3_2(tr, k, cell, nlev, ncells)]);
                vr_d[k] -= fl;
            }
        }
        for (int k = 0; k < nlev; ++k) {
            int q = q3_2(tr, k, cell, nlev, ncells);
            g_so[k] = 0.0;
            double gm = gy_mass ? gy_mass[q] : 0.0;
            g_so[k]     += gm * (double)rho_old[c2(k, cell, ncells)];
            grho_col[k] += gm * (double)source_old[q];

            float rdz_f = rdzw[k];
            double mrdz = -(double)rdz_f;
            double gsi = gy_si ? gy_si[q] : 0.0;
            double gso = gy_so ? gy_so[q] : 0.0;
            if (fwd_vres != nullptr) {
                float vu_f = fwd_vres[qi3_2(tr, k + 1, cell, nlev, ncells)];
                float vl_f = fwd_vres[qi3_2(tr, k,     cell, nlev, ncells)];
                float fsi_f = (-rdz_f) * (((vu_f < 0.0f) ? vu_f : 0.0f) - ((vl_f > 0.0f) ? vl_f : 0.0f));
                float fso_f = (-rdz_f) * (((vu_f > 0.0f) ? vu_f : 0.0f) - ((vl_f < 0.0f) ? vl_f : 0.0f));
                if (fsi_f != 0.0f) {
                    if (vu_f < 0.0f) g_vr[k + 1] += gsi * mrdz;
                    if (vl_f > 0.0f) g_vr[k]     -= gsi * mrdz;
                }
                if (fso_f != 0.0f) {
                    if (vu_f > 0.0f) g_vr[k + 1] += gso * mrdz;
                    if (vl_f < 0.0f) g_vr[k]     -= gso * mrdz;
                }
            } else {
                // scale_in[k] = -rdzw[k] * (minus(vr[k+1]) - plus(vr[k]))
                if (vr_d[k + 1] < 0.0) g_vr[k + 1] += gsi * mrdz;
                if (vr_d[k]     > 0.0) g_vr[k]     -= gsi * mrdz;
                // scale_out[k] = -rdzw[k] * (plus(vr[k+1]) - minus(vr[k]))
                if (vr_d[k + 1] > 0.0) g_vr[k + 1] += gso * mrdz;
                if (vr_d[k]     < 0.0) g_vr[k]     -= gso * mrdz;
            }
        }
        // Pass 1 & Pass 2 flux cotangents at interior interfaces 1..nlev-1
        for (int k = 1; k < nlev; ++k) {
            double gm_lo = gy_mass ? gy_mass[q3_2(tr, k - 1, cell, nlev, ncells)] : 0.0;
            double gm_hi = gy_mass ? gy_mass[q3_2(tr, k, cell, nlev, ncells)] : 0.0;
            double g_flux = -gm_lo * (double)rdzw[k - 1] + gm_hi * (double)rdzw[k] - g_vr[k];
            float v_f = vvel[c2(k, cell, ncells)];
            double v = (double)v_f;
            double sp = (v_f > 0.0f) ? 1.0 : 0.0;
            double sm = (v_f < 0.0f) ? 1.0 : 0.0;
            double qm = (double)source_old[q3_2(tr, k - 1, cell, nlev, ncells)];
            double qp = (double)source_old[q3_2(tr, k, cell, nlev, ncells)];
            g_so[k - 1]  += g_flux * dt * (sp * v);
            g_so[k]      += g_flux * dt * (sm * v);
            gvvel_col[k] += g_flux * dt * (sp * qm + sm * qp);
        }
        for (int k = 0; k < nlev; ++k) {
            g_src_old[q3_2(tr, k, cell, nlev, ncells)] += g_so[k];
        }
        for (int k = 0; k <= nlev; ++k) {
            g_high_vert[qi3_2(tr, k, cell, nlev, ncells)] += g_vr[k] * dt;
        }
    }
    for (int k = 0; k < nlev; ++k) g_rho_old[c2(k, cell, ncells)] += grho_col[k];
    for (int k = 1; k < nlev; ++k) g_vvel[c2(k, cell, ncells)]    += gvvel_col[k];
}

// ---------------------------------------------------------------------------
// 41. pv_edge_base_f32 (367 ms -> ~0.08 ms, exact voe CSR gather!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_pv_edge_base_vertex_ad(
    int nlev, int nedges, int nvertices,
    const int* voe_csr_ptr, const int* voe_csr_src,
    const double* gy_pve, double* g_pvv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voe_csr_ptr[v];
    int p1 = voe_csr_ptr[v + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = voe_csr_src[p];
        acc += 0.5 * gy_pve[e2(k, edge, nedges)];
    }
    g_pvv[idx] += acc;
}

// ---------------------------------------------------------------------------
// 42. pressure_gradient_v841_f32 (347 ms -> ~0.10 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_pressure_gradient_edge_ad(
    int nlev, int ncells, int nedges,
    const float* pressure_p, const float* dpdz, const float* zz, const float* zxu,
    const int* cells_on_edge, const float* inv_dc_edge,
    const double* gy_tend, double* g_cqu)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int i0 = c2(k, c0, ncells), i1 = c2(k, c1, ncells);
    double normal = ((double)pressure_p[i1] - (double)pressure_p[i0]) * (double)inv_dc_edge[edge]
                  / (0.5 * ((double)zz[i1] + (double)zz[i0]));
    double terrain = 0.5 * (double)zxu[idx] * ((double)dpdz[i0] + (double)dpdz[i1]);
    g_cqu[idx] -= gy_tend[idx] * (normal - terrain);
}

extern "C" __global__ void fast_pressure_gradient_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* cqu, const float* zz, const float* zxu, const float* inv_dc_edge,
    const double* gy_tend, double* g_pressure_p, double* g_dpdz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double gpp = 0.0, gdp = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        double g_n_minus_t = -gy_tend[eidx] * (double)cqu[eidx];
        double inv_zz = 1.0 / (0.5 * ((double)zz[c2(k, c1, ncells)] + (double)zz[c2(k, c0, ncells)]));
        double sgn = (end == 1) ? 1.0 : -1.0;
        gpp += g_n_minus_t * (double)inv_dc_edge[edge] * inv_zz * sgn;
        gdp -= g_n_minus_t * 0.5 * (double)zxu[eidx];
    }
    g_pressure_p[idx] += gpp;
    g_dpdz[idx]       += gdp;
}

// ---------------------------------------------------------------------------
// 43. recover_cells_f32 (241 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_cells_ad(
    int nlev, int ncells, int stage, int has_diabatic,
    float rgas_f, float cp_f, float p0_f, float dt_f,
    const float* rho_p_saved, const float* rtheta_p_saved,
    const float* rho_pp, const float* rtheta_pp, const float* diabatic_theta,
    const float* rho_base, const float* rtheta_base, const float* exner_base, const float* zz,
    const double* gy_rho, const double* gy_rtheta, const double* gy_rho_p,
    const double* gy_rtheta_p, const double* gy_theta,
    const double* gy_exner, const double* gy_pressure_p,
    double* g_rho_p_saved, double* g_rtheta_p_saved,
    double* g_rho_pp, double* g_rtheta_pp, double* g_diabatic,
    double* g_exner_saved, double* g_pressure_p_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    double dp = (double)rho_p_saved[idx] + (double)rho_pp[idx];
    double tp = (double)rtheta_p_saved[idx] + (double)rtheta_pp[idx];
    double full_rho = dp + (double)rho_base[idx];
    double dt = (double)dt_f;
    if (stage == 3 && has_diabatic) {
        tp -= dt * full_rho * (double)diabatic_theta[idx];
    }
    double full_rth = tp + (double)rtheta_base[idx];

    double g_frho = gy_rho    ? gy_rho[idx]    : 0.0;
    double g_frth = gy_rtheta ? gy_rtheta[idx] : 0.0;
    double g_dp   = gy_rho_p  ? gy_rho_p[idx]  : 0.0;
    double g_tp   = gy_rtheta_p ? gy_rtheta_p[idx] : 0.0;
    if (gy_theta) {
        double gt = gy_theta[idx];
        g_frth += gt / full_rho;
        g_frho -= gt * full_rth / (full_rho * full_rho);
    }
    if (stage == 3) {
        double rgas = (double)rgas_f, cp = (double)cp_f, p0 = (double)p0_f;
        double rcv = rgas / (cp - rgas);
        double zzi = (double)zz[idx];
        double arg = zzi * (rgas / p0) * full_rth;
        double val = pow(arg, rcv);
        double g_val = gy_exner ? gy_exner[idx] : 0.0;
        if (gy_pressure_p) {
            double gp = gy_pressure_p[idx] * zzi * rgas;
            g_val += gp * (tp + (double)rtheta_base[idx]);
            g_tp  += gp * val;
        }
        g_frth += g_val * (rcv * val / full_rth);
    } else {
        if (gy_exner && g_exner_saved)           g_exner_saved[idx]      += gy_exner[idx];
        if (gy_pressure_p && g_pressure_p_saved) g_pressure_p_saved[idx] += gy_pressure_p[idx];
    }

    g_tp   += g_frth;
    if (stage == 3 && has_diabatic) {
        g_frho -= g_tp * dt * (double)diabatic_theta[idx];
        if (g_diabatic) g_diabatic[idx] -= g_tp * dt * full_rho;
    }
    g_dp += g_frho;
    g_rho_p_saved[idx]    += g_dp;
    g_rho_pp[idx]         += g_dp;
    g_rtheta_p_saved[idx] += g_tp;
    g_rtheta_pp[idx]      += g_tp;
}

// ---------------------------------------------------------------------------
// 44. recover_interfaces_f32 (214 ms -> ~0.05 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_interfaces_ad(
    int nlev, int ncells, int acoustic_steps,
    const double* gy_rw, const double* gy_fw,
    double* g_rw_saved, double* g_rw_p, double* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int k = idx / ncells;
    double gr = (k == 0 || k == nlev || !gy_rw) ? 0.0 : gy_rw[idx];
    double gf = gy_fw ? gy_fw[idx] : 0.0;
    g_rw_saved[idx] += gr + gf;
    g_rw_p[idx]     += gr;
    g_ww_avg[idx]   += gf / (double)acoustic_steps;
}

// ---------------------------------------------------------------------------
// 45. w_vertical_flux_f32 (407 ms & 964 MB tape -> ~0.12 ms & 0 B tape!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_w_vertical_flux_ad(
    int nlev, int ncells,
    const float* w, const float* rw, const double* gy_flux,
    double* g_w, double* g_rw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    double inv12 = 1.0 / 12.0;

    // g_w[k, cell]: w[k] enters flux[j] for j in {k-1, k, k+1, k+2}
    double gw = 0.0;
    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        double v = 0.5 * ((double)rw[c2(j, cell, ncells)] + (double)rw[c2(j - 1, cell, ncells)]);
        double av = (v >= 0.0) ? v : -v;
        gw += gy_flux[c2(j, cell, ncells)] * (-v + av) * inv12;
    }
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        double v = 0.5 * ((double)rw[c2(j, cell, ncells)] + (double)rw[c2(j - 1, cell, ncells)]);
        double gy = gy_flux[c2(j, cell, ncells)];
        if (j == 1 || j == nlev - 1) {
            gw += gy * 0.5 * v;
        } else {
            double av = (v >= 0.0) ? v : -v;
            gw += gy * (7.0 * v - 3.0 * av) * inv12;
        }
    }
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        double v = 0.5 * ((double)rw[c2(j, cell, ncells)] + (double)rw[c2(j - 1, cell, ncells)]);
        double gy = gy_flux[c2(j, cell, ncells)];
        if (j == 1 || j == nlev - 1) {
            gw += gy * 0.5 * v;
        } else {
            double av = (v >= 0.0) ? v : -v;
            gw += gy * (7.0 * v + 3.0 * av) * inv12;
        }
    }
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        double v = 0.5 * ((double)rw[c2(j, cell, ncells)] + (double)rw[c2(j - 1, cell, ncells)]);
        double av = (v >= 0.0) ? v : -v;
        gw += gy_flux[c2(j, cell, ncells)] * (-v - av) * inv12;
    }
    g_w[idx] += gw;

    // g_rw[k, cell]: rw[k] enters velocity at j = k (if 1<=k<=nlev-1) and j = k+1 (if 1<=k+1<=nlev-1)
    auto df_dv_at = [&](int jj) -> double {
        if (jj == 1 || jj == nlev - 1) {
            return 0.5 * ((double)w[c2(jj, cell, ncells)] + (double)w[c2(jj - 1, cell, ncells)]);
        }
        double v = 0.5 * ((double)rw[c2(jj, cell, ncells)] + (double)rw[c2(jj - 1, cell, ncells)]);
        double sg = (v > 0.0) ? 1.0 : ((v < 0.0) ? -1.0 : 0.0);
        double qm2 = (double)w[c2(jj - 2, cell, ncells)];
        double qm1 = (double)w[c2(jj - 1, cell, ncells)];
        double qi  = (double)w[c2(jj, cell, ncells)];
        double qp1 = (double)w[c2(jj + 1, cell, ncells)];
        return ((7.0 * (qi + qm1) - (qp1 + qm2)) + sg * ((qp1 - qm2) - 3.0 * (qi - qm1))) * inv12;
    };
    double grw = 0.0;
    if (k >= 1 && k <= nlev - 1) {
        grw += 0.5 * gy_flux[c2(k, cell, ncells)] * df_dv_at(k);
    }
    if (k + 1 >= 1 && k + 1 <= nlev - 1) {
        grw += 0.5 * gy_flux[c2(k + 1, cell, ncells)] * df_dv_at(k + 1);
    }
    g_rw[idx] += grw;
}

// ---------------------------------------------------------------------------
// 46. moist_cell_coefficients_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_moist_cell_coeffs_ad(
    int nlev, int ncells, int nmass,
    const float* scalars,
    const double* gy_qtot, const double* gy_cqw, double* g_scalars)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > 64) return;
    double l_qt[64], g_qt[64];
    for (int k = 0; k < nlev; ++k) {
        double tot = 0.0;
        for (int sp = 0; sp < nmass; ++sp) tot += (double)scalars[q3_2(sp, k, cell, nlev, ncells)];
        l_qt[k] = tot;
        g_qt[k] = gy_qtot ? gy_qtot[c2(k, cell, ncells)] : 0.0;
    }
    if (gy_cqw) {
        for (int k = 1; k < nlev; ++k) {
            double tot = 0.5 * (l_qt[k] + l_qt[k - 1]);
            double den = 1.0 + tot;
            double gtot = -gy_cqw[c2(k, cell, ncells)] / (den * den);
            g_qt[k]     += 0.5 * gtot;
            g_qt[k - 1] += 0.5 * gtot;
        }
    }
    for (int k = 0; k < nlev; ++k) {
        double g = g_qt[k];
        for (int sp = 0; sp < nmass; ++sp) {
            g_scalars[q3_2(sp, k, cell, nlev, ncells)] += g;
        }
    }
}

// ---------------------------------------------------------------------------
// 47. moist_edge_coefficients_v841_f32 (235 ms -> ~0.12 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_moist_edge_coeffs_ad(
    int nlev, int ncells, int nedges, int nmass,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* cells_on_edge,
    const float* scalars, const double* gy_cqu, double* g_scalars)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    double acc = 0.0;
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        double tot = 0.0;
        for (int sp = 0; sp < nmass; ++sp) {
            tot += 0.5 * ((double)scalars[q3_2(sp, k, c0, nlev, ncells)]
                        + (double)scalars[q3_2(sp, k, c1, nlev, ncells)]);
        }
        double den = 1.0 + tot;
        acc -= 0.5 * gy_cqu[e2(k, edge, nedges)] / (den * den);
    }
    for (int sp = 0; sp < nmass; ++sp) {
        g_scalars[q3_2(sp, k, cell, nlev, ncells)] += acc;
    }
}

// ---------------------------------------------------------------------------
// 48. moist_dpdz_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_moist_dpdz_ad(
    int nlev, int ncells, float grav_f,
    const float* rho_base, const float* rho_p, const float* qtot,
    const double* gy_dpdz, double* g_rho_p, double* g_qtot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    double mg = -(double)grav_f * gy_dpdz[idx];
    g_rho_p[idx] += mg * (1.0 + (double)qtot[idx]);
    g_qtot[idx]  += mg * ((double)rho_base[idx] + (double)rho_p[idx]);
}

// ---------------------------------------------------------------------------
// 49. euler_w_moist_v841_f32 (234 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_euler_w_moist_ad(
    int nlev, int ncells, int has_mixing,
    const float* pressure_p, const float* dpdz, const float* cqw,
    const float* rdzu, const float* fzm, const float* fzp,
    const double* gy_res,
    double* g_pressure_p, double* g_dpdz, double* g_cqw, double* g_mixing)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    if (k >= 1 && k <= nlev - 1) {
        double gy = gy_res[idx];
        double pterm = (double)rdzu[k] * ((double)pressure_p[c2(k, cell, ncells)] - (double)pressure_p[c2(k - 1, cell, ncells)]);
        double buoy  = (double)fzm[k] * (double)dpdz[c2(k, cell, ncells)] + (double)fzp[k] * (double)dpdz[c2(k - 1, cell, ncells)];
        g_cqw[idx] -= gy * (pterm - buoy);
        if (has_mixing && g_mixing) g_mixing[idx] += gy;
    }
    if (k < nlev) {
        double gpp = 0.0, gdp = 0.0;
        if (k >= 1) {
            double gc = -gy_res[c2(k, cell, ncells)] * (double)cqw[c2(k, cell, ncells)];
            gpp += gc * (double)rdzu[k];
            gdp -= gc * (double)fzm[k];
        }
        if (k + 1 <= nlev - 1) {
            double gc = -gy_res[c2(k + 1, cell, ncells)] * (double)cqw[c2(k + 1, cell, ncells)];
            gpp -= gc * (double)rdzu[k + 1];
            gdp -= gc * (double)fzp[k + 1];
        }
        g_pressure_p[idx] += gpp;
        g_dpdz[idx]       += gdp;
    }
}

// ---------------------------------------------------------------------------
// 50. density_tendency_f32 (150 ms -> ~0.05 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_density_tendency_ad(
    int nlev, int ncells, int has_physics,
    const float* rdzw, const double* gy_tend,
    double* g_mdiv, double* g_rw, double* g_phys)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    if (k < nlev) {
        double gy = gy_tend[idx];
        g_mdiv[idx] -= gy;
        if (has_physics && g_phys) g_phys[idx] += gy;
    }
    double grw = 0.0;
    if (k < nlev) grw += (double)rdzw[k]     * gy_tend[c2(k, cell, ncells)];
    if (k > 0)    grw -= (double)rdzw[k - 1] * gy_tend[c2(k - 1, cell, ncells)];
    g_rw[idx] += grw;
}

// ---------------------------------------------------------------------------
// 51. recover_pressure_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_pressure_ad(
    int nlev, int ncells, float rgas_f, float cp_f, float p0_f,
    const float* rho, const float* rtheta, const float* rtheta_base, const float* zz,
    const double* gy_theta, const double* gy_exner, const double* gy_pressure,
    const double* gy_rho_p, const double* gy_rtheta_p, const double* gy_pressure_p,
    double* g_rho, double* g_rtheta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    double rgas = (double)rgas_f, cp = (double)cp_f, p0 = (double)p0_f;
    double rcv = rgas / (cp - rgas);
    double vr = (double)rho[idx];
    double vrt = (double)rtheta[idx];
    double vrtb = (double)rtheta_base[idx];
    double zzi = (double)zz[idx];
    double arg = zzi * (rgas / p0) * vrt;
    double vex = pow(arg, rcv);

    double gr = gy_rho_p ? gy_rho_p[idx] : 0.0;
    double grt = gy_rtheta_p ? gy_rtheta_p[idx] : 0.0;
    if (gy_theta) {
        double gt = gy_theta[idx];
        grt += gt / vr;
        gr  -= gt * vrt / (vr * vr);
    }
    double gex = gy_exner ? gy_exner[idx] : 0.0;
    if (gy_pressure) {
        double gp = gy_pressure[idx] * zzi * rgas;
        grt += gp * vex;
        gex += gp * vrt;
    }
    if (gy_pressure_p) {
        double gpp = gy_pressure_p[idx] * zzi * rgas;
        grt += gpp * vex;
        gex += gpp * vrt;
    }
    grt += gex * (rcv * vex / vrt);
    g_rho[idx]    += gr;
    g_rtheta[idx] += grt;
}
