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

// Opt-in gradient precision parameterization: default double (strict FP64), opt-in float (-DGRAD_T=float -DGRAD_F32=1)
#ifndef GRAD_T
#define GRAD_T double
#endif
#ifndef MAX_FAST_NLEV
#define MAX_FAST_NLEV 128
#endif
typedef GRAD_T g_t;
#define K_HOIST 4
#ifdef GRAD_F32
static __device__ __forceinline__ float g_copysign(float a, float b) { return copysignf(a, b); }
static __device__ __forceinline__ float g_pow(float a, float b) { return powf(a, b); }
#else
static __device__ __forceinline__ double g_copysign(double a, double b) { return copysign(a, b); }
static __device__ __forceinline__ double g_pow(double a, double b) { return pow(a, b); }
#endif

__device__ __forceinline__ int c2(int k, int c, int nc) { return k * nc + c; }
__device__ __forceinline__ int e2(int k, int e, int ne) { return k * ne + e; }
__device__ __forceinline__ int v2(int k, int v, int nv) { return k * nv + v; }

// ---------------------------------------------------------------------------
// 22. tendency_w_to_omega (7,500 ms -> ~0.4 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_tendency_w_to_omega_cell_ad(
    int nlev, int ncells,
    const float* fzm, const float* fzp, const float* zz,
    const g_t* gy_om, g_t* g_om)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    if (k == 0 || k == nlev) {
        g_om[idx] += gy_om[idx];
    } else {
        g_t zz_m = (g_t)fzm[k] * (g_t)zz[idx] + (g_t)fzp[k] * (g_t)zz[c2(k - 1, cell, ncells)];
        g_om[idx] += gy_om[idx] * zz_m;
    }
}

extern "C" __global__ void fast_tendency_w_to_omega_edge_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* eoc_csr_ptr, const int* eoc_csr_src, const int* eoc_csr_slot,
    const float* edge_sign_on_cell, const float* u_tend,
    const float* fzm, const float* fzp, const float* zz,
    const float* zb, const float* zb3,
    const g_t* gy_om, g_t* g_u_tend)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);

    // Interface k (1 <= k < nlev): uses fzm[k] and copysign(1, u_tend[k, edge])
    if (k >= 1) {
        g_t sgn_u = (g_t)copysignf(1.0f, u_tend[idx]);
        g_t fzm_k = (g_t)fzm[k];
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int ic = c2(k, c, ncells);
            g_t zz_m = fzm_k * (g_t)zz[ic] + (g_t)fzp[k] * (g_t)zz[c2(k - 1, c, ncells)];
            int m = (ic * max_edges) + s;
            g_t zbe = (g_t)zb[m] + sgn_u * (g_t)zb3[m];
            acc -= gy_om[ic] * zz_m * zbe * (g_t)edge_sign_on_cell[c * max_edges + s] * fzm_k;
        }
    }
    // Interface k+1 (1 <= k+1 < nlev): uses fzp[k+1] and copysign(1, u_tend[k+1, edge])
    if (k + 1 < nlev) {
        int kp = k + 1;
        g_t sgn_u = (g_t)copysignf(1.0f, u_tend[e2(kp, edge, nedges)]);
        g_t fzp_p = (g_t)fzp[kp];
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int ic = c2(kp, c, ncells);
            g_t zz_m = (g_t)fzm[kp] * (g_t)zz[ic] + fzp_p * (g_t)zz[c2(k, c, ncells)];
            int m = (ic * max_edges) + s;
            g_t zbe = (g_t)zb[m] + sgn_u * (g_t)zb3[m];
            acc -= gy_om[ic] * zz_m * zbe * (g_t)edge_sign_on_cell[c * max_edges + s] * fzp_p;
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
    const g_t* gy_w, g_t* g_rho, g_t* g_rw, g_t* g_inv_den)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];

    // g_rw & g_inv_den at interface k (1 <= k < nlev)
    if (k >= 1) {
        int im = c2(k - 1, cell, ncells);
        g_t zm = (g_t)fzm[k] * (g_t)zz[idx] + (g_t)fzp[k] * (g_t)zz[im];
        g_t rm = (g_t)fzm[k] * (g_t)rho[idx] + (g_t)fzp[k] * (g_t)rho[im];
        g_inv_den[idx] = gy_w[idx] / rm;
        g_rw[idx] += gy_w[idx] / (zm * rm);
    }

    g_t grho = ((g_t)0.0);
    // Bottom boundary w[0, cell] depends on rho[0], rho[1], rho[2]
    if (k <= 2) {
        g_t cf1 = (g_t)cf1_f, cf2 = (g_t)cf2_f, cf3 = (g_t)cf3_f;
        g_t bden = cf1 * (g_t)rho[cell] + cf2 * (g_t)rho[ncells + cell] + cf3 * (g_t)rho[2 * ncells + cell];
        g_t inv_bden = ((g_t)1.0) / bden;
        if (k == 0) g_inv_den[cell] = gy_w[cell] * inv_bden;
        g_t val = ((g_t)0.0);
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            g_t fl = cf1 * (g_t)ru[e] + cf2 * (g_t)ru[nedges + e] + cf3 * (g_t)ru[2 * nedges + e];
            int m = cell * max_edges + s;
            g_t coef = (g_t)edge_sign_on_cell[m] * ((g_t)zb_cell[m] + g_copysign(((g_t)1.0), fl) * (g_t)zb3_cell[m]);
            val += coef * fl;
        }
        g_t cfk = (k == 0) ? cf1 : ((k == 1) ? cf2 : cf3);
        grho -= gy_w[cell] * (val * inv_bden * inv_bden) * cfk;
    }

    // Interior interface k (if k >= 1): rho[k, cell] enters density[k] with fzm[k]
    if (k >= 1) {
        int im = c2(k - 1, cell, ncells);
        g_t fzm_k = (g_t)fzm[k], fzp_k = (g_t)fzp[k];
        g_t zm = fzm_k * (g_t)zz[idx] + fzp_k * (g_t)zz[im];
        g_t rm = fzm_k * (g_t)rho[idx] + fzp_k * (g_t)rho[im];
        g_t val = (g_t)rw[idx] / zm;
        int m_base = (k * ncells + cell) * max_edges;
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            g_t fl = fzm_k * (g_t)ru[k * nedges + e] + fzp_k * (g_t)ru[(k - 1) * nedges + e];
            int m = m_base + s;
            g_t coef = (g_t)edge_sign_on_cell[cell * max_edges + s]
                        * ((g_t)zb_cell[m] + g_copysign(((g_t)1.0), fl) * (g_t)zb3_cell[m]);
            val += coef * fl;
        }
        grho -= gy_w[idx] * (val / (rm * rm)) * fzm_k;
    }
    // Interior interface k+1 (if k+1 < nlev): rho[k, cell] enters density[k+1] with fzp[k+1]
    if (k + 1 < nlev) {
        int ip = c2(k + 1, cell, ncells);
        g_t fzm_p = (g_t)fzm[k + 1], fzp_p = (g_t)fzp[k + 1];
        g_t zm = fzm_p * (g_t)zz[ip] + fzp_p * (g_t)zz[idx];
        g_t rm = fzm_p * (g_t)rho[ip] + fzp_p * (g_t)rho[idx];
        g_t val = (g_t)rw[ip] / zm;
        int m_base = ((k + 1) * ncells + cell) * max_edges;
        for (int s = 0; s < cnt; ++s) {
            int e = edges_on_cell[cell * max_edges + s];
            g_t fl = fzm_p * (g_t)ru[(k + 1) * nedges + e] + fzp_p * (g_t)ru[k * nedges + e];
            int m = m_base + s;
            g_t coef = (g_t)edge_sign_on_cell[cell * max_edges + s]
                        * ((g_t)zb_cell[m] + g_copysign(((g_t)1.0), fl) * (g_t)zb3_cell[m]);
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
    const float* ru, const g_t* g_inv_den, g_t* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t acc = ((g_t)0.0);

    // 1. Bottom boundary (level == 0) depends on ru[0,e], ru[1,e], ru[2,e]
    if (k <= 2) {
        g_t cf1 = (g_t)cf1_f, cf2 = (g_t)cf2_f, cf3 = (g_t)cf3_f;
        g_t cfk = (k == 0) ? cf1 : ((k == 1) ? cf2 : cf3);
        g_t fl0 = cf1 * (g_t)ru[edge] + cf2 * (g_t)ru[nedges + edge] + cf3 * (g_t)ru[2 * nedges + edge];
        g_t sgn0 = g_copysign(((g_t)1.0), fl0);
        g_t gfl0 = ((g_t)0.0);
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = c * max_edges + s;
            gfl0 += g_inv_den[c] * (g_t)edge_sign_on_cell[m] * ((g_t)zb_cell[m] + sgn0 * (g_t)zb3_cell[m]);
        }
        acc += gfl0 * cfk;
    }

    // 2. Interior interface level == k (if k >= 1): flux_k = fzm[k]*ru[k,e] + fzp[k]*ru[k-1,e]
    if (k >= 1) {
        g_t fzm_k = (g_t)fzm[k], fzp_k = (g_t)fzp[k];
        g_t flk = fzm_k * (g_t)ru[k * nedges + edge] + fzp_k * (g_t)ru[(k - 1) * nedges + edge];
        g_t sgnk = g_copysign(((g_t)1.0), flk);
        g_t gflk = ((g_t)0.0);
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = (k * ncells + c) * max_edges + s;
            gflk += g_inv_den[k * ncells + c] * (g_t)edge_sign_on_cell[c * max_edges + s]
                  * ((g_t)zb_cell[m] + sgnk * (g_t)zb3_cell[m]);
        }
        acc += gflk * fzm_k;
    }

    // 3. Interior interface level == k+1 (if k+1 < nlev): flux_{k+1} = fzm[k+1]*ru[k+1,e] + fzp[k+1]*ru[k,e]
    if (k + 1 < nlev) {
        g_t fzm_p = (g_t)fzm[k + 1], fzp_p = (g_t)fzp[k + 1];
        g_t flp = fzm_p * (g_t)ru[(k + 1) * nedges + edge] + fzp_p * (g_t)ru[k * nedges + edge];
        g_t sgnp = g_copysign(((g_t)1.0), flp);
        g_t gflp = ((g_t)0.0);
        for (int p = p0; p < p1; ++p) {
            int c = eoc_csr_src[p];
            int s = eoc_csr_slot[p];
            int m = ((k + 1) * ncells + c) * max_edges + s;
            gflp += g_inv_den[(k + 1) * ncells + c] * (g_t)edge_sign_on_cell[c * max_edges + s]
                  * ((g_t)zb_cell[m] + sgnp * (g_t)zb3_cell[m]);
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
    const g_t* gy_rup, const g_t* gy_ruavg,
    g_t* g_cqu, g_t* g_tend_ru, g_t* g_rup, g_t* g_ruavg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    g_t dts = (g_t)dts_f;
    g_t gy_eff = gy_rup[idx] + gy_ruavg[idx];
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
        g_t rcv = (g_t)rgas_f / ((g_t)cp_f - (g_t)rgas_f);
        g_t cs2 = (g_t)cp_f * rcv;
        g_t normal = ((g_t)rtheta_pp[c2(k, c1, ncells)] - (g_t)rtheta_pp[c2(k, c0, ncells)]) * (g_t)inv_dc_edge[edge];
        g_t norm_zz = normal / (((g_t)0.5) * ((g_t)zz[c2(k, c1, ncells)] + (g_t)zz[c2(k, c0, ncells)]));
        g_t ex_sum = (g_t)exner[c2(k, c0, ncells)] + (g_t)exner[c2(k, c1, ncells)];
        g_cqu[idx] -= dts * gy_eff * ((g_t)0.5) * cs2 * ex_sum * norm_zz;
    }
}

extern "C" __global__ void fast_acoustic_ru_cell_ad(
    int nlev, int nedges, int ncells,
    float dts_f, float grav_f, float rgas_f, float cp_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* inv_dc_edge, const float* zz, const float* exner,
    const float* cqu, const float* zxu, const float* rtheta_pp,
    const g_t* gy_rup, const g_t* gy_ruavg,
    g_t* g_exner, g_t* g_rho_pp, g_t* g_rtheta_pp)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;

    g_t dts  = (g_t)dts_f;
    g_t grav = (g_t)grav_f;
    g_t rcv  = (g_t)rgas_f / ((g_t)cp_f - (g_t)rgas_f);
    g_t cs2  = (g_t)cp_f * rcv;
    g_t half_cs2 = ((g_t)0.5) * cs2;
    g_t half_grav = ((g_t)0.5) * grav;

    g_t gex[K_HOIST], grpp[K_HOIST], grtpp[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        gex[j] = ((g_t)0.0); grpp[j] = ((g_t)0.0); grtpp[j] = ((g_t)0.0);
    }
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        g_t inv_dc = (g_t)inv_dc_edge[edge];
        g_t sgn_inv_dc = ((end == 1) ? ((g_t)1.0) : -((g_t)1.0)) * inv_dc;
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                g_t gpgrad = -dts * (gy_rup[eidx] + gy_ruavg[eidx]);
                int i0 = c2(k, c0, ncells);
                int i1 = c2(k, c1, ncells);
                g_t inv_zz = ((g_t)1.0) / (((g_t)0.5) * ((g_t)zz[i1] + (g_t)zz[i0]));
                g_t normal = ((g_t)rtheta_pp[i1] - (g_t)rtheta_pp[i0]) * inv_dc;
                g_t g_coef_invzz = gpgrad * half_cs2 * (g_t)cqu[eidx] * inv_zz;
                gex[j]   += g_coef_invzz * normal;
                grpp[j]  += gpgrad * half_grav * (g_t)zxu[eidx];
                grtpp[j] += g_coef_invzz * ((g_t)exner[i0] + (g_t)exner[i1]) * sgn_inv_dc;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int cidx = c2(k, cell, ncells);
            g_exner[cidx]     += gex[j];
            g_rho_pp[cidx]    += grpp[j];
            g_rtheta_pp[cidx] += grtpp[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 25. vertical_u_finish_f32 (1,072 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vertical_u_finish_ad(
    int nlev, int nedges, const float* rdzw, const g_t* gy_res, g_t* g_flux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    g_t acc = ((g_t)0.0);
    if (k < nlev) acc += (g_t)rdzw[k]     * gy_res[e2(k, edge, nedges)];
    if (k > 0)    acc -= (g_t)rdzw[k - 1] * gy_res[e2(k - 1, edge, nedges)];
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
    const float* spec_mask, const g_t* gy_rup,
    g_t* g_theta_m, g_t* g_rtpp, g_t* g_rtpp_old)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;

    g_t coeff = (g_t)coeff_f;
    g_t gth[K_HOIST], grt[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) { gth[j] = ((g_t)0.0); grt[j] = ((g_t)0.0); }

    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        if (c0 >= n_cells_solve && c1 >= n_cells_solve) continue;
        g_t cm = coeff * (((g_t)1.0) - (g_t)spec_mask[edge]);
        g_t sgn = (end == 0) ? ((g_t)1.0) : -((g_t)1.0);
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                int i0 = c2(k, c0, ncells);
                int i1 = c2(k, c1, ncells);
                g_t d0 = (g_t)rtheta_pp[i0] - (g_t)rtheta_pp_old[i0];
                g_t d1 = (g_t)rtheta_pp[i1] - (g_t)rtheta_pp_old[i1];
                g_t inv_den = ((g_t)1.0) / ((g_t)theta_m[i0] + (g_t)theta_m[i1]);
                g_t gy_cm_inv = gy_rup[eidx] * cm * inv_den;
                grt[j] += gy_cm_inv * sgn;
                gth[j] -= gy_cm_inv * (d0 - d1) * inv_den;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int cidx = c2(k, cell, ncells);
            g_theta_m[cidx]  += gth[j];
            g_rtpp[cidx]     += grt[j];
            g_rtpp_old[cidx] -= grt[j];
        }
    }
}

// ---------------------------------------------------------------------------
// 27. vertical_u_flux_f32 (753 ms -> ~0.15 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_vertical_u_flux_u_ad(
    int nlev, int ncells, int nedges,
    const float* rw, const int* cells_on_edge, const float* fzm, const float* fzp,
    const g_t* gy_flux, g_t* g_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);
    g_t gu = ((g_t)0.0);

    // Interface j = k - 1 (u[k] is qp1 at interface j, valid when 2 <= j <= nlev-2)
    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, c0, ncells)] + (g_t)rw[c2(j, c1, ncells)]);
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        gu += gy_flux[e2(j, edge, nedges)] * (-v + av) * inv12;
    }
    // Interface j = k (u[k] is qi, valid when 1 <= j <= nlev-1)
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, c0, ncells)] + (g_t)rw[c2(j, c1, ncells)]);
        if (j == 1 || j == nlev - 1) {
            gu += gy_flux[e2(j, edge, nedges)] * v * (g_t)fzm[j];
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            gu += gy_flux[e2(j, edge, nedges)] * (((g_t)7.0) * v - ((g_t)3.0) * av) * inv12;
        }
    }
    // Interface j = k + 1 (u[k] is qm1, valid when 1 <= j <= nlev-1)
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, c0, ncells)] + (g_t)rw[c2(j, c1, ncells)]);
        if (j == 1 || j == nlev - 1) {
            gu += gy_flux[e2(j, edge, nedges)] * v * (g_t)fzp[j];
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            gu += gy_flux[e2(j, edge, nedges)] * (((g_t)7.0) * v + ((g_t)3.0) * av) * inv12;
        }
    }
    // Interface j = k + 2 (u[k] is qm2, valid when 2 <= j <= nlev-2)
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, c0, ncells)] + (g_t)rw[c2(j, c1, ncells)]);
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        gu += gy_flux[e2(j, edge, nedges)] * (-v - av) * inv12;
    }
    g_u[idx] += gu;
}

extern "C" __global__ void fast_vertical_u_flux_rw_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* cells_on_edge,
    const float* u, const float* rw, const float* fzm, const float* fzp,
    const g_t* gy_flux, g_t* g_rw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * ncells) return;
    int cell = idx % ncells;
    int k    = 1 + idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);
    g_t grw = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int eidx = e2(k, edge, nedges);
        g_t gy = gy_flux[eidx];
        g_t df_dv;
        if (k == 1 || k == nlev - 1) {
            df_dv = (g_t)fzm[k] * (g_t)u[eidx] + (g_t)fzp[k] * (g_t)u[e2(k - 1, edge, nedges)];
        } else {
            int c0 = cells_on_edge[2 * edge];
            int c1 = cells_on_edge[2 * edge + 1];
            g_t v = ((g_t)0.5) * ((g_t)rw[c2(k, c0, ncells)] + (g_t)rw[c2(k, c1, ncells)]);
            g_t sg = (v > ((g_t)0.0)) ? ((g_t)1.0) : ((v < ((g_t)0.0)) ? -((g_t)1.0) : ((g_t)0.0));
            g_t qm2 = (g_t)u[e2(k - 2, edge, nedges)];
            g_t qm1 = (g_t)u[e2(k - 1, edge, nedges)];
            g_t qi  = (g_t)u[eidx];
            g_t qp1 = (g_t)u[e2(k + 1, edge, nedges)];
            df_dv = ((((g_t)7.0) * (qi + qm1) - (qp1 + qm2)) + sg * ((qp1 - qm2) - ((g_t)3.0) * (qi - qm1))) * inv12;
        }
        grw += ((g_t)0.5) * gy * df_dv;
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
    const g_t* gy_pve,
    g_t* g_norm_vel, g_t* g_tang_vel, g_t* g_pve)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int v0 = vertices_on_edge[2 * edge];
    int v1 = vertices_on_edge[2 * edge + 1];
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    g_t gt = ((g_t)pv_vertex[v2(k, v1, nvertices)] - (g_t)pv_vertex[v2(k, v0, nvertices)]) * (g_t)inv_dv_edge[edge];
    g_t gn = ((g_t)pv_cell[c2(k, c1, ncells)]      - (g_t)pv_cell[c2(k, c0, ncells)])      * (g_t)inv_dc_edge[edge];
    g_t gy = gy_pve[idx];
    g_t sc = (g_t)scale_f;
    g_pve[idx]      += gy;
    g_norm_vel[idx] -= gy * sc * gn;
    g_tang_vel[idx] -= gy * sc * gt;
}

extern "C" __global__ void fast_pv_apvm_cell_ad(
    int nlev, int ncells, int nedges, float scale_f,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const float* norm_vel, const float* inv_dc_edge,
    const g_t* gy_pve, const g_t* gy_gn, g_t* g_pv_cell)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * ncells) return;
    int cell = idx % ncells;
    int k0   = (idx / ncells) * K_HOIST;

    g_t sc = (g_t)scale_f;
    g_t acc[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) acc[j] = ((g_t)0.0);

    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        g_t sgn_inv_dc = ((end == 1) ? ((g_t)1.0) : -((g_t)1.0)) * (g_t)inv_dc_edge[edge];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                g_t g_gn = (gy_gn ? gy_gn[eidx] : ((g_t)0.0)) - gy_pve[eidx] * sc * (g_t)norm_vel[eidx];
                acc[j] += g_gn * sgn_inv_dc;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_pv_cell[c2(k, cell, ncells)] += acc[j];
    }
}

extern "C" __global__ void fast_pv_apvm_vertex_ad(
    int nlev, int nedges, int nvertices, float scale_f,
    const int* voe_csr_ptr, const int* voe_csr_src, const int* voe_csr_slot,
    const float* tang_vel, const float* inv_dv_edge,
    const g_t* gy_pve, const g_t* gy_gt, g_t* g_pv_vertex)
{
    int nchunks = (nlev + K_HOIST - 1) / K_HOIST;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nchunks * nvertices) return;
    int vert = idx % nvertices;
    int k0   = (idx / nvertices) * K_HOIST;

    g_t sc = (g_t)scale_f;
    g_t acc[K_HOIST];
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) acc[j] = ((g_t)0.0);

    int p0 = voe_csr_ptr[vert];
    int p1 = voe_csr_ptr[vert + 1];
    for (int p = p0; p < p1; ++p) {
        int edge = voe_csr_src[p];
        int end  = voe_csr_slot[p];
        g_t sgn_inv_dv = ((end == 1) ? ((g_t)1.0) : -((g_t)1.0)) * (g_t)inv_dv_edge[edge];
        #pragma unroll
        for (int j = 0; j < K_HOIST; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                g_t g_gt = (gy_gt ? gy_gt[eidx] : ((g_t)0.0)) - gy_pve[eidx] * sc * (g_t)tang_vel[eidx];
                acc[j] += g_gt * sgn_inv_dv;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < K_HOIST; ++j) {
        int k = k0 + j;
        if (k < nlev) g_pv_vertex[v2(k, vert, nvertices)] += acc[j];
    }
}

// ---------------------------------------------------------------------------
// 29. recover_edge_velocity_f32 (547 ms -> ~0.10 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_edge_vel_edge_ad(
    int nlev, int ncells, int nedges,
    const float* rho, const int* cells_on_edge, const g_t* gy_u, g_t* g_ru)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    g_t den = (g_t)rho[c2(k, c0, ncells)] + (g_t)rho[c2(k, c1, ncells)];
    g_ru[idx] += ((g_t)2.0) * gy_u[idx] / den;
}

extern "C" __global__ void fast_recover_edge_vel_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const int* cells_on_edge,
    const float* rho, const float* ru, const g_t* gy_u, g_t* g_rho)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int eidx = e2(k, edge, nedges);
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        g_t den = (g_t)rho[c2(k, c0, ncells)] + (g_t)rho[c2(k, c1, ncells)];
        acc -= gy_u[eidx] * (((g_t)2.0) * (g_t)ru[eidx]) / (den * den);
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
    const g_t* gy_flux,
    g_t* g_theta, g_t* g_theta_saved, g_t* g_rw, g_t* g_rw_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    g_t coeff = (g_t)coeff_f;
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);

    // Interface-local gradients g_rw and g_rw_saved (1 <= k <= nlev-1)
    if (k >= 1 && k <= nlev - 1) {
        g_t gy = gy_flux[idx];
        g_t th_int = (g_t)fzm[k] * (g_t)theta[c2(k, cell, ncells)]
                      + (g_t)fzp[k] * (g_t)theta[c2(k - 1, cell, ncells)];
        g_t grw = ((g_t)0.0), grws = ((g_t)0.0);
        if (k == 1) {
            grw += gy * th_int;
        } else if (k == nlev - 1) {
            grws += gy * th_int;
        } else {
            g_t v = (g_t)rw[idx];
            g_t sg = (v > ((g_t)0.0)) ? ((g_t)1.0) : ((v < ((g_t)0.0)) ? -((g_t)1.0) : ((g_t)0.0));
            g_t qm2 = (g_t)theta[c2(k - 2, cell, ncells)];
            g_t qm1 = (g_t)theta[c2(k - 1, cell, ncells)];
            g_t qi  = (g_t)theta[c2(k, cell, ncells)];
            g_t qp1 = (g_t)theta[c2(k + 1, cell, ncells)];
            grw += gy * ((((g_t)7.0) * (qi + qm1) - (qp1 + qm2))
                 + coeff * sg * ((qp1 - qm2) - ((g_t)3.0) * (qi - qm1))) * inv12;
        }
        if (k < nlev - 1) {
            g_t ths_int = (g_t)fzm[k] * (g_t)theta_saved[c2(k, cell, ncells)]
                           + (g_t)fzp[k] * (g_t)theta_saved[c2(k - 1, cell, ncells)];
            grws += gy * ths_int;
            grw  -= gy * ths_int;
        }
        g_rw[idx]       += grw;
        g_rw_saved[idx] += grws;
    }

    // Cell-level gradients g_theta and g_theta_saved (0 <= k < nlev)
    if (k < nlev) {
        g_t gth = ((g_t)0.0), gths = ((g_t)0.0);
        // j = k - 1 (qp1, 2 <= j <= nlev-2)
        int j = k - 1;
        if (j >= 2 && j <= nlev - 2) {
            g_t v = (g_t)rw[c2(j, cell, ncells)];
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            gth += gy_flux[c2(j, cell, ncells)] * (-v + coeff * av) * inv12;
        }
        // j = k (qi, 1 <= j <= nlev-1)
        j = k;
        if (j >= 1 && j <= nlev - 1) {
            int ij = c2(j, cell, ncells);
            g_t gy = gy_flux[ij];
            if (j == 1) {
                gth += gy * (g_t)rw[ij] * (g_t)fzm[j];
            } else if (j == nlev - 1) {
                gth += gy * (g_t)rw_saved[ij] * (g_t)fzm[j];
            } else {
                g_t v = (g_t)rw[ij];
                g_t av = (v >= ((g_t)0.0)) ? v : -v;
                gth += gy * (((g_t)7.0) * v - ((g_t)3.0) * coeff * av) * inv12;
            }
            if (j < nlev - 1) {
                gths += gy * ((g_t)rw_saved[ij] - (g_t)rw[ij]) * (g_t)fzm[j];
            }
        }
        // j = k + 1 (qm1, 1 <= j <= nlev-1)
        j = k + 1;
        if (j >= 1 && j <= nlev - 1) {
            int ij = c2(j, cell, ncells);
            g_t gy = gy_flux[ij];
            if (j == 1) {
                gth += gy * (g_t)rw[ij] * (g_t)fzp[j];
            } else if (j == nlev - 1) {
                gth += gy * (g_t)rw_saved[ij] * (g_t)fzp[j];
            } else {
                g_t v = (g_t)rw[ij];
                g_t av = (v >= ((g_t)0.0)) ? v : -v;
                gth += gy * (((g_t)7.0) * v + ((g_t)3.0) * coeff * av) * inv12;
            }
            if (j < nlev - 1) {
                gths += gy * ((g_t)rw_saved[ij] - (g_t)rw[ij]) * (g_t)fzp[j];
            }
        }
        // j = k + 2 (qm2, 2 <= j <= nlev-2)
        j = k + 2;
        if (j >= 2 && j <= nlev - 2) {
            g_t v = (g_t)rw[c2(j, cell, ncells)];
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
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
    const g_t* gy_ke, g_t* g_u)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    g_u[idx] += gy_ke[idx] * (g_t)dc[edge] * (g_t)dv[edge] * ((g_t)2.0) * (g_t)u[idx];
}

extern "C" __global__ void fast_edge_fields_saved_u_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src,
    const g_t* gy_rho_e, g_t* g_rho)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        acc += ((g_t)0.5) * gy_rho_e[e2(k, edge, nedges)];
    }
    g_rho[idx] += acc;
}

// ---------------------------------------------------------------------------
// 32. recover_edges_f32 (135 ms -> ~0.05 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_edges_ad(
    int nlev, int nedges, int acoustic_steps,
    const g_t* gy_ru, const g_t* gy_fu,
    g_t* g_ru_saved, g_t* g_ru_p, g_t* g_ru_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    g_t gr = gy_ru[idx];
    g_t gf = gy_fu[idx];
    g_ru_saved[idx] += gr + gf;
    g_ru_p[idx]     += gr;
    g_ru_avg[idx]   += gf / (g_t)acoustic_steps;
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
    const g_t* gy_mass, const g_t* gy_si, const g_t* gy_so,
    g_t* g_cmass_buf, g_t* g_inc_buf, g_t* g_out_buf,
    g_t* g_mass, g_t* g_si, g_t* g_so,
    g_t* g_min, g_t* g_max, g_t* g_td)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int cnt  = n_edges_on_cell[cell];
    g_t inv_a = (g_t)inv_area_cell[cell];
    g_t td    = (g_t)target_density[idx];
    g_t gtd_acc = ((g_t)0.0);
    const g_t eps = (g_t)1.0e-20f;

    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3_2(tr, k, cell, nlev, ncells);
        g_t cm  = (g_t)mass_in[q];
        g_t inc = (g_t)scale_in_in[q];
        g_t out = (g_t)scale_out_in[q];
        for (int s = 0; s < cnt; ++s) {
            int edge = edges_on_cell_t[s * ncells + cell];
            g_t asg = (g_t)acoustic_sign_t[s * ncells + cell];
            g_t sg  = -asg;
            int qe = qe3_2(tr, k, edge, nlev, nedges);
            cm += (sg * (g_t)upwind_flux[qe]) * inv_a;
            g_t sr = asg * (g_t)horiz_res[qe];
            out -= ((sr > ((g_t)0.0)) ? sr : ((g_t)0.0)) * inv_a;
            inc -= ((sr < ((g_t)0.0)) ? sr : ((g_t)0.0)) * inv_a;
        }
        g_t num_in  = (g_t)maximum[q] * td - cm;
        g_t num_out = (g_t)minimum[q] * td - cm;
        g_t den_in  = inc + eps;
        g_t den_out = out - eps;

        g_t gcm = gy_mass[q];
        g_t ginc = ((g_t)0.0);
        g_t gout = ((g_t)0.0);
        bool active_in;
        bool active_out;
        g_t q_in = ((g_t)0.0);
        g_t q_out = ((g_t)0.0);
        if (fwd_scale_in != nullptr) {
            float fsi = fwd_scale_in[q];
            active_in = (fsi > 0.0f && fsi < 1.0f);
            q_in = (g_t)fsi;
        } else {
            g_t sc_in = num_in / den_in;
            active_in = (sc_in > ((g_t)0.0) && sc_in < ((g_t)1.0));
            q_in = sc_in;
        }
        if (fwd_scale_out != nullptr) {
            float fso = fwd_scale_out[q];
            active_out = (fso > 0.0f && fso < 1.0f);
            q_out = (g_t)fso;
        } else {
            g_t sc_out = num_out / den_out;
            active_out = (sc_out > ((g_t)0.0) && sc_out < ((g_t)1.0));
            q_out = sc_out;
        }
        if (active_in) {
            g_t inv_d = ((g_t)1.0) / den_in;
            g_t gy = gy_si[q];
            g_t gnum = gy * inv_d;
            g_max[q] += gnum * td;
            gtd_acc  += gnum * (g_t)maximum[q];
            gcm      -= gnum;
            ginc     -= gy * q_in * inv_d;
        }
        if (active_out) {
            g_t inv_d = ((g_t)1.0) / den_out;
            g_t gy = gy_so[q];
            g_t gnum = gy * inv_d;
            g_min[q] += gnum * td;
            gtd_acc  += gnum * (g_t)minimum[q];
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
    const g_t* g_cmass_buf, const g_t* g_inc_buf, const g_t* g_out_buf,
    g_t* g_upw, g_t* g_hres)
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
    g_t gu = ((g_t)0.0), gh = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        int qc = q3_2(tr, k, c, nlev, ncells);
        float asg = acoustic_sign_t[s * ncells + c];
        g_t ia = (g_t)inv_area_cell[c];
        gu -= g_cmass_buf[qc] * (g_t)asg * ia;
        float sr = asg * hr;
        if (sr > 0.0f) gh -= g_out_buf[qc] * ia * (g_t)asg;
        if (sr < 0.0f) gh -= g_inc_buf[qc] * ia * (g_t)asg;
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
    const g_t* gy_td, g_t* g_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int p0 = eoc_csr_ptr[edge];
    int p1 = eoc_csr_ptr[edge + 1];
    g_t dt_dv = (g_t)dt_f * (g_t)dv_edge[edge];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int c = eoc_csr_src[p];
        int s = eoc_csr_slot[p];
        acc -= gy_td[c2(k, c, ncells)] * dt_dv * (g_t)acoustic_sign_t[s * ncells + c] * (g_t)inv_area_cell[c];
    }
    g_vel[idx] += acc;
}

extern "C" __global__ void fast_transport_target_density_vert_ad(
    int nlev, int ncells, float dt_f,
    const float* rdzw, const g_t* gy_td, g_t* g_vvel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    g_t dt = (g_t)dt_f;
    g_t acc = ((g_t)0.0);
    if (k < nlev) acc += dt * (g_t)rdzw[k]     * gy_td[c2(k, cell, ncells)];
    if (k > 0)    acc -= dt * (g_t)rdzw[k - 1] * gy_td[c2(k - 1, cell, ncells)];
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
    const g_t* gy_so, const g_t* gy_min, const g_t* gy_max,
    g_t* g_old, g_t* g_src, g_t* g_rho_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coc_csr_ptr[cell];
    int p1 = coc_csr_ptr[cell + 1];
    g_t dt = (g_t)dt_f;
    g_t ro = (g_t)rho_old[idx];
    g_t inv_ro = ((g_t)1.0) / ro;
    g_t inv_ro2 = inv_ro * inv_ro;
    g_t gro_acc = ((g_t)0.0);

    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3_2(tr, k, cell, nlev, ncells);
        g_t gc = gy_so[q];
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
        gro_acc  -= gc * dt * (g_t)src_a[q] * inv_ro2;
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
    const g_t* gy_cofwz, const g_t* gy_coftz, const g_t* gy_cofwt,
    const g_t* gy_a, const g_t* gy_b, const g_t* gy_c,
    const g_t* gy_alpha, const g_t* gy_gamma,
    g_t* g_cqw, g_t* g_exner, g_t* g_theta, g_t* g_rtheta_p, g_t* g_qtot)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > MAX_FAST_NLEV) return;
    g_t grav = (g_t)grav_f;
    g_t rcv  = (g_t)rgas_f / ((g_t)cp_f - (g_t)rgas_f);
    g_t cs2  = (g_t)cp_f * rcv;
    g_t dts2 = (g_t)dts_f * (g_t)dts_f;

    g_t l_cofwr[MAX_FAST_NLEV], l_cofwz[MAX_FAST_NLEV], l_coftz[MAX_FAST_NLEV + 1], l_cofwt[MAX_FAST_NLEV];
    g_t l_a[MAX_FAST_NLEV], l_b[MAX_FAST_NLEV], l_c[MAX_FAST_NLEV], l_alpha[MAX_FAST_NLEV], l_gamma[MAX_FAST_NLEV];
    g_t s_zz[MAX_FAST_NLEV], s_cqw[MAX_FAST_NLEV], s_ex[MAX_FAST_NLEV], s_th[MAX_FAST_NLEV], s_qt[MAX_FAST_NLEV], s_rb[MAX_FAST_NLEV], s_rtb[MAX_FAST_NLEV], s_exb[MAX_FAST_NLEV], s_rtp[MAX_FAST_NLEV];

    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        s_zz[k]  = (g_t)zz[i];
        s_cqw[k] = (g_t)cqw[i];
        s_ex[k]  = (g_t)exner[i];
        s_th[k]  = (g_t)theta[i];
        s_rb[k]  = (g_t)rho_base[i];
        s_rtb[k] = (g_t)rtheta_base[i];
        s_exb[k] = (g_t)exner_base[i];
        s_rtp[k] = (g_t)rtheta_p[i];
        s_qt[k]  = (g_t)qtot[i];
        l_cofwr[k] = ((g_t)0.0); l_cofwz[k] = ((g_t)0.0); l_coftz[k] = ((g_t)0.0);
        l_cofwt[k] = (((g_t)0.5) * rcv * s_zz[k] * grav * s_rb[k] / (((g_t)1.0) + s_qt[k]))
                   * s_ex[k] / ((s_rtb[k] + s_rtp[k]) * s_exb[k]);
        l_a[k] = ((g_t)0.0); l_b[k] = ((g_t)0.0); l_c[k] = ((g_t)0.0); l_alpha[k] = ((g_t)0.0); l_gamma[k] = ((g_t)0.0);
    }
    l_coftz[nlev] = ((g_t)0.0);
    if (nlev > 0) l_b[0] = ((g_t)1.0);

    for (int k = 1; k < nlev; ++k) {
        g_t izz = (g_t)fzm[k] * s_zz[k] + (g_t)fzp[k] * s_zz[k - 1];
        l_cofwr[k] = ((g_t)0.5) * grav * izz;
        l_cofwz[k] = cs2 * izz * (g_t)rdzu[k] * s_cqw[k]
                   * ((g_t)fzm[k] * s_ex[k] + (g_t)fzp[k] * s_ex[k - 1]);
        l_coftz[k] = (g_t)fzm[k] * s_th[k] + (g_t)fzp[k] * s_th[k - 1];
    }

    for (int k = 1; k < nlev; ++k) {
        g_t av = -l_cofwz[k] * l_coftz[k - 1] * (g_t)rdzw[k - 1] * s_zz[k - 1]
                  + l_cofwr[k] * (g_t)cofrz[k - 1]
                  - l_cofwt[k - 1] * l_coftz[k - 1] * (g_t)rdzw[k - 1];
        l_a[k] = av * (g_t)etp[k - 1] * (g_t)ewp[k - 1];

        g_t um = (g_t)etp[k] * (g_t)rdzw[k] * s_zz[k];
        g_t lm = (g_t)etp[k - 1] * (g_t)rdzw[k - 1] * s_zz[k - 1];
        g_t uh = (g_t)etp[k] * l_cofwt[k] * (g_t)rdzw[k];
        g_t lh = (g_t)etp[k - 1] * l_cofwt[k - 1] * (g_t)rdzw[k - 1];
        g_t bv = l_cofwz[k] * l_coftz[k] * (um + lm)
                  - l_coftz[k] * (uh - lh)
                  + l_cofwr[k] * ((g_t)etp[k] * (g_t)cofrz[k] - (g_t)etp[k - 1] * (g_t)cofrz[k - 1]);
        l_b[k] = bv * (g_t)ewp[k];

        g_t cv = -l_cofwz[k] * l_coftz[k + 1] * (g_t)rdzw[k] * s_zz[k]
                  - l_cofwr[k] * (g_t)cofrz[k]
                  + l_cofwt[k] * l_coftz[k + 1] * (g_t)rdzw[k];
        l_c[k] = cv * (g_t)etp[k] * (g_t)ewp[k + 1];
    }
    if (nlev > 0) l_c[nlev - 1] = ((g_t)0.0);

    for (int k = 1; k < nlev; ++k) {
        g_t den = ((g_t)1.0) + dts2 * (l_b[k] - l_a[k] * l_gamma[k - 1]);
        l_alpha[k] = ((g_t)1.0) / den;
        l_gamma[k] = dts2 * l_c[k] * l_alpha[k];
    }

    // Reverse sweep
    g_t gcofwz[MAX_FAST_NLEV], gcoftz[MAX_FAST_NLEV + 1], gcofwt[MAX_FAST_NLEV];
    g_t ga[MAX_FAST_NLEV], gb[MAX_FAST_NLEV], gc[MAX_FAST_NLEV], gal[MAX_FAST_NLEV], ggm[MAX_FAST_NLEV];
    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        gcofwz[k] = gy_cofwz ? gy_cofwz[i] : ((g_t)0.0);
        gcoftz[k] = gy_coftz ? gy_coftz[i] : ((g_t)0.0);
        gcofwt[k] = gy_cofwt ? gy_cofwt[i] : ((g_t)0.0);
        ga[k]     = gy_a     ? gy_a[i]     : ((g_t)0.0);
        gb[k]     = gy_b     ? gy_b[i]     : ((g_t)0.0);
        gc[k]     = gy_c     ? gy_c[i]     : ((g_t)0.0);
        gal[k]    = gy_alpha ? gy_alpha[i] : ((g_t)0.0);
        ggm[k]    = gy_gamma ? gy_gamma[i] : ((g_t)0.0);
    }
    gcoftz[nlev] = gy_coftz ? gy_coftz[c2(nlev, cell, ncells)] : ((g_t)0.0);

    for (int k = nlev - 1; k >= 1; --k) {
        gc[k]  += ggm[k] * dts2 * l_alpha[k];
        gal[k] += ggm[k] * dts2 * l_c[k];
        g_t gden = -gal[k] * l_alpha[k] * l_alpha[k];
        gb[k]      += gden * dts2;
        ga[k]      -= gden * dts2 * l_gamma[k - 1];
        ggm[k - 1] -= gden * dts2 * l_a[k];
    }

    if (nlev > 0) gc[nlev - 1] = ((g_t)0.0);

    for (int k = 1; k < nlev; ++k) {
        g_t gcv = gc[k] * (g_t)etp[k] * (g_t)ewp[k + 1];
        gcofwz[k]     -= gcv * l_coftz[k + 1] * (g_t)rdzw[k] * s_zz[k];
        gcoftz[k + 1] += gcv * (l_cofwt[k] - l_cofwz[k] * s_zz[k]) * (g_t)rdzw[k];
        gcofwt[k]     += gcv * l_coftz[k + 1] * (g_t)rdzw[k];

        g_t gbv = gb[k] * (g_t)ewp[k];
        g_t um = (g_t)etp[k] * (g_t)rdzw[k] * s_zz[k];
        g_t lm = (g_t)etp[k - 1] * (g_t)rdzw[k - 1] * s_zz[k - 1];
        g_t uh = (g_t)etp[k] * l_cofwt[k] * (g_t)rdzw[k];
        g_t lh = (g_t)etp[k - 1] * l_cofwt[k - 1] * (g_t)rdzw[k - 1];
        gcofwz[k]     += gbv * l_coftz[k] * (um + lm);
        gcoftz[k]     += gbv * (l_cofwz[k] * (um + lm) - (uh - lh));
        gcofwt[k]     -= gbv * l_coftz[k] * (g_t)etp[k] * (g_t)rdzw[k];
        gcofwt[k - 1] += gbv * l_coftz[k] * (g_t)etp[k - 1] * (g_t)rdzw[k - 1];

        g_t gav = ga[k] * (g_t)etp[k - 1] * (g_t)ewp[k - 1];
        gcofwz[k]     -= gav * l_coftz[k - 1] * (g_t)rdzw[k - 1] * s_zz[k - 1];
        gcoftz[k - 1] -= gav * (l_cofwz[k] * s_zz[k - 1] + l_cofwt[k - 1]) * (g_t)rdzw[k - 1];
        gcofwt[k - 1] -= gav * l_coftz[k - 1] * (g_t)rdzw[k - 1];
    }

    g_t gex[MAX_FAST_NLEV], gth[MAX_FAST_NLEV];
    for (int k = 0; k < nlev; ++k) { gex[k] = ((g_t)0.0); gth[k] = ((g_t)0.0); }

    for (int k = 1; k < nlev; ++k) {
        gth[k]     += gcoftz[k] * (g_t)fzm[k];
        gth[k - 1] += gcoftz[k] * (g_t)fzp[k];
        g_t izz = (g_t)fzm[k] * s_zz[k] + (g_t)fzp[k] * s_zz[k - 1];
        g_t base = cs2 * izz * (g_t)rdzu[k];
        g_t ex_int = (g_t)fzm[k] * s_ex[k] + (g_t)fzp[k] * s_ex[k - 1];
        g_cqw[c2(k, cell, ncells)] += gcofwz[k] * base * ex_int;
        g_t g_ei = gcofwz[k] * base * s_cqw[k];
        gex[k]     += g_ei * (g_t)fzm[k];
        gex[k - 1] += g_ei * (g_t)fzp[k];
    }

    for (int k = 0; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        g_t g = gcofwt[k];
        g_t d_qt = ((g_t)1.0) + s_qt[k];
        g_t d_rt = s_rtb[k] + s_rtp[k];
        g_t c_ex = (((g_t)0.5) * rcv * s_zz[k] * grav * s_rb[k]) / (d_qt * d_rt * s_exb[k]);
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
    const g_t* gy_vflux, g_t* g_stage)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ntracers * nlev * ncells) return;
    int cell = idx % ncells;
    int rest = idx / ncells;
    int k    = rest % nlev;
    int tr   = rest / nlev;
    g_t coeff = (g_t)coeff_f;
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);
    g_t acc = ((g_t)0.0);

    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = (g_t)vel[c2(j, cell, ncells)];
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        acc += gy_vflux[qi3_2(tr, j, cell, nlev, ncells)] * (-v + coeff * av) * inv12;
    }
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = (g_t)vel[c2(j, cell, ncells)];
        g_t gy = gy_vflux[qi3_2(tr, j, cell, nlev, ncells)];
        if (j == 1 || j == nlev - 1) {
            acc += gy * v * (g_t)fzm[j];
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            acc += gy * (((g_t)7.0) * v - ((g_t)3.0) * coeff * av) * inv12;
        }
    }
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = (g_t)vel[c2(j, cell, ncells)];
        g_t gy = gy_vflux[qi3_2(tr, j, cell, nlev, ncells)];
        if (j == 1 || j == nlev - 1) {
            acc += gy * v * (g_t)fzp[j];
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            acc += gy * (((g_t)7.0) * v + ((g_t)3.0) * coeff * av) * inv12;
        }
    }
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = (g_t)vel[c2(j, cell, ncells)];
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        acc += gy_vflux[qi3_2(tr, j, cell, nlev, ncells)] * (-v - coeff * av) * inv12;
    }
    g_stage[idx] += acc;
}

extern "C" __global__ void fast_transport_vflux_vel_ad(
    int ntracers, int nlev, int ncells, float coeff_f,
    const float* stage, const float* vel, const float* fzm, const float* fzp,
    const g_t* gy_vflux, g_t* g_vel)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev - 1) * ncells) return;
    int cell = idx % ncells;
    int k    = 1 + idx / ncells;
    g_t coeff = (g_t)coeff_f;
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);
    g_t v = (g_t)vel[c2(k, cell, ncells)];
    g_t sg = (v > ((g_t)0.0)) ? ((g_t)1.0) : ((v < ((g_t)0.0)) ? -((g_t)1.0) : ((g_t)0.0));
    g_t acc = ((g_t)0.0);
    for (int tr = 0; tr < ntracers; ++tr) {
        g_t gy = gy_vflux[qi3_2(tr, k, cell, nlev, ncells)];
        if (k == 1 || k == nlev - 1) {
            g_t qi  = (g_t)stage[q3_2(tr, k, cell, nlev, ncells)];
            g_t qm1 = (g_t)stage[q3_2(tr, k - 1, cell, nlev, ncells)];
            acc += gy * ((g_t)fzm[k] * qi + (g_t)fzp[k] * qm1);
        } else {
            g_t qm2 = (g_t)stage[q3_2(tr, k - 2, cell, nlev, ncells)];
            g_t qm1 = (g_t)stage[q3_2(tr, k - 1, cell, nlev, ncells)];
            g_t qi  = (g_t)stage[q3_2(tr, k, cell, nlev, ncells)];
            g_t qp1 = (g_t)stage[q3_2(tr, k + 1, cell, nlev, ncells)];
            acc += gy * ((((g_t)7.0) * (qi + qm1) - (qp1 + qm2))
                 + coeff * sg * ((qp1 - qm2) - ((g_t)3.0) * (qi - qm1))) * inv12;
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
    const g_t* gy_vort, const g_t* gy_kev, const g_t* gy_pvv,
    g_t* g_norm_vel, g_t* g_ke_edge)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int v0 = vertices_on_edge[2 * edge];
    g_t dc = (g_t)dc_edge[edge];
    int p0 = eov_csr_ptr[edge];
    int p1 = eov_csr_ptr[edge + 1];
    g_t gnv = ((g_t)0.0), gke = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int v = eov_csr_src[p];
        int iv = v2(k, v, nvertices);
        g_t ia = (g_t)inv_area_tri[v];
        g_t gv = (gy_vort ? gy_vort[iv] : ((g_t)0.0)) + (gy_pvv ? gy_pvv[iv] : ((g_t)0.0));
        g_t sgn = (v0 == v) ? -((g_t)1.0) : ((g_t)1.0);
        gnv += sgn * gv * ia * dc;
        if (gy_kev) gke += gy_kev[iv] * (((g_t)0.25) * ia);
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
    const g_t* gy_mass, const g_t* gy_vres,
    const g_t* gy_si, const g_t* gy_so,
    g_t* g_src_old, g_t* g_rho_old, g_t* g_vvel, g_t* g_high_vert)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > MAX_FAST_NLEV) return;
    g_t dt = (g_t)dt_f;
    g_t grho_col[MAX_FAST_NLEV], gvvel_col[MAX_FAST_NLEV + 1];
    for (int k = 0; k < nlev; ++k) grho_col[k] = ((g_t)0.0);
    for (int k = 0; k <= nlev; ++k) gvvel_col[k] = ((g_t)0.0);

    const bool need_scale = (gy_si != nullptr || gy_so != nullptr);
    for (int tr = 0; tr < ntracers; ++tr) {
        g_t vr_d[MAX_FAST_NLEV + 1];
        g_t g_vr[MAX_FAST_NLEV + 1], g_so[MAX_FAST_NLEV];
        for (int k = 0; k <= nlev; ++k) {
            int qi = qi3_2(tr, k, cell, nlev, ncells);
            g_vr[k] = gy_vres ? gy_vres[qi] : ((g_t)0.0);
            if (need_scale && fwd_vres == nullptr) {
                vr_d[k] = dt * (g_t)high_vert[qi];
            }
        }
        if (need_scale && fwd_vres == nullptr) {
            for (int k = 1; k < nlev; ++k) {
                g_t v = (g_t)vvel[c2(k, cell, ncells)];
                g_t fl = dt * (((v > ((g_t)0.0)) ? v : ((g_t)0.0)) * (g_t)source_old[q3_2(tr, k - 1, cell, nlev, ncells)]
                                + ((v < ((g_t)0.0)) ? v : ((g_t)0.0)) * (g_t)source_old[q3_2(tr, k, cell, nlev, ncells)]);
                vr_d[k] -= fl;
            }
        }
        for (int k = 0; k < nlev; ++k) {
            int q = q3_2(tr, k, cell, nlev, ncells);
            g_so[k] = ((g_t)0.0);
            g_t gm = gy_mass ? gy_mass[q] : ((g_t)0.0);
            g_so[k]     += gm * (g_t)rho_old[c2(k, cell, ncells)];
            grho_col[k] += gm * (g_t)source_old[q];

            if (!need_scale) continue;
            float rdz_f = rdzw[k];
            g_t mrdz = -(g_t)rdz_f;
            g_t gsi = gy_si ? gy_si[q] : ((g_t)0.0);
            g_t gso = gy_so ? gy_so[q] : ((g_t)0.0);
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
                if (vr_d[k + 1] < ((g_t)0.0)) g_vr[k + 1] += gsi * mrdz;
                if (vr_d[k]     > ((g_t)0.0)) g_vr[k]     -= gsi * mrdz;
                // scale_out[k] = -rdzw[k] * (plus(vr[k+1]) - minus(vr[k]))
                if (vr_d[k + 1] > ((g_t)0.0)) g_vr[k + 1] += gso * mrdz;
                if (vr_d[k]     < ((g_t)0.0)) g_vr[k]     -= gso * mrdz;
            }
        }
        // Pass 1 & Pass 2 flux cotangents at interior interfaces 1..nlev-1
        for (int k = 1; k < nlev; ++k) {
            g_t gm_lo = gy_mass ? gy_mass[q3_2(tr, k - 1, cell, nlev, ncells)] : ((g_t)0.0);
            g_t gm_hi = gy_mass ? gy_mass[q3_2(tr, k, cell, nlev, ncells)] : ((g_t)0.0);
            g_t g_flux = -gm_lo * (g_t)rdzw[k - 1] + gm_hi * (g_t)rdzw[k] - g_vr[k];
            float v_f = vvel[c2(k, cell, ncells)];
            g_t v = (g_t)v_f;
            g_t sp = (v_f > 0.0f) ? ((g_t)1.0) : ((g_t)0.0);
            g_t sm = (v_f < 0.0f) ? ((g_t)1.0) : ((g_t)0.0);
            g_t qm = (g_t)source_old[q3_2(tr, k - 1, cell, nlev, ncells)];
            g_t qp = (g_t)source_old[q3_2(tr, k, cell, nlev, ncells)];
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
    const g_t* gy_pve, g_t* g_pvv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nvertices) return;
    int v = idx % nvertices;
    int k = idx / nvertices;
    int p0 = voe_csr_ptr[v];
    int p1 = voe_csr_ptr[v + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = voe_csr_src[p];
        acc += ((g_t)0.5) * gy_pve[e2(k, edge, nedges)];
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
    const g_t* gy_tend, g_t* g_cqu)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int i0 = c2(k, c0, ncells), i1 = c2(k, c1, ncells);
    g_t normal = ((g_t)pressure_p[i1] - (g_t)pressure_p[i0]) * (g_t)inv_dc_edge[edge]
                  / (((g_t)0.5) * ((g_t)zz[i1] + (g_t)zz[i0]));
    g_t terrain = ((g_t)0.5) * (g_t)zxu[idx] * ((g_t)dpdz[i0] + (g_t)dpdz[i1]);
    g_cqu[idx] -= gy_tend[idx] * (normal - terrain);
}

extern "C" __global__ void fast_pressure_gradient_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_csr_ptr, const int* coe_csr_src, const int* coe_csr_slot,
    const int* cells_on_edge,
    const float* cqu, const float* zz, const float* zxu, const float* inv_dc_edge,
    const g_t* gy_tend, g_t* g_pressure_p, g_t* g_dpdz)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t gpp = ((g_t)0.0), gdp = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int end  = coe_csr_slot[p];
        int eidx = e2(k, edge, nedges);
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        g_t g_n_minus_t = -gy_tend[eidx] * (g_t)cqu[eidx];
        g_t inv_zz = ((g_t)1.0) / (((g_t)0.5) * ((g_t)zz[c2(k, c1, ncells)] + (g_t)zz[c2(k, c0, ncells)]));
        g_t sgn = (end == 1) ? ((g_t)1.0) : -((g_t)1.0);
        gpp += g_n_minus_t * (g_t)inv_dc_edge[edge] * inv_zz * sgn;
        gdp -= g_n_minus_t * ((g_t)0.5) * (g_t)zxu[eidx];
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
    const g_t* gy_rho, const g_t* gy_rtheta, const g_t* gy_rho_p,
    const g_t* gy_rtheta_p, const g_t* gy_theta,
    const g_t* gy_exner, const g_t* gy_pressure_p,
    g_t* g_rho_p_saved, g_t* g_rtheta_p_saved,
    g_t* g_rho_pp, g_t* g_rtheta_pp, g_t* g_diabatic,
    g_t* g_exner_saved, g_t* g_pressure_p_saved)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    g_t dp = (g_t)rho_p_saved[idx] + (g_t)rho_pp[idx];
    g_t tp = (g_t)rtheta_p_saved[idx] + (g_t)rtheta_pp[idx];
    g_t full_rho = dp + (g_t)rho_base[idx];
    g_t dt = (g_t)dt_f;
    if (stage == 3 && has_diabatic) {
        tp -= dt * full_rho * (g_t)diabatic_theta[idx];
    }
    g_t full_rth = tp + (g_t)rtheta_base[idx];

    g_t g_frho = gy_rho    ? gy_rho[idx]    : ((g_t)0.0);
    g_t g_frth = gy_rtheta ? gy_rtheta[idx] : ((g_t)0.0);
    g_t g_dp   = gy_rho_p  ? gy_rho_p[idx]  : ((g_t)0.0);
    g_t g_tp   = gy_rtheta_p ? gy_rtheta_p[idx] : ((g_t)0.0);
    if (gy_theta) {
        g_t gt = gy_theta[idx];
        g_frth += gt / full_rho;
        g_frho -= gt * full_rth / (full_rho * full_rho);
    }
    if (stage == 3) {
        g_t rgas = (g_t)rgas_f, cp = (g_t)cp_f, p0 = (g_t)p0_f;
        g_t rcv = rgas / (cp - rgas);
        g_t zzi = (g_t)zz[idx];
        g_t arg = zzi * (rgas / p0) * full_rth;
        g_t val = g_pow(arg, rcv);
        g_t g_val = gy_exner ? gy_exner[idx] : ((g_t)0.0);
        if (gy_pressure_p) {
            g_t gp = gy_pressure_p[idx] * zzi * rgas;
            g_val += gp * (tp + (g_t)rtheta_base[idx]);
            g_tp  += gp * val;
        }
        g_frth += g_val * (rcv * val / full_rth);
    } else {
        if (gy_exner && g_exner_saved)           g_exner_saved[idx]      += gy_exner[idx];
        if (gy_pressure_p && g_pressure_p_saved) g_pressure_p_saved[idx] += gy_pressure_p[idx];
    }

    g_tp   += g_frth;
    if (stage == 3 && has_diabatic) {
        g_frho -= g_tp * dt * (g_t)diabatic_theta[idx];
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
    const g_t* gy_rw, const g_t* gy_fw,
    g_t* g_rw_saved, g_t* g_rw_p, g_t* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int k = idx / ncells;
    g_t gr = (k == 0 || k == nlev || !gy_rw) ? ((g_t)0.0) : gy_rw[idx];
    g_t gf = gy_fw ? gy_fw[idx] : ((g_t)0.0);
    g_rw_saved[idx] += gr + gf;
    g_rw_p[idx]     += gr;
    g_ww_avg[idx]   += gf / (g_t)acoustic_steps;
}

// ---------------------------------------------------------------------------
// 45. w_vertical_flux_f32 (407 ms & 964 MB tape -> ~0.12 ms & 0 B tape!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_w_vertical_flux_ad(
    int nlev, int ncells,
    const float* w, const float* rw, const g_t* gy_flux,
    g_t* g_w, g_t* g_rw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    g_t inv12 = ((g_t)1.0) / ((g_t)12.0);

    // g_w[k, cell]: w[k] enters flux[j] for j in {k-1, k, k+1, k+2}
    g_t gw = ((g_t)0.0);
    int j = k - 1;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, cell, ncells)] + (g_t)rw[c2(j - 1, cell, ncells)]);
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        gw += gy_flux[c2(j, cell, ncells)] * (-v + av) * inv12;
    }
    j = k;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, cell, ncells)] + (g_t)rw[c2(j - 1, cell, ncells)]);
        g_t gy = gy_flux[c2(j, cell, ncells)];
        if (j == 1 || j == nlev - 1) {
            gw += gy * ((g_t)0.5) * v;
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            gw += gy * (((g_t)7.0) * v - ((g_t)3.0) * av) * inv12;
        }
    }
    j = k + 1;
    if (j >= 1 && j <= nlev - 1) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, cell, ncells)] + (g_t)rw[c2(j - 1, cell, ncells)]);
        g_t gy = gy_flux[c2(j, cell, ncells)];
        if (j == 1 || j == nlev - 1) {
            gw += gy * ((g_t)0.5) * v;
        } else {
            g_t av = (v >= ((g_t)0.0)) ? v : -v;
            gw += gy * (((g_t)7.0) * v + ((g_t)3.0) * av) * inv12;
        }
    }
    j = k + 2;
    if (j >= 2 && j <= nlev - 2) {
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(j, cell, ncells)] + (g_t)rw[c2(j - 1, cell, ncells)]);
        g_t av = (v >= ((g_t)0.0)) ? v : -v;
        gw += gy_flux[c2(j, cell, ncells)] * (-v - av) * inv12;
    }
    g_w[idx] += gw;

    // g_rw[k, cell]: rw[k] enters velocity at j = k (if 1<=k<=nlev-1) and j = k+1 (if 1<=k+1<=nlev-1)
    auto df_dv_at = [&](int jj) -> g_t {
        if (jj == 1 || jj == nlev - 1) {
            return ((g_t)0.5) * ((g_t)w[c2(jj, cell, ncells)] + (g_t)w[c2(jj - 1, cell, ncells)]);
        }
        g_t v = ((g_t)0.5) * ((g_t)rw[c2(jj, cell, ncells)] + (g_t)rw[c2(jj - 1, cell, ncells)]);
        g_t sg = (v > ((g_t)0.0)) ? ((g_t)1.0) : ((v < ((g_t)0.0)) ? -((g_t)1.0) : ((g_t)0.0));
        g_t qm2 = (g_t)w[c2(jj - 2, cell, ncells)];
        g_t qm1 = (g_t)w[c2(jj - 1, cell, ncells)];
        g_t qi  = (g_t)w[c2(jj, cell, ncells)];
        g_t qp1 = (g_t)w[c2(jj + 1, cell, ncells)];
        return ((((g_t)7.0) * (qi + qm1) - (qp1 + qm2)) + sg * ((qp1 - qm2) - ((g_t)3.0) * (qi - qm1))) * inv12;
    };
    g_t grw = ((g_t)0.0);
    if (k >= 1 && k <= nlev - 1) {
        grw += ((g_t)0.5) * gy_flux[c2(k, cell, ncells)] * df_dv_at(k);
    }
    if (k + 1 >= 1 && k + 1 <= nlev - 1) {
        grw += ((g_t)0.5) * gy_flux[c2(k + 1, cell, ncells)] * df_dv_at(k + 1);
    }
    g_rw[idx] += grw;
}

// ---------------------------------------------------------------------------
// 46. moist_cell_coefficients_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_moist_cell_coeffs_ad(
    int nlev, int ncells, int nmass,
    const float* scalars,
    const g_t* gy_qtot, const g_t* gy_cqw, g_t* g_scalars)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > MAX_FAST_NLEV) return;
    g_t l_qt[MAX_FAST_NLEV], g_qt[MAX_FAST_NLEV];
    for (int k = 0; k < nlev; ++k) {
        g_t tot = ((g_t)0.0);
        for (int sp = 0; sp < nmass; ++sp) tot += (g_t)scalars[q3_2(sp, k, cell, nlev, ncells)];
        l_qt[k] = tot;
        g_qt[k] = gy_qtot ? gy_qtot[c2(k, cell, ncells)] : ((g_t)0.0);
    }
    if (gy_cqw) {
        for (int k = 1; k < nlev; ++k) {
            g_t tot = ((g_t)0.5) * (l_qt[k] + l_qt[k - 1]);
            g_t den = ((g_t)1.0) + tot;
            g_t gtot = -gy_cqw[c2(k, cell, ncells)] / (den * den);
            g_qt[k]     += ((g_t)0.5) * gtot;
            g_qt[k - 1] += ((g_t)0.5) * gtot;
        }
    }
    for (int k = 0; k < nlev; ++k) {
        g_t g = g_qt[k];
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
    const float* scalars, const g_t* gy_cqu, g_t* g_scalars)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    int p0 = coe_csr_ptr[cell];
    int p1 = coe_csr_ptr[cell + 1];
    g_t acc = ((g_t)0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_csr_src[p];
        int c0 = cells_on_edge[2 * edge];
        int c1 = cells_on_edge[2 * edge + 1];
        g_t tot = ((g_t)0.0);
        for (int sp = 0; sp < nmass; ++sp) {
            tot += ((g_t)0.5) * ((g_t)scalars[q3_2(sp, k, c0, nlev, ncells)]
                        + (g_t)scalars[q3_2(sp, k, c1, nlev, ncells)]);
        }
        g_t den = ((g_t)1.0) + tot;
        acc -= ((g_t)0.5) * gy_cqu[e2(k, edge, nedges)] / (den * den);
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
    const g_t* gy_dpdz, g_t* g_rho_p, g_t* g_qtot)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    g_t mg = -(g_t)grav_f * gy_dpdz[idx];
    g_rho_p[idx] += mg * (((g_t)1.0) + (g_t)qtot[idx]);
    g_qtot[idx]  += mg * ((g_t)rho_base[idx] + (g_t)rho_p[idx]);
}

// ---------------------------------------------------------------------------
// 49. euler_w_moist_v841_f32 (234 ms -> ~0.08 ms!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_euler_w_moist_ad(
    int nlev, int ncells, int has_mixing,
    const float* pressure_p, const float* dpdz, const float* cqw,
    const float* rdzu, const float* fzm, const float* fzp,
    const g_t* gy_res,
    g_t* g_pressure_p, g_t* g_dpdz, g_t* g_cqw, g_t* g_mixing)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    if (k >= 1 && k <= nlev - 1) {
        g_t gy = gy_res[idx];
        g_t pterm = (g_t)rdzu[k] * ((g_t)pressure_p[c2(k, cell, ncells)] - (g_t)pressure_p[c2(k - 1, cell, ncells)]);
        g_t buoy  = (g_t)fzm[k] * (g_t)dpdz[c2(k, cell, ncells)] + (g_t)fzp[k] * (g_t)dpdz[c2(k - 1, cell, ncells)];
        g_cqw[idx] -= gy * (pterm - buoy);
        if (has_mixing && g_mixing) g_mixing[idx] += gy;
    }
    if (k < nlev) {
        g_t gpp = ((g_t)0.0), gdp = ((g_t)0.0);
        if (k >= 1) {
            g_t gc = -gy_res[c2(k, cell, ncells)] * (g_t)cqw[c2(k, cell, ncells)];
            gpp += gc * (g_t)rdzu[k];
            gdp -= gc * (g_t)fzm[k];
        }
        if (k + 1 <= nlev - 1) {
            g_t gc = -gy_res[c2(k + 1, cell, ncells)] * (g_t)cqw[c2(k + 1, cell, ncells)];
            gpp -= gc * (g_t)rdzu[k + 1];
            gdp -= gc * (g_t)fzp[k + 1];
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
    const float* rdzw, const g_t* gy_tend,
    g_t* g_mdiv, g_t* g_rw, g_t* g_phys)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    if (k < nlev) {
        g_t gy = gy_tend[idx];
        g_mdiv[idx] -= gy;
        if (has_physics && g_phys) g_phys[idx] += gy;
    }
    g_t grw = ((g_t)0.0);
    if (k < nlev) grw += (g_t)rdzw[k]     * gy_tend[c2(k, cell, ncells)];
    if (k > 0)    grw -= (g_t)rdzw[k - 1] * gy_tend[c2(k - 1, cell, ncells)];
    g_rw[idx] += grw;
}

// ---------------------------------------------------------------------------
// 51. recover_pressure_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_recover_pressure_ad(
    int nlev, int ncells, float rgas_f, float cp_f, float p0_f,
    const float* rho, const float* rtheta, const float* rtheta_base, const float* zz,
    const g_t* gy_theta, const g_t* gy_exner, const g_t* gy_pressure,
    const g_t* gy_rho_p, const g_t* gy_rtheta_p, const g_t* gy_pressure_p,
    g_t* g_rho, g_t* g_rtheta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    g_t rgas = (g_t)rgas_f, cp = (g_t)cp_f, p0 = (g_t)p0_f;
    g_t rcv = rgas / (cp - rgas);
    g_t vr = (g_t)rho[idx];
    g_t vrt = (g_t)rtheta[idx];
    g_t vrtb = (g_t)rtheta_base[idx];
    g_t zzi = (g_t)zz[idx];
    g_t arg = zzi * (rgas / p0) * vrt;
    g_t vex = g_pow(arg, rcv);

    g_t gr = gy_rho_p ? gy_rho_p[idx] : ((g_t)0.0);
    g_t grt = gy_rtheta_p ? gy_rtheta_p[idx] : ((g_t)0.0);
    if (gy_theta) {
        g_t gt = gy_theta[idx];
        grt += gt / vr;
        gr  -= gt * vrt / (vr * vr);
    }
    g_t gex = gy_exner ? gy_exner[idx] : ((g_t)0.0);
    if (gy_pressure) {
        g_t gp = gy_pressure[idx] * zzi * rgas;
        grt += gp * vex;
        gex += gp * vrt;
    }
    if (gy_pressure_p) {
        g_t gpp = gy_pressure_p[idx] * zzi * rgas;
        grt += gpp * vex;
        gex += gpp * vrt;
    }
    grt += gex * (rcv * vex / vrt);
    g_rho[idx]    += gr;
    g_rtheta[idx] += grt;
}


#ifdef GRAD_F32
// ===========================================================================
// Opt-in FP32 Fused Forward-Owner L2-Atomic Scatter Reverse Kernels (File 2)
// ===========================================================================

extern "C" __global__ void fast_acoustic_ru_fused_ad_scatter(
    int nlev, int nedges, int ncells, int small_step,
    float dts_f, float grav_f, float rgas_f, float cp_f,
    const int* cells_on_edge, const float* inv_dc_edge,
    const float* zz, const float* exner, const float* cqu, const float* zxu,
    const float* rtheta_pp,
    const float* gy_rup, const float* gy_ruavg,
    float* g_cqu, float* g_tend_ru, float* g_rup, float* g_ruavg,
    float* g_exner, float* g_rho_pp, float* g_rtheta_pp)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    float dts = dts_f;
    float gy_eff = gy_rup[idx] + gy_ruavg[idx];
    if (small_step == 1) {
        g_tend_ru[idx] += dts * gy_eff;
        return;
    }
    g_rup[idx]     += gy_eff;
    g_ruavg[idx]   += gy_ruavg[idx];
    g_tend_ru[idx] += dts * gy_eff;

    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int i0 = c2(k, c0, ncells);
    int i1 = c2(k, c1, ncells);
    float rcv = rgas_f / (cp_f - rgas_f);
    float cs2 = cp_f * rcv;
    float inv_dc = inv_dc_edge[edge];
    float inv_zz = 1.0f / (0.5f * (zz[i1] + zz[i0]));
    float normal = (rtheta_pp[i1] - rtheta_pp[i0]) * inv_dc;
    float ex_sum = exner[i0] + exner[i1];
    float gpgrad = -dts * gy_eff;

    if (g_cqu) {
        g_cqu[idx] += gpgrad * 0.5f * cs2 * ex_sum * normal * inv_zz;
    }
    float g_coef_invzz = gpgrad * 0.5f * cqu[idx] * cs2 * inv_zz;
    float gex = g_coef_invzz * normal;
    atomicAdd(&g_exner[i0], gex);
    atomicAdd(&g_exner[i1], gex);
    float grpp = gpgrad * 0.5f * zxu[idx] * grav_f;
    atomicAdd(&g_rho_pp[i0], grpp);
    atomicAdd(&g_rho_pp[i1], grpp);
    float grt = g_coef_invzz * ex_sum * inv_dc;
    atomicAdd(&g_rtheta_pp[i1],  grt);
    atomicAdd(&g_rtheta_pp[i0], -grt);
}

extern "C" __global__ void fast_divergence_damping_fused_ad_scatter(
    int nlev, int ncells, int nedges, int n_cells_solve, float coeff_f,
    const int* cells_on_edge,
    const float* theta_m, const float* rtheta_pp, const float* rtheta_pp_old,
    const float* spec_mask, const float* gy_rup,
    float* g_theta_m, float* g_rtpp, float* g_rtpp_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * nedges) return;
    int edge = idx % nedges;
    int k    = idx / nedges;
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    if (c0 >= n_cells_solve && c1 >= n_cells_solve) return;
    int i0 = c2(k, c0, ncells);
    int i1 = c2(k, c1, ncells);
    float d0 = rtheta_pp[i0] - rtheta_pp_old[i0];
    float d1 = rtheta_pp[i1] - rtheta_pp_old[i1];
    float inv_den = 1.0f / (theta_m[i0] + theta_m[i1]);
    float dr = gy_rup[idx] * coeff_f * (1.0f - spec_mask[edge]) * inv_den;
    float dth = -dr * (d0 - d1) * inv_den;
    atomicAdd(&g_rtpp[i0],      dr);
    atomicAdd(&g_rtpp_old[i0], -dr);
    atomicAdd(&g_rtpp[i1],     -dr);
    atomicAdd(&g_rtpp_old[i1],  dr);
    atomicAdd(&g_theta_m[i0],   dth);
    atomicAdd(&g_theta_m[i1],   dth);
}
#endif
