// SPDX-License-Identifier: Apache-2.0
//
// EXPERIMENTAL, opt-in (--compiled-dycore-kernels hoisted), off by default: level-hoisted binary32 reverses of
// ten kernels of the v8.4.1 dry dynamical-core step, in place of their gather reverses
// (mpas_v841_fast_gather_ad.cu). The maths of each is the transpose of hex's own forward kernel; what differs from
// the gather reverses is the layout: each thread holds 4 or 8 levels of one edge or cell, so the mesh connectivity
// and the advection weights are read once for those levels (edge-major copies of the static tables), and the
// scatter to neighbours adds with atomicAdd in binary32.
//
// What that costs, and why the option is off by default:
//   - binary32 throughout (the gradient type must be f32); no instruction is binary64;
//   - atomicAdd's order is not fixed, so two runs of the same reverse differ in their last bits (not bit-repeatable),
//     and the gradient is not byte-equal to the gather reverses' (it differs by binary32 rounding);
//   - zz is held static (mesh geometry): acoustic_column_post_w gives it no gradient, as the gather reverse does not.
//
// No pointer carries a restrict qualifier. NVRTC only (hexcore.ad.compiled.kernels.mpas_v841_hoisted).
__device__ __forceinline__ int c2(int k, int c, int nc) { return k * nc + c; }
__device__ __forceinline__ int e2(int k, int e, int ne) { return k * ne + e; }
__device__ __forceinline__ int v2(int k, int v, int nv) { return k * nv + v; }
__device__ __forceinline__ int q3(int tr, int k, int c, int nl, int nc) { return (tr * nl + k) * nc + c; }
__device__ __forceinline__ int qe3(int tr, int k, int e, int nl, int ne) { return (tr * nl + k) * ne + e; }
__device__ __forceinline__ int qi3(int tr, int k, int c, int nl, int nc) { return (tr * (nl + 1) + k) * nc + c; }

// =========================================================================
// theta_edge_flux_hoist_f32: 8 levels a thread, advection weights read edge-major (width, nedges)
// =========================================================================
extern "C" __global__ void hoist_theta_edge_flux_ad(
    int nlev, int ncells, int nedges, int width, int rk_step, float coeff_f,
    const float* theta, const float* theta_saved,
    const float* ru, const float* ru_saved,
    const float* dv_edge, const int* cells_on_edge,
    const float* adv_t, const float* adv3_t,
    const int* n_adv, const int* adv_cells_t,
    const float* gy_flux,
    float* g_theta, float* g_theta_saved,
    float* g_ru, float* g_ru_saved)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float gy_r[LPT], ru_r[LPT], cf_r[LPT], gyru_r[LPT], eth_r[LPT];
    bool any_nz = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gy = gy_flux[idx];
            float rk = ru[idx];
            gy_r[j] = gy;
            ru_r[j] = rk;
            cf_r[j] = coeff_f * copysignf(1.0f, rk);
            gyru_r[j] = gy * rk;
            eth_r[j] = 0.0f;
            if (gy != 0.0f) any_nz = true;
        } else {
            gy_r[j] = 0.0f; ru_r[j] = 0.0f; cf_r[j] = 0.0f; gyru_r[j] = 0.0f; eth_r[j] = 0.0f;
        }
    }
    if (!any_nz) return;

    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = s * nedges + edge;
        int cell = adv_cells_t[off];
        float a0 = adv_t[off];
        float a3 = adv3_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev && gy_r[j] != 0.0f) {
                float wa = a0 + cf_r[j] * a3;
                int cidx = c2(k, cell, ncells);
                eth_r[j] += wa * theta[cidx];
                atomicAdd(&g_theta[cidx], gyru_r[j] * wa);
            }
        }
    }

    int c0 = 0, c1 = 0;
    float hdv = 0.0f;
    if (rk_step > 1) {
        c0 = cells_on_edge[2 * edge];
        c1 = cells_on_edge[2 * edge + 1];
        hdv = 0.5f * dv_edge[edge];
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev && gy_r[j] != 0.0f) {
            int idx = e2(k, edge, nedges);
            float gru = gy_r[j] * eth_r[j];
            if (rk_step > 1) {
                int i0 = c2(k, c0, ncells);
                int i1 = c2(k, c1, ncells);
                float corr = gy_r[j] * hdv * (theta_saved[i0] + theta_saved[i1]);
                gru -= corr;
                if (g_ru_saved) g_ru_saved[idx] += corr;
                if (g_theta_saved) {
                    float gts = gy_r[j] * hdv * (ru_saved[idx] - ru_r[j]);
                    atomicAdd(&g_theta_saved[i0], gts);
                    atomicAdd(&g_theta_saved[i1], gts);
                }
            }
            g_ru[idx] += gru;
        }
    }
}

// =========================================================================
// w_edge_flux_hoist_f32: 8 interfaces a thread, advection weights read edge-major (width, nedges)
// =========================================================================
extern "C" __global__ void hoist_w_edge_flux_ad(
    int nlev, int ncells, int nedges, int width, float coeff_f,
    const float* w, const float* ru,
    const float* fzm, const float* fzp,
    const float* adv_t, const float* adv3_t,
    const int* n_adv, const int* adv_cells_t,
    const float* gy_flux,
    float* g_w, float* g_ru)
{
    constexpr int LPT = 8;
    int nk = nlev - 1;
    int nchunks = (nk + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = 1 + (tid / nedges) * LPT;

    float gy_r[LPT], cf_r[LPT], gyru_r[LPT], ew_r[LPT], fzm_r[LPT], fzp_r[LPT];
    bool any_nz = false;
    float ru_prev = (k0 - 1 < nlev) ? ru[e2(k0 - 1, edge, nedges)] : 0.0f;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int eidx = e2(k, edge, nedges);
            float gy = gy_flux[eidx];
            float ru_k = ru[eidx];
            float fzm_k = fzm[k], fzp_k = fzp[k];
            float ru_int = fzm_k * ru_k + fzp_k * ru_prev;
            ru_prev = ru_k;
            gy_r[j] = gy;
            fzm_r[j] = fzm_k;
            fzp_r[j] = fzp_k;
            cf_r[j] = coeff_f * copysignf(1.0f, ru_int);
            gyru_r[j] = gy * ru_int;
            ew_r[j] = 0.0f;
            if (gy != 0.0f) any_nz = true;
        } else {
            gy_r[j] = 0.0f; cf_r[j] = 0.0f; gyru_r[j] = 0.0f; ew_r[j] = 0.0f;
            fzm_r[j] = 0.0f; fzp_r[j] = 0.0f;
        }
    }
    if (!any_nz) return;

    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = s * nedges + edge;
        int cell = adv_cells_t[off];
        float a0 = adv_t[off];
        float a3 = adv3_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev && gy_r[j] != 0.0f) {
                float wa = a0 + cf_r[j] * a3;
                int cidx = c2(k, cell, ncells);
                ew_r[j] += wa * w[cidx];
                atomicAdd(&g_w[cidx], gyru_r[j] * wa);
            }
        }
    }

    // levels inside a thread's chunk touch only this edge's g_ru[k-1] and g_ru[k]: a plain add there; the two chunk
    // ends are shared with the neighbouring chunks and add atomically
    float carry_next = 0.0f;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float g_ru_int = gy_r[j] * ew_r[j];
            if (j == 0) {
                if (g_ru_int != 0.0f) atomicAdd(&g_ru[e2(k - 1, edge, nedges)], g_ru_int * fzp_r[j]);
            } else {
                // the carry of level k-1
                float prev_val = carry_next + g_ru_int * fzp_r[j];
                if (prev_val != 0.0f) g_ru[e2(k - 1, edge, nedges)] += prev_val;
            }
            carry_next = g_ru_int * fzm_r[j];
            if (j == LPT - 1 || k == nlev - 1) {
                if (carry_next != 0.0f) atomicAdd(&g_ru[e2(k, edge, nedges)], carry_next);
            }
        }
    }
}

// =========================================================================
// vector_momentum_hoist_v841_f32: 4 levels a thread, edges-on-edge read edge-major (max_edges2, nedges)
// =========================================================================
extern "C" __global__ void hoist_vector_momentum_ad(
    int nlev, int ncells, int nedges, int max_edges2, int has_initial,
    const float* u, const float* rho_edge,
    const float* pv_edge, const float* kinetic,
    const float* mass_div,
    const int* cells_on_edge,
    const int* eoe_t, const int* n_edges_on_edge,
    const float* woe_t, const float* inv_dc_edge,
    const float* reference_u, const float* f_edge,
    const float* gy_res,
    float* g_u, float* g_rho_edge, float* g_pv_edge,
    float* g_kinetic, float* g_mass_div, float* g_init)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float gy_r[LPT], pv_s[LPT], gyrho_r[LPT], q_r[LPT], sum_wu_r[LPT];
    bool any_nz = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gy = gy_res[idx];
            gy_r[j] = gy;
            pv_s[j] = pv_edge[idx];
            gyrho_r[j] = gy * rho_edge[idx];
            q_r[j] = 0.0f;
            sum_wu_r[j] = 0.0f;
            if (gy != 0.0f) any_nz = true;
        } else {
            gy_r[j] = 0.0f; pv_s[j] = 0.0f; gyrho_r[j] = 0.0f; q_r[j] = 0.0f; sum_wu_r[j] = 0.0f;
        }
    }
    if (!any_nz) return;

    float fe = f_edge[edge];
    float inv_dc = inv_dc_edge[edge];
    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int cnt = n_edges_on_edge[edge];

    for (int s = 0; s < cnt; ++s) {
        int off = s * nedges + edge;
        int nb = eoe_t[off];
        float wt = woe_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev && gy_r[j] != 0.0f) {
                int nb_idx = e2(k, nb, nedges);
                float u_nb = u[nb_idx];
                float pv_nb = pv_edge[nb_idx];
                q_r[j] += wt * u_nb * 0.5f * (pv_s[j] + pv_nb) - wt * reference_u[nb_idx] * fe;
                sum_wu_r[j] += wt * u_nb;
                float gq = gyrho_r[j] * wt * 0.5f;
                atomicAdd(&g_u[nb_idx], gq * (pv_s[j] + pv_nb));
                atomicAdd(&g_pv_edge[nb_idx], gq * u_nb);
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev && gy_r[j] != 0.0f) {
            int idx = e2(k, edge, nedges);
            int i0 = c2(k, c0, ncells);
            int i1 = c2(k, c1, ncells);
            float grad = (kinetic[i1] - kinetic[i0]) * inv_dc;
            g_rho_edge[idx] += gy_r[j] * (q_r[j] - grad);
            if (has_initial && g_init) g_init[idx] += gy_r[j];
            atomicAdd(&g_pv_edge[idx], 0.5f * gyrho_r[j] * sum_wu_r[j]);
            float gke = gyrho_r[j] * inv_dc;
            atomicAdd(&g_kinetic[i0],  gke);
            atomicAdd(&g_kinetic[i1], -gke);
            float gmd = -0.5f * gy_r[j] * u[idx];
            atomicAdd(&g_mass_div[i0], gmd);
            atomicAdd(&g_mass_div[i1], gmd);
            atomicAdd(&g_u[idx], -0.5f * gy_r[j] * (mass_div[i0] + mass_div[i1]));
        }
    }
}

// =========================================================================
// transport_edge_values_hoist_v841: 4 levels a thread, the cotangents of up to 8 tracers held in registers
// =========================================================================
extern "C" __global__ void hoist_transport_edge_values_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* velocity,
    const float* adv_t, const float* adv3_t,
    const float* gy_edge_values, float* g_stage)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float cf_r[LPT];
    float gy_r[LPT][8];
    bool any_nz = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            cf_r[j] = coeff_f * copysignf(1.0f, velocity[e2(k, edge, nedges)]);
            #pragma unroll
            for (int tr = 0; tr < 8; ++tr) {
                float g = (tr < ntracers) ? gy_edge_values[qe3(tr, k, edge, nlev, nedges)] : 0.0f;
                gy_r[j][tr] = g;
                if (g != 0.0f) any_nz = true;
            }
        } else {
            cf_r[j] = 0.0f;
            #pragma unroll
            for (int tr = 0; tr < 8; ++tr) gy_r[j][tr] = 0.0f;
        }
    }
    if (!any_nz) return;

    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = s * nedges + edge;
        int cell = adv_cells_t[off];
        float a0 = adv_t[off];
        float a3 = adv3_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float w = a0 + cf_r[j] * a3;
                #pragma unroll
                for (int tr = 0; tr < 8; ++tr) {
                    if (tr < ntracers && gy_r[j][tr] != 0.0f) {
                        atomicAdd(&g_stage[q3(tr, k, cell, nlev, ncells)], w * gy_r[j][tr]);
                    }
                }
            }
        }
    }
}

// =========================================================================
// transport_edge_values_mono_hoist_v841: 4 levels a thread, the cotangents of up to 8 tracers held in registers
// =========================================================================
extern "C" __global__ void hoist_transport_edge_values_mono_ad(
    int ntracers, int nlev, int ncells, int nedges, float coeff_f,
    const int* n_adv, const int* adv_cells_t,
    const float* stage, const float* velocity,
    const float* adv_t, const float* adv3_t,
    const float* gy_edge_values,
    float* g_stage, float* g_velocity)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float vel_r[LPT], cf_r[LPT], gvel_r[LPT];
    float gy_r[LPT][8];
    bool any_nz = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gvel_r[j] = 0.0f;
        if (k < nlev) {
            float v = velocity[e2(k, edge, nedges)];
            vel_r[j] = v;
            cf_r[j] = coeff_f * copysignf(1.0f, v);
            #pragma unroll
            for (int tr = 0; tr < 8; ++tr) {
                float g = (tr < ntracers) ? gy_edge_values[qe3(tr, k, edge, nlev, nedges)] : 0.0f;
                gy_r[j][tr] = g;
                if (g != 0.0f) any_nz = true;
            }
        } else {
            vel_r[j] = 0.0f; cf_r[j] = 0.0f;
            #pragma unroll
            for (int tr = 0; tr < 8; ++tr) gy_r[j][tr] = 0.0f;
        }
    }
    if (!any_nz) return;

    int cnt = n_adv[edge];
    for (int s = 0; s < cnt; ++s) {
        int off = s * nedges + edge;
        int cell = adv_cells_t[off];
        float a0 = adv_t[off];
        float a3 = adv3_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float w = a0 + cf_r[j] * a3;
                float vw = vel_r[j] * w;
                float dot_tr = 0.0f;
                #pragma unroll
                for (int tr = 0; tr < 8; ++tr) {
                    if (tr < ntracers && gy_r[j][tr] != 0.0f) {
                        int sidx = q3(tr, k, cell, nlev, ncells);
                        dot_tr += stage[sidx] * gy_r[j][tr];
                        atomicAdd(&g_stage[sidx], vw * gy_r[j][tr]);
                    }
                }
                gvel_r[j] += w * dot_tr;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev && gvel_r[j] != 0.0f) {
            g_velocity[e2(k, edge, nedges)] += gvel_r[j];
        }
    }
}

// =========================================================================
// acoustic_column_post_w_v841: one thread an interface; zz is mesh geometry (static), so it gets no gradient
// =========================================================================
extern "C" __global__ void hoist_acoustic_column_post_w_ad(
    int nlev, int ncells, float dts,
    const float* zz, const float* rho_zz,
    const float* fzm, const float* fzp,
    const float* dss, const float* w,
    const float* ewp,
    const float* gy_rw_p, const float* gy_ww_avg,
    float* g_rho_zz, float* g_w,
    float* g_rw, float* g_rw_save,
    float* g_rw_p, float* g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;

    if (k == 0 || k == nlev) {
        g_rw_p[idx]   += gy_rw_p[idx];
        g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        float gy_ww = gy_ww_avg[idx];
        float gy_eff = gy_rw_p[idx] + ewp[k] * gy_ww;
        g_ww_avg[idx] += gy_ww;
        float dss_i = dss[idx];
        if (dss_i == 0.0f) {
            g_rw_p[idx] += gy_eff;
        } else {
            int im = c2(k - 1, cell, ncells);
            float zz_int  = fzm[k] * zz[idx]     + fzp[k] * zz[im];
            float rho_int = fzm[k] * rho_zz[idx] + fzp[k] * rho_zz[im];
            float inv_den = 1.0f / (1.0f + dts * dss_i);
            g_rw_p[idx]    += gy_eff * inv_den;
            float g_dsav   = gy_eff * (inv_den - 1.0f);
            g_rw_save[idx] += g_dsav;
            g_rw[idx]      -= g_dsav;
            g_w[idx]       -= gy_eff * inv_den * dts * dss_i * zz_int * rho_int;
        }
    }

    if (k < nlev) {
        float grho_acc = 0.0f;
        if (k >= 1) {
            float dss_i = dss[idx];
            if (dss_i != 0.0f) {
                int im = c2(k - 1, cell, ncells);
                float zz_int  = fzm[k] * zz[idx] + fzp[k] * zz[im];
                float inv_den = 1.0f / (1.0f + dts * dss_i);
                float gy_eff  = gy_rw_p[idx] + ewp[k] * gy_ww_avg[idx];
                float coef    = -gy_eff * inv_den * dts * dss_i * w[idx];
                grho_acc += coef * zz_int * fzm[k];
            }
        }
        if (k + 1 < nlev) {
            int ip = c2(k + 1, cell, ncells);
            float dss_p = dss[ip];
            if (dss_p != 0.0f) {
                float zz_int  = fzm[k + 1] * zz[ip] + fzp[k + 1] * zz[idx];
                float inv_den = 1.0f / (1.0f + dts * dss_p);
                float gy_eff  = gy_rw_p[ip] + ewp[k + 1] * gy_ww_avg[ip];
                float coef    = -gy_eff * inv_den * dts * dss_p * w[ip];
                grho_acc += coef * zz_int * fzp[k + 1];
            }
        }
        if (grho_acc != 0.0f) g_rho_zz[idx] += grho_acc;
    }
}

// =========================================================================
// acoustic_column_sweep_v841: one thread a column, the reverse of the tridiagonal sweep (at most 64 levels)
// =========================================================================
extern "C" __global__ void hoist_acoustic_column_sweep_ad(
    int nlev, int ncells, float dts,
    const float* a_tri, const float* alpha_tri,
    const float* gamma_tri, const float* rw_p_in,
    const float* gy_rw_p,
    float* g_a_tri, float* g_alpha_tri,
    float* g_gamma_tri, float* g_rw_p)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    float dts2 = dts * dts;
    float y[65], z[65], gy[65];
    for (int k = 0; k <= nlev; ++k) {
        int i = c2(k, cell, ncells);
        y[k]  = rw_p_in[i];
        gy[k] = gy_rw_p[i];
    }
    for (int k = 1; k < nlev; ++k) {
        int i = c2(k, cell, ncells);
        y[k] = (y[k] - (dts2 * a_tri[i]) * y[k - 1]) * alpha_tri[i];
    }
    z[nlev] = y[nlev];
    for (int k = nlev - 1; k >= 0; --k) {
        int i = c2(k, cell, ncells);
        z[k] = y[k] - gamma_tri[i] * z[k + 1];
    }
    for (int k = 0; k <= nlev - 1; ++k) {
        int i = c2(k, cell, ncells);
        float gk = gy[k];
        if (g_gamma_tri) g_gamma_tri[i] -= gk * z[k + 1];
        gy[k + 1] -= gamma_tri[i] * gk;
    }
    for (int k = nlev - 1; k >= 1; --k) {
        int i = c2(k, cell, ncells);
        float gk = gy[k];
        float y_in_k = rw_p_in[i];
        float y_prev = y[k - 1];
        float a_k    = a_tri[i];
        float al_k   = alpha_tri[i];
        if (g_alpha_tri) g_alpha_tri[i] += gk * (y_in_k - dts2 * a_k * y_prev);
        float t = gk * al_k;
        if (g_a_tri) g_a_tri[i] -= t * dts2 * y_prev;
        gy[k - 1] -= t * dts2 * a_k;
        gy[k] = t;
    }
    for (int k = 0; k <= nlev; ++k) {
        g_rw_p[c2(k, cell, ncells)] += gy[k];
    }
}

// =========================================================================
// pv_apvm_v841_f32: one kernel, 8 levels a thread
// =========================================================================
extern "C" __global__ void hoist_pv_apvm_ad(
    int nlev, int ncells, int nedges, int nverts, float scale,
    const float* u, const float* v,
    const float* pv_v, const float* pv_c,
    const int* voe, const int* coe,
    const float* inv_dc, const float* inv_dv,
    const float* gy_pve, const float* gy_gn, const float* gy_gt,
    float* g_u, float* g_v,
    float* g_pv_v, float* g_pv_c, float* g_pve)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int v0 = voe[2 * edge];
    int v1 = voe[2 * edge + 1];
    int c0 = coe[2 * edge];
    int c1 = coe[2 * edge + 1];
    float idc = inv_dc[edge];
    float idv = inv_dv[edge];

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float g_p = gy_pve[idx];
            float g_n_in = gy_gn ? gy_gn[idx] : 0.0f;
            float g_t_in = gy_gt ? gy_gt[idx] : 0.0f;
            if (g_p == 0.0f && g_n_in == 0.0f && g_t_in == 0.0f) continue;

            int ci0 = c2(k, c0, ncells), ci1 = c2(k, c1, ncells);
            int vi0 = v2(k, v0, nverts), vi1 = v2(k, v1, nverts);
            if (g_p != 0.0f) {
                float gn = (pv_c[ci1] - pv_c[ci0]) * idc;
                float gt = (pv_v[vi1] - pv_v[vi0]) * idv;
                g_pve[idx] += g_p;
                g_u[idx]   -= g_p * scale * gn;
                g_v[idx]   -= g_p * scale * gt;
            }
            float g_gn = g_n_in - g_p * scale * u[idx];
            float g_gt = g_t_in - g_p * scale * v[idx];
            if (g_gn != 0.0f) {
                float dc = g_gn * idc;
                atomicAdd(&g_pv_c[ci1],  dc);
                atomicAdd(&g_pv_c[ci0], -dc);
            }
            if (g_gt != 0.0f) {
                float dv = g_gt * idv;
                atomicAdd(&g_pv_v[vi1],  dv);
                atomicAdd(&g_pv_v[vi0], -dv);
            }
        }
    }
}

// =========================================================================
// recover_terrain_w_f32: one thread a cell and level
// =========================================================================
extern "C" __global__ void hoist_recover_terrain_w_ad(
    int nlev, int ncells, int nedges, int max_edges,
    float cf1, float cf2, float cf3,
    const float* rho, const float* ru,
    const float* rw, const float* zz,
    const float* fzm, const float* fzp,
    const int* eoc_t, const int* n_eoc,
    const float* esign_t,
    const float* zb_cell, const float* zb3_cell,
    const float* gy_w,
    float* g_rho, float* g_ru, float* g_rw)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;
    float gy = gy_w[idx];
    if (gy == 0.0f) return;

    int cnt = n_eoc[cell];
    if (k == 0) {
        float bden = cf1 * rho[cell] + cf2 * rho[ncells + cell] + cf3 * rho[2 * ncells + cell];
        float inv_bden = 1.0f / bden;
        float g_inv_d = gy * inv_bden;
        float val = 0.0f;
        for (int s = 0; s < cnt; ++s) {
            int e = eoc_t[s * ncells + cell];
            float fl = cf1 * ru[e] + cf2 * ru[nedges + e] + cf3 * ru[2 * nedges + e];
            int m_aos = cell * max_edges + s;
            float coef = esign_t[s * ncells + cell] * (zb_cell[m_aos] + copysignf(1.0f, fl) * zb3_cell[m_aos]);
            val += coef * fl;
            float gfl = g_inv_d * coef;
            atomicAdd(&g_ru[e],              gfl * cf1);
            atomicAdd(&g_ru[nedges + e],     gfl * cf2);
            atomicAdd(&g_ru[2 * nedges + e], gfl * cf3);
        }
        float gr = -gy * (val * inv_bden * inv_bden);
        atomicAdd(&g_rho[cell],              gr * cf1);
        atomicAdd(&g_rho[ncells + cell],     gr * cf2);
        atomicAdd(&g_rho[2 * ncells + cell], gr * cf3);
    } else {
        int im = c2(k - 1, cell, ncells);
        float fzm_k = fzm[k], fzp_k = fzp[k];
        float zm = fzm_k * zz[idx] + fzp_k * zz[im];
        float rm = fzm_k * rho[idx] + fzp_k * rho[im];
        float inv_rm = 1.0f / rm;
        float g_inv_d = gy * inv_rm;
        g_rw[idx] += g_inv_d / zm;
        float val = rw[idx] / zm;
        int m_base = (k * ncells + cell) * max_edges;
        for (int s = 0; s < cnt; ++s) {
            int e = eoc_t[s * ncells + cell];
            int ek = k * nedges + e;
            int ekm1 = (k - 1) * nedges + e;
            float fl = fzm_k * ru[ek] + fzp_k * ru[ekm1];
            int m_aos = m_base + s;
            float coef = esign_t[s * ncells + cell] * (zb_cell[m_aos] + copysignf(1.0f, fl) * zb3_cell[m_aos]);
            val += coef * fl;
            float gfl = g_inv_d * coef;
            atomicAdd(&g_ru[ek],   gfl * fzm_k);
            atomicAdd(&g_ru[ekm1], gfl * fzp_k);
        }
        float gr = -gy * (val * inv_rm * inv_rm);
        atomicAdd(&g_rho[idx], gr * fzm_k);
        atomicAdd(&g_rho[im],  gr * fzp_k);
    }
}

// =========================================================================
// transport_standard_finish_elem_v841: one thread a cell and level, the cell's edges read once for every tracer
// (at most 10 edges a cell)
// =========================================================================
extern "C" __global__ void hoist_transport_std_finish_ad(
    int ntracers, int nlev, int ncells, int nedges, float dt,
    const int* n_edges_on_cell,
    const int* edges_on_cell_t,
    const float* acoustic_sign_t,
    const float* inv_area_cell,
    const float* velocity,
    const float* edge_values,
    const float* vertical_flux,
    const float* rdzw,
    const float* old_q,
    const float* rho_old,
    const float* target_density,
    const float* source,
    const float* gy_out,
    float* g_old,
    float* g_rho_old,
    float* g_target_density,
    float* g_source,
    float* g_vflux,
    float* g_velocity,
    float* g_edge_values)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    float ia = inv_area_cell[cell];
    float rdzw_k = rdzw[k];
    float rho_o = rho_old[idx];
    float rho_n = target_density[idx];
    float inv_rn = 1.0f / rho_n;
    int cnt = n_edges_on_cell[cell];

    int edges[10];
    float sgn[10], vel[10], gvel_acc[10];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int e = edges_on_cell_t[m];
        edges[s] = e;
        sgn[s] = -acoustic_sign_t[m];
        vel[s] = velocity[e2(k, e, nedges)];
        gvel_acc[s] = 0.0f;
    }

    float grho_o = 0.0f;
    float grho_n = 0.0f;
    float dt_ia_inv_rn = dt * ia * inv_rn;
    float dt_rdzw_inv_rn = dt * rdzw_k * inv_rn;

    for (int tr = 0; tr < ntracers; ++tr) {
        int qi = q3(tr, k, cell, nlev, ncells);
        float gy = gy_out[qi];
        if (gy == 0.0f) continue;

        float g_num = gy * inv_rn;
        float horiz = 0.0f;
        float w_base = gy * dt_ia_inv_rn;
        for (int s = 0; s < cnt; ++s) {
            int qe = qe3(tr, k, edges[s], nlev, nedges);
            float ev = edge_values[qe];
            horiz += (sgn[s] * vel[s]) * ev;
            float term = w_base * sgn[s];
            atomicAdd(&g_edge_values[qe], term * vel[s]);
            gvel_acc[s] += term * ev;
        }

        int v_lo = qi3(tr, k, cell, nlev, ncells);
        int v_hi = qi3(tr, k + 1, cell, nlev, ncells);
        float vert = rdzw_k * (vertical_flux[v_hi] - vertical_flux[v_lo]);
        float num  = old_q[qi] * rho_o + dt * (horiz * ia + source[qi] - vert);

        g_old[qi]    += g_num * rho_o;
        g_source[qi] += g_num * dt;
        grho_o       += g_num * old_q[qi];
        grho_n       -= gy * num * inv_rn * inv_rn;

        float gv = gy * dt_rdzw_inv_rn;
        atomicAdd(&g_vflux[v_lo],  gv);
        atomicAdd(&g_vflux[v_hi], -gv);
    }

    g_rho_old[idx]        += grho_o;
    g_target_density[idx] += grho_n;
    for (int s = 0; s < cnt; ++s) {
        if (gvel_acc[s] != 0.0f) {
            atomicAdd(&g_velocity[e2(k, edges[s], nedges)], gvel_acc[s]);
        }
    }
}
