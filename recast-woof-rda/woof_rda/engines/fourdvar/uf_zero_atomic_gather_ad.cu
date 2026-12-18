// ============================================================================
// Pure-FP32 (0 double, 0 atomicAdd) Level-Hoisted SOA Gather, Fused Acoustic
// Column, and Exact Zero-Primal Frozen-FCT Dycore AD Kernels
// Target: Blackwell sm_120 (RTX PRO 6000) / sm_103 (B300)
//
// Invariants:
//   - 0 atomicAdd sites (100% deterministic gather, zero L2/SM atomic stalls)
//   - 0 FP64 types / 0 unsuffixed float literals (ptx_zero_f64_verified == True)
//   - Exact partitioned/halo topology via static SOA padded transpose tables
//   - First-write overwrite support via `accum_mask` (bit i: 0 => =, 1 => +=)
//     eliminating first-write cp.zeros memset + RMW zero-read HBM traffic (3x)
// ============================================================================

__device__ __forceinline__ int c2(int k, int c, int nc) { return k * nc + c; }
__device__ __forceinline__ int e2(int k, int e, int ne) { return k * ne + e; }
__device__ __forceinline__ int v2(int k, int v, int nv) { return k * nv + v; }
__device__ __forceinline__ int q3(int tr, int k, int c, int nl, int nc) { return (tr * nl + k) * nc + c; }
__device__ __forceinline__ int qe3(int tr, int k, int e, int nl, int ne) { return (tr * nl + k) * ne + e; }
__device__ __forceinline__ int qi3(int tr, int k, int c, int nl, int nc) { return (tr * (nl + 1) + k) * nc + c; }

__device__ __forceinline__ void store_grad(float* __restrict__ dst, int idx, float val, int accum) {
    if (accum) dst[idx] += val;
    else       dst[idx]  = val;
}

// store_grad's word with 0 added: -0 made 0, every other word as store_grad writes it (0 + x, what an add to a zeroed
// buffer gives)
__device__ __forceinline__ void store_grad_p0(float* __restrict__ dst, int idx, float val, int accum) {
    float v = accum ? dst[idx] + val : val;
    dst[idx] = v + 0.0f;
}

// ============================================================================
// 1A. acoustic_ru_v841 (12x/step at n_sub=2, 21x/step at n_sub=4) — EDGE PASS
//     Replaces LPT=1 fast_acoustic_ru_fused_ad_scatter (6 atomicAdd sites!)
// ============================================================================
extern "C" __global__ void uf_acoustic_ru_gather_edge_ad(
    int nlev, int nedges, int ncells, int small_step, int accum_mask,
    float dts, float rgas, float cp_v,
    const int*   __restrict__ cells_on_edge,
    const float* __restrict__ inv_dc_edge,
    const float* __restrict__ zz,
    const float* __restrict__ exner,
    const float* __restrict__ rtheta_pp,
    const float* __restrict__ gy_rup,
    const float* __restrict__ gy_ruavg,
    float* __restrict__ g_cqu,
    float* __restrict__ g_tend_ru,
    float* __restrict__ g_rup,
    float* __restrict__ g_ruavg)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int acc_cqu  = (accum_mask >> 0) & 1;
    int acc_tru  = (accum_mask >> 1) & 1;
    int acc_rup  = (accum_mask >> 2) & 1;
    int acc_ravg = (accum_mask >> 3) & 1;
    int p0_rup   = (accum_mask >> 4) & 1;   // ru_p's gradient with 0 added (WOOF_RDA_DYN_DAMP_P0)

    if (small_step == 1) {
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int idx = e2(k, edge, nedges);
                float gy_p = gy_rup   ? gy_rup[idx]   : 0.0f;
                float gy_a = gy_ruavg ? gy_ruavg[idx] : 0.0f;
                store_grad(g_tend_ru, idx, dts * (gy_p + gy_a), acc_tru);
            }
        }
        return;
    }

    int c0 = 0, c1 = 0;
    float inv_dc = 0.0f;
    float half_cs2 = 0.5f * cp_v * (rgas / (cp_v - rgas));
    if (g_cqu) {
        c0 = cells_on_edge[2 * edge];
        c1 = cells_on_edge[2 * edge + 1];
        inv_dc = inv_dc_edge[edge];
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gy_p = gy_rup   ? gy_rup[idx]   : 0.0f;
            float gy_a = gy_ruavg ? gy_ruavg[idx] : 0.0f;
            float gy_eff = gy_p + gy_a;
            if (g_ruavg) store_grad(g_ruavg, idx, gy_a, acc_ravg);
            if (g_rup) {
                if (p0_rup) store_grad_p0(g_rup, idx, gy_eff, acc_rup);
                else        store_grad(g_rup,    idx, gy_eff, acc_rup);
            }
            store_grad(g_tend_ru, idx, dts * gy_eff, acc_tru);
            if (g_cqu) {
                float gc = 0.0f;
                if (gy_eff != 0.0f) {
                    int i0 = c2(k, c0, ncells);
                    int i1 = c2(k, c1, ncells);
                    float inv_zz = 1.0f / (0.5f * (zz[i1] + zz[i0]));
                    float normal = (rtheta_pp[i1] - rtheta_pp[i0]) * inv_dc;
                    float ex_sum = exner[i0] + exner[i1];
                    gc = (-dts * gy_eff) * half_cs2 * ex_sum * normal * inv_zz;
                }
                store_grad(g_cqu, idx, gc, acc_cqu);
            }
        }
    }
}

// ============================================================================
// 1B. acoustic_ru_v841 (small_step > 1) — ZERO-ATOMIC SOA CELL GATHER PASS
// ============================================================================
extern "C" __global__ void uf_acoustic_ru_gather_cell_ad(
    int nlev, int nedges, int ncells, int accum_mask,
    float dts, float grav, float rgas, float cp_v,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const int*   __restrict__ coe_other_t,
    const float* __restrict__ coe_sgn_invdc_t,
    const float* __restrict__ zz,
    const float* __restrict__ exner,
    const float* __restrict__ cqu,
    const float* __restrict__ zxu,
    const float* __restrict__ rtheta_pp,
    const float* __restrict__ gy_rup,
    const float* __restrict__ gy_ruavg,
    float* __restrict__ g_exner,
    float* __restrict__ g_rho_pp,
    float* __restrict__ g_rtheta_pp)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float half_cs2  = 0.5f * cp_v * (rgas / (cp_v - rgas));
    float half_grav = 0.5f * grav;

    float zz_s[LPT], ex_s[LPT], rt_s[LPT];
    float gex[LPT], grpp[LPT], grtpp[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gex[j] = 0.0f; grpp[j] = 0.0f; grtpp[j] = 0.0f;
        if (k < nlev) {
            int ic = c2(k, cell, ncells);
            zz_s[j] = zz[ic];
            ex_s[j] = exner[ic];
            rt_s[j] = rtheta_pp[ic];
        } else {
            zz_s[j] = 1.0f; ex_s[j] = 0.0f; rt_s[j] = 0.0f;
        }
    }

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge  = coe_edge_t[m];
        int other = coe_other_t[m];
        float sgn_idc = coe_sgn_invdc_t[m]; // +inv_dc if cell==c1 else -inv_dc
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gy_eff = (gy_rup ? gy_rup[eidx] : 0.0f) + (gy_ruavg ? gy_ruavg[eidx] : 0.0f);
                if (gy_eff == 0.0f) continue;
                float gpgrad = -dts * gy_eff;
                int io = c2(k, other, ncells);
                float inv_zz = 1.0f / (0.5f * (zz_s[j] + zz[io]));
                float normal = (rt_s[j] - rtheta_pp[io]) * sgn_idc;
                float g_coef_invzz = gpgrad * half_cs2 * cqu[eidx] * inv_zz;
                gex[j]   += g_coef_invzz * normal;
                grpp[j]  += gpgrad * half_grav * zxu[eidx];
                grtpp[j] += g_coef_invzz * (ex_s[j] + exner[io]) * sgn_idc;
            }
        }
    }

    int acc_ex = (accum_mask >> 0) & 1;
    int acc_rp = (accum_mask >> 1) & 1;
    int acc_rt = (accum_mask >> 2) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int ic = c2(k, cell, ncells);
            store_grad(g_exner,     ic, gex[j],   acc_ex);
            store_grad(g_rho_pp,    ic, grpp[j],  acc_rp);
            store_grad(g_rtheta_pp, ic, grtpp[j], acc_rt);
        }
    }
}

// ============================================================================
// 2. divergence_damping_f32 (12x-24x/step!) — ZERO-ATOMIC SOA CELL GATHER
// ============================================================================
extern "C" __global__ void uf_divergence_damping_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask, float coeff_f,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const int*   __restrict__ coe_other_t,
    const float* __restrict__ coe_damp_sgn_t,
    const float* __restrict__ theta_m,
    const float* __restrict__ rtheta_pp,
    const float* __restrict__ rtheta_pp_old,
    const float* __restrict__ gy_rup,
    float* __restrict__ g_theta_m,
    float* __restrict__ g_rtpp,
    float* __restrict__ g_rtpp_old)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float th_s[LPT], d_s[LPT];
    float gth[LPT], grt[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gth[j] = 0.0f; grt[j] = 0.0f;
        if (k < nlev) {
            int ic = c2(k, cell, ncells);
            th_s[j] = theta_m[ic];
            d_s[j]  = rtheta_pp[ic] - rtheta_pp_old[ic];
        } else {
            th_s[j] = 1.0f; d_s[j] = 0.0f;
        }
    }

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        float dsgn = coe_damp_sgn_t[m]; // +/- (1 - spec_mask[edge]), 0 if skipped
        if (dsgn == 0.0f) continue;
        int edge  = coe_edge_t[m];
        int other = coe_other_t[m];
        float cm_sgn = coeff_f * dsgn;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float gy = gy_rup[e2(k, edge, nedges)];
                if (gy == 0.0f) continue;
                int io = c2(k, other, ncells);
                float d_o = rtheta_pp[io] - rtheta_pp_old[io];
                float inv_den = 1.0f / (th_s[j] + theta_m[io]);
                float gy_inv = gy * inv_den;
                grt[j] += gy_inv * cm_sgn;
                gth[j] -= gy_inv * cm_sgn * (d_s[j] - d_o) * inv_den;
            }
        }
    }

    int acc_th  = (accum_mask >> 0) & 1;
    int acc_rt  = (accum_mask >> 1) & 1;
    int acc_rto = (accum_mask >> 2) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int ic = c2(k, cell, ncells);
            store_grad(g_theta_m,  ic,  gth[j], acc_th);
            store_grad(g_rtpp,     ic,  grt[j], acc_rt);
            store_grad(g_rtpp_old, ic, -grt[j], acc_rto);
        }
    }
}

// ============================================================================
// 3A. acoustic_rs_ts_chunk_v841 (12x/step!) — ZERO-ATOMIC BRANCHLESS EDGE GATHER
// ============================================================================
extern "C" __global__ void uf_acoustic_rs_ts_gather_edge_ad(
    int nlev, int ncells, int nedges, int accum_mask, float dts,
    const int*   __restrict__ cells_on_edge,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const float* __restrict__ eoc_w0,
    const float* __restrict__ eoc_w1,
    const float* __restrict__ theta_m,
    const float* __restrict__ gy_rs,
    const float* __restrict__ gy_ts,
    float* __restrict__ g_ru_p)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int th_c0 = cells_on_edge[2 * edge];
    int th_c1 = cells_on_edge[2 * edge + 1];
    int ec0   = eoc_c0[edge];
    int ec1   = eoc_c1[edge];
    float w0  = -dts * eoc_w0[edge];
    float w1  = -dts * eoc_w1[edge];
    int acc   = accum_mask & 1;

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float th_avg = 0.5f * (theta_m[c2(k, th_c0, ncells)] + theta_m[c2(k, th_c1, ncells)]);
            float acc_v = 0.0f;
            if (ec0 >= 0) {
                int i0 = c2(k, ec0, ncells);
                float gr = gy_rs ? gy_rs[i0] : 0.0f;
                float gt = gy_ts ? gy_ts[i0] : 0.0f;
                acc_v += w0 * (gr + th_avg * gt);
            }
            if (ec1 >= 0) {
                int i1 = c2(k, ec1, ncells);
                float gr = gy_rs ? gy_rs[i1] : 0.0f;
                float gt = gy_ts ? gy_ts[i1] : 0.0f;
                acc_v += w1 * (gr + th_avg * gt);
            }
            store_grad(g_ru_p, e2(k, edge, nedges), acc_v, acc);
        }
    }
}

// ============================================================================
// 3B. acoustic_rs_ts_chunk_v841 (12x/step!) — ZERO-ATOMIC FLATTENED SOA CELL GATHER
// ============================================================================
extern "C" __global__ void uf_acoustic_rs_ts_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask, float dts,
    const int*   __restrict__ rs_cnt,
    const int*   __restrict__ rs_edge_t,
    const int*   __restrict__ rs_other_t,
    const float* __restrict__ rs_wself_t,
    const float* __restrict__ rs_wother_t,
    const float* __restrict__ rdzw,
    const float* __restrict__ cofrz,
    const float* __restrict__ coftz,
    const float* __restrict__ ewm,
    const float* __restrict__ ru_p,
    const float* __restrict__ rw_p,
    const float* __restrict__ gy_rs,
    const float* __restrict__ gy_ts,
    float* __restrict__ g_theta_m,
    float* __restrict__ g_coftz,
    float* __restrict__ g_rw_p,
    float* __restrict__ g_rho_pp,
    float* __restrict__ g_rtheta_pp,
    float* __restrict__ g_tend_rho,
    float* __restrict__ g_tend_rt)
{
    constexpr int LPT = 8;
    int n_if = nlev + 1;
    int nchunks = (n_if + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    if (k0 < nlev) {
        float gt_s[LPT], gth[LPT];
        int acc_rpp = (accum_mask >> 3) & 1;
        int acc_rt  = (accum_mask >> 4) & 1;
        int acc_tr  = (accum_mask >> 5) & 1;
        int acc_trt = (accum_mask >> 6) & 1;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            gth[j] = 0.0f;
            int k = k0 + j;
            if (k < nlev) {
                int ic = c2(k, cell, ncells);
                float gr = gy_rs ? gy_rs[ic] : 0.0f;
                float gt = gy_ts ? gy_ts[ic] : 0.0f;
                gt_s[j] = gt;
                store_grad(g_rho_pp,    ic, gr,       acc_rpp);
                store_grad(g_tend_rho,  ic, dts * gr, acc_tr);
                store_grad(g_rtheta_pp, ic, gt,       acc_rt);
                store_grad(g_tend_rt,   ic, dts * gt, acc_trt);
            } else {
                gt_s[j] = 0.0f;
            }
        }
        int cnt = rs_cnt[cell];
        for (int s = 0; s < cnt; ++s) {
            int m = s * ncells + cell;
            int edge   = rs_edge_t[m];
            int other  = rs_other_t[m];
            float ws   = -dts * rs_wself_t[m];
            float wo   = -dts * rs_wother_t[m];
            #pragma unroll
            for (int j = 0; j < LPT; ++j) {
                int k = k0 + j;
                if (k < nlev) {
                    float gto = (other >= 0 && gy_ts) ? gy_ts[c2(k, other, ncells)] : 0.0f;
                    gth[j] += ru_p[e2(k, edge, nedges)] * (ws * gt_s[j] + wo * gto);
                }
            }
        }
        int acc_thm = (accum_mask >> 0) & 1;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) store_grad(g_theta_m, c2(k, cell, ncells), gth[j], acc_thm);
        }
    }

    int acc_ct = (accum_mask >> 1) & 1;
    int acc_rw = (accum_mask >> 2) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < n_if) {
            int ic = c2(k, cell, ncells);
            float grw = 0.0f, gct = 0.0f;
            float ewm_k = ewm[k];
            float ct_k  = coftz[ic];
            float rw_k  = rw_p[ic];
            if (k < nlev) {
                float gr = gy_rs ? gy_rs[ic] : 0.0f;
                float gt = gy_ts ? gy_ts[ic] : 0.0f;
                grw += gr * (dts * cofrz[k] * ewm_k) + gt * (dts * rdzw[k] * ewm_k * ct_k);
                gct += gt * (dts * rdzw[k] * ewm_k * rw_k);
            }
            if (k > 0) {
                int im = c2(k - 1, cell, ncells);
                float gr = gy_rs ? gy_rs[im] : 0.0f;
                float gt = gy_ts ? gy_ts[im] : 0.0f;
                grw -= gr * (dts * cofrz[k - 1] * ewm_k) + gt * (dts * rdzw[k - 1] * ewm_k * ct_k);
                gct -= gt * (dts * rdzw[k - 1] * ewm_k * rw_k);
            }
            store_grad(g_rw_p, ic, grw, acc_rw);
            if (g_coftz) store_grad(g_coftz, ic, gct, acc_ct);
        }
    }
}

// ============================================================================
// 4. FUSED 4-KERNEL ACOUSTIC COLUMN AD (12x/step at n_sub=2, 21x/step at n_sub=4)
//    Fuses: acoustic_column_post_rt -> post_w -> sweep -> pre (MAX_NLEV=64)
// ============================================================================
extern "C" __global__ void uf_acoustic_column_fused_ad(
    int nlev, int ncells, float dts,
    const float* __restrict__ zz,
    const float* __restrict__ rdzw,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ dss,
    const float* __restrict__ etp,
    const float* __restrict__ etm,
    const float* __restrict__ ewm,
    const float* __restrict__ ewp,
    const float* __restrict__ cofrz,
    const float* __restrict__ rho_zz,
    const float* __restrict__ w,
    const float* __restrict__ rs,
    const float* __restrict__ ts,
    const float* __restrict__ cofwr,
    const float* __restrict__ cofwz,
    const float* __restrict__ cofwt,
    const float* __restrict__ coftz,
    const float* __restrict__ a_tri,
    const float* __restrict__ alpha_tri,
    const float* __restrict__ gamma_tri,
    const float* __restrict__ rw_p_pre_sweep,
    const float* __restrict__ rw_p_post_w,
    const float* __restrict__ rho_pp_in,
    const float* __restrict__ rtheta_pp_in,
    const float* __restrict__ gy_rho_pp_out,
    const float* __restrict__ gy_rtheta_pp_out,
    const float* __restrict__ gy_rw_p_out,
    const float* __restrict__ gy_ww_avg_out,
    float* __restrict__ g_rs,
    float* __restrict__ g_ts,
    float* __restrict__ g_coftz,
    float* __restrict__ g_rho_zz,
    float* __restrict__ g_w,
    float* __restrict__ g_rw,
    float* __restrict__ g_rw_save,
    float* __restrict__ g_a_tri,
    float* __restrict__ g_alpha_tri,
    float* __restrict__ g_gamma_tri,
    float* __restrict__ g_tend_rw,
    float* __restrict__ g_cofwr,
    float* __restrict__ g_cofwz,
    float* __restrict__ g_cofwt,
    float* __restrict__ g_rw_p_in,
    float* __restrict__ g_rho_pp_in,
    float* __restrict__ g_rtheta_pp_in,
    float* __restrict__ g_ww_avg_in)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;

    float gy_rwp[65];
    float gy_ww[65];
    float y[65];
    float z[65];

    // --- Stage A: reverse of acoustic_column_post_rt_v841 ---
    float gr_prev = 0.0f, gt_prev = 0.0f;
    for (int k = 0; k <= nlev; ++k) {
        int ic = c2(k, cell, ncells);
        float gr_cur = (k < nlev && gy_rho_pp_out)    ? gy_rho_pp_out[ic]    : 0.0f;
        float gt_cur = (k < nlev && gy_rtheta_pp_out) ? gy_rtheta_pp_out[ic] : 0.0f;
        float ewp_k  = ewp[k];
        float grw_rt = 0.0f;
        float gct_rt = 0.0f;
        float ct_k   = coftz[ic];
        float rwp_k  = rw_p_post_w[ic];
        if (k < nlev) {
            grw_rt += gr_cur * (dts * cofrz[k] * ewp_k) + gt_cur * (dts * rdzw[k] * ewp_k * ct_k);
            gct_rt += gt_cur * (dts * rdzw[k] * ewp_k * rwp_k);
        }
        if (k > 0) {
            grw_rt -= gr_prev * (dts * cofrz[k - 1] * ewp_k) + gt_prev * (dts * rdzw[k - 1] * ewp_k * ct_k);
            gct_rt -= gt_prev * (dts * rdzw[k - 1] * ewp_k * rwp_k);
        }
        if (g_coftz && gct_rt != 0.0f) g_coftz[ic] += gct_rt;
        gy_rwp[k] = (gy_rw_p_out ? gy_rw_p_out[ic] : 0.0f) + grw_rt;
        gy_ww[k]  = (gy_ww_avg_out ? gy_ww_avg_out[ic] : 0.0f);
        gr_prev = gr_cur;
        gt_prev = gt_cur;
    }

    // --- Stage B: reverse of acoustic_column_post_w_v841 (dss==0 fast skip, 1 write/level) ---
    float grho_prev = 0.0f;
    for (int k = 1; k < nlev; ++k) {
        int ic = c2(k, cell, ncells);
        float gy_eff = gy_rwp[k] + ewp[k] * gy_ww[k];
        float dss_i = dss[ic];
        float grho_cur = 0.0f;
        if (dss_i == 0.0f) {
            gy_rwp[k] = gy_eff;
        } else {
            int im = c2(k - 1, cell, ncells);
            float zz_int  = fzm[k] * zz[ic]     + fzp[k] * zz[im];
            float rho_int = fzm[k] * rho_zz[ic] + fzp[k] * rho_zz[im];
            float inv_den = 1.0f / (1.0f + dts * dss_i);
            gy_rwp[k] = gy_eff * inv_den;
            float g_dsav = gy_eff * (inv_den - 1.0f);
            g_rw_save[ic] += g_dsav;
            g_rw[ic]      -= g_dsav;
            g_w[ic]       -= gy_eff * inv_den * dts * dss_i * zz_int * rho_int;
            float coef = -gy_eff * inv_den * dts * dss_i * w[ic] * zz_int;
            grho_prev += coef * fzp[k];
            grho_cur   = coef * fzm[k];
        }
        if (g_rho_zz && grho_prev != 0.0f) g_rho_zz[c2(k - 1, cell, ncells)] += grho_prev;
        grho_prev = grho_cur;
    }
    if (g_rho_zz && grho_prev != 0.0f) g_rho_zz[c2(nlev - 1, cell, ncells)] += grho_prev;

    // --- Stage C: reverse of acoustic_column_sweep_v841 (pure FP32 Thomas AD) ---
    float dts2 = dts * dts;
    for (int k = 0; k <= nlev; ++k) {
        y[k] = rw_p_pre_sweep[c2(k, cell, ncells)];
    }
    for (int k = 1; k < nlev; ++k) {
        int ic = c2(k, cell, ncells);
        y[k] = (y[k] - (dts2 * a_tri[ic]) * y[k - 1]) * alpha_tri[ic];
    }
    z[nlev] = y[nlev];
    for (int k = nlev - 1; k >= 0; --k) {
        int ic = c2(k, cell, ncells);
        z[k] = y[k] - gamma_tri[ic] * z[k + 1];
    }
    for (int k = 0; k <= nlev - 1; ++k) {
        int ic = c2(k, cell, ncells);
        float gk = gy_rwp[k];
        if (g_gamma_tri) g_gamma_tri[ic] -= gk * z[k + 1];
        gy_rwp[k + 1] -= gamma_tri[ic] * gk;
    }
    for (int k = nlev - 1; k >= 1; --k) {
        int ic = c2(k, cell, ncells);
        float gk = gy_rwp[k];
        float y_in_k = rw_p_pre_sweep[ic];
        float y_prev = y[k - 1];
        float a_k    = a_tri[ic];
        float al_k   = alpha_tri[ic];
        if (g_alpha_tri) g_alpha_tri[ic] += gk * (y_in_k - dts2 * a_k * y_prev);
        float t = gk * al_k;
        if (g_a_tri) g_a_tri[ic] -= t * dts2 * y_prev;
        gy_rwp[k - 1] -= t * dts2 * a_k;
        gy_rwp[k] = t;
    }

    // --- Stage D: reverse of acoustic_column_pre_v841 (FUSED with post_rt g_rs/g_ts!) ---
    for (int k = 0; k <= nlev; ++k) {
        int ic = c2(k, cell, ncells);
        float grw_k = gy_rwp[k];
        float gww_k = gy_ww[k];
        if (k == 0 || k == nlev) {
            g_rw_p_in[ic]   += grw_k;
            g_ww_avg_in[ic] += gww_k;
        } else {
            int im = c2(k - 1, cell, ncells);
            g_ww_avg_in[ic] += gww_k;
            g_rw_p_in[ic]   += grw_k + ewm[k] * gww_k;
            float g_in = dts * grw_k;
            g_tend_rw[ic] += g_in;
            if (g_cofwz || g_cofwr) {
                float th_imp = etp[k] * zz[ic] * ts[ic] - etp[k - 1] * zz[im] * ts[im];
                float th_exp = etm[k] * zz[ic] * rtheta_pp_in[ic] - etm[k - 1] * zz[im] * rtheta_pp_in[im];
                float dn_imp = etp[k] * rs[ic] + etp[k - 1] * rs[im];
                float dn_exp = etm[k] * rho_pp_in[ic] + etm[k - 1] * rho_pp_in[im];
                if (g_cofwz) g_cofwz[ic] -= g_in * (th_imp + th_exp);
                if (g_cofwr) g_cofwr[ic] -= g_in * (dn_imp + dn_exp);
            }
        }
        if (k < nlev) {
            float grs_tot  = gy_rho_pp_out    ? gy_rho_pp_out[ic]    : 0.0f;
            float gts_tot  = gy_rtheta_pp_out ? gy_rtheta_pp_out[ic] : 0.0f;
            float grpp_tot = 0.0f, grtpp_tot = 0.0f, gcwt_tot = 0.0f;
            float zz_k  = zz[ic];
            float etp_k = etp[k], etm_k = etm[k];
            float heat_k = etp_k * ts[ic] + etm_k * rtheta_pp_in[ic];
            float cwt_k = cofwt[ic];
            if (k >= 1) {
                float g_in = dts * gy_rwp[k];
                float cwz  = cofwz[ic];
                float cwr  = cofwr[ic];
                gts_tot   += g_in * (-cwz * etp_k * zz_k + cwt_k * etp_k);
                grtpp_tot += g_in * (-cwz * etm_k * zz_k + cwt_k * etm_k);
                grs_tot   += g_in * (-cwr * etp_k);
                grpp_tot  += g_in * (-cwr * etm_k);
                gcwt_tot  += g_in * heat_k;
            }
            if (k + 1 < nlev) {
                int ip = c2(k + 1, cell, ncells);
                float g_in = dts * gy_rwp[k + 1];
                float cwz  = cofwz[ip];
                float cwr  = cofwr[ip];
                gts_tot   += g_in * (+cwz * etp_k * zz_k + cwt_k * etp_k);
                grtpp_tot += g_in * (+cwz * etm_k * zz_k + cwt_k * etm_k);
                grs_tot   += g_in * (-cwr * etp_k);
                grpp_tot  += g_in * (-cwr * etm_k);
                gcwt_tot  += g_in * heat_k;
            }
            g_rs[ic]           += grs_tot;
            g_ts[ic]           += gts_tot;
            g_rho_pp_in[ic]    += grpp_tot;
            g_rtheta_pp_in[ic] += grtpp_tot;
            if (g_cofwt) g_cofwt[ic] += gcwt_tot;
        }
    }
}

// ============================================================================
// 5A/B. vector_momentum_hoist_v841_f32 (9x/step!) — ZERO-ATOMIC SOA GATHER
// ============================================================================
extern "C" __global__ void uf_vector_momentum_gather_edge_ad(
    int nlev, int ncells, int nedges, int has_initial, int accum_mask,
    const float* __restrict__ u,
    const float* __restrict__ rho_edge,
    const float* __restrict__ pv_edge,
    const float* __restrict__ kinetic,
    const float* __restrict__ mass_div,
    const int*   __restrict__ cells_on_edge,
    const int*   __restrict__ eoe_t,
    const int*   __restrict__ n_edges_on_edge,
    const float* __restrict__ woe_t,
    const int*   __restrict__ eoe_in_cnt,
    const int*   __restrict__ eoe_in_edge_t,
    const float* __restrict__ eoe_in_hwt_t,
    const float* __restrict__ inv_dc_edge,
    const float* __restrict__ reference_u,
    const float* __restrict__ f_edge,
    const float* __restrict__ gy_res,
    float* __restrict__ g_u,
    float* __restrict__ g_rho_edge,
    float* __restrict__ g_pv_edge,
    float* __restrict__ g_init)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    float fe = f_edge[edge];
    float inv_dc = inv_dc_edge[edge];

    float u_s[LPT], pv_s[LPT], gy_s[LPT], rho_s[LPT];
    float q_r[LPT], sum_wu[LPT], gu[LPT], gpv[LPT];
    bool any_gy = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        q_r[j] = 0.0f; sum_wu[j] = 0.0f;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            u_s[j]   = u[idx];
            pv_s[j]  = pv_edge[idx];
            gy_s[j]  = gy_res[idx];
            rho_s[j] = rho_edge[idx];
            if (gy_s[j] != 0.0f) any_gy = true;
        } else {
            u_s[j] = 0.0f; pv_s[j] = 0.0f; gy_s[j] = 0.0f; rho_s[j] = 0.0f;
        }
    }

    if (any_gy) {
        int cnt = n_edges_on_edge[edge];
        for (int s = 0; s < cnt; ++s) {
            int off = s * nedges + edge;
            int nb = eoe_t[off];
            float wt = woe_t[off];
            float wt_fe = wt * fe;
            #pragma unroll
            for (int j = 0; j < LPT; ++j) {
                int k = k0 + j;
                if (k < nlev && gy_s[j] != 0.0f) {
                    int nbi = e2(k, nb, nedges);
                    float u_nb  = u[nbi];
                    float pv_nb = pv_edge[nbi];
                    q_r[j]    += wt * u_nb * 0.5f * (pv_s[j] + pv_nb) - wt_fe * reference_u[nbi];
                    sum_wu[j] += wt * u_nb;
                }
            }
        }
    }

    int acc_re   = (accum_mask >> 1) & 1;
    int acc_init = (accum_mask >> 3) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gy = gy_s[j];
            if (gy != 0.0f) {
                int i0 = c2(k, c0, ncells), i1 = c2(k, c1, ncells);
                float grad = (kinetic[i1] - kinetic[i0]) * inv_dc;
                store_grad(g_rho_edge, idx, gy * (q_r[j] - grad), acc_re);
                if (has_initial && g_init) store_grad(g_init, idx, gy, acc_init);
                gu[j]  = -0.5f * gy * (mass_div[i0] + mass_div[i1]);
                gpv[j] =  0.5f * gy * rho_s[j] * sum_wu[j];
            } else {
                store_grad(g_rho_edge, idx, 0.0f, acc_re);
                if (has_initial && g_init) store_grad(g_init, idx, 0.0f, acc_init);
                gu[j] = 0.0f; gpv[j] = 0.0f;
            }
        } else {
            gu[j] = 0.0f; gpv[j] = 0.0f;
        }
    }

    int in_cnt = eoe_in_cnt[edge];
    for (int s = 0; s < in_cnt; ++s) {
        int off = s * nedges + edge;
        int src_e = eoe_in_edge_t[off];
        float hwt = eoe_in_hwt_t[off];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int sidx = e2(k, src_e, nedges);
                float gys = gy_res[sidx];
                if (gys != 0.0f) {
                    float gq_src = gys * rho_edge[sidx] * hwt;
                    gu[j]  += gq_src * (pv_edge[sidx] + pv_s[j]);
                    gpv[j] += gq_src * u_s[j];
                }
            }
        }
    }

    int acc_u  = (accum_mask >> 0) & 1;
    int acc_pv = (accum_mask >> 2) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            store_grad(g_u,       idx, gu[j],  acc_u);
            store_grad(g_pv_edge, idx, gpv[j], acc_pv);
        }
    }
}

extern "C" __global__ void uf_vector_momentum_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const float* __restrict__ coe_sgn_invdc_t,
    const float* __restrict__ u,
    const float* __restrict__ rho_edge,
    const float* __restrict__ gy_res,
    float* __restrict__ g_kinetic,
    float* __restrict__ g_mass_div)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float gke[LPT], gmd[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) { gke[j] = 0.0f; gmd[j] = 0.0f; }

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge = coe_edge_t[m];
        float neg_sgn_idc = -coe_sgn_invdc_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gy = gy_res[eidx];
                if (gy != 0.0f) {
                    gke[j] += gy * rho_edge[eidx] * neg_sgn_idc;
                    gmd[j] -= 0.5f * gy * u[eidx];
                }
            }
        }
    }

    int acc_ke = (accum_mask >> 0) & 1;
    int acc_md = (accum_mask >> 1) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int ic = c2(k, cell, ncells);
            store_grad(g_kinetic,  ic, gke[j], acc_ke);
            store_grad(g_mass_div, ic, gmd[j], acc_md);
        }
    }
}

// ============================================================================
// 6A/B. theta_edge_flux_hoist_f32 (9x/step!) — ZERO-ATOMIC SOA GATHER (LPT=8)
// ============================================================================
extern "C" __global__ void uf_theta_edge_flux_gather_edge_ad(
    int nlev, int ncells, int nedges, int rk_step, int accum_mask, float coeff_f,
    const float* __restrict__ theta,
    const float* __restrict__ theta_saved,
    const float* __restrict__ ru,
    const float* __restrict__ dv_edge,
    const int*   __restrict__ cells_on_edge,
    const float* __restrict__ adv_t,
    const float* __restrict__ adv3_t,
    const int*   __restrict__ n_adv,
    const int*   __restrict__ adv_cells_t,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_ru,
    float* __restrict__ g_ru_saved)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float gy_r[LPT], cf_r[LPT], eth_r[LPT];
    bool any_nz = false;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        eth_r[j] = 0.0f;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            gy_r[j] = gy_flux[idx];
            cf_r[j] = coeff_f * copysignf(1.0f, ru[idx]);
            if (gy_r[j] != 0.0f) any_nz = true;
        } else {
            gy_r[j] = 0.0f; cf_r[j] = 0.0f;
        }
    }

    if (any_nz) {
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
                    eth_r[j] += (a0 + cf_r[j] * a3) * theta[c2(k, cell, ncells)];
                }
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
    int acc_ru  = (accum_mask >> 0) & 1;
    int acc_rus = (accum_mask >> 1) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gru = gy_r[j] * eth_r[j];
            float grus = 0.0f;
            if (rk_step > 1 && gy_r[j] != 0.0f) {
                grus = gy_r[j] * hdv * (theta_saved[c2(k, c0, ncells)] + theta_saved[c2(k, c1, ncells)]);
                gru -= grus;
            }
            store_grad(g_ru, idx, gru, acc_ru);
            if (rk_step > 1 && g_ru_saved) store_grad(g_ru_saved, idx, grus, acc_rus);
        }
    }
}

extern "C" __global__ void uf_theta_edge_flux_gather_cell_ad(
    int nlev, int ncells, int nedges, int rk_step, int accum_mask, float coeff_f,
    const int*   __restrict__ adv_in_cnt,
    const int*   __restrict__ adv_in_edge_t,
    const float* __restrict__ adv_in_a0_t,
    const float* __restrict__ adv_in_a3_t,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const float* __restrict__ dv_edge,
    const float* __restrict__ ru,
    const float* __restrict__ ru_saved,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_theta,
    float* __restrict__ g_theta_saved)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float gth[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) gth[j] = 0.0f;

    int cnt = adv_in_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge = adv_in_edge_t[m];
        float a0 = adv_in_a0_t[m];
        float a3 = coeff_f * adv_in_a3_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gy = gy_flux[eidx];
                if (gy != 0.0f) {
                    float ru_k = ru[eidx];
                    gth[j] += gy * ru_k * (a0 + copysignf(1.0f, ru_k) * a3);
                }
            }
        }
    }
    int acc_th = (accum_mask >> 0) & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_theta, c2(k, cell, ncells), gth[j], acc_th);
    }

    if (rk_step > 1 && g_theta_saved) {
        float gths[LPT];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) gths[j] = 0.0f;
        int ccnt = coe_cnt[cell];
        for (int s = 0; s < ccnt; ++s) {
            int edge = coe_edge_t[s * ncells + cell];
            float hdv = 0.5f * dv_edge[edge];
            #pragma unroll
            for (int j = 0; j < LPT; ++j) {
                int k = k0 + j;
                if (k < nlev) {
                    int eidx = e2(k, edge, nedges);
                    float gy = gy_flux[eidx];
                    if (gy != 0.0f) gths[j] += gy * hdv * (ru_saved[eidx] - ru[eidx]);
                }
            }
        }
        int acc_ths = (accum_mask >> 1) & 1;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) store_grad(g_theta_saved, c2(k, cell, ncells), gths[j], acc_ths);
        }
    }
}

// ============================================================================
// 7A/B. w_edge_flux_hoist_f32 (9x/step!) — ZERO-ATOMIC SOA GATHER (LPT=8)
// ============================================================================
extern "C" __global__ void uf_w_edge_flux_gather_edge_ad(
    int nlev, int ncells, int nedges, int accum_mask, float coeff_f,
    const float* __restrict__ w,
    const float* __restrict__ ru,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ adv_t,
    const float* __restrict__ adv3_t,
    const int*   __restrict__ n_adv,
    const int*   __restrict__ adv_cells_t,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_ru)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float gy_if[LPT + 1], cf_if[LPT + 1], ew_if[LPT + 1];
    bool any_nz = false;
    float ru_prev = (k0 >= 1 && k0 < nlev) ? ru[e2(k0 - 1, edge, nedges)] : 0.0f;
    #pragma unroll
    for (int j = 0; j <= LPT; ++j) {
        int ki = k0 + j;
        ew_if[j] = 0.0f;
        if (ki >= 1 && ki < nlev) {
            int eidx = e2(ki, edge, nedges);
            float ru_cur = ru[eidx];
            float ru_int = fzm[ki] * ru_cur + fzp[ki] * ru_prev;
            ru_prev = ru_cur;
            gy_if[j] = gy_flux[eidx];
            cf_if[j] = coeff_f * copysignf(1.0f, ru_int);
            if (gy_if[j] != 0.0f) any_nz = true;
        } else {
            if (ki == 0) ru_prev = ru[e2(0, edge, nedges)];
            gy_if[j] = 0.0f; cf_if[j] = 0.0f;
        }
    }

    if (any_nz) {
        int cnt = n_adv[edge];
        for (int s = 0; s < cnt; ++s) {
            int off = s * nedges + edge;
            int cell = adv_cells_t[off];
            float a0 = adv_t[off];
            float a3 = adv3_t[off];
            #pragma unroll
            for (int j = 0; j <= LPT; ++j) {
                int ki = k0 + j;
                if (ki >= 1 && ki < nlev && gy_if[j] != 0.0f) {
                    ew_if[j] += (a0 + cf_if[j] * a3) * w[c2(ki, cell, ncells)];
                }
            }
        }
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float gru = 0.0f;
            if (k >= 1)        gru += (gy_if[j]     * ew_if[j])     * fzm[k];
            if (k + 1 < nlev)  gru += (gy_if[j + 1] * ew_if[j + 1]) * fzp[k + 1];
            store_grad(g_ru, e2(k, edge, nedges), gru, acc);
        }
    }
}

extern "C" __global__ void uf_w_edge_flux_gather_cell_ad(
    int nlev, int ncells, int nedges, float coeff_f,
    const int*   __restrict__ adv_in_cnt,
    const int*   __restrict__ adv_in_edge_t,
    const float* __restrict__ adv_in_a0_t,
    const float* __restrict__ adv_in_a3_t,
    const float* __restrict__ ru,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_w)
{
    constexpr int LPT = 8;
    int nk = nlev - 1;
    int nchunks = (nk + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = 1 + (tid / ncells) * LPT;

    float fzm_r[LPT], fzp_r[LPT], gw[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gw[j] = 0.0f;
        fzm_r[j] = (k < nlev) ? fzm[k] : 0.0f;
        fzp_r[j] = (k < nlev) ? fzp[k] : 0.0f;
    }

    int cnt = adv_in_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge = adv_in_edge_t[m];
        float a0 = adv_in_a0_t[m];
        float a3 = coeff_f * adv_in_a3_t[m];
        float ru_prev = ru[e2(k0 - 1, edge, nedges)];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float ru_cur = ru[eidx];
                float ru_int = fzm_r[j] * ru_cur + fzp_r[j] * ru_prev;
                ru_prev = ru_cur;
                float gy = gy_flux[eidx];
                if (gy != 0.0f) {
                    gw[j] += gy * ru_int * (a0 + copysignf(1.0f, ru_int) * a3);
                }
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) g_w[c2(k, cell, ncells)] += gw[j];
    }
}

// ============================================================================
// 8A/B. transport_edge_values_[mono_]hoist_v841 (ANY ntracers via TR_TILE=8!)
// ============================================================================
extern "C" __global__ void uf_transport_edge_values_gather_cell_ad(
    int ntracers, int nlev, int ncells, int nedges, int is_mono, int accum_mask, float coeff_f,
    const int*   __restrict__ adv_in_cnt,
    const int*   __restrict__ adv_in_edge_t,
    const float* __restrict__ adv_in_a0_t,
    const float* __restrict__ adv_in_a3_t,
    const float* __restrict__ velocity,
    const float* __restrict__ gy_edge_values,
    float* __restrict__ g_stage)
{
    constexpr int LPT = 4;
    constexpr int TR_TILE = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int ntr_blk = (ntracers + TR_TILE - 1) / TR_TILE;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= ntr_blk * nchunks * ncells) return;
    int cell = tid % ncells;
    int rest = tid / ncells;
    int k0   = (rest % nchunks) * LPT;
    int tr0  = (rest / nchunks) * TR_TILE;

    float acc[LPT][TR_TILE];
    #pragma unroll
    for (int j = 0; j < LPT; ++j)
        #pragma unroll
        for (int t = 0; t < TR_TILE; ++t) acc[j][t] = 0.0f;

    int cnt = adv_in_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge = adv_in_edge_t[m];
        float a0 = adv_in_a0_t[m];
        float a3 = coeff_f * adv_in_a3_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float vel = velocity[e2(k, edge, nedges)];
                float w = a0 + copysignf(1.0f, vel) * a3;
                if (is_mono) w *= vel;
                #pragma unroll
                for (int t = 0; t < TR_TILE; ++t) {
                    int tr = tr0 + t;
                    if (tr < ntracers) {
                        acc[j][t] += w * gy_edge_values[qe3(tr, k, edge, nlev, nedges)];
                    }
                }
            }
        }
    }

    int acc_f = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            #pragma unroll
            for (int t = 0; t < TR_TILE; ++t) {
                int tr = tr0 + t;
                if (tr < ntracers) {
                    store_grad(g_stage, q3(tr, k, cell, nlev, ncells), acc[j][t], acc_f);
                }
            }
        }
    }
}

extern "C" __global__ void uf_transport_mono_vel_gather_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, int accum_mask, float coeff_f,
    const int*   __restrict__ n_adv,
    const int*   __restrict__ adv_cells_t,
    const float* __restrict__ stage,
    const float* __restrict__ velocity,
    const float* __restrict__ adv_t,
    const float* __restrict__ adv3_t,
    const float* __restrict__ gy_edge_values,
    float* __restrict__ g_velocity)
{
    constexpr int LPT = 4;
    constexpr int TR_TILE = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    float cf_r[LPT], gvel[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gvel[j] = 0.0f;
        cf_r[j] = (k < nlev) ? (coeff_f * copysignf(1.0f, velocity[e2(k, edge, nedges)])) : 0.0f;
    }

    int cnt = n_adv[edge];
    for (int tr0 = 0; tr0 < ntracers; tr0 += TR_TILE) {
        float gy_r[LPT][TR_TILE];
        bool any_nz = false;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            #pragma unroll
            for (int t = 0; t < TR_TILE; ++t) {
                int tr = tr0 + t;
                float g = (k < nlev && tr < ntracers) ? gy_edge_values[qe3(tr, k, edge, nlev, nedges)] : 0.0f;
                gy_r[j][t] = g;
                if (g != 0.0f) any_nz = true;
            }
        }
        if (!any_nz) continue;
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
                    float dot_tr = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < TR_TILE; ++t) {
                        int tr = tr0 + t;
                        if (tr < ntracers && gy_r[j][t] != 0.0f) {
                            dot_tr += stage[q3(tr, k, cell, nlev, ncells)] * gy_r[j][t];
                        }
                    }
                    gvel[j] += w * dot_tr;
                }
            }
        }
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_velocity, e2(k, edge, nedges), gvel[j], acc);
    }
}

// ============================================================================
// 9A/B/C. pv_apvm_v841_f32 (9x/step!) — ZERO-ATOMIC LPT=8 SOA GATHER
// ============================================================================
extern "C" __global__ void uf_pv_apvm_gather_edge_ad(
    int nlev, int ncells, int nedges, int nverts, int accum_mask, float scale,
    const float* __restrict__ pv_v,
    const float* __restrict__ pv_c,
    const int*   __restrict__ voe,
    const int*   __restrict__ coe,
    const float* __restrict__ inv_dc,
    const float* __restrict__ inv_dv,
    const float* __restrict__ gy_pve,
    float* __restrict__ g_u,
    float* __restrict__ g_v,
    float* __restrict__ g_pve)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int v0 = voe[2 * edge], v1 = voe[2 * edge + 1];
    int c0 = coe[2 * edge], c1 = coe[2 * edge + 1];
    float idc = inv_dc[edge], idv = inv_dv[edge];
    int acc_u = (accum_mask >> 0) & 1;
    int acc_v = (accum_mask >> 1) & 1;
    int acc_p = (accum_mask >> 2) & 1;

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int idx = e2(k, edge, nedges);
            float gp = gy_pve ? gy_pve[idx] : 0.0f;
            float gu_v = 0.0f, gv_v = 0.0f;
            if (gp != 0.0f) {
                float gn = (pv_c[c2(k, c1, ncells)] - pv_c[c2(k, c0, ncells)]) * idc;
                float gt = (pv_v[v2(k, v1, nverts)] - pv_v[v2(k, v0, nverts)]) * idv;
                gu_v = -gp * scale * gn;
                gv_v = -gp * scale * gt;
            }
            store_grad(g_pve, idx, gp,   acc_p);
            store_grad(g_u,   idx, gu_v, acc_u);
            store_grad(g_v,   idx, gv_v, acc_v);
        }
    }
}

extern "C" __global__ void uf_pv_apvm_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask, float scale,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const float* __restrict__ coe_sgn_invdc_t,
    const float* __restrict__ u,
    const float* __restrict__ gy_pve,
    const float* __restrict__ gy_gn,
    float* __restrict__ g_pv_c)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float acc[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) acc[j] = 0.0f;

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge = coe_edge_t[m];
        float sgn_idc = coe_sgn_invdc_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gp = gy_pve ? gy_pve[eidx] : 0.0f;
                float g_gn = (gy_gn ? gy_gn[eidx] : 0.0f) - gp * scale * u[eidx];
                acc[j] += g_gn * sgn_idc;
            }
        }
    }
    int acc_f = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_pv_c, c2(k, cell, ncells), acc[j], acc_f);
    }
}

extern "C" __global__ void uf_pv_apvm_gather_vert_ad(
    int nlev, int nedges, int nverts, int accum_mask, float scale,
    const int*   __restrict__ voe_cnt,
    const int*   __restrict__ voe_edge_t,
    const float* __restrict__ voe_sgn_invdv_t,
    const float* __restrict__ v,
    const float* __restrict__ gy_pve,
    const float* __restrict__ gy_gt,
    float* __restrict__ g_pv_v)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nverts) return;
    int vert = tid % nverts;
    int k0   = (tid / nverts) * LPT;

    float acc[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) acc[j] = 0.0f;

    int cnt = voe_cnt[vert];
    for (int s = 0; s < cnt; ++s) {
        int m = s * nverts + vert;
        int edge = voe_edge_t[m];
        float sgn_idv = voe_sgn_invdv_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gp = gy_pve ? gy_pve[eidx] : 0.0f;
                float g_gt = (gy_gt ? gy_gt[eidx] : 0.0f) - gp * scale * v[eidx];
                acc[j] += g_gt * sgn_idv;
            }
        }
    }
    int acc_f = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_pv_v, v2(k, vert, nverts), acc[j], acc_f);
    }
}

// ============================================================================
// 10A/B. theta_finish_corrected_chunk_v841_f32 (6x/step!)
// ============================================================================
extern "C" __global__ void uf_theta_finish_corr_gather_edge_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ cells_on_edge,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const float* __restrict__ eoc_acw0,
    const float* __restrict__ eoc_acw1,
    const float* __restrict__ dv_edge,
    const float* __restrict__ theta_saved,
    const float* __restrict__ gy_res,
    float* __restrict__ g_edge_flux,
    float* __restrict__ g_ru,
    float* __restrict__ g_ru_saved)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int ec0 = eoc_c0[edge], ec1 = eoc_c1[edge];
    float w0 = eoc_acw0[edge], w1 = eoc_acw1[edge];
    float hdv = 0.5f * dv_edge[edge];

    int acc_ef  = (accum_mask >> 0) & 1;
    int acc_ru  = (accum_mask >> 1) & 1;
    int acc_rus = (accum_mask >> 2) & 1;

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float ceff = 0.0f;
            if (ec0 >= 0) ceff += w0 * gy_res[c2(k, ec0, ncells)];
            if (ec1 >= 0) ceff += w1 * gy_res[c2(k, ec1, ncells)];
            int eidx = e2(k, edge, nedges);
            float dru = ceff * hdv * (theta_saved[c2(k, c0, ncells)] + theta_saved[c2(k, c1, ncells)]);
            store_grad(g_edge_flux, eidx,  ceff, acc_ef);
            store_grad(g_ru,        eidx, -dru,  acc_ru);
            store_grad(g_ru_saved,  eidx,  dru,  acc_rus);
        }
    }
}

extern "C" __global__ void uf_theta_finish_corr_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ thc_cnt,
    const int*   __restrict__ thc_edge_t,
    const int*   __restrict__ thc_other_t,
    const float* __restrict__ thc_wself_t,
    const float* __restrict__ thc_wother_t,
    const float* __restrict__ rdzw,
    const float* __restrict__ ru,
    const float* __restrict__ ru_saved,
    const float* __restrict__ gy_res,
    float* __restrict__ g_theta_saved,
    float* __restrict__ g_vflux)
{
    constexpr int LPT = 8;
    int n_if = nlev + 1;
    int nchunks = (n_if + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    int acc_vf = (accum_mask >> 1) & 1;
    float gy_s[LPT];
    float gy_prev = (k0 > 0) ? gy_res[c2(k0 - 1, cell, ncells)] : 0.0f;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < n_if) {
            float gy_cur = (k < nlev) ? gy_res[c2(k, cell, ncells)] : 0.0f;
            gy_s[j] = (k < nlev) ? gy_cur : 0.0f;
            float gvf = 0.0f;
            if (k < nlev) gvf += rdzw[k]     * gy_cur;
            if (k > 0)    gvf -= rdzw[k - 1] * gy_prev;
            store_grad(g_vflux, c2(k, cell, ncells), gvf, acc_vf);
            gy_prev = gy_cur;
        } else {
            gy_s[j] = 0.0f;
        }
    }

    if (k0 < nlev) {
        float gths[LPT];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) gths[j] = 0.0f;
        int cnt = thc_cnt[cell];
        for (int s = 0; s < cnt; ++s) {
            int m = s * ncells + cell;
            int edge  = thc_edge_t[m];
            int other = thc_other_t[m];
            float ws  = thc_wself_t[m];
            float wo  = thc_wother_t[m];
            #pragma unroll
            for (int j = 0; j < LPT; ++j) {
                int k = k0 + j;
                if (k < nlev) {
                    float gyo = (other >= 0) ? gy_res[c2(k, other, ncells)] : 0.0f;
                    int eidx = e2(k, edge, nedges);
                    gths[j] += (ws * gy_s[j] + wo * gyo) * (ru_saved[eidx] - ru[eidx]);
                }
            }
        }
        int acc_ths = (accum_mask >> 0) & 1;
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) store_grad(g_theta_saved, c2(k, cell, ncells), gths[j], acc_ths);
        }
    }
}

// ============================================================================
// 11A/B. recover_terrain_w_f32 (9x/step!) — ZERO-ATOMIC COLUMN + EDGE GATHER
// ============================================================================
extern "C" __global__ void uf_recover_terrain_w_gather_cell_ad(
    int nlev, int ncells, int nedges, int max_edges, int accum_mask,
    float cf1, float cf2, float cf3,
    const float* __restrict__ rho,
    const float* __restrict__ ru,
    const float* __restrict__ rw,
    const float* __restrict__ zz,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const int*   __restrict__ eoc_t,
    const int*   __restrict__ n_eoc,
    const float* __restrict__ esign_t,
    const float* __restrict__ zb_cell,
    const float* __restrict__ zb3_cell,
    const float* __restrict__ gy_w,
    float* __restrict__ g_rho,
    float* __restrict__ g_rw,
    float* __restrict__ g_inv_den)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    int cnt = n_eoc[cell];

    int edges[10];
    float esg[10];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        edges[s] = eoc_t[m];
        esg[s]   = esign_t[m];
    }

    int acc_rho = (accum_mask >> 0) & 1;

    float grho0 = 0.0f, grho1 = 0.0f, grho2 = 0.0f;
    {
        float gy0 = gy_w[cell];
        float bden = cf1 * rho[cell] + cf2 * rho[ncells + cell] + cf3 * rho[2 * ncells + cell];
        float inv_bden = 1.0f / bden;
        g_inv_den[cell] = gy0 * inv_bden;
        if (gy0 != 0.0f) {
            float val0 = 0.0f;
            for (int s = 0; s < cnt; ++s) {
                int e = edges[s];
                float fl = cf1 * ru[e] + cf2 * ru[nedges + e] + cf3 * ru[2 * nedges + e];
                int m_aos = cell * max_edges + s;
                float coef = esg[s] * (zb_cell[m_aos] + copysignf(1.0f, fl) * zb3_cell[m_aos]);
                val0 += coef * fl;
            }
            float gr = -gy0 * (val0 * inv_bden * inv_bden);
            grho0 = gr * cf1; grho1 = gr * cf2; grho2 = gr * cf3;
        }
    }

    float grho_prev = grho0;
    float rho_prev  = rho[cell];
    float zz_prev   = zz[cell];
    for (int k = 1; k < nlev; ++k) {
        int ic = c2(k, cell, ncells);
        float rho_cur = rho[ic];
        float zz_cur  = zz[ic];
        float fzm_k = fzm[k], fzp_k = fzp[k];
        float zm = fzm_k * zz_cur  + fzp_k * zz_prev;
        float rm = fzm_k * rho_cur + fzp_k * rho_prev;
        float inv_rm = 1.0f / rm;
        float gy = gy_w[ic];
        g_inv_den[ic] = gy * inv_rm;
        g_rw[ic]     += (gy * inv_rm) / zm;

        float gr_cur = 0.0f;
        if (gy != 0.0f) {
            float val = rw[ic] / zm;
            int m_base = ic * max_edges;
            for (int s = 0; s < cnt; ++s) {
                int e = edges[s];
                float fl = fzm_k * ru[e2(k, e, nedges)] + fzp_k * ru[e2(k - 1, e, nedges)];
                int m_aos = m_base + s;
                float coef = esg[s] * (zb_cell[m_aos] + copysignf(1.0f, fl) * zb3_cell[m_aos]);
                val += coef * fl;
            }
            float gr = -gy * (val * inv_rm * inv_rm);
            grho_prev += gr * fzp_k;
            gr_cur     = gr * fzm_k;
        }
        store_grad(g_rho, c2(k - 1, cell, ncells), grho_prev, acc_rho);
        grho_prev = gr_cur + ((k == 1) ? grho1 : ((k == 2) ? grho2 : 0.0f));
        rho_prev  = rho_cur;
        zz_prev   = zz_cur;
    }
    store_grad(g_rho, c2(nlev - 1, cell, ncells), grho_prev, acc_rho);
}

extern "C" __global__ void uf_recover_terrain_w_gather_edge_ad(
    int nlev, int ncells, int nedges, int max_edges, int accum_mask,
    float cf1, float cf2, float cf3,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const int*   __restrict__ eoc_s0,
    const int*   __restrict__ eoc_s1,
    const float* __restrict__ eoc_esg0,
    const float* __restrict__ eoc_esg1,
    const float* __restrict__ zb_cell,
    const float* __restrict__ zb3_cell,
    const float* __restrict__ ru,
    const float* __restrict__ g_inv_den,
    float* __restrict__ g_ru)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = eoc_c0[edge], c1 = eoc_c1[edge];
    int s0 = eoc_s0[edge], s1 = eoc_s1[edge];
    float sg0 = eoc_esg0[edge], sg1 = eoc_esg1[edge];

    float gfl0 = 0.0f;
    if (k0 <= 2) {
        float fl0 = cf1 * ru[edge] + cf2 * ru[nedges + edge] + cf3 * ru[2 * nedges + edge];
        float sgn0 = copysignf(1.0f, fl0);
        if (c0 >= 0) {
            int m = c0 * max_edges + s0;
            gfl0 += g_inv_den[c0] * sg0 * (zb_cell[m] + sgn0 * zb3_cell[m]);
        }
        if (c1 >= 0) {
            int m = c1 * max_edges + s1;
            gfl0 += g_inv_den[c1] * sg1 * (zb_cell[m] + sgn0 * zb3_cell[m]);
        }
    }

    float gfl_if[LPT + 1];
    float ru_prev = (k0 >= 1 && k0 < nlev) ? ru[e2(k0 - 1, edge, nedges)] : 0.0f;
    #pragma unroll
    for (int j = 0; j <= LPT; ++j) {
        int ki = k0 + j;
        float gfl = 0.0f;
        if (ki >= 1 && ki < nlev) {
            float ru_cur = ru[e2(ki, edge, nedges)];
            float fl = fzm[ki] * ru_cur + fzp[ki] * ru_prev;
            ru_prev = ru_cur;
            float sgn = copysignf(1.0f, fl);
            if (c0 >= 0) {
                int ic = ki * ncells + c0;
                int m  = ic * max_edges + s0;
                gfl += g_inv_den[ic] * sg0 * (zb_cell[m] + sgn * zb3_cell[m]);
            }
            if (c1 >= 0) {
                int ic = ki * ncells + c1;
                int m  = ic * max_edges + s1;
                gfl += g_inv_den[ic] * sg1 * (zb_cell[m] + sgn * zb3_cell[m]);
            }
        } else if (ki == 0) {
            ru_prev = ru[edge];
        }
        gfl_if[j] = gfl;
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float gru = 0.0f;
            if (k == 0)      gru += gfl0 * cf1;
            else if (k == 1) gru += gfl0 * cf2;
            else if (k == 2) gru += gfl0 * cf3;
            if (k >= 1)       gru += gfl_if[j]     * fzm[k];
            if (k + 1 < nlev) gru += gfl_if[j + 1] * fzp[k + 1];
            store_grad(g_ru, e2(k, edge, nedges), gru, acc);
        }
    }
}

// ============================================================================
// 12A/B. transport_standard_finish_elem_v841 (2x/step x ntracers)
// ============================================================================
extern "C" __global__ void uf_transport_std_finish_gather_cell_vflux_ad(
    int ntracers, int nlev, int ncells, int nedges, int accum_mask, float dt,
    const int*   __restrict__ n_eoc,
    const int*   __restrict__ eoc_t,
    const float* __restrict__ ac_sign_t,
    const float* __restrict__ inv_area,
    const float* __restrict__ velocity,
    const float* __restrict__ edge_values,
    const float* __restrict__ vertical_flux,
    const float* __restrict__ rdzw,
    const float* __restrict__ old_q,
    const float* __restrict__ rho_old,
    const float* __restrict__ target_density,
    const float* __restrict__ source,
    const float* __restrict__ gy_out,
    float* __restrict__ g_old,
    float* __restrict__ g_rho_old,
    float* __restrict__ g_target_density,
    float* __restrict__ g_source,
    float* __restrict__ g_vflux)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    int acc_old = (accum_mask >> 0) & 1;
    int acc_ro  = (accum_mask >> 1) & 1;
    int acc_td  = (accum_mask >> 2) & 1;
    int acc_src = (accum_mask >> 3) & 1;
    int acc_vf  = (accum_mask >> 4) & 1;

    float c_hi = (k < nlev) ? (dt * rdzw[k]     / target_density[idx])                    : 0.0f;
    float c_lo = (k > 0)    ? (dt * rdzw[k - 1] / target_density[c2(k - 1, cell, ncells)]) : 0.0f;

    if (k == nlev) {
        for (int tr = 0; tr < ntracers; ++tr) {
            float gv = -c_lo * gy_out[q3(tr, nlev - 1, cell, nlev, ncells)];
            store_grad(g_vflux, qi3(tr, nlev, cell, nlev, ncells), gv, acc_vf);
        }
        return;
    }

    float ia = inv_area[cell];
    float rdzw_k = rdzw[k];
    float rho_o = rho_old[idx];
    float rho_n = target_density[idx];
    float inv_rn = 1.0f / rho_n;
    int cnt = n_eoc[cell];

    int edges[10];
    float sgn_vel[10];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int e = eoc_t[m];
        edges[s]   = e;
        sgn_vel[s] = -ac_sign_t[m] * velocity[e2(k, e, nedges)];
    }

    float grho_o = 0.0f, grho_n = 0.0f;
    for (int tr = 0; tr < ntracers; ++tr) {
        int qi = q3(tr, k, cell, nlev, ncells);
        float gy = gy_out[qi];
        float gy_m1 = (k > 0) ? gy_out[q3(tr, k - 1, cell, nlev, ncells)] : 0.0f;
        store_grad(g_vflux, qi3(tr, k, cell, nlev, ncells), c_hi * gy - c_lo * gy_m1, acc_vf);

        if (gy != 0.0f) {
            float horiz = 0.0f;
            for (int s = 0; s < cnt; ++s) {
                horiz += sgn_vel[s] * edge_values[qe3(tr, k, edges[s], nlev, nedges)];
            }
            int v_lo = qi3(tr, k, cell, nlev, ncells);
            int v_hi = qi3(tr, k + 1, cell, nlev, ncells);
            float vert = rdzw_k * (vertical_flux[v_hi] - vertical_flux[v_lo]);
            float num  = old_q[qi] * rho_o + dt * (horiz * ia + source[qi] - vert);
            float g_num = gy * inv_rn;
            store_grad(g_old,    qi, g_num * rho_o, acc_old);
            store_grad(g_source, qi, g_num * dt,    acc_src);
            grho_o += g_num * old_q[qi];
            grho_n -= gy * num * inv_rn * inv_rn;
        } else {
            store_grad(g_old,    qi, 0.0f, acc_old);
            store_grad(g_source, qi, 0.0f, acc_src);
        }
    }
    store_grad(g_rho_old,        idx, grho_o, acc_ro);
    store_grad(g_target_density, idx, grho_n, acc_td);
}

extern "C" __global__ void uf_transport_std_finish_gather_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, int accum_mask, float dt,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const float* __restrict__ eoc_acw0,
    const float* __restrict__ eoc_acw1,
    const float* __restrict__ velocity,
    const float* __restrict__ edge_values,
    const float* __restrict__ target_density,
    const float* __restrict__ gy_out,
    float* __restrict__ g_velocity,
    float* __restrict__ g_edge_values)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = eoc_c0[edge], c1 = eoc_c1[edge];
    float w0_base = dt * eoc_acw0[edge];
    float w1_base = dt * eoc_acw1[edge];
    int acc_vel = (accum_mask >> 0) & 1;
    int acc_ev  = (accum_mask >> 1) & 1;

    float vel_r[LPT], w0_r[LPT], w1_r[LPT], gvel[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        gvel[j] = 0.0f;
        if (k < nlev) {
            vel_r[j] = velocity[e2(k, edge, nedges)];
            w0_r[j]  = (c0 >= 0) ? (w0_base / target_density[c2(k, c0, ncells)]) : 0.0f;
            w1_r[j]  = (c1 >= 0) ? (w1_base / target_density[c2(k, c1, ncells)]) : 0.0f;
        } else {
            vel_r[j] = 0.0f; w0_r[j] = 0.0f; w1_r[j] = 0.0f;
        }
    }

    for (int tr = 0; tr < ntracers; ++tr) {
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float term = 0.0f;
                if (c0 >= 0) term += w0_r[j] * gy_out[q3(tr, k, c0, nlev, ncells)];
                if (c1 >= 0) term += w1_r[j] * gy_out[q3(tr, k, c1, nlev, ncells)];
                int qe = qe3(tr, k, edge, nlev, nedges);
                store_grad(g_edge_values, qe, term * vel_r[j], acc_ev);
                gvel[j] += term * edge_values[qe];
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_velocity, e2(k, edge, nedges), gvel[j], acc_vel);
    }
}

// ============================================================================
// 13. ZERO-PRIMAL FROZEN-FCT: fct_horizontal_low_order_scale_elem_v841
//     When freeze_fct_limiter_ad=True (gy_si==0, gy_so==0):
//       g_mass += gy_mass  (handled via add_grad)
//       g_upw[tr,k,e] += sum_{c in eoc[e]} (-ac_sign[c,s] * inv_area[c] * gy_mass[tr,k,c])
//     ZERO dynamic primal inputs! ZERO gcm_b/ginc_b/gout_b scratch!
// ============================================================================
extern "C" __global__ void uf_fct_horiz_mass_linear_ad(
    int ntracers, int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const float* __restrict__ eoc_acw0, // -ac_sign[c0, s0] * inv_area[c0]
    const float* __restrict__ eoc_acw1, // -ac_sign[c1, s1] * inv_area[c1]
    const float* __restrict__ gy_mass,
    float* __restrict__ g_upw)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = eoc_c0[edge], c1 = eoc_c1[edge];
    float w0 = eoc_acw0[edge], w1 = eoc_acw1[edge];
    int acc = accum_mask & 1;

    for (int tr = 0; tr < ntracers; ++tr) {
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float gu = 0.0f;
                if (c0 >= 0) gu += w0 * gy_mass[q3(tr, k, c0, nlev, ncells)];
                if (c1 >= 0) gu += w1 * gy_mass[q3(tr, k, c1, nlev, ncells)];
                store_grad(g_upw, qe3(tr, k, edge, nlev, nedges), gu, acc);
            }
        }
    }
}

// ============================================================================
// 14. FROZEN-FCT: fct_minmax_source_elem_v841 (gy_min==0, gy_max==0)
//     ZERO argmin/argmax pass! ZERO old primal! ZERO 1.18 GB amin/amax alloc!
// ============================================================================
extern "C" __global__ void uf_fct_source_only_ad(
    int ntracers, int nlev, int ncells, int accum_mask, float dt,
    const float* __restrict__ src_a,
    const float* __restrict__ rho_old,
    const float* __restrict__ gy_so,
    float* __restrict__ g_old,
    float* __restrict__ g_src,
    float* __restrict__ g_rho_old)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    float inv_ro  = 1.0f / rho_old[idx];
    float dt_inv  = dt * inv_ro;
    float dt_inv2 = dt_inv * inv_ro;
    int acc_old = (accum_mask >> 0) & 1;
    int acc_src = (accum_mask >> 1) & 1;
    int acc_ro  = (accum_mask >> 2) & 1;

    float gro = 0.0f;
    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3(tr, k, cell, nlev, ncells);
        float gc = gy_so[q];
        store_grad(g_old, q, gc,          acc_old);
        store_grad(g_src, q, gc * dt_inv, acc_src);
        gro -= gc * src_a[q] * dt_inv2;
    }
    store_grad(g_rho_old, idx, gro, acc_ro);
}

// ============================================================================
// 15. FROZEN-FCT: fct_vertical_low_order_v841 (gy_si==0, gy_so==0, nlev<=64)
//     ZERO high_vert primal! ZERO fwd_vres branch output snapshot! (-1.2 GB/step)
// ============================================================================
extern "C" __global__ void uf_fct_vertical_low_order_frozen_ad(
    int ntracers, int nlev, int ncells, float dt,
    const float* __restrict__ source_old,
    const float* __restrict__ rho_old,
    const float* __restrict__ vvel,
    const float* __restrict__ rdzw,
    const float* __restrict__ gy_mass,
    const float* __restrict__ gy_vres,
    float* __restrict__ g_src_old,
    float* __restrict__ g_rho_old,
    float* __restrict__ g_vvel,
    float* __restrict__ g_high_vert)
{
    int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > 64) return;

    float grho_col[64];
    float gvvel_col[65];
    for (int k = 0; k < nlev; ++k)  grho_col[k]  = 0.0f;
    for (int k = 0; k <= nlev; ++k) gvvel_col[k] = 0.0f;

    for (int tr = 0; tr < ntracers; ++tr) {
        float g_so[64];
        for (int k = 0; k < nlev; ++k) {
            int q = q3(tr, k, cell, nlev, ncells);
            float gm = gy_mass ? gy_mass[q] : 0.0f;
            g_so[k]      = gm * rho_old[c2(k, cell, ncells)];
            grho_col[k] += gm * source_old[q];
        }
        for (int k = 1; k < nlev; ++k) {
            float gm_lo = gy_mass ? gy_mass[q3(tr, k - 1, cell, nlev, ncells)] : 0.0f;
            float gm_hi = gy_mass ? gy_mass[q3(tr, k,     cell, nlev, ncells)] : 0.0f;
            float g_vr  = gy_vres ? gy_vres[qi3(tr, k, cell, nlev, ncells)]    : 0.0f;
            float g_flux = -gm_lo * rdzw[k - 1] + gm_hi * rdzw[k] - g_vr;
            float v = vvel[c2(k, cell, ncells)];
            float sp = (v > 0.0f) ? 1.0f : 0.0f;
            float sm = (v < 0.0f) ? 1.0f : 0.0f;
            float qm = source_old[q3(tr, k - 1, cell, nlev, ncells)];
            float qp = source_old[q3(tr, k,     cell, nlev, ncells)];
            g_so[k - 1]  += g_flux * dt * (sp * v);
            g_so[k]      += g_flux * dt * (sm * v);
            gvvel_col[k] += g_flux * dt * (sp * qm + sm * qp);
        }
        for (int k = 0; k < nlev; ++k) {
            g_src_old[q3(tr, k, cell, nlev, ncells)] += g_so[k];
        }
        if (gy_vres) {
            for (int k = 0; k <= nlev; ++k) {
                int qi = qi3(tr, k, cell, nlev, ncells);
                g_high_vert[qi] += gy_vres[qi] * dt;
            }
        }
    }
    for (int k = 0; k < nlev; ++k) g_rho_old[c2(k, cell, ncells)] += grho_col[k];
    for (int k = 1; k < nlev; ++k) g_vvel[c2(k, cell, ncells)]    += gvvel_col[k];
}

// ============================================================================
// 16A/B. EXACT IDENTITY fct_finish_elem_v841 (ALWAYS exact — frozen OR unfrozen!)
//        Since output[q] = max(0, val / td), whenever fwd_output[q] > 0:
//          val / td == fwd_output[q]  =>  -gy * val / td^2 == -gy * fwd_output[q] / td!
//        ZERO horiz_res/vert_res/mass primals (-3.0 GB/step!) + ZERO g_val_buf (-589 MB!)
// ============================================================================
extern "C" __global__ void uf_fct_finish_fast_cell_vflux_ad(
    int ntracers, int nlev, int ncells, int accum_mask,
    const float* __restrict__ rdzw,
    const float* __restrict__ target_density,
    const float* __restrict__ fwd_output,
    const float* __restrict__ gy_out,
    float* __restrict__ g_mass,
    float* __restrict__ g_target_density,
    float* __restrict__ g_vert_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (nlev + 1) * ncells) return;
    int cell = idx % ncells;
    int k    = idx / ncells;

    int acc_m  = (accum_mask >> 0) & 1;
    int acc_td = (accum_mask >> 1) & 1;
    int acc_vr = (accum_mask >> 2) & 1;

    float inv_td_hi = (k < nlev) ? (1.0f / target_density[idx])                     : 0.0f;
    float inv_td_lo = (k > 0)    ? (1.0f / target_density[c2(k - 1, cell, ncells)]) : 0.0f;
    float rdz_hi    = (k < nlev) ? rdzw[k]     : 0.0f;
    float rdz_lo    = (k > 0)    ? rdzw[k - 1] : 0.0f;

    if (k == nlev) {
        for (int tr = 0; tr < ntracers; ++tr) {
            int qm = q3(tr, nlev - 1, cell, nlev, ncells);
            float gval_lo = (fwd_output[qm] > 0.0f) ? (gy_out[qm] * inv_td_lo) : 0.0f;
            store_grad(g_vert_res, qi3(tr, nlev, cell, nlev, ncells), -rdz_lo * gval_lo, acc_vr);
        }
        return;
    }

    float gtd_acc = 0.0f;
    for (int tr = 0; tr < ntracers; ++tr) {
        int q = q3(tr, k, cell, nlev, ncells);
        float fo = fwd_output[q];
        float gval = 0.0f;
        if (fo > 0.0f) {
            float gy = gy_out[q];
            gval     = gy * inv_td_hi;
            gtd_acc -= gval * fo; // exact: -gy * (val/td) / td == -gval * fwd_output[q]
        }
        store_grad(g_mass, q, gval, acc_m);

        float gval_lo = 0.0f;
        if (k > 0) {
            int qm = q3(tr, k - 1, cell, nlev, ncells);
            if (fwd_output[qm] > 0.0f) gval_lo = gy_out[qm] * inv_td_lo;
        }
        store_grad(g_vert_res, qi3(tr, k, cell, nlev, ncells), rdz_hi * gval - rdz_lo * gval_lo, acc_vr);
    }
    store_grad(g_target_density, idx, gtd_acc, acc_td);
}

extern "C" __global__ void uf_fct_finish_fast_edge_ad(
    int ntracers, int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const float* __restrict__ eoc_acw0,
    const float* __restrict__ eoc_acw1,
    const float* __restrict__ target_density,
    const float* __restrict__ fwd_output,
    const float* __restrict__ gy_out,
    float* __restrict__ g_horiz_res)
{
    constexpr int LPT = 4;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = eoc_c0[edge], c1 = eoc_c1[edge];
    float w0_b = eoc_acw0[edge], w1_b = eoc_acw1[edge];
    int acc = accum_mask & 1;

    float w0_r[LPT], w1_r[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        w0_r[j] = (k < nlev && c0 >= 0) ? (w0_b / target_density[c2(k, c0, ncells)]) : 0.0f;
        w1_r[j] = (k < nlev && c1 >= 0) ? (w1_b / target_density[c2(k, c1, ncells)]) : 0.0f;
    }

    for (int tr = 0; tr < ntracers; ++tr) {
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float gh = 0.0f;
                if (c0 >= 0) {
                    int q0 = q3(tr, k, c0, nlev, ncells);
                    if (fwd_output[q0] > 0.0f) gh += w0_r[j] * gy_out[q0];
                }
                if (c1 >= 0) {
                    int q1 = q3(tr, k, c1, nlev, ncells);
                    if (fwd_output[q1] > 0.0f) gh += w1_r[j] * gy_out[q1];
                }
                store_grad(g_horiz_res, qe3(tr, k, edge, nlev, nedges), gh, acc);
            }
        }
    }
}

// ============================================================================
// 17A/B. BONUS #1: vertical_u_flux_f32 (73.8 ms/step live!) — LPT=8 SOA GATHER
//        Hoists c0,c1 + sliding window v_if[LPT+3] & u[LPT+3] (3-4x less HBM!)
// ============================================================================
extern "C" __global__ void uf_vertical_u_flux_gather_u_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const float* __restrict__ rw,
    const int*   __restrict__ cells_on_edge,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_u)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    const float inv12 = 1.0f / 12.0f;

    // Preload interfaces j = k0 - 1 + m for m in [0 .. LPT + 2] (11 interfaces!)
    float v_if[LPT + 3], av_if[LPT + 3], gy_if[LPT + 3];
    #pragma unroll
    for (int m = 0; m < LPT + 3; ++m) {
        int ji = k0 - 1 + m;
        if (ji >= 1 && ji <= nlev - 1) {
            float v = 0.5f * (rw[c2(ji, c0, ncells)] + rw[c2(ji, c1, ncells)]);
            v_if[m]  = v;
            av_if[m] = fabsf(v);
            gy_if[m] = gy_flux[e2(ji, edge, nedges)];
        } else {
            v_if[m] = 0.0f; av_if[m] = 0.0f; gy_if[m] = 0.0f;
        }
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float gu = 0.0f;
            // Interface ji = k - 1 (slot j)
            int ji0 = k - 1;
            if (ji0 >= 2 && ji0 <= nlev - 2) {
                gu += gy_if[j] * (-v_if[j] + av_if[j]) * inv12;
            }
            // Interface ji = k (slot j + 1)
            int ji1 = k;
            if (ji1 >= 1 && ji1 <= nlev - 1) {
                if (ji1 == 1 || ji1 == nlev - 1) {
                    gu += gy_if[j + 1] * v_if[j + 1] * fzm[ji1];
                } else {
                    gu += gy_if[j + 1] * (7.0f * v_if[j + 1] - 3.0f * av_if[j + 1]) * inv12;
                }
            }
            // Interface ji = k + 1 (slot j + 2)
            int ji2 = k + 1;
            if (ji2 >= 1 && ji2 <= nlev - 1) {
                if (ji2 == 1 || ji2 == nlev - 1) {
                    gu += gy_if[j + 2] * v_if[j + 2] * fzp[ji2];
                } else {
                    gu += gy_if[j + 2] * (7.0f * v_if[j + 2] + 3.0f * av_if[j + 2]) * inv12;
                }
            }
            // Interface ji = k + 2 (slot j + 3)
            int ji3 = k + 2;
            if (ji3 >= 2 && ji3 <= nlev - 2) {
                gu += gy_if[j + 3] * (-v_if[j + 3] - av_if[j + 3]) * inv12;
            }
            store_grad(g_u, e2(k, edge, nedges), gu, acc);
        }
    }
}

extern "C" __global__ void uf_vertical_u_flux_gather_rw_ad(
    int nlev, int ncells, int nedges,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const int*   __restrict__ coe_other_t,
    const float* __restrict__ u,
    const float* __restrict__ rw,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ gy_flux,
    float* __restrict__ g_rw)
{
    constexpr int LPT = 8;
    int nk = nlev - 1;
    int nchunks = (nk + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = 1 + (tid / ncells) * LPT;
    const float inv12 = 1.0f / 12.0f;

    float rw_s[LPT], grw[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        grw[j]  = 0.0f;
        rw_s[j] = (k < nlev) ? rw[c2(k, cell, ncells)] : 0.0f;
    }

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge  = coe_edge_t[m];
        int other = coe_other_t[m];

        // Sliding window of u along vertical levels k0-2 .. k0+LPT (loads each u[k, edge] ONCE!)
        float u_m2 = (k0 >= 2) ? u[e2(k0 - 2, edge, nedges)] : 0.0f;
        float u_m1 = u[e2(k0 - 1, edge, nedges)];
        float u_0  = (k0 < nlev) ? u[e2(k0, edge, nedges)] : 0.0f;

        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                float u_p1 = (k + 1 < nlev) ? u[e2(k + 1, edge, nedges)] : 0.0f;
                float gy = gy_flux[e2(k, edge, nedges)];
                if (gy != 0.0f) {
                    float df_dv;
                    if (k == 1 || k == nlev - 1) {
                        df_dv = fzm[k] * u_0 + fzp[k] * u_m1;
                    } else {
                        float v = 0.5f * (rw_s[j] + rw[c2(k, other, ncells)]);
                        float sg = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
                        df_dv = ((7.0f * (u_0 + u_m1) - (u_p1 + u_m2))
                               + sg * ((u_p1 - u_m2) - 3.0f * (u_0 - u_m1))) * inv12;
                    }
                    grw[j] += 0.5f * gy * df_dv;
                }
                u_m2 = u_m1;
                u_m1 = u_0;
                u_0  = u_p1;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) g_rw[c2(k, cell, ncells)] += grw[j];
    }
}

// ============================================================================
// 18A/B. BONUS #2: tendency_w_to_omega (61.7 ms/step live!) — LPT=8 SOA GATHER
//        Branchless 2-cell eoc_soa + evaluates each interface ki ONCE (not 2x!)
// ============================================================================
extern "C" __global__ void uf_tendency_w_to_omega_gather_cell_ad(
    int nlev, int ncells, int accum_mask,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ zz,
    const float* __restrict__ gy_om,
    float* __restrict__ g_om)
{
    constexpr int LPT = 8;
    int n_if = nlev + 1;
    int nchunks = (n_if + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;
    int acc  = accum_mask & 1;

    float zz_prev = (k0 >= 1 && k0 < nlev) ? zz[c2(k0 - 1, cell, ncells)] : 0.0f;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < n_if) {
            int ic = c2(k, cell, ncells);
            float val;
            if (k == 0 || k == nlev) {
                val = gy_om[ic];
                if (k == 0) zz_prev = zz[ic];
            } else {
                float zz_cur = zz[ic];
                float zz_m = fzm[k] * zz_cur + fzp[k] * zz_prev;
                zz_prev = zz_cur;
                val = gy_om[ic] * zz_m;
            }
            store_grad(g_om, ic, val, acc);
        }
    }
}

extern "C" __global__ void uf_tendency_w_to_omega_gather_edge_ad(
    int nlev, int ncells, int nedges, int max_edges, int accum_mask,
    const int*   __restrict__ eoc_c0,
    const int*   __restrict__ eoc_c1,
    const int*   __restrict__ eoc_s0,
    const int*   __restrict__ eoc_s1,
    const float* __restrict__ eoc_esg0,
    const float* __restrict__ eoc_esg1,
    const float* __restrict__ u_tend,
    const float* __restrict__ fzm,
    const float* __restrict__ fzp,
    const float* __restrict__ zz,
    const float* __restrict__ zb,
    const float* __restrict__ zb3,
    const float* __restrict__ gy_om,
    float* __restrict__ g_u_tend)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = eoc_c0[edge], c1 = eoc_c1[edge];
    int s0 = eoc_s0[edge], s1 = eoc_s1[edge];
    float sg0 = eoc_esg0[edge], sg1 = eoc_esg1[edge];

    // Evaluate each interface ki = k0 .. k0+LPT ONCE (fixes 2x recomputation!)
    float iface_w[LPT + 1];
    float zz0_prev = (c0 >= 0 && k0 >= 1 && k0 < nlev) ? zz[c2(k0 - 1, c0, ncells)] : 0.0f;
    float zz1_prev = (c1 >= 0 && k0 >= 1 && k0 < nlev) ? zz[c2(k0 - 1, c1, ncells)] : 0.0f;
    #pragma unroll
    for (int j = 0; j <= LPT; ++j) {
        int ki = k0 + j;
        float iw = 0.0f;
        if (ki >= 1 && ki < nlev) {
            float sgn_u = copysignf(1.0f, u_tend[e2(ki, edge, nedges)]);
            float fzm_i = fzm[ki], fzp_i = fzp[ki];
            if (c0 >= 0) {
                int ic = c2(ki, c0, ncells);
                float zz_cur = zz[ic];
                float zz_m = fzm_i * zz_cur + fzp_i * zz0_prev;
                zz0_prev = zz_cur;
                int m = ic * max_edges + s0;
                iw -= gy_om[ic] * zz_m * (zb[m] + sgn_u * zb3[m]) * sg0;
            }
            if (c1 >= 0) {
                int ic = c2(ki, c1, ncells);
                float zz_cur = zz[ic];
                float zz_m = fzm_i * zz_cur + fzp_i * zz1_prev;
                zz1_prev = zz_cur;
                int m = ic * max_edges + s1;
                iw -= gy_om[ic] * zz_m * (zb[m] + sgn_u * zb3[m]) * sg1;
            }
        } else if (ki == 0) {
            if (c0 >= 0) zz0_prev = zz[c0];
            if (c1 >= 0) zz1_prev = zz[c1];
        }
        iface_w[j] = iw;
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            float g = 0.0f;
            if (k >= 1)       g += iface_w[j]     * fzm[k];
            if (k + 1 < nlev) g += iface_w[j + 1] * fzp[k + 1];
            store_grad(g_u_tend, e2(k, edge, nedges), g, acc);
        }
    }
}

// ============================================================================
// 19A/B. BONUS #3: recover_edge_velocity_f32 (40.4 ms/step live!) — LPT=8 SOA
//        Hoists c0,c1 in edge_ad & rho_s[LPT] + SOA coe in cell_ad!
// ============================================================================
extern "C" __global__ void uf_recover_edge_vel_gather_edge_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const float* __restrict__ rho,
    const int*   __restrict__ cells_on_edge,
    const float* __restrict__ gy_u,
    float* __restrict__ g_ru)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * nedges) return;
    int edge = tid % nedges;
    int k0   = (tid / nedges) * LPT;

    int c0 = cells_on_edge[2 * edge];
    int c1 = cells_on_edge[2 * edge + 1];
    int acc = accum_mask & 1;

    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) {
            int eidx = e2(k, edge, nedges);
            float den = rho[c2(k, c0, ncells)] + rho[c2(k, c1, ncells)];
            store_grad(g_ru, eidx, (2.0f * gy_u[eidx]) / den, acc);
        }
    }
}

extern "C" __global__ void uf_recover_edge_vel_gather_cell_ad(
    int nlev, int ncells, int nedges, int accum_mask,
    const int*   __restrict__ coe_cnt,
    const int*   __restrict__ coe_edge_t,
    const int*   __restrict__ coe_other_t,
    const float* __restrict__ rho,
    const float* __restrict__ ru,
    const float* __restrict__ gy_u,
    float* __restrict__ g_rho)
{
    constexpr int LPT = 8;
    int nchunks = (nlev + LPT - 1) / LPT;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nchunks * ncells) return;
    int cell = tid % ncells;
    int k0   = (tid / ncells) * LPT;

    float rho_s[LPT], grho[LPT];
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        grho[j]  = 0.0f;
        rho_s[j] = (k < nlev) ? rho[c2(k, cell, ncells)] : 1.0f;
    }

    int cnt = coe_cnt[cell];
    for (int s = 0; s < cnt; ++s) {
        int m = s * ncells + cell;
        int edge  = coe_edge_t[m];
        int other = coe_other_t[m];
        #pragma unroll
        for (int j = 0; j < LPT; ++j) {
            int k = k0 + j;
            if (k < nlev) {
                int eidx = e2(k, edge, nedges);
                float gy = gy_u[eidx];
                if (gy != 0.0f) {
                    float den = rho_s[j] + rho[c2(k, other, ncells)];
                    grho[j] -= (gy * (2.0f * ru[eidx])) / (den * den);
                }
            }
        }
    }

    int acc = accum_mask & 1;
    #pragma unroll
    for (int j = 0; j < LPT; ++j) {
        int k = k0 + j;
        if (k < nlev) store_grad(g_rho, c2(k, cell, ncells), grho[j], acc);
    }
}

// ============================================================================
// 20A/B. Standalone non-fused pure-FP32 acoustic column kernels
//        (used when WOOF_FUSED_ACOUSTIC_COL=0; 0 atomicAdd, 0 double)
// ============================================================================
extern "C" __global__ void uf_acoustic_column_post_w_ad(
    int nlev, int ncells, float dts,
    const float* __restrict__ zz, const float* __restrict__ rho_zz,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    const float* __restrict__ dss, const float* __restrict__ w,
    const float* __restrict__ ewp,
    const float* __restrict__ gy_rw_p, const float* __restrict__ gy_ww_avg,
    float* __restrict__ g_rho_zz, float* __restrict__ g_w,
    float* __restrict__ g_rw, float* __restrict__ g_rw_save,
    float* __restrict__ g_rw_p, float* __restrict__ g_ww_avg)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n_iface = (nlev + 1) * ncells;
    if (idx >= n_iface) return;
    int cell = idx % ncells;
    int k = idx / ncells;

    if (k == 0 || k == nlev) {
        if (gy_rw_p)   g_rw_p[idx]   += gy_rw_p[idx];
        if (gy_ww_avg) g_ww_avg[idx] += gy_ww_avg[idx];
    } else {
        float gy_rw = gy_rw_p   ? gy_rw_p[idx]   : 0.0f;
        float gy_ww = gy_ww_avg ? gy_ww_avg[idx] : 0.0f;
        float gy_eff = gy_rw + ewp[k] * gy_ww;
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
                float gy_eff  = (gy_rw_p ? gy_rw_p[idx] : 0.0f) + ewp[k] * (gy_ww_avg ? gy_ww_avg[idx] : 0.0f);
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
                float gy_eff  = (gy_rw_p ? gy_rw_p[ip] : 0.0f) + ewp[k + 1] * (gy_ww_avg ? gy_ww_avg[ip] : 0.0f);
                float coef    = -gy_eff * inv_den * dts * dss_p * w[ip];
                grho_acc += coef * zz_int * fzp[k + 1];
            }
        }
        if (grho_acc != 0.0f) g_rho_zz[idx] += grho_acc;
    }
}

extern "C" __global__ void uf_acoustic_column_sweep_ad(
    int nlev, int ncells, float dts,
    const float* __restrict__ a_tri, const float* __restrict__ alpha_tri,
    const float* __restrict__ gamma_tri, const float* __restrict__ rw_p_in,
    const float* __restrict__ gy_rw_p,
    float* __restrict__ g_a_tri, float* __restrict__ g_alpha_tri,
    float* __restrict__ g_gamma_tri, float* __restrict__ g_rw_p)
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

// ============================================================================
// 20C/D. EXPERIMENTAL (WOOF_RDA_DYN_COEF_AD=1, off by default). acoustic_coefficients_v841 reverse in two passes:
//        the formulas of fast_acoustic_coefficients_ad (woof/hex mpas_dycore_fast_gather_2_ad.cu) in the same order,
//        but some products contract into other sums than there, so the words differ at single-precision rounding;
//        without its per-thread columns (twenty-odd arrays of 64 words a thread, held in local memory, which
//        made it 3.3 ms a launch at 129,042 columns). Pass 1, a thread a column: the rows a, b, c, their factors
//        alpha, gamma, and the reverse of the factorisation, leaving ga, gb, gc (levels 1..nlev-1) for pass 2.
//        Pass 2, a thread a (level, column): the cotangents of cofwz, coftz, cofwt it needs, and the gradients of
//        cqw, exner, theta, rtheta_p, qtot at its level. A row the original kept in an array and then added to is
//        rounded on its own here (__fmul_rn), so each sum rounds as it did there; a first write stores 0 + value,
//        which is what adding to a zeroed buffer gives.
// ============================================================================
struct AcfCol {
    const float* zz; const float* cqw; const float* ex; const float* th; const float* rb; const float* rtb;
    const float* exb; const float* rtp; const float* qt; const float* rdzw; const float* fzm; const float* fzp;
    const float* rdzu; const float* etp; const float* ewp; const float* cofrz;
    const float* s_ga; const float* s_gb; const float* s_gc;
    const float* gy_cofwz; const float* gy_coftz; const float* gy_cofwt;
    int nlev; int ncells; int cell; float grav; float rcv; float cs2;
};

// the value a gradient is added to: the buffer's word, or 0 on a first write (the word is read either way, so the
// sum stays in one block and contracts as the original's += did)
__device__ __forceinline__ float acf_base(float word, int accum) { return accum ? word : 0.0f; }
__device__ __forceinline__ float acf_cofwt(const AcfCol& p, int k) {
    const int i = c2(k, p.cell, p.ncells);
    return (0.5f * p.rcv * p.zz[i] * p.grav * p.rb[i] / (1.0f + p.qt[i])) * p.ex[i] / ((p.rtb[i] + p.rtp[i]) * p.exb[i]);
}
__device__ __forceinline__ float acf_izz(const AcfCol& p, int k) {
    return p.fzm[k] * p.zz[c2(k, p.cell, p.ncells)] + p.fzp[k] * p.zz[c2(k - 1, p.cell, p.ncells)];
}
__device__ __forceinline__ float acf_cofwr(const AcfCol& p, int k) {
    if (k < 1) return 0.0f;
    const float izz = acf_izz(p, k);
    return 0.5f * p.grav * izz;
}
__device__ __forceinline__ float acf_cofwz(const AcfCol& p, int k) {
    if (k < 1) return 0.0f;
    const float izz = acf_izz(p, k);
    return p.cs2 * izz * p.rdzu[k] * p.cqw[c2(k, p.cell, p.ncells)]
         * (p.fzm[k] * p.ex[c2(k, p.cell, p.ncells)] + p.fzp[k] * p.ex[c2(k - 1, p.cell, p.ncells)]);
}
__device__ __forceinline__ float acf_coftz(const AcfCol& p, int k) {
    if (k < 1 || k > p.nlev - 1) return 0.0f;
    return p.fzm[k] * p.th[c2(k, p.cell, p.ncells)] + p.fzp[k] * p.th[c2(k - 1, p.cell, p.ncells)];
}
// pass-2 helpers: the scaled factor cotangents of row k (1 <= k <= nlev-1)
__device__ __forceinline__ float acf_gcv(const AcfCol& p, int k) {
    return p.s_gc[c2(k, p.cell, p.ncells)] * p.etp[k] * p.ewp[k + 1];
}
__device__ __forceinline__ float acf_gbv(const AcfCol& p, int k) {
    return p.s_gb[c2(k, p.cell, p.ncells)] * p.ewp[k];
}
__device__ __forceinline__ float acf_gav(const AcfCol& p, int k) {
    return p.s_ga[c2(k, p.cell, p.ncells)] * p.etp[k - 1] * p.ewp[k - 1];
}
// final cotangent of cofwz at level j (1 <= j <= nlev-1)
__device__ float acf_gcofwz(const AcfCol& p, int j) {
    const int i = c2(j, p.cell, p.ncells);
    float g = p.gy_cofwz ? p.gy_cofwz[i] : 0.0f;
    const float zz_j = p.zz[i];
    const float zz_jm = p.zz[c2(j - 1, p.cell, p.ncells)];
    float gcv = acf_gcv(p, j);
    g -= gcv * acf_coftz(p, j + 1) * p.rdzw[j] * zz_j;
    float gbv = acf_gbv(p, j);
    float um = p.etp[j] * p.rdzw[j] * zz_j;
    float lm = p.etp[j - 1] * p.rdzw[j - 1] * zz_jm;
    g += gbv * acf_coftz(p, j) * (um + lm);
    float gav = acf_gav(p, j);
    g -= gav * acf_coftz(p, j - 1) * p.rdzw[j - 1] * zz_jm;
    return g;
}
// final cotangent of coftz at level j (1 <= j <= nlev-1): rows j-1, j, j+1 in the order the original loop adds them
__device__ float acf_gcoftz(const AcfCol& p, int j) {
    float g = p.gy_coftz ? p.gy_coftz[c2(j, p.cell, p.ncells)] : 0.0f;
    if (j - 1 >= 1) {
        const int k = j - 1;
        float gcv = acf_gcv(p, k);
        g += gcv * (acf_cofwt(p, k) - acf_cofwz(p, k) * p.zz[c2(k, p.cell, p.ncells)]) * p.rdzw[k];
    }
    {
        const int k = j;
        float gbv = acf_gbv(p, k);
        const float zz_k = p.zz[c2(k, p.cell, p.ncells)];
        const float zz_km = p.zz[c2(k - 1, p.cell, p.ncells)];
        float um = p.etp[k] * p.rdzw[k] * zz_k;
        float lm = p.etp[k - 1] * p.rdzw[k - 1] * zz_km;
        float uh = p.etp[k] * acf_cofwt(p, k) * p.rdzw[k];
        float lh = p.etp[k - 1] * acf_cofwt(p, k - 1) * p.rdzw[k - 1];
        g += gbv * (acf_cofwz(p, k) * (um + lm) - (uh - lh));
    }
    if (j + 1 <= p.nlev - 1) {
        const int k = j + 1;
        float gav = acf_gav(p, k);
        g -= gav * (acf_cofwz(p, k) * p.zz[c2(k - 1, p.cell, p.ncells)] + acf_cofwt(p, k - 1)) * p.rdzw[k - 1];
    }
    return g;
}
// final cotangent of cofwt at level j (0 <= j <= nlev-1)
__device__ float acf_gcofwt(const AcfCol& p, int j) {
    float g = p.gy_cofwt ? p.gy_cofwt[c2(j, p.cell, p.ncells)] : 0.0f;
    if (j >= 1) {
        float gcv = acf_gcv(p, j);
        g += gcv * acf_coftz(p, j + 1) * p.rdzw[j];
        float gbv = acf_gbv(p, j);
        g -= gbv * acf_coftz(p, j) * p.etp[j] * p.rdzw[j];
    }
    if (j + 1 <= p.nlev - 1) {
        const int k = j + 1;
        float gbv = acf_gbv(p, k);
        g += gbv * acf_coftz(p, k) * p.etp[k - 1] * p.rdzw[k - 1];
        float gav = acf_gav(p, k);
        g -= gav * acf_coftz(p, k - 1) * p.rdzw[k - 1];
    }
    return g;
}

extern "C" __global__ void uf_acoustic_coefficients_col_ad(
    int nlev, int ncells, float dts_f, float grav_f, float rgas_f, float cp_f,
    const float* zz, const float* cqw, const float* exner, const float* theta,
    const float* rho_base, const float* rtheta_base, const float* exner_base,
    const float* rtheta_p, const float* qtot,
    const float* rdzw, const float* fzm, const float* fzp,
    const float* rdzu, const float* etp, const float* ewp, const float* cofrz,
    const float* gy_a, const float* gy_b, const float* gy_c,
    const float* gy_alpha, const float* gy_gamma,
    float* s_ga, float* s_gb, float* s_gc)
{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells || nlev > 64) return;
    AcfCol p;
    p.zz = zz; p.cqw = cqw; p.ex = exner; p.th = theta; p.rb = rho_base; p.rtb = rtheta_base; p.exb = exner_base;
    p.rtp = rtheta_p; p.qt = qtot; p.rdzw = rdzw; p.fzm = fzm; p.fzp = fzp; p.rdzu = rdzu; p.etp = etp; p.ewp = ewp;
    p.cofrz = cofrz; p.s_ga = nullptr; p.s_gb = nullptr; p.s_gc = nullptr;
    p.gy_cofwz = nullptr; p.gy_coftz = nullptr; p.gy_cofwt = nullptr;
    p.nlev = nlev; p.ncells = ncells; p.cell = cell;
    const float grav = grav_f;
    const float rcv  = rgas_f / (cp_f - rgas_f);
    const float cs2  = cp_f * rcv;
    const float dts2 = dts_f * dts_f;
    p.grav = grav; p.rcv = rcv; p.cs2 = cs2;

    float l_al[64], l_gm[64], l_a[64], l_c[64];
    l_al[0] = 0.0f; l_gm[0] = 0.0f; l_a[0] = 0.0f; l_c[0] = 0.0f;
    for (int k = 1; k < nlev; ++k) {
        const float cofwr_k = acf_cofwr(p, k);
        const float cofwz_k = acf_cofwz(p, k);
        const float coftz_km = acf_coftz(p, k - 1);
        const float coftz_k = acf_coftz(p, k);
        const float cofwt_km = acf_cofwt(p, k - 1);
        const float cofwt_k = acf_cofwt(p, k);
        const float zz_k = zz[c2(k, cell, ncells)];
        const float zz_km = zz[c2(k - 1, cell, ncells)];
        float av = -cofwz_k * coftz_km * rdzw[k - 1] * zz_km
                  + cofwr_k * cofrz[k - 1]
                  - cofwt_km * coftz_km * rdzw[k - 1];
        const float a_k = av * etp[k - 1] * ewp[k - 1];

        float um = etp[k] * rdzw[k] * zz_k;
        float lm = etp[k - 1] * rdzw[k - 1] * zz_km;
        float uh = etp[k] * cofwt_k * rdzw[k];
        float lh = etp[k - 1] * cofwt_km * rdzw[k - 1];
        float bv = cofwz_k * coftz_k * (um + lm)
                  - coftz_k * (uh - lh)
                  + cofwr_k * (etp[k] * cofrz[k] - etp[k - 1] * cofrz[k - 1]);
        const float b_k = __fmul_rn(bv, ewp[k]);

        float c_k = 0.0f;
        if (k < nlev - 1) {
            const float coftz_kp = acf_coftz(p, k + 1);
            float cv = -cofwz_k * coftz_kp * rdzw[k] * zz_k
                      - cofwr_k * cofrz[k]
                      + cofwt_k * coftz_kp * rdzw[k];
            c_k = __fmul_rn(__fmul_rn(cv, etp[k]), ewp[k + 1]);
        }
        float den = 1.0f + dts2 * (b_k - a_k * l_gm[k - 1]);
        l_al[k] = 1.0f / den;
        l_gm[k] = dts2 * c_k * l_al[k];
        l_a[k] = a_k;
        l_c[k] = c_k;
    }

    float ggm_k = gy_gamma ? gy_gamma[c2(nlev - 1, cell, ncells)] : 0.0f;
    for (int k = nlev - 1; k >= 1; --k) {
        const int i = c2(k, cell, ncells);
        float gc_k = gy_c ? gy_c[i] : 0.0f;
        gc_k += ggm_k * dts2 * l_al[k];
        float gal_k = gy_alpha ? gy_alpha[i] : 0.0f;
        gal_k += ggm_k * dts2 * l_c[k];
        float gden = -gal_k * l_al[k] * l_al[k];
        float gb_k = gy_b ? gy_b[i] : 0.0f;
        gb_k += gden * dts2;
        float ga_k = gy_a ? gy_a[i] : 0.0f;
        ga_k -= gden * dts2 * l_gm[k - 1];
        float ggm_km = gy_gamma ? gy_gamma[c2(k - 1, cell, ncells)] : 0.0f;
        ggm_km -= gden * dts2 * l_a[k];
        ggm_k = ggm_km;
        s_ga[i] = ga_k;
        s_gb[i] = gb_k;
        s_gc[i] = (k == nlev - 1) ? 0.0f : gc_k;
    }
}

extern "C" __global__ void uf_acoustic_coefficients_lev_ad(
    int nlev, int ncells, float grav_f, float rgas_f, float cp_f, int accum_mask,
    const float* zz, const float* cqw, const float* exner, const float* theta,
    const float* rho_base, const float* rtheta_base, const float* exner_base,
    const float* rtheta_p, const float* qtot,
    const float* rdzw, const float* fzm, const float* fzp,
    const float* rdzu, const float* etp, const float* ewp, const float* cofrz,
    const float* gy_cofwz, const float* gy_coftz, const float* gy_cofwt,
    const float* s_ga, const float* s_gb, const float* s_gc,
    float* g_cqw, float* g_exner, float* g_theta, float* g_rtheta_p, float* g_qtot)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nlev * ncells || nlev > 64) return;
    const int cell = idx % ncells;
    const int j = idx / ncells;
    AcfCol p;
    p.zz = zz; p.cqw = cqw; p.ex = exner; p.th = theta; p.rb = rho_base; p.rtb = rtheta_base; p.exb = exner_base;
    p.rtp = rtheta_p; p.qt = qtot; p.rdzw = rdzw; p.fzm = fzm; p.fzp = fzp; p.rdzu = rdzu; p.etp = etp; p.ewp = ewp;
    p.cofrz = cofrz; p.s_ga = s_ga; p.s_gb = s_gb; p.s_gc = s_gc;
    p.gy_cofwz = gy_cofwz; p.gy_coftz = gy_coftz; p.gy_cofwt = gy_cofwt;
    p.nlev = nlev; p.ncells = ncells; p.cell = cell;
    const float grav = grav_f;
    const float rcv  = rgas_f / (cp_f - rgas_f);
    const float cs2  = cp_f * rcv;
    p.grav = grav; p.rcv = rcv; p.cs2 = cs2;
    const int i = c2(j, cell, ncells);

    float gth = 0.0f;
    if (j >= 1) gth += acf_gcoftz(p, j) * fzm[j];
    if (j + 1 <= nlev - 1) gth += acf_gcoftz(p, j + 1) * fzp[j + 1];

    float gex = 0.0f;
    if (j >= 1) {
        float izz = acf_izz(p, j);
        float base = cs2 * izz * rdzu[j];
        float ex_int = fzm[j] * exner[i] + fzp[j] * exner[c2(j - 1, cell, ncells)];
        const float gcz = acf_gcofwz(p, j);
        const float d0 = acf_base(g_cqw[i], accum_mask & 1);
        g_cqw[i] = d0 + gcz * base * ex_int;
        float g_ei = gcz * base * cqw[i];
        gex += g_ei * fzm[j];
    } else if (!(accum_mask & 1)) {
        g_cqw[i] = 0.0f;
    }
    if (j + 1 <= nlev - 1) {
        const int k = j + 1;
        float izz = acf_izz(p, k);
        float base = cs2 * izz * rdzu[k];
        const float gcz = acf_gcofwz(p, k);
        float g_ei = gcz * base * cqw[c2(k, cell, ncells)];
        gex += g_ei * fzp[k];
    }

    const float g = acf_gcofwt(p, j);
    float d_qt = 1.0f + qtot[i];
    float d_rt = rtheta_base[i] + rtheta_p[i];
    float c_ex = (0.5f * rcv * zz[i] * grav * rho_base[i]) / (d_qt * d_rt * exner_base[i]);
    gex += g * c_ex;
    const float cofwt_j = acf_cofwt(p, j);
    const float d_ex = acf_base(g_exner[i], accum_mask & 2);
    g_exner[i] = d_ex + gex;
    const float d_th = acf_base(g_theta[i], accum_mask & 4);
    g_theta[i] = d_th + gth;
    const float d_q = acf_base(g_qtot[i], accum_mask & 16);
    g_qtot[i] = d_q - g * cofwt_j / d_qt;
    const float d_r = acf_base(g_rtheta_p[i], accum_mask & 8);
    g_rtheta_p[i] = d_r - g * cofwt_j / d_rt;
}

// 20B'. The same column reverse, word for word, with the gradient of rw_p written as each level is final (one pass
//       over the column fewer) and, on a first write, stored as 0 + value without the zeroed buffer read first.
//       t is rounded on its own (__fmul_rn), as the original's stored gy[k] was, before it is added.
extern "C" __global__ void uf_acoustic_column_sweep2_ad(
    int nlev, int ncells, float dts,
    const float* __restrict__ a_tri, const float* __restrict__ alpha_tri,
    const float* __restrict__ gamma_tri, const float* __restrict__ rw_p_in,
    const float* __restrict__ gy_rw_p,
    float* __restrict__ g_a_tri, float* __restrict__ g_alpha_tri,
    float* __restrict__ g_gamma_tri, float* __restrict__ g_rw_p, int acc_rw)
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
    {
        int i = c2(nlev, cell, ncells);
        float d = acf_base(g_rw_p[i], acc_rw);
        g_rw_p[i] = d + gy[nlev];
    }
    for (int k = nlev - 1; k >= 1; --k) {
        int i = c2(k, cell, ncells);
        float gk = gy[k];
        float y_in_k = rw_p_in[i];
        float y_prev = y[k - 1];
        float a_k    = a_tri[i];
        float al_k   = alpha_tri[i];
        if (g_alpha_tri) g_alpha_tri[i] += gk * (y_in_k - dts2 * a_k * y_prev);
        float t = __fmul_rn(gk, al_k);
        if (g_a_tri) g_a_tri[i] -= t * dts2 * y_prev;
        gy[k - 1] -= t * dts2 * a_k;
        gy[k] = t;
        float d = acf_base(g_rw_p[i], acc_rw);
        g_rw_p[i] = d + t;
    }
    {
        int i = c2(0, cell, ncells);
        float d = acf_base(g_rw_p[i], acc_rw);
        g_rw_p[i] = d + gy[0];
    }
}

// ============================================================================
// 20.1 The acoustic column's reverse in one launch (0 atomic, 0 double): post_rt -> post_w -> sweep -> pre
//      One thread a column runs, level by level, the arithmetic of the four reverse kernels the substep's column takes
//      one after the other (fast_acoustic_column_post_rt_ad and fast_acoustic_column_pre_ad, gradients in float;
//      uf_acoustic_column_post_w_ad; uf_acoustic_column_sweep2_ad): each expression written as there, each gradient
//      word added to in the same order. The cotangents one kernel hands the next through a fresh gradient buffer stay
//      in the thread (0 + the word, as the fresh buffer gave). A gradient whose accumulate bit in acc is 0 is a fresh
//      buffer the kernel writes whole (the words the four kernels leave at 0 are written 0); with the bit 1 it is read
//      and added to, and words they leave alone are left alone. flags: 1 post_rt ran (its cotangents were there).
//      Same words as the four launches (THE BREAKAGE THIS PREVENTS: a fused reverse that reassociates or skips an
//      add of 0 gives a gradient that differs in the last bits from the unfused one; the old fused kernel above did).
// ============================================================================
#define CHAIN_BASE(g, i, bit) (((acc >> (bit)) & 1) ? (g)[i] : 0.0f)
#define CHAIN_ZERO(g, i, bit) do { if (!((acc >> (bit)) & 1)) (g)[i] = 0.0f; } while (0)
// the gradients are buffers of their own (_chain_col_ok), the inputs only read
#define CR __restrict__
// four levels a pass of the level loops: more loads in flight (1.42 against 1.46 ms at 129,042 columns, same words)
#define CHAIN_PRAGMA(x) _Pragma(#x)
#define CHAIN_UNROLL4 CHAIN_PRAGMA(unroll 4)
// accumulate bits
#define CB_RS 0
#define CB_TS 1
#define CB_COFTZ 2
#define CB_RHOZZ 3
#define CB_W 4
#define CB_RW 5
#define CB_RWS 6
#define CB_A 7
#define CB_AL 8
#define CB_GM 9
#define CB_TRW 10
#define CB_CWR 11
#define CB_CWZ 12
#define CB_CWT 13
#define CB_RWP 14
#define CB_RPP 15
#define CB_RTPP 16
#define CB_WW 17

extern "C" __global__ void uf_acoustic_column_chain_ad(
    int nlev, int ncells, float dts, int acc, int flags,
    // post_rt (nlev, ncells, dts, rdzw, rs, ts, coftz, cofrz, ewp, rw_p, rho_pp, rtheta_pp)
    const float* CR rdzw, const float* CR coftz, const float* CR cofrz, const float* CR ewp_rt, const float* CR rw_p_rt,
    const float* CR gy_rho_pp, const float* CR gy_rtheta_pp,
    // post_w (nlev, ncells, dts, zz, rho_zz, fzm, fzp, dss, w, rw, rw_save, ewp, rw_p, ww_avg)
    const float* CR zz_pw, const float* CR rho_zz, const float* CR fzm, const float* CR fzp, const float* CR dss, const float* CR w,
    const float* CR ewp_pw, const float* CR gy_rw_p, const float* CR gy_ww_avg,
    // sweep (nlev, ncells, dts, a_tri, alpha_tri, gamma_tri, rw_p)
    const float* CR a_tri, const float* CR alpha_tri, const float* CR gamma_tri, const float* CR rw_p_in,
    // pre (nlev, ncells, dts, zz, tend_rw, rs, ts, cofwr, cofwz, cofwt, etp, etm, ewm, rw_p, rho_pp, rtheta_pp, ww_avg)
    const float* CR zz, const float* CR rs, const float* CR ts, const float* CR cofwr, const float* CR cofwz, const float* CR cofwt,
    const float* CR etp, const float* CR etm, const float* CR ewm, const float* CR rho_pp, const float* CR rtheta_pp,
    // gradients
    float* CR g_rs, float* CR g_ts, float* CR g_coftz,
    float* CR g_rho_zz, float* CR g_w, float* CR g_rw, float* CR g_rw_save,
    float* CR g_a_tri, float* CR g_alpha_tri, float* CR g_gamma_tri,
    float* CR g_tend_rw, float* CR g_cofwr, float* CR g_cofwz, float* CR g_cofwt,
    float* CR g_rw_p, float* CR g_rho_pp, float* CR g_rtheta_pp, float* CR g_ww_avg)
{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= ncells) return;
    const int rt_on = flags & 1;
    float y[65], z[65], gy[65];

    // ---- 1. post_rt and post_w, interface k = 0..nlev; post_w's level k - 1 once interface k is known ----
    float gr_m = 0.0f, gt_m = 0.0f;     // post_rt's cotangents at level k - 1
    float v1_m = 0.0f, q_m = 0.0f;      // post_w's cotangents at interface k - 1
    CHAIN_UNROLL4
    for (int k = 0; k <= nlev; ++k) {
        const int idx = c2(k, cell, ncells);
        float v1 = gy_rw_p ? gy_rw_p[idx] : 0.0f;
        float gr_k = 0.0f, gt_k = 0.0f;
        if (rt_on) {
            // fast_acoustic_column_post_rt_ad
            if (k < nlev) {
                gr_k = gy_rho_pp ? gy_rho_pp[idx] : 0.0f;
                gt_k = gy_rtheta_pp ? gy_rtheta_pp[idx] : 0.0f;
            }
            float grw = 0.0f;
            float gct = 0.0f;
            float ewp_k = ewp_rt[k];
            float ct_k  = coftz[idx];
            float rw_k  = rw_p_rt[idx];
            if (k < nlev) {
                float gr = gr_k;
                float gt = gt_k;
                grw += gr * (dts * cofrz[k] * ewp_k)
                     + gt * (dts * rdzw[k] * ewp_k * ct_k);
                gct += gt * (dts * rdzw[k] * ewp_k * rw_k);
            }
            if (k > 0) {
                float gr = gr_m;
                float gt = gt_m;
                grw -= gr * (dts * cofrz[k - 1] * ewp_k)
                     + gt * (dts * rdzw[k - 1] * ewp_k * ct_k);
                gct -= gt * (dts * rdzw[k - 1] * ewp_k * rw_k);
            }
            v1 = v1 + grw;
            g_coftz[idx] = CHAIN_BASE(g_coftz, idx, CB_COFTZ) + gct;
        }
        // uf_acoustic_column_post_w_ad at interface k: v2 is its g_rw_p word (the sweep's cotangent)
        const float q = gy_ww_avg ? gy_ww_avg[idx] : 0.0f;
        float v2;
        if (k == 0 || k == nlev) {
            v2 = gy_rw_p || rt_on ? 0.0f + v1 : 0.0f;
            CHAIN_ZERO(g_rw_save, idx, CB_RWS);
            CHAIN_ZERO(g_rw, idx, CB_RW);
            CHAIN_ZERO(g_w, idx, CB_W);
        } else {
            float gy_rw = v1;
            float gy_ww = q;
            float gy_eff = gy_rw + ewp_pw[k] * gy_ww;
            float dss_i = dss[idx];
            if (dss_i == 0.0f) {
                v2 = 0.0f + gy_eff;
                CHAIN_ZERO(g_rw_save, idx, CB_RWS);
                CHAIN_ZERO(g_rw, idx, CB_RW);
                CHAIN_ZERO(g_w, idx, CB_W);
            } else {
                int im = c2(k - 1, cell, ncells);
                float zz_int  = fzm[k] * zz_pw[idx]  + fzp[k] * zz_pw[im];
                float rho_int = fzm[k] * rho_zz[idx] + fzp[k] * rho_zz[im];
                float inv_den = 1.0f / (1.0f + dts * dss_i);
                v2 = 0.0f + gy_eff * inv_den;
                // the separate kernel contracts both adds of g_dsav (gy_eff * (inv_den - 1)) into the word added to
                const float dm1 = inv_den - 1.0f;
                g_rw_save[idx] = __fmaf_rn(gy_eff, dm1, CHAIN_BASE(g_rw_save, idx, CB_RWS));
                g_rw[idx]      = __fmaf_rn(-gy_eff, dm1, CHAIN_BASE(g_rw, idx, CB_RW));
                g_w[idx]       = CHAIN_BASE(g_w, idx, CB_W) - gy_eff * inv_den * dts * dss_i * zz_int * rho_int;
            }
        }
        gy[k] = v2;
        // post_w's level kl = k - 1 (interfaces kl and kl + 1 = k)
        if (k >= 1) {
            const int kl = k - 1;
            const int il = c2(kl, cell, ncells);
            float grho_acc = 0.0f;
            if (kl >= 1) {
                float dss_i = dss[il];
                if (dss_i != 0.0f) {
                    int im = c2(kl - 1, cell, ncells);
                    float zz_int  = fzm[kl] * zz_pw[il] + fzp[kl] * zz_pw[im];
                    float inv_den = 1.0f / (1.0f + dts * dss_i);
                    float gy_eff  = v1_m + ewp_pw[kl] * q_m;
                    float coef    = -gy_eff * inv_den * dts * dss_i * w[il];
                    grho_acc += coef * zz_int * fzm[kl];
                }
            }
            if (kl + 1 < nlev) {
                int ip = idx;
                float dss_p = dss[ip];
                if (dss_p != 0.0f) {
                    float zz_int  = fzm[kl + 1] * zz_pw[ip] + fzp[kl + 1] * zz_pw[il];
                    float inv_den = 1.0f / (1.0f + dts * dss_p);
                    float gy_eff  = v1 + ewp_pw[kl + 1] * q;
                    float coef    = -gy_eff * inv_den * dts * dss_p * w[ip];
                    grho_acc += coef * zz_int * fzp[kl + 1];
                }
            }
            if (grho_acc != 0.0f) g_rho_zz[il] = CHAIN_BASE(g_rho_zz, il, CB_RHOZZ) + grho_acc;
            else CHAIN_ZERO(g_rho_zz, il, CB_RHOZZ);
        }
        gr_m = gr_k; gt_m = gt_k; v1_m = v1; q_m = q;
    }

    // ---- 2. uf_acoustic_column_sweep2_ad: the Thomas solve again, then its reverse down to the last loop ----
    {
        const float dts2 = dts * dts;
        // sweep2's load loop and elimination in one pass (the same words: y[k] is rw_p_in's word when eliminated)
        y[0] = rw_p_in[c2(0, cell, ncells)];
        for (int k = 1; k < nlev; ++k) {
            int i = c2(k, cell, ncells);
            y[k] = (rw_p_in[i] - (dts2 * a_tri[i]) * y[k - 1]) * alpha_tri[i];
        }
        y[nlev] = rw_p_in[c2(nlev, cell, ncells)];
        z[nlev] = y[nlev];
        for (int k = nlev - 1; k >= 0; --k) {
            int i = c2(k, cell, ncells);
            z[k] = y[k] - gamma_tri[i] * z[k + 1];
        }
        for (int k = 0; k <= nlev - 1; ++k) {
            int i = c2(k, cell, ncells);
            float gk = gy[k];
            g_gamma_tri[i] = CHAIN_BASE(g_gamma_tri, i, CB_GM) - gk * z[k + 1];
            gy[k + 1] -= gamma_tri[i] * gk;
        }
        {
            int i = c2(nlev, cell, ncells);
            CHAIN_ZERO(g_gamma_tri, i, CB_GM);
            CHAIN_ZERO(g_alpha_tri, i, CB_AL);
            CHAIN_ZERO(g_a_tri, i, CB_A);
        }
    }

    // ---- 3. the sweep's last loop and fast_acoustic_column_pre_ad, k = nlev..0 ----
    {
        const float dts2 = dts * dts;
        float v3_p = 0.0f;                  // the sweep's rw_p word (pre's cotangent) at interface k + 1
        CHAIN_UNROLL4
        for (int k = nlev; k >= 0; --k) {
            const int idx = c2(k, cell, ncells);
            float v3;
            if (k == nlev) {
                v3 = 0.0f + gy[nlev];
            } else if (k >= 1) {
                int i = idx;
                float gk = gy[k];
                float y_in_k = rw_p_in[i];
                float y_prev = y[k - 1];
                float a_k    = a_tri[i];
                float al_k   = alpha_tri[i];
                g_alpha_tri[i] = CHAIN_BASE(g_alpha_tri, i, CB_AL) + gk * (y_in_k - dts2 * a_k * y_prev);
                float t = __fmul_rn(gk, al_k);
                g_a_tri[i] = CHAIN_BASE(g_a_tri, i, CB_A) - t * dts2 * y_prev;
                gy[k - 1] -= t * dts2 * a_k;
                gy[k] = t;
                v3 = 0.0f + t;
            } else {
                CHAIN_ZERO(g_alpha_tri, idx, CB_AL);
                CHAIN_ZERO(g_a_tri, idx, CB_A);
                v3 = 0.0f + gy[0];
            }
            // pre's ww_avg cotangent: post_w's g_ww_avg word (0 + gy_ww_avg, or the fresh 0)
            const float qk = gy_ww_avg ? gy_ww_avg[idx] : 0.0f;
            const float ww_k = gy_ww_avg ? 0.0f + qk : 0.0f;
            // fast_acoustic_column_pre_ad at interface k
            if (k == 0 || k == nlev) {
                g_rw_p[idx]   = CHAIN_BASE(g_rw_p, idx, CB_RWP) + v3;
                g_ww_avg[idx] = CHAIN_BASE(g_ww_avg, idx, CB_WW) + ww_k;
                CHAIN_ZERO(g_tend_rw, idx, CB_TRW);
                CHAIN_ZERO(g_cofwz, idx, CB_CWZ);
                CHAIN_ZERO(g_cofwr, idx, CB_CWR);
            } else {
                int im = c2(k - 1, cell, ncells);
                float gy_rw = v3;
                float gy_ww = ww_k;
                g_ww_avg[idx]  = CHAIN_BASE(g_ww_avg, idx, CB_WW) + gy_ww;
                g_rw_p[idx]    = CHAIN_BASE(g_rw_p, idx, CB_RWP) + (gy_rw + ewm[k] * gy_ww);
                float g_in     = dts * gy_rw;
                g_tend_rw[idx] = CHAIN_BASE(g_tend_rw, idx, CB_TRW) + g_in;

                float th_imp  = etp[k] * zz[idx] * ts[idx]
                               - etp[k - 1] * zz[im] * ts[im];
                float th_exp  = etm[k] * zz[idx] * rtheta_pp[idx]
                               - etm[k - 1] * zz[im] * rtheta_pp[im];
                float dn_imp  = etp[k] * rs[idx] + etp[k - 1] * rs[im];
                float dn_exp  = etm[k] * rho_pp[idx] + etm[k - 1] * rho_pp[im];

                g_cofwz[idx] = CHAIN_BASE(g_cofwz, idx, CB_CWZ) - g_in * (th_imp + th_exp);
                g_cofwr[idx] = CHAIN_BASE(g_cofwr, idx, CB_CWR) - g_in * (dn_imp + dn_exp);
            }
            // fast_acoustic_column_pre_ad at level k (interfaces k and k + 1)
            if (k < nlev) {
                float grs = 0.0f, gts = 0.0f, grpp = 0.0f, grtpp = 0.0f, gcwt = 0.0f;
                float zz_k = zz[idx];
                float etp_k = etp[k];
                float etm_k = etm[k];
                float heat_k = etp_k * ts[idx] + etm_k * rtheta_pp[idx];

                if (k >= 1) {
                    float g_in = dts * v3;
                    float cwz = cofwz[idx];
                    float cwr = cofwr[idx];
                    float cwt = cofwt[idx];
                    gts   += g_in * (-cwz * etp_k * zz_k + cwt * etp_k);
                    grtpp += g_in * (-cwz * etm_k * zz_k + cwt * etm_k);
                    grs   += g_in * (-cwr * etp_k);
                    grpp  += g_in * (-cwr * etm_k);
                    gcwt  += g_in * heat_k;
                }
                if (k + 1 <= nlev - 1) {
                    int ip = c2(k + 1, cell, ncells);
                    float g_in = dts * v3_p;
                    float cwz = cofwz[ip];
                    float cwr = cofwr[ip];
                    float cwt = cofwt[idx];
                    gts   += g_in * (+cwz * etp_k * zz_k + cwt * etp_k);
                    grtpp += g_in * (+cwz * etm_k * zz_k + cwt * etm_k);
                    grs   += g_in * (-cwr * etp_k);
                    grpp  += g_in * (-cwr * etm_k);
                    gcwt  += g_in * heat_k;
                }
                // post_rt's add (g_rs += gy_rho_pp), then pre's
                float rs_w = CHAIN_BASE(g_rs, idx, CB_RS);
                float ts_w = CHAIN_BASE(g_ts, idx, CB_TS);
                if (rt_on) {
                    rs_w = rs_w + (gy_rho_pp ? gy_rho_pp[idx] : 0.0f);
                    ts_w = ts_w + (gy_rtheta_pp ? gy_rtheta_pp[idx] : 0.0f);
                }
                g_rs[idx]        = rs_w + grs;
                g_ts[idx]        = ts_w + gts;
                g_rho_pp[idx]    = CHAIN_BASE(g_rho_pp, idx, CB_RPP) + grpp;
                g_rtheta_pp[idx] = CHAIN_BASE(g_rtheta_pp, idx, CB_RTPP) + grtpp;
                g_cofwt[idx]     = CHAIN_BASE(g_cofwt, idx, CB_CWT) + gcwt;
            }
            v3_p = v3;
        }
    }
}
#undef CHAIN_BASE
#undef CHAIN_ZERO
#undef CR
#undef CHAIN_PRAGMA
#undef CHAIN_UNROLL4

// ============================================================================
// 21. 128-Thread Warp-Shuffle + Shared-Memory Block Reduction Helper (0 double, 0 atomic)
//     Used ONLY by tiny CSR overflow tails for high-degree partitioned halo/clamp
//     nodes (e.g. cell 0 receiving 11,705 outer-halo clamped edges -> 140 KB CSR
//     instead of 15.7 GB dense SOA, <0.015 ms, 100% exact!).
// ============================================================================
__device__ __forceinline__ float uf_block_sum_128(float val) {
    __shared__ float smem[4];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, off);
    }
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        val = (lane < 4) ? smem[lane] : 0.0f;
        val += __shfl_down_sync(0xffffffffu, val, 2);
        val += __shfl_down_sync(0xffffffffu, val, 1);
    }
    return val;
}

// --- 21.1 adv_in overflow tails ---
extern "C" __global__ void uf_theta_ef_adv_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float coeff_f,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_a0, const float* __restrict__ ovf_a3,
    const float* __restrict__ ru, const float* __restrict__ gy_flux,
    float* __restrict__ g_theta)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        int eidx = e2(k, e, nedges);
        float gy = gy_flux[eidx];
        if (gy != 0.0f) {
            float rk = ru[eidx];
            acc += gy * rk * (ovf_a0[p] + copysignf(1.0f, rk) * coeff_f * ovf_a3[p]);
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_theta[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_w_ef_adv_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float coeff_f,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_a0, const float* __restrict__ ovf_a3,
    const float* __restrict__ ru, const float* __restrict__ fzm, const float* __restrict__ fzp,
    const float* __restrict__ gy_flux, float* __restrict__ g_w)
{
    int nk = nlev - 1;
    int bid = blockIdx.x;
    if (bid >= ovf_n * nk) return;
    int oi = bid / nk, k = 1 + (bid % nk);
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float fzm_k = fzm[k], fzp_k = fzp[k];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        int eidx = e2(k, e, nedges);
        float gy = gy_flux[eidx];
        if (gy != 0.0f) {
            float ru_int = fzm_k * ru[eidx] + fzp_k * ru[e2(k - 1, e, nedges)];
            acc += gy * ru_int * (ovf_a0[p] + copysignf(1.0f, ru_int) * coeff_f * ovf_a3[p]);
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_w[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_transport_ev_adv_ovf_ad(
    int ntracers, int nlev, int ncells, int nedges, int is_mono, int ovf_n, float coeff_f,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_a0, const float* __restrict__ ovf_a3,
    const float* __restrict__ velocity, const float* __restrict__ gy_ev,
    float* __restrict__ g_stage)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev * ntracers) return;
    int tr   = bid % ntracers;
    int rest = bid / ntracers;
    int k    = rest % nlev;
    int oi   = rest / nlev;
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        float gy = gy_ev[qe3(tr, k, e, nlev, nedges)];
        if (gy != 0.0f) {
            float vel = velocity[e2(k, e, nedges)];
            float w = ovf_a0[p] + copysignf(1.0f, vel) * coeff_f * ovf_a3[p];
            if (is_mono) w *= vel;
            acc += w * gy;
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_stage[q3(tr, k, cell, nlev, ncells)] += acc;
}

// --- 21.2 coe / coe_topo / coe_damp overflow tails ---
extern "C" __global__ void uf_acoustic_ru_coe_ovf_ad(
    int nlev, int nedges, int ncells, int ovf_n,
    float dts, float grav, float rgas, float cp_v,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other, const float* __restrict__ ovf_sidc,
    const float* __restrict__ zz, const float* __restrict__ exner,
    const float* __restrict__ cqu, const float* __restrict__ zxu, const float* __restrict__ rtheta_pp,
    const float* __restrict__ gy_rup, const float* __restrict__ gy_ruavg,
    float* __restrict__ g_exner, float* __restrict__ g_rho_pp, float* __restrict__ g_rtheta_pp)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int ic = c2(k, cell, ncells);
    float zz_s = zz[ic], ex_s = exner[ic], rt_s = rtheta_pp[ic];
    float half_cs2 = 0.5f * cp_v * (rgas / (cp_v - rgas));
    float half_grav = 0.5f * grav;
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float gex = 0.0f, grpp = 0.0f, grtpp = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        int eidx = e2(k, e, nedges);
        float gy_eff = (gy_rup ? gy_rup[eidx] : 0.0f) + (gy_ruavg ? gy_ruavg[eidx] : 0.0f);
        if (gy_eff == 0.0f) continue;
        float gpgrad = -dts * gy_eff;
        int io = c2(k, ovf_other[p], ncells);
        float sgn_idc = ovf_sidc[p];
        float inv_zz = 1.0f / (0.5f * (zz_s + zz[io]));
        float normal = (rt_s - rtheta_pp[io]) * sgn_idc;
        float g_coef_invzz = gpgrad * half_cs2 * cqu[eidx] * inv_zz;
        gex   += g_coef_invzz * normal;
        grpp  += gpgrad * half_grav * zxu[eidx];
        grtpp += g_coef_invzz * (ex_s + exner[io]) * sgn_idc;
    }
    gex   = uf_block_sum_128(gex);
    grpp  = uf_block_sum_128(grpp);
    grtpp = uf_block_sum_128(grtpp);
    if (threadIdx.x == 0) {
        g_exner[ic]     += gex;
        g_rho_pp[ic]    += grpp;
        g_rtheta_pp[ic] += grtpp;
    }
}

extern "C" __global__ void uf_divergence_damping_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float coeff_f,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other, const float* __restrict__ ovf_dsgn,
    const float* __restrict__ theta_m, const float* __restrict__ rtheta_pp, const float* __restrict__ rtheta_pp_old,
    const float* __restrict__ gy_rup,
    float* __restrict__ g_theta_m, float* __restrict__ g_rtpp, float* __restrict__ g_rtpp_old)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int ic = c2(k, cell, ncells);
    float th_s = theta_m[ic];
    float d_s  = rtheta_pp[ic] - rtheta_pp_old[ic];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float gth = 0.0f, grt = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        float dsgn = ovf_dsgn[p];
        if (dsgn == 0.0f) continue;
        float gy = gy_rup[e2(k, ovf_edge[p], nedges)];
        if (gy == 0.0f) continue;
        int io = c2(k, ovf_other[p], ncells);
        float d_o = rtheta_pp[io] - rtheta_pp_old[io];
        float inv_den = 1.0f / (th_s + theta_m[io]);
        float gy_inv = gy * inv_den;
        float cm_sgn = coeff_f * dsgn;
        grt += gy_inv * cm_sgn;
        gth -= gy_inv * cm_sgn * (d_s - d_o) * inv_den;
    }
    gth = uf_block_sum_128(gth);
    grt = uf_block_sum_128(grt);
    if (threadIdx.x == 0) {
        g_theta_m[ic]  += gth;
        g_rtpp[ic]     += grt;
        g_rtpp_old[ic] -= grt;
    }
}

extern "C" __global__ void uf_vector_mom_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_sidc,
    const float* __restrict__ u, const float* __restrict__ rho_edge, const float* __restrict__ gy_res,
    float* __restrict__ g_kinetic, float* __restrict__ g_mass_div)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float gke = 0.0f, gmd = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int eidx = e2(k, ovf_edge[p], nedges);
        float gy = gy_res[eidx];
        if (gy != 0.0f) {
            gke += gy * rho_edge[eidx] * (-ovf_sidc[p]);
            gmd -= 0.5f * gy * u[eidx];
        }
    }
    gke = uf_block_sum_128(gke);
    gmd = uf_block_sum_128(gmd);
    if (threadIdx.x == 0) {
        int ic = c2(k, cell, ncells);
        g_kinetic[ic]  += gke;
        g_mass_div[ic] += gmd;
    }
}

extern "C" __global__ void uf_theta_ef_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr, const int* __restrict__ ovf_edge,
    const float* __restrict__ dv_edge, const float* __restrict__ ru, const float* __restrict__ ru_saved,
    const float* __restrict__ gy_flux, float* __restrict__ g_theta_saved)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        int eidx = e2(k, e, nedges);
        float gy = gy_flux[eidx];
        if (gy != 0.0f) acc += gy * (0.5f * dv_edge[e]) * (ru_saved[eidx] - ru[eidx]);
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_theta_saved[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_pv_apvm_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float scale,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_sidc,
    const float* __restrict__ u, const float* __restrict__ gy_pve, const float* __restrict__ gy_gn,
    float* __restrict__ g_pv_c)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int eidx = e2(k, ovf_edge[p], nedges);
        float gp = gy_pve ? gy_pve[eidx] : 0.0f;
        float g_gn = (gy_gn ? gy_gn[eidx] : 0.0f) - gp * scale * u[eidx];
        acc += g_gn * ovf_sidc[p];
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_pv_c[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_vert_u_flux_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other,
    const float* __restrict__ u, const float* __restrict__ rw,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    const float* __restrict__ gy_flux, float* __restrict__ g_rw)
{
    int nk = nlev - 1;
    int bid = blockIdx.x;
    if (bid >= ovf_n * nk) return;
    int oi = bid / nk, k = 1 + (bid % nk);
    int cell = ovf_ids[oi];
    float rw_s = rw[c2(k, cell, ncells)];
    const float inv12 = 1.0f / 12.0f;
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int e = ovf_edge[p];
        int eidx = e2(k, e, nedges);
        float gy = gy_flux[eidx];
        if (gy == 0.0f) continue;
        float df_dv;
        if (k == 1 || k == nlev - 1) {
            df_dv = fzm[k] * u[eidx] + fzp[k] * u[e2(k - 1, e, nedges)];
        } else {
            float v = 0.5f * (rw_s + rw[c2(k, ovf_other[p], ncells)]);
            float sg = (v > 0.0f) ? 1.0f : ((v < 0.0f) ? -1.0f : 0.0f);
            float qm2 = u[e2(k - 2, e, nedges)];
            float qm1 = u[e2(k - 1, e, nedges)];
            float qi  = u[eidx];
            float qp1 = u[e2(k + 1, e, nedges)];
            df_dv = ((7.0f * (qi + qm1) - (qp1 + qm2)) + sg * ((qp1 - qm2) - 3.0f * (qi - qm1))) * inv12;
        }
        acc += 0.5f * gy * df_dv;
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_rw[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_recover_evel_coe_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other,
    const float* __restrict__ rho, const float* __restrict__ ru, const float* __restrict__ gy_u,
    float* __restrict__ g_rho)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    float rho_s = rho[c2(k, cell, ncells)];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int eidx = e2(k, ovf_edge[p], nedges);
        float gy = gy_u[eidx];
        if (gy != 0.0f) {
            float den = rho_s + rho[c2(k, ovf_other[p], ncells)];
            acc -= (gy * (2.0f * ru[eidx])) / (den * den);
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_rho[c2(k, cell, ncells)] += acc;
}

// --- 21.3 voe overflow tail ---
extern "C" __global__ void uf_pv_apvm_voe_ovf_ad(
    int nlev, int nedges, int nverts, int ovf_n, float scale,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const float* __restrict__ ovf_sidv,
    const float* __restrict__ v, const float* __restrict__ gy_pve, const float* __restrict__ gy_gt,
    float* __restrict__ g_pv_v)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int vert = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int eidx = e2(k, ovf_edge[p], nedges);
        float gp = gy_pve ? gy_pve[eidx] : 0.0f;
        float g_gt = (gy_gt ? gy_gt[eidx] : 0.0f) - gp * scale * v[eidx];
        acc += g_gt * ovf_sidv[p];
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_pv_v[v2(k, vert, nverts)] += acc;
}

// --- 21.4 eoe_in overflow tail ---
extern "C" __global__ void uf_vector_mom_eoe_ovf_ad(
    int nlev, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_src_e, const float* __restrict__ ovf_hwt,
    const float* __restrict__ u, const float* __restrict__ rho_edge,
    const float* __restrict__ pv_edge, const float* __restrict__ gy_res,
    float* __restrict__ g_u, float* __restrict__ g_pv_edge)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int idx = e2(k, edge, nedges);
    float u_s = u[idx], pv_s = pv_edge[idx];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float gu = 0.0f, gpv = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int sidx = e2(k, ovf_src_e[p], nedges);
        float gys = gy_res[sidx];
        if (gys != 0.0f) {
            float gq = gys * rho_edge[sidx] * ovf_hwt[p];
            gu  += gq * (pv_edge[sidx] + pv_s);
            gpv += gq * u_s;
        }
    }
    gu  = uf_block_sum_128(gu);
    gpv = uf_block_sum_128(gpv);
    if (threadIdx.x == 0) {
        g_u[idx]       += gu;
        g_pv_edge[idx] += gpv;
    }
}

// --- 21.5 rs_ts overflow tails ---
extern "C" __global__ void uf_acoustic_rs_ts_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float dts,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other,
    const float* __restrict__ ovf_wself, const float* __restrict__ ovf_wother,
    const float* __restrict__ ru_p, const float* __restrict__ gy_ts,
    float* __restrict__ g_theta_m)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    float gt_s = gy_ts ? gy_ts[c2(k, cell, ncells)] : 0.0f;
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int other = ovf_other[p];
        float gto = (other >= 0 && gy_ts) ? gy_ts[c2(k, other, ncells)] : 0.0f;
        acc += (-dts) * ru_p[e2(k, ovf_edge[p], nedges)] * (ovf_wself[p] * gt_s + ovf_wother[p] * gto);
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_theta_m[c2(k, cell, ncells)] += acc;
}

extern "C" __global__ void uf_theta_fc_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_edge, const int* __restrict__ ovf_other,
    const float* __restrict__ ovf_wself, const float* __restrict__ ovf_wother,
    const float* __restrict__ ru, const float* __restrict__ ru_saved,
    const float* __restrict__ gy_res, float* __restrict__ g_theta_saved)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int cell = ovf_ids[oi];
    float gy_s = gy_res[c2(k, cell, ncells)];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int other = ovf_other[p];
        float gyo = (other >= 0) ? gy_res[c2(k, other, ncells)] : 0.0f;
        int eidx = e2(k, ovf_edge[p], nedges);
        acc += (ovf_wself[p] * gy_s + ovf_wother[p] * gyo) * (ru_saved[eidx] - ru[eidx]);
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_theta_saved[c2(k, cell, ncells)] += acc;
}

// --- 21.6 eoc_2cell overflow tails ---
extern "C" __global__ void uf_acoustic_rs_ts_eoc_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n, float dts,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const float* __restrict__ ovf_w,
    const int* __restrict__ cells_on_edge, const float* __restrict__ theta_m,
    const float* __restrict__ gy_rs, const float* __restrict__ gy_ts,
    float* __restrict__ g_ru_p)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int th_c0 = cells_on_edge[2 * edge], th_c1 = cells_on_edge[2 * edge + 1];
    float th_avg = 0.5f * (theta_m[c2(k, th_c0, ncells)] + theta_m[c2(k, th_c1, ncells)]);
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int ic = c2(k, ovf_cell[p], ncells);
        float gr = gy_rs ? gy_rs[ic] : 0.0f;
        float gt = gy_ts ? gy_ts[ic] : 0.0f;
        acc += (-dts * ovf_w[p]) * (gr + th_avg * gt);
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_ru_p[e2(k, edge, nedges)] += acc;
}

extern "C" __global__ void uf_theta_fc_eoc_ovf_ad(
    int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const float* __restrict__ ovf_w,
    const int* __restrict__ cells_on_edge, const float* __restrict__ dv_edge,
    const float* __restrict__ theta_saved, const float* __restrict__ gy_res,
    float* __restrict__ g_edge_flux, float* __restrict__ g_ru, float* __restrict__ g_ru_saved)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float ceff = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        ceff += ovf_w[p] * gy_res[c2(k, ovf_cell[p], ncells)];
    }
    ceff = uf_block_sum_128(ceff);
    if (threadIdx.x == 0) {
        int c0 = cells_on_edge[2 * edge], c1 = cells_on_edge[2 * edge + 1];
        int eidx = e2(k, edge, nedges);
        float dru = ceff * (0.5f * dv_edge[edge]) * (theta_saved[c2(k, c0, ncells)] + theta_saved[c2(k, c1, ncells)]);
        g_edge_flux[eidx] += ceff;
        g_ru[eidx]        -= dru;
        g_ru_saved[eidx]  += dru;
    }
}

extern "C" __global__ void uf_recover_tw_eoc_ovf_ad(
    int nlev, int ncells, int nedges, int max_edges, int ovf_n,
    float cf1, float cf2, float cf3,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const int* __restrict__ ovf_slot, const float* __restrict__ ovf_sg,
    const float* __restrict__ fzm, const float* __restrict__ fzp,
    const float* __restrict__ zb_cell, const float* __restrict__ zb3_cell,
    const float* __restrict__ ru, const float* __restrict__ g_inv_den, float* __restrict__ g_ru)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    if (k <= 2) {
        float cfk = (k == 0) ? cf1 : ((k == 1) ? cf2 : cf3);
        float fl0 = cf1 * ru[edge] + cf2 * ru[nedges + edge] + cf3 * ru[2 * nedges + edge];
        float sgn0 = copysignf(1.0f, fl0);
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p], s = ovf_slot[p];
            int m = c * max_edges + s;
            acc += g_inv_den[c] * ovf_sg[p] * (zb_cell[m] + sgn0 * zb3_cell[m]) * cfk;
        }
    }
    if (k >= 1) {
        float flk = fzm[k] * ru[e2(k, edge, nedges)] + fzp[k] * ru[e2(k - 1, edge, nedges)];
        float sgnk = copysignf(1.0f, flk);
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p], s = ovf_slot[p];
            int ic = k * ncells + c;
            int m = ic * max_edges + s;
            acc += g_inv_den[ic] * ovf_sg[p] * (zb_cell[m] + sgnk * zb3_cell[m]) * fzm[k];
        }
    }
    if (k + 1 < nlev) {
        float flp = fzm[k + 1] * ru[e2(k + 1, edge, nedges)] + fzp[k + 1] * ru[e2(k, edge, nedges)];
        float sgnp = copysignf(1.0f, flp);
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p], s = ovf_slot[p];
            int ic = (k + 1) * ncells + c;
            int m = ic * max_edges + s;
            acc += g_inv_den[ic] * ovf_sg[p] * (zb_cell[m] + sgnp * zb3_cell[m]) * fzp[k + 1];
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_ru[e2(k, edge, nedges)] += acc;
}

extern "C" __global__ void uf_transport_std_eoc_ovf_ad(
    int ntracers, int nlev, int ncells, int nedges, int ovf_n, float dt,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const float* __restrict__ ovf_w,
    const float* __restrict__ velocity, const float* __restrict__ edge_values,
    const float* __restrict__ target_density, const float* __restrict__ gy_out,
    float* __restrict__ g_velocity, float* __restrict__ g_edge_values)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int eidx = e2(k, edge, nedges);
    float vel = velocity[eidx];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float gvel = 0.0f;
    for (int tr = 0; tr < ntracers; ++tr) {
        float term = 0.0f;
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p];
            term += (dt * ovf_w[p] / target_density[c2(k, c, ncells)]) * gy_out[q3(tr, k, c, nlev, ncells)];
        }
        term = uf_block_sum_128(term);
        if (threadIdx.x == 0) {
            int qe = qe3(tr, k, edge, nlev, nedges);
            g_edge_values[qe] += term * vel;
            gvel += term * edge_values[qe];
        }
    }
    if (threadIdx.x == 0) g_velocity[eidx] += gvel;
}

extern "C" __global__ void uf_fct_horiz_eoc_ovf_ad(
    int ntracers, int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const float* __restrict__ ovf_w,
    const float* __restrict__ gy_mass, float* __restrict__ g_upw)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev * ntracers) return;
    int tr   = bid % ntracers;
    int rest = bid / ntracers;
    int k    = rest % nlev;
    int oi   = rest / nlev;
    int edge = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        acc += ovf_w[p] * gy_mass[q3(tr, k, ovf_cell[p], nlev, ncells)];
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_upw[qe3(tr, k, edge, nlev, nedges)] += acc;
}

extern "C" __global__ void uf_fct_finish_eoc_ovf_ad(
    int ntracers, int nlev, int ncells, int nedges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const float* __restrict__ ovf_w,
    const float* __restrict__ target_density, const float* __restrict__ fwd_output,
    const float* __restrict__ gy_out, float* __restrict__ g_horiz_res)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev * ntracers) return;
    int tr   = bid % ntracers;
    int rest = bid / ntracers;
    int k    = rest % nlev;
    int oi   = rest / nlev;
    int edge = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    for (int p = p0 + threadIdx.x; p < p1; p += 128) {
        int c = ovf_cell[p];
        int q = q3(tr, k, c, nlev, ncells);
        if (fwd_output[q] > 0.0f) {
            acc += (ovf_w[p] / target_density[c2(k, c, ncells)]) * gy_out[q];
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_horiz_res[qe3(tr, k, edge, nlev, nedges)] += acc;
}

extern "C" __global__ void uf_tend_w_omega_eoc_ovf_ad(
    int nlev, int ncells, int nedges, int max_edges, int ovf_n,
    const int* __restrict__ ovf_ids, const int* __restrict__ ovf_ptr,
    const int* __restrict__ ovf_cell, const int* __restrict__ ovf_slot, const float* __restrict__ ovf_sg,
    const float* __restrict__ u_tend, const float* __restrict__ fzm, const float* __restrict__ fzp,
    const float* __restrict__ zz, const float* __restrict__ zb, const float* __restrict__ zb3,
    const float* __restrict__ gy_om, float* __restrict__ g_u_tend)
{
    int bid = blockIdx.x;
    if (bid >= ovf_n * nlev) return;
    int oi = bid / nlev, k = bid % nlev;
    int edge = ovf_ids[oi];
    int p0 = ovf_ptr[oi], p1 = ovf_ptr[oi + 1];
    float acc = 0.0f;
    if (k >= 1) {
        float sgn_u = copysignf(1.0f, u_tend[e2(k, edge, nedges)]);
        float fzm_k = fzm[k], fzp_k = fzp[k];
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p], s = ovf_slot[p];
            int ic = c2(k, c, ncells);
            float zz_m = fzm_k * zz[ic] + fzp_k * zz[c2(k - 1, c, ncells)];
            int m = ic * max_edges + s;
            acc -= gy_om[ic] * zz_m * (zb[m] + sgn_u * zb3[m]) * ovf_sg[p] * fzm_k;
        }
    }
    if (k + 1 < nlev) {
        int kp = k + 1;
        float sgn_u = copysignf(1.0f, u_tend[e2(kp, edge, nedges)]);
        float fzm_p = fzm[kp], fzp_p = fzp[kp];
        for (int p = p0 + threadIdx.x; p < p1; p += 128) {
            int c = ovf_cell[p], s = ovf_slot[p];
            int ic = c2(kp, c, ncells);
            float zz_m = fzm_p * zz[ic] + fzp_p * zz[c2(k, c, ncells)];
            int m = ic * max_edges + s;
            acc -= gy_om[ic] * zz_m * (zb[m] + sgn_u * zb3[m]) * ovf_sg[p] * fzp_p;
        }
    }
    acc = uf_block_sum_128(acc);
    if (threadIdx.x == 0) g_u_tend[e2(k, edge, nedges)] += acc;
}
