// SPDX-License-Identifier: Apache-2.0
// Per-layer checkpointed fused reverse kernels for GFS v17 LW and SW radiation.
// Included right after the SHA256-pinned gpuwm/core/kernels/gfs_rrtmgp.cu with R = gad::AV.
//
// Every derivative in this file is generated from the pinned forward source:
//   - Gas optics, Planck, cloud optics, precipitation optics, and optical-property increments
//     call the pinned gfs_rrtmgp.cu device functions directly with R = gad::AV.
//   - LW sources, clear-sky optimal-angle LW solver, Tang rescaling and all-sky LW solver,
//     SW two-stream + adding solver (with gfs_sw_beam), SW albedo band split, g-point/band
//     reduction seed scatter, and deterministic fixed-order warp band reduction are emitted by
//     tools/ad/cuda-ad-gen into gfs_rad_rev_solvers_gen.cuh (zero hand-written solver reverse,
//     zero floating-point atomicAdd).
//
// Each CUDA block is a single warp (32 threads) owning a column exclusively and looping over
// g-points in ascending chunks of 32. Layer and band cotangents are reduced in fixed order
// without floating-point atomics, making every reverse pass bitwise repeatable.
#pragma once

#include "gfs_rad_rev_solvers_gen.cuh"

struct ColWorkF64 {
  const double* p_lay; const double* t_lay; const double* p_lev; const double* t_lev;
  const double* vmr_h2o; const double* vmr_o3; const double* vmr_co2; const double* col_dry;
  const double* cf; const double* lwp; const double* iwp; const double* rwp; const double* swp;
  const double* reliq; const double* reice; const double* resnow;
  const double* coszen; const double* tsfg;
  const int* cloudy_lw;
};

struct ColWorkAdj {
  double* p_lay; double* t_lay; double* t_lev;
  double* vmr_h2o; double* vmr_o3; double* vmr_co2; double* col_dry;
  double* lwp; double* iwp; double* rwp; double* swp;
  double* reliq; double* reice; double* resnow;
  double* coszen; double* tsfg;
};

struct LwSeedsF64 {
  const double* flwu; const double* flwd; const double* flwuc; const double* flwdc;
};

struct SwSeedsF64 {
  const double* fswu; const double* fswd; const double* fswuc; const double* fswdc;
  const double* sw_bdn; const double* sw_bdir; const double* sw_bdnc;
};

__device__ __forceinline__ double gad_warp_sum(double v) {
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ void gad_fill_colgas(int ngas, const int* gas_src, const GasVmr& V,
                                                R cd, R vh2o, R vco2, R vo3, R* colgas) {
  colgas[0] = cd;
  for (int j = 1; j <= ngas; ++j) {
    R v;
    switch (gas_src[j - 1]) {
      case 0: v = vh2o; break;
      case 1: v = vco2; break;
      case 2: v = vo3; break;
      case 3: v = V.n2o; break;
      case 4: v = V.ch4; break;
      default: v = V.o2; break;
    }
    colgas[j] = v * cd;
  }
}

// ============================================================================================
// Fused checkpointed reverse of gfs_rad_lw + gfs_rad_reduce (LW).
// Launch: grid = (nblocks,), block = (32,).
// ============================================================================================
extern "C" __global__ void gfs_rad_lw_rev(
    const GasTab* Tp, const CldTab* Clp, const ColWorkF64* wp, const ColWorkAdj* ap,
    int nc, int nlay, const int* gas_src, const GasVmr* Vp,
    const double* semis, double* adj_semis,
    const unsigned int* mask,
    const double* aer_tau, double* adj_aer_tau,
    const LwSeedsF64* sp, int clear_sky, int* next_col) {
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWorkF64 w = *wp; ColWorkAdj adj = *ap;
  const GasVmr V = *Vp; const LwSeedsF64 S = *sp;
  const int lane = threadIdx.x;
  const int t = gad::tid();
  const int L = nlay, ng = T.ngpt;
  const int words = (ng + 31) / 32;
  const size_t aer_stride = (size_t)L * nc;
  int local_maxcnt = 0;

  double taucl_v[MAXLAY], lsrc_v[MAXLAY], lev_v[MAXLAY + 1], pf_v[MAXLAY];
  double tl_v[MAXLAY], tr_v[MAXLAY], Cn_v[MAXLAY], An_v[MAXLAY];
  double s_up[MAXLAY + 1], s_dn[MAXLAY + 1];

  double a_taucl[MAXLAY], a_lsrc[MAXLAY], a_lev[MAXLAY + 1], a_pf[MAXLAY];
  double a_tl[MAXLAY], a_tr[MAXLAY], a_Cn[MAXLAY], a_An[MAXLAY];

  R colgas[16];

  for (;;) {
    int i = (lane == 0) ? atomicAdd(next_col, 1) : 0;
    i = __shfl_sync(0xffffffffu, i, 0);
    if (i >= nc) break;
    const bool cloudy = w.cloudy_lw[i] != 0;
    const unsigned int* m = mask + (size_t)i * L * words;
    const double semis_raw = semis[i];
    const bool emis_active = (semis_raw > 1.0e-6 && semis_raw <= 1.0);
    const double emis_v = emis_active ? semis_raw : 1.0;

    bool has_clr_seed = false;
    if (clear_sky) {
      for (int k = 0; k <= L; ++k) {
        if (S.flwuc[(size_t)k * nc + i] != 0.0 || S.flwdc[(size_t)k * nc + i] != 0.0) {
          has_clr_seed = true;
          break;
        }
      }
    }

    for (int gbase = 0; gbase < ng; gbase += 32) {
      const int g1 = gbase + lane + 1;
      const bool active = (g1 <= ng);
      const int band = active ? T.gpt_band[g1 - 1] : 0;

      double sfc_src_v = 0.0;
      double a_sfc_src = 0.0, a_emis = 0.0;
      double g_tsfg = 0.0, g_t_lev_L = 0.0;

      if (active) {
        // ---- Phase 1: Passive forward gas optics + Planck (0 tape nodes) ----
        R pf_prev = 0, pf0 = 0;
        for (int k = 0; k < L; ++k) {
          const size_t ki = (size_t)k * nc + i;
          const R p(w.p_lay[ki], -1), tk(w.t_lay[ki], -1);
          gad_fill_colgas(T.ngas, gas_src, V, R(w.col_dry[ki], -1), R(w.vmr_h2o[ki], -1),
                          R(w.vmr_co2[ki], -1), R(w.vmr_o3[ki], -1), colgas);
          int jt, jp, itr; R ft, fp;
          layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
          Interp Im;
          const R tg = gas_tau(T, g1, p, tk, colgas, jt, ft, jp, fp, itr, Im);
          const R pf = interp3d(T.pfrac, T, g1, (R)1, (R)1, Im, fp, jt, jp + itr);
          const R lsrc_k = pf * planck_band(T, band, tk);
          R lev_k;
          if (k == 0) { lev_k = pf * planck_band(T, band, R(w.t_lev[i], -1)); pf0 = pf; }
          else lev_k = sqrt(pf_prev * pf) * planck_band(T, band, R(w.t_lev[ki], -1));
          pf_prev = pf;
          const double at = aer_tau ? aer_tau[((size_t)band * L + k) * nc + i] : 0.0;
          pf_v[k] = pf.v;
          lsrc_v[k] = lsrc_k.v;
          lev_v[k] = lev_k.v;
          taucl_v[k] = tg.v + at;
          a_taucl[k] = 0.0; a_lsrc[k] = 0.0; a_lev[k] = 0.0; a_pf[k] = 0.0;
        }
        lev_v[L] = (pf_prev * planck_band(T, band, R(w.t_lev[(size_t)L * nc + i], -1))).v;
        a_lev[L] = 0.0;
        sfc_src_v = (pf0 * planck_band(T, band, R(w.tsfg[i], -1))).v;

        // ---- Phase 2: Generated compiled reverse of clear-sky optimal-angle LW solver ----
        if (has_clr_seed) {
          for (int k = 0; k <= L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            s_up[k] = gad_gen_reduce_rev_seed(k, band, -1, S.flwuc[ki], nullptr, nc, i);
            s_dn[k] = gad_gen_reduce_rev_seed(k, band, -1, S.flwdc[ki], nullptr, nc, i);
          }
          gad_gen_lw_clear_solver_rev(
              L, T.opt_angle_fit[band * 2 + 0].v, T.opt_angle_fit[band * 2 + 1].v,
              taucl_v, lsrc_v, lev_v, emis_v, sfc_src_v,
              s_up, s_dn, a_taucl, a_lsrc, a_lev, a_emis, a_sfc_src);
        }

        // ---- Phase 3: Generated compiled reverse of all-sky Tang LW solver ----
        {
          const double D_all_d = 1.0 / 0.6096748751;
          for (int k = 0; k < L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            R tc(0.0, -1), sc(0.0, -1), gc(0.0, -1);
            if (cloudy && (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31)))) {
              R ct, cs, cg;
              cloud_band(Cl, band, R(w.lwp[ki], -1), R(w.reliq[ki], -1), R(w.iwp[ki], -1), R(w.reice[ki], -1),
                         ct, cs, cg);
              R ptau(0.0, -1);
              if (w.cf[ki] > 1.0e-6) {
                const R tau_rain = (R)0.33e-3 * R(w.rwp[ki], -1);
                const R swp(w.swp[ki], -1), rs(w.resnow[ki], -1);
                R tau_snow(0.0, -1);
                if (swp > (R)0 && rs > (R)10) tau_snow = (R)1.5 * (R)1.05756 * swp / rs;
                ptau = tau_rain + tau_snow;
              }
              inc2(ct, cs, cg, ptau, (R)0, (R)0);
              tc = ct; sc = cs; gc = cg;
            }
            gad_gen_lw_tang_scale_fwd(k, D_all_d, tc.v, sc.v, gc.v, taucl_v, Cn_v, tl_v, tr_v, An_v);
            a_Cn[k] = 0.0; a_tl[k] = 0.0; a_tr[k] = 0.0; a_An[k] = 0.0;
          }
          for (int k = 0; k <= L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            s_up[k] = gad_gen_reduce_rev_seed(k, band, -1, S.flwu[ki], nullptr, nc, i);
            s_dn[k] = gad_gen_reduce_rev_seed(k, band, -1, S.flwd[ki], nullptr, nc, i);
          }
          gad_gen_lw_tang_solver_rev(
              L, lsrc_v, lev_v, Cn_v, tl_v, tr_v, An_v, emis_v, sfc_src_v,
              s_up, s_dn, a_lsrc, a_lev, a_Cn, a_tl, a_tr, a_An, a_emis, a_sfc_src);
        }
      }

      // ---- Phase 4: Per-layer all-sky Tang rescaling (generated) + cloud optics (taped forward) ----
      {
        const double D_all_d = 1.0 / 0.6096748751;
        for (int k = 0; k < L; ++k) {
          double loc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          if (active && (a_Cn[k] != 0.0 || a_tl[k] != 0.0 || a_tr[k] != 0.0 || a_An[k] != 0.0)) {
            const bool has_cld = cloudy && (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31)));
            double a_tc = 0.0, a_sc = 0.0, a_gc = 0.0;
            if (!has_cld) {
              gad_gen_lw_tang_scale_rev(k, D_all_d, 0.0, 0.0, 0.0, taucl_v,
                                        Cn_v, tl_v, tr_v, An_v, a_Cn, a_tl, a_tr, a_An,
                                        a_tc, a_sc, a_gc, a_taucl);
            } else {
              const size_t ki = (size_t)k * nc + i;
              gad_ctx.cnt[t] = 0;
              R ct, cs, cg;
              cloud_band(Cl, band, gad::leaf(w.lwp[ki], 1), gad::leaf(w.reliq[ki], 2),
                         gad::leaf(w.iwp[ki], 3), gad::leaf(w.reice[ki], 4), ct, cs, cg);
              R ptau(0.0, -1);
              if (w.cf[ki] > 1.0e-6) {
                const R tau_rain = (R)0.33e-3 * gad::leaf(w.rwp[ki], 5);
                const R swp = gad::leaf(w.swp[ki], 6), rs = gad::leaf(w.resnow[ki], 7);
                R tau_snow(0.0, -1);
                if (swp > (R)0 && rs > (R)10) tau_snow = (R)1.5 * (R)1.05756 * swp / rs;
                ptau = tau_rain + tau_snow;
              }
              inc2(ct, cs, cg, ptau, (R)0, (R)0);
              gad_gen_lw_tang_scale_rev(k, D_all_d, ct.v, cs.v, cg.v, taucl_v,
                                        Cn_v, tl_v, tr_v, An_v, a_Cn, a_tl, a_tr, a_An,
                                        a_tc, a_sc, a_gc, a_taucl);
              gad::seed_local(t, ct, a_tc, loc);
              gad::seed_local(t, cs, a_sc, loc);
              gad::seed_local(t, cg, a_gc, loc);
              gad::sweep_local(t, loc, local_maxcnt);
            }
          }
          if (cloudy) {
            const size_t ki = (size_t)k * nc + i;
            double s1 = gad_warp_sum(loc[1]), s2 = gad_warp_sum(loc[2]);
            double s3 = gad_warp_sum(loc[3]), s4 = gad_warp_sum(loc[4]);
            double s5 = gad_warp_sum(loc[5]), s6 = gad_warp_sum(loc[6]);
            double s7 = gad_warp_sum(loc[7]);
            if (lane == 0) {
              if (s1 != 0.0) adj.lwp[ki] += s1;
              if (s2 != 0.0) adj.reliq[ki] += s2;
              if (s3 != 0.0) adj.iwp[ki] += s3;
              if (s4 != 0.0) adj.reice[ki] += s4;
              if (s5 != 0.0) adj.rwp[ki] += s5;
              if (s6 != 0.0) adj.swp[ki] += s6;
              if (s7 != 0.0) adj.resnow[ki] += s7;
            }
          }
        }
      }

      // ---- Phase 5: Reverse sfc_src, lev[L], and per-layer gas optics + Planck ----
      if (active) {
        if (a_sfc_src != 0.0) {
          double loc[2] = {0, 0};
          gad_ctx.cnt[t] = 0;
          const R out = gad::leaf(pf_v[0], 0) * planck_band(T, band, gad::leaf(w.tsfg[i], 1));
          gad::seed_local(t, out, a_sfc_src, loc);
          gad::sweep_local(t, loc, local_maxcnt);
          a_pf[0] += loc[0];
          g_tsfg = loc[1];
        }
        if (a_lev[L] != 0.0) {
          double loc[2] = {0, 0};
          gad_ctx.cnt[t] = 0;
          const R out = gad::leaf(pf_v[L - 1], 0) * planck_band(T, band, gad::leaf(w.t_lev[(size_t)L * nc + i], 1));
          gad::seed_local(t, out, a_lev[L], loc);
          gad::sweep_local(t, loc, local_maxcnt);
          a_pf[L - 1] += loc[0];
          g_t_lev_L = loc[1];
        }
      }
      for (int k = L - 1; k >= 0; --k) {
        double loc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        const size_t ki = (size_t)k * nc + i;
        if (active && (a_taucl[k] != 0.0 || a_lsrc[k] != 0.0 || a_lev[k] != 0.0 || a_pf[k] != 0.0)) {
          gad_ctx.cnt[t] = 0;
          const R p = gad::leaf(w.p_lay[ki], 0);
          const R tk = gad::leaf(w.t_lay[ki], 1);
          const R tlev = gad::leaf(w.t_lev[ki], 2);
          gad_fill_colgas(T.ngas, gas_src, V, gad::leaf(w.col_dry[ki], 6), gad::leaf(w.vmr_h2o[ki], 3),
                          gad::leaf(w.vmr_co2[ki], 5), gad::leaf(w.vmr_o3[ki], 4), colgas);
          int jt, jp, itr; R ft, fp;
          layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
          Interp Im;
          const R tg = gas_tau(T, g1, p, tk, colgas, jt, ft, jp, fp, itr, Im);
          const R pf = interp3d(T.pfrac, T, g1, (R)1, (R)1, Im, fp, jt, jp + itr);
          const R lsrc_k = pf * planck_band(T, band, tk);
          R lev_k;
          if (k == 0) lev_k = pf * planck_band(T, band, tlev);
          else lev_k = sqrt(gad::leaf(pf_v[k - 1], 8) * pf) * planck_band(T, band, tlev);
          const double at = aer_tau ? aer_tau[((size_t)band * L + k) * nc + i] : 0.0;
          const R taucl_k = tg + ((aer_tau && adj_aer_tau) ? gad::leaf(at, 7) : R(at, -1));
          gad::seed_local(t, taucl_k, a_taucl[k], loc);
          gad::seed_local(t, lsrc_k, a_lsrc[k], loc);
          gad::seed_local(t, lev_k, a_lev[k], loc);
          gad::seed_local(t, pf, a_pf[k], loc);
          gad::sweep_local(t, loc, local_maxcnt);
          if (k > 0) a_pf[k - 1] += loc[8];
        }
        // Deterministic fixed-order aerosol band reduction (zero floating-point atomicAdd)
        gad_gen_warp_band_add(lane, active, band, loc[7], adj_aer_tau, aer_stride, ki);

        double s0 = gad_warp_sum(loc[0]), s1 = gad_warp_sum(loc[1]), s2 = gad_warp_sum(loc[2]);
        double s3 = gad_warp_sum(loc[3]), s4 = gad_warp_sum(loc[4]), s5 = gad_warp_sum(loc[5]);
        double s6 = gad_warp_sum(loc[6]);
        if (lane == 0) {
          if (s0 != 0.0) adj.p_lay[ki] += s0;
          if (s1 != 0.0) adj.t_lay[ki] += s1;
          if (s2 != 0.0) adj.t_lev[ki] += s2;
          if (s3 != 0.0) adj.vmr_h2o[ki] += s3;
          if (s4 != 0.0) adj.vmr_o3[ki] += s4;
          if (s5 != 0.0) adj.vmr_co2[ki] += s5;
          if (s6 != 0.0) adj.col_dry[ki] += s6;
        }
      }
      const double sum_tsfg = gad_warp_sum(g_tsfg);
      const double sum_tlevL = gad_warp_sum(g_t_lev_L);
      const double sum_emis = gad_warp_sum(emis_active ? a_emis : 0.0);
      if (lane == 0) {
        if (sum_tsfg != 0.0) adj.tsfg[i] += sum_tsfg;
        if (sum_tlevL != 0.0) adj.t_lev[(size_t)L * nc + i] += sum_tlevL;
        if (sum_emis != 0.0) adj_semis[i] += sum_emis;
      }
    }
  }
  if (local_maxcnt > 0 && gad_ctx.maxcnt) atomicMax(gad_ctx.maxcnt, local_maxcnt);
}

// ============================================================================================
// Fused checkpointed reverse of gfs_rad_sw + gfs_rad_reduce (SW).
// Launch: grid = (nblocks,), block = (32,).
// ============================================================================================
extern "C" __global__ void gfs_rad_sw_rev(
    const GasTab* Tp, const CldTab* Clp, const ColWorkF64* wp, const ColWorkAdj* ap,
    int nc, int nlay, const int* gas_src, const GasVmr* Vp,
    const unsigned int* mask,
    const double* aer_tau, const double* aer_ssa, const double* aer_g,
    double* adj_aer_tau, double* adj_aer_ssa, double* adj_aer_g,
    const double* alb4, double* adj_alb4,
    const SwPrecip* Pp, const SwSeedsF64* sp, int clear_sky, int* next_col) {
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWorkF64 w = *wp; ColWorkAdj adj = *ap;
  const GasVmr V = *Vp; const SwPrecip P = *Pp; const SwSeedsF64 S = *sp;
  const int lane = threadIdx.x;
  const int t = gad::tid();
  const int L = nlay, ng = T.ngpt;
  const int words = (ng + 31) / 32;
  const size_t aer_stride = (size_t)L * nc;
  const R tiny2 = (R)2 * (R)R_EPS;
  int local_maxcnt = 0;

  double ta_v[MAXLAY], sa_v[MAXLAY], ga_v[MAXLAY];
  double t2_v[MAXLAY], s2_v[MAXLAY], q2_v[MAXLAY];
  double a_ta[MAXLAY], a_sa[MAXLAY], a_ga[MAXLAY];
  double a_t2[MAXLAY], a_s2[MAXLAY], a_q2[MAXLAY];
  double s_up[MAXLAY + 1], s_dn[MAXLAY + 1], s_dir[MAXLAY + 1];
  R colgas[16];

  for (;;) {
    int i = (lane == 0) ? atomicAdd(next_col, 1) : 0;
    i = __shfl_sync(0xffffffffu, i, 0);
    if (i >= nc) break;
    const double mu0_v = w.coszen[i];
    if (!(mu0_v >= 0.0001)) continue;
    const bool cloudy = w.cloudy_lw[i] != 0;
    const unsigned int* m = mask + (size_t)i * L * words;
    const double nd_v = alb4[0 * (size_t)nc + i], nf_v = alb4[1 * (size_t)nc + i];
    const double vd_v = alb4[2 * (size_t)nc + i], vf_v = alb4[3 * (size_t)nc + i];

    for (int gbase = 0; gbase < ng; gbase += 32) {
      const int g1 = gbase + lane + 1;
      const bool active = (g1 <= ng);
      const int band = active ? T.gpt_band[g1 - 1] : 0;

      double a_mu0 = 0.0, a_adir = 0.0, a_adif = 0.0;
      double wn1_v = 0.0;

      if (active) {
        wn1_v = T.band_wn[band * 2 + 0].v;
        double adir_v = 0.0, adif_v = 0.0;
        gad_gen_sw_alb_fwd(wn1_v, nd_v, nf_v, vd_v, vf_v, adir_v, adif_v);
        const double toa_v = T.toa[g1 - 1].v;

        for (int k = 0; k < L; ++k) {
          const size_t ki = (size_t)k * nc + i;
          const R p(w.p_lay[ki], -1), tk(w.t_lay[ki], -1);
          gad_fill_colgas(T.ngas, gas_src, V, R(w.col_dry[ki], -1), R(w.vmr_h2o[ki], -1),
                          R(w.vmr_co2[ki], -1), R(w.vmr_o3[ki], -1), colgas);
          int jt, jp, itr; R ft, fp;
          layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
          Interp Im;
          const R tabs = gas_tau(T, g1, p, tk, colgas, jt, ft, jp, fp, itr, Im);
          const R kr = interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
          const R tray = kr * (colgas[T.idx_h2o] + colgas[0]);
          const R tt = tabs + tray;
          R s = (tt > tiny2) ? tray / tt : (R)0;
          R gg(0.0, -1), tv = tt;
          const size_t bi = ((size_t)band * L + k) * nc + i;
          const R at(aer_tau ? aer_tau[bi] : 0.0, -1);
          const R as(aer_ssa ? aer_ssa[bi] : 0.0, -1);
          const R ag(aer_g ? aer_g[bi] : 0.0, -1);
          inc2(tv, s, gg, at, as, ag);
          ta_v[k] = tv.v; sa_v[k] = s.v; ga_v[k] = gg.v;
          a_ta[k] = 0.0; a_sa[k] = 0.0; a_ga[k] = 0.0;
        }

        if (!cloudy || clear_sky) {
          bool any_s = false;
          for (int k = 0; k <= L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            double su = gad_gen_reduce_rev_seed(k, band, -1, S.fswuc[ki], nullptr, nc, i);
            double sd = gad_gen_reduce_rev_seed(k, band, 0, S.fswdc[ki], S.sw_bdnc, nc, i);
            double sr = 0.0;
            if (!cloudy) {
              su += gad_gen_reduce_rev_seed(k, band, -1, S.fswu[ki], nullptr, nc, i);
              sd += gad_gen_reduce_rev_seed(k, band, 0, S.fswd[ki], S.sw_bdn, nc, i);
              sr += gad_gen_reduce_rev_seed(k, band, 0, 0.0, S.sw_bdir, nc, i);
            }
            s_up[k] = su; s_dn[k] = sd; s_dir[k] = sr;
            if (su != 0.0 || sd != 0.0 || sr != 0.0) any_s = true;
          }
          if (any_s) {
            gad_sw_2stream_rev(t, L, ta_v, sa_v, ga_v, mu0_v, toa_v, adir_v, adif_v,
                               s_up, s_dn, s_dir, a_ta, a_sa, a_ga, a_mu0, a_adir, a_adif, local_maxcnt);
          }
        }

        if (cloudy) {
          for (int k = 0; k < L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            R tc(0.0, -1), sc(0.0, -1), gc(0.0, -1);
            if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) {
              R ct, cs, cg;
              cloud_band(Cl, band, R(w.lwp[ki], -1), R(w.reliq[ki], -1), R(w.iwp[ki], -1), R(w.reice[ki], -1),
                         ct, cs, cg);
              R pt(0.0, -1), ps(0.0, -1), pg(0.0, -1);
              if (w.cf[ki] > 1.0e-12) {
                const R rwp(w.rwp[ki], -1), swp(w.swp[ki], -1), rs(w.resnow[ki], -1);
                const R tau_rain = rwp * P.a0r;
                R tau_snow(0.0, -1);
                if (swp > (R)0 && rs > (R)10) tau_snow = swp * (R)1.09087 * (P.a0s + P.a1s / ((R)1.0315 * rs));
                const R ssa_rain = tau_rain * ((R)1 - P.b0r[band]);
                const R asy_rain = ssa_rain * P.c0r[band];
                const R ssa_snow = tau_snow * ((R)1 - (P.b0s[band] + P.b1s[band] * (R)1.0315 * rs));
                const R asy_snow = ssa_snow * P.c0s[band];
                const R tau_prec = rmax((R)1.e-12, tau_rain + tau_snow);
                const R ssa_prec = rmax((R)1.e-12, ssa_rain + ssa_snow);
                const R asy_prec = rmax((R)1.e-12, asy_rain + asy_snow);
                const R asyw = asy_prec / rmax((R)1.e-12, ssa_prec);
                const R ssaw = rmin((R)1 - (R)0.000001, ssa_prec / tau_prec);
                const R za1 = asyw * asyw;
                const R za2 = ssaw * za1;
                pt = ((R)1 - za2) * tau_prec;
                ps = (ssaw - za2) / ((R)1 - za2);
                pg = asyw / ((R)1 + asyw);
              }
              inc2(ct, cs, cg, pt, ps, pg);
              tc = ct; sc = cs; gc = cg;
            }
            R tv(ta_v[k], -1), sv(sa_v[k], -1), gv(ga_v[k], -1);
            inc2(tv, sv, gv, tc, sc, gc);
            t2_v[k] = tv.v; s2_v[k] = sv.v; q2_v[k] = gv.v;
            a_t2[k] = 0.0; a_s2[k] = 0.0; a_q2[k] = 0.0;
          }
          bool any_s = false;
          for (int k = 0; k <= L; ++k) {
            const size_t ki = (size_t)k * nc + i;
            s_up[k] = gad_gen_reduce_rev_seed(k, band, -1, S.fswu[ki], nullptr, nc, i);
            s_dn[k] = gad_gen_reduce_rev_seed(k, band, 0, S.fswd[ki], S.sw_bdn, nc, i);
            s_dir[k] = gad_gen_reduce_rev_seed(k, band, 0, 0.0, S.sw_bdir, nc, i);
            if (s_up[k] != 0.0 || s_dn[k] != 0.0 || s_dir[k] != 0.0) any_s = true;
          }
          if (any_s) {
            gad_sw_2stream_rev(t, L, t2_v, s2_v, q2_v, mu0_v, toa_v, adir_v, adif_v,
                               s_up, s_dn, s_dir, a_t2, a_s2, a_q2, a_mu0, a_adir, a_adif, local_maxcnt);
          }
        }
      }

      if (cloudy) {
        for (int k = 0; k < L; ++k) {
          double loc[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
          const size_t ki = (size_t)k * nc + i;
          if (active && (a_t2[k] != 0.0 || a_s2[k] != 0.0 || a_q2[k] != 0.0)) {
            const bool has_cld = (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) != 0;
            gad_ctx.cnt[t] = 0;
            R tc(0.0, -1), sc(0.0, -1), gc(0.0, -1);
            if (has_cld) {
              R ct, cs, cg;
              cloud_band(Cl, band, gad::leaf(w.lwp[ki], 3), gad::leaf(w.reliq[ki], 4),
                         gad::leaf(w.iwp[ki], 5), gad::leaf(w.reice[ki], 6), ct, cs, cg);
              R pt(0.0, -1), ps(0.0, -1), pg(0.0, -1);
              if (w.cf[ki] > 1.0e-12) {
                const R rwp = gad::leaf(w.rwp[ki], 7), swp = gad::leaf(w.swp[ki], 8), rs = gad::leaf(w.resnow[ki], 9);
                const R tau_rain = rwp * P.a0r;
                R tau_snow(0.0, -1);
                if (swp > (R)0 && rs > (R)10) tau_snow = swp * (R)1.09087 * (P.a0s + P.a1s / ((R)1.0315 * rs));
                const R ssa_rain = tau_rain * ((R)1 - P.b0r[band]);
                const R asy_rain = ssa_rain * P.c0r[band];
                const R ssa_snow = tau_snow * ((R)1 - (P.b0s[band] + P.b1s[band] * (R)1.0315 * rs));
                const R asy_snow = ssa_snow * P.c0s[band];
                const R tau_prec = rmax((R)1.e-12, tau_rain + tau_snow);
                const R ssa_prec = rmax((R)1.e-12, ssa_rain + ssa_snow);
                const R asy_prec = rmax((R)1.e-12, asy_rain + asy_snow);
                const R asyw = asy_prec / rmax((R)1.e-12, ssa_prec);
                const R ssaw = rmin((R)1 - (R)0.000001, ssa_prec / tau_prec);
                const R za1 = asyw * asyw;
                const R za2 = ssaw * za1;
                pt = ((R)1 - za2) * tau_prec;
                ps = (ssaw - za2) / ((R)1 - za2);
                pg = asyw / ((R)1 + asyw);
              }
              inc2(ct, cs, cg, pt, ps, pg);
              tc = ct; sc = cs; gc = cg;
            }
            R tv = gad::leaf(ta_v[k], 0), sv = gad::leaf(sa_v[k], 1), gv = gad::leaf(ga_v[k], 2);
            inc2(tv, sv, gv, tc, sc, gc);
            gad::seed_local(t, tv, a_t2[k], loc);
            gad::seed_local(t, sv, a_s2[k], loc);
            gad::seed_local(t, gv, a_q2[k], loc);
            gad::sweep_local(t, loc, local_maxcnt);
            a_ta[k] += loc[0]; a_sa[k] += loc[1]; a_ga[k] += loc[2];
          }
          double s3 = gad_warp_sum(loc[3]), s4 = gad_warp_sum(loc[4]);
          double s5 = gad_warp_sum(loc[5]), s6 = gad_warp_sum(loc[6]);
          double s7 = gad_warp_sum(loc[7]), s8 = gad_warp_sum(loc[8]), s9 = gad_warp_sum(loc[9]);
          if (lane == 0) {
            if (s3 != 0.0) adj.lwp[ki] += s3;
            if (s4 != 0.0) adj.reliq[ki] += s4;
            if (s5 != 0.0) adj.iwp[ki] += s5;
            if (s6 != 0.0) adj.reice[ki] += s6;
            if (s7 != 0.0) adj.rwp[ki] += s7;
            if (s8 != 0.0) adj.swp[ki] += s8;
            if (s9 != 0.0) adj.resnow[ki] += s9;
          }
        }
      }

      for (int k = 0; k < L; ++k) {
        double loc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        const size_t ki = (size_t)k * nc + i;
        if (active && (a_ta[k] != 0.0 || a_sa[k] != 0.0 || a_ga[k] != 0.0)) {
          gad_ctx.cnt[t] = 0;
          const R p = gad::leaf(w.p_lay[ki], 0);
          const R tk = gad::leaf(w.t_lay[ki], 1);
          gad_fill_colgas(T.ngas, gas_src, V, gad::leaf(w.col_dry[ki], 5), gad::leaf(w.vmr_h2o[ki], 2),
                          gad::leaf(w.vmr_co2[ki], 4), gad::leaf(w.vmr_o3[ki], 3), colgas);
          int jt, jp, itr; R ft, fp;
          layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
          Interp Im;
          const R tabs = gas_tau(T, g1, p, tk, colgas, jt, ft, jp, fp, itr, Im);
          const R kr = interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
          const R tray = kr * (colgas[T.idx_h2o] + colgas[0]);
          const R tt = tabs + tray;
          R s = (tt > tiny2) ? tray / tt : (R)0;
          R gg(0.0, -1), tv = tt;
          const size_t bi = ((size_t)band * L + k) * nc + i;
          const R at = (aer_tau && adj_aer_tau) ? gad::leaf(aer_tau[bi], 6) : R(aer_tau ? aer_tau[bi] : 0.0, -1);
          const R as = (aer_ssa && adj_aer_ssa) ? gad::leaf(aer_ssa[bi], 7) : R(aer_ssa ? aer_ssa[bi] : 0.0, -1);
          const R ag = (aer_g   && adj_aer_g)   ? gad::leaf(aer_g[bi],   8) : R(aer_g   ? aer_g[bi]   : 0.0, -1);
          inc2(tv, s, gg, at, as, ag);
          gad::seed_local(t, tv, a_ta[k], loc);
          gad::seed_local(t, s, a_sa[k], loc);
          gad::seed_local(t, gg, a_ga[k], loc);
          gad::sweep_local(t, loc, local_maxcnt);
        }
        // Deterministic fixed-order aerosol band reductions (zero floating-point atomicAdd)
        gad_gen_warp_band_add(lane, active, band, loc[6], adj_aer_tau, aer_stride, ki);
        gad_gen_warp_band_add(lane, active, band, loc[7], adj_aer_ssa, aer_stride, ki);
        gad_gen_warp_band_add(lane, active, band, loc[8], adj_aer_g,   aer_stride, ki);

        double s0 = gad_warp_sum(loc[0]), s1 = gad_warp_sum(loc[1]);
        double s2 = gad_warp_sum(loc[2]), s3 = gad_warp_sum(loc[3]);
        double s4 = gad_warp_sum(loc[4]), s5 = gad_warp_sum(loc[5]);
        if (lane == 0) {
          if (s0 != 0.0) adj.p_lay[ki] += s0;
          if (s1 != 0.0) adj.t_lay[ki] += s1;
          if (s2 != 0.0) adj.vmr_h2o[ki] += s2;
          if (s3 != 0.0) adj.vmr_o3[ki] += s3;
          if (s4 != 0.0) adj.vmr_co2[ki] += s4;
          if (s5 != 0.0) adj.col_dry[ki] += s5;
        }
      }

      double g_nd = 0.0, g_nf = 0.0, g_vd = 0.0, g_vf = 0.0;
      if (active) {
        gad_gen_sw_alb_rev(wn1_v, a_adir, a_adif, g_nd, g_nf, g_vd, g_vf);
      }
      const double sum_mu0 = gad_warp_sum(a_mu0);
      const double sum_nd = gad_warp_sum(g_nd), sum_nf = gad_warp_sum(g_nf);
      const double sum_vd = gad_warp_sum(g_vd), sum_vf = gad_warp_sum(g_vf);
      if (lane == 0) {
        if (sum_mu0 != 0.0) adj.coszen[i] += sum_mu0;
        if (sum_nd != 0.0) adj_alb4[0 * (size_t)nc + i] += sum_nd;
        if (sum_nf != 0.0) adj_alb4[1 * (size_t)nc + i] += sum_nf;
        if (sum_vd != 0.0) adj_alb4[2 * (size_t)nc + i] += sum_vd;
        if (sum_vf != 0.0) adj_alb4[3 * (size_t)nc + i] += sum_vf;
      }
    }
  }
  if (local_maxcnt > 0 && gad_ctx.maxcnt) atomicMax(gad_ctx.maxcnt, local_maxcnt);
}
