// SPDX-License-Identifier: Apache-2.0
// ZERO-TAPE Pure-FP32 + Dekker df32 (0 .f64 PTX ops) reverse kernels for GFS v17 LW and SW radiation.
// Calls the SHA256-pinned gpuwm/core/kernels/gfs_rrtmgp.cu device functions directly compiled in:
//   * fwd_f32 (R = float)            : passive forward optics (Phase 1)
//   * d1      (R = gad_f32::DualF32) : 1-input planck_band(t_lev / tsfg)
//   * dn6     (R = gad_f32::DualN<6>): scaled 6-input gas optics + Planck + Rayleigh + inc2
//   * dn7     (R = gad_f32::DualN<7>): scaled 7-input SW cloud + precip optics
//   * dn8     (R = gad_f32::DualN<8>): scaled 8-input LW cloud + precip + Tang optics
// Launch: grid = (nc,), block = (128,) — 1 block per column, 1 thread per g-point, ZERO tape,
// 48-bit df32 block reductions across all 128/112 g-points, ZERO global atomics for column fields.
#pragma once

struct ColWorkF32 {
  const float* p_lay; const float* t_lay; const float* p_lev; const float* t_lev;
  const float* vmr_h2o; const float* vmr_o3; const float* vmr_co2; const float* col_dry;
  const float* cf; const float* lwp; const float* iwp; const float* rwp; const float* swp;
  const float* reliq; const float* reice; const float* resnow;
  const float* coszen; const float* tsfg;
  const int* cloudy_lw;
};

struct ColWorkAdjF32 {
  float* p_lay; float* t_lay; float* t_lev;
  float* vmr_h2o; float* vmr_o3; float* vmr_co2; float* col_dry;
  float* lwp; float* iwp; float* rwp; float* swp;
  float* reliq; float* reice; float* resnow;
  float* coszen; float* tsfg;
};

struct LwSeedsF32 {
  const float* flwu; const float* flwd; const float* flwuc; const float* flwdc;
};

struct SwSeedsF32 {
  const float* fswu; const float* fswd; const float* fswuc; const float* fswdc;
  const float* sw_bdn; const float* sw_bdir; const float* sw_bdnc;
};

template <typename R>
__device__ __forceinline__ void fill_colgas_t(int ngas, const int* gas_src, const GasVmr& V,
                                              R cd, R vh2o, R vco2, R vo3, R* colgas) {
  colgas[0] = cd;
  for (int j = 1; j <= ngas; ++j) {
    R v;
    switch (gas_src[j - 1]) {
      case 0: v = vh2o; break;
      case 1: v = vco2; break;
      case 2: v = vo3; break;
      case 3: v = R(V.n2o); break;
      case 4: v = R(V.ch4); break;
      default: v = R(V.o2); break;
    }
    colgas[j] = v * cd;
  }
}

// Compensated df32 evaluation of lw_sources (matches df32-compensated forward & TL, 0 .f64 ops!)
__device__ __forceinline__ void gad_lw_sources_one_f32(float t_f, float lsrc_k, float lev_k,
                                                       float lev_kp1, float& sdn_k, float& sup_k) {
  using gad_f32::df32;
  const float thr = 1.220703125e-4f;
  const df32 t(t_f), x = gad_f32::exp(-t);
  df32 fact;
  if (t_f > thr) {
    fact = (df32(1.0f) - x) / t - x;
  } else {
    const df32 c13(0.3333333432674408f, -9.934107459914723e-9f);
    fact = t * (df32(0.5f) + t * (-c13 + t * 0.125f));
  }
  const df32 omx = df32(1.0f) - x;
  const df32 f2 = fact * 2.0f;
  sup_k = (float)(omx * lev_kp1 + f2 * (df32(lsrc_k) - lev_kp1));
  sdn_k = (float)(omx * lev_k + f2 * (df32(lsrc_k) - lev_k));
}

__device__ __forceinline__ void gad_lw_sources_one_rev_f32(float t_f, float lsrc_k, float lev_k,
                                                           float lev_kp1, float a_sdn, float a_sup,
                                                           float& a_t, float& a_lsrc,
                                                           float& a_lev0, float& a_lev1) {
  if (a_sdn == 0.0f && a_sup == 0.0f) return;
  using gad_f32::df32;
  const float thr = 1.220703125e-4f;
  const df32 t(t_f), x = gad_f32::exp(-t);
  df32 fact, df_dt, df_dx;
  if (t_f > thr) {
    const df32 inv_t = df32(1.0f) / t;
    const df32 omx = df32(1.0f) - x;
    fact = omx * inv_t - x;
    df_dt = -(omx * inv_t * inv_t);
    df_dx = -inv_t - 1.0f;
  } else {
    const df32 c13(0.3333333432674408f, -9.934107459914723e-9f);
    const df32 c23(0.6666666865348816f, -1.9868214919829447e-8f);
    fact = t * (df32(0.5f) + t * (-c13 + t * 0.125f));
    df_dt = df32(0.5f) + t * (-c23 + t * 0.375f);
    df_dx = df32(0.0f);
  }
  const df32 a_fact = df32(2.0f) * (df32(a_sup) * (df32(lsrc_k) - lev_kp1) + df32(a_sdn) * (df32(lsrc_k) - lev_k));
  const df32 c_lev = df32(1.0f) - x - fact * 2.0f;
  a_lsrc += (float)(fact * 2.0f * (df32(a_sup) + a_sdn));
  a_lev1 += (float)(df32(a_sup) * c_lev);
  a_lev0 += (float)(df32(a_sdn) * c_lev);
  const df32 a_x_src = -df32(a_sup) * lev_kp1 - df32(a_sdn) * lev_k + a_fact * df_dx;
  a_t += (float)(a_fact * df_dt - a_x_src * x);
}

// ============================================================================================
// ZERO-TAPE Fused Reverse of gfs_rad_lw + gfs_rad_reduce (LW)
// Launch: grid = (nc,), block = (128,) — 1 block per column, 1 thread per g-point!
// ============================================================================================
extern "C" __global__ void gfs_rad_lw_rev_f32(
    const GasTab* Tp, const CldTab* Clp, const ColWorkF32* wp, const ColWorkAdjF32* ap,
    int nc, int nlay, const int* gas_src, const GasVmr* Vp,
    const float* semis, float* adj_semis,
    const unsigned int* mask,
    const float* aer_tau, float* adj_aer_tau,
    const LwSeedsF32* sp, int clear_sky) {
  const int i = blockIdx.x;
  if (i >= nc) return;
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWorkF32 w = *wp; ColWorkAdjF32 adj = *ap;
  const GasVmr V = *Vp; const LwSeedsF32 S = *sp;
  const int g1 = threadIdx.x + 1;
  const int L = nlay, ng = T.ngpt;
  const bool active = (g1 <= ng);
  const int band = active ? T.gpt_band[g1 - 1] : 0;
  const int words = (ng + 31) / 32;
  const float pi_f = 3.141592653589793f;
  const bool cloudy = w.cloudy_lw[i] != 0;
  const unsigned int* m = mask + (size_t)i * L * words;
  const float semis_raw = semis[i];
  const bool emis_active = (semis_raw > 1.0e-6f && semis_raw <= 1.0f);
  const float emis_v = emis_active ? semis_raw : 1.0f;
  const float salb_v = 1.0f - emis_v;

  __shared__ float sh_hi[4], sh_lo[4];

  float taucl_v[MAXLAY], lsrc_v[MAXLAY], lev_v[MAXLAY + 1], pf_v[MAXLAY];
  float tl_v[MAXLAY], tr_v[MAXLAY], sdn_v[MAXLAY], sup_v[MAXLAY];
  float Cn_v[MAXLAY], An_v[MAXLAY], rdn0_v[MAXLAY + 1], rup1_v[MAXLAY + 1], rdn1_v[MAXLAY + 1];

  float a_taucl[MAXLAY], a_lsrc[MAXLAY], a_lev[MAXLAY + 1], a_pf[MAXLAY];
  float a_tl[MAXLAY], a_tr[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY];
  float a_Cn[MAXLAY], a_An[MAXLAY], a_rdn0[MAXLAY + 1], a_rup1[MAXLAY + 1];

  bool has_clr_seed = false;
  if (clear_sky) {
    for (int k = 0; k <= L; ++k) {
      if (S.flwuc[(size_t)k * nc + i] != 0.0f || S.flwdc[(size_t)k * nc + i] != 0.0f) {
        has_clr_seed = true;
        break;
      }
    }
  }

  float sfc_src_v = 0.0f;
  float a_sfc_src = 0.0f, a_emis = 0.0f;
  float g_tsfg = 0.0f, g_t_lev_L = 0.0f;

  if (active) {
    // ---- Phase 1: Pure-float passive forward gas optics + Planck ----
    float colgas_f[16];
    float pf_prev = 0.0f, pf0 = 0.0f;
    for (int k = 0; k < L; ++k) {
      const size_t ki = (size_t)k * nc + i;
      const float p = w.p_lay[ki], tk = w.t_lay[ki];
      fill_colgas_t<float>(T.ngas, gas_src, V, w.col_dry[ki], w.vmr_h2o[ki],
                           w.vmr_co2[ki], w.vmr_o3[ki], colgas_f);
      int jt, jp, itr; float ft, fp;
      fwd_f32::layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
      fwd_f32::Interp Im;
      const float tg = fwd_f32::gas_tau(T, g1, p, tk, colgas_f, jt, ft, jp, fp, itr, Im);
      const float pf = fwd_f32::interp3d(T.pfrac, T, g1, 1.0f, 1.0f, Im, fp, jt, jp + itr);
      const float lsrc_k = pf * fwd_f32::planck_band(T, band, tk);
      float lev_k;
      if (k == 0) { lev_k = pf * fwd_f32::planck_band(T, band, w.t_lev[i]); pf0 = pf; }
      else lev_k = ::sqrtf(pf_prev * pf) * fwd_f32::planck_band(T, band, w.t_lev[ki]);
      pf_prev = pf;
      const float at = aer_tau ? aer_tau[((size_t)band * L + k) * nc + i] : 0.0f;
      pf_v[k] = pf;
      lsrc_v[k] = lsrc_k;
      lev_v[k] = lev_k;
      taucl_v[k] = tg + at;
      a_taucl[k] = 0.0f; a_lsrc[k] = 0.0f; a_lev[k] = 0.0f; a_pf[k] = 0.0f;
    }
    lev_v[L] = pf_prev * fwd_f32::planck_band(T, band, w.t_lev[(size_t)L * nc + i]);
    a_lev[L] = 0.0f;
    sfc_src_v = pf0 * fwd_f32::planck_band(T, band, w.tsfg[i]);

    // ---- Phase 2: Clear-sky optimal-angle solver ----
    if (has_clr_seed) {
      float tsum = 0.0f;
      for (int k = 0; k < L; ++k) tsum += taucl_v[k];
      const float fit0 = T.opt_angle_fit[band * 2 + 0];
      const float fit1 = T.opt_angle_fit[band * 2 + 1];
      const float emtsum = ::expf(-tsum);
      const float D_v = fit0 * emtsum + fit1;
      for (int k = 0; k < L; ++k) {
        const float tlk = taucl_v[k] * D_v;
        const float trk = ::expf(-tlk);
        tl_v[k] = tlk; tr_v[k] = trk;
        gad_lw_sources_one_f32(tlk, lsrc_v[k], lev_v[k], lev_v[k + 1], sdn_v[k], sup_v[k]);
      }
      rdn0_v[L] = 0.0f;
      for (int k = L - 1; k >= 0; --k) rdn0_v[k] = tr_v[k] * rdn0_v[k + 1] + sdn_v[k];
      rup1_v[0] = rdn0_v[0] * salb_v + emis_v * sfc_src_v;
      for (int k = 1; k <= L; ++k) rup1_v[k] = tr_v[k - 1] * rup1_v[k - 1] + sup_v[k - 1];

      for (int k = 0; k < L; ++k) { a_tl[k] = 0.0f; a_tr[k] = 0.0f; a_sdn[k] = 0.0f; a_sup[k] = 0.0f; }
      float ar = 0.0f;
      for (int k = L; k >= 1; --k) {
        ar += pi_f * S.flwuc[(size_t)k * nc + i];
        if (ar != 0.0f) {
          a_tr[k - 1] += ar * rup1_v[k - 1];
          a_sup[k - 1] += ar;
          ar *= tr_v[k - 1];
        }
      }
      ar += pi_f * S.flwuc[i];
      float ad = 0.0f;
      if (ar != 0.0f) {
        ad = ar * salb_v;
        a_emis += ar * (sfc_src_v - rdn0_v[0]);
        a_sfc_src += ar * emis_v;
      }
      for (int k = 0; k < L; ++k) {
        ad += pi_f * S.flwdc[(size_t)k * nc + i];
        if (ad != 0.0f) {
          a_tr[k] += ad * rdn0_v[k + 1];
          a_sdn[k] += ad;
          ad *= tr_v[k];
        }
      }
      float a_D = 0.0f;
      for (int k = 0; k < L; ++k) {
        gad_lw_sources_one_rev_f32(tl_v[k], lsrc_v[k], lev_v[k], lev_v[k + 1],
                                   a_sdn[k], a_sup[k], a_tl[k], a_lsrc[k], a_lev[k], a_lev[k + 1]);
        const float atl = a_tl[k] - a_tr[k] * tr_v[k];
        a_taucl[k] += atl * D_v;
        a_D += atl * taucl_v[k];
      }
      const float a_tsum = -a_D * fit0 * emtsum;
      if (a_tsum != 0.0f) {
        for (int k = 0; k < L; ++k) a_taucl[k] += a_tsum;
      }
    }

    // ---- Phase 3: All-sky Tang solver ----
    {
      const float D_all = 1.0f / 0.6096748751f;
      for (int k = 0; k < L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        float tc = 0.0f, sc = 0.0f, gc = 0.0f;
        if (cloudy && (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31)))) {
          float ct, cs, cg;
          fwd_f32::cloud_band(Cl, band, w.lwp[ki], w.reliq[ki], w.iwp[ki], w.reice[ki], ct, cs, cg);
          float ptau = 0.0f;
          if (w.cf[ki] > 1.0e-6f) {
            const float tau_rain = 0.33e-3f * w.rwp[ki];
            const float swp = w.swp[ki], rs = w.resnow[ki];
            const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (1.5f * 1.05756f * swp / rs) : 0.0f;
            ptau = tau_rain + tau_snow;
          }
          fwd_f32::inc2(ct, cs, cg, ptau, 0.0f, 0.0f);
          tc = ct; sc = cs; gc = cg;
        }
        const float t12 = tc + taucl_v[k];
        const float ssal = tc * sc / fwd_f32::rmax(OP_EPS, t12);
        const float wb = ssal * (1.0f - gc) * 0.5f;
        const float scaleTau = (1.0f - ssal + wb);
        const float cnk = 0.4f * wb / scaleTau;
        const float tlk = t12 * D_all * scaleTau;
        const float trk = ::expf(-tlk);
        const float ank = (1.0f - trk * trk);
        Cn_v[k] = cnk; tl_v[k] = tlk; tr_v[k] = trk; An_v[k] = ank;
        gad_lw_sources_one_f32(tlk, lsrc_v[k], lev_v[k], lev_v[k + 1], sdn_v[k], sup_v[k]);
      }
      rdn0_v[L] = 0.0f;
      for (int k = L - 1; k >= 0; --k) rdn0_v[k] = tr_v[k] * rdn0_v[k + 1] + sdn_v[k];
      rup1_v[0] = rdn0_v[0] * salb_v + emis_v * sfc_src_v;
      for (int k = 0; k < L; ++k) {
        const float tang = Cn_v[k] * (An_v[k] * rdn0_v[k + 1] - tr_v[k] * sdn_v[k] - sup_v[k]);
        rup1_v[k + 1] = tr_v[k] * rup1_v[k] + sup_v[k] + tang;
      }
      rdn1_v[L] = rdn0_v[L];
      for (int k = L - 1; k >= 0; --k) {
        const float tang = Cn_v[k] * (An_v[k] * rup1_v[k] - tr_v[k] * sup_v[k] - sdn_v[k]);
        rdn1_v[k] = tr_v[k] * rdn1_v[k + 1] + sdn_v[k] + tang;
      }

      for (int k = 0; k <= L; ++k) {
        a_rup1[k] = pi_f * S.flwu[(size_t)k * nc + i];
        a_rdn0[k] = 0.0f;
      }
      for (int k = 0; k < L; ++k) {
        a_tl[k] = 0.0f; a_tr[k] = 0.0f; a_sdn[k] = 0.0f; a_sup[k] = 0.0f; a_Cn[k] = 0.0f; a_An[k] = 0.0f;
      }
      float a_rn1 = 0.0f;
      for (int k = 0; k < L; ++k) {
        a_rn1 += pi_f * S.flwd[(size_t)k * nc + i];
        if (a_rn1 != 0.0f) {
          const float cnk = Cn_v[k], trk = tr_v[k];
          a_tr[k] += a_rn1 * (rdn1_v[k + 1] - cnk * sup_v[k]);
          a_sdn[k] += a_rn1 * (1.0f - cnk);
          a_Cn[k] += a_rn1 * (An_v[k] * rup1_v[k] - trk * sup_v[k] - sdn_v[k]);
          a_An[k] += a_rn1 * cnk * rup1_v[k];
          a_rup1[k] += a_rn1 * cnk * An_v[k];
          a_sup[k] -= a_rn1 * cnk * trk;
          a_rn1 *= trk;
        }
      }
      for (int k = L - 1; k >= 0; --k) {
        const float ar = a_rup1[k + 1];
        if (ar != 0.0f) {
          const float cnk = Cn_v[k], trk = tr_v[k];
          a_tr[k] += ar * (rup1_v[k] - cnk * sdn_v[k]);
          a_rup1[k] += ar * trk;
          a_sup[k] += ar * (1.0f - cnk);
          a_Cn[k] += ar * (An_v[k] * rdn0_v[k + 1] - trk * sdn_v[k] - sup_v[k]);
          a_An[k] += ar * cnk * rdn0_v[k + 1];
          a_rdn0[k + 1] += ar * cnk * An_v[k];
          a_sdn[k] -= ar * cnk * trk;
        }
      }
      if (a_rup1[0] != 0.0f) {
        a_rdn0[0] += a_rup1[0] * salb_v;
        a_emis += a_rup1[0] * (sfc_src_v - rdn0_v[0]);
        a_sfc_src += a_rup1[0] * emis_v;
      }
      for (int k = 0; k < L; ++k) {
        const float ad = a_rdn0[k];
        if (ad != 0.0f) {
          a_tr[k] += ad * rdn0_v[k + 1];
          a_rdn0[k + 1] += ad * tr_v[k];
          a_sdn[k] += ad;
        }
        gad_lw_sources_one_rev_f32(tl_v[k], lsrc_v[k], lev_v[k], lev_v[k + 1],
                                   a_sdn[k], a_sup[k], a_tl[k], a_lsrc[k], a_lev[k], a_lev[k + 1]);
      }
    }
  }

  // ---- Phase 4: ZERO-TAPE DualN<8> all-sky cloud optics reverse ----
  {
    using D8 = gad_f32::DualN<8>;
    const float D_all_f = 1.0f / 0.6096748751f;
    for (int k = 0; k < L; ++k) {
      float g_loc[7] = {0, 0, 0, 0, 0, 0, 0};
      const size_t ki = (size_t)k * nc + i;
      if (active && (a_Cn[k] != 0.0f || a_tl[k] != 0.0f || a_tr[k] != 0.0f || a_An[k] != 0.0f)) {
        const bool has_cld = cloudy && (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31)));
        if (!has_cld) {
          const float trk = tr_v[k];
          const float atr = a_tr[k] - 2.0f * trk * a_An[k];
          const float atl = a_tl[k] - atr * trk;
          a_taucl[k] += atl * D_all_f;
        } else {
          const float sc[8] = {
            fmaxf(::fabsf(taucl_v[k]), 1.0e-12f), fmaxf(::fabsf(w.lwp[ki]), 1.0e-12f),
            fmaxf(::fabsf(w.reliq[ki]), 1.0f),    fmaxf(::fabsf(w.iwp[ki]), 1.0e-12f),
            fmaxf(::fabsf(w.reice[ki]), 1.0f),    fmaxf(::fabsf(w.rwp[ki]), 1.0e-12f),
            fmaxf(::fabsf(w.swp[ki]), 1.0e-12f),  fmaxf(::fabsf(w.resnow[ki]), 1.0f)
          };
          D8 ct, cs, cg;
          dn8::cloud_band(Cl, band, D8::var(w.lwp[ki], 1, sc[1]), D8::var(w.reliq[ki], 2, sc[2]),
                          D8::var(w.iwp[ki], 3, sc[3]), D8::var(w.reice[ki], 4, sc[4]), ct, cs, cg);
          D8 ptau(0.0f);
          if (w.cf[ki] > 1.0e-6f) {
            const D8 tau_rain = 0.33e-3f * D8::var(w.rwp[ki], 5, sc[5]);
            const D8 swp = D8::var(w.swp[ki], 6, sc[6]), rs = D8::var(w.resnow[ki], 7, sc[7]);
            D8 tau_snow(0.0f);
            if (swp > 0.0f && rs > 10.0f) tau_snow = (1.5f * 1.05756f) * swp / rs;
            ptau = tau_rain + tau_snow;
          }
          dn8::inc2(ct, cs, cg, ptau, D8(0.0f), D8(0.0f));
          const D8 t12 = ct + D8::var(taucl_v[k], 0, sc[0]);
          const D8 ssal = ct * cs / dn8::rmax(D8(OP_EPS), t12);
          const D8 wb = ssal * (1.0f - cg) * 0.5f;
          const D8 scaleTau = (1.0f - ssal + wb);
          const D8 cnk = 0.4f * wb / scaleTau;
          const D8 tlk = t12 * (D_all_f * scaleTau);
          const D8 trk = gad_f32::exp(-tlk);
          const D8 ank = (1.0f - trk * trk);
          a_taucl[k] += (a_Cn[k] * cnk.d[0] + a_tl[k] * tlk.d[0] + a_tr[k] * trk.d[0] + a_An[k] * ank.d[0]) / sc[0];
          #pragma unroll
          for (int m_ = 1; m_ < 8; ++m_) {
            g_loc[m_ - 1] = (a_Cn[k] * cnk.d[m_] + a_tl[k] * tlk.d[m_] + a_tr[k] * trk.d[m_] + a_An[k] * ank.d[m_]) / sc[m_];
          }
        }
      }
      if (cloudy) {
        float s0 = gad_f32::block128_sum_comp(g_loc[0], sh_hi, sh_lo);
        float s1 = gad_f32::block128_sum_comp(g_loc[1], sh_hi, sh_lo);
        float s2 = gad_f32::block128_sum_comp(g_loc[2], sh_hi, sh_lo);
        float s3 = gad_f32::block128_sum_comp(g_loc[3], sh_hi, sh_lo);
        float s4 = gad_f32::block128_sum_comp(g_loc[4], sh_hi, sh_lo);
        float s5 = gad_f32::block128_sum_comp(g_loc[5], sh_hi, sh_lo);
        float s6 = gad_f32::block128_sum_comp(g_loc[6], sh_hi, sh_lo);
        if (threadIdx.x == 0) {
          if (s0 != 0.0f) adj.lwp[ki] += s0;
          if (s1 != 0.0f) adj.reliq[ki] += s1;
          if (s2 != 0.0f) adj.iwp[ki] += s2;
          if (s3 != 0.0f) adj.reice[ki] += s3;
          if (s4 != 0.0f) adj.rwp[ki] += s4;
          if (s5 != 0.0f) adj.swp[ki] += s5;
          if (s6 != 0.0f) adj.resnow[ki] += s6;
        }
      }
    }
  }

  // ---- Phase 5: ZERO-TAPE scaled DualN<6> gas optics + Planck reverse ----
  if (active) {
    if (a_sfc_src != 0.0f) {
      const gad_f32::DualF32 pb = d1::planck_band(T, band, gad_f32::DualF32(w.tsfg[i], 1.0f));
      a_pf[0] += a_sfc_src * pb.v;
      g_tsfg = a_sfc_src * pf_v[0] * pb.d;
    }
    if (a_lev[L] != 0.0f) {
      const gad_f32::DualF32 pb = d1::planck_band(T, band, gad_f32::DualF32(w.t_lev[(size_t)L * nc + i], 1.0f));
      a_pf[L - 1] += a_lev[L] * pb.v;
      g_t_lev_L = a_lev[L] * pf_v[L - 1] * pb.d;
    }
  }
  {
    using D6 = gad_f32::DualN<6>;
    D6 colgas6[16];
    for (int k = L - 1; k >= 0; --k) {
      float g_p = 0.0f, g_t = 0.0f, g_tlev = 0.0f, g_h2o = 0.0f, g_o3 = 0.0f, g_co2 = 0.0f, g_cd = 0.0f;
      const size_t ki = (size_t)k * nc + i;
      if (active && (a_taucl[k] != 0.0f || a_lsrc[k] != 0.0f || a_lev[k] != 0.0f || a_pf[k] != 0.0f)) {
        float a_pf_tot = a_pf[k];
        if (a_lev[k] != 0.0f) {
          const gad_f32::DualF32 pbl = d1::planck_band(T, band, gad_f32::DualF32(w.t_lev[ki], 1.0f));
          if (k == 0) {
            a_pf_tot += a_lev[k] * pbl.v;
            g_tlev = a_lev[k] * pf_v[0] * pbl.d;
          } else {
            const float s = ::sqrtf(pf_v[k - 1] * pf_v[k]);
            g_tlev = a_lev[k] * s * pbl.d;
            if (s > 0.0f) {
              const float c = a_lev[k] * pbl.v * (0.5f / s);
              a_pf[k - 1] += c * pf_v[k];
              a_pf_tot += c * pf_v[k - 1];
            }
          }
        }
        if (adj_aer_tau && a_taucl[k] != 0.0f)
          atomicAdd(&adj_aer_tau[((size_t)band * L + k) * nc + i], a_taucl[k]);

        if (a_taucl[k] != 0.0f || a_lsrc[k] != 0.0f || a_pf_tot != 0.0f) {
          // Dimensionless scaling (col_dry ~ 2e24 -> scale s5 = col_dry prevents 1/col_dry^2 underflow!)
          const float s0 = fmaxf(::fabsf(w.p_lay[ki]), 1.0f);
          const float s1 = fmaxf(::fabsf(w.t_lay[ki]), 1.0f);
          const float s2 = fmaxf(::fabsf(w.vmr_h2o[ki]), 1.0e-7f);
          const float s3 = fmaxf(::fabsf(w.vmr_o3[ki]), 1.0e-9f);
          const float s4 = fmaxf(::fabsf(w.vmr_co2[ki]), 1.0e-6f);
          const float s5 = fmaxf(::fabsf(w.col_dry[ki]), 1.0f);
          const D6 p = D6::var(w.p_lay[ki], 0, s0);
          const D6 tk = D6::var(w.t_lay[ki], 1, s1);
          fill_colgas_t<D6>(T.ngas, gas_src, V, D6::var(w.col_dry[ki], 5, s5), D6::var(w.vmr_h2o[ki], 2, s2),
                            D6::var(w.vmr_co2[ki], 4, s4), D6::var(w.vmr_o3[ki], 3, s3), colgas6);
          int jt, jp, itr; D6 ft, fp;
          dn6::layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
          dn6::Interp Im;
          const D6 tg = dn6::gas_tau(T, g1, p, tk, colgas6, jt, ft, jp, fp, itr, Im);
          const D6 pf = dn6::interp3d(T.pfrac, T, g1, D6(1.0f), D6(1.0f), Im, fp, jt, jp + itr);
          const D6 lsrc_k = pf * dn6::planck_band(T, band, tk);
          const float at = a_taucl[k], al = a_lsrc[k];
          g_p   = (at * tg.d[0] + al * lsrc_k.d[0] + a_pf_tot * pf.d[0]) / s0;
          g_t   = (at * tg.d[1] + al * lsrc_k.d[1] + a_pf_tot * pf.d[1]) / s1;
          g_h2o = (at * tg.d[2] + al * lsrc_k.d[2] + a_pf_tot * pf.d[2]) / s2;
          g_o3  = (at * tg.d[3] + al * lsrc_k.d[3] + a_pf_tot * pf.d[3]) / s3;
          g_co2 = (at * tg.d[4] + al * lsrc_k.d[4] + a_pf_tot * pf.d[4]) / s4;
          g_cd  = (at * tg.d[5] + al * lsrc_k.d[5] + a_pf_tot * pf.d[5]) / s5;
        }
      }
      float r0 = gad_f32::block128_sum_comp(g_p, sh_hi, sh_lo);
      float r1 = gad_f32::block128_sum_comp(g_t, sh_hi, sh_lo);
      float r2 = gad_f32::block128_sum_comp(g_tlev, sh_hi, sh_lo);
      float r3 = gad_f32::block128_sum_comp(g_h2o, sh_hi, sh_lo);
      float r4 = gad_f32::block128_sum_comp(g_o3, sh_hi, sh_lo);
      float r5 = gad_f32::block128_sum_comp(g_co2, sh_hi, sh_lo);
      float r6 = gad_f32::block128_sum_comp(g_cd, sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        if (r0 != 0.0f) adj.p_lay[ki] += r0;
        if (r1 != 0.0f) adj.t_lay[ki] += r1;
        if (r2 != 0.0f) adj.t_lev[ki] += r2;
        if (r3 != 0.0f) adj.vmr_h2o[ki] += r3;
        if (r4 != 0.0f) adj.vmr_o3[ki] += r4;
        if (r5 != 0.0f) adj.vmr_co2[ki] += r5;
        if (r6 != 0.0f) adj.col_dry[ki] += r6;
      }
    }
  }
  const float sum_tsfg = gad_f32::block128_sum_comp(g_tsfg, sh_hi, sh_lo);
  const float sum_tlevL = gad_f32::block128_sum_comp(g_t_lev_L, sh_hi, sh_lo);
  const float sum_emis = gad_f32::block128_sum_comp(emis_active ? a_emis : 0.0f, sh_hi, sh_lo);
  if (threadIdx.x == 0) {
    if (sum_tsfg != 0.0f) adj.tsfg[i] += sum_tsfg;
    if (sum_tlevL != 0.0f) adj.t_lev[(size_t)L * nc + i] += sum_tlevL;
    if (sum_emis != 0.0f) adj_semis[i] += sum_emis;
  }
}

// ============================================================================================
// Helper: checkpointed per-layer reverse of sw_2stream in PURE-FP32 Dekker df32 (0 .f64 ops!)
// ============================================================================================
__device__ __noinline__ void gad_sw_2stream_rev_df32(
    int L,
    const float* tau_v, const float* ssa_v, const float* g_v,
    float mu0_f, float toa_f, float adir_f, float adif_f,
    const float* s_up, const float* s_dn, const float* s_dir,
    float* a_tau, float* a_ssa, float* a_g,
    float& a_mu0_out, float& a_adir_out, float& a_adif_out) {
  using gad_f32::df32;
  const df32 eps_d1(2.220446049250313e-16f, 0.0f);
  const df32 min_k_d = df32(1.0e4f) * eps_d1;
  const df32 min_mu0_d(1.4901161193847656e-8f, 0.0f);
  const df32 mu0_v(mu0_f), toa_v(toa_f), adir_v(adir_f), adif_v(adif_f);

  df32 Rdif_v[MAXLAY], Tdif_v[MAXLAY], sdn_v[MAXLAY], sup_v[MAXLAY], dir_v[MAXLAY + 1];
  df32 alb_v[MAXLAY + 1], src_v[MAXLAY + 1], den_v[MAXLAY], dn_diff_v[MAXLAY + 1];

  dir_v[L] = toa_v * mu0_v;
  dn_diff_v[L] = df32(0.0f);
  for (int j = 1; j <= L; ++j) {
    const int li = L - j;
    const df32 inc = dir_v[li + 1];
    const df32 ts(tau_v[li]), w0(ssa_v[li]), gs(g_v[li]);
    const df32 gamma1 = (df32(8.0f) - w0 * (df32(5.0f) + gs * 3.0f)) * 0.25f;
    const df32 gamma2 = (w0 * (df32(1.0f) - gs)) * 0.75f;
    const df32 g12 = (gamma1 - gamma2) * (gamma1 + gamma2);
    const df32 k = gad_f32::sqrt((g12 > min_k_d) ? g12 : min_k_d);
    const df32 e1 = gad_f32::exp(-(ts * k));
    const df32 e2 = e1 * e1;
    df32 RT = df32(1.0f) / (k * (df32(1.0f) + e2) + gamma1 * (df32(1.0f) - e2));
    Rdif_v[li] = RT * gamma2 * (df32(1.0f) - e2);
    Tdif_v[li] = RT * (k * 2.0f) * e1;
    const df32 mu = (min_mu0_d > mu0_v) ? min_mu0_d : mu0_v;
    const df32 k_mu = k * mu;
    const df32 d1 = df32(1.0f) - k_mu * k_mu;
    RT = (w0 * RT) / ((gad_f32::fabs(d1) >= eps_d1) ? d1 : eps_d1);
    const df32 gamma3 = (df32(2.0f) - (mu * gs) * 3.0f) * 0.25f;
    const df32 gamma4 = df32(1.0f) - gamma3;
    const df32 alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const df32 alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const df32 kg3 = k * gamma3, kg4 = k * gamma4;
    const df32 Tn = gad_f32::exp(-(ts / mu));
    df32 Rdir = RT * ((df32(1.0f) - k_mu) * (alpha2 + kg3) - (df32(1.0f) + k_mu) * (alpha2 - kg3) * e2 -
                      ((kg3 - alpha2 * k_mu) * 2.0f) * e1 * Tn);
    df32 Tdir = -RT * ((df32(1.0f) + k_mu) * (alpha1 + kg4) * Tn - (df32(1.0f) - k_mu) * (alpha1 - kg4) * e2 * Tn -
                       ((kg4 + alpha1 * k_mu) * 2.0f) * e1);
    const df32 omTn = df32(1.0f) - Tn;
    if (Rdir > omTn) Rdir = omTn;
    if (Rdir < df32(0.0f)) Rdir = df32(0.0f);
    const df32 omTnR = df32(1.0f) - Tn - Rdir;
    if (Tdir > omTnR) Tdir = omTnR;
    if (Tdir < df32(0.0f)) Tdir = df32(0.0f);
    sup_v[li] = Rdir * inc;
    sdn_v[li] = Tdir * inc;
    dir_v[li] = Tn * inc;
  }
  const df32 ssrc_v = (mu0_v > df32(0.0f)) ? (dir_v[0] * adir_v) : df32(0.0f);
  if (mu0_v <= df32(0.0f)) for (int k = 0; k < L; ++k) { sup_v[k] = df32(0.0f); sdn_v[k] = df32(0.0f); }
  alb_v[0] = adif_v;
  src_v[0] = ssrc_v;
  for (int k = 0; k < L; ++k) {
    den_v[k] = df32(1.0f) / (df32(1.0f) - Rdif_v[k] * alb_v[k]);
    alb_v[k + 1] = Rdif_v[k] + Tdif_v[k] * Tdif_v[k] * alb_v[k] * den_v[k];
    src_v[k + 1] = sup_v[k] + Tdif_v[k] * den_v[k] * (src_v[k] + alb_v[k] * sdn_v[k]);
  }
  for (int k = L - 1; k >= 0; --k)
    dn_diff_v[k] = (Tdif_v[k] * dn_diff_v[k + 1] + Rdif_v[k] * src_v[k] + sdn_v[k]) * den_v[k];

  df32 a_Rdif[MAXLAY], a_Tdif[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY], a_den[MAXLAY];
  df32 a_alb[MAXLAY + 1], a_src[MAXLAY + 1], a_dir[MAXLAY + 1];
  for (int k = 0; k < L; ++k) {
    a_Rdif[k] = df32(0.0f); a_Tdif[k] = df32(0.0f); a_sdn[k] = df32(0.0f); a_sup[k] = df32(0.0f); a_den[k] = df32(0.0f);
  }
  for (int k = 0; k <= L; ++k) {
    a_alb[k] = df32(0.0f); a_src[k] = df32(0.0f);
    a_dir[k] = df32(s_dir[k]) + df32(s_dn[k]);
  }
  df32 adn(0.0f);
  for (int k = 0; k < L; ++k) {
    const df32 suk(s_up[k]), sdk(s_dn[k]);
    const df32 a_dnk = adn + sdk + suk * alb_v[k];
    a_alb[k] += suk * dn_diff_v[k];
    a_src[k] += suk;
    if (a_dnk.hi != 0.0f || a_dnk.lo != 0.0f) {
      const df32 t_de = a_dnk * den_v[k];
      a_den[k] = a_dnk * (Tdif_v[k] * dn_diff_v[k + 1] + Rdif_v[k] * src_v[k] + sdn_v[k]);
      a_Tdif[k] += t_de * dn_diff_v[k + 1];
      adn = t_de * Tdif_v[k];
      a_Rdif[k] += t_de * src_v[k];
      a_src[k] += t_de * Rdif_v[k];
      a_sdn[k] += t_de;
    } else {
      adn = df32(0.0f);
    }
  }
  a_src[L] += df32(s_up[L]);
  for (int k = L - 1; k >= 0; --k) {
    const df32 ade = a_den[k], aa1 = a_alb[k + 1], as1 = a_src[k + 1];
    if (ade.hi == 0.0f && aa1.hi == 0.0f && as1.hi == 0.0f) continue;
    const df32 td = Tdif_v[k], rd = Rdif_v[k], al = alb_v[k], de = den_v[k];
    const df32 br = src_v[k] + al * sdn_v[k];
    const df32 td_de = td * de;
    const df32 td2 = td * td;
    df32 a_de_tot = ade;
    if (as1.hi != 0.0f || as1.lo != 0.0f) {
      a_sup[k] += as1;
      a_Tdif[k] += as1 * de * br;
      a_de_tot += as1 * td * br;
      a_src[k] += as1 * td_de;
      a_alb[k] += as1 * td_de * sdn_v[k];
      a_sdn[k] += as1 * td_de * al;
    }
    if (aa1.hi != 0.0f || aa1.lo != 0.0f) {
      a_Rdif[k] += aa1;
      a_Tdif[k] += aa1 * (td * 2.0f) * al * de;
      a_alb[k] += aa1 * td2 * de;
      a_de_tot += aa1 * td2 * al;
    }
    if (a_de_tot.hi != 0.0f || a_de_tot.lo != 0.0f) {
      const df32 dden = a_de_tot * de * de;
      a_Rdif[k] += dden * al;
      a_alb[k] += dden * rd;
    }
  }
  df32 a_mu0(0.0f), a_adir(0.0f), a_adif = a_alb[0];
  if (mu0_v > df32(0.0f)) {
    a_dir[0] += a_src[0] * adir_v;
    a_adir += a_src[0] * dir_v[0];
  } else {
    for (int k = 0; k < L; ++k) { a_sup[k] = df32(0.0f); a_sdn[k] = df32(0.0f); }
  }

  for (int li = 0; li < L; ++li) {
    const df32 aR = a_Rdif[li], aT = a_Tdif[li], aSu = a_sup[li], aSd = a_sdn[li], aDr = a_dir[li];
    if (aR.hi == 0.0f && aT.hi == 0.0f && aSu.hi == 0.0f && aSd.hi == 0.0f && aDr.hi == 0.0f) continue;
    const df32 ts(tau_v[li]), w0(ssa_v[li]), gs(g_v[li]), inc = dir_v[li + 1];
    const df32 gamma1 = (df32(8.0f) - w0 * (df32(5.0f) + gs * 3.0f)) * 0.25f;
    const df32 gamma2 = (w0 * (df32(1.0f) - gs)) * 0.75f;
    const df32 g12 = (gamma1 - gamma2) * (gamma1 + gamma2);
    const bool k_act = (g12 > min_k_d);
    const df32 k = gad_f32::sqrt(k_act ? g12 : min_k_d);
    const df32 e1 = gad_f32::exp(-(ts * k));
    const df32 e2 = e1 * e1;
    const df32 RT0 = df32(1.0f) / (k * (df32(1.0f) + e2) + gamma1 * (df32(1.0f) - e2));
    const bool mu_clamped = (min_mu0_d > mu0_v);
    const df32 mu = mu_clamped ? min_mu0_d : mu0_v;
    const df32 k_mu = k * mu;
    const df32 d1 = df32(1.0f) - k_mu * k_mu;
    const bool d1_act = (gad_f32::fabs(d1) >= eps_d1);
    const df32 d1_eff = d1_act ? d1 : eps_d1;
    const df32 RT1 = (w0 * RT0) / d1_eff;
    const df32 gamma3 = (df32(2.0f) - (mu * gs) * 3.0f) * 0.25f;
    const df32 gamma4 = df32(1.0f) - gamma3;
    const df32 alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const df32 alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const df32 kg3 = k * gamma3, kg4 = k * gamma4;
    const df32 Tn = gad_f32::exp(-(ts / mu));
    const df32 P_r = (df32(1.0f) - k_mu) * (alpha2 + kg3) - (df32(1.0f) + k_mu) * (alpha2 - kg3) * e2 -
                     ((kg3 - alpha2 * k_mu) * 2.0f) * e1 * Tn;
    const df32 P_t = (df32(1.0f) + k_mu) * (alpha1 + kg4) * Tn - (df32(1.0f) - k_mu) * (alpha1 - kg4) * e2 * Tn -
                     ((kg4 + alpha1 * k_mu) * 2.0f) * e1;
    const df32 Rdir_raw = RT1 * P_r;
    const df32 Tdir_raw = -(RT1 * P_t);
    const df32 capR = df32(1.0f) - Tn;
    const bool r_lt = (Rdir_raw < capR);
    const df32 Rdir1 = r_lt ? Rdir_raw : capR;
    const bool r_pos = !(df32(0.0f) > Rdir1);
    const df32 Rdir = r_pos ? Rdir1 : df32(0.0f);
    const df32 capT = df32(1.0f) - Tn - Rdir;
    const bool t_lt = (Tdir_raw < capT);
    const df32 Tdir1 = t_lt ? Tdir_raw : capT;
    const bool t_pos = !(df32(0.0f) > Tdir1);
    const df32 Tdir = t_pos ? Tdir1 : df32(0.0f);

    df32 a_Rdir = aSu * inc;
    const df32 a_Tdir = aSd * inc;
    df32 a_Tn = aDr * inc;
    a_dir[li + 1] += aSu * Rdir + aSd * Tdir + aDr * Tn;

    const df32 a_Tdir1 = t_pos ? a_Tdir : df32(0.0f);
    df32 a_Tdir_raw(0.0f);
    if (t_lt) a_Tdir_raw = a_Tdir1;
    else { a_Tn -= a_Tdir1; a_Rdir -= a_Tdir1; }

    const df32 a_Rdir1 = r_pos ? a_Rdir : df32(0.0f);
    df32 a_Rdir_raw(0.0f);
    if (r_lt) a_Rdir_raw = a_Rdir1;
    else { a_Tn -= a_Rdir1; }

    const bool beam = gsb_df32::near(k_mu);
    const df32 a_RT1 = beam ? df32(0.0f) : (a_Rdir_raw * P_r - a_Tdir_raw * P_t);
    const df32 a_Pr = beam ? df32(0.0f) : (a_Rdir_raw * RT1);
    const df32 a_Pt = beam ? df32(0.0f) : (-(a_Tdir_raw * RT1));

    df32 a_kmu = a_Pt * ((alpha1 + kg4) * Tn + (alpha1 - kg4) * e2 * Tn - (alpha1 * 2.0f) * e1) +
                 a_Pr * (-(alpha2 + kg3) - (alpha2 - kg3) * e2 + (alpha2 * 2.0f) * e1 * Tn);
    const df32 a_alpha1 = a_Pt * ((df32(1.0f) + k_mu) * Tn - (df32(1.0f) - k_mu) * e2 * Tn - (k_mu * 2.0f) * e1);
    const df32 a_alpha2 = a_Pr * ((df32(1.0f) - k_mu) - (df32(1.0f) + k_mu) * e2 + (k_mu * 2.0f) * e1 * Tn);
    const df32 a_kg4 = a_Pt * ((df32(1.0f) + k_mu) * Tn + (df32(1.0f) - k_mu) * e2 * Tn - e1 * 2.0f);
    const df32 a_kg3 = a_Pr * ((df32(1.0f) - k_mu) + (df32(1.0f) + k_mu) * e2 - (e1 * 2.0f) * Tn);
    df32 a_e1 = a_Pt * (-((kg4 + alpha1 * k_mu) * 2.0f)) + a_Pr * (-((kg3 - alpha2 * k_mu) * 2.0f) * Tn);
    df32 a_e2 = a_Pt * (-(df32(1.0f) - k_mu) * (alpha1 - kg4) * Tn) + a_Pr * (-(df32(1.0f) + k_mu) * (alpha2 - kg3));
    a_Tn += a_Pt * ((df32(1.0f) + k_mu) * (alpha1 + kg4) - (df32(1.0f) - k_mu) * (alpha1 - kg4) * e2) +
            a_Pr * (-((kg3 - alpha2 * k_mu) * 2.0f) * e1);

    const df32 inv_mu = df32(1.0f) / mu;
    df32 a_ts = a_Tn * (-(Tn * inv_mu));
    df32 a_mu = a_Tn * (Tn * ts * inv_mu * inv_mu);

    df32 a_k = a_kg3 * gamma3 + a_kg4 * gamma4;
    df32 a_g3 = a_kg3 * k + a_alpha1 * gamma2 + a_alpha2 * gamma1;
    const df32 a_g4 = a_kg4 * k + a_alpha1 * gamma1 + a_alpha2 * gamma2;
    df32 a_g1 = a_alpha1 * gamma4 + a_alpha2 * gamma3;
    df32 a_g2 = a_alpha1 * gamma3 + a_alpha2 * gamma4;
    a_g3 -= a_g4;
    a_mu += a_g3 * (gs * -0.75f);
    df32 a_gs = a_g3 * (mu * -0.75f);

    const df32 inv_d1 = df32(1.0f) / d1_eff;
    df32 a_w0 = a_RT1 * (RT0 * inv_d1);
    df32 a_RT0 = a_RT1 * (w0 * inv_d1);
    if (beam) {
      gsb_df32::J jr, jt;
      gsb_df32::beam(ts, w0, gs, mu, jr, jt);
      a_ts += jr.d[0] * a_Rdir_raw + jt.d[0] * a_Tdir_raw;
      a_w0 += jr.d[1] * a_Rdir_raw + jt.d[1] * a_Tdir_raw;
      a_gs += jr.d[2] * a_Rdir_raw + jt.d[2] * a_Tdir_raw;
      a_mu += jr.d[3] * a_Rdir_raw + jt.d[3] * a_Tdir_raw;
    }
    if (d1_act) a_kmu += a_RT1 * (RT1 * inv_d1) * (k_mu * 2.0f);
    a_k += a_kmu * mu;
    a_mu += a_kmu * k;
    if (!mu_clamped) a_mu0 += a_mu;

    a_RT0 += aT * ((k * 2.0f) * e1) + aR * (gamma2 * (df32(1.0f) - e2));
    a_k += aT * ((RT0 * 2.0f) * e1);
    a_e1 += aT * ((RT0 * 2.0f) * k);
    a_g2 += aR * (RT0 * (df32(1.0f) - e2));
    a_e2 += aR * (-(RT0 * gamma2));

    const df32 a_den0 = -(a_RT0 * RT0 * RT0);
    a_k += a_den0 * (df32(1.0f) + e2);
    a_g1 += a_den0 * (df32(1.0f) - e2);
    a_e2 += a_den0 * (k - gamma1);

    a_e1 += (e1 * 2.0f) * a_e2;
    a_ts += a_e1 * (-(e1 * k));
    a_k += a_e1 * (-(e1 * ts));

    if (k_act && k.hi > 0.0f) {
      const df32 a_g12 = a_k * (df32(0.5f) / k);
      a_g1 += a_g12 * (gamma1 * 2.0f);
      a_g2 += a_g12 * (-(gamma2 * 2.0f));
    }

    a_w0 += a_g1 * ((df32(5.0f) + gs * 3.0f) * -0.25f) + a_g2 * ((df32(1.0f) - gs) * 0.75f);
    a_gs += (a_g1 + a_g2) * (w0 * -0.75f);

    a_tau[li] += (float)a_ts;
    a_ssa[li] += (float)a_w0;
    a_g[li] += (float)a_gs;
  }
  a_mu0 += a_dir[L] * toa_v;
  a_mu0_out += (float)a_mu0;
  a_adir_out += (float)a_adir;
  a_adif_out += (float)a_adif;
}

// ============================================================================================
// ZERO-TAPE Fused Reverse of gfs_rad_sw + gfs_rad_reduce (SW) — Pure FP32 + df32 sw_2stream
// Launch: grid = (nc,), block = (128,) — 1 block per column, threads 0..111 active!
// ============================================================================================
extern "C" __global__ void gfs_rad_sw_rev_f32(
    const GasTab* Tp, const CldTab* Clp, const ColWorkF32* wp, const ColWorkAdjF32* ap,
    int nc, int nlay, const int* gas_src, const GasVmr* Vp,
    const unsigned int* mask,
    const float* aer_tau, const float* aer_ssa, const float* aer_g,
    float* adj_aer_tau, float* adj_aer_ssa, float* adj_aer_g,
    const float* alb4, float* adj_alb4,
    const SwPrecip* Pp, const SwSeedsF32* sp, int clear_sky) {
  const int i = blockIdx.x;
  if (i >= nc) return;
  const ColWorkF32 w = *wp;
  const float mu0_v = w.coszen[i];
  if (!(mu0_v >= 0.0001f)) return;

  const GasTab T = *Tp; const CldTab Cl = *Clp; ColWorkAdjF32 adj = *ap;
  const GasVmr V = *Vp; const SwPrecip P = *Pp; const SwSeedsF32 S = *sp;
  const int g1 = threadIdx.x + 1;
  const int L = nlay, ng = T.ngpt;
  const bool active = (g1 <= ng);
  const int band = active ? T.gpt_band[g1 - 1] : 0;
  const int words = (ng + 31) / 32;
  const float tiny2 = 2.0f * 1.17549435e-38f;
  const bool cloudy = w.cloudy_lw[i] != 0;
  const unsigned int* m = mask + (size_t)i * L * words;
  const float nd_v = alb4[0 * (size_t)nc + i], nf_v = alb4[1 * (size_t)nc + i];
  const float vd_v = alb4[2 * (size_t)nc + i], vf_v = alb4[3 * (size_t)nc + i];

  __shared__ float sh_hi[4], sh_lo[4];

  float ta_v[MAXLAY], sa_v[MAXLAY], ga_v[MAXLAY];
  float t2_v[MAXLAY], s2_v[MAXLAY], q2_v[MAXLAY];
  float a_ta[MAXLAY], a_sa[MAXLAY], a_ga[MAXLAY];
  float a_t2[MAXLAY], a_s2[MAXLAY], a_q2[MAXLAY];
  float s_up[MAXLAY + 1], s_dn[MAXLAY + 1], s_dir[MAXLAY + 1];

  float a_mu0 = 0.0f, a_adir = 0.0f, a_adif = 0.0f;
  float wn1_v = 0.0f;

  if (active) {
    float colgas_f[16];
    wn1_v = T.band_wn[band * 2 + 0];
    float adir_v, adif_v;
    if (wn1_v < 12850.0f) { adir_v = nd_v; adif_v = nf_v; }
    else if (wn1_v == 12850.0f) { adir_v = 0.5f * (nd_v + vd_v); adif_v = 0.5f * (nf_v + vf_v); }
    else { adir_v = vd_v; adif_v = vf_v; }
    const float toa_v = T.toa[g1 - 1];

    for (int k = 0; k < L; ++k) {
      const size_t ki = (size_t)k * nc + i;
      const float p = w.p_lay[ki], tk = w.t_lay[ki];
      fill_colgas_t<float>(T.ngas, gas_src, V, w.col_dry[ki], w.vmr_h2o[ki],
                           w.vmr_co2[ki], w.vmr_o3[ki], colgas_f);
      int jt, jp, itr; float ft, fp;
      fwd_f32::layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
      fwd_f32::Interp Im;
      const float tabs = fwd_f32::gas_tau(T, g1, p, tk, colgas_f, jt, ft, jp, fp, itr, Im);
      const float kr = fwd_f32::interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
      const float tray = kr * (colgas_f[T.idx_h2o] + colgas_f[0]);
      const float tt = tabs + tray;
      float s = (tt > tiny2) ? tray / tt : 0.0f;
      float gg = 0.0f, tv = tt;
      const size_t bi = ((size_t)band * L + k) * nc + i;
      const float at = aer_tau ? aer_tau[bi] : 0.0f;
      const float as = aer_ssa ? aer_ssa[bi] : 0.0f;
      const float ag = aer_g ? aer_g[bi] : 0.0f;
      fwd_f32::inc2(tv, s, gg, at, as, ag);
      ta_v[k] = tv; sa_v[k] = s; ga_v[k] = gg;
      a_ta[k] = 0.0f; a_sa[k] = 0.0f; a_ga[k] = 0.0f;
    }

    if (!cloudy || clear_sky) {
      bool any_s = false;
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        float su = S.fswuc[ki];
        float sd = S.fswdc[ki] + (k == 0 ? S.sw_bdnc[(size_t)band * nc + i] : 0.0f);
        float sr = 0.0f;
        if (!cloudy) {
          su += S.fswu[ki];
          sd += S.fswd[ki] + (k == 0 ? S.sw_bdn[(size_t)band * nc + i] : 0.0f);
          sr += (k == 0 ? S.sw_bdir[(size_t)band * nc + i] : 0.0f);
        }
        s_up[k] = su; s_dn[k] = sd; s_dir[k] = sr;
        if (su != 0.0f || sd != 0.0f || sr != 0.0f) any_s = true;
      }
      if (any_s) {
        gad_sw_2stream_rev_df32(L, ta_v, sa_v, ga_v, mu0_v, toa_v, adir_v, adif_v,
                                s_up, s_dn, s_dir, a_ta, a_sa, a_ga, a_mu0, a_adir, a_adif);
      }
    }

    if (cloudy) {
      for (int k = 0; k < L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        float tc = 0.0f, sc = 0.0f, gc = 0.0f;
        if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) {
          float ct, cs, cg;
          fwd_f32::cloud_band(Cl, band, w.lwp[ki], w.reliq[ki], w.iwp[ki], w.reice[ki], ct, cs, cg);
          float pt = 0.0f, ps = 0.0f, pg = 0.0f;
          if (w.cf[ki] > 1.0e-12f) {
            const float rwp = w.rwp[ki], swp = w.swp[ki], rs = w.resnow[ki];
            const float tau_rain = rwp * P.a0r;
            const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (swp * 1.09087f * (P.a0s + P.a1s / (1.0315f * rs))) : 0.0f;
            const float ssa_rain = tau_rain * (1.0f - P.b0r[band]);
            const float asy_rain = ssa_rain * P.c0r[band];
            const float ssa_snow = tau_snow * (1.0f - (P.b0s[band] + P.b1s[band] * 1.0315f * rs));
            const float asy_snow = ssa_snow * P.c0s[band];
            const float tau_prec = fwd_f32::rmax(1.e-12f, tau_rain + tau_snow);
            const float ssa_prec = fwd_f32::rmax(1.e-12f, ssa_rain + ssa_snow);
            const float asy_prec = fwd_f32::rmax(1.e-12f, asy_rain + asy_snow);
            const float asyw = asy_prec / fwd_f32::rmax(1.e-12f, ssa_prec);
            const float ssaw = fwd_f32::rmin(1.0f - 0.000001f, ssa_prec / tau_prec);
            const float za1 = asyw * asyw;
            const float za2 = ssaw * za1;
            pt = (1.0f - za2) * tau_prec;
            ps = (ssaw - za2) / (1.0f - za2);
            pg = asyw / (1.0f + asyw);
          }
          fwd_f32::inc2(ct, cs, cg, pt, ps, pg);
          tc = ct; sc = cs; gc = cg;
        }
        float tv = ta_v[k], sv = sa_v[k], gv = ga_v[k];
        fwd_f32::inc2(tv, sv, gv, tc, sc, gc);
        t2_v[k] = tv; s2_v[k] = sv; q2_v[k] = gv;
        a_t2[k] = 0.0f; a_s2[k] = 0.0f; a_q2[k] = 0.0f;
      }
      bool any_s = false;
      for (int k = 0; k <= L; ++k) {
        const size_t ki = (size_t)k * nc + i;
        s_up[k] = S.fswu[ki];
        s_dn[k] = S.fswd[ki] + (k == 0 ? S.sw_bdn[(size_t)band * nc + i] : 0.0f);
        s_dir[k] = (k == 0 ? S.sw_bdir[(size_t)band * nc + i] : 0.0f);
        if (s_up[k] != 0.0f || s_dn[k] != 0.0f || s_dir[k] != 0.0f) any_s = true;
      }
      if (any_s) {
        gad_sw_2stream_rev_df32(L, t2_v, s2_v, q2_v, mu0_v, toa_v, adir_v, adif_v,
                                s_up, s_dn, s_dir, a_t2, a_s2, a_q2, a_mu0, a_adir, a_adif);
      }
    }
  }

  // ---- Phase 4: ZERO-TAPE DualN<7> + DualN<6> SW cloud + precip optics reverse ----
  if (cloudy) {
    using D6 = gad_f32::DualN<6>;
    using D7 = gad_f32::DualN<7>;
    for (int k = 0; k < L; ++k) {
      float g_loc[7] = {0, 0, 0, 0, 0, 0, 0};
      const size_t ki = (size_t)k * nc + i;
      if (active && (a_t2[k] != 0.0f || a_s2[k] != 0.0f || a_q2[k] != 0.0f)) {
        const bool has_cld = (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) != 0;
        if (!has_cld && ta_v[k] > OP_EPS && ta_v[k] * sa_v[k] > OP_EPS) {
          a_ta[k] += a_t2[k]; a_sa[k] += a_s2[k]; a_ga[k] += a_q2[k];
        } else {
          D7 tc7(0.0f), sc7(0.0f), gc7(0.0f);
          float csc[7] = {1, 1, 1, 1, 1, 1, 1};
          if (has_cld) {
            csc[0] = fmaxf(::fabsf(w.lwp[ki]), 1.0e-12f);
            csc[1] = fmaxf(::fabsf(w.reliq[ki]), 1.0f);
            csc[2] = fmaxf(::fabsf(w.iwp[ki]), 1.0e-12f);
            csc[3] = fmaxf(::fabsf(w.reice[ki]), 1.0f);
            csc[4] = fmaxf(::fabsf(w.rwp[ki]), 1.0e-12f);
            csc[5] = fmaxf(::fabsf(w.swp[ki]), 1.0e-12f);
            csc[6] = fmaxf(::fabsf(w.resnow[ki]), 1.0f);
            D7 ct, cs, cg;
            dn7::cloud_band(Cl, band, D7::var(w.lwp[ki], 0, csc[0]), D7::var(w.reliq[ki], 1, csc[1]),
                            D7::var(w.iwp[ki], 2, csc[2]), D7::var(w.reice[ki], 3, csc[3]), ct, cs, cg);
            D7 pt(0.0f), ps(0.0f), pg(0.0f);
            if (w.cf[ki] > 1.0e-12f) {
              const D7 rwp = D7::var(w.rwp[ki], 4, csc[4]);
              const D7 swp = D7::var(w.swp[ki], 5, csc[5]);
              const D7 rs  = D7::var(w.resnow[ki], 6, csc[6]);
              const D7 tau_rain = rwp * P.a0r;
              D7 tau_snow(0.0f);
              if (swp > 0.0f && rs > 10.0f) tau_snow = swp * 1.09087f * (P.a0s + P.a1s / (1.0315f * rs));
              const D7 ssa_rain = tau_rain * (1.0f - P.b0r[band]);
              const D7 asy_rain = ssa_rain * P.c0r[band];
              const D7 ssa_snow = tau_snow * (1.0f - (P.b0s[band] + P.b1s[band] * 1.0315f * rs));
              const D7 asy_snow = ssa_snow * P.c0s[band];
              const D7 tau_prec = dn7::rmax(D7(1.e-12f), tau_rain + tau_snow);
              const D7 ssa_prec = dn7::rmax(D7(1.e-12f), ssa_rain + ssa_snow);
              const D7 asy_prec = dn7::rmax(D7(1.e-12f), asy_rain + asy_snow);
              const D7 asyw = asy_prec / dn7::rmax(D7(1.e-12f), ssa_prec);
              const D7 ssaw = dn7::rmin(D7(1.0f - 0.000001f), ssa_prec / tau_prec);
              const D7 za1 = asyw * asyw;
              const D7 za2 = ssaw * za1;
              pt = (1.0f - za2) * tau_prec;
              ps = (ssaw - za2) / (1.0f - za2);
              pg = asyw / (1.0f + asyw);
            }
            dn7::inc2(ct, cs, cg, pt, ps, pg);
            tc7 = ct; sc7 = cs; gc7 = cg;
          }
          // Combine (ta, sa, ga) with (tc, sc, gc) via DualN<6>
          const float s_ta = fmaxf(::fabsf(ta_v[k]), 1.0e-12f);
          const float s_sa = fmaxf(::fabsf(sa_v[k]), 1.0e-6f);
          const float s_ga = fmaxf(::fabsf(ga_v[k]), 1.0e-6f);
          const float s_tc = fmaxf(::fabsf(tc7.v), 1.0e-12f);
          const float s_sc = fmaxf(::fabsf(sc7.v), 1.0e-6f);
          const float s_gc = fmaxf(::fabsf(gc7.v), 1.0e-6f);
          D6 tv = D6::var(ta_v[k], 0, s_ta), sv = D6::var(sa_v[k], 1, s_sa), gv = D6::var(ga_v[k], 2, s_ga);
          dn6::inc2(tv, sv, gv, D6::var(tc7.v, 3, s_tc), D6::var(sc7.v, 4, s_sc), D6::var(gc7.v, 5, s_gc));
          const float at2 = a_t2[k], as2 = a_s2[k], aq2 = a_q2[k];
          a_ta[k] += (at2 * tv.d[0] + as2 * sv.d[0] + aq2 * gv.d[0]) / s_ta;
          a_sa[k] += (at2 * tv.d[1] + as2 * sv.d[1] + aq2 * gv.d[1]) / s_sa;
          a_ga[k] += (at2 * tv.d[2] + as2 * sv.d[2] + aq2 * gv.d[2]) / s_ga;
          if (has_cld) {
            const float a_tc = (at2 * tv.d[3] + as2 * sv.d[3] + aq2 * gv.d[3]) / s_tc;
            const float a_sc = (at2 * tv.d[4] + as2 * sv.d[4] + aq2 * gv.d[4]) / s_sc;
            const float a_gc = (at2 * tv.d[5] + as2 * sv.d[5] + aq2 * gv.d[5]) / s_gc;
            #pragma unroll
            for (int m_ = 0; m_ < 7; ++m_) {
              g_loc[m_] = (a_tc * tc7.d[m_] + a_sc * sc7.d[m_] + a_gc * gc7.d[m_]) / csc[m_];
            }
          }
        }
      }
      float s0 = gad_f32::block128_sum_comp(g_loc[0], sh_hi, sh_lo);
      float s1 = gad_f32::block128_sum_comp(g_loc[1], sh_hi, sh_lo);
      float s2 = gad_f32::block128_sum_comp(g_loc[2], sh_hi, sh_lo);
      float s3 = gad_f32::block128_sum_comp(g_loc[3], sh_hi, sh_lo);
      float s4 = gad_f32::block128_sum_comp(g_loc[4], sh_hi, sh_lo);
      float s5 = gad_f32::block128_sum_comp(g_loc[5], sh_hi, sh_lo);
      float s6 = gad_f32::block128_sum_comp(g_loc[6], sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        if (s0 != 0.0f) adj.lwp[ki] += s0;
        if (s1 != 0.0f) adj.reliq[ki] += s1;
        if (s2 != 0.0f) adj.iwp[ki] += s2;
        if (s3 != 0.0f) adj.reice[ki] += s3;
        if (s4 != 0.0f) adj.rwp[ki] += s4;
        if (s5 != 0.0f) adj.swp[ki] += s5;
        if (s6 != 0.0f) adj.resnow[ki] += s6;
      }
    }
  }

  // ---- Phase 5: ZERO-TAPE scaled DualN<6> SW gas + Rayleigh + aerosol optics reverse ----
  {
    using D6 = gad_f32::DualN<6>;
    D6 colgas6[16];
    for (int k = 0; k < L; ++k) {
      float g_p = 0.0f, g_t = 0.0f, g_h2o = 0.0f, g_o3 = 0.0f, g_co2 = 0.0f, g_cd = 0.0f;
      const size_t ki = (size_t)k * nc + i;
      if (active && (a_ta[k] != 0.0f || a_sa[k] != 0.0f || a_ga[k] != 0.0f)) {
        const float s0 = fmaxf(::fabsf(w.p_lay[ki]), 1.0f);
        const float s1 = fmaxf(::fabsf(w.t_lay[ki]), 1.0f);
        const float s2 = fmaxf(::fabsf(w.vmr_h2o[ki]), 1.0e-7f);
        const float s3 = fmaxf(::fabsf(w.vmr_o3[ki]), 1.0e-9f);
        const float s4 = fmaxf(::fabsf(w.vmr_co2[ki]), 1.0e-6f);
        const float s5 = fmaxf(::fabsf(w.col_dry[ki]), 1.0f);
        const D6 p = D6::var(w.p_lay[ki], 0, s0);
        const D6 tk = D6::var(w.t_lay[ki], 1, s1);
        fill_colgas_t<D6>(T.ngas, gas_src, V, D6::var(w.col_dry[ki], 5, s5), D6::var(w.vmr_h2o[ki], 2, s2),
                          D6::var(w.vmr_co2[ki], 4, s4), D6::var(w.vmr_o3[ki], 3, s3), colgas6);
        int jt, jp, itr; D6 ft, fp;
        dn6::layer_prepass(T, p, tk, jt, ft, jp, fp, itr);
        dn6::Interp Im;
        const D6 tabs = dn6::gas_tau(T, g1, p, tk, colgas6, jt, ft, jp, fp, itr, Im);
        const D6 kr = dn6::interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
        const D6 tray = kr * (colgas6[T.idx_h2o] + colgas6[0]);
        const D6 tt = tabs + tray;
        D6 s = (tt > tiny2) ? (tray / tt) : D6(0.0f);
        D6 gg(0.0f), tv = tt;
        const size_t bi = ((size_t)band * L + k) * nc + i;
        const float at_v = aer_tau ? aer_tau[bi] : 0.0f;
        const float as_v = aer_ssa ? aer_ssa[bi] : 0.0f;
        const float ag_v = aer_g   ? aer_g[bi]   : 0.0f;
        if (adj_aer_tau || adj_aer_ssa || adj_aer_g) {
          // Split aerosol vs clear-sky via DualN<6> on inc2(tv, s, gg, at, as, ag)
          const float stv = fmaxf(::fabsf(tv.v), 1.0e-12f);
          const float ssv = fmaxf(::fabsf(s.v),  1.0e-6f);
          const float sgv = 1.0f;
          const float sat = fmaxf(::fabsf(at_v), 1.0e-12f);
          const float sas = fmaxf(::fabsf(as_v), 1.0e-6f);
          const float sag = fmaxf(::fabsf(ag_v), 1.0e-6f);
          D6 c_tv = D6::var(tv.v, 0, stv), c_sv = D6::var(s.v, 1, ssv), c_gv = D6::var(0.0f, 2, sgv);
          dn6::inc2(c_tv, c_sv, c_gv, D6::var(at_v, 3, sat), D6::var(as_v, 4, sas), D6::var(ag_v, 5, sag));
          const float ata = a_ta[k], asa = a_sa[k], aga = a_ga[k];
          const float a_tv0 = (ata * c_tv.d[0] + asa * c_sv.d[0] + aga * c_gv.d[0]) / stv;
          const float a_sv0 = (ata * c_tv.d[1] + asa * c_sv.d[1] + aga * c_gv.d[1]) / ssv;
          const float g_at  = (ata * c_tv.d[3] + asa * c_sv.d[3] + aga * c_gv.d[3]) / sat;
          const float g_as  = (ata * c_tv.d[4] + asa * c_sv.d[4] + aga * c_gv.d[4]) / sas;
          const float g_ag  = (ata * c_tv.d[5] + asa * c_sv.d[5] + aga * c_gv.d[5]) / sag;
          if (adj_aer_tau && g_at != 0.0f) atomicAdd(&adj_aer_tau[bi], g_at);
          if (adj_aer_ssa && g_as != 0.0f) atomicAdd(&adj_aer_ssa[bi], g_as);
          if (adj_aer_g   && g_ag != 0.0f) atomicAdd(&adj_aer_g[bi],   g_ag);
          g_p   = (a_tv0 * tv.d[0] + a_sv0 * s.d[0]) / s0;
          g_t   = (a_tv0 * tv.d[1] + a_sv0 * s.d[1]) / s1;
          g_h2o = (a_tv0 * tv.d[2] + a_sv0 * s.d[2]) / s2;
          g_o3  = (a_tv0 * tv.d[3] + a_sv0 * s.d[3]) / s3;
          g_co2 = (a_tv0 * tv.d[4] + a_sv0 * s.d[4]) / s4;
          g_cd  = (a_tv0 * tv.d[5] + a_sv0 * s.d[5]) / s5;
        } else {
          dn6::inc2(tv, s, gg, D6(at_v), D6(as_v), D6(ag_v));
          const float ata = a_ta[k], asa = a_sa[k], aga = a_ga[k];
          g_p   = (ata * tv.d[0] + asa * s.d[0] + aga * gg.d[0]) / s0;
          g_t   = (ata * tv.d[1] + asa * s.d[1] + aga * gg.d[1]) / s1;
          g_h2o = (ata * tv.d[2] + asa * s.d[2] + aga * gg.d[2]) / s2;
          g_o3  = (ata * tv.d[3] + asa * s.d[3] + aga * gg.d[3]) / s3;
          g_co2 = (ata * tv.d[4] + asa * s.d[4] + aga * gg.d[4]) / s4;
          g_cd  = (ata * tv.d[5] + asa * s.d[5] + aga * gg.d[5]) / s5;
        }
      }
      float r0 = gad_f32::block128_sum_comp(g_p, sh_hi, sh_lo);
      float r1 = gad_f32::block128_sum_comp(g_t, sh_hi, sh_lo);
      float r2 = gad_f32::block128_sum_comp(g_h2o, sh_hi, sh_lo);
      float r3 = gad_f32::block128_sum_comp(g_o3, sh_hi, sh_lo);
      float r4 = gad_f32::block128_sum_comp(g_co2, sh_hi, sh_lo);
      float r5 = gad_f32::block128_sum_comp(g_cd, sh_hi, sh_lo);
      if (threadIdx.x == 0) {
        if (r0 != 0.0f) adj.p_lay[ki] += r0;
        if (r1 != 0.0f) adj.t_lay[ki] += r1;
        if (r2 != 0.0f) adj.vmr_h2o[ki] += r2;
        if (r3 != 0.0f) adj.vmr_o3[ki] += r3;
        if (r4 != 0.0f) adj.vmr_co2[ki] += r4;
        if (r5 != 0.0f) adj.col_dry[ki] += r5;
      }
    }
  }

  float g_nd = 0.0f, g_nf = 0.0f, g_vd = 0.0f, g_vf = 0.0f;
  if (active) {
    if (wn1_v < 12850.0f) { g_nd = a_adir; g_nf = a_adif; }
    else if (wn1_v == 12850.0f) { g_nd = 0.5f * a_adir; g_vd = 0.5f * a_adir; g_nf = 0.5f * a_adif; g_vf = 0.5f * a_adif; }
    else { g_vd = a_adir; g_vf = a_adif; }
  }
  const float sum_mu0 = gad_f32::block128_sum_comp(a_mu0, sh_hi, sh_lo);
  const float sum_nd = gad_f32::block128_sum_comp(g_nd, sh_hi, sh_lo);
  const float sum_nf = gad_f32::block128_sum_comp(g_nf, sh_hi, sh_lo);
  const float sum_vd = gad_f32::block128_sum_comp(g_vd, sh_hi, sh_lo);
  const float sum_vf = gad_f32::block128_sum_comp(g_vf, sh_hi, sh_lo);
  if (threadIdx.x == 0) {
    if (sum_mu0 != 0.0f) adj.coszen[i] += sum_mu0;
    if (sum_nd != 0.0f) adj_alb4[0 * (size_t)nc + i] += sum_nd;
    if (sum_nf != 0.0f) adj_alb4[1 * (size_t)nc + i] += sum_nf;
    if (sum_vd != 0.0f) adj_alb4[2 * (size_t)nc + i] += sum_vd;
    if (sum_vf != 0.0f) adj_alb4[3 * (size_t)nc + i] += sum_vf;
  }
}
