// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's RTE+RRTMGP radiation kernels (rrtmgp_gas.cu, rrtmgp_cloud.cu, rrtmgp_rte.cu) and solar geometry.
// Lineage of the forward code: port of RTE+RRTMGP (BSD 3-Clause); the notice ships with this package as licenses/LICENSE-RTE-RRTMGP-BSD-3-Clause.txt.
// Deterministic GPU Reverse-Mode (VJP) & Forward-Mode (JVP)
// Adjoint Kernels for ArWen Regional (gpuwm) RTE+RRTMGP Cloud, Gas & Solar Kernels.
// Zero atomicAdd: every reduction uses deterministic gather-transpose in FP64.
// Zero GPL/LGPL, zero external dependencies, NVRTC C++17 compatible.

// (NVRTC provides CUDA device math builtins without #include <math.h>)

#define RRTMGP_TINY_F 1.17549435e-38f
#define RRTMGP_TINY_D 1.17549435e-38

// ============================================================================
// 1. rrtmgp_cloud_optics (BWD + JVP)
// ============================================================================
__device__ __forceinline__ void cloud_interp_val_deriv(
    const float* table, int isize, int band, int nband, double frac,
    double inv_step, double& val, double& dval_dr) {
  const double lo = (double)table[isize * nband + band];
  const double hi = (double)table[(isize + 1) * nband + band];
  const double diff = hi - lo;
  val = lo + frac * diff;
  dval_dr = diff * inv_step;
}

__device__ __forceinline__ void cloud_interp_ice_val_deriv(
    const float* table, int isize, int band, int nband, int nrgh, double frac,
    double inv_step, double& val, double& dval_dr) {
  const double lo = (double)table[(isize * nband + band) * nrgh + 1];
  const double hi = (double)table[((isize + 1) * nband + band) * nrgh + 1];
  const double diff = hi - lo;
  val = lo + frac * diff;
  dval_dr = diff * inv_step;
}

// Deterministic gather over nband per cell -> ZERO atomicAdd!
extern "C" __global__ void rrtmgp_cloud_optics_bwd(
    const float* clwp, const float* ciwp, const float* reliq,
    const float* dgice, const float* extliq, const float* ssaliq,
    const float* asyliq, const float* extice, const float* ssaice,
    const float* asyice,
    const double* cot_tau, const double* cot_ssa, const double* cot_asym,
    double* g_clwp, double* g_ciwp, double* g_reliq, double* g_dgice,
    int ncell, int nband, int nliq, int nice, int nrgh,
    float liq_offset, float liq_step, float ice_offset, float ice_step) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncell) return;

  const float clwp_f = clwp[cell];
  const float ciwp_f = ciwp[cell];
  const bool has_liq = (clwp_f > 0.0f);
  const bool has_ice = (ciwp_f > 0.0f);
  if (!has_liq && !has_ice) return;

  int liq_isize = 0, ice_isize = 0;
  double liq_frac = 0.0, ice_frac = 0.0;
  const double inv_lstep = 1.0 / (double)liq_step;
  const double inv_istep = 1.0 / (double)ice_step;
  if (has_liq) {
    const float pos_f = (reliq[cell] - liq_offset) / liq_step;
    liq_isize = max(0, min((int)floorf(pos_f), nliq - 2));
    liq_frac = ((double)reliq[cell] - (double)liq_offset) * inv_lstep - (double)liq_isize;
  }
  if (has_ice) {
    const float pos_f = (dgice[cell] - ice_offset) / ice_step;
    ice_isize = max(0, min((int)floorf(pos_f), nice - 2));
    ice_frac = ((double)dgice[cell] - (double)ice_offset) * inv_istep - (double)ice_isize;
  }

  double acc_clwp = 0.0, acc_ciwp = 0.0, acc_reliq = 0.0, acc_dgice = 0.0;
  const double clwp_d = (double)clwp_f;
  const double ciwp_d = (double)ciwp_f;
  const float flr_f = 1.1920928955078125e-7f;
  const double flr_d = 1.1920928955078125e-7;

  for (int band = 0; band < nband; ++band) {
    const int idx = cell * nband + band;
    const double bt = cot_tau ? cot_tau[idx] : 0.0;
    const double bs = cot_ssa ? cot_ssa[idx] : 0.0;
    const double ba = cot_asym ? cot_asym[idx] : 0.0;
    if (bt == 0.0 && bs == 0.0 && ba == 0.0) continue;

    double el = 0.0, del = 0.0, wl = 0.0, dwl = 0.0, gl = 0.0, dgl = 0.0;
    double ltau = 0.0, lscat = 0.0, lgscat = 0.0;
    if (has_liq) {
      cloud_interp_val_deriv(extliq, liq_isize, band, nband, liq_frac, inv_lstep, el, del);
      cloud_interp_val_deriv(ssaliq, liq_isize, band, nband, liq_frac, inv_lstep, wl, dwl);
      cloud_interp_val_deriv(asyliq, liq_isize, band, nband, liq_frac, inv_lstep, gl, dgl);
      ltau = clwp_d * el;
      lscat = ltau * wl;
      lgscat = lscat * gl;
    }

    double ei = 0.0, dei = 0.0, wi = 0.0, dwi = 0.0, gi = 0.0, dgi = 0.0;
    double itau = 0.0, iscat = 0.0, igscat = 0.0;
    if (has_ice) {
      cloud_interp_ice_val_deriv(extice, ice_isize, band, nband, nrgh, ice_frac, inv_istep, ei, dei);
      cloud_interp_ice_val_deriv(ssaice, ice_isize, band, nband, nrgh, ice_frac, inv_istep, wi, dwi);
      cloud_interp_ice_val_deriv(asyice, ice_isize, band, nband, nrgh, ice_frac, inv_istep, gi, dgi);
      itau = ciwp_d * ei;
      iscat = itau * wi;
      igscat = iscat * gi;
    }

    const double total = ltau + itau;
    const double scat = lscat + iscat;
    const double gscat = lgscat + igscat;
    const bool tot_gt = ((float)total > flr_f);
    const bool scat_gt = ((float)scat > flr_f);
    const double den_t = tot_gt ? total : flr_d;
    const double den_s = scat_gt ? scat : flr_d;

#ifdef AD_SINGLE
    {
      // Single precision.  The albedo and the asymmetry are weighted means of the liquid's and the ice's, so more of
      // one phase moves them by its difference from the other phase alone; in the form below that is what is left of
      // two terms of 1 / depth, and in a cell of one phase, where it is zero, only their rounding was.
      const double ssa_w = tot_gt ? bs * ((wl - wi) / total) / total : 0.0;
      const double asy_g = scat_gt ? ba * ((gl - gi) / scat) / scat : 0.0;
      if (has_liq) {
        const double bar_lscat = scat_gt ? asy_g * iscat : ba * gl / flr_d;
        const double bar_gl = ba * (lscat / den_s);
        const double bar_ltau = bt + (tot_gt ? ssa_w * itau : bs * wl / flr_d) + bar_lscat * wl;
        const double bar_wl = bs * (ltau / den_t) + bar_lscat * ltau;
        acc_clwp += bar_ltau * el;
        acc_reliq += bar_ltau * clwp_d * del + bar_wl * dwl + bar_gl * dgl;
      }
      if (has_ice) {
        const double bar_iscat = scat_gt ? -asy_g * lscat : ba * gi / flr_d;
        const double bar_gi = ba * (iscat / den_s);
        const double bar_itau = bt + (tot_gt ? -ssa_w * ltau : bs * wi / flr_d) + bar_iscat * wi;
        const double bar_wi = bs * (itau / den_t) + bar_iscat * itau;
        acc_ciwp += bar_itau * ei;
        acc_dgice += bar_itau * ciwp_d * dei + bar_wi * dwi + bar_gi * dgi;
      }
      continue;
    }
#endif
    double bar_total = bt;
    double bar_scat = bs / den_t;
    if (tot_gt) bar_total -= bs * scat / (den_t * den_t);
    const double bar_gscat = ba / den_s;
    if (scat_gt) bar_scat -= ba * gscat / (den_s * den_s);

    if (has_liq) {
      const double bar_lscat = bar_scat + bar_gscat * gl;
      const double bar_gl = bar_gscat * lscat;
      const double bar_ltau = bar_total + bar_lscat * wl;
      const double bar_wl = bar_lscat * ltau;
      const double bar_el = bar_ltau * clwp_d;
      acc_clwp += bar_ltau * el;
      acc_reliq += bar_el * del + bar_wl * dwl + bar_gl * dgl;
    }
    if (has_ice) {
      const double bar_iscat = bar_scat + bar_gscat * gi;
      const double bar_gi = bar_gscat * iscat;
      const double bar_itau = bar_total + bar_iscat * wi;
      const double bar_wi = bar_iscat * itau;
      const double bar_ei = bar_itau * ciwp_d;
      acc_ciwp += bar_itau * ei;
      acc_dgice += bar_ei * dei + bar_wi * dwi + bar_gi * dgi;
    }
  }
  if (g_clwp) g_clwp[cell] += acc_clwp;
  if (g_ciwp) g_ciwp[cell] += acc_ciwp;
  if (g_reliq) g_reliq[cell] += acc_reliq;
  if (g_dgice) g_dgice[cell] += acc_dgice;
}

extern "C" __global__ void rrtmgp_cloud_optics_jvp(
    const float* clwp, const float* ciwp, const float* reliq,
    const float* dgice, const float* extliq, const float* ssaliq,
    const float* asyliq, const float* extice, const float* ssaice,
    const float* asyice,
    const double* d_clwp, const double* d_ciwp, const double* d_reliq,
    const double* d_dgice,
    double* j_tau, double* j_ssa, double* j_asym,
    int ncell, int nband, int nliq, int nice, int nrgh,
    float liq_offset, float liq_step, float ice_offset, float ice_step) {
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= ncell * nband) return;
  const int cell = idx / nband;
  const int band = idx - cell * nband;

  const float clwp_f = clwp[cell];
  const float ciwp_f = ciwp[cell];
  const bool has_liq = (clwp_f > 0.0f);
  const bool has_ice = (ciwp_f > 0.0f);
  const double inv_lstep = 1.0 / (double)liq_step;
  const double inv_istep = 1.0 / (double)ice_step;
  const float flr_f = 1.1920928955078125e-7f;
  const double flr_d = 1.1920928955078125e-7;

  double ltau = 0.0, d_ltau = 0.0, lscat = 0.0, d_lscat = 0.0, lgscat = 0.0, d_lgscat = 0.0;
#ifdef AD_SINGLE
  double wl_s = 0.0, wi_s = 0.0, gl_s = 0.0, gi_s = 0.0, d_wl = 0.0, d_wi = 0.0, d_gl = 0.0, d_gi = 0.0;
#endif
  if (has_liq) {
    const float pos_f = (reliq[cell] - liq_offset) / liq_step;
    const int isize = max(0, min((int)floorf(pos_f), nliq - 2));
    const double frac = ((double)reliq[cell] - (double)liq_offset) * inv_lstep - (double)isize;
    double el, del, wl, dwl, gl, dgl;
    cloud_interp_val_deriv(extliq, isize, band, nband, frac, inv_lstep, el, del);
    cloud_interp_val_deriv(ssaliq, isize, band, nband, frac, inv_lstep, wl, dwl);
    cloud_interp_val_deriv(asyliq, isize, band, nband, frac, inv_lstep, gl, dgl);
    const double dc = d_clwp ? d_clwp[cell] : 0.0;
    const double dr = d_reliq ? d_reliq[cell] : 0.0;
    ltau = (double)clwp_f * el;
    d_ltau = dc * el + (double)clwp_f * del * dr;
    lscat = ltau * wl;
    d_lscat = d_ltau * wl + ltau * dwl * dr;
    lgscat = lscat * gl;
    d_lgscat = d_lscat * gl + lscat * dgl * dr;
#ifdef AD_SINGLE
    wl_s = wl; gl_s = gl; d_wl = dwl * dr; d_gl = dgl * dr;
#endif
  }

  double itau = 0.0, d_itau = 0.0, iscat = 0.0, d_iscat = 0.0, igscat = 0.0, d_igscat = 0.0;
  if (has_ice) {
    const float pos_f = (dgice[cell] - ice_offset) / ice_step;
    const int isize = max(0, min((int)floorf(pos_f), nice - 2));
    const double frac = ((double)dgice[cell] - (double)ice_offset) * inv_istep - (double)isize;
    double ei, dei, wi, dwi, gi, dgi;
    cloud_interp_ice_val_deriv(extice, isize, band, nband, nrgh, frac, inv_istep, ei, dei);
    cloud_interp_ice_val_deriv(ssaice, isize, band, nband, nrgh, frac, inv_istep, wi, dwi);
    cloud_interp_ice_val_deriv(asyice, isize, band, nband, nrgh, frac, inv_istep, gi, dgi);
    const double dc = d_ciwp ? d_ciwp[cell] : 0.0;
    const double dr = d_dgice ? d_dgice[cell] : 0.0;
    itau = (double)ciwp_f * ei;
    d_itau = dc * ei + (double)ciwp_f * dei * dr;
    iscat = itau * wi;
    d_iscat = d_itau * wi + itau * dwi * dr;
    igscat = iscat * gi;
    d_igscat = d_iscat * gi + iscat * dgi * dr;
#ifdef AD_SINGLE
    wi_s = wi; gi_s = gi; d_wi = dwi * dr; d_gi = dgi * dr;
#endif
  }

  const double total = ltau + itau;
  const double d_total = d_ltau + d_itau;
  const double scat = lscat + iscat;
  const double d_scat = d_lscat + d_iscat;
  const double gscat = lgscat + igscat;
  const double d_gscat = d_lgscat + d_igscat;
  const bool tot_gt = ((float)total > flr_f);
  const bool scat_gt = ((float)scat > flr_f);
  const double den_t = tot_gt ? total : flr_d;
  const double den_s = scat_gt ? scat : flr_d;

  j_tau[idx] = d_total;
#ifdef AD_SINGLE
  // the same form as the adjoint's
  j_ssa[idx] = tot_gt ? ((wl_s - wi_s) / total) * ((itau * d_ltau - ltau * d_itau) / total)
                            + (ltau / total) * d_wl + (itau / total) * d_wi
                      : d_scat / flr_d;
  j_asym[idx] = scat_gt ? ((gl_s - gi_s) / scat) * ((iscat * d_lscat - lscat * d_iscat) / scat)
                              + (lscat / scat) * d_gl + (iscat / scat) * d_gi
                        : d_gscat / flr_d;
  return;
#endif
  j_ssa[idx] = d_scat / den_t - (tot_gt ? scat * d_total / (den_t * den_t) : 0.0);
  j_asym[idx] = d_gscat / den_s - (scat_gt ? gscat * d_scat / (den_s * den_s) : 0.0);
}

// ============================================================================
// 2. rrtmgp_prepare_sw_inputs (deterministic BWD)
// ============================================================================
extern "C" __global__ void rrtmgp_prepare_sw_inputs_bwd(
    const double* cot_albedo_gpt, const double* cot_inc_gpt, const double* cot_mu0,
    double* g_albedo, double* g_solar, double* g_mu,
    int ncol, int ngpt, int nlay) {
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < ncol) {
    if (g_albedo && cot_albedo_gpt) {
      double s = 0.0;
      const double* row = cot_albedo_gpt + idx * ngpt;
      for (int g = 0; g < ngpt; ++g) s += row[g];
      g_albedo[idx] += s;
    }
    if (g_mu && cot_mu0) {
      double s = 0.0;
      const double* row = cot_mu0 + idx * nlay;
      for (int k = 0; k < nlay; ++k) s += row[k];
      g_mu[idx] += s;
    }
  }
  if (idx < ngpt && g_solar && cot_inc_gpt) {
    double s = 0.0;
    for (int c = 0; c < ncol; ++c) s += cot_inc_gpt[c * ngpt + idx];
    g_solar[idx] += s;
  }
}

// ============================================================================
// 3. rrtmgp_interpolation_prepass (BWD + JVP)
// ============================================================================
extern "C" __global__ void rrtmgp_interpolation_prepass_bwd(
    const float* play, const float* press_ref, const float* temp_ref,
    const double* cot_ftemp, const double* cot_fpress,
    double* g_play, double* g_tlay,
    int ncell, int ntemp, int npres) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncell) return;
  const double dtemp = ((double)temp_ref[ntemp - 1] - (double)temp_ref[0]) / (double)(ntemp - 1);
  const double dpress = (log((double)press_ref[npres - 1]) - log((double)press_ref[0])) / (double)(npres - 1);
  if (g_play && cot_fpress) {
    g_play[cell] += cot_fpress[cell] / ((double)play[cell] * dpress);
  }
  if (g_tlay && cot_ftemp) {
    g_tlay[cell] += cot_ftemp[cell] / dtemp;
  }
}

extern "C" __global__ void rrtmgp_interpolation_prepass_jvp(
    const float* play, const float* press_ref, const float* temp_ref,
    const double* d_play, const double* d_tlay,
    double* j_ftemp, double* j_fpress,
    int ncell, int ntemp, int npres) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncell) return;
  const double dtemp = ((double)temp_ref[ntemp - 1] - (double)temp_ref[0]) / (double)(ntemp - 1);
  const double dpress = (log((double)press_ref[npres - 1]) - log((double)press_ref[0])) / (double)(npres - 1);
  j_ftemp[cell] = (d_tlay ? d_tlay[cell] : 0.0) / dtemp;
  j_fpress[cell] = (d_play ? d_play[cell] : 0.0) / ((double)play[cell] * dpress);
}

// ============================================================================
// 4. rrtmgp_gas_vmr_fill (BWD + JVP)
// ============================================================================
extern "C" __global__ void rrtmgp_gas_vmr_fill_bwd(
    const int* trace_index, const double* cot_vmr,
    double* g_qv, double* g_o3,
    float h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncells) return;
  bool h2o_ok = (h2o_index >= 0 && h2o_index < nslot && h2o_index != o3_index);
  bool o3_ok = (o3_index >= 0 && o3_index < nslot);
  for (int t = 0; t < ntrace; ++t) {
    if (trace_index[t] == h2o_index) h2o_ok = false;
    if (trace_index[t] == o3_index) o3_ok = false;
  }
  const long long base = (long long)cell * nslot;
  if (h2o_ok && g_qv) g_qv[cell] += cot_vmr[base + h2o_index] * (double)h2o_scale;
  if (o3_ok && g_o3) g_o3[cell] += cot_vmr[base + o3_index];
}

extern "C" __global__ void rrtmgp_gas_vmr_fill_jvp(
    const int* trace_index, const double* d_qv, const double* d_o3,
    double* j_vmr,
    float h2o_scale, int h2o_index, int o3_index,
    int ntrace, int ncells, int nslot) {
  const long long idx = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= (long long)ncells * nslot) return;
  const int cell = (int)(idx / nslot);
  const int slot = (int)(idx % nslot);
  double val = 0.0;
  if (slot == h2o_index) val = (d_qv ? d_qv[cell] : 0.0) * (double)h2o_scale;
  if (slot == o3_index) val = (d_o3 ? d_o3[cell] : 0.0);
  for (int t = 0; t < ntrace; ++t) {
    if (slot == trace_index[t]) val = 0.0;
  }
  j_vmr[idx] = val;
}

// ============================================================================
// 5. rrtmgp_gas_optics (Deterministic 2-stage BWD + exact JVP)
//    Stage 1: 1 thread per cell, loops gpt = 0..ngpt-1 in ascending order.
//             Writes disjoint g_play, g_tlay, g_vmr, g_ftemp, g_fpress, tmp_gdp.
//    Stage 2: 1 thread per (col, lev), gathers tmp_gdp into g_plev.
//    ZERO atomicAdd -> bitwise repeatable!
// ============================================================================
__device__ __forceinline__ int gas_km_idx(
    int jt, int je, int jp, int g, int neta, int npressk, int ngpt) {
  return (((jt * neta + je) * npressk + jp) * ngpt + g);
}
__device__ __forceinline__ int gas_k2_idx(
    int jt, int je, int k, int neta, int nk) {
  return ((jt * neta + je) * nk + k);
}

extern "C" __global__ void rrtmgp_gas_optics_bwd_cells(
    const float* play, const float* plev, const float* tlay,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* kmajor,
    const float* kminor_lower, const float* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const float* rayleigh,
    const double* cot_tau, const double* cot_ssa,
    double* g_play, double* tmp_gdp, double* g_tlay,
    double* g_vmr, double* g_ftemp, double* g_fpress,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncol * nlay) return;
  const int col = cell / nlay;
  const int lay = cell - col * nlay;
  const int npressk = npres + 1;

  const double avogad = 6.02214076e23;
  const double m_dry = 0.028964;
  const double m_h2o = 0.018016;
  const double grav = 9.80665;

  const double p = (double)play[cell];
  const double t = (double)tlay[cell];
  const float* v = vmr + cell * (ngas + 1);
  const double h2o_vmr = (double)v[idx_h2o];
  const double fact_dry = 1.0 / (1.0 + h2o_vmr);
  const double m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
  const double plev_diff = (double)plev[col * (nlay + 1) + lay + 1]
                         - (double)plev[col * (nlay + 1) + lay];
  const double dp = fabs(plev_diff);
  const double sgn_dp = (plev_diff >= 0.0) ? 1.0 : -1.0;
  const double col_dry = dp * avogad * fact_dry / (10000.0 * m_air * grav);

  const int iatm = iatm_meta[cell];
  const int jt = jt_meta[cell];
  const int jp = jp_meta[cell];
  const double ftemp = (double)ftemp_meta[cell];
  const double fpress = (double)fpress_meta[cell];

  const int nk = (iatm == 0) ? nk_lower : nk_upper;
  const float* kminor = (iatm == 0) ? kminor_lower : kminor_upper;
  const int* limits = (iatm == 0) ? minor_limits_lower : minor_limits_upper;
  const unsigned char* density = (iatm == 0) ? density_lower : density_upper;
  const unsigned char* complement = (iatm == 0) ? complement_lower : complement_upper;
  const int* idx_minor = (iatm == 0) ? idx_minor_lower : idx_minor_upper;
  const int* idx_scaling = (iatm == 0) ? idx_scaling_lower : idx_scaling_upper;
  const int* starts = (iatm == 0) ? kminor_start_lower : kminor_start_upper;
  const int* mstart = (iatm == 0) ? minor_gpt_start_lower : minor_gpt_start_upper;
  const int* mlist = (iatm == 0) ? minor_gpt_list_lower : minor_gpt_list_upper;
  const int nminor = (iatm == 0) ? nminor_lower : nminor_upper;

  // Precompute per-minor scaling values and zero their adjoints (nminor <= 60)
  double scaling_arr[64];
  double bar_scaling[64];
  for (int mm = 0; mm < nminor; ++mm) {
    const int im = idx_minor[mm];
    double s = (im == 0) ? col_dry : (double)v[im] * col_dry;
    if (density[mm]) {
      s *= 0.01 * p / t;
      const int iscale = idx_scaling[mm];
      if (iscale > 0) {
        const double special = (double)v[iscale] / (1.0 + h2o_vmr);
        s *= complement[mm] ? (1.0 - special) : special;
      }
    }
    scaling_arr[mm] = s;
    bar_scaling[mm] = 0.0;
  }

  // Precompute per-(flavor, itemp) weights (nflav <= 16 -> max 32 entries)
  double fl_cmix[32], fl_fm0[32], fl_fm1[32], fl_feta[32], fl_ratio[32];
  int fl_je[32];
  unsigned char fl_eta_act[32];
  double bar_fl_cmix[32], bar_fl_fm0[32], bar_fl_fm1[32];

  for (int f = 0; f < nflav * 2; ++f) {
    const int iflav = f / 2;
    const int itemp = f % 2;
    const int gas1 = flavor[iflav * 2];
    const int gas2 = flavor[iflav * 2 + 1];
    const int jtr = jt + itemp;
    const double ratio = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                       / (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
    const double col1 = (gas1 == 0) ? col_dry : (double)v[gas1] * col_dry;
    const double col2 = (gas2 == 0) ? col_dry : (double)v[gas2] * col_dry;
    const double cmix = col1 + ratio * col2;
    const bool act = ((float)cmix > 2.0f * RRTMGP_TINY_F);
    const double eta = act ? (col1 / cmix) : 0.5;
    const double loceta = eta * (double)(neta - 1);
    const float loceta_f = (float)eta * (float)(neta - 1);
    const int je = min((int)loceta_f, neta - 2);
    const double feta = loceta - (double)truncf(loceta_f);
    const double wt = (itemp == 0) ? (1.0 - ftemp) : ftemp;
    fl_cmix[f] = cmix;
    fl_je[f] = je;
    fl_feta[f] = feta;
    fl_fm0[f] = (1.0 - feta) * wt;
    fl_fm1[f] = feta * wt;
    fl_ratio[f] = ratio;
    fl_eta_act[f] = act ? 1 : 0;
    bar_fl_cmix[f] = 0.0;
    bar_fl_fm0[f] = 0.0;
    bar_fl_fm1[f] = 0.0;
  }

  double bar_fpress = 0.0;
  double bar_col_dry = 0.0;
  double bar_h2o_extra = 0.0;

  for (int gpt = 0; gpt < ngpt; ++gpt) {
    const int out = cell * ngpt + gpt;
    const double b_tau = cot_tau ? cot_tau[out] : 0.0;
    const double b_ssa = (is_sw && cot_ssa) ? cot_ssa[out] : 0.0;
    if (b_tau == 0.0 && b_ssa == 0.0) continue;

    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int f0 = iflav * 2;
    const int f1 = iflav * 2 + 1;
    const int je0 = fl_je[f0], je1 = fl_je[f1];
    const double fm00 = fl_fm0[f0], fm10 = fl_fm1[f0];
    const double fm01 = fl_fm0[f1], fm11 = fl_fm1[f1];

    // Forward for tau_abs (needed if is_sw && b_ssa != 0, and M0/M1 needed always)
    double M[2];
    double K00[2], K10[2], K01[2], K11[2];
    for (int itemp = 0; itemp < 2; ++itemp) {
      const int jtr = jt + itemp;
      const int jev = (itemp == 0) ? je0 : je1;
      const double f0v = (itemp == 0) ? fm00 : fm01;
      const double f1v = (itemp == 0) ? fm10 : fm11;
      K00[itemp] = (double)kmajor[gas_km_idx(jtr, jev,     jp,     gpt, neta, npressk, ngpt)];
      K10[itemp] = (double)kmajor[gas_km_idx(jtr, jev + 1, jp,     gpt, neta, npressk, ngpt)];
      K01[itemp] = (double)kmajor[gas_km_idx(jtr, jev,     jp + 1, gpt, neta, npressk, ngpt)];
      K11[itemp] = (double)kmajor[gas_km_idx(jtr, jev + 1, jp + 1, gpt, neta, npressk, ngpt)];
      M[itemp] = (1.0 - fpress) * (f0v * K00[itemp] + f1v * K10[itemp])
               + fpress * (f0v * K01[itemp] + f1v * K11[itemp]);
    }

    double bar_tau_abs = b_tau;
    if (is_sw) {
      double tau_abs = fl_cmix[f0] * M[0] + fl_cmix[f1] * M[1];
      const int q_end = mstart[gpt + 1];
      for (int q = mstart[gpt]; q < q_end; ++q) {
        const int m = mlist[q];
        const int kk = starts[m] + (gpt - limits[m * 2]);
        const double kval =
            fm00 * (double)kminor[gas_k2_idx(jt,     je0,     kk, neta, nk)]
          + fm10 * (double)kminor[gas_k2_idx(jt,     je0 + 1, kk, neta, nk)]
          + fm01 * (double)kminor[gas_k2_idx(jt + 1, je1,     kk, neta, nk)]
          + fm11 * (double)kminor[gas_k2_idx(jt + 1, je1 + 1, kk, neta, nk)];
        tau_abs += scaling_arr[m] * kval;
      }
      const float* kr = rayleigh + iatm * ntemp * neta * ngpt;
      const double kr00 = (double)kr[(jt     * neta + je0)     * ngpt + gpt];
      const double kr10 = (double)kr[(jt     * neta + je0 + 1) * ngpt + gpt];
      const double kr01 = (double)kr[((jt+1) * neta + je1)     * ngpt + gpt];
      const double kr11 = (double)kr[((jt+1) * neta + je1 + 1) * ngpt + gpt];
      const double ray_k = fm00 * kr00 + fm10 * kr10 + fm01 * kr01 + fm11 * kr11;
      const double tau_ray = ray_k * col_dry * (1.0 + h2o_vmr);
      const double total = tau_abs + tau_ray;
      const float flr_f = 3.0f * RRTMGP_TINY_F;
      const bool tot_gt = ((float)total > flr_f);
      const double den = tot_gt ? total : (3.0 * RRTMGP_TINY_D);

#ifdef AD_SINGLE
      const double bar_total = b_tau - (tot_gt ? (b_ssa / den) * (tau_ray / den) : 0.0);
#else
      const double bar_total = b_tau - (tot_gt ? b_ssa * tau_ray / (den * den) : 0.0);
#endif
      bar_tau_abs = bar_total;
      const double bar_tau_ray = bar_total + b_ssa / den;
      const double bar_ray_k = bar_tau_ray * col_dry * (1.0 + h2o_vmr);
      bar_col_dry += bar_tau_ray * ray_k * (1.0 + h2o_vmr);
      bar_h2o_extra += bar_tau_ray * ray_k * col_dry;
      bar_fl_fm0[f0] += bar_ray_k * kr00;
      bar_fl_fm1[f0] += bar_ray_k * kr10;
      bar_fl_fm0[f1] += bar_ray_k * kr01;
      bar_fl_fm1[f1] += bar_ray_k * kr11;
    }

    // Major reverse
    for (int itemp = 0; itemp < 2; ++itemp) {
      const int fi = iflav * 2 + itemp;
      const double f0v = (itemp == 0) ? fm00 : fm01;
      const double f1v = (itemp == 0) ? fm10 : fm11;
      bar_fl_cmix[fi] += bar_tau_abs * M[itemp];
      const double bar_M = bar_tau_abs * fl_cmix[fi];
      bar_fpress += bar_M * ((f0v * K01[itemp] + f1v * K11[itemp])
                           - (f0v * K00[itemp] + f1v * K10[itemp]));
      bar_fl_fm0[fi] += bar_M * ((1.0 - fpress) * K00[itemp] + fpress * K01[itemp]);
      bar_fl_fm1[fi] += bar_M * ((1.0 - fpress) * K10[itemp] + fpress * K11[itemp]);
    }

    // Minor reverse
    const int q_end = mstart[gpt + 1];
    for (int q = mstart[gpt]; q < q_end; ++q) {
      const int m = mlist[q];
      const int kk = starts[m] + (gpt - limits[m * 2]);
      const double km00 = (double)kminor[gas_k2_idx(jt,     je0,     kk, neta, nk)];
      const double km10 = (double)kminor[gas_k2_idx(jt,     je0 + 1, kk, neta, nk)];
      const double km01 = (double)kminor[gas_k2_idx(jt + 1, je1,     kk, neta, nk)];
      const double km11 = (double)kminor[gas_k2_idx(jt + 1, je1 + 1, kk, neta, nk)];
      const double kval = fm00 * km00 + fm10 * km10 + fm01 * km01 + fm11 * km11;
      bar_scaling[m] += bar_tau_abs * kval;
      const double bsc = bar_tau_abs * scaling_arr[m];
      bar_fl_fm0[f0] += bsc * km00;
      bar_fl_fm1[f0] += bsc * km10;
      bar_fl_fm0[f1] += bsc * km01;
      bar_fl_fm1[f1] += bsc * km11;
    }
  }

  // Accumulate per-gas vmr gradients locally (ngas + 1 <= 24)
  double bar_v[32];
  for (int g = 0; g <= ngas; ++g) bar_v[g] = 0.0;
  bar_v[idx_h2o] += bar_h2o_extra;

  double bar_ftemp = 0.0;
  for (int f = 0; f < nflav * 2; ++f) {
    const int iflav = f / 2;
    const int itemp = f % 2;
    const int gas1 = flavor[iflav * 2];
    const int gas2 = flavor[iflav * 2 + 1];
    const double bcmix = bar_fl_cmix[f];
    const double bfm0 = bar_fl_fm0[f];
    const double bfm1 = bar_fl_fm1[f];
    if (bcmix == 0.0 && bfm0 == 0.0 && bfm1 == 0.0) continue;

    const double feta = fl_feta[f];
    const double wt = (itemp == 0) ? (1.0 - ftemp) : ftemp;
    const double bar_feta = (-bfm0 + bfm1) * wt;
    const double bar_wt = bfm0 * (1.0 - feta) + bfm1 * feta;
    bar_ftemp += (itemp == 0) ? -bar_wt : bar_wt;

    const double bar_eta = bar_feta * (double)(neta - 1);
    const double cmix = fl_cmix[f];
    const double ratio = fl_ratio[f];
    const double col1 = (gas1 == 0) ? col_dry : (double)v[gas1] * col_dry;
    double bar_col1 = bcmix;
    double bar_col2 = bcmix * ratio;
#ifdef AD_SINGLE
    // Single precision.  cmix is about 1e24 molecules per cm2 and its square has no single-precision value.  The
    // binary mixing fraction eta = col1 / cmix does not depend on the dry column (both columns scale with it), so
    // its share goes to the two gases alone; summed through bar_col_dry the two parts only cancel in double.
    if (fl_eta_act[f]) {
      const double col2 = (gas2 == 0) ? col_dry : (double)v[gas2] * col_dry;
      const double be = bar_eta / cmix;
      if (gas1 != 0) bar_v[gas1] += be * (ratio * col2 / cmix) * col_dry;
      if (gas2 != 0) bar_v[gas2] += -be * (col1 / cmix) * ratio * col_dry;
    }
    if (false) {
#else
    if (fl_eta_act[f]) {
#endif
      const double bc_from_eta = -bar_eta * col1 / (cmix * cmix);
      bar_col1 += bar_eta / cmix + bc_from_eta;
      bar_col2 += bc_from_eta * ratio;
    }
    if (gas1 == 0) {
      bar_col_dry += bar_col1;
    } else {
      bar_col_dry += bar_col1 * (double)v[gas1];
      bar_v[gas1] += bar_col1 * col_dry;
    }
    if (gas2 == 0) {
      bar_col_dry += bar_col2;
    } else {
      bar_col_dry += bar_col2 * (double)v[gas2];
      bar_v[gas2] += bar_col2 * col_dry;
    }
  }

  // Backprop bar_scaling[mm]
  double bar_p = 0.0;
  double bar_t = 0.0;
  for (int mm = 0; mm < nminor; ++mm) {
    double bs = bar_scaling[mm];
    if (bs == 0.0) continue;
    const int im = idx_minor[mm];
    const double s0 = (im == 0) ? col_dry : (double)v[im] * col_dry;
    if (density[mm]) {
      const double dens_fac = 0.01 * p / t;
      const double s1 = s0 * dens_fac;
      const int iscale = idx_scaling[mm];
      if (iscale > 0) {
        const double special = (double)v[iscale] / (1.0 + h2o_vmr);
        const double fac = complement[mm] ? (1.0 - special) : special;
        const double bar_fac = bs * s1;
        const double bar_spec = complement[mm] ? -bar_fac : bar_fac;
        bar_v[iscale] += bar_spec / (1.0 + h2o_vmr);
        bar_v[idx_h2o] -= bar_spec * special / (1.0 + h2o_vmr);
        bs *= fac;
      }
      bar_p += bs * s0 * (0.01 / t);
      bar_t -= bs * s1 / t;
      bs *= dens_fac;
    }
    if (im == 0) {
      bar_col_dry += bs;
    } else {
      bar_col_dry += bs * (double)v[im];
      bar_v[im] += bs * col_dry;
    }
  }

  // Backprop bar_col_dry to dp and h2o_vmr
  const double bar_dp = (dp > 0.0) ? (bar_col_dry * col_dry / dp) : 0.0;
  bar_v[idx_h2o] -= bar_col_dry * col_dry * m_h2o / (m_dry + m_h2o * h2o_vmr);

  if (g_play) g_play[cell] += bar_p;
  if (tmp_gdp) tmp_gdp[cell] = bar_dp * sgn_dp;
  if (g_tlay) g_tlay[cell] += bar_t;
  if (g_ftemp) g_ftemp[cell] += bar_ftemp;
  if (g_fpress) g_fpress[cell] += bar_fpress;
  if (g_vmr) {
    double* gv = g_vmr + cell * (ngas + 1);
    for (int g = 0; g <= ngas; ++g) gv[g] += bar_v[g];
  }
}

extern "C" __global__ void rrtmgp_gas_optics_bwd_plev(
    const double* tmp_gdp, double* g_plev, int ncol, int nlay) {
  const int nlev = nlay + 1;
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= ncol * nlev) return;
  const int col = idx / nlev;
  const int lev = idx - col * nlev;
  double acc = 0.0;
  if (lev < nlay) acc -= tmp_gdp[col * nlay + lev];
  if (lev > 0)    acc += tmp_gdp[col * nlay + lev - 1];
  g_plev[idx] += acc;
}

extern "C" __global__ void rrtmgp_gas_optics_jvp(
    const float* play, const float* plev, const float* tlay,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* kmajor,
    const float* kminor_lower, const float* kminor_upper,
    const int* minor_limits_lower, const int* minor_limits_upper,
    const unsigned char* density_lower, const unsigned char* density_upper,
    const unsigned char* complement_lower, const unsigned char* complement_upper,
    const int* idx_minor_lower, const int* idx_minor_upper,
    const int* idx_scaling_lower, const int* idx_scaling_upper,
    const int* kminor_start_lower, const int* kminor_start_upper,
    const int* minor_gpt_start_lower, const int* minor_gpt_list_lower,
    const int* minor_gpt_start_upper, const int* minor_gpt_list_upper,
    const float* rayleigh,
    const double* d_play, const double* d_plev, const double* d_tlay,
    const double* d_vmr, const double* d_ftemp, const double* d_fpress,
    double* j_tau, double* j_ssa,
    int ncol, int nlay, int ngas, int nflav, int ngpt,
    int ntemp, int npres, int neta,
    int nk_lower, int nk_upper, int idx_h2o, int is_sw,
    int nminor_lower, int nminor_upper) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncol * nlay) return;
  const int col = cell / nlay;
  const int lay = cell - col * nlay;
  const int npressk = npres + 1;

  const double avogad = 6.02214076e23;
  const double m_dry = 0.028964;
  const double m_h2o = 0.018016;
  const double grav = 9.80665;

  const double p = (double)play[cell];
  const double dp_in = d_play ? d_play[cell] : 0.0;
  const double t = (double)tlay[cell];
  const double dt_in = d_tlay ? d_tlay[cell] : 0.0;
  const float* v = vmr + cell * (ngas + 1);
  const double* dv = d_vmr ? (d_vmr + cell * (ngas + 1)) : nullptr;
  const double h2o_vmr = (double)v[idx_h2o];
  const double dh2o = dv ? dv[idx_h2o] : 0.0;

  const double fact_dry = 1.0 / (1.0 + h2o_vmr);
  const double m_air = (m_dry + m_h2o * h2o_vmr) * fact_dry;
  const double plev_diff = (double)plev[col * (nlay + 1) + lay + 1]
                         - (double)plev[col * (nlay + 1) + lay];
  const double dplev_diff = d_plev ? (d_plev[col * (nlay + 1) + lay + 1]
                                    - d_plev[col * (nlay + 1) + lay]) : 0.0;
  const double dp = fabs(plev_diff);
  const double sgn_dp = (plev_diff >= 0.0) ? 1.0 : -1.0;
  const double d_dp = sgn_dp * dplev_diff;
  const double col_dry = dp * avogad * fact_dry / (10000.0 * m_air * grav);
  const double d_col_dry = (dp > 0.0 ? (col_dry / dp) * d_dp : 0.0)
                         - col_dry * (m_h2o / (m_dry + m_h2o * h2o_vmr)) * dh2o;

  const int iatm = iatm_meta[cell];
  const int jt = jt_meta[cell];
  const int jp = jp_meta[cell];
  const double ftemp = (double)ftemp_meta[cell];
  const double dftemp = d_ftemp ? d_ftemp[cell] : 0.0;
  const double fpress = (double)fpress_meta[cell];
  const double dfpress = d_fpress ? d_fpress[cell] : 0.0;

  const int nk = (iatm == 0) ? nk_lower : nk_upper;
  const float* kminor = (iatm == 0) ? kminor_lower : kminor_upper;
  const int* limits = (iatm == 0) ? minor_limits_lower : minor_limits_upper;
  const unsigned char* density = (iatm == 0) ? density_lower : density_upper;
  const unsigned char* complement = (iatm == 0) ? complement_lower : complement_upper;
  const int* idx_minor = (iatm == 0) ? idx_minor_lower : idx_minor_upper;
  const int* idx_scaling = (iatm == 0) ? idx_scaling_lower : idx_scaling_upper;
  const int* starts = (iatm == 0) ? kminor_start_lower : kminor_start_upper;
  const int* mstart = (iatm == 0) ? minor_gpt_start_lower : minor_gpt_start_upper;
  const int* mlist = (iatm == 0) ? minor_gpt_list_lower : minor_gpt_list_upper;
  const int nminor = (iatm == 0) ? nminor_lower : nminor_upper;

  double sc_v[64], sc_d[64];
  for (int mm = 0; mm < nminor; ++mm) {
    const int im = idx_minor[mm];
    double s = (im == 0) ? col_dry : (double)v[im] * col_dry;
    double ds = (im == 0) ? d_col_dry : ((dv ? dv[im] : 0.0) * col_dry + (double)v[im] * d_col_dry);
    if (density[mm]) {
      const double dfac = 0.01 * p / t;
      const double ddfac = 0.01 * (dp_in / t - p * dt_in / (t * t));
      ds = ds * dfac + s * ddfac;
      s *= dfac;
      const int iscale = idx_scaling[mm];
      if (iscale > 0) {
        const double special = (double)v[iscale] / (1.0 + h2o_vmr);
        const double dspec = ((dv ? dv[iscale] : 0.0) - special * dh2o) / (1.0 + h2o_vmr);
        const double fac = complement[mm] ? (1.0 - special) : special;
        const double dfac2 = complement[mm] ? -dspec : dspec;
        ds = ds * fac + s * dfac2;
        s *= fac;
      }
    }
    sc_v[mm] = s;
    sc_d[mm] = ds;
  }

  double fl_cmix[32], fl_dcmix[32], fl_fm0[32], fl_dfm0[32], fl_fm1[32], fl_dfm1[32];
  int fl_je[32];
  for (int f = 0; f < nflav * 2; ++f) {
    const int iflav = f / 2;
    const int itemp = f % 2;
    const int gas1 = flavor[iflav * 2];
    const int gas2 = flavor[iflav * 2 + 1];
    const int jtr = jt + itemp;
    const double ratio = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                       / (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
    const double col1 = (gas1 == 0) ? col_dry : (double)v[gas1] * col_dry;
    const double dcol1 = (gas1 == 0) ? d_col_dry : ((dv ? dv[gas1] : 0.0) * col_dry + (double)v[gas1] * d_col_dry);
    const double col2 = (gas2 == 0) ? col_dry : (double)v[gas2] * col_dry;
    const double dcol2 = (gas2 == 0) ? d_col_dry : ((dv ? dv[gas2] : 0.0) * col_dry + (double)v[gas2] * d_col_dry);
    const double cmix = col1 + ratio * col2;
    const double dcmix = dcol1 + ratio * dcol2;
    const bool act = ((float)cmix > 2.0f * RRTMGP_TINY_F);
    const double eta = act ? (col1 / cmix) : 0.5;
#ifdef AD_SINGLE
    // eta does not depend on the dry column: the gases' own tangents alone (as in the adjoint above)
    const double own1 = (gas1 == 0) ? 0.0 : (dv ? dv[gas1] : 0.0) * col_dry;
    const double own2 = (gas2 == 0) ? 0.0 : (dv ? dv[gas2] : 0.0) * col_dry;
    const double deta = act ? ((ratio * col2 / cmix) * (own1 / cmix) - (col1 / cmix) * ratio * (own2 / cmix)) : 0.0;
#else
    const double deta = act ? ((dcol1 * cmix - col1 * dcmix) / (cmix * cmix)) : 0.0;
#endif
    const double loceta = eta * (double)(neta - 1);
    const float loceta_f = (float)eta * (float)(neta - 1);
    const int je = min((int)loceta_f, neta - 2);
    const double feta = loceta - (double)truncf(loceta_f);
    const double dfeta = deta * (double)(neta - 1);
    const double wt = (itemp == 0) ? (1.0 - ftemp) : ftemp;
    const double dwt = (itemp == 0) ? -dftemp : dftemp;
    fl_cmix[f] = cmix;
    fl_dcmix[f] = dcmix;
    fl_je[f] = je;
    fl_fm0[f] = (1.0 - feta) * wt;
    fl_dfm0[f] = -dfeta * wt + (1.0 - feta) * dwt;
    fl_fm1[f] = feta * wt;
    fl_dfm1[f] = dfeta * wt + feta * dwt;
  }

  for (int gpt = 0; gpt < ngpt; ++gpt) {
    const int iflav = gpoint_flavor[iatm * ngpt + gpt];
    const int f0 = iflav * 2;
    const int f1 = iflav * 2 + 1;
    const int je0 = fl_je[f0], je1 = fl_je[f1];

    double tau_abs = 0.0, d_tau_abs = 0.0;
    for (int itemp = 0; itemp < 2; ++itemp) {
      const int fi = iflav * 2 + itemp;
      const int jtr = jt + itemp;
      const int jev = fl_je[fi];
      const double K00 = (double)kmajor[gas_km_idx(jtr, jev,     jp,     gpt, neta, npressk, ngpt)];
      const double K10 = (double)kmajor[gas_km_idx(jtr, jev + 1, jp,     gpt, neta, npressk, ngpt)];
      const double K01 = (double)kmajor[gas_km_idx(jtr, jev,     jp + 1, gpt, neta, npressk, ngpt)];
      const double K11 = (double)kmajor[gas_km_idx(jtr, jev + 1, jp + 1, gpt, neta, npressk, ngpt)];
      const double A = fl_fm0[fi] * K00 + fl_fm1[fi] * K10;
      const double dA = fl_dfm0[fi] * K00 + fl_dfm1[fi] * K10;
      const double B = fl_fm0[fi] * K01 + fl_fm1[fi] * K11;
      const double dB = fl_dfm0[fi] * K01 + fl_dfm1[fi] * K11;
      const double M = (1.0 - fpress) * A + fpress * B;
      const double dM = -dfpress * A + (1.0 - fpress) * dA + dfpress * B + fpress * dB;
      tau_abs += fl_cmix[fi] * M;
      d_tau_abs += fl_dcmix[fi] * M + fl_cmix[fi] * dM;
    }

    const int q_end = mstart[gpt + 1];
    for (int q = mstart[gpt]; q < q_end; ++q) {
      const int m = mlist[q];
      const int kk = starts[m] + (gpt - limits[m * 2]);
      const double km00 = (double)kminor[gas_k2_idx(jt,     je0,     kk, neta, nk)];
      const double km10 = (double)kminor[gas_k2_idx(jt,     je0 + 1, kk, neta, nk)];
      const double km01 = (double)kminor[gas_k2_idx(jt + 1, je1,     kk, neta, nk)];
      const double km11 = (double)kminor[gas_k2_idx(jt + 1, je1 + 1, kk, neta, nk)];
      const double kval = fl_fm0[f0] * km00 + fl_fm1[f0] * km10 + fl_fm0[f1] * km01 + fl_fm1[f1] * km11;
      const double dkval = fl_dfm0[f0] * km00 + fl_dfm1[f0] * km10 + fl_dfm0[f1] * km01 + fl_dfm1[f1] * km11;
      tau_abs += sc_v[m] * kval;
      d_tau_abs += sc_d[m] * kval + sc_v[m] * dkval;
    }

    const int out = cell * ngpt + gpt;
    if (is_sw) {
      const float* kr = rayleigh + iatm * ntemp * neta * ngpt;
      const double kr00 = (double)kr[(jt     * neta + je0)     * ngpt + gpt];
      const double kr10 = (double)kr[(jt     * neta + je0 + 1) * ngpt + gpt];
      const double kr01 = (double)kr[((jt+1) * neta + je1)     * ngpt + gpt];
      const double kr11 = (double)kr[((jt+1) * neta + je1 + 1) * ngpt + gpt];
      const double ray_k = fl_fm0[f0] * kr00 + fl_fm1[f0] * kr10 + fl_fm0[f1] * kr01 + fl_fm1[f1] * kr11;
      const double dray_k = fl_dfm0[f0] * kr00 + fl_dfm1[f0] * kr10 + fl_dfm0[f1] * kr01 + fl_dfm1[f1] * kr11;
      const double tau_ray = ray_k * col_dry * (1.0 + h2o_vmr);
      const double dtau_ray = dray_k * col_dry * (1.0 + h2o_vmr)
                            + ray_k * (d_col_dry * (1.0 + h2o_vmr) + col_dry * dh2o);
      const double total = tau_abs + tau_ray;
      const double dtotal = d_tau_abs + dtau_ray;
      const float flr_f = 3.0f * RRTMGP_TINY_F;
      const bool tot_gt = ((float)total > flr_f);
      const double den = tot_gt ? total : (3.0 * RRTMGP_TINY_D);
      j_tau[out] = dtotal;
#ifdef AD_SINGLE
      if (j_ssa) j_ssa[out] = dtau_ray / den - (tot_gt ? (tau_ray / den) * (dtotal / den) : 0.0);
#else
      if (j_ssa) j_ssa[out] = dtau_ray / den - (tot_gt ? tau_ray * dtotal / (den * den) : 0.0);
#endif
    } else {
      j_tau[out] = d_tau_abs;
    }
  }
}

// ============================================================================
// 6. rls_calc_coszen_hrang (Deterministic BWD + JVP)
// ============================================================================
extern "C" __global__ void rls_calc_coszen_hrang_bwd(
    long long n, const float* xlat, const float* xlon,
    float julian, float xtime, float gmt, float degrad, int solar_480,
    const float* declin_solcon,
    const double* cot_coszen, const double* cot_hrang,
    double* g_xlat, double* g_xlon, double* tmp_g_declin) {
  const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  const double declin = (double)declin_solcon[0];
  const double da = 6.2831853071795862 * ((double)julian - (solar_480 ? 0.5 : 1.0)) / 365.0;
  const double two_da = 2.0 * da;
  double eot = 0.000075 + 0.001868 * cos(da) - 0.032077 * sin(da)
             - 0.014615 * cos(two_da) - (solar_480 ? 0.040849 : 0.04089) * sin(two_da);
  eot *= 229.18;
  const double xt24 = fmod((double)xtime, 1440.0) + eot;
  const double tloctm = (double)gmt + xt24 / 60.0 + (double)xlon[i] / 15.0;
  const double hrang = 15.0 * (tloctm - 12.0) * (double)degrad;
  const double xxlat = (double)xlat[i] * (double)degrad;
  const double s_lat = sin(xxlat), c_lat = cos(xxlat);
  const double s_dec = sin(declin), c_dec = cos(declin);
  const double s_hr = sin(hrang), c_hr = cos(hrang);
  const double c_raw = s_lat * s_dec + c_lat * c_dec * c_hr;

  const double bc = (cot_coszen && c_raw > -1.0 && c_raw < 1.0) ? cot_coszen[i] : 0.0;
  const double bh = cot_hrang ? cot_hrang[i] : 0.0;

  const double b_hrang = bh - bc * c_lat * c_dec * s_hr;
  if (g_xlat) g_xlat[i] += bc * (double)degrad * (c_lat * s_dec - s_lat * c_dec * c_hr);
  if (g_xlon) g_xlon[i] += b_hrang * (double)degrad;
  if (tmp_g_declin) tmp_g_declin[i] = bc * (s_lat * c_dec - c_lat * s_dec * c_hr);
}

extern "C" __global__ void rls_calc_coszen_hrang_reduce_declin(
    long long n, const double* tmp_g_declin, double* g_declin_solcon) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  double s = 0.0;
  for (long long i = 0; i < n; ++i) s += tmp_g_declin[i];
  g_declin_solcon[0] += s;
}

extern "C" __global__ void rls_calc_coszen_hrang_jvp(
    long long n, const float* xlat, const float* xlon,
    float julian, float xtime, float gmt, float degrad, int solar_480,
    const float* declin_solcon,
    const double* d_xlat, const double* d_xlon, const double* d_declin_solcon,
    double* j_coszen, double* j_hrang) {
  const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n) return;
  const double declin = (double)declin_solcon[0];
  const double d_dec = d_declin_solcon ? d_declin_solcon[0] : 0.0;
  const double da = 6.2831853071795862 * ((double)julian - (solar_480 ? 0.5 : 1.0)) / 365.0;
  const double two_da = 2.0 * da;
  double eot = 0.000075 + 0.001868 * cos(da) - 0.032077 * sin(da)
             - 0.014615 * cos(two_da) - (solar_480 ? 0.040849 : 0.04089) * sin(two_da);
  eot *= 229.18;
  const double xt24 = fmod((double)xtime, 1440.0) + eot;
  const double tloctm = (double)gmt + xt24 / 60.0 + (double)xlon[i] / 15.0;
  const double hrang = 15.0 * (tloctm - 12.0) * (double)degrad;
  const double d_hrang = (d_xlon ? d_xlon[i] : 0.0) * (double)degrad;
  const double xxlat = (double)xlat[i] * (double)degrad;
  const double d_xxlat = (d_xlat ? d_xlat[i] : 0.0) * (double)degrad;
  const double s_lat = sin(xxlat), c_lat = cos(xxlat);
  const double s_dec = sin(declin), c_dec = cos(declin);
  const double s_hr = sin(hrang), c_hr = cos(hrang);
  const double c_raw = s_lat * s_dec + c_lat * c_dec * c_hr;
  const double d_c = (c_raw > -1.0 && c_raw < 1.0)
      ? (d_xxlat * (c_lat * s_dec - s_lat * c_dec * c_hr)
         + d_dec * (s_lat * c_dec - c_lat * s_dec * c_hr)
         - d_hrang * (c_lat * c_dec * s_hr))
      : 0.0;
  j_coszen[i] = d_c;
  j_hrang[i] = d_hrang;
}
