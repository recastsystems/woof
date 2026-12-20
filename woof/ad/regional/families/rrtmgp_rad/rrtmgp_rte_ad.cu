// SPDX-License-Identifier: Apache-2.0
// Derivative kernels written by hand from gpuwm's RTE+RRTMGP radiation kernels (rrtmgp_gas.cu, rrtmgp_cloud.cu, rrtmgp_rte.cu) and solar geometry.
// Lineage of the forward code: port of RTE+RRTMGP (BSD 3-Clause); the notice ships with this package as licenses/LICENSE-RTE-RRTMGP-BSD-3-Clause.txt.
// Deterministic GPU Reverse-Mode (VJP) & Forward-Mode (JVP)
// Adjoint Kernels for ArWen Regional (gpuwm) RTE+RRTMGP LW & SW Pair Solvers:
//   - rrtmgp_lw_noscat_pair (all-sky + clear-sky LW no-scattering + fused cloud + fused Planck)
//   - rrtmgp_sw_2stream_pair (all-sky + clear-sky SW Zdunkowski PIFM 2-stream + adding + fused cloud)
// ZERO atomicAdd: every reduction over g-points uses deterministic ascending-order gather in FP64.

// (NVRTC provides CUDA device math builtins without #include <math.h>)

#ifndef RRTMGP_MAX_LAYERS
#define RRTMGP_MAX_LAYERS 128
#endif

#define RRTMGP_TINY_F 1.17549435e-38f
#define RRTMGP_TINY_D 1.17549435e-38
#define RRTMGP_PI_D 3.14159265358979323846

// ============================================================================
// Compact N-component Dual<double> for exact single-pass Jacobian of small
// scalar physics subroutines (SW pair combine & SW PIFM layer optics).
// ============================================================================
template <int N>
struct DualN {
  double v;
  double d[N];

  __device__ __forceinline__ DualN() : v(0.0) {
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] = 0.0;
  }
  __device__ __forceinline__ DualN(double val) : v(val) {
    #pragma unroll
    for (int i = 0; i < N; ++i) d[i] = 0.0;
  }
  __device__ __forceinline__ static DualN var(double val, int idx) {
    DualN r(val);
    r.d[idx] = 1.0;
    return r;
  }
  __device__ __forceinline__ DualN operator-() const {
    DualN r;
    r.v = -v;
    #pragma unroll
    for (int i = 0; i < N; ++i) r.d[i] = -d[i];
    return r;
  }
};

template <int N>
__device__ __forceinline__ DualN<N> operator+(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r;
  r.v = a.v + b.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator+(const DualN<N>& a, double b) {
  DualN<N> r = a; r.v += b; return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator+(double a, const DualN<N>& b) {
  DualN<N> r = b; r.v += a; return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator-(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r;
  r.v = a.v - b.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator-(const DualN<N>& a, double b) {
  DualN<N> r = a; r.v -= b; return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator-(double a, const DualN<N>& b) {
  DualN<N> r;
  r.v = a - b.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = -b.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator*(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r;
  r.v = a.v * b.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator*(const DualN<N>& a, double b) {
  DualN<N> r;
  r.v = a.v * b;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b;
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator*(double a, const DualN<N>& b) {
  return b * a;
}
template <int N>
__device__ __forceinline__ DualN<N> operator/(const DualN<N>& a, const DualN<N>& b) {
  DualN<N> r;
  const double inv = 1.0 / b.v;
  r.v = a.v * inv;
#ifdef AD_SINGLE
  // a thin layer's optical depth squared has no single-precision value: no inv * inv
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
#else
  const double inv2 = inv * inv;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] * b.v - a.v * b.d[i]) * inv2;
#endif
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> operator/(double a, const DualN<N>& b) {
  DualN<N> r;
  const double inv = 1.0 / b.v;
  r.v = a * inv;
  const double scale = -r.v * inv;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = scale * b.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> dn_sqrt(const DualN<N>& a) {
  DualN<N> r;
  r.v = sqrt(a.v);
  const double w = (r.v > 0.0) ? (0.5 / r.v) : 0.0;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = w * a.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> dn_exp(const DualN<N>& a) {
  DualN<N> r;
  r.v = exp(a.v);
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = r.v * a.d[i];
  return r;
}
// 1 - exp(-a), to the last digit for a thin layer
template <int N>
__device__ __forceinline__ DualN<N> dn_one_minus_exp(const DualN<N>& a) {
  DualN<N> r;
  r.v = -expm1(-a.v);
  const double w = 1.0 - r.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = w * a.d[i];
  return r;
}
// (1 - exp(-z)) / z for z >= 0, 1 at z = 0.  Its derivative (exp(-z) - value) / z is a difference of two numbers
// near 1 when z is small; below 0.01 it is taken from its series, -1/2 + z/3 - z^2/8 + z^3/30 - z^4/144 (the next
// term, z^5/840, is below 2e-13 there).
template <int N>
__device__ __forceinline__ DualN<N> dn_one_minus_exp_over(const DualN<N>& z) {
  DualN<N> r;
  r.v = (z.v == 0.0) ? 1.0 : -expm1(-z.v) / z.v;
  const double s = (z.v < 0.01)
      ? -0.5 + z.v * (1.0 / 3.0 + z.v * (-0.125 + z.v * (1.0 / 30.0 - z.v * (1.0 / 144.0))))
      : (exp(-z.v) - r.v) / z.v;
  #pragma unroll
  for (int i = 0; i < N; ++i) r.d[i] = s * z.d[i];
  return r;
}
template <int N>
__device__ __forceinline__ DualN<N> dn_fmax(const DualN<N>& a, double b) {
  return (a.v >= b) ? a : DualN<N>(b);
}
template <int N>
__device__ __forceinline__ DualN<N> dn_fmin(const DualN<N>& a, const DualN<N>& b) {
  return (a.v <= b.v) ? a : b;
}

// ============================================================================
// Planck helpers matching rrtmgp_planck_staged_default.cuh / common_default.cuh
// ============================================================================
__device__ __forceinline__ int rte_pk_km_index(
    int jt, int je, int jp, int g, int neta, int npressk, int ngpt) {
  return (((jt * neta + je) * npressk + jp) * ngpt + g);
}

__device__ __forceinline__ void rte_pk_interp_vd(
    float t_f, int band, const float* table, int nplanck, int nband,
    double temp_min, double delta, double& val, double& dval_dt) {
  const float val_f = __fdiv_rn(__fsub_rn(t_f, (float)temp_min), (float)delta);
  int idx = (int)truncf(val_f);
  idx = max(0, min(nplanck - 2, idx));
  const double val_d = ((double)t_f - temp_min) / delta;
  const double frac = val_d - (double)truncf(val_f);
  const double lo = (double)table[idx * nband + band];
  const double hi = (double)table[(idx + 1) * nband + band];
  val = lo + frac * (hi - lo);
  dval_dt = (hi - lo) / delta;
}

__device__ __forceinline__ double rte_pk_fraction_val(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt, int ntemp,
    int npres, int neta,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* planck_fraction) {
  const int npressk = npres + 1;
  const int cell = col * nlay + lay;
  const int iatm = iatm_meta[cell];
  const int iflav = gpoint_flavor[iatm * ngpt + gpt];
  const int gas1 = flavor[iflav * 2], gas2 = flavor[iflav * 2 + 1];
  const int jt = jt_meta[cell];
  const int jp = jp_meta[cell];
  const double ft = (double)ftemp_meta[cell];
  const double fp = (double)fpress_meta[cell];
  double pf = 0.0;
  for (int itemp = 0; itemp < 2; ++itemp) {
    const int jtr = jt + itemp;
    const double ratio = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                       / (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
    const double a1 = (gas1 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas1];
    const double a2 = (gas2 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas2];
    const double mix = a1 + ratio * a2;
    const double eta = ((float)mix > 2.0f * RRTMGP_TINY_F) ? (a1 / mix) : 0.5;
    const double loce = eta * (double)(neta - 1);
    const float loce_f = (float)eta * (float)(neta - 1);
    const int je = min((int)loce_f, neta - 2);
    const double fe = loce - (double)truncf(loce_f);
    const double wt = (itemp == 0) ? (1.0 - ft) : ft;
    const double w00 = (1.0 - fp) * (1.0 - fe) * wt;
    const double w10 = (1.0 - fp) * fe * wt;
    const double w01 = fp * (1.0 - fe) * wt;
    const double w11 = fp * fe * wt;
    pf += w00 * (double)planck_fraction[rte_pk_km_index(jtr, je,     jp,     gpt, neta, npressk, ngpt)]
        + w10 * (double)planck_fraction[rte_pk_km_index(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)]
        + w01 * (double)planck_fraction[rte_pk_km_index(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)]
        + w11 * (double)planck_fraction[rte_pk_km_index(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];
  }
  return pf;
}

__device__ __forceinline__ void rte_pk_fraction_vd(
    int col, int lay, int gpt, int nlay, int ngas, int ngpt, int ntemp,
    int npres, int neta,
    const float* vmr, const int* iatm_meta, const int* jt_meta,
    const int* jp_meta, const float* ftemp_meta, const float* fpress_meta,
    const float* vmr_ref, const int* flavor, const int* gpoint_flavor,
    const float* planck_fraction,
    const double* d_vmr, const double* d_ftemp, const double* d_fpress,
    double& pf_out, double& dpf_out) {
  const int npressk = npres + 1;
  const int cell = col * nlay + lay;
  const int iatm = iatm_meta[cell];
  const int iflav = gpoint_flavor[iatm * ngpt + gpt];
  const int gas1 = flavor[iflav * 2], gas2 = flavor[iflav * 2 + 1];
  const int jt = jt_meta[cell];
  const int jp = jp_meta[cell];
  const double ft = (double)ftemp_meta[cell];
  const double fp = (double)fpress_meta[cell];
  const double dft = d_ftemp ? d_ftemp[cell] : 0.0;
  const double dfp = d_fpress ? d_fpress[cell] : 0.0;
  const double* dv = d_vmr ? (d_vmr + cell * (ngas + 1)) : nullptr;
  double pf = 0.0, dpf = 0.0;
  for (int itemp = 0; itemp < 2; ++itemp) {
    const int jtr = jt + itemp;
    const double ratio = (double)vmr_ref[(iatm * (ngas + 1) + gas1) * ntemp + jtr]
                       / (double)vmr_ref[(iatm * (ngas + 1) + gas2) * ntemp + jtr];
    const double a1 = (gas1 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas1];
    const double da1 = (gas1 == 0 || !dv) ? 0.0 : dv[gas1];
    const double a2 = (gas2 == 0) ? 1.0 : (double)vmr[cell * (ngas + 1) + gas2];
    const double da2 = (gas2 == 0 || !dv) ? 0.0 : dv[gas2];
    const double mix = a1 + ratio * a2;
    const double dmix = da1 + ratio * da2;
    const bool act = ((float)mix > 2.0f * RRTMGP_TINY_F);
    const double eta = act ? (a1 / mix) : 0.5;
    const double deta = act ? ((da1 * mix - a1 * dmix) / (mix * mix)) : 0.0;
    const double loce = eta * (double)(neta - 1);
    const float loce_f = (float)eta * (float)(neta - 1);
    const int je = min((int)loce_f, neta - 2);
    const double fe = loce - (double)truncf(loce_f);
    const double dfe = deta * (double)(neta - 1);
    const double wt = (itemp == 0) ? (1.0 - ft) : ft;
    const double dwt = (itemp == 0) ? -dft : dft;

    const double P00 = (double)planck_fraction[rte_pk_km_index(jtr, je,     jp,     gpt, neta, npressk, ngpt)];
    const double P10 = (double)planck_fraction[rte_pk_km_index(jtr, je + 1, jp,     gpt, neta, npressk, ngpt)];
    const double P01 = (double)planck_fraction[rte_pk_km_index(jtr, je,     jp + 1, gpt, neta, npressk, ngpt)];
    const double P11 = (double)planck_fraction[rte_pk_km_index(jtr, je + 1, jp + 1, gpt, neta, npressk, ngpt)];

    const double A = (1.0 - fe) * P00 + fe * P10;
    const double dA = dfe * (P10 - P00);
    const double B = (1.0 - fe) * P01 + fe * P11;
    const double dB = dfe * (P11 - P01);
    const double M = (1.0 - fp) * A + fp * B;
    const double dM = dfp * (B - A) + (1.0 - fp) * dA + fp * dB;
    pf += wt * M;
    dpf += dwt * M + wt * dM;
  }
  pf_out = pf;
  dpf_out = dpf;
}

// ============================================================================
// PART A: rrtmgp_lw_noscat_pair (Deterministic 3-Stage BWD + exact JVP)
// ============================================================================
__device__ __forceinline__ void lw_layer_terms(
    double tau_v, float tau_f, double d, float tau_thresh,
    double lays, double lo, double hi,
    double& tr, double& fact, double& dfact_dpath, double& inc, double& dec) {
  const float path_f = __fmul_rn(tau_f, (float)d);
  const double path = tau_v * d;
  tr = exp(-path);
  if (path_f > tau_thresh) {
    fact = (1.0 - tr) / path - tr;
    dfact_dpath = (tr * path - (1.0 - tr)) / (path * path) + tr;
  } else {
    fact = path * (0.5 + path * (-1.0 / 3.0 + 0.125 * path));
    dfact_dpath = 0.5 + path * (-2.0 / 3.0 + 0.375 * path);
  }
  const double omtr = 1.0 - tr;
  const double fact2 = 2.0 * fact;
  inc = omtr * hi + fact2 * (lays - hi);
  dec = omtr * lo + fact2 * (lays - lo);
}

// Stage 1: 1 thread per (col, gl), 0 <= gl < gpt_tile.
// Directly accumulates disjoint (col, lay, gpt) & (col, gpt) grads;
// writes per-(col, lay, gl) / (col, lev, gl) / (col, gl) temps for Stage 2/3.
extern "C" __global__ void rrtmgp_lw_noscat_pair_bwd_gpt(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis,
    const float* incident_flux,
    const double* cot_part_up, const double* cot_part_dn,
    const double* cot_clr_up, const double* cot_clr_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask,
    int fz_nband, int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev,
    const float* pk_tsfc, const float* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction,
    const float* pk_totplnk, int pk_ngas, int pk_ntemp, int pk_npres,
    int pk_neta, int pk_nband, int pk_nplanck, int pk_on,
    // Disjoint direct grad outputs (nullable)
    double* g_tau, double* g_lay_source, double* g_lev_source,
    double* g_sfc_source, double* g_sfc_emis, double* g_incident_flux,
    // Per-(col, *, gl) temp outputs for deterministic Stage 2/3 gather
    double* tmp_fz_tau, double* tmp_fz_ssa,
    double* tmp_tlay, double* tmp_tlev, double* tmp_tsfc, double* tmp_pfrac) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;

  const int nlev = nlay + 1;
  const int top = top_at_1 ? 0 : nlay;
  const int sfc = top_at_1 ? nlay : 0;
  const double d = 1.0 / 0.6096748751;
  const double pi = RRTMGP_PI_D;
  const float tau_thresh = sqrtf(sqrtf(0x1p-23f));

  const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;
  const double pk_t0 = pk_on ? (double)pk_temp_ref[0] : 0.0;
  const double pk_dpl = pk_on
      ? (((double)pk_temp_ref[pk_ntemp - 1] - (double)pk_temp_ref[0]) / (double)(pk_nplanck - 1))
      : 1.0;

  double pfrac[RRTMGP_MAX_LAYERS];
  double trans_a[RRTMGP_MAX_LAYERS], trans_c[RRTMGP_MAX_LAYERS];
  double fact_a[RRTMGP_MAX_LAYERS], dfact_a[RRTMGP_MAX_LAYERS];
  double fact_c[RRTMGP_MAX_LAYERS], dfact_c[RRTMGP_MAX_LAYERS];
  double src_up_a[RRTMGP_MAX_LAYERS], src_up_c[RRTMGP_MAX_LAYERS];
  double lays_arr[RRTMGP_MAX_LAYERS], lo_arr[RRTMGP_MAX_LAYERS], hi_arr[RRTMGP_MAX_LAYERS];
  double dnv_arr[RRTMGP_MAX_LAYERS + 1], dnv_c_arr[RRTMGP_MAX_LAYERS + 1];
  double upv_arr[RRTMGP_MAX_LAYERS + 1], upv_c_arr[RRTMGP_MAX_LAYERS + 1];

  if (pk_on) {
    for (int lay = 0; lay < nlay; ++lay) {
      pfrac[lay] = rte_pk_fraction_val(
          col, lay, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
          pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
          pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_planck_fraction);
    }
  }

  // Forward pass (all-sky and clear-sky)
  const int sg = col * ngpt + gpt;
  dnv_arr[top] = (double)incident_flux[sg] / pi;
  dnv_c_arr[top] = dnv_arr[top];

  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? j : nlay - 1 - j;
    const int cell_lay = col * nlay + lay;
    const int cellg = cell_lay * ngpt + gpt;
    const float tau_g_f = tau[cellg];
    float tau_v_f = tau_g_f;
    double tau_g = (double)tau_g_f;
    double tau_v = tau_g;
    if (fz_on) {
      const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
      const double m_f = fz_have_mask ? (double)fz_mask[cellg] : 1.0;
      const double fz_tc = (double)fz_cld_tau[fz_band] * m_f;
      const double fz_oms = 1.0 - (double)fz_cld_ssa[fz_band];
      tau_v = tau_g + fz_tc * fz_oms;
      float tc_f = fz_cld_tau[fz_band];
      if (fz_have_mask) tc_f = __fmul_rn(tc_f, (float)fz_mask[cellg]);
      tau_v_f = __fadd_rn(tau_g_f, __fmul_rn(tc_f, __fsub_rn(1.0f, fz_cld_ssa[fz_band])));
    }

    double lays, lo, hi;
    if (pk_on) {
      double b_lay, db_dummy;
      rte_pk_interp_vd(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_lay, db_dummy);
      lays = pfrac[lay] * b_lay;
      const double lo_pf = (lay == 0) ? pfrac[0] : sqrt(pfrac[lay - 1] * pfrac[lay]);
      const double hi_pf = (lay + 1 == nlay) ? pfrac[nlay - 1] : sqrt(pfrac[lay] * pfrac[lay + 1]);
      double b_lo, b_hi;
      rte_pk_interp_vd(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_lo, db_dummy);
      rte_pk_interp_vd(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_hi, db_dummy);
      lo = lo_pf * b_lo;
      hi = hi_pf * b_hi;
    } else {
      lays = (double)lay_source[cellg];
      lo = (double)lev_source[(col * nlev + lay) * ngpt + gpt];
      hi = (double)lev_source[(col * nlev + lay + 1) * ngpt + gpt];
    }
    lays_arr[lay] = lays;
    lo_arr[lay] = lo;
    hi_arr[lay] = hi;

    double inc_c, dec_c, inc_a, dec_a;
    lw_layer_terms(tau_g, tau_g_f, d, tau_thresh, lays, lo, hi,
                   trans_c[lay], fact_c[lay], dfact_c[lay], inc_c, dec_c);
    lw_layer_terms(tau_v, tau_v_f, d, tau_thresh, lays, lo, hi,
                   trans_a[lay], fact_a[lay], dfact_a[lay], inc_a, dec_a);
    src_up_a[lay] = top_at_1 ? dec_a : inc_a;
    src_up_c[lay] = top_at_1 ? dec_c : inc_c;

    const int dlev_in = top_at_1 ? lay : lay + 1;
    const int dlev_out = top_at_1 ? lay + 1 : lay;
    dnv_arr[dlev_out] = trans_a[lay] * dnv_arr[dlev_in] + (top_at_1 ? inc_a : dec_a);
    dnv_c_arr[dlev_out] = trans_c[lay] * dnv_c_arr[dlev_in] + (top_at_1 ? inc_c : dec_c);
  }

  double pk_sfc = 0.0, b_sfc = 0.0, db_sfc = 0.0;
  int pk_sfc_lay = 0;
  if (pk_on) {
    pk_sfc_lay = (pk_play[col * nlay] < pk_play[col * nlay + nlay - 1]) ? (nlay - 1) : 0;
    rte_pk_interp_vd(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_sfc, db_sfc);
    pk_sfc = pfrac[pk_sfc_lay] * b_sfc;
  } else {
    pk_sfc = (double)sfc_source[sg];
  }
  const double emis = (double)sfc_emis[sg];
  upv_arr[sfc] = (1.0 - emis) * dnv_arr[sfc] + emis * pk_sfc;
  upv_c_arr[sfc] = (1.0 - emis) * dnv_c_arr[sfc] + emis * pk_sfc;

  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? nlay - 1 - j : j;
    const int ulev_in = top_at_1 ? lay + 1 : lay;
    const int ulev_out = top_at_1 ? lay : lay + 1;
    upv_arr[ulev_out] = trans_a[lay] * upv_arr[ulev_in] + src_up_a[lay];
    upv_c_arr[ulev_out] = trans_c[lay] * upv_c_arr[ulev_in] + src_up_c[lay];
  }

  // Reverse pass!
  double bar_trans_a[RRTMGP_MAX_LAYERS], bar_trans_c[RRTMGP_MAX_LAYERS];
  double bar_sup_a[RRTMGP_MAX_LAYERS], bar_sup_c[RRTMGP_MAX_LAYERS];
  double bar_sdn_a[RRTMGP_MAX_LAYERS], bar_sdn_c[RRTMGP_MAX_LAYERS];
  for (int lay = 0; lay < nlay; ++lay) {
    bar_trans_a[lay] = 0.0; bar_trans_c[lay] = 0.0;
    bar_sup_a[lay] = 0.0;   bar_sup_c[lay] = 0.0;
    bar_sdn_a[lay] = 0.0;   bar_sdn_c[lay] = 0.0;
  }

  // 1. Reverse upward sweep
  double bar_upv = 0.0, bar_upv_c = 0.0;
  for (int j = nlay - 1; j >= 0; --j) {
    const int lay = top_at_1 ? nlay - 1 - j : j;
    const int ulev_in = top_at_1 ? lay + 1 : lay;
    const int ulev_out = top_at_1 ? lay : lay + 1;
    if (cot_part_up) bar_upv += pi * cot_part_up[col * nlev + ulev_out];
    if (ulev_out == top && cot_clr_up) bar_upv_c += pi * cot_clr_up[col * nlev + top];

    bar_trans_a[lay] += bar_upv * upv_arr[ulev_in];
    bar_sup_a[lay] += bar_upv;
    bar_upv *= trans_a[lay];

    bar_trans_c[lay] += bar_upv_c * upv_c_arr[ulev_in];
    bar_sup_c[lay] += bar_upv_c;
    bar_upv_c *= trans_c[lay];
  }

  // 2. Reverse surface reflection
  if (cot_part_up) bar_upv += pi * cot_part_up[col * nlev + sfc];
  if (cot_clr_up) bar_upv_c += pi * cot_clr_up[col * nlev + sfc];

  double bar_dnv = bar_upv * (1.0 - emis);
  double bar_dnv_c = bar_upv_c * (1.0 - emis);
  const double bar_emis = bar_upv * (pk_sfc - dnv_arr[sfc]) + bar_upv_c * (pk_sfc - dnv_c_arr[sfc]);
  const double bar_pk_sfc = (bar_upv + bar_upv_c) * emis;
  if (g_sfc_emis) g_sfc_emis[sg] += bar_emis;

  // 3. Reverse downward sweep
  for (int j = nlay - 1; j >= 0; --j) {
    const int lay = top_at_1 ? j : nlay - 1 - j;
    const int dlev_in = top_at_1 ? lay : lay + 1;
    const int dlev_out = top_at_1 ? lay + 1 : lay;
    if (cot_part_dn) bar_dnv += pi * cot_part_dn[col * nlev + dlev_out];
    if (dlev_out == sfc && cot_clr_dn) bar_dnv_c += pi * cot_clr_dn[col * nlev + sfc];

    bar_trans_a[lay] += bar_dnv * dnv_arr[dlev_in];
    bar_sdn_a[lay] += bar_dnv;
    bar_dnv *= trans_a[lay];

    bar_trans_c[lay] += bar_dnv_c * dnv_c_arr[dlev_in];
    bar_sdn_c[lay] += bar_dnv_c;
    bar_dnv_c *= trans_c[lay];
  }

  // 4. Reverse top boundary
  if (cot_part_dn) bar_dnv += pi * cot_part_dn[col * nlev + top];
  if (cot_clr_dn) bar_dnv_c += pi * cot_clr_dn[col * nlev + top];
  if (g_incident_flux) g_incident_flux[sg] += (bar_dnv + bar_dnv_c) / pi;

  // 5. Reverse per-layer optics & Planck sources
  double bar_pfrac[RRTMGP_MAX_LAYERS];
  double bar_tlev_loc[RRTMGP_MAX_LAYERS + 1];
  if (pk_on) {
    for (int lay = 0; lay < nlay; ++lay) bar_pfrac[lay] = 0.0;
    for (int lev = 0; lev < nlev; ++lev) bar_tlev_loc[lev] = 0.0;
    bar_pfrac[pk_sfc_lay] += bar_pk_sfc * b_sfc;
    if (tmp_tsfc) tmp_tsfc[col * gpt_tile + gl] = bar_pk_sfc * pfrac[pk_sfc_lay] * db_sfc;
  } else {
    if (g_sfc_source) g_sfc_source[sg] += bar_pk_sfc;
  }

  for (int lay = 0; lay < nlay; ++lay) {
    const int cell_lay = col * nlay + lay;
    const int cellg = cell_lay * ngpt + gpt;
    const double lays = lays_arr[lay], lo = lo_arr[lay], hi = hi_arr[lay];

    // All-sky layer reverse
    const double b_inc_a = top_at_1 ? bar_sdn_a[lay] : bar_sup_a[lay];
    const double b_dec_a = top_at_1 ? bar_sup_a[lay] : bar_sdn_a[lay];
    const double b_tr_a = bar_trans_a[lay] - b_inc_a * hi - b_dec_a * lo;
    const double b_fact_a = 2.0 * (b_inc_a * (lays - hi) + b_dec_a * (lays - lo));
    const double b_tau_v = d * (-trans_a[lay] * b_tr_a + dfact_a[lay] * b_fact_a);

    // Clear-sky layer reverse
    const double b_inc_c = top_at_1 ? bar_sdn_c[lay] : bar_sup_c[lay];
    const double b_dec_c = top_at_1 ? bar_sup_c[lay] : bar_sdn_c[lay];
    const double b_tr_c = bar_trans_c[lay] - b_inc_c * hi - b_dec_c * lo;
    const double b_fact_c = 2.0 * (b_inc_c * (lays - hi) + b_dec_c * (lays - lo));
    const double b_tau_g_clr = d * (-trans_c[lay] * b_tr_c + dfact_c[lay] * b_fact_c);

    // Gas tau & cloud optics reverse
    if (g_tau) g_tau[cellg] += b_tau_g_clr + b_tau_v;
    if (fz_on) {
      const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
      const double m_f = fz_have_mask ? (double)fz_mask[cellg] : 1.0;
      const double fz_tc = (double)fz_cld_tau[fz_band] * m_f;
      const double fz_oms = 1.0 - (double)fz_cld_ssa[fz_band];
      const int t_idx = cell_lay * gpt_tile + gl;
      if (tmp_fz_tau) tmp_fz_tau[t_idx] = b_tau_v * m_f * fz_oms;
      if (tmp_fz_ssa) tmp_fz_ssa[t_idx] = -b_tau_v * fz_tc;
    }

    // Planck source reverse
    const double b_lays = 2.0 * (b_inc_a + b_dec_a) * fact_a[lay]
                        + 2.0 * (b_inc_c + b_dec_c) * fact_c[lay];
    const double b_hi = b_inc_a * (1.0 - trans_a[lay] - 2.0 * fact_a[lay])
                      + b_inc_c * (1.0 - trans_c[lay] - 2.0 * fact_c[lay]);
    const double b_lo = b_dec_a * (1.0 - trans_a[lay] - 2.0 * fact_a[lay])
                      + b_dec_c * (1.0 - trans_c[lay] - 2.0 * fact_c[lay]);

    if (pk_on) {
      double b_lay, db_lay, b_lo_v, db_lo, b_hi_v, db_hi;
      rte_pk_interp_vd(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_lay, db_lay);
      rte_pk_interp_vd(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_lo_v, db_lo);
      rte_pk_interp_vd(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, b_hi_v, db_hi);

      bar_pfrac[lay] += b_lays * b_lay;
      if (tmp_tlay) tmp_tlay[cell_lay * gpt_tile + gl] = b_lays * pfrac[lay] * db_lay;

      if (lay == 0) {
        bar_pfrac[0] += b_lo * b_lo_v;
        bar_tlev_loc[0] += b_lo * pfrac[0] * db_lo;
      } else {
        const double prod = pfrac[lay - 1] * pfrac[lay];
        const double lo_pf = sqrt(prod);
        bar_tlev_loc[lay] += b_lo * lo_pf * db_lo;
        if (lo_pf > 0.0) {
          const double bf = b_lo * b_lo_v * (0.5 / lo_pf);
          bar_pfrac[lay - 1] += bf * pfrac[lay];
          bar_pfrac[lay] += bf * pfrac[lay - 1];
        }
      }
      if (lay + 1 == nlay) {
        bar_pfrac[nlay - 1] += b_hi * b_hi_v;
        bar_tlev_loc[nlay] += b_hi * pfrac[nlay - 1] * db_hi;
      } else {
        const double prod = pfrac[lay] * pfrac[lay + 1];
        const double hi_pf = sqrt(prod);
        bar_tlev_loc[lay + 1] += b_hi * hi_pf * db_hi;
        if (hi_pf > 0.0) {
          const double bf = b_hi * b_hi_v * (0.5 / hi_pf);
          bar_pfrac[lay] += bf * pfrac[lay + 1];
          bar_pfrac[lay + 1] += bf * pfrac[lay];
        }
      }
    } else {
      if (g_lay_source) g_lay_source[cellg] += b_lays;
      if (g_lev_source) {
        g_lev_source[(col * nlev + lay) * ngpt + gpt] += b_lo;
        g_lev_source[(col * nlev + lay + 1) * ngpt + gpt] += b_hi;
      }
    }
  }

  if (pk_on) {
    if (tmp_pfrac) {
      for (int lay = 0; lay < nlay; ++lay)
        tmp_pfrac[(col * nlay + lay) * gpt_tile + gl] = bar_pfrac[lay];
    }
    if (tmp_tlev) {
      for (int lev = 0; lev < nlev; ++lev)
        tmp_tlev[(col * nlev + lev) * gpt_tile + gl] = bar_tlev_loc[lev];
    }
  }
}

// Stage 2: 1 thread per (col, lay), deterministic gather over gl = 0..gpt_tile-1
extern "C" __global__ void rrtmgp_lw_noscat_pair_bwd_gather_lay(
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const int* fz_gpt_bands, int fz_nband, int fz_on,
    const float* pk_vmr, const int* pk_iatm, const int* pk_jt,
    const int* pk_jp, const float* pk_ftemp, const float* pk_fpress,
    const float* pk_vmr_ref, const int* pk_flavor, const int* pk_gpoint_flavor,
    const float* pk_planck_fraction,
    int pk_ngas, int pk_ntemp, int pk_npres, int pk_neta, int pk_on,
    const double* tmp_fz_tau, const double* tmp_fz_ssa,
    const double* tmp_tlay, const double* tmp_pfrac,
    double* g_fz_tau, double* g_fz_ssa,
    double* g_tlay, double* g_vmr, double* g_ftemp, double* g_fpress) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncol * nlay) return;
  const int n_gl = min(gpt_tile, ngpt - gpt0);

  if (fz_on && (g_fz_tau || g_fz_ssa)) {
    double btau[32], bssa[32];
    for (int b = 0; b < fz_nband; ++b) { btau[b] = 0.0; bssa[b] = 0.0; }
    const int base = cell * gpt_tile;
    for (int gl = 0; gl < n_gl; ++gl) {
      const int b = fz_gpt_bands[gpt0 + gl];
      if (tmp_fz_tau) btau[b] += tmp_fz_tau[base + gl];
      if (tmp_fz_ssa) bssa[b] += tmp_fz_ssa[base + gl];
    }
    for (int b = 0; b < fz_nband; ++b) {
      if (g_fz_tau) g_fz_tau[cell * fz_nband + b] += btau[b];
      if (g_fz_ssa) g_fz_ssa[cell * fz_nband + b] += bssa[b];
    }
  }

  if (pk_on) {
    const int base = cell * gpt_tile;
    if (g_tlay && tmp_tlay) {
      double s = 0.0;
      for (int gl = 0; gl < n_gl; ++gl) s += tmp_tlay[base + gl];
      g_tlay[cell] += s;
    }
    if (tmp_pfrac && (g_vmr || g_ftemp || g_fpress)) {
      const int npressk = pk_npres + 1;
      const int iatm = pk_iatm[cell];
      const int jt = pk_jt[cell];
      const int jp = pk_jp[cell];
      const double ft = (double)pk_ftemp[cell];
      const double fp = (double)pk_fpress[cell];
      const float* v = pk_vmr + cell * (pk_ngas + 1);
      double bv[32];
      for (int g = 0; g <= pk_ngas; ++g) bv[g] = 0.0;
      double bft = 0.0, bfp = 0.0;

      for (int gl = 0; gl < n_gl; ++gl) {
        const double bpf = tmp_pfrac[base + gl];
        if (bpf == 0.0) continue;
        const int gpt = gpt0 + gl;
        const int iflav = pk_gpoint_flavor[iatm * ngpt + gpt];
        const int gas1 = pk_flavor[iflav * 2], gas2 = pk_flavor[iflav * 2 + 1];
        for (int itemp = 0; itemp < 2; ++itemp) {
          const int jtr = jt + itemp;
          const double ratio = (double)pk_vmr_ref[(iatm * (pk_ngas + 1) + gas1) * pk_ntemp + jtr]
                             / (double)pk_vmr_ref[(iatm * (pk_ngas + 1) + gas2) * pk_ntemp + jtr];
          const double a1 = (gas1 == 0) ? 1.0 : (double)v[gas1];
          const double a2 = (gas2 == 0) ? 1.0 : (double)v[gas2];
          const double mix = a1 + ratio * a2;
          const bool act = ((float)mix > 2.0f * RRTMGP_TINY_F);
          const double eta = act ? (a1 / mix) : 0.5;
          const double loce = eta * (double)(pk_neta - 1);
          const float loce_f = (float)eta * (float)(pk_neta - 1);
          const int je = min((int)loce_f, pk_neta - 2);
          const double fe = loce - (double)truncf(loce_f);
          const double wt = (itemp == 0) ? (1.0 - ft) : ft;

          const double P00 = (double)pk_planck_fraction[rte_pk_km_index(jtr, je,     jp,     gpt, pk_neta, npressk, ngpt)];
          const double P10 = (double)pk_planck_fraction[rte_pk_km_index(jtr, je + 1, jp,     gpt, pk_neta, npressk, ngpt)];
          const double P01 = (double)pk_planck_fraction[rte_pk_km_index(jtr, je,     jp + 1, gpt, pk_neta, npressk, ngpt)];
          const double P11 = (double)pk_planck_fraction[rte_pk_km_index(jtr, je + 1, jp + 1, gpt, pk_neta, npressk, ngpt)];

          const double A = (1.0 - fe) * P00 + fe * P10;
          const double B = (1.0 - fe) * P01 + fe * P11;
          const double M = (1.0 - fp) * A + fp * B;

          const double bwt = bpf * M;
          bft += (itemp == 0) ? -bwt : bwt;
          const double bM = bpf * wt;
          bfp += bM * (B - A);
          const double bfe = bM * ((1.0 - fp) * (P10 - P00) + fp * (P11 - P01));
          if (act) {
            const double beta = bfe * (double)(pk_neta - 1);
            const double ba1 = beta * (1.0 - eta) / mix;
            const double ba2 = -beta * ratio * eta / mix;
            if (gas1 != 0) bv[gas1] += ba1;
            if (gas2 != 0) bv[gas2] += ba2;
          }
        }
      }
      if (g_ftemp) g_ftemp[cell] += bft;
      if (g_fpress) g_fpress[cell] += bfp;
      if (g_vmr) {
        double* gv = g_vmr + cell * (pk_ngas + 1);
        for (int g = 0; g <= pk_ngas; ++g) gv[g] += bv[g];
      }
    }
  }
}

// Stage 3: deterministic gather for pk_tlev and pk_tsfc
extern "C" __global__ void rrtmgp_lw_noscat_pair_bwd_gather_lev(
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const double* tmp_tlev, const double* tmp_tsfc,
    double* g_tlev, double* g_tsfc) {
  const int nlev = nlay + 1;
  const int n_gl = min(gpt_tile, ngpt - gpt0);
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx < ncol * nlev && g_tlev && tmp_tlev) {
    double s = 0.0;
    const double* row = tmp_tlev + idx * gpt_tile;
    for (int gl = 0; gl < n_gl; ++gl) s += row[gl];
    g_tlev[idx] += s;
  }
  if (idx < ncol && g_tsfc && tmp_tsfc) {
    double s = 0.0;
    const double* row = tmp_tsfc + idx * gpt_tile;
    for (int gl = 0; gl < n_gl; ++gl) s += row[gl];
    g_tsfc[idx] += s;
  }
}

// Exact JVP for rrtmgp_lw_noscat_pair (1 thread per col, loops gl = 0..n_gl-1 deterministically)
extern "C" __global__ void rrtmgp_lw_noscat_pair_jvp(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis,
    const float* incident_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const int* fz_gpt_bands, const unsigned char* fz_mask,
    int fz_nband, int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev,
    const float* pk_tsfc, const float* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction,
    const float* pk_totplnk, int pk_ngas, int pk_ntemp, int pk_npres,
    int pk_neta, int pk_nband, int pk_nplanck, int pk_on,
    // Tangent inputs (nullable)
    const double* d_tau, const double* d_lay_source, const double* d_lev_source,
    const double* d_sfc_source, const double* d_sfc_emis, const double* d_incident_flux,
    const double* d_fz_tau, const double* d_fz_ssa,
    const double* d_tlay, const double* d_tlev, const double* d_tsfc,
    const double* d_vmr, const double* d_ftemp, const double* d_fpress,
    // Tangent outputs
    double* j_part_up, double* j_part_dn, double* j_clr_up, double* j_clr_dn) {
  const int col = blockDim.x * blockIdx.x + threadIdx.x;
  if (col >= ncol || nlay > RRTMGP_MAX_LAYERS) return;
  const int nlev = nlay + 1;
  const int top = top_at_1 ? 0 : nlay;
  const int sfc = top_at_1 ? nlay : 0;
  const double d = 1.0 / 0.6096748751;
  const double pi = RRTMGP_PI_D;
  const float tau_thresh = sqrtf(sqrtf(0x1p-23f));
  const int n_gl = min(gpt_tile, ngpt - gpt0);

  double acc_up[RRTMGP_MAX_LAYERS + 1], acc_dn[RRTMGP_MAX_LAYERS + 1];
  for (int lev = 0; lev < nlev; ++lev) { acc_up[lev] = 0.0; acc_dn[lev] = 0.0; }
  double acc_cup_top = 0.0, acc_cup_sfc = 0.0, acc_cdn_top = 0.0, acc_cdn_sfc = 0.0;

  const double pk_t0 = pk_on ? (double)pk_temp_ref[0] : 0.0;
  const double pk_dpl = pk_on
      ? (((double)pk_temp_ref[pk_ntemp - 1] - (double)pk_temp_ref[0]) / (double)(pk_nplanck - 1))
      : 1.0;

  for (int gl = 0; gl < n_gl; ++gl) {
    const int gpt = gpt0 + gl;
    const int sg = col * ngpt + gpt;
    const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;

    double pf[RRTMGP_MAX_LAYERS], dpf[RRTMGP_MAX_LAYERS];
    if (pk_on) {
      for (int lay = 0; lay < nlay; ++lay) {
        rte_pk_fraction_vd(
            col, lay, gpt, nlay, pk_ngas, ngpt, pk_ntemp, pk_npres, pk_neta,
            pk_vmr, pk_iatm, pk_jt, pk_jp, pk_ftemp, pk_fpress,
            pk_vmr_ref, pk_flavor, pk_gpoint_flavor, pk_planck_fraction,
            d_vmr, d_ftemp, d_fpress, pf[lay], dpf[lay]);
      }
    }

    double tr_a[RRTMGP_MAX_LAYERS], dtr_a[RRTMGP_MAX_LAYERS];
    double tr_c[RRTMGP_MAX_LAYERS], dtr_c[RRTMGP_MAX_LAYERS];
    double sup_a[RRTMGP_MAX_LAYERS], dsup_a[RRTMGP_MAX_LAYERS];
    double sup_c[RRTMGP_MAX_LAYERS], dsup_c[RRTMGP_MAX_LAYERS];

    double dnv = (double)incident_flux[sg] / pi;
    double d_dnv = (d_incident_flux ? d_incident_flux[sg] : 0.0) / pi;
    double dnv_c = dnv, d_dnv_c = d_dnv;
    acc_dn[top] += pi * d_dnv;
    acc_cdn_top += pi * d_dnv_c;

    for (int j = 0; j < nlay; ++j) {
      const int lay = top_at_1 ? j : nlay - 1 - j;
      const int cell_lay = col * nlay + lay;
      const int cellg = cell_lay * ngpt + gpt;
      const float tau_g_f = tau[cellg];
      float tau_v_f = tau_g_f;
      double tau_g = (double)tau_g_f;
      double dtau_g = d_tau ? d_tau[cellg] : 0.0;
      double tau_v = tau_g, dtau_v = dtau_g;
      if (fz_on) {
        const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
        const double m_f = fz_have_mask ? (double)fz_mask[cellg] : 1.0;
        const double fz_tc = (double)fz_cld_tau[fz_band] * m_f;
        const double dfz_tc = (d_fz_tau ? d_fz_tau[fz_band] : 0.0) * m_f;
        const double fz_oms = 1.0 - (double)fz_cld_ssa[fz_band];
        const double dfz_oms = -(d_fz_ssa ? d_fz_ssa[fz_band] : 0.0);
        tau_v = tau_g + fz_tc * fz_oms;
        dtau_v = dtau_g + dfz_tc * fz_oms + fz_tc * dfz_oms;
        float tc_f = fz_cld_tau[fz_band];
        if (fz_have_mask) tc_f = __fmul_rn(tc_f, (float)fz_mask[cellg]);
        tau_v_f = __fadd_rn(tau_g_f, __fmul_rn(tc_f, __fsub_rn(1.0f, fz_cld_ssa[fz_band])));
      }

      double lays, dlays, lo, dlo, hi, dhi;
      if (pk_on) {
        double bl, dbl, blo, dblo, bhi, dbhi;
        rte_pk_interp_vd(pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bl, dbl);
        rte_pk_interp_vd(pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, blo, dblo);
        rte_pk_interp_vd(pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bhi, dbhi);
        const double dt_l = d_tlay ? d_tlay[cell_lay] : 0.0;
        const double dt_lo = d_tlev ? d_tlev[col * nlev + lay] : 0.0;
        const double dt_hi = d_tlev ? d_tlev[col * nlev + lay + 1] : 0.0;
        lays = pf[lay] * bl;
        dlays = dpf[lay] * bl + pf[lay] * dbl * dt_l;
        double lo_pf, dlo_pf, hi_pf, dhi_pf;
        if (lay == 0) {
          lo_pf = pf[0]; dlo_pf = dpf[0];
        } else {
          lo_pf = sqrt(pf[lay - 1] * pf[lay]);
          dlo_pf = (lo_pf > 0.0) ? (0.5 / lo_pf) * (dpf[lay - 1] * pf[lay] + pf[lay - 1] * dpf[lay]) : 0.0;
        }
        if (lay + 1 == nlay) {
          hi_pf = pf[nlay - 1]; dhi_pf = dpf[nlay - 1];
        } else {
          hi_pf = sqrt(pf[lay] * pf[lay + 1]);
          dhi_pf = (hi_pf > 0.0) ? (0.5 / hi_pf) * (dpf[lay] * pf[lay + 1] + pf[lay] * dpf[lay + 1]) : 0.0;
        }
        lo = lo_pf * blo;
        dlo = dlo_pf * blo + lo_pf * dblo * dt_lo;
        hi = hi_pf * bhi;
        dhi = dhi_pf * bhi + hi_pf * dbhi * dt_hi;
      } else {
        lays = (double)lay_source[cellg];
        dlays = d_lay_source ? d_lay_source[cellg] : 0.0;
        lo = (double)lev_source[(col * nlev + lay) * ngpt + gpt];
        dlo = d_lev_source ? d_lev_source[(col * nlev + lay) * ngpt + gpt] : 0.0;
        hi = (double)lev_source[(col * nlev + lay + 1) * ngpt + gpt];
        dhi = d_lev_source ? d_lev_source[(col * nlev + lay + 1) * ngpt + gpt] : 0.0;
      }

      double fc, dfc, ic, dc, fa, dfa, ia, da;
      lw_layer_terms(tau_g, tau_g_f, d, tau_thresh, lays, lo, hi, tr_c[lay], fc, dfc, ic, dc);
      lw_layer_terms(tau_v, tau_v_f, d, tau_thresh, lays, lo, hi, tr_a[lay], fa, dfa, ia, da);
      const double dpath_c = d * dtau_g;
      const double dpath_a = d * dtau_v;
      dtr_c[lay] = -tr_c[lay] * dpath_c;
      dtr_a[lay] = -tr_a[lay] * dpath_a;
      const double dfact_c = dfc * dpath_c;
      const double dfact_a = dfa * dpath_a;
      const double dic = -dtr_c[lay] * hi + (1.0 - tr_c[lay]) * dhi + 2.0 * dfact_c * (lays - hi) + 2.0 * fc * (dlays - dhi);
      const double ddc = -dtr_c[lay] * lo + (1.0 - tr_c[lay]) * dlo + 2.0 * dfact_c * (lays - lo) + 2.0 * fc * (dlays - dlo);
      const double dia = -dtr_a[lay] * hi + (1.0 - tr_a[lay]) * dhi + 2.0 * dfact_a * (lays - hi) + 2.0 * fa * (dlays - dhi);
      const double dda = -dtr_a[lay] * lo + (1.0 - tr_a[lay]) * dlo + 2.0 * dfact_a * (lays - lo) + 2.0 * fa * (dlays - dlo);

      sup_a[lay] = top_at_1 ? da : ia;
      dsup_a[lay] = top_at_1 ? dda : dia;
      sup_c[lay] = top_at_1 ? dc : ic;
      dsup_c[lay] = top_at_1 ? ddc : dic;

      const double sdn_a = top_at_1 ? ia : da, dsdn_a = top_at_1 ? dia : dda;
      const double sdn_c = top_at_1 ? ic : dc, dsdn_c = top_at_1 ? dic : ddc;
      d_dnv = dtr_a[lay] * dnv + tr_a[lay] * d_dnv + dsdn_a;
      dnv = tr_a[lay] * dnv + sdn_a;
      d_dnv_c = dtr_c[lay] * dnv_c + tr_c[lay] * d_dnv_c + dsdn_c;
      dnv_c = tr_c[lay] * dnv_c + sdn_c;
      const int dlev = top_at_1 ? lay + 1 : lay;
      acc_dn[dlev] += pi * d_dnv;
      if (dlev == sfc) acc_cdn_sfc += pi * d_dnv_c;
    }

    double pk_sfc, dpk_sfc;
    if (pk_on) {
      const int pk_sfc_lay = (pk_play[col * nlay] < pk_play[col * nlay + nlay - 1]) ? (nlay - 1) : 0;
      double bs, dbs;
      rte_pk_interp_vd(pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0, pk_dpl, bs, dbs);
      pk_sfc = pf[pk_sfc_lay] * bs;
      dpk_sfc = dpf[pk_sfc_lay] * bs + pf[pk_sfc_lay] * dbs * (d_tsfc ? d_tsfc[col] : 0.0);
    } else {
      pk_sfc = (double)sfc_source[sg];
      dpk_sfc = d_sfc_source ? d_sfc_source[sg] : 0.0;
    }
    const double emis = (double)sfc_emis[sg];
    const double demis = d_sfc_emis ? d_sfc_emis[sg] : 0.0;
    double upv = (1.0 - emis) * dnv + emis * pk_sfc;
    double d_upv = -demis * dnv + (1.0 - emis) * d_dnv + demis * pk_sfc + emis * dpk_sfc;
    double upv_c = (1.0 - emis) * dnv_c + emis * pk_sfc;
    double d_upv_c = -demis * dnv_c + (1.0 - emis) * d_dnv_c + demis * pk_sfc + emis * dpk_sfc;
    acc_up[sfc] += pi * d_upv;
    acc_cup_sfc += pi * d_upv_c;

    for (int j = 0; j < nlay; ++j) {
      const int lay = top_at_1 ? nlay - 1 - j : j;
      d_upv = dtr_a[lay] * upv + tr_a[lay] * d_upv + dsup_a[lay];
      upv = tr_a[lay] * upv + sup_a[lay];
      d_upv_c = dtr_c[lay] * upv_c + tr_c[lay] * d_upv_c + dsup_c[lay];
      upv_c = tr_c[lay] * upv_c + sup_c[lay];
      const int ulev = top_at_1 ? lay : lay + 1;
      acc_up[ulev] += pi * d_upv;
      if (ulev == top) acc_cup_top += pi * d_upv_c;
    }
  }

  for (int lev = 0; lev < nlev; ++lev) {
    j_part_up[col * nlev + lev] = acc_up[lev];
    j_part_dn[col * nlev + lev] = acc_dn[lev];
    j_clr_up[col * nlev + lev] = 0.0;
    j_clr_dn[col * nlev + lev] = 0.0;
  }
  j_clr_up[col * nlev + top] = acc_cup_top;
  j_clr_up[col * nlev + sfc] = acc_cup_sfc;
  j_clr_dn[col * nlev + top] = acc_cdn_top;
  j_clr_dn[col * nlev + sfc] = acc_cdn_sfc;
}

// ============================================================================
// PART B: rrtmgp_sw_2stream_pair (Deterministic 2-Stage BWD + exact JVP)
// ============================================================================
// In single precision the single-scattering co-albedo 1 - ws travels beside ws (see sw_pair_combine_dn); in double
// these are nothing and the text is what it was.
#ifdef AD_SINGLE
#define SW_CO_OUT(N) , DualN<N>& co
#define SW_CO_IN(N) , const DualN<N>& co
#define SW_CO(N) DualN<N> co;
#define SW_CO_ARG , co
template <int N>
__device__ __forceinline__ DualN<4> sw_co_var(const DualN<N>& co) {
  DualN<4> r(co.v);
  r.d[1] = -1.0;                       // co = 1 - ws, ws the layer function's second variable
  return r;
}
#define SW_CO_VAR , sw_co_var(co)
#else
#define SW_CO_OUT(N)
#define SW_CO_IN(N)
#define SW_CO(N)
#define SW_CO_ARG
#define SW_CO_VAR
#endif

template <int N>
__device__ __forceinline__ void sw_pair_combine_dn(
    const DualN<N>& tau_g, const DualN<N>& ssa_g,
    const DualN<N>& fz_tc, const DualN<N>& fz_wc, const DualN<N>& fz_gc,
    DualN<N>& ts, DualN<N>& ws, DualN<N>& gs SW_CO_OUT(N)) {
  const double flr = 3.0 * RRTMGP_TINY_D;
#ifdef AD_SINGLE
  // The same combination and delta scaling for single precision.  In cloud the single-scattering albedo is 1 to
  // three or four digits, and how it changes when gas or cloud is added is a difference of numbers that near 1:
  // the co-albedo (absorbed over total) and the gas's share of the scattering are carried instead, and the albedo's
  // and the asymmetry's derivatives are theirs with the sign turned.
  {
    const DualN<N> tot = tau_g + fz_tc;
    const DualN<N> gsc = tau_g * ssa_g;
    const DualN<N> sc = gsc + fz_tc * fz_wc;
    const DualN<N> tot_f = dn_fmax(tot, flr);
    const DualN<N> sc_f = dn_fmax(sc, flr);
    DualN<N> ca = (tau_g * (1.0 - ssa_g) + fz_tc * (1.0 - fz_wc)) / tot_f;
    DualN<N> s = sc / tot_f;
    if (tot.v >= flr) {
      #pragma unroll
      for (int i = 0; i < N; ++i) s.d[i] = -ca.d[i];
    } else {
      ca = 1.0 - s;
    }
    const DualN<N> gas = gsc / sc_f;
    DualN<N> cld = (fz_tc * fz_wc) / sc_f;
    if (sc.v >= flr) {
      #pragma unroll
      for (int i = 0; i < N; ++i) cld.d[i] = -gas.d[i];
    }
    const DualN<N> g = cld * fz_gc;
    const DualN<N> sf = s * (g * g);
    const DualN<N> rest = 1.0 - sf;
    ts = rest * tot;
    co = ca / rest;
    ws = DualN<N>((s.v - sf.v) / rest.v);
    #pragma unroll
    for (int i = 0; i < N; ++i) ws.d[i] = -co.d[i];
    gs = g / (1.0 + g);
    return;
  }
#endif
  const DualN<N> total_tau = tau_g + fz_tc;
  const DualN<N> gas_scat = tau_g * ssa_g;
  const DualN<N> cld_scat = fz_tc * fz_wc;
  const DualN<N> scat = gas_scat + cld_scat;
  const DualN<N> total_ssa = scat / dn_fmax(total_tau, flr);
  const DualN<N> gscat = cld_scat * fz_gc;
  const DualN<N> total_g = gscat / dn_fmax(scat, flr);
  const DualN<N> f = total_g * total_g;
  const DualN<N> wf = total_ssa * f;
  ts = (1.0 - wf) * total_tau;
  ws = (total_ssa - wf) / dn_fmax(1.0 - wf, flr);
  gs = (total_g - f) / dn_fmax(1.0 - f, flr);
}

// The PIFM (Zdunkowski) layer as the forward runs it: rte_sw_pifm of rrtmgp_rte_default.cu, the unit every forward
// this adjoint records compiles (the regional adjoint refuses GPUWM_WRF_EXACT, which alone selects the strict unit
// rrtmgp_rte.cu).  Written in h = 1 - ssa: k = 2 sqrt(h (h + a)) with a = 3/4 ssa (1 - g), H = (1 - e^2) / 2k by
// expm1, and the direct beam's pair through P = y e^-x (1 - e^-delta) / delta, finite at k mu = 1.
// Breakage it prevents: the derivative of the upstream form (k held at its binary32 floor 0.0345, the beams clamped)
// taken for that of the forward's.  For a layer of optical depth 10 and 40, single-scattering albedo 0.99999 and
// asymmetry 0.85 at mu 0.6, the upstream form's derivative of the diffuse reflectance by optical depth is 0.93 and
// 0.45 of the forward's; clear air and absorbing layers are where the two forms agree.
// h comes in as 1 - ws in double; in single, as the co-albedo the combination carries (sw_pair_combine_dn).
template <int N>
__device__ __forceinline__ void sw_pifm_dn(
    const DualN<N>& tau, const DualN<N>& w_in, const DualN<N>& h_in, const DualN<N>& g, const DualN<N>& mu_in,
    DualN<N>& R, DualN<N>& Tr, DualN<N>& r, DualN<N>& t, DualN<N>& b) {
  const DualN<N> mu = (mu_in.v <= 0.0) ? DualN<N>(1.0) : mu_in;   // no beam: the diffuse pair does not use mu
  // an albedo rounded to 1 or above is 1 (and in single a co-albedo rounded to 0 or below is 0)
  const bool whole = !(w_in.v < 1.0) || !(h_in.v > 0.0);
  const DualN<N> w = whole ? DualN<N>(1.0) : w_in;
  const DualN<N> h = whole ? DualN<N>(0.0) : h_in;
  const DualN<N> a = 0.75 * w * (1.0 - g);
  const DualN<N> y = tau / mu;
  b = dn_exp(-y);
  if (whole) {
    const DualN<N> u = a * tau;
    const DualN<N> den = 1.0 + u;
    const DualN<N> q = dn_one_minus_exp(y);
    if (u.v <= 1.0) {
      R = u / den;
      Tr = 1.0 - R;
    } else {
      Tr = 1.0 / den;
      R = 1.0 - Tr;
    }
    r = (u + (0.5 - 0.75 * mu) * q) / den;
    t = ((0.5 + 0.75 * mu) * q - u * b) / den;
    return;
  }
  const DualN<N> k = 2.0 * dn_sqrt(h * (h + a));
  const DualN<N> x = k * tau;
  const DualN<N> e = dn_exp(-x);
  const DualN<N> H = dn_one_minus_exp(2.0 * x) / (2.0 * k);
  const DualN<N> c = 0.5 * (1.0 + e * e);
  const DualN<N> den = c + (a + 2.0 * h) * H;
  R = a * H / den;
  Tr = e / den;
  const DualN<N> m = k * mu;
  const DualN<N> delta = y * (1.0 - m);
  const bool ahead = (delta.v >= 0.0);
  const DualN<N> P = y * (ahead ? e : b) * dn_one_minus_exp_over(ahead ? delta : -delta);
  const DualN<N> p = 0.5 - 0.75 * mu * g;
  const DualN<N> l = 1.0 - p;
  const DualN<N> a1 = a + 2.0 * h * l;
  const DualN<N> a2 = a + 2.0 * h * p;
  const DualN<N> s = w / ((1.0 + m) * den);
  r = s * ((a2 + k * p) * H + (p - a2 * mu) * e * P);
  t = s * ((l + a1 * mu) * P - (a1 - k * l) * H * b);
}

template <int N>
__device__ __forceinline__ void sw_pair_layer_dn(
    const DualN<N>& ts, const DualN<N>& ws, const DualN<N>& gs,
    const DualN<N>& mu0_lay,
    DualN<N>& rdif, DualN<N>& tdif, DualN<N>& rdir, DualN<N>& tdir,
    DualN<N>& tnoscat SW_CO_IN(N)) {
#ifdef AD_SINGLE
  sw_pifm_dn<N>(ts, ws, co, gs, mu0_lay, rdif, tdif, rdir, tdir, tnoscat);
#else
  sw_pifm_dn<N>(ts, ws, 1.0 - ws, gs, mu0_lay, rdif, tdif, rdir, tdir, tnoscat);
#endif
}

// Helper: reverse-mode of SW adding + downward diffuse sweep (identical for all-sky & clear-sky)
//
// __noinline__, not __forceinline__: inlined twice into rrtmgp_sw_2stream_pair_bwd_gpt, its five scratch
// arrays of RRTMGP_MAX_LAYERS + 1 doubles were mis-allocated by NVRTC 12.9 for compute_120 (sm_120): that
// kernel's local depot came out 25,664 bytes where NVRTC 12.9 for compute_89 and NVRTC 13.4 for both give
// 26,704 (1,040 bytes short: one array's storage given to another live one), and its adjoint was wrong
// (storm32 kernel dot test 0.76 to 1.6 relative on an RTX PRO 6000 under gpuwm[gpu-cu12], against 1e-14
// under CUDA 13; the tangent-linear and a host build of this file agreed to 9e-16).  As a call of its own
// the helper keeps its own frame and the kernel's depot is 26,704 bytes under every compiler and target.
__device__ __noinline__ void sw_adding_bwd(
    int nlay, int col, int nlev, bool is_clear,
    const double* rdif, const double* tdif, const double* src_dn, const double* src_up,
    const double* direct, double sfc_alb_dif, double sfc_alb_dir, bool lit_sfc,
    const double* cot_up, const double* cot_dn, const double* cot_dir,
    double* bar_rdif, double* bar_tdif, double* bar_src_dn, double* bar_src_up,
    double* bar_direct, double& bar_sfc_alb_dif, double& bar_sfc_alb_dir) {
  double ax[RRTMGP_MAX_LAYERS + 1], ay[RRTMGP_MAX_LAYERS + 1];
  double dnv_arr[RRTMGP_MAX_LAYERS + 1];

  const double source_sfc = lit_sfc ? (direct[0] * sfc_alb_dir) : 0.0;
  ax[0] = sfc_alb_dif;
  ay[0] = source_sfc;
  for (int lev = 0; lev < nlay; ++lev) {
    const double dn_ = 1.0 / (1.0 - rdif[lev] * ax[lev]);
    ax[lev + 1] = rdif[lev] + tdif[lev] * tdif[lev] * ax[lev] * dn_;
    ay[lev + 1] = src_up[lev] + tdif[lev] * dn_ * (ay[lev] + ax[lev] * src_dn[lev]);
  }
  dnv_arr[nlay] = 0.0;
  for (int lev = nlay - 1; lev >= 0; --lev) {
    const double dn_ = 1.0 / (1.0 - rdif[lev] * ax[lev]);
    dnv_arr[lev] = (tdif[lev] * dnv_arr[lev + 1] + rdif[lev] * ay[lev] + src_dn[lev]) * dn_;
  }

  double bax[RRTMGP_MAX_LAYERS + 1], bay[RRTMGP_MAX_LAYERS + 1];
  for (int lev = 0; lev <= nlay; ++lev) { bax[lev] = 0.0; bay[lev] = 0.0; }
  for (int lay = 0; lay < nlay; ++lay) {
    bar_rdif[lay] = 0.0; bar_tdif[lay] = 0.0;
    bar_src_dn[lay] = 0.0; bar_src_up[lay] = 0.0;
  }
  for (int lev = 0; lev <= nlay; ++lev) bar_direct[lev] = 0.0;

  // Reverse downward diffuse sweep: lev = 0 .. nlay-1
  double bar_dnv = 0.0;
  for (int lev = 0; lev < nlay; ++lev) {
    double b_up = 0.0, b_dn = 0.0, b_dir = 0.0;
    if (!is_clear || lev == 0) {
      if (cot_up) b_up = cot_up[col * nlev + lev];
      if (cot_dn) b_dn = cot_dn[col * nlev + lev];
    }
    if (!is_clear && cot_dir) b_dir = cot_dir[col * nlev + lev];

    bar_dnv += b_dn;
    bar_direct[lev] += b_dn + b_dir;

    // upv = dnv_arr[lev] * ax[lev] + ay[lev]
    bar_dnv += b_up * ax[lev];
    bax[lev] += b_up * dnv_arr[lev];
    bay[lev] += b_up;

    // dnv_arr[lev] = (tdif*dnv_arr[lev+1] + rdif*ay + src_dn) * dn_
    const double dn_ = 1.0 / (1.0 - rdif[lev] * ax[lev]);
    const double b_num = bar_dnv * dn_;
    const double b_prod = bar_dnv * dnv_arr[lev] * dn_;
    bar_rdif[lev] += b_num * ay[lev] + b_prod * ax[lev];
    bax[lev] += b_prod * rdif[lev];
    bar_tdif[lev] += b_num * dnv_arr[lev + 1];
    bay[lev] += b_num * rdif[lev];
    bar_src_dn[lev] += b_num;
    bar_dnv = b_num * tdif[lev];
  }

  // Top level lev = nlay (dnv_arr[nlay] = 0, upv = ay[nlay])
  {
    const double b_up = cot_up ? cot_up[col * nlev + nlay] : 0.0;
    const double b_dn = cot_dn ? cot_dn[col * nlev + nlay] : 0.0;
    const double b_dir = (!is_clear && cot_dir) ? cot_dir[col * nlev + nlay] : 0.0;
    bay[nlay] += b_up;
    bar_direct[nlay] += b_dn + b_dir;
  }

  // Reverse upward adding sweep: lev = nlay-1 .. 0
  for (int lev = nlay - 1; lev >= 0; --lev) {
    const double bx = bax[lev + 1];
    const double by = bay[lev + 1];
    const double dn_ = 1.0 / (1.0 - rdif[lev] * ax[lev]);
    const double S = ay[lev] + ax[lev] * src_dn[lev];

    // ay[lev+1] = src_up + tdif * dn_ * S
    bar_src_up[lev] += by;
    bar_tdif[lev] += by * dn_ * S;
    const double bS = by * tdif[lev] * dn_;
    bay[lev] += bS;
    bax[lev] += bS * src_dn[lev];
    bar_src_dn[lev] += bS * ax[lev];
    double b_dn_ = by * tdif[lev] * S;

    // ax[lev+1] = rdif + tdif^2 * ax * dn_
    bar_rdif[lev] += bx;
    bar_tdif[lev] += bx * 2.0 * tdif[lev] * ax[lev] * dn_;
    bax[lev] += bx * tdif[lev] * tdif[lev] * dn_;
    b_dn_ += bx * tdif[lev] * tdif[lev] * ax[lev];

    // dn_ = 1 / (1 - rdif * ax)
    const double b_prod = b_dn_ * dn_ * dn_;
    bar_rdif[lev] += b_prod * ax[lev];
    bax[lev] += b_prod * rdif[lev];
  }

  bar_sfc_alb_dif += bax[0];
  if (lit_sfc) {
    bar_direct[0] += bay[0] * sfc_alb_dir;
    bar_sfc_alb_dir += bay[0] * direct[0];
  }
}

// Stage 1: 1 thread per (col, gl), 0 <= gl < gpt_tile
extern "C" __global__ void rrtmgp_sw_2stream_pair_bwd_gpt(
    const float* tau, const float* ssa, const float* mu0,
    const float* sfc_alb_dir, const float* sfc_alb_dif, const float* inc_flux,
    const double* cot_part_up, const double* cot_part_dn, const double* cot_part_dir,
    const double* cot_clr_up, const double* cot_clr_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const float* fz_cld_tau, const float* fz_cld_ssa, const float* fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask,
    int fz_nband, int fz_have_mask, float zero_val,
    // Disjoint direct grad outputs (nullable)
    double* g_tau, double* g_ssa,
    double* g_sfc_alb_dir, double* g_sfc_alb_dif, double* g_inc_flux,
    // Per-(col, lay, gl) temp outputs for Stage 2 deterministic gather
    double* tmp_mu0, double* tmp_fz_tau, double* tmp_fz_ssa, double* tmp_fz_asy) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;

  const int nlev = nlay + 1;
  const int spec = col * ngpt + gpt;

  double rdif_a[RRTMGP_MAX_LAYERS], tdif_a[RRTMGP_MAX_LAYERS];
  double rdir_a[RRTMGP_MAX_LAYERS], tdir_a[RRTMGP_MAX_LAYERS], tnos_a[RRTMGP_MAX_LAYERS];
  double sdn_a[RRTMGP_MAX_LAYERS], sup_a[RRTMGP_MAX_LAYERS];
  double direct_a[RRTMGP_MAX_LAYERS + 1];

  double rdif_c[RRTMGP_MAX_LAYERS], tdif_c[RRTMGP_MAX_LAYERS];
  double rdir_c[RRTMGP_MAX_LAYERS], tdir_c[RRTMGP_MAX_LAYERS], tnos_c[RRTMGP_MAX_LAYERS];
  double sdn_c[RRTMGP_MAX_LAYERS], sup_c[RRTMGP_MAX_LAYERS];
  double direct_c[RRTMGP_MAX_LAYERS + 1];

  direct_a[nlay] = (double)inc_flux[spec] * (double)mu0[col * nlay + nlay - 1];
  direct_c[nlay] = direct_a[nlay];

  for (int j = 0; j < nlay; ++j) {
    const int lay = nlay - j - 1;
    const int cell_lay = col * nlay + lay;
    const int idx = cell_lay * ngpt + gpt;
    const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
    const double m_f = fz_have_mask ? (double)fz_mask[idx] : 1.0;
    const double fz_tc = (double)fz_cld_tau[fz_band] * m_f;
    const double mu0_lay = (double)mu0[cell_lay];

    // All-sky primal
    {
      DualN<1> ts, ws, gs;
      SW_CO(1)
      sw_pair_combine_dn<1>(DualN<1>((double)tau[idx]), DualN<1>((double)ssa[idx]),
                            DualN<1>(fz_tc), DualN<1>((double)fz_cld_ssa[fz_band]),
                            DualN<1>((double)fz_cld_asy[fz_band]), ts, ws, gs SW_CO_ARG);
      DualN<1> rd, td, rdr, tdr, tn;
      sw_pair_layer_dn<1>(ts, ws, gs, DualN<1>(mu0_lay), rd, td, rdr, tdr, tn SW_CO_ARG);
      rdif_a[lay] = rd.v; tdif_a[lay] = td.v;
      rdir_a[lay] = rdr.v; tdir_a[lay] = tdr.v; tnos_a[lay] = tn.v;
      sup_a[lay] = (mu0[cell_lay] > 0.0f) ? (rdr.v * direct_a[lay + 1]) : 0.0;
      sdn_a[lay] = (mu0[cell_lay] > 0.0f) ? (tdr.v * direct_a[lay + 1]) : 0.0;
      direct_a[lay] = tn.v * direct_a[lay + 1];
    }
    // Clear-sky primal
    {
      DualN<1> ts, ws, gs;
      SW_CO(1)
      sw_pair_combine_dn<1>(DualN<1>((double)tau[idx]), DualN<1>((double)ssa[idx]),
                            DualN<1>((double)zero_val), DualN<1>((double)zero_val),
                            DualN<1>((double)zero_val), ts, ws, gs SW_CO_ARG);
      DualN<1> rd, td, rdr, tdr, tn;
      sw_pair_layer_dn<1>(ts, ws, gs, DualN<1>(mu0_lay), rd, td, rdr, tdr, tn SW_CO_ARG);
      rdif_c[lay] = rd.v; tdif_c[lay] = td.v;
      rdir_c[lay] = rdr.v; tdir_c[lay] = tdr.v; tnos_c[lay] = tn.v;
      sup_c[lay] = (mu0[cell_lay] > 0.0f) ? (rdr.v * direct_c[lay + 1]) : 0.0;
      sdn_c[lay] = (mu0[cell_lay] > 0.0f) ? (tdr.v * direct_c[lay + 1]) : 0.0;
      direct_c[lay] = tn.v * direct_c[lay + 1];
    }
  }

  const bool lit_sfc = (mu0[col * nlay] > 0.0f);
  double bar_rdif_a[RRTMGP_MAX_LAYERS], bar_tdif_a[RRTMGP_MAX_LAYERS];
  double bar_sdn_a[RRTMGP_MAX_LAYERS], bar_sup_a[RRTMGP_MAX_LAYERS];
  double bar_direct_a[RRTMGP_MAX_LAYERS + 1];

  double bar_rdif_c[RRTMGP_MAX_LAYERS], bar_tdif_c[RRTMGP_MAX_LAYERS];
  double bar_sdn_c[RRTMGP_MAX_LAYERS], bar_sup_c[RRTMGP_MAX_LAYERS];
  double bar_direct_c[RRTMGP_MAX_LAYERS + 1];

  double b_alb_dif = 0.0, b_alb_dir = 0.0;
  sw_adding_bwd(nlay, col, nlev, false,
                rdif_a, tdif_a, sdn_a, sup_a, direct_a,
                (double)sfc_alb_dif[spec], (double)sfc_alb_dir[spec], lit_sfc,
                cot_part_up, cot_part_dn, cot_part_dir,
                bar_rdif_a, bar_tdif_a, bar_sdn_a, bar_sup_a, bar_direct_a,
                b_alb_dif, b_alb_dir);
  sw_adding_bwd(nlay, col, nlev, true,
                rdif_c, tdif_c, sdn_c, sup_c, direct_c,
                (double)sfc_alb_dif[spec], (double)sfc_alb_dir[spec], lit_sfc,
                cot_clr_up, cot_clr_dn, nullptr,
                bar_rdif_c, bar_tdif_c, bar_sdn_c, bar_sup_c, bar_direct_c,
                b_alb_dif, b_alb_dir);

  if (g_sfc_alb_dif) g_sfc_alb_dif[spec] += b_alb_dif;
  if (g_sfc_alb_dir) g_sfc_alb_dir[spec] += b_alb_dir;

  // Reverse direct beam & per-layer optics: lay = 0 .. nlay-1
  for (int lay = 0; lay < nlay; ++lay) {
    const int cell_lay = col * nlay + lay;
    const int idx = cell_lay * ngpt + gpt;
    const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
    const double m_f = fz_have_mask ? (double)fz_mask[idx] : 1.0;
    const double fz_tc = (double)fz_cld_tau[fz_band] * m_f;
    const double mu0_lay = (double)mu0[cell_lay];
    const bool lit = (mu0[cell_lay] > 0.0f);

    // Direct beam reverse (all-sky)
    const double b_tnos_a = bar_direct_a[lay] * direct_a[lay + 1];
    bar_direct_a[lay + 1] += bar_direct_a[lay] * tnos_a[lay];
    const double b_rdir_a = lit ? (bar_sup_a[lay] * direct_a[lay + 1]) : 0.0;
    const double b_tdir_a = lit ? (bar_sdn_a[lay] * direct_a[lay + 1]) : 0.0;
    if (lit) bar_direct_a[lay + 1] += bar_sup_a[lay] * rdir_a[lay] + bar_sdn_a[lay] * tdir_a[lay];

    // Direct beam reverse (clear-sky)
    const double b_tnos_c = bar_direct_c[lay] * direct_c[lay + 1];
    bar_direct_c[lay + 1] += bar_direct_c[lay] * tnos_c[lay];
    const double b_rdir_c = lit ? (bar_sup_c[lay] * direct_c[lay + 1]) : 0.0;
    const double b_tdir_c = lit ? (bar_sdn_c[lay] * direct_c[lay + 1]) : 0.0;
    if (lit) bar_direct_c[lay + 1] += bar_sup_c[lay] * rdir_c[lay] + bar_sdn_c[lay] * tdir_c[lay];

    double b_tau_g = 0.0, b_ssa_g = 0.0, b_mu0_lay = 0.0;
    double b_fz_tc = 0.0, b_fz_wc = 0.0, b_fz_gc = 0.0;

    // All-sky layer & combine Jacobian via DualN<5> (5 inputs: tau_g, ssa_g, fz_tc, fz_wc, fz_gc) + DualN<4> for layer
    {
      DualN<5> ts_d, ws_d, gs_d;
      SW_CO(5)
      sw_pair_combine_dn<5>(
          DualN<5>::var((double)tau[idx], 0),
          DualN<5>::var((double)ssa[idx], 1),
          DualN<5>::var(fz_tc, 2),
          DualN<5>::var((double)fz_cld_ssa[fz_band], 3),
          DualN<5>::var((double)fz_cld_asy[fz_band], 4),
          ts_d, ws_d, gs_d SW_CO_ARG);

      DualN<4> rd_d, td_d, rdr_d, tdr_d, tn_d;
      sw_pair_layer_dn<4>(
          DualN<4>::var(ts_d.v, 0),
          DualN<4>::var(ws_d.v, 1),
          DualN<4>::var(gs_d.v, 2),
          DualN<4>::var(mu0_lay, 3),
          rd_d, td_d, rdr_d, tdr_d, tn_d SW_CO_VAR);

      const double b_ts = bar_rdif_a[lay] * rd_d.d[0] + bar_tdif_a[lay] * td_d.d[0]
                        + b_rdir_a * rdr_d.d[0] + b_tdir_a * tdr_d.d[0] + b_tnos_a * tn_d.d[0];
      const double b_ws = bar_rdif_a[lay] * rd_d.d[1] + bar_tdif_a[lay] * td_d.d[1]
                        + b_rdir_a * rdr_d.d[1] + b_tdir_a * tdr_d.d[1] + b_tnos_a * tn_d.d[1];
      const double b_gs = bar_rdif_a[lay] * rd_d.d[2] + bar_tdif_a[lay] * td_d.d[2]
                        + b_rdir_a * rdr_d.d[2] + b_tdir_a * tdr_d.d[2] + b_tnos_a * tn_d.d[2];
      b_mu0_lay += bar_rdif_a[lay] * rd_d.d[3] + bar_tdif_a[lay] * td_d.d[3]
                 + b_rdir_a * rdr_d.d[3] + b_tdir_a * tdr_d.d[3] + b_tnos_a * tn_d.d[3];

      b_tau_g += b_ts * ts_d.d[0] + b_ws * ws_d.d[0] + b_gs * gs_d.d[0];
      b_ssa_g += b_ts * ts_d.d[1] + b_ws * ws_d.d[1] + b_gs * gs_d.d[1];
      b_fz_tc += b_ts * ts_d.d[2] + b_ws * ws_d.d[2] + b_gs * gs_d.d[2];
      b_fz_wc += b_ts * ts_d.d[3] + b_ws * ws_d.d[3] + b_gs * gs_d.d[3];
      b_fz_gc += b_ts * ts_d.d[4] + b_ws * ws_d.d[4] + b_gs * gs_d.d[4];
    }

    // Clear-sky layer & combine Jacobian (2 active combine inputs: tau_g, ssa_g)
    {
      DualN<2> ts_d, ws_d, gs_d;
      SW_CO(2)
      sw_pair_combine_dn<2>(
          DualN<2>::var((double)tau[idx], 0),
          DualN<2>::var((double)ssa[idx], 1),
          DualN<2>((double)zero_val),
          DualN<2>((double)zero_val),
          DualN<2>((double)zero_val),
          ts_d, ws_d, gs_d SW_CO_ARG);

      DualN<4> rd_d, td_d, rdr_d, tdr_d, tn_d;
      sw_pair_layer_dn<4>(
          DualN<4>::var(ts_d.v, 0),
          DualN<4>::var(ws_d.v, 1),
          DualN<4>::var(gs_d.v, 2),
          DualN<4>::var(mu0_lay, 3),
          rd_d, td_d, rdr_d, tdr_d, tn_d SW_CO_VAR);

      const double b_ts = bar_rdif_c[lay] * rd_d.d[0] + bar_tdif_c[lay] * td_d.d[0]
                        + b_rdir_c * rdr_d.d[0] + b_tdir_c * tdr_d.d[0] + b_tnos_c * tn_d.d[0];
      const double b_ws = bar_rdif_c[lay] * rd_d.d[1] + bar_tdif_c[lay] * td_d.d[1]
                        + b_rdir_c * rdr_d.d[1] + b_tdir_c * tdr_d.d[1] + b_tnos_c * tn_d.d[1];
      const double b_gs = bar_rdif_c[lay] * rd_d.d[2] + bar_tdif_c[lay] * td_d.d[2]
                        + b_rdir_c * rdr_d.d[2] + b_tdir_c * tdr_d.d[2] + b_tnos_c * tn_d.d[2];
      b_mu0_lay += bar_rdif_c[lay] * rd_d.d[3] + bar_tdif_c[lay] * td_d.d[3]
                 + b_rdir_c * rdr_d.d[3] + b_tdir_c * tdr_d.d[3] + b_tnos_c * tn_d.d[3];

      b_tau_g += b_ts * ts_d.d[0] + b_ws * ws_d.d[0] + b_gs * gs_d.d[0];
      b_ssa_g += b_ts * ts_d.d[1] + b_ws * ws_d.d[1] + b_gs * gs_d.d[1];
    }

    if (g_tau) g_tau[idx] += b_tau_g;
    if (g_ssa) g_ssa[idx] += b_ssa_g;
    const int t_idx = cell_lay * gpt_tile + gl;
    if (tmp_mu0) tmp_mu0[t_idx] = b_mu0_lay;
    if (tmp_fz_tau) tmp_fz_tau[t_idx] = b_fz_tc * m_f;
    if (tmp_fz_ssa) tmp_fz_ssa[t_idx] = b_fz_wc;
    if (tmp_fz_asy) tmp_fz_asy[t_idx] = b_fz_gc;
  }

  // Top direct beam boundary: direct_a[nlay] = direct_c[nlay] = inc_flux[spec] * mu0[col, nlay-1]
  const double b_top = bar_direct_a[nlay] + bar_direct_c[nlay];
  if (g_inc_flux) g_inc_flux[spec] += b_top * (double)mu0[col * nlay + nlay - 1];
  if (tmp_mu0) tmp_mu0[(col * nlay + nlay - 1) * gpt_tile + gl] += b_top * (double)inc_flux[spec];
}

// Stage 2: 1 thread per (col, lay), deterministic gather over gl = 0..n_gl-1
extern "C" __global__ void rrtmgp_sw_2stream_pair_bwd_gather_lay(
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const int* fz_gpt_bands, int fz_nband,
    const double* tmp_mu0, const double* tmp_fz_tau,
    const double* tmp_fz_ssa, const double* tmp_fz_asy,
    double* g_mu0, double* g_fz_tau, double* g_fz_ssa, double* g_fz_asy) {
  const int cell = blockDim.x * blockIdx.x + threadIdx.x;
  if (cell >= ncol * nlay) return;
  const int n_gl = min(gpt_tile, ngpt - gpt0);
  const int base = cell * gpt_tile;

  if (g_mu0 && tmp_mu0) {
    double s = 0.0;
    for (int gl = 0; gl < n_gl; ++gl) s += tmp_mu0[base + gl];
    g_mu0[cell] += s;
  }
  if (g_fz_tau || g_fz_ssa || g_fz_asy) {
    double btau[32], bssa[32], basy[32];
    for (int b = 0; b < fz_nband; ++b) { btau[b] = 0.0; bssa[b] = 0.0; basy[b] = 0.0; }
    for (int gl = 0; gl < n_gl; ++gl) {
      const int b = fz_gpt_bands[gpt0 + gl];
      if (tmp_fz_tau) btau[b] += tmp_fz_tau[base + gl];
      if (tmp_fz_ssa) bssa[b] += tmp_fz_ssa[base + gl];
      if (tmp_fz_asy) basy[b] += tmp_fz_asy[base + gl];
    }
    for (int b = 0; b < fz_nband; ++b) {
      if (g_fz_tau) g_fz_tau[cell * fz_nband + b] += btau[b];
      if (g_fz_ssa) g_fz_ssa[cell * fz_nband + b] += bssa[b];
      if (g_fz_asy) g_fz_asy[cell * fz_nband + b] += basy[b];
    }
  }
}

// Exact JVP for rrtmgp_sw_2stream_pair (1 thread per col, DualN<1> forward sweep)
extern "C" __global__ void rrtmgp_sw_2stream_pair_jvp(
    const float* tau, const float* ssa, const float* mu0,
    const float* sfc_alb_dir, const float* sfc_alb_dif, const float* inc_flux,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const float* fz_cld_tau, const float* fz_cld_ssa, const float* fz_cld_asy,
    const int* fz_gpt_bands, const unsigned char* fz_mask,
    int fz_nband, int fz_have_mask, float zero_val,
    const double* d_tau, const double* d_ssa, const double* d_mu0,
    const double* d_sfc_alb_dir, const double* d_sfc_alb_dif, const double* d_inc_flux,
    const double* d_fz_tau, const double* d_fz_ssa, const double* d_fz_asy,
    double* j_part_up, double* j_part_dn, double* j_part_dir,
    double* j_clr_up, double* j_clr_dn) {
  const int col = blockDim.x * blockIdx.x + threadIdx.x;
  if (col >= ncol || nlay > RRTMGP_MAX_LAYERS) return;
  const int nlev = nlay + 1;
  const int n_gl = min(gpt_tile, ngpt - gpt0);

  double acc_up[RRTMGP_MAX_LAYERS + 1], acc_dn[RRTMGP_MAX_LAYERS + 1], acc_dir[RRTMGP_MAX_LAYERS + 1];
  for (int lev = 0; lev < nlev; ++lev) { acc_up[lev] = 0.0; acc_dn[lev] = 0.0; acc_dir[lev] = 0.0; }
  double acc_cup_top = 0.0, acc_cup_sfc = 0.0, acc_cdn_top = 0.0, acc_cdn_sfc = 0.0;

  for (int gl = 0; gl < n_gl; ++gl) {
    const int gpt = gpt0 + gl;
    const int spec = col * ngpt + gpt;

    DualN<1> rd_a[RRTMGP_MAX_LAYERS], td_a[RRTMGP_MAX_LAYERS], sdn_a[RRTMGP_MAX_LAYERS], sup_a[RRTMGP_MAX_LAYERS];
    DualN<1> rd_c[RRTMGP_MAX_LAYERS], td_c[RRTMGP_MAX_LAYERS], sdn_c[RRTMGP_MAX_LAYERS], sup_c[RRTMGP_MAX_LAYERS];
    DualN<1> dir_a[RRTMGP_MAX_LAYERS + 1], dir_c[RRTMGP_MAX_LAYERS + 1];
    DualN<1> ax_a[RRTMGP_MAX_LAYERS + 1], ay_a[RRTMGP_MAX_LAYERS + 1];
    DualN<1> ax_c[RRTMGP_MAX_LAYERS + 1], ay_c[RRTMGP_MAX_LAYERS + 1];

    DualN<1> inc_f; inc_f.v = (double)inc_flux[spec]; inc_f.d[0] = d_inc_flux ? d_inc_flux[spec] : 0.0;
    DualN<1> mu_top; mu_top.v = (double)mu0[col * nlay + nlay - 1]; mu_top.d[0] = d_mu0 ? d_mu0[col * nlay + nlay - 1] : 0.0;
    dir_a[nlay] = inc_f * mu_top;
    dir_c[nlay] = dir_a[nlay];

    for (int j = 0; j < nlay; ++j) {
      const int lay = nlay - j - 1;
      const int cell_lay = col * nlay + lay;
      const int idx = cell_lay * ngpt + gpt;
      const int fz_band = cell_lay * fz_nband + fz_gpt_bands[gpt];
      const double m_f = fz_have_mask ? (double)fz_mask[idx] : 1.0;

      DualN<1> tg; tg.v = (double)tau[idx]; tg.d[0] = d_tau ? d_tau[idx] : 0.0;
      DualN<1> sg; sg.v = (double)ssa[idx]; sg.d[0] = d_ssa ? d_ssa[idx] : 0.0;
      DualN<1> tc; tc.v = (double)fz_cld_tau[fz_band] * m_f; tc.d[0] = (d_fz_tau ? d_fz_tau[fz_band] : 0.0) * m_f;
      DualN<1> wc; wc.v = (double)fz_cld_ssa[fz_band]; wc.d[0] = d_fz_ssa ? d_fz_ssa[fz_band] : 0.0;
      DualN<1> gc; gc.v = (double)fz_cld_asy[fz_band]; gc.d[0] = d_fz_asy ? d_fz_asy[fz_band] : 0.0;
      DualN<1> mu_l; mu_l.v = (double)mu0[cell_lay]; mu_l.d[0] = d_mu0 ? d_mu0[cell_lay] : 0.0;
      const bool lit = (mu0[cell_lay] > 0.0f);

      DualN<1> ts, ws, gs, rdr, tdr, tn;
      SW_CO(1)
      sw_pair_combine_dn<1>(tg, sg, tc, wc, gc, ts, ws, gs SW_CO_ARG);
      sw_pair_layer_dn<1>(ts, ws, gs, mu_l, rd_a[lay], td_a[lay], rdr, tdr, tn SW_CO_ARG);
      sup_a[lay] = lit ? (rdr * dir_a[lay + 1]) : DualN<1>(0.0);
      sdn_a[lay] = lit ? (tdr * dir_a[lay + 1]) : DualN<1>(0.0);
      dir_a[lay] = tn * dir_a[lay + 1];

      sw_pair_combine_dn<1>(tg, sg, DualN<1>((double)zero_val), DualN<1>((double)zero_val), DualN<1>((double)zero_val), ts, ws, gs SW_CO_ARG);
      sw_pair_layer_dn<1>(ts, ws, gs, mu_l, rd_c[lay], td_c[lay], rdr, tdr, tn SW_CO_ARG);
      sup_c[lay] = lit ? (rdr * dir_c[lay + 1]) : DualN<1>(0.0);
      sdn_c[lay] = lit ? (tdr * dir_c[lay + 1]) : DualN<1>(0.0);
      dir_c[lay] = tn * dir_c[lay + 1];
    }

    const bool lit_sfc = (mu0[col * nlay] > 0.0f);
    DualN<1> alb_dir; alb_dir.v = (double)sfc_alb_dir[spec]; alb_dir.d[0] = d_sfc_alb_dir ? d_sfc_alb_dir[spec] : 0.0;
    DualN<1> alb_dif; alb_dif.v = (double)sfc_alb_dif[spec]; alb_dif.d[0] = d_sfc_alb_dif ? d_sfc_alb_dif[spec] : 0.0;
    ax_a[0] = alb_dif; ay_a[0] = lit_sfc ? (dir_a[0] * alb_dir) : DualN<1>(0.0);
    ax_c[0] = alb_dif; ay_c[0] = lit_sfc ? (dir_c[0] * alb_dir) : DualN<1>(0.0);

    for (int lev = 0; lev < nlay; ++lev) {
      DualN<1> dn_a = 1.0 / (1.0 - rd_a[lev] * ax_a[lev]);
      ax_a[lev + 1] = rd_a[lev] + td_a[lev] * td_a[lev] * ax_a[lev] * dn_a;
      ay_a[lev + 1] = sup_a[lev] + td_a[lev] * dn_a * (ay_a[lev] + ax_a[lev] * sdn_a[lev]);

      DualN<1> dn_c = 1.0 / (1.0 - rd_c[lev] * ax_c[lev]);
      ax_c[lev + 1] = rd_c[lev] + td_c[lev] * td_c[lev] * ax_c[lev] * dn_c;
      ay_c[lev + 1] = sup_c[lev] + td_c[lev] * dn_c * (ay_c[lev] + ax_c[lev] * sdn_c[lev]);
    }

    DualN<1> dnv(0.0), dnv_c(0.0);
    DualN<1> upv = ay_a[nlay], upv_c = ay_c[nlay];
    acc_up[nlay] += upv.d[0];
    acc_dn[nlay] += dir_a[nlay].d[0];
    acc_dir[nlay] += dir_a[nlay].d[0];
    acc_cup_top += upv_c.d[0];
    acc_cdn_top += dir_c[nlay].d[0];

    for (int lev = nlay - 1; lev >= 0; --lev) {
      DualN<1> dn_a = 1.0 / (1.0 - rd_a[lev] * ax_a[lev]);
      dnv = (td_a[lev] * dnv + rd_a[lev] * ay_a[lev] + sdn_a[lev]) * dn_a;
      upv = dnv * ax_a[lev] + ay_a[lev];

      DualN<1> dn_c = 1.0 / (1.0 - rd_c[lev] * ax_c[lev]);
      dnv_c = (td_c[lev] * dnv_c + rd_c[lev] * ay_c[lev] + sdn_c[lev]) * dn_c;
      upv_c = dnv_c * ax_c[lev] + ay_c[lev];

      acc_up[lev] += upv.d[0];
      acc_dn[lev] += dnv.d[0] + dir_a[lev].d[0];
      acc_dir[lev] += dir_a[lev].d[0];
      if (lev == 0) {
        acc_cup_sfc += upv_c.d[0];
        acc_cdn_sfc += dnv_c.d[0] + dir_c[0].d[0];
      }
    }
  }

  for (int lev = 0; lev < nlev; ++lev) {
    j_part_up[col * nlev + lev] = acc_up[lev];
    j_part_dn[col * nlev + lev] = acc_dn[lev];
    j_part_dir[col * nlev + lev] = acc_dir[lev];
    j_clr_up[col * nlev + lev] = 0.0;
    j_clr_dn[col * nlev + lev] = 0.0;
  }
  j_clr_up[col * nlev + nlay] = acc_cup_top;
  j_clr_up[col * nlev + 0] = acc_cup_sfc;
  j_clr_dn[col * nlev + nlay] = acc_cdn_top;
  j_clr_dn[col * nlev + 0] = acc_cdn_sfc;
}
