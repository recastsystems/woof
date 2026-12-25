"""Specialized binary32 fused 3-pass TEMPO v3.2.5 kernel for GFS v17.

Only enters when:
  * fast numerics (binary32, TEMPO v3.2.5)
  * aerosolaware == False, hailaware == False, hailhyperaware == False
  * semi_sedi == 1 (GFS sedi_semi: rain + graupel semi-Lagrangian, snow/ice/cloud explicit)
  * adapter mode (float32 theta + Exner) with direct output pointers
  * no surface aerosol emission, no ml_for_bl_nc, no refl10cm_from_melting

Leaves strict FP64, tempo_edmf, hrrrv5, and every file in
``woof/core/kernels/tempo325/`` (pinned by adjoint PINS.json) completely untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

#: Binary32 throughout but for one place, the answers at the floors r1 and r2 between the rain fall's sub-steps, so the
#: unit marks its own widths: the binary32 rewrite of the compile boundary (woof.fp32) would take that place's binary64
#: away, and with it 2 % of the rain at the ground.
KERNEL_GFS_FAST = r"""
#define GPUWM_OWN_WIDTHS 1
#include "tempo_common.cuh"

// Table-index helpers (binary32 transliteration of tempo_processes.cuh:99-196)
TEMPO_HD int gfs_decade(float x, int m) {
  int n = m - 1;
  for (int nn = m - 1; nn <= m + 1; ++nn) {
    n = nn;
    float p10 = tpowi(10.0f, nn);
    float r = x / p10;
    if (r >= 1.0f && r < 10.0f) break;
  }
  return n;
}

TEMPO_HDN inline void gfs_get_snow_idx(const TempoParams& P, float rs, int* idx_s) {
  int nis = tnint(tempo_log10(rs));
  int n = gfs_decade(rs, nis);
  int v = (int)(rs / tpowi(10.0f, n)) + 9 * (n - PI(nis2));
  *idx_s = imax(1, imin(v, PI(ntb_s)));
}

TEMPO_HDN inline void gfs_get_temp_idx(const TempoParams& P, float tempk, int* idx_t) {
  float tempc = tempk - PS(t0);
  int v = (int)__fdiv_rn(tempc - 2.5f, 5.0f) - 1;
  v = imax(1, -v);
  *idx_t = imin(v, PI(ntb_t));
}

TEMPO_HDN inline void gfs_get_rain_idx(const TempoParams& P, float rr, float ilamr,
                                       int* idx_r, int* idx_r1) {
  int nir = tnint(tempo_log10(rr));
  int n = gfs_decade(rr, nir);
  int v = (int)(rr / tpowi(10.0f, n)) + 9 * (n - PI(nir2));
  *idx_r = imax(1, imin(v, PI(ntb_r)));

  float lamr = 1.0f / ilamr;
  float lam_exp = lamr * tempo_pow((PA1(crg, 3) * PS(org2) * PS(org1)), PS(bm_r));
  float n0_exp = PS(org1) * rr / PS(am_r) * tempo_pow(lam_exp, PA1(cre, 1));
  nir = tnint(tempo_log10(n0_exp));
  n = gfs_decade(n0_exp, nir);
  v = (int)(n0_exp / tpowi(10.0f, n)) + 9 * (n - PI(nir3));
  *idx_r1 = imax(1, imin(v, PI(ntb_r1)));
}

TEMPO_HDN inline void gfs_get_graupel_idx(const TempoParams& P, float rg, float ilamg,
                                          int idx, int* idx_g, int* idx_g1) {
  int nig = tnint(tempo_log10(rg));
  int n = gfs_decade(rg, nig);
  int v = (int)(rg / tpowi(10.0f, n)) + 9 * (n - PI(nig2));
  *idx_g = imax(1, imin(v, PI(ntb_g)));

  float lamg = 1.0f / ilamg;
  float lam_exp = lamg * tempo_pow((PA2(cgg, 3, 1) * PS(ogg2) * PS(ogg1)), PS(bm_g));
  float n0_exp = PS(ogg1) * rg / PA1(am_g, idx) * tempo_pow(lam_exp, PA2(cge, 1, 1));
  nig = tnint(tempo_log10(n0_exp));
  n = gfs_decade(n0_exp, nig);
  v = (int)(n0_exp / tpowi(10.0f, n)) + 9 * (n - PI(nig3));
  *idx_g1 = imax(1, imin(v, PI(ntb_g1)));
}

TEMPO_HDN inline void gfs_get_cloud_idx(const TempoParams& P, float rc, float nc,
                                        int* idx_c, int* idx_n) {
  int nic = tnint(tempo_log10(rc));
  int n = gfs_decade(rc, nic);
  int v = (int)(rc / tpowi(10.0f, n)) + 9 * (n - PI(nic2));
  *idx_c = imax(1, imin(v, PI(ntb_c)));

  v = tnint(1.0f + (float)PI(nbc) * tempo_log(nc / PA1(t_nc, 1)) / PS(nic1));
  *idx_n = imax(1, imin(v, PI(nbc)));
}

TEMPO_HDN inline void gfs_get_ice_idx(const TempoParams& P, float ri, float ni,
                                      int* idx_i, int* idx_i1) {
  int nii = tnint(tempo_log10(ri));
  int n = gfs_decade(ri, nii);
  int v = (int)(ri / tpowi(10.0f, n)) + 9 * (n - PI(nii2));
  *idx_i = imax(1, imin(v, PI(ntb_i)));

  nii = tnint(tempo_log10(ni));
  n = gfs_decade(ni, nii);
  v = (int)(ni / tpowi(10.0f, n)) + 9 * (n - PI(nii3));
  *idx_i1 = imax(1, imin(v, PI(ntb_i1)));
}

TEMPO_HDN inline void gfs_get_in_idx(const TempoParams& P, float xni, int* idx_in) {
  if (xni > PA1(nt_in, 1)) {
    int niin = tnint(tempo_log10(xni));
    int n = gfs_decade(xni, niin);
    int v = (int)(xni / tpowi(10.0f, n)) + 9 * (n - PI(niin2));
    *idx_in = imax(1, imin(v, PI(ntb_in)));
  } else {
    *idx_in = 1;
  }
}

// Fast guarded snow moments: only computes requested moments, skips unused pow(10, loga_)!
TEMPO_HDN inline void gfs_snow_moments(
    const TempoParams& P, float rs, float tc,
    float* smob, float* smoc, float* ns, float* smo0,
    float* smo1, float* smo2, float* smoe, float* smof, float* smoz) {
  const float bm_s = PS(bm_s);
  const float tc2 = tc * tc;
  const float tc3 = tc2 * tc;
#define SA(i) PA1(sa, i)
#define SB(i) PA1(sb, i)
  float sb_val = rs * PS(oams);
  *smob = sb_val;
  float smo2_;
#define GFS_LOGA(cc) (SA(1) + SA(2) * tc + SA(3) * (cc) + SA(4) * tc * (cc) + SA(5) * tc2 \
                    + SA(6) * (cc) * (cc) + SA(7) * tc2 * (cc) + SA(8) * tc * (cc) * (cc) \
                    + SA(9) * tc3 + SA(10) * (cc) * (cc) * (cc))
#define GFS_BVAL(cc) (SB(1) + SB(2) * tc + SB(3) * (cc) + SB(4) * tc * (cc) + SB(5) * tc2 \
                    + SB(6) * (cc) * (cc) + SB(7) * tc2 * (cc) + SB(8) * tc * (cc) * (cc) \
                    + SB(9) * tc3 + SB(10) * (cc) * (cc) * (cc))
  if (bm_s > 2.0f - 1.e-3f && bm_s < 2.0f + 1.e-3f) {
    float a_ = tempo_pow(10.0f, GFS_LOGA(bm_s));
    float b_ = GFS_BVAL(bm_s);
    smo2_ = tempo_pow(sb_val / a_, 1.0f / b_);
  } else {
    smo2_ = sb_val;
  }
  if (smo2) *smo2 = smo2_;
#define GFS_SNOW_MOM(cc, dst) do {                                         \
    float _c = (cc);                                                       \
    float _a = tempo_pow(10.0f, GFS_LOGA(_c));                             \
    float _b = GFS_BVAL(_c);                                               \
    *(dst) = _a * tempo_pow(smo2_, _b);                                    \
  } while (0)
  float sc_val = 0.0f;
  if (smoc || ns) {
    GFS_SNOW_MOM(PA1(cse, 1), &sc_val);
    if (smoc) *smoc = sc_val;
  }
  if (smo0) {
    float a_ = tempo_pow(10.0f, SA(1) + SA(2) * tc + SA(5) * tc2 + SA(9) * tc3);
    float b_ = SB(1) + SB(2) * tc + SB(5) * tc2 + SB(9) * tc3;
    *smo0 = a_ * tempo_pow(smo2_, b_);
  }
  if (smo1) {
    float loga_ = SA(1) + SA(2) * tc + SA(3) + SA(4) * tc + SA(5) * tc2 + SA(6)
                + SA(7) * tc2 + SA(8) * tc + SA(9) * tc3 + SA(10);
    float a_ = tempo_pow(10.0f, loga_);
    float b_ = SB(1) + SB(2) * tc + SB(3) + SB(4) * tc + SB(5) * tc2 + SB(6)
             + SB(7) * tc2 + SB(8) * tc + SB(9) * tc3 + SB(10);
    *smo1 = a_ * tempo_pow(smo2_, b_);
  }
  if (ns) {
    float m0 = sb_val / sc_val;
    float mrat = sb_val * m0 * m0 * m0;
    float slam1 = m0 * PS(lam0);
    float slam2 = m0 * PS(lam1);
    *ns = mrat * PS(kap0) / slam1
        + mrat * PS(kap1) * tempo_pow(m0, PS(mu_s)) * PA1(csg, 15) / tempo_pow(slam2, PA1(cse, 15));
  }
  if (smoe) GFS_SNOW_MOM(PA1(cse, 13), smoe);
  if (smof) GFS_SNOW_MOM(PA1(cse, 16), smof);
  if (smoz) GFS_SNOW_MOM(PA1(cse, 3), smoz);
#undef GFS_SNOW_MOM
#undef GFS_LOGA
#undef GFS_BVAL
#undef SA
#undef SB
}

// Level-local t1_subl (0 B stack frame!)
TEMPO_HDN inline float gfs_t1_subl_k(
    const TempoParams& P, float rho_k, float temp_k, float qvsi_k,
    float tcond_k, float diffu_k, float ssati_k) {
  float otemp = 1.0f / temp_k;
  float rvs = rho_k * qvsi_k;
  float lsub = PS(lsub), orv = PS(orv);
  float term = otemp * (lsub * otemp * orv - 1.0f);
  float rvs_p = rvs * term;
  float rvs_pp = rvs * (term * term + (-2.0f * lsub * otemp * otemp * otemp * orv) + otemp * otemp);
  float gamsc = lsub * diffu_k / tcond_k * rvs_p;
  float gfac = gamsc / (1.0f + gamsc);
  float alphsc = tmax(1.e-9f, 0.5f * gfac * gfac * rvs_pp / rvs_p * rvs / rvs_p);
  float xsat = fabsf(ssati_k) < 1.e-9f ? 0.0f : ssati_k;
  float ax = alphsc * xsat;
  return 4.0f * PS(pi) * (1.0f - ax + 2.0f * ax * ax - 5.0f * ax * ax * ax) / (1.0f + gamsc);
}

// Bitmask for 1-based levels k=1..nz (1 register for nz<=63, 3 for nz<=190)
#if TEMPO_NZ_MAX <= 63
struct GfsMask {
  unsigned long long w0;
  TEMPO_HD void clear() { w0 = 0ULL; }
  TEMPO_HD void set(int k) { w0 |= (1ULL << k); }
  TEMPO_HD void clr(int k) { w0 &= ~(1ULL << k); }
  TEMPO_HD bool get(int k) const { return (w0 >> k) & 1ULL; }
  TEMPO_HD bool any() const { return w0 != 0ULL; }
};
#else
struct GfsMask {
  unsigned long long w[3];
  TEMPO_HD void clear() { w[0] = 0ULL; w[1] = 0ULL; w[2] = 0ULL; }
  TEMPO_HD void set(int k) { w[k >> 6] |= (1ULL << (k & 63)); }
  TEMPO_HD void clr(int k) { w[k >> 6] &= ~(1ULL << (k & 63)); }
  TEMPO_HD bool get(int k) const { return (w[k >> 6] >> (k & 63)) & 1ULL; }
  TEMPO_HD bool any() const { return (w[0] | w[1] | w[2]) != 0ULL; }
};
#endif

// Compact per-tile work struct for GFS v17: ONLY 33 tiled arrays (~7.6 KiB/col vs 49 KiB/col!)
#define GFS_WORK_ARRAYS(WA) \
  WA(temp) WA(qv) WA(rho) \
  WA(tten) WA(qvten) WA(qcten) WA(qiten) WA(qrten) WA(qsten) WA(qgten) WA(niten) WA(nrten) WA(ncten) \
  WA(rc) WA(ri) WA(rr) WA(rs) WA(rg) WA(ni) WA(nr) \
  WA(ilamc) WA(ilami) WA(ilamr) WA(ilamg) \
  WA(vtboost) WA(vtrr) \
  WA(sl_zi) WA(sl_za) WA(sl_dza) WA(sl_qa) WA(sl_qmi) WA(sl_qpi) WA(vt1) WA(vt2)

struct TempoWorkGfs {
#define GFS_WA_MEMBER(name) TCol<float> name;
  GFS_WORK_ARRAYS(GFS_WA_MEMBER)
#undef GFS_WA_MEMBER
};

// Level-local scalar check_and_update helpers (single-moment cloud nc_k = the column's droplet number,
// single-moment graupel idx = idx_bg1)
// Where a process uses a species up, TEMPO's binary64 start value plus tendency reads back 1e-16 of the start, below its
// floor r1, and the level holds none.  In binary32 the same sum leaves up to 2.4e-7 of the start, above r1 wherever the
// level held more than 1e-5: melted snow counted as snow, fell at a speed of its own instead of the speed of the snow
// above, and the snow at the ground left the spread of the binary64 column in 32 of 2,867 and 40 of 3,072 real columns, by
// up to 40 mm a day.  What reads back below 5e-7 of the start (eight roundings) is therefore none.
static constexpr float gfs_used_up = 5.0e-7f;

TEMPO_HDN inline bool gfs_cloud_check_k(
    const TempoParams& P, float nc_k, float dt_, float odt_, float rho_k,
    float& qc_k, float& qcten_k, float& rc_k, float& ilamc_k, float& mvd_c_k) {
  float qnew = qc_k + qcten_k * dt_;
  if (qnew > tmax(PS(r1), gfs_used_up * qc_k)) {
    rc_k = qnew * rho_k;
    qc_k = qnew;
    int nu_c = get_nuc(P, nc_k);
    float lamc = tempo_pow((nc_k * PS(am_r) * PA2(ccg, 2, nu_c) * PA1(ocg1, nu_c) / rc_k), PS(obmr));
    ilamc_k = 1.0f / lamc;
    mvd_c_k = tmax(tmin((3.0f + (float)nu_c + 0.672f) * ilamc_k, PS(d0r)), PS(d0c));
    return true;
  } else {
    rc_k = PS(r1);
    mvd_c_k = PS(d0c);
    ilamc_k = 0.0f;
    qcten_k = -qc_k * odt_;
    qc_k = 0.0f;
    return false;
  }
}

TEMPO_HDN inline bool gfs_rain_check_k(
    const TempoParams& P, float dt_, float odt_, float rho_k,
    float& qr_k, float& nr_k, float& qrten_k, float& nrten_k,
    float& rr_k, float& nr_rho_k, float& ilamr_k, float& mvd_r_k) {
  float qnew = qr_k + qrten_k * dt_;
  if (qnew > tmax(PS(r1), gfs_used_up * qr_k)) {
    bool hit_limit = false;
    rr_k = qnew * rho_k;
    qr_k = qnew;
    nr_rho_k = tmax(PS(r2), (nr_k + nrten_k * dt_) * rho_k);
    float lamr;
    if (nr_rho_k <= PS(r2)) {
      hit_limit = true;
      mvd_r_k = 1.0e-3f;
      lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
      nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
    }
    lamr = tempo_pow((PS(am_r) * PA1(crg, 3) * PS(org2) * nr_rho_k / rr_k), PS(obmr));
    mvd_r_k = (3.0f + PS(mu_r) + 0.672f) / lamr;
    if (mvd_r_k > PS(d0r_max)) {
      hit_limit = true;
      mvd_r_k = PS(d0r_max);
      lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
      nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
    } else if (mvd_r_k < PS(d0r) * 0.75f) {
      hit_limit = true;
      mvd_r_k = PS(d0r) * 0.75f;
      lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
      nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
    }
    if (hit_limit) nrten_k = (nr_rho_k / rho_k - nr_k) * odt_;
    nr_k = PA1(crg, 2) * PS(org3) * qr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
    ilamr_k = 1.0f / lamr;
    return true;
  } else {
    rr_k = PS(r1);
    nr_rho_k = PS(r2);
    mvd_r_k = PS(d0r);
    ilamr_k = 0.0f;
    qrten_k = -qr_k * odt_;
    nrten_k = -nr_k * odt_;
    qr_k = 0.0f;
    nr_k = 0.0f;
    return false;
  }
}

TEMPO_HDN inline bool gfs_ice_check_k(
    const TempoParams& P, float dt_, float odt_, float rho_k,
    float& qi_k, float& ni_k, float& qiten_k, float& niten_k,
    float& ri_k, float& ni_rho_k, float& ilami_k) {
  float qnew = qi_k + qiten_k * dt_;
  if (qnew > tmax(PS(r1), gfs_used_up * qi_k)) {
    bool hit_limit = false;
    ri_k = qnew * rho_k;
    qi_k = qnew;
    ni_rho_k = tmax(PS(r2), (ni_k + niten_k * dt_) * rho_k);
    float lami;
    if (ni_rho_k <= PS(r2)) {
      hit_limit = true;
      lami = __fdiv_rn(PA1(cie, 2), 5.e-6f);
      ni_rho_k = tmin(PS(max_ni), PA1(cig, 1) * PS(oig2) * ri_k / PS(am_i) * tempo_pow(lami, PS(bm_i)));
    }
    lami = tempo_pow((PS(am_i) * PA1(cig, 2) * PS(oig1) * ni_rho_k / ri_k), PS(obmi));
    float xdi = (PS(bm_i) + PS(mu_i) + 1.0f) / lami;
    if (xdi < 5.e-6f) {
      hit_limit = true;
      lami = __fdiv_rn(PA1(cie, 2), 5.e-6f);
      ni_rho_k = tmin(PS(max_ni), PA1(cig, 1) * PS(oig2) * ri_k / PS(am_i) * tempo_pow(lami, PS(bm_i)));
    } else if (xdi > PS(d0s)) {
      hit_limit = true;
      lami = PA1(cie, 2) / PS(d0s);
      ni_rho_k = PA1(cig, 1) * PS(oig2) * ri_k / PS(am_i) * tempo_pow(lami, PS(bm_i));
    }
    if (hit_limit) niten_k = (ni_rho_k / rho_k - ni_k) * odt_;
    ni_k = tmax(PS(r2) / rho_k,
        tmin(PA1(cig, 1) * PS(oig2) * qi_k / PS(am_i) * tempo_pow(lami, PS(bm_i)), PS(max_ni) / rho_k));
    ilami_k = 1.0f / lami;
    return true;
  } else {
    ri_k = PS(r1);
    ni_rho_k = PS(r2);
    ilami_k = 0.0f;
    qiten_k = -qi_k * odt_;
    niten_k = -ni_k * odt_;
    qi_k = 0.0f;
    ni_k = 0.0f;
    return false;
  }
}

TEMPO_HDN inline bool gfs_snow_check_k(
    const TempoParams& P, float dt_, float odt_, float rho_k,
    float& qs_k, float& qsten_k, float& rs_k) {
  float qnew = qs_k + qsten_k * dt_;
  if (qnew > tmax(PS(r1), gfs_used_up * qs_k)) {
    rs_k = qnew * rho_k;
    qs_k = qnew;
    return true;
  } else {
    rs_k = PS(r1);
    qsten_k = -qs_k * odt_;
    qs_k = 0.0f;
    return false;
  }
}

TEMPO_HDN inline bool gfs_graupel_check_k(
    const TempoParams& P, float dt_, float odt_, float rho_k, int idx_bg1,
    float& qg_k, float& qgten_k, float& rg_k, float& ng_k, float& ilamg_k) {
  float qnew = qg_k + qgten_k * dt_;
  if (qnew > tmax(PS(r1), gfs_used_up * qg_k)) {
    rg_k = qnew * rho_k;
    qg_k = qnew;
    float ygra1 = tempo_log10(tmax(1.e-9f, rg_k));
    float zans1 = 3.4f + (2.0f / 7.0f) * (ygra1 + 8.0f);
    float n0_exp = tmax(PS(gonv_min), tmin(tempo_pow(10.0f, zans1), PS(gonv_max)));
    float lam_exp = tempo_pow((n0_exp * PA1(am_g, idx_bg1) * PA2(cgg, 1, 1) / rg_k), PS(oge1));
    float lamg = lam_exp * tempo_pow((PA2(cgg, 3, 1) * PS(ogg2) * PS(ogg1)), PS(obmg));
    ng_k = PA2(cgg, 2, 1) * PS(ogg3) * rg_k * tempo_pow(lamg, PS(bm_g)) / PA1(am_g, idx_bg1);
    ilamg_k = 1.0f / lamg;
    return true;
  } else {
    rg_k = PS(r1);
    ng_k = PS(r2);
    ilamg_k = 0.0f;
    qgten_k = -qg_k * odt_;
    qg_k = 0.0f;
    return false;
  }
}

// The rain check of a level the first semi-Lagrangian sub-step emptied to the floor, with the rain content and
// number given (see "trace rain" in pass 2): TEMPO's number and size limits as gfs_rain_check_k applies them.
TEMPO_HDN inline void gfs_rain_trace_k(
    const TempoParams& P, float odt_, float rho_k, float nr_k, float rr_k, float nr_in,
    float& nrten_k, float& nr_rho_k, float& ilamr_k) {
  bool hit_limit = false;
  float mvd_r_k, lamr;
  nr_rho_k = tmax(PS(r2), nr_in);
  if (nr_rho_k <= PS(r2)) {
    hit_limit = true;
    mvd_r_k = 1.0e-3f;
    lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
    nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
  }
  lamr = tempo_pow((PS(am_r) * PA1(crg, 3) * PS(org2) * nr_rho_k / rr_k), PS(obmr));
  mvd_r_k = (3.0f + PS(mu_r) + 0.672f) / lamr;
  if (mvd_r_k > PS(d0r_max)) {
    hit_limit = true;
    mvd_r_k = PS(d0r_max);
    lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
    nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
  } else if (mvd_r_k < PS(d0r) * 0.75f) {
    hit_limit = true;
    mvd_r_k = PS(d0r) * 0.75f;
    lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
    nr_rho_k = PA1(crg, 2) * PS(org3) * rr_k * tempo_pow(lamr, PS(bm_r)) / PS(am_r);
  }
  if (hit_limit) nrten_k = (nr_rho_k / rho_k - nr_k) * odt_;
  ilamr_k = 1.0f / lamr;
}

// Explicit sedimentation (uses scalar sr_above -> ZERO sed_r array!)
TEMPO_HDN inline void gfs_sedimentation(
    const TempoParams& P, const TempoCtx& C, int nz, int nt, long long g,
    TCol<float>& xr, const TCol<float>& vt, const float* __restrict__ dz_g,
    const TCol<float>& rho, TCol<float>& xten,
    float limit, int steps, int ktop_sedi, float* precip) {
  const float inv_steps = 1.0f / (float)steps;
  const float dt_sub = C.global_dt * inv_steps;
  const float steps_odt = (float)steps * C.global_inverse_dt;
  const bool closed = C.rain_snow_closed_flag != 0;
  float dz_k = __ldg(&dz_g[(long long)(nz - 1) * nt + g]);
  float xr_k = xr[nz];
  float sr_k = vt[nz] * xr_k;
  if (closed) sr_k = tmin(sr_k, xr_k * dz_k * steps_odt);
  float odz = 1.0f / dz_k;
  float orho = 1.0f / rho[nz];
  xten[nz] = xten[nz] - sr_k * odz * inv_steps * orho;
  xr[nz] = tmax(limit, xr_k - sr_k * odz * dt_sub);
  float sr_above = sr_k;
  if (ktop_sedi < nz - 1) {
    int ka = ktop_sedi + 1;
    float dz_a = __ldg(&dz_g[(long long)(ka - 1) * nt + g]);
    float xr_a = xr[ka];
    sr_above = vt[ka] * xr_a;
    if (closed) sr_above = tmin(sr_above, xr_a * dz_a * steps_odt);
  }
  float sr_1 = 0.0f;
  for (int k = ktop_sedi; k >= 1; --k) {
    dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
    xr_k = xr[k];
    sr_k = vt[k] * xr_k;
    if (closed) sr_k = tmin(sr_k, xr_k * dz_k * steps_odt);
    if (k == 1) sr_1 = sr_k;
    odz = 1.0f / dz_k;
    orho = 1.0f / rho[k];
    xten[k] = xten[k] + (sr_above - sr_k) * odz * inv_steps * orho;
    xr[k] = tmax(limit, xr_k + (sr_above - sr_k) * odz * dt_sub);
    sr_above = sr_k;
  }
  if (precip != nullptr) {
    if (xr[1] > PS(low_limit_mass_for_precip)) {
      *precip = *precip + sr_1 * dt_sub;
    }
  }
}

// Semi-Lagrangian sedimentation (Juang & Hong 2010), 6 scratch arrays, 0 dead net_flx/precip_flx/rr_save!
TEMPO_HDN inline void gfs_semilag_sedi(
    const TempoParams& P, const TempoCtx& C, int nz, int nt, long long g,
    TempoWorkGfs& W, const float* __restrict__ dz_g, bool zi_ready,
    TCol<float>& xr, TCol<float>& xten, const TCol<float>& vt,
    int steps, float limit, float* precip) {
  TCol<float>& zi = W.sl_zi;
  TCol<float>& za = W.sl_za;
  TCol<float>& dza = W.sl_dza;
  TCol<float>& qa = W.sl_qa;
  TCol<float>& qmi = W.sl_qmi;
  TCol<float>& qpi = W.sl_qpi;
  const float inv_steps = 1.0f / (float)steps;
  const float dt_sub = C.global_dt * inv_steps;
  const float odt_sub = C.global_inverse_dt * (float)steps;
  if (!zi_ready) {
    zi[1] = 0.0f;
    for (int k = 1; k <= nz; ++k) {
      zi[k + 1] = zi[k] + __ldg(&dz_g[(long long)(k - 1) * nt + g]);
    }
    zi[nz + 2] = 0.0f;
  }
  const float fa1 = 9.0f / 16.0f, fa2 = 1.0f / 16.0f;
  float v1 = vt[1], v2 = vt[2];
  za[1] = v1;
  za[2] = (v2 == 0.0f) ? v1 : 0.5f * (v2 + v1);
  for (int k = 3; k <= nz - 1; ++k) {
    float vk = vt[k];
    if (vk == 0.0f) {
      za[k] = vt[k - 1];
    } else {
      za[k] = fa1 * (vk + vt[k - 1]) - fa2 * (vt[k + 1] + vt[k - 2]);
    }
  }
  float vnz = vt[nz];
  za[nz] = (vnz == 0.0f) ? vt[nz - 1] : 0.5f * (vnz + vt[nz - 1]);
  za[nz + 1] = vt[nz + 1];

  const float con1 = 0.05f;
  float wi_above = za[nz + 1];
  for (int k = nz; k >= 1; --k) {
    float dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
    float wi_k = za[k];
    float decfl = (wi_above - wi_k) * dt_sub / dz_k;
    if (decfl > con1) wi_k = wi_above - con1 * dz_k * odt_sub;
    za[k] = zi[k] - wi_k * dt_sub;
    wi_above = wi_k;
  }
  za[nz + 1] = zi[nz + 1] - za[nz + 1] * dt_sub;
  za[nz + 2] = zi[nz + 1];

  for (int k = 1; k <= nz + 1; ++k) dza[k] = za[k + 1] - za[k];
  for (int k = 1; k <= nz; ++k) {
    qa[k] = xr[k] * __ldg(&dz_g[(long long)(k - 1) * nt + g]) / dza[k];
  }
  qa[nz + 1] = 0.0f;
  const bool closed = C.rain_snow_closed_flag != 0;
  for (int k = 2; k <= nz; ++k) {
    float dip = (qa[k + 1] - qa[k]) / (dza[k + 1] + dza[k]);
    float dim = (qa[k] - qa[k - 1]) / (dza[k - 1] + dza[k]);
    float qak = qa[k];
    if (dip * dim <= 0.0f) {
      qmi[k] = qak;
      qpi[k] = qak;
    } else {
      float qpik = qak + 0.5f * (dip + dim) * dza[k];
      float qmik = 2.0f * qak - qpik;
      if ((closed ? qpik < 0.0f : qpik > 0.0f) || qmik < 0.0f) {
        qpik = qak;
        qmik = qak;
      }
      qpi[k] = qpik;
      qmi[k] = qmik;
    }
  }
  qpi[1] = qa[1]; qmi[1] = qa[1];
  qpi[nz + 1] = 0.0f; qmi[nz + 1] = 0.0f;

  int kb = 1, kt = 1;
  float za_top = za[nz + 1];
  for (int k = 1; k <= nz; ++k) {
    kb = imax(kb - 1, 1);
    kt = imax(kt - 1, 1);
    float zik = zi[k];
    if (zik >= za_top) break;
    for (int kk = kb; kk <= nz; ++kk) {
      if (zik <= za[kk + 1]) { kb = kk; break; }
    }
    float zik1 = zi[k + 1];
    for (int kk = kt; kk <= nz + 2; ++kk) {
      if (zik1 <= za[kk]) { kt = kk; break; }
    }
    kt = kt - 1;
    float old_xr = xr[k];
    float new_xr = old_xr;
    if (kt == kb) {
      float tl = (zik - za[kb]) / dza[kb];
      float th = (zik1 - za[kb]) / dza[kb];
      float qqd = 0.5f * (qpi[kb] - qmi[kb]);
      float qqh = qqd * th * th + qmi[kb] * th;
      float qql = qqd * tl * tl + qmi[kb] * tl;
      new_xr = (qqh - qql) / (th - tl);
    } else if (kt > kb) {
      float dzab = dza[kb];
      float tl = (zik - za[kb]) / dzab;
      float qqd = 0.5f * (qpi[kb] - qmi[kb]);
      float qql = qqd * tl * tl + qmi[kb] * tl;
      float dql = qa[kb] - qql;
      float zsum = (1.0f - tl) * dzab;
      float qsum = dql * dzab;
      for (int m = kb + 1; m <= kt - 1; ++m) {
        float dm = dza[m];
        zsum += dm;
        qsum += qa[m] * dm;
      }
      float dzat = dza[kt];
      float th = (zik1 - za[kt]) / dzat;
      qqd = 0.5f * (qpi[kt] - qmi[kt]);
      float dqh = qqd * th * th + qmi[kt] * th;
      zsum += th * dzat;
      qsum += dqh * dzat;
      new_xr = qsum / zsum;
    }
    new_xr = tmax(new_xr, limit);
    xr[k] = new_xr;
    xten[k] = xten[k] + (new_xr - old_xr) * (1.0f / W.rho[k]) * C.global_inverse_dt;
  }

  if (precip != nullptr) {
    for (int k = 1; k <= nz; ++k) {
      float zak = za[k];
      float zak1 = za[k + 1];
      if (zak < 0.0f && zak1 <= 0.0f) {
        *precip = *precip + qa[k] * dza[k];
      } else if (zak < 0.0f && zak1 > 0.0f) {
        float th = -zak / dza[k];
        float qqd = 0.5f * (qpi[k] - qmi[k]);
        float qqh = qqd * th * th + qmi[k] * th;
        *precip = *precip + qqh * dza[k];
        break;
      }
    }
  }
}

extern "C" __global__ void tempo_gfs_fast_sizes(long long* out) {
  out[0] = (sizeof(TempoWorkGfs) + TEMPO_TILE - 1) / TEMPO_TILE;
  out[1] = sizeof(TempoCtx);
  out[2] = TEMPO_NZ_MAX;
}

extern "C" __global__ void tempo_gfs_fast_step(
    const float* __restrict__ blob, TempoCtx C,
    int ncol_chunk, int nz, int c0, int nt,
    TempoWorkGfs* __restrict__ WT,
    float* __restrict__ th_g, const float* __restrict__ p_g,
    const float* __restrict__ w_g, const float* __restrict__ dz_g,
    const float* __restrict__ pii_g,
    float* __restrict__ qv_g, float* __restrict__ qc_g,
    float* __restrict__ qr_g, float* __restrict__ qi_g,
    float* __restrict__ qs_g, float* __restrict__ qg_g,
    float* __restrict__ ni_g, float* __restrict__ nr_g,
    double* __restrict__ sfc,
    float* __restrict__ refl_out,
    float* __restrict__ effc_out, float* __restrict__ effi_out, float* __restrict__ effs_out,
    const float* __restrict__ land_g) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ncol_chunk) return;
  const long long g = (long long)c0 + i;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoWorkGfs& W = TEMPO_VIEW(TempoWorkGfs, &WT[i / TEMPO_TILE], i % TEMPO_TILE);

  const float dt_ = C.global_dt;
  const float odt_ = C.global_inverse_dt;
  const float r1 = PS(r1), r2 = PS(r2), eps = PS(eps), t0 = PS(t0);
  const float min_qv = PS(min_qv), roverrv = PS(roverrv), rdry = PS(rdry);
  const float rho_not = PS(rho_not), cp_val = PS(cp), lvap0 = PS(lvap0), lsub = PS(lsub);
  const float orv = PS(orv), pi_val = PS(pi), olfus = PS(olfus);
  // The column's droplet number: TEMPO's sea value off land, its land value where no mask is given
  // (tempo.sea_droplets_mask).
  const float nt_c_l = (land_g && land_g[g] != 1.0f) ? PS(nt_c_o) : PS(nt_c_l);
  const int idx_bg1 = PI(idx_bg1);
  const bool closed = C.rain_snow_closed_flag != 0;
  const bool do_micro_flag = !C.turn_off_micro_flag;

  // Quick pre-scan to detect completely dry, subsaturated columns
  bool col_has_hydro = false;
  bool col_supersat = false;
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + g;
    float qc_v = qc_g[o], qr_v = qr_g[o], qi_v = qi_g[o], qs_v = qs_g[o], qg_v = qg_g[o];
    if (qc_v > r1 || qr_v > r1 || qi_v > r1 || qs_v > r1 || qg_v > r1) {
      col_has_hydro = true;
      break;
    }
    float temp_k = th_g[o] * __ldg(&pii_g[o]);
    float pres_k = __ldg(&p_g[o]);
    float qv_k = tmax(min_qv, qv_g[o]);
    float qvsi_k = (temp_k - t0 <= 0.0f) ? calc_rsif(pres_k, temp_k) : calc_rslf(pres_k, temp_k);
    float ssati_k = qv_k / qvsi_k - 1.0f;
    if (fabsf(ssati_k) < eps) ssati_k = 0.0f;
    if (ssati_k > 0.0f) {
      col_supersat = true;
      break;
    }
  }
  if (!col_has_hydro && !col_supersat) {
    for (int k = 1; k <= nz; ++k) {
      long long o = (long long)(k - 1) * nt + g;
      if (qc_g[o] != 0.0f) qc_g[o] = 0.0f;
      if (qr_g[o] != 0.0f) qr_g[o] = 0.0f;
      if (nr_g[o] != 0.0f) nr_g[o] = 0.0f;
      if (qi_g[o] != 0.0f) qi_g[o] = 0.0f;
      if (ni_g[o] != 0.0f) ni_g[o] = 0.0f;
      if (qs_g[o] != 0.0f) qs_g[o] = 0.0f;
      if (qg_g[o] != 0.0f) qg_g[o] = 0.0f;
      if (refl_out) refl_out[o] = -35.0f;
      if (effc_out) effc_out[o] = 0.0f;
      if (effi_out) effi_out[o] = 0.0f;
      if (effs_out) effs_out[o] = 0.0f;
    }
    for (int m = 0; m < 8; ++m) sfc[(long long)m * nt + g] = 0.0;
    return;
  }

  // =========================================================================
  // PASS 1: Fused Phase 1 (init + check + thermo + 6 processes + depletion +
  //         sum_tendencies) + Phase 2 (cloud_condensation + rain_evaporation)
  // =========================================================================
  GfsMask mask_qc, mask_qi, mask_qr, mask_qs, mask_qg, mask_prr_sml, mask_rr_evap;
  mask_qc.clear(); mask_qi.clear(); mask_qr.clear();
  mask_qs.clear(); mask_qg.clear(); mask_prr_sml.clear(); mask_rr_evap.clear();

  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + g;
    float pii_k = __ldg(&pii_g[o]);
    float t1d_k = th_g[o] * pii_k;
    float pres_k = __ldg(&p_g[o]);
    float qv1d_k = qv_g[o];
    float qc1d_k = qc_g[o];
    float qr1d_k = qr_g[o];
    float qi1d_k = qi_g[o];
    float qs1d_k = qs_g[o];
    float qg1d_k = qg_g[o];
    float ni1d_k = ni_g[o];
    float nr1d_k = nr_g[o];

    float temp_k = t1d_k;
    float qv_k = tmax(min_qv, qv1d_k);
    float rho_k = roverrv * pres_k / (rdry * temp_k * (qv_k + roverrv));

    float tten_k = 0.0f, qvten_k = 0.0f, qcten_k = 0.0f, qiten_k = 0.0f, qrten_k = 0.0f;
    float qsten_k = 0.0f, qgten_k = 0.0f, niten_k = 0.0f, nrten_k = 0.0f, ncten_k = 0.0f;
    float vtboost_k = 1.0f;

    float rr_k, nr_rho_k, ilamr_k, mvd_r_k;
    bool l_qr = gfs_rain_check_k(P, dt_, odt_, rho_k, qr1d_k, nr1d_k, qrten_k, nrten_k,
                                 rr_k, nr_rho_k, ilamr_k, mvd_r_k);
    float ri_k, ni_rho_k, ilami_k;
    bool l_qi = gfs_ice_check_k(P, dt_, odt_, rho_k, qi1d_k, ni1d_k, qiten_k, niten_k,
                                ri_k, ni_rho_k, ilami_k);
    float rs_k;
    bool l_qs = gfs_snow_check_k(P, dt_, odt_, rho_k, qs1d_k, qsten_k, rs_k);
    float rc_k, ilamc_k, mvd_c_k;
    bool l_qc = gfs_cloud_check_k(P, nt_c_l, dt_, odt_, rho_k, qc1d_k, qcten_k, rc_k, ilamc_k, mvd_c_k);
    float rg_k, ng_k, ilamg_k;
    bool l_qg = gfs_graupel_check_k(P, dt_, odt_, rho_k, idx_bg1, qg1d_k, qgten_k, rg_k, ng_k, ilamg_k);

    // Zero initial check_and_update tendencies (matches tempo_column.cuh:1280-1284)
    qcten_k = 0.0f; qiten_k = 0.0f; qrten_k = 0.0f; qsten_k = 0.0f; qgten_k = 0.0f;
    niten_k = 0.0f; nrten_k = 0.0f;
    if (qc1d_k != qc_g[o]) qc_g[o] = qc1d_k;
    if (qr1d_k != qr_g[o]) qr_g[o] = qr1d_k;
    if (nr1d_k != nr_g[o]) nr_g[o] = nr1d_k;
    if (qi1d_k != qi_g[o]) qi_g[o] = qi1d_k;
    if (ni1d_k != ni_g[o]) ni_g[o] = ni1d_k;
    if (qs1d_k != qs_g[o]) qs_g[o] = qs1d_k;
    if (qg1d_k != qg_g[o]) qg_g[o] = qg1d_k;

    float tempc = temp_k - t0;
    float qvs_k = calc_rslf(pres_k, temp_k);
    float qvsi_k = (tempc <= 0.0f) ? calc_rsif(pres_k, temp_k) : qvs_k;
    float ssatw_k = qv_k / qvs_k - 1.0f;
    float ssati_k = qv_k / qvsi_k - 1.0f;
    if (fabsf(ssatw_k) < eps) ssatw_k = 0.0f;
    if (fabsf(ssati_k) < eps) ssati_k = 0.0f;

    float prr_sml = 0.0f, prr_gml = 0.0f;
    bool level_active = (l_qc || l_qi || l_qr || l_qs || l_qg || (ssati_k > 0.0f));

    if (do_micro_flag && level_active) {
      float rhof_k = sqrtf(rho_not / rho_k);
      float rhof2_k = sqrtf(rhof_k);
      float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
      float lvap_k = lvap0 + (2106.0f - 4218.0f) * tempc;
      float diffu_k = 2.11e-5f * tempo_pow(temp_k / t0, 1.94f) * (101325.0f / pres_k);
      float visco_k = (tempc >= 0.0f)
          ? (1.718f + 0.0049f * tempc) * 1.0e-5f
          : (1.718f + 0.0049f * tempc - 1.2e-5f * tempc * tempc) * 1.0e-5f;
      float vsc2_k = sqrtf(rho_k / visco_k);
      float tcond_k = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;

      float smob_k = 0.0f, smoc_k = 0.0f, ns_k = 0.0f, smo0_k = 0.0f;
      float smo1_k = 0.0f, smoe_k = 0.0f, smof_k = 0.0f;
      if (l_qs) {
        float tc0 = tmin(-0.1f, tempc);
        gfs_snow_moments(P, rs_k, tc0, &smob_k, &smoc_k, &ns_k, &smo0_k,
                         &smo1_k, nullptr, &smoe_k, &smof_k, nullptr);
      }

      float prr_wau = 0.0f, pnr_wau = 0.0f, pnc_wau = 0.0f, prr_rcw = 0.0f, pnc_rcw = 0.0f, pnr_rcr = 0.0f;
      float prs_scw = 0.0f, pnc_scw = 0.0f, prg_scw = 0.0f, prg_gcw = 0.0f, pnc_gcw = 0.0f;
      float pri_ihm = 0.0f, pni_ihm = 0.0f, prs_ihm = 0.0f, prg_ihm = 0.0f;
      float prr_rcs = 0.0f, pnr_rcs = 0.0f, prg_rcs = 0.0f, prs_rcs = 0.0f;
      float prr_rcg = 0.0f, pnr_rcg = 0.0f, prg_rcg = 0.0f;
      float pri_inu = 0.0f, pni_inu = 0.0f;
      float pri_wfz = 0.0f, pni_wfz = 0.0f;
      float prg_rfz = 0.0f, pnr_rfz = 0.0f, pri_rfz = 0.0f, pni_rfz = 0.0f;
      float prs_sde = 0.0f, pri_ide = 0.0f, pni_ide = 0.0f, prs_ide = 0.0f, prg_gde = 0.0f;
      float pni_iau = 0.0f, prs_iau = 0.0f;
      float pnr_sml = 0.0f, pnr_gml = 0.0f;
      float prr_rci = 0.0f, pnr_rci = 0.0f, pri_rci = 0.0f, pni_rci = 0.0f, prg_rci = 0.0f;
      float pni_sci = 0.0f, prs_sci = 0.0f;

      // 1) warm_rain
      const float d0r = PS(d0r), d0c = PS(d0c), am_r = PS(am_r);
      if (l_qr && mvd_r_k > d0r) {
        float ef_rr = tmax(-0.1f, 1.0f - tempo_exp(2300.0f * (mvd_r_k - 1950.0e-6f)));
        pnr_rcr = ef_rr * 2.0f * nr_rho_k * rr_k;
      }
      if (l_qc && rc_k > 0.01e-3f) {
        int nu_c = get_nuc(P, nt_c_l);
        float lamc = 1.0f / ilamc_k;
        float xdc = tmax(d0c * 1.e6f, tempo_pow(rc_k / (am_r * nt_c_l), PS(obmr)) * 1.e6f);
        float dc_g = (tempo_pow(PA2(ccg, 3, nu_c) * PA1(ocg2, nu_c), PS(obmr)) / lamc) * 1.e6f;
        float xdc3 = xdc * xdc * xdc;
        float dcg3 = dc_g * dc_g * dc_g;
        float dc_b = tempo_pow(xdc3 * dcg3 - xdc3 * xdc3, 1.0f / 6.0f);
        float ztmp = 6.25e-6f * xdc * dc_b * dc_b * dc_b - 0.4f;
        float zeta1 = 0.5f * (ztmp + fabsf(ztmp));
        float zeta = 0.027f * rc_k * zeta1;
        float ttmp = 0.5f * dc_b - 7.5f;
        float taud = 0.5f * (ttmp + fabsf(ttmp)) + r1;
        float tau = 3.72f / (rc_k * taud);
        prr_wau = tmin(rc_k * odt_, zeta / tau);
        pnr_wau = prr_wau / (am_r * (float)nu_c * PS(autocon_nr_factor) * d0r * d0r * d0r);
        pnc_wau = tmin(nt_c_l * odt_, prr_wau / (am_r * mvd_c_k * mvd_c_k * mvd_c_k));
      }
      if (l_qr && l_qc && mvd_r_k > d0r && mvd_c_k > d0c) {
        float lamr = (3.0f + PS(mu_r) + 0.672f) / mvd_r_k;
        int idx = 1 + (int)(PI(nbr) * tempo_log(mvd_r_k / PA1(dr, 1)) / tempo_log(PA1(dr, PI(nbr)) / PA1(dr, 1)));
        idx = imin(idx, PI(nbr));
        float ef_rw = PA2(t_efrw, idx, (int)(mvd_c_k * 1.e6f));
        float n0_r = nr_rho_k * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
        float rcw_k = rhof_k * PS(t1_qr_qc) * ef_rw * n0_r * tempo_pow(lamr + PS(fv_r), -PA1(cre, 9));
        prr_rcw = tmin(rc_k * odt_, rcw_k * rc_k);
        pnc_rcw = tmin(nt_c_l * odt_, rcw_k * nt_c_l);
      }

      // 2) rain_snow_rain_graupel
      if (l_qr && l_qs && rr_k >= PA1(r_r, 1) && rs_k >= PA1(r_s, 1)) {
        int idx_t, idx_r, idx_r1, idx_s;
        gfs_get_temp_idx(P, temp_k, &idx_t);
        gfs_get_rain_idx(P, rr_k, ilamr_k, &idx_r, &idx_r1);
        gfs_get_snow_idx(P, rs_k, &idx_s);
#define TQS(tab) PA4(tab, idx_s, idx_t, idx_r1, idx_r)
        if (temp_k < t0) {
          prr_rcs = -(TQS(tmr_racs2) + TQS(tcr_sacr2) + TQS(tmr_racs1) + TQS(tcr_sacr1));
          prs_rcs = TQS(tmr_racs2) + TQS(tcr_sacr2) - TQS(tcs_racs1) - TQS(tms_sacr1);
          prg_rcs = TQS(tmr_racs1) + TQS(tcr_sacr1) + TQS(tcs_racs1) + TQS(tms_sacr1);
          float rcs_scale = 1.0f;
          if (closed) {
            rcs_scale = tempo_cap_scale(rcs_scale, prr_rcs, -rr_k * odt_);
            rcs_scale = tempo_cap_scale(rcs_scale, prs_rcs, -rs_k * odt_);
            rcs_scale = tempo_cap_scale(rcs_scale, -prg_rcs, -(rr_k + rs_k) * odt_);
            prr_rcs *= rcs_scale;
            prs_rcs *= rcs_scale;
            prg_rcs *= rcs_scale;
          } else {
            prr_rcs = tmax(-rr_k * odt_, prr_rcs);
            prs_rcs = tmax(-rs_k * odt_, prs_rcs);
            prg_rcs = tmin((rr_k + rs_k) * odt_, prg_rcs);
          }
          pnr_rcs = TQS(tnr_racs1) + TQS(tnr_racs2) + TQS(tnr_sacr1) + TQS(tnr_sacr2);
          if (closed) pnr_rcs *= rcs_scale;
          pnr_rcs = tmin(nr_rho_k * odt_, pnr_rcs);
        } else {
          prs_rcs = -TQS(tcs_racs1) - TQS(tms_sacr1) + TQS(tmr_racs2) + TQS(tcr_sacr2);
          prs_rcs = tmax(-rs_k * odt_, prs_rcs);
          prr_rcs = -prs_rcs;
        }
#undef TQS
      }
      if (l_qr && l_qg && rr_k >= PA1(r_r, 1) && rg_k >= PA1(r_g, 1)) {
        int idx_t, idx_r, idx_r1, idx_g, idx_g1;
        gfs_get_temp_idx(P, temp_k, &idx_t);
        gfs_get_rain_idx(P, rr_k, ilamr_k, &idx_r, &idx_r1);
        gfs_get_graupel_idx(P, rg_k, ilamg_k, idx_bg1, &idx_g, &idx_g1);
#define TQG(tab) PA5(tab, idx_g1, idx_g, idx_bg1, idx_r1, idx_r)
        if (temp_k < t0) {
          prg_rcg = tmin(rr_k * odt_, TQG(tmr_racg) + TQG(tcr_gacr));
          prr_rcg = -prg_rcg;
          pnr_rcg = tmin(nr_rho_k * odt_, TQG(tnr_racg) + TQG(tnr_gacr));
        } else {
          prr_rcg = tmin(rg_k * odt_, TQG(tcg_racg));
          prg_rcg = -prr_rcg;
          pnr_rcg = -1.5f * TQG(tnr_gacr);
        }
#undef TQG
      }

      // 3) ice_nucleation (nifa1d == nullptr, nwfa1d == nullptr)
      float rate_max_ice = (qv_k - qvsi_k) * rho_k * odt_ * 0.999f;
      if (temp_k < t0) {
        int idx_tc = imax(1, imin(tnint(-tempc), 45));
        int idx_in;
        gfs_get_in_idx(P, 1000.0f, &idx_in);
        if (rr_k > PA1(r_r, 1)) {
          int idx_r, idx_r1;
          gfs_get_rain_idx(P, rr_k, ilamr_k, &idx_r, &idx_r1);
          prg_rfz = tmin(rr_k * odt_, PA4(tpg_qrfz, idx_r, idx_r1, idx_tc, idx_in) * odt_);
          pri_rfz = PA4(tpi_qrfz, idx_r, idx_r1, idx_tc, idx_in) * odt_;
          pni_rfz = PA4(tni_qrfz, idx_r, idx_r1, idx_tc, idx_in) * odt_;
          pnr_rfz = tmin(nr_rho_k * odt_, PA4(tnr_qrfz, idx_r, idx_r1, idx_tc, idx_in) * odt_);
        } else if (rr_k > r1 && temp_k < PS(hgfrz)) {
          pri_rfz = rr_k * odt_;
          pni_rfz = nr_rho_k * odt_;
        }
        if (rc_k > PA1(r_c, 1)) {
          int idx_c, idx_n;
          gfs_get_cloud_idx(P, rc_k, nt_c_l, &idx_c, &idx_n);
          pri_wfz = tmin(rc_k * odt_, PA4(tpi_qcfz, idx_c, idx_n, idx_tc, idx_in) * odt_);
          pni_wfz = PA4(tni_qcfz, idx_c, idx_n, idx_tc, idx_in) * odt_;
          pni_wfz = tmin3(nt_c_l * odt_, pri_wfz / (2.0f * PS(xm0i)), pni_wfz);
        } else if (rc_k > r1 && temp_k < PS(hgfrz)) {
          pri_wfz = rc_k * odt_;
          pni_wfz = nt_c_l * odt_;
        }
        if ((ssati_k >= PS(demott_nuc_ssati)) || (ssatw_k > eps && tempc < -20.0f)) {
          float xnc = tmin(PS(icenuc_max), PS(tno) * tempo_exp(PS(ato) * (t0 - temp_k)));
          float xni = ni_rho_k + (pni_rfz + pni_wfz) * dt_;
          pni_inu = 0.5f * (xnc - xni + fabsf(xnc - xni)) * odt_;
          pri_inu = tmin(rate_max_ice, PS(xm0i) * pni_inu);
          pni_inu = pri_inu / PS(xm0i);
        }
      }

      // 4) ice_processes (lazy t1_subl ONLY if needed!)
      if (temp_k < t0 && (l_qi || l_qs || (l_qg && ssati_k < -eps))) {
        float t1_subl_k = gfs_t1_subl_k(P, rho_k, temp_k, qvsi_k, tcond_k, diffu_k, ssati_k);
        float rvs = rho_k * qvsi_k;
        const float c_cube = PS(c_cube), c_sqrd = PS(c_sqrd);
        if (l_qi) {
          int idx_i, idx_i1;
          gfs_get_ice_idx(P, ri_k, ni_rho_k, &idx_i, &idx_i1);
          float xdi = tmax(PS(d0i), (PS(bm_i) + PS(mu_i) + 1.0f) * ilami_k);
          float xmi = PS(am_i) * tempo_pow(xdi, PS(bm_i));
          float oxmi = 1.0f / xmi;
          pri_ide = c_cube * t1_subl_k * diffu_k * ssati_k * rvs * PS(oig1) * PA1(cig, 5)
                  * ni_rho_k * ilami_k;
          if (pri_ide < 0.0f) {
            pri_ide = tmax3(-ri_k * odt_, pri_ide, rate_max_ice);
            pni_ide = tmax(-ni_rho_k * odt_, pri_ide * oxmi);
          } else {
            pri_ide = tmin(pri_ide, rate_max_ice);
            prs_ide = (1.0f - PA2(tpi_ide, idx_i, idx_i1)) * pri_ide;
            pri_ide = PA2(tpi_ide, idx_i, idx_i1) * pri_ide;
          }
          if ((idx_i == PI(ntb_i)) || (xdi > 5.0f * PS(d0s))) {
            prs_iau = ri_k * 0.99f * odt_;
            pni_iau = ni_rho_k * 0.95f * odt_;
          } else if (xdi < 0.1f * PS(d0s)) {
            prs_iau = 0.0f;
            pni_iau = 0.0f;
          } else {
            prs_iau = tmin(ri_k * 0.99f * odt_, PA2(tps_iaus, idx_i, idx_i1) * odt_);
            pni_iau = tmin(ni_rho_k * 0.95f * odt_, PA2(tni_iaus, idx_i, idx_i1) * odt_);
          }
          if (rs_k >= PA1(r_s, 1)) {
            prs_sci = PS(t1_qs_qi) * rhof_k * PS(ef_si) * ri_k * smoe_k;
            pni_sci = prs_sci * oxmi;
          }
          if (rr_k >= PA1(r_r, 1) && mvd_r_k > 4.0f * xdi) {
            float lamr = 1.0f / ilamr_k;
            float n0_r = nr_rho_k * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
            float lf9 = tempo_pow(lamr + PS(fv_r), -PA1(cre, 9));
            pri_rci = rhof_k * PS(t1_qr_qi) * PS(ef_ri) * ri_k * n0_r * lf9;
            pnr_rci = tmin(nr_rho_k * odt_, rhof_k * PS(t1_qr_qi) * PS(ef_ri) * ni_rho_k * n0_r * lf9);
            pni_rci = pri_rci * oxmi;
            prr_rci = tmin(rr_k * odt_, rhof_k * PS(t2_qr_qi) * PS(ef_ri) * ni_rho_k * n0_r
                                        * tempo_pow(lamr + PS(fv_r), -PA1(cre, 8)));
            prg_rci = pri_rci + prr_rci;
          }
        }
        if (l_qs) {
          float c_snow = tmax(c_sqrd, tmin(c_sqrd + __fdiv_rn((tempc + 1.5f) * (c_cube - c_sqrd), (-30.0f + 1.5f)), c_cube));
          prs_sde = c_snow * t1_subl_k * diffu_k * ssati_k * rvs
                  * (PS(t1_qs_sd) * smo1_k + PS(t2_qs_sd) * rhof2_k * vsc2_k * smof_k);
          prs_sde = (prs_sde < 0.0f) ? tmax3(-rs_k * odt_, prs_sde, rate_max_ice)
                                     : tmin(prs_sde, rate_max_ice);
        }
        if (l_qg && ssati_k < -eps) {
          float n0_g = ng_k * PS(ogg2) * tempo_pow(1.0f / ilamg_k, PA2(cge, 2, 1));
          float t2_qg_sd = 0.28f * PS(sc3) * sqrtf(PA1(av_g, idx_bg1)) * PA2(cgg, 11, idx_bg1);
          prg_gde = c_cube * t1_subl_k * diffu_k * ssati_k * rvs * n0_g
                  * (PS(t1_qg_sd) * tempo_pow(ilamg_k, PA2(cge, 10, 1))
                     + t2_qg_sd * vsc2_k * rhof2_k * tempo_pow(ilamg_k, PA2(cge, 11, idx_bg1)));
          prg_gde = (prg_gde < 0.0f) ? tmax3(-rg_k * odt_, prg_gde, rate_max_ice)
                                     : tmin(prg_gde, rate_max_ice);
        }
      }

      // 5) riming
      if (l_qc && l_qs) {
        float xds = smoc_k / smob_k;
        if (mvd_c_k > d0c && xds > PS(d0s)) {
          int idxs = 1 + (int)(PI(nbs) * tempo_log(xds / PA1(ds, 1)) / tempo_log(PA1(ds, PI(nbs)) / PA1(ds, 1)));
          idxs = imin(idxs, PI(nbs));
          float ef_sw = PA2(t_efsw, idxs, (int)(mvd_c_k * 1.e6f));
          float scw_k = rhof_k * PS(t1_qs_qc) * ef_sw * smoe_k;
          prs_scw = tmin(rc_k * odt_, scw_k * rc_k);
          pnc_scw = tmin(nt_c_l * odt_, scw_k * nt_c_l);
          if (temp_k < t0 && prs_scw > PS(rime_threshold) * prs_sde && prs_sde > eps) {
            float r_frac = tmin(30.0f, prs_scw / prs_sde);
            float g_frac = tmin(PS(rime_conversion), 0.15f + (r_frac - 2.0f) * 0.028f);
            vtboost_k = tmin(1.5f, 1.1f + (r_frac - 2.0f) * 0.014f);
            prg_scw = g_frac * prs_scw;
            float vts = PS(av_s) * tempo_pow(xds, PS(bv_s)) * tempo_exp(-PS(fv_s) * xds);
            float const_ri = tmax(0.1f, tmin(-1.0f * (mvd_c_k * 0.5e6f) * vts / tmin(-0.1f, tempc), 10.0f));
            float rime_dens = (0.051f + 0.114f * const_ri - 0.0055f * const_ri * const_ri) * 1000.0f;
            if (rime_dens < 150.0f) { g_frac = 0.0f; prg_scw = 0.0f; }
            prs_scw = (1.0f - g_frac) * prs_scw;
          }
        }
      }
      if (l_qc && l_qg && rg_k >= PA1(r_g, 1) && mvd_c_k > d0c) {
        float xdg = (PS(bm_g) + PS(mu_g) + 1.0f) * ilamg_k;
        float vtg = rhof_k * PA1(av_g, idx_bg1) * PA2(cgg, 6, idx_bg1) * PS(ogg3)
                  * tempo_pow(ilamg_k, PA1(bv_g, idx_bg1));
        float stoke_g = mvd_c_k * mvd_c_k * vtg * PS(rho_w) / (9.0f * visco_k * xdg);
        if (xdg > PS(d0g)) {
          float ef_gw = 0.0f;
          if (stoke_g >= 0.4f && stoke_g <= 10.0f) ef_gw = 0.55f * tempo_log10(2.51f * stoke_g);
          else if (stoke_g > 10.0f) ef_gw = 0.77f;
          if (temp_k > t0) ef_gw *= tmin(tmax(tempo_pow(10.0f, -0.33f * tempc), 0.1f), 1.0f);
          float t1_qg_qc = pi_val * 0.25f * PA1(av_g, idx_bg1) * PA2(cgg, 9, idx_bg1);
          float n0_g = ng_k * PS(ogg2) * tempo_pow(1.0f / ilamg_k, PA2(cge, 2, 1));
          float gcw_k = rhof_k * t1_qg_qc * ef_gw * n0_g * tempo_pow(ilamg_k, PA2(cge, 9, idx_bg1));
          prg_gcw = gcw_k * rc_k;
          pnc_gcw = tmin(nt_c_l * odt_, gcw_k * nt_c_l);
          if (temp_k < t0 && prg_gcw > eps && tempc > -8.0f) {
            float tf = 0.0f;
            if (tempc >= -5.0f && tempc < -3.0f) tf = 0.5f * (-3.0f - tempc);
            else if (tempc > -8.0f && tempc < -5.0f) tf = 0.33333333f * (8.0f + tempc);
            pni_ihm = 3.5e8f * tf * prg_gcw;
            pri_ihm = PS(xm0i) * pni_ihm;
            float denom = prs_scw + prg_gcw;
            prs_ihm = prs_scw / denom * pri_ihm;
            prg_ihm = prg_gcw / denom * pri_ihm;
          }
        }
      }

      // 6) melting (ONLY when temp_k > t0!)
      if (temp_k > t0) {
        // closed: a density, as the heat term beside it is written for (kernels/tempo325/tempo_column.cuh)
        float delqvs_k = (l_qs || l_qg) ? tmax(0.0f, calc_rslf(pres_k, t0) - qv_k) * (closed ? rho_k : 1.0f) : 0.0f;
        float t1_subl_warm = 0.0f;
        bool has_t1_warm = false;
        float rvs = rho_k * qvsi_k;
        if (l_qs) {
          prr_sml = (tempc * tcond_k - lvap0 * diffu_k * delqvs_k)
                  * (PS(t1_qs_me) * smo1_k + PS(t2_qs_me) * rhof2_k * vsc2_k * smof_k);
          if (prr_sml > 0.0f) {
            prr_sml += 4218.0f * olfus * tempc * (prr_rcs + prs_scw);
            prr_sml = tmin(rs_k * odt_, tmax(0.0f, prr_sml));
            pnr_sml = tmin(smo0_k * odt_, smo0_k / rs_k * prr_sml * tempo_pow(10.0f, -0.25f * tempc));
          } else {
            prr_sml = 0.0f;
            pnr_sml = 0.0f;
            if (ssati_k < 0.0f) {
              t1_subl_warm = gfs_t1_subl_k(P, rho_k, temp_k, qvsi_k, tcond_k, diffu_k, ssati_k);
              has_t1_warm = true;
              prs_sde = PS(c_sqrd) * t1_subl_warm * diffu_k * ssati_k * rvs
                      * (PS(t1_qs_sd) * smo1_k + PS(t2_qs_sd) * rhof2_k * vsc2_k * smof_k);
              prs_sde = tmax(-rs_k * odt_, prs_sde);
            }
          }
        }
        if (l_qg) {
          float ilamg_pow2 = tempo_pow(1.0f / ilamg_k, PA2(cge, 2, 1));
          float n0_g = ng_k * PS(ogg2) * ilamg_pow2;
          float n0_melt = ((rg_k * ng_k) < 1.e-4f) ? ((1.e-4f / rg_k) * PS(ogg2) * ilamg_pow2) : n0_g;
          float cge10 = tempo_pow(ilamg_k, PA2(cge, 10, 1));
          float cge11 = tempo_pow(ilamg_k, PA2(cge, 11, idx_bg1));
          float sqrt_avg = sqrtf(PA1(av_g, idx_bg1));
          float t2_qg_me = pi_val * 4.0f * PS(c_cube) * olfus * 0.28f * PS(sc3) * sqrt_avg * PA2(cgg, 11, idx_bg1);
          prr_gml = (tempc * tcond_k - lvap0 * diffu_k * delqvs_k) * n0_melt
                  * (PS(t1_qg_me) * cge10 + t2_qg_me * rhof2_k * vsc2_k * cge11);
          prr_gml = tmin(rg_k * odt_, tmax(0.0f, prr_gml));
          if (prr_gml > 0.0f) {
            float mc2 = 2.0f / (1.0f + tempo_exp(1.215f * tempc));
            pnr_gml = prr_gml * ng_k / rg_k * tmax(tmin(mc2, 1.0f), 0.0f);
          } else {
            prr_gml = 0.0f;
            pnr_gml = 0.0f;
            if (ssati_k < 0.0f) {
              if (!has_t1_warm) {
                t1_subl_warm = gfs_t1_subl_k(P, rho_k, temp_k, qvsi_k, tcond_k, diffu_k, ssati_k);
              }
              float t2_qg_sd = 0.28f * PS(sc3) * sqrt_avg * PA2(cgg, 11, idx_bg1);
              prg_gde = PS(c_cube) * t1_subl_warm * diffu_k * ssati_k * rvs * n0_g
                      * (PS(t1_qg_sd) * cge10 + t2_qg_sd * vsc2_k * rhof2_k * cge11);
              prg_gde = tmax(-rg_k * odt_, prg_gde);
            }
          }
        }
        if (dt_ > PS(timestep_conversion_rime_to_rain)) {
          prr_rcw = prr_rcw + prs_scw + prg_gcw;
          prs_scw = 0.0f;
          prg_gcw = 0.0f;
        }
      }

      // 7) check_over_depletion (in registers!).  Closed, the giver is limited before the taker and a
      // cut takes the whole process with its particles; the order and the reason are in
      // kernels/tempo325/tempo_column.cuh.
      {
        const bool graupel_first = closed && !(temp_k < t0);
        auto limit_graupel = [&]() {
          float sump = prg_gde - prg_ihm - prr_gml + prg_rcg;
          float rmax = -rg_k * odt_;
          if (sump < rmax) {
            float ratio = rmax / sump;
            prg_gde *= ratio; prg_ihm *= ratio; prr_gml *= ratio; prg_rcg *= ratio;
            if (closed) {
              prr_rcg *= ratio; pnr_rcg *= ratio; pnr_gml *= ratio;
              pni_ihm = (prs_ihm + prg_ihm) / PS(xm0i);
            }
          }
        };
        float sump = pri_inu + pri_ide + prs_ide + prs_sde + prg_gde;
        if ((sump > eps && sump > rate_max_ice) || (sump < -eps && sump < rate_max_ice)) {
          float ratio = rate_max_ice / sump;
          pri_inu *= ratio; pri_ide *= ratio; pni_ide *= ratio;
          prs_ide *= ratio; prs_sde *= ratio; prg_gde *= ratio;
        }
        if (l_qc) {
          sump = -prr_wau - pri_wfz - prr_rcw - prs_scw - prg_scw - prg_gcw;
          float rmax = -rc_k * odt_;
          if (sump < rmax) {
            float ratio = rmax / sump;
            prr_wau *= ratio; pri_wfz *= ratio; prr_rcw *= ratio;
            prs_scw *= ratio; prg_scw *= ratio; prg_gcw *= ratio;
            if (closed) {
              pnr_wau *= ratio; prs_ihm *= ratio; prg_ihm *= ratio; pni_ihm *= ratio;
            }
          }
        }
        if (l_qi) {
          sump = pri_ide - prs_iau - prs_sci - pri_rci;
          float rmax = -ri_k * odt_;
          if (sump < rmax) {
            float ratio = rmax / sump;
            pri_ide *= ratio; prs_iau *= ratio; prs_sci *= ratio; pri_rci *= ratio;
            if (closed) {
              prr_rci *= ratio; prg_rci *= ratio; pni_rci *= ratio; pnr_rci *= ratio;
            }
          }
        }
        if (l_qg && graupel_first) limit_graupel();
        if (l_qr) {
          sump = -prg_rfz - pri_rfz - prr_rci + prr_rcs + prr_rcg;
          float rmax = -rr_k * odt_;
          if (sump < rmax) {
            float ratio = rmax / sump;
            prg_rfz *= ratio; pri_rfz *= ratio; prr_rci *= ratio;
            prr_rcs *= ratio; prr_rcg *= ratio;
            if (closed) {
              pri_rci *= ratio; prg_rci *= ratio; pni_rci *= ratio; pnr_rci *= ratio;
              prs_rcs *= ratio; prg_rcs *= ratio; pnr_rcs *= ratio;
              prg_rcg *= ratio; pnr_rcg *= ratio; pnr_rfz *= ratio; pni_rfz *= ratio;
            }
          }
        }
        if (l_qs) {
          sump = prs_sde - prs_ihm - prr_sml + prs_rcs;
          float rmax = -rs_k * odt_;
          if (sump < rmax) {
            float ratio = rmax / sump;
            prs_sde *= ratio; prs_ihm *= ratio; prr_sml *= ratio; prs_rcs *= ratio;
            if (closed) {
              prr_rcs *= ratio; prg_rcs *= ratio; pnr_rcs *= ratio; pnr_sml *= ratio;
              pni_ihm = (prs_ihm + prg_ihm) / PS(xm0i);
            }
          }
        }
        if (l_qg && !graupel_first) limit_graupel();
        pri_ihm = prs_ihm + prg_ihm;
        if (!closed) {
          float ratio = tmin(fabsf(prr_rcg), fabsf(prg_rcg));
          prr_rcg = ratio * tsign(1.0f, prr_rcg);
          prg_rcg = -prr_rcg;
          if (temp_k >= t0) {
            ratio = tmin(fabsf(prr_rcs), fabsf(prs_rcs));
            prr_rcs = ratio * tsign(1.0f, prr_rcs);
            prs_rcs = -prr_rcs;
          }
        }
      }

      // 8) sum_tendencies
      {
        float orho = 1.0f / rho_k;
        float lfus2 = lsub - lvap_k;
        qvten_k = (-pri_inu - pri_ide - prs_ide - prs_sde - prg_gde) * orho;
        qcten_k = (-prr_wau - pri_wfz - prr_rcw - prs_scw - prg_scw - prg_gcw) * orho;
        ncten_k = (-pnc_wau - pnc_rcw - pni_wfz - pnc_scw - pnc_gcw) * orho;
        qiten_k = (pri_inu + pri_ihm + pri_wfz + pri_rfz + pri_ide - prs_iau - prs_sci - pri_rci) * orho;
        niten_k = (pni_inu + pni_ihm + pni_wfz + pni_rfz + pni_ide - pni_iau - pni_sci - pni_rci) * orho;
        qrten_k = (prr_wau + prr_rcw + prr_sml + prr_gml + prr_rcs + prr_rcg - prg_rfz - pri_rfz - prr_rci) * orho;
        nrten_k = (pnr_wau + pnr_sml + pnr_gml - (pnr_rfz + pnr_rcr + pnr_rcg + pnr_rcs + pnr_rci + pni_rfz)) * orho;
        qsten_k = (prs_iau + prs_sde + prs_sci + prs_scw + prs_rcs + prs_ide - prs_ihm - prr_sml) * orho;
        qgten_k = (prg_scw + prg_rfz + prg_gde + prg_rcg + prg_gcw + prg_rci + prg_rcs - prg_ihm - prr_gml) * orho;
        if (temp_k < t0) {
          tten_k = (lsub * ocp_k * (pri_inu + pri_ide + prs_ide + prs_sde + prg_gde)
                  + lfus2 * ocp_k * (pri_wfz + pri_rfz + prg_rfz + prs_scw + prg_scw + prg_gcw
                                     - prr_rcs + prr_rci - prr_rcg)) * orho;
        } else {
          tten_k = (PS(lfus) * ocp_k * (-prr_sml - prr_gml - prr_rcg - prr_rcs)
                  + lsub * ocp_k * (prs_sde + prg_gde)) * orho;
          // closed: the melting above takes heat for all the ice, collected cloud water included, so
          // freezing that cloud water gives its heat (tempo_column.cuh collected_cloud_fusion_heat)
          if (closed) tten_k += PS(lfus) * ocp_k * (prs_scw + prg_scw + prg_gcw) * orho;
        }
      }

      if (prr_sml > 0.0f) mask_prr_sml.set(k);

      // Post-process temp/qv/rho & check_and_update
      temp_k = t1d_k + tten_k * dt_;
      qv_k = tmax(min_qv, qv1d_k + qvten_k * dt_);
      rho_k = roverrv * pres_k / (rdry * temp_k * (qv_k + roverrv));

      float xtmp, xntmp;
      xtmp = qc1d_k;
      l_qc = gfs_cloud_check_k(P, nt_c_l, dt_, odt_, rho_k, xtmp, qcten_k, rc_k, ilamc_k, mvd_c_k);
      xtmp = qr1d_k; xntmp = nr1d_k;
      l_qr = gfs_rain_check_k(P, dt_, odt_, rho_k, xtmp, xntmp, qrten_k, nrten_k,
                              rr_k, nr_rho_k, ilamr_k, mvd_r_k);
      xtmp = qi1d_k; xntmp = ni1d_k;
      l_qi = gfs_ice_check_k(P, dt_, odt_, rho_k, xtmp, xntmp, qiten_k, niten_k,
                             ri_k, ni_rho_k, ilami_k);
      xtmp = qs1d_k;
      l_qs = gfs_snow_check_k(P, dt_, odt_, rho_k, xtmp, qsten_k, rs_k);
      xtmp = qg1d_k;
      l_qg = gfs_graupel_check_k(P, dt_, odt_, rho_k, idx_bg1, xtmp, qgten_k, rg_k, ng_k, ilamg_k);

      tempc = temp_k - t0;
      qvs_k = calc_rslf(pres_k, temp_k);
      ssatw_k = qv_k / qvs_k - 1.0f;
      if (fabsf(ssatw_k) < eps) ssatw_k = 0.0f;
    }

    // 9) Phase 2a: cloud_condensation (runs on all levels of active column)
    float prw_vcd = 0.0f;
    if (do_micro_flag && C.cloud_condensation_flag) {
      if (fabsf(ssatw_k) >= eps) {
        float orho = 1.0f / rho_k;
        float nc_curr = l_qc ? nt_c_l : PS(nt_c_min);
        float pnc_wcd = 0.0f;
        if (!l_qc && qv_k <= qvs_k) {
          prw_vcd = -r1 * orho * odt_;
          pnc_wcd = -nc_curr * orho * odt_;
        } else {
          float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
          float lvap_k = lvap0 + (2106.0f - 4218.0f) * tempc;
          float otemp = 1.0f / temp_k;
          float lvt2_k = lvap_k * lvap_k * ocp_k * orv * otemp * otemp;
          float clap = (qv_k - qvs_k) / (1.0f + lvt2_k * qvs_k);
          for (int it = 0; it < 3; ++it) {
            float e = qvs_k * tempo_exp(lvt2_k * clap);
            float fcd = e - qv_k + clap;
            float dfcd = e * lvt2_k + 1.0f;
            clap = clap - fcd / dfcd;
          }
          float xrc = rc_k + clap * rho_k;
          if (xrc > r1) {
            prw_vcd = clap * odt_;
            if (clap > eps) {
              pnc_wcd = 0.5f * (nt_c_l - nc_curr + fabsf(nt_c_l - nc_curr)) * odt_ * orho;
            } else if (l_qc && ssatw_k < -1.e-6f && clap < -eps) {
              float diffu_c = 2.11e-5f * tempo_pow(temp_k / t0, 1.94f) * (101325.0f / pres_k);
              float tcond_c = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;
              float rvs_c = rho_k * qvs_k;
              float term_c = otemp * (lvap_k * otemp * orv - 1.0f);
              float rvs_p = rvs_c * term_c;
              float rvs_pp = rvs_c * (term_c * term_c + (-2.0f * lvap_k * otemp * otemp * otemp * orv) + otemp * otemp);
              float gamsc = lvap_k * diffu_c / tcond_c * rvs_p;
              float gf = gamsc / (1.0f + gamsc);
              float alphsc = tmax(1.e-9f, 0.5f * gf * gf * rvs_pp / rvs_p * rvs_c / rvs_p);
              float xsat = (fabsf(ssatw_k) < 1.e-9f) ? 0.0f : ssatw_k;
              float ax = alphsc * xsat;
              float t1_ev = 2.0f * pi_val * (1.0f - ax + 2.0f * ax * ax - 5.0f * ax * ax * ax) / (1.0f + gamsc);
              float dc_star = sqrtf(-2.0f * dt_ * t1_ev / (2.0f * pi_val) * 4.0f * diffu_c * ssatw_k * rvs_c / PS(rho_w));
              int idx_d = imax(1, imin((int)(1.e6f * dc_star), PI(nbc)));
              int idx_c, idx_n;
              gfs_get_cloud_idx(P, rc_k, nc_curr, &idx_c, &idx_n);
              prw_vcd = tmax(-rc_k * 0.99f * orho * odt_, prw_vcd);
              pnc_wcd = tmax(-nc_curr * 0.99f * orho * odt_, -PA3(tnc_wev, idx_d, idx_c, idx_n) * orho * odt_);
            }
          } else {
            prw_vcd = -rc_k * orho * odt_;
            pnc_wcd = -nc_curr * orho * odt_;
          }
        }
        float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
        float lvap_k = lvap0 + (2106.0f - 4218.0f) * tempc;
        qvten_k -= prw_vcd;
        qcten_k += prw_vcd;
        ncten_k += pnc_wcd;
        tten_k += lvap_k * ocp_k * prw_vcd;

        float xtmp = qc1d_k;
        l_qc = gfs_cloud_check_k(P, nt_c_l, dt_, odt_, rho_k, xtmp, qcten_k, rc_k, ilamc_k, mvd_c_k);
        qv_k = tmax(min_qv, qv1d_k + qvten_k * dt_);
        temp_k = t1d_k + tten_k * dt_;
        rho_k = roverrv * pres_k / (rdry * temp_k * (qv_k + roverrv));
        tempc = temp_k - t0;
        if (l_qr) {
          qvs_k = calc_rslf(pres_k, temp_k);
          ssatw_k = qv_k / qvs_k - 1.0f;
          if (fabsf(ssatw_k) < eps) ssatw_k = 0.0f;
        }
      }
    }

    // 10) Phase 2b: rain_evaporation (ONLY on levels with l_qr && ssatw < -eps && prw_vcd <= 0!)
    if (do_micro_flag && l_qr && ssatw_k < -eps && prw_vcd <= 0.0f) {
      float orho = 1.0f / rho_k;
      float otemp = 1.0f / temp_k;
      float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
      float lvap_k = lvap0 + (2106.0f - 4218.0f) * tempc;
      float prv_rev = 0.0f, pnr_rev = 0.0f;
      if (qv_k / qvs_k < 0.95f && rr_k * orho <= 1.e-8f) {
        prv_rev = rr_k * orho * odt_;
      } else {
        float diffu_k = 2.11e-5f * tempo_pow(temp_k / t0, 1.94f) * (101325.0f / pres_k);
        float visco_k = (tempc >= 0.0f)
            ? (1.718f + 0.0049f * tempc) * 1.0e-5f
            : (1.718f + 0.0049f * tempc - 1.2e-5f * tempc * tempc) * 1.0e-5f;
        float vsc2_k = sqrtf(rho_k / visco_k);
        float tcond_k = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;
        float rhof2_k = sqrtf(sqrtf(rho_not / rho_k));
        float rvs = rho_k * qvs_k;
        float term = otemp * (lvap_k * otemp * orv - 1.0f);
        float rvs_p = rvs * term;
        float rvs_pp = rvs * (term * term + (-2.0f * lvap_k * otemp * otemp * otemp * orv) + otemp * otemp);
        float gamsc = lvap_k * diffu_k / tcond_k * rvs_p;
        float gfac = gamsc / (1.0f + gamsc);
        float alphsc = tmax(1.e-9f, 0.5f * gfac * gfac * rvs_pp / rvs_p * rvs / rvs_p);
        float xsat = tmin(-1.e-9f, ssatw_k);
        float ax = alphsc * xsat;
        float t1_evap = 2.0f * pi_val * (1.0f - ax + 2.0f * ax * ax - 5.0f * ax * ax * ax) / (1.0f + gamsc);
        float lamr = 1.0f / ilamr_k;
        float n0_r = nr_rho_k * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
        prv_rev = t1_evap * diffu_k * (-ssatw_k) * n0_r * rvs
                * (PS(t1_qr_ev) * tempo_pow(ilamr_k, PA1(cre, 10))
                   + PS(t2_qr_ev) * vsc2_k * rhof2_k * tempo_pow(lamr + 0.5f * PS(fv_r), -PA1(cre, 11)));
        float rmax = tmin(rr_k * orho * odt_, (qvs_k - qv_k) * odt_);
        prv_rev = tmin(rmax, prv_rev * orho);
        if (prr_gml > 0.0f) {
          float eva_factor = tmin(1.0f, 0.01f + 0.98f * __fdiv_rn(tempc, 20.0f));
          prv_rev *= eva_factor;
        }
      }
      pnr_rev = tmin(nr_rho_k * 0.99f * orho * odt_, prv_rev * nr_rho_k / rr_k);
      qrten_k -= prv_rev;
      qvten_k += prv_rev;
      nrten_k -= pnr_rev;
      tten_k -= lvap_k * ocp_k * prv_rev;

      float xtmp = qr1d_k, xntmp = nr1d_k;
      l_qr = gfs_rain_check_k(P, dt_, odt_, rho_k, xtmp, xntmp, qrten_k, nrten_k,
                              rr_k, nr_rho_k, ilamr_k, mvd_r_k);
      const float temp_b = temp_k;
      qv_k = tmax(min_qv, qv1d_k + qvten_k * dt_);
      temp_k = t1d_k + tten_k * dt_;
      rho_k = roverrv * pres_k / (rdry * temp_k * (qv_k + roverrv));
      if (l_qr && prv_rev > 0.0f) {
        // Trace rain (pass 2a): rr_k above was formed with the density before this evaporation, and the
        // sub-steps read rain back from the tendency with the density after it, so TEMPO's rain content gains
        // rr_k * (rho_after / rho_before - 1).  That ratio in closed form, from the evaporation itself (the
        // difference of the two binary32 densities is below their rounding for a light evaporation):
        const float qe = qv_k + roverrv;
        W.vt1[k] = rr_k * (prv_rev * dt_ * (lvap_k * ocp_k * qe - temp_b) / (temp_k * qe));
        mask_rr_evap.set(k);
      }
    } else if (do_micro_flag && l_qr) {
      float xtmp = qr1d_k, xntmp = nr1d_k;
      l_qr = gfs_rain_check_k(P, dt_, odt_, rho_k, xtmp, xntmp, qrten_k, nrten_k,
                              rr_k, nr_rho_k, ilamr_k, mvd_r_k);
    }

    if (C.rain_snow_closed_flag) {
      // The fall is worked at the density of the state handed in (tempo_column.cuh, fall_on_host_mass).
      const float rho_host = roverrv * pres_k / (rdry * t1d_k * (tmax(min_qv, qv1d_k) + roverrv));
      const float same_mass = rho_host / rho_k;
      if (l_qr) { rr_k *= same_mass; nr_rho_k *= same_mass; }
      if (mask_rr_evap.get(k)) W.vt1[k] *= same_mass;
      if (l_qc) rc_k = (qc1d_k + qcten_k * dt_) * rho_host;
      if (l_qi) {
        const float held = (qi1d_k + qiten_k * dt_) * rho_host;
        ni_rho_k *= held / ri_k;
        ri_k = held;
      }
      if (l_qs) rs_k = (qs1d_k + qsten_k * dt_) * rho_host;
      if (l_qg) rg_k = (qg1d_k + qgten_k * dt_) * rho_host;
      rho_k = rho_host;
    }

    W.temp[k] = temp_k;
    W.qv[k] = qv_k;
    W.rho[k] = rho_k;
    W.tten[k] = tten_k;
    W.qvten[k] = qvten_k;
    W.qcten[k] = qcten_k;
    W.qiten[k] = qiten_k;
    W.qrten[k] = qrten_k;
    W.qsten[k] = qsten_k;
    W.qgten[k] = qgten_k;
    W.niten[k] = niten_k;
    W.nrten[k] = nrten_k;
    W.ncten[k] = ncten_k;
    W.rc[k] = rc_k;
    W.ri[k] = ri_k;
    W.rr[k] = rr_k;
    W.rs[k] = rs_k;
    W.rg[k] = rg_k;
    W.ni[k] = ni_rho_k;
    W.nr[k] = nr_rho_k;
    W.ilamc[k] = ilamc_k;
    W.ilami[k] = ilami_k;
    W.ilamr[k] = ilamr_k;
    W.ilamg[k] = ilamg_k;
    W.vtboost[k] = vtboost_k;

    if (l_qc) mask_qc.set(k);
    if (l_qi) mask_qi.set(k);
    if (l_qr) mask_qr.set(k);
    if (l_qs) mask_qs.set(k);
    if (l_qg) mask_qg.set(k);
  }

  // =========================================================================
  // PASS 2: Sedimentation (ONLY for species present in column!)
  // =========================================================================
  float rain_precip = 0.0f, cloud_precip = 0.0f, ice_precip = 0.0f;
  float snow_precip = 0.0f, graupel_precip = 0.0f;
  const float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  bool zi_ready = false;

  // 2a) Rain (semi-Lagrangian, rr + nr)
  if (mask_qr.any()) {
    W.vtrr[nz + 1] = 0.0f;
    W.vt2[nz + 1] = 0.0f;
    int substeps = 1;
    for (int k = nz; k >= 1; --k) {
      float vr, vn;
      if (W.rr[k] > r1) {
        float rhof_k = sqrtf(rho_not / W.rho[k]);
        float lamr = 1.0f / W.ilamr[k];
        float lf = lamr + PS(fv_r);
        vr = rhof_k * PS(av_r) * PA1(crg, 6) * PS(org3) * tempo_pow(lamr, PA1(cre, 3)) * tempo_pow(lf, -PA1(cre, 6));
        vn = rhof_k * PS(av_r) * PA1(crg, 7) / PA1(crg, 12) * tempo_pow(lamr, PA1(cre, 12)) * tempo_pow(lf, -PA1(cre, 7));
      } else {
        vr = W.vtrr[k + 1];
        vn = W.vt2[k + 1];
      }
      W.vtrr[k] = vr;
      W.vt2[k] = vn;
      float vmax = tmax(vr, vn);
      if (vmax > 1.e-3f) {
        float dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
        substeps = imax(substeps, (int)(dt_ / (dz_k / vmax) + 1.0f));
      }
    }
    substeps = imax((int)((float)substeps / semi_sedi_factor) + 1, 1);
    const bool need_vtrr_after = mask_qs.any() && mask_prr_sml.any();
    // After each sub-step TEMPO reads rain q and number back from the tendencies, and a level is one of three:
    // no rain (q <= r1; its tendencies are reset), rain that takes its fall speed from the level above
    // (q > r1, q * rho <= r1), or rain with a speed of its own, which the deformation limit of the next
    // sub-step carries down the column.  A sub-step that empties a level leaves it the floors r1 and r2, where
    // the last bit of TEMPO's binary64 sums decides between the three, and between drops of 1 mm and the drops
    // that r1 of rain in r2 of number make.  The same sums in binary32 are off by the rounding of what the level
    // held, 6e-8 of it or up to 60 r1.  So the answers at the floors are taken here in binary64, for the levels
    // that hold rain (mask_rr_held).
    GfsMask mask_rr_held = mask_qr, mask_floor_q, mask_floor_r, mask_floor_n;
    for (int n = 1; n <= substeps; ++n) {
      if (n < substeps || need_vtrr_after) {
        mask_floor_q.clear(); mask_floor_r.clear(); mask_floor_n.clear();
        const double ddt = (double)dt_, dodt = 1.0 / ddt, dr1 = 1.0e-12, dr2 = 1.0e-6;
        for (int k = 1; k <= nz; ++k) {
          if (!mask_rr_held.get(k)) continue;
          const long long o = (long long)(k - 1) * nt + g;
          const double q0 = (double)qr_g[o], n0 = (double)nr_g[o], rh = (double)W.rho[k], orh = 1.0 / rh;
          const double t0 = (double)W.qrten[k], m0 = (double)W.nrten[k];
          double r_old = (q0 + t0 * ddt) * rh;
          double n_old = (n0 + m0 * ddt) * rh;
          if (n_old < dr2) n_old = dr2;
          if (n == 1 && mask_rr_evap.get(k)) {   // the density step of pass 1's evaporation
            const float lam0 = 1.0f / W.ilamr[k];
            r_old -= (double)W.vt1[k];
            n_old -= (double)(W.vt1[k] * PA1(crg, 2) * PS(org3) * tempo_pow(lam0, PS(bm_r)) / PS(am_r));
          }
          const double q1 = q0 + (t0 + (dr1 - r_old) * orh * dodt) * ddt;
          const double n1 = (n0 + (m0 + (dr2 - n_old) * orh * dodt) * ddt) * rh;
          if (q1 > dr1) mask_floor_q.set(k);
          if (q1 > dr1 && q1 * rh > dr1) mask_floor_r.set(k);
          if (n1 > dr2) mask_floor_n.set(k);
        }
      }
      gfs_semilag_sedi(P, C, nz, nt, g, W, dz_g, zi_ready, W.rr, W.qrten, W.vtrr, substeps, r1, &rain_precip);
      zi_ready = true;
      gfs_semilag_sedi(P, C, nz, nt, g, W, dz_g, true, W.nr, W.nrten, W.vt2, substeps, r2, nullptr);
      if (n < substeps || need_vtrr_after) {
        W.vtrr[nz + 1] = 0.0f;
        W.vt2[nz + 1] = 0.0f;
        for (int k = nz; k >= 1; --k) {
          long long o = (long long)(k - 1) * nt + g;
          float qrk = qr_g[o], nrk = nr_g[o];
          float qrten_k = W.qrten[k], nrten_k = W.nrten[k];
          float rrk, nr_rhok, ilamrk;
          bool own_speed;
          // The content TEMPO reads back: at a level that held rain what the sub-step gave it, plus in the first
          // sub-step the density step of pass 1's evaporation (W.vt1); at one that held none what it gained
          // over the floor.  Formed so, and not as start value plus tendency, whose binary32 sum loses it
          // wherever little is left of what the level began with.
          const bool held = mask_rr_held.get(k), at_floor = held && W.rr[k] == r1;
          float nr_in;
          if (held) {
            const float res = (n == 1 && mask_rr_evap.get(k)) ? W.vt1[k] : 0.0f;
            rrk = W.rr[k] + res;
            nr_in = W.nr[k];
            if (res > 0.0f) {
              const float lam0 = 1.0f / W.ilamr[k];
              nr_in += res * PA1(crg, 2) * PS(org3) * tempo_pow(lam0, PS(bm_r)) / PS(am_r);
            }
            if (W.nr[k] <= r2) nr_in = mask_floor_n.get(k) ? tmax(nr_in, r2 * 1.000001f) : r2;
          } else {
            rrk = W.rr[k] - r1;
            nr_in = W.nr[k] - r2;
          }
          if (at_floor ? mask_floor_q.get(k) : rrk > r1 * W.rho[k]) {
            own_speed = at_floor ? mask_floor_r.get(k) : rrk > r1;
            mask_rr_held.set(k);
            gfs_rain_trace_k(P, odt_, W.rho[k], nrk, rrk, nr_in, nrten_k, nr_rhok, ilamrk);
          } else {
            own_speed = false;
            mask_rr_held.clr(k);
            rrk = r1; nr_rhok = r2; ilamrk = 0.0f;
            qrten_k = -qrk * odt_;
            nrten_k = -nrk * odt_;
          }
          W.qrten[k] = qrten_k; W.nrten[k] = nrten_k;
          W.rr[k] = rrk; W.nr[k] = nr_rhok; W.ilamr[k] = ilamrk;
          if (own_speed) {
            float rhof_k = sqrtf(rho_not / W.rho[k]);
            float lamr = 1.0f / ilamrk;
            float lf = lamr + PS(fv_r);
            W.vtrr[k] = rhof_k * PS(av_r) * PA1(crg, 6) * PS(org3) * tempo_pow(lamr, PA1(cre, 3)) * tempo_pow(lf, -PA1(cre, 6));
            if (n < substeps) {
              W.vt2[k] = rhof_k * PS(av_r) * PA1(crg, 7) / PA1(crg, 12) * tempo_pow(lamr, PA1(cre, 12)) * tempo_pow(lf, -PA1(cre, 7));
            }
          } else {
            W.vtrr[k] = W.vtrr[k + 1];
            if (n < substeps) W.vt2[k] = W.vt2[k + 1];
          }
        }
      }
    }
  } else if (mask_qs.any() && mask_prr_sml.any()) {
    for (int k = 1; k <= nz + 1; ++k) W.vtrr[k] = 0.0f;
  }

  // 2b) Graupel (semi-Lagrangian, rg ONLY — ng & rb are dead when hailaware==0!)
  if (mask_qg.any()) {
    W.vt1[nz + 1] = 0.0f;
    int substeps = 1;
    const float g_pref = PS(av_g_old) * PA2(cgg, 6, idx_bg1) * PS(ogg3);
    const float bfall = PS(bv_g_old);
    for (int k = nz; k >= 1; --k) {
      float vg;
      if (W.rg[k] > r1) {
        float rhof_k = sqrtf(rho_not / W.rho[k]);
        vg = rhof_k * g_pref * tempo_pow(W.ilamg[k], bfall);
      } else {
        vg = W.vt1[k + 1];
      }
      W.vt1[k] = vg;
      if (vg > 1.e-3f) {
        float dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
        substeps = imax(substeps, (int)(dt_ / (dz_k / vg) + 1.0f));
      }
    }
    substeps = imax((int)((float)substeps / semi_sedi_factor) + 1, 1);
    for (int n = 1; n <= substeps; ++n) {
      gfs_semilag_sedi(P, C, nz, nt, g, W, dz_g, zi_ready, W.rg, W.qgten, W.vt1, substeps, r1, &graupel_precip);
      zi_ready = true;
      if (n < substeps) {
        W.vt1[nz + 1] = 0.0f;
        for (int k = nz; k >= 1; --k) {
          long long o = (long long)(k - 1) * nt + g;
          float qgk = qg_g[o], qgten_k = W.qgten[k];
          float rgk, ngk, ilamgk;
          gfs_graupel_check_k(P, dt_, odt_, W.rho[k], idx_bg1, qgk, qgten_k, rgk, ngk, ilamgk);
          W.qgten[k] = qgten_k; W.rg[k] = rgk; W.ilamg[k] = ilamgk;
          if (rgk > r1) {
            float rhof_k = sqrtf(rho_not / W.rho[k]);
            W.vt1[k] = rhof_k * g_pref * tempo_pow(ilamgk, bfall);
          } else {
            W.vt1[k] = W.vt1[k + 1];
          }
        }
      }
    }
  }

  // 2c) Snow (explicit sedimentation)
  if (mask_qs.any()) {
    W.vt1[nz + 1] = 0.0f;
    int substeps = 1, ktop = 1;
    for (int k = nz; k >= 1; --k) {
      float vs;
      float rsk = W.rs[k];
      if (rsk > r1) {
        float smob_k, smoc_k;
        float tc0 = tmin(-0.1f, W.temp[k] - t0);
        gfs_snow_moments(P, rsk, tc0, &smob_k, &smoc_k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        float xds_s = smoc_k / smob_k; float mrat = 1.0f / xds_s;
        float mrat_mu = PS(kap1) * tempo_pow(mrat, PS(mu_s));
        float ils1 = 1.0f / (mrat * PS(lam0) + PS(fv_s));
        float ils2 = 1.0f / (mrat * PS(lam1) + PS(fv_s));
        float t1_vts = PS(kap0) * PA1(csg, 4) * tempo_pow(ils1, PA1(cse, 4));
        float t2_vts = mrat_mu * PA1(csg, 10) * tempo_pow(ils2, PA1(cse, 10));
        ils1 = 1.0f / (mrat * PS(lam0));
        ils2 = 1.0f / (mrat * PS(lam1));
        float t3_vts = PS(kap0) * PA1(csg, 1) * tempo_pow(ils1, PA1(cse, 1));
        float t4_vts = mrat_mu * PA1(csg, 7) * tempo_pow(ils2, PA1(cse, 7));
        float rhof_k = sqrtf(rho_not / W.rho[k]);
        float vts = rhof_k * PS(av_s) * (t1_vts + t2_vts) / (t3_vts + t4_vts);
        if (mask_prr_sml.get(k)) {
          float sr = rsk / (rsk + W.rr[k]);
          vs = vts * sr + (1.0f - sr) * W.vtrr[k];
        } else {
          vs = vts * W.vtboost[k];
        }
      } else {
        vs = W.vt1[k + 1];
      }
      W.vt1[k] = vs;
      if (vs > 1.e-3f) {
        ktop = imax(ktop, k);
        float dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
        substeps = imax(substeps, (int)(dt_ / (dz_k / vs) + 1.0f));
      }
    }
    if (ktop == nz) ktop = nz - 1;
    for (int n = 1; n <= substeps; ++n) {
      gfs_sedimentation(P, C, nz, nt, g, W.rs, W.vt1, dz_g, W.rho, W.qsten, r1, substeps, ktop, &snow_precip);
    }
  }

  // 2d) Ice (explicit sedimentation, ri + ni)
  if (mask_qi.any()) {
    W.vt1[nz + 1] = 0.0f;
    W.vt2[nz + 1] = 0.0f;
    int substeps = 1, ktop = 1;
    const float ci1 = PS(av_i) * PA1(cig, 3) * PS(oig2);
    const float ci2 = PS(av_i) * PA1(cig, 6) / PA1(cig, 7);
    const float bvi = PS(bv_i);
    for (int k = nz; k >= 1; --k) {
      float vi, vni;
      if (W.ri[k] > r1) {
        float rhof_k = sqrtf(rho_not / W.rho[k]);
        float pw = tempo_pow(W.ilami[k], bvi);
        vi = rhof_k * ci1 * pw;
        vni = rhof_k * ci2 * pw;
      } else {
        vi = W.vt1[k + 1];
        vni = W.vt2[k + 1];
      }
      W.vt1[k] = vi;
      W.vt2[k] = vni;
      if (vi > 1.e-3f) {
        ktop = imax(ktop, k);
        float dz_k = __ldg(&dz_g[(long long)(k - 1) * nt + g]);
        substeps = imax(substeps, (int)(dt_ / (dz_k / vi) + 1.0f));
      }
    }
    if (ktop == nz) ktop = nz - 1;
    for (int n = 1; n <= substeps; ++n) {
      gfs_sedimentation(P, C, nz, nt, g, W.ri, W.vt1, dz_g, W.rho, W.qiten, r1, substeps, ktop, &ice_precip);
      gfs_sedimentation(P, C, nz, nt, g, W.ni, W.vt2, dz_g, W.rho, W.niten, r2, substeps, ktop, nullptr);
    }
  }

  // 2e) Cloud (explicit sedimentation, rc ONLY — ncten is dead when nc1d==nullptr!)
  if (mask_qc.any()) {
    int ktop = 1;
    float hgt = 0.0f;
    for (int k = 1; k <= nz - 1; ++k) {
      if (W.rc[k] > r2) ktop = k;
      hgt += __ldg(&dz_g[(long long)(k - 1) * nt + g]);
      if (hgt > 500.0f) break;
    }
    for (int k = 1; k <= nz + 1; ++k) { W.vt1[k] = 0.0f; W.vt2[k] = 0.0f; }
    for (int k = 1; k <= nz; ++k) W.sl_qa[k] = mask_qc.get(k) ? nt_c_l : PS(nt_c_min);
    const int nu_c = get_nuc(P, nt_c_l);
    const float cc_pref = PS(av_c) * PA2(ccg, 5, nu_c) * PA1(ocg2, nu_c);
    const float cn_pref = PS(av_c) * PA2(ccg, 4, nu_c) * PA1(ocg1, nu_c);
    for (int k = ktop; k >= 1; --k) {
      float wk = __ldg(&w_g[(long long)(k - 1) * nt + g]);
      if (W.rc[k] > r1 && wk < 0.1f) {
        float rhof_k = sqrtf(rho_not / W.rho[k]);
        float pbc = tempo_pow(W.ilamc[k], PS(bv_c));
        W.vt1[k] = rhof_k * cc_pref * pbc;
        W.vt2[k] = rhof_k * cn_pref * pbc;
      }
    }
    gfs_sedimentation(P, C, nz, nt, g, W.rc, W.vt1, dz_g, W.rho, W.qcten, r1, 1, ktop, &cloud_precip);
    gfs_sedimentation(P, C, nz, nt, g, W.sl_qa, W.vt2, dz_g, W.rho, W.ncten, r2, 1, ktop, nullptr);
  }

  // =========================================================================
  // PASS 3: Fused freeze_cloud_melt_ice + final update + final checks +
  //         diagnostics (refl10cm, max_hail_diam, effective_radius) + writeback
  // =========================================================================
  float mh_sfc = 0.0f, mh_col = 0.0f;
  const int nhbins = PI(nhbins);
  const float rho_g_bg1 = PA1(rho_g, idx_bg1);
  const float am_g_bg1 = PA1(am_g, idx_bg1);
  const int nu_c_const = get_nuc(P, nt_c_l);

  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + g;
    float pii_k = __ldg(&pii_g[o]);
    float t1d_k = th_g[o] * pii_k;
    float pres_k = __ldg(&p_g[o]);
    float qv1d_k = qv_g[o];
    float qc1d_k = qc_g[o];
    float qr1d_k = qr_g[o];
    float qi1d_k = qi_g[o];
    float qs1d_k = qs_g[o];
    float qg1d_k = qg_g[o];
    float ni1d_k = ni_g[o];
    float nr1d_k = nr_g[o];

    float temp_k = W.temp[k];
    float qv_k = W.qv[k];
    float rho_k = W.rho[k];
    float tten_k = W.tten[k];
    float qvten_k = W.qvten[k];
    float qcten_k = W.qcten[k];
    float qiten_k = W.qiten[k];
    float qrten_k = W.qrten[k];
    float qsten_k = W.qsten[k];
    float qgten_k = W.qgten[k];
    float niten_k = W.niten[k];
    float nrten_k = W.nrten[k];
    float ncten_k = W.ncten[k];

    if (do_micro_flag) {
      float xri = tmax(0.0f, qi1d_k + qiten_k * dt_);
      if (temp_k > t0 && xri > 0.0f) {
        float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
        qcten_k += xri * odt_;
        ncten_k += ni1d_k * odt_;
        qiten_k = -qi1d_k * odt_;
        niten_k = -ni1d_k * odt_;
        tten_k -= PS(lfus) * ocp_k * xri * odt_;
      }
      float xrc = tmax(0.0f, qc1d_k + qcten_k * dt_);
      if (temp_k < PS(hgfrz) && xrc > 0.0f) {
        float ocp_k = 1.0f / (cp_val * (1.0f + 0.887f * qv_k));
        float lvap_k = lvap0 + (2106.0f - 4218.0f) * (temp_k - t0);
        float lfus2 = lsub - lvap_k;
        float xnc = nt_c_l / rho_k + ncten_k * dt_;
        qiten_k += xrc * odt_;
        niten_k += xnc * odt_;
        qcten_k = -qc1d_k * odt_;
        tten_k += lfus2 * ocp_k * xrc * odt_;
      }
    }

    t1d_k = t1d_k + tten_k * dt_;
    qv1d_k = tmax(min_qv, qv1d_k + qvten_k * dt_);
    rho_k = roverrv * pres_k / (rdry * temp_k * (qv_k + roverrv));

    float rc_k, ilamc_k, mvd_c_k;
    bool l_qc = gfs_cloud_check_k(P, nt_c_l, dt_, odt_, rho_k, qc1d_k, qcten_k, rc_k, ilamc_k, mvd_c_k);
    float rr_k, nr_rho_k, ilamr_k, mvd_r_k;
    bool l_qr = gfs_rain_check_k(P, dt_, odt_, rho_k, qr1d_k, nr1d_k, qrten_k, nrten_k,
                                 rr_k, nr_rho_k, ilamr_k, mvd_r_k);
    float ri_k, ni_rho_k, ilami_k;
    bool l_qi = gfs_ice_check_k(P, dt_, odt_, rho_k, qi1d_k, ni1d_k, qiten_k, niten_k,
                                ri_k, ni_rho_k, ilami_k);
    float rs_k;
    bool l_qs = gfs_snow_check_k(P, dt_, odt_, rho_k, qs1d_k, qsten_k, rs_k);
    float rg_k, ng_k, ilamg_k;
    bool l_qg = gfs_graupel_check_k(P, dt_, odt_, rho_k, idx_bg1, qg1d_k, qgten_k, rg_k, ng_k, ilamg_k);

    th_g[o] = t1d_k / pii_k;
    qv_g[o] = qv1d_k;
    qc_g[o] = qc1d_k;
    qr_g[o] = qr1d_k;
    nr_g[o] = nr1d_k;
    qi_g[o] = qi1d_k;
    ni_g[o] = ni1d_k;
    qs_g[o] = qs1d_k;
    qg_g[o] = qg1d_k;

    float smob_k = 0.0f, smoc_k = 0.0f, smoz_k = 0.0f;
    bool need_sm = l_qs && ((C.refl10cm_flag && refl_out != nullptr) || (C.re_snow_flag && effs_out != nullptr));
    if (need_sm) {
      float tc0 = tmin(-0.1f, temp_k - t0);
      if (C.refl10cm_flag && refl_out != nullptr) {
        float smo2_tmp = 0.0f;
        gfs_snow_moments(P, rs_k, tc0, &smob_k, &smoc_k, nullptr, nullptr, nullptr, &smo2_tmp, nullptr, nullptr, &smoz_k);
      } else {
        gfs_snow_moments(P, rs_k, tc0, &smob_k, &smoc_k, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
      }
    }

    if (refl_out != nullptr) {
      float dbz = -35.0f;
      if (C.refl10cm_flag) {
        float ze_r = 0.75e-22f, ze_s = 0.75e-22f, ze_g = 0.75e-22f;
        const float ze_h = 0.75e-22f;
        if (l_qr) {
          float lamr = 1.0f / ilamr_k;
          float n0_r = nr_rho_k * PS(org2) * tempo_pow(lamr, PA1(cre, 2));
          ze_r = n0_r * PA1(crg, 4) * tempo_pow(ilamr_k, PA1(cre, 4));
        }
        if (l_qs) {
          float fac = (6.0f / pi_val) * __fdiv_rn(PS(am_s), 900.0f);
          ze_s = (0.176f / 0.93f) * fac * fac * smoz_k;
        }
        if (l_qg) {
          float n0_g = ng_k * PS(ogg2) * tempo_pow(1.0f / ilamg_k, PA2(cge, 2, 1));
          float fac = (6.0f / pi_val) * __fdiv_rn(am_g_bg1, 900.0f);
          ze_g = (0.176f / 0.93f) * fac * fac * n0_g * PA2(cgg, 4, 1) * tempo_pow(ilamg_k, PA2(cge, 4, 1));
        }
        dbz = tmax(-35.0f, 10.0f * tempo_log10((ze_r + ze_s + ze_g + ze_h) * 1.e18f));
      }
      refl_out[o] = dbz;
    }

    if (C.max_hail_diameter_flag && l_qg && (rg_k / rho_k >= 1.e-6f) && (rho_g_bg1 >= 350.0f)) {
      float lamg = 1.0f / ilamg_k;
      float n0_g = ng_k * PS(ogg2) * tempo_pow(lamg, PA2(cge, 2, 1));
      float sum_nh = 0.0f, sum_t = 0.0f;
      int n;
      for (n = nhbins; n >= 1; --n) {
        float hb = PA1(hbins, n);
        float f_d = n0_g * tempo_pow(hb, PS(mu_g)) * tempo_exp(-lamg * hb) * PA1(dhbins, n);
        sum_nh += f_d;
        if (sum_nh > 0.0005f) break;
        sum_t = sum_nh;
      }
      float hail_max;
      if (n >= nhbins) {
        hail_max = PA1(hbins, nhbins);
      } else if (PA1(hbins, n + 1) > 1.e-3f) {
        hail_max = PA1(hbins, n) - (sum_nh - 0.0005f) / (sum_nh - sum_t) * (PA1(hbins, n) - PA1(hbins, n + 1));
      } else {
        hail_max = 1.e-4f;
      }
      float mh_k = 1000.0f * hail_max;
      if (k == 1) mh_sfc = mh_k;
      if (mh_k > mh_col) mh_col = mh_k;
    }

    if (effc_out != nullptr) {
      float re = (C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag && l_qc)
          ? tmax(2.51e-6f, tmin(0.5f * (3.0f + (float)nu_c_const) * ilamc_k, 50.e-6f)) * 1.0e6f
          : 0.0f;
      effc_out[o] = re;
    }
    if (effi_out != nullptr) {
      float re = (C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag && l_qi)
          ? tmax(2.51e-6f, tmin(0.5f * (3.0f + PS(mu_i)) * ilami_k, 125.e-6f)) * 1.0e6f
          : 0.0f;
      effi_out[o] = re;
    }
    if (effs_out != nullptr) {
      float re = (C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag && l_qs)
          ? tmax(5.01e-6f, tmin(0.5f * (smoc_k / smob_k), 999.e-6f)) * 1.0e6f
          : 0.0f;
      effs_out[o] = re;
    }
  }

  float frozen_sum = ice_precip + snow_precip + graupel_precip;
  float frozen_fraction = frozen_sum / (frozen_sum + rain_precip + r1);
  float frz_rain = ((W.temp[1] - t0) < -0.5f) ? (rain_precip + cloud_precip) : 0.0f;
  if (closed) rain_precip = rain_precip + cloud_precip;
  sfc[0LL * nt + g] = (double)rain_precip;
  sfc[1LL * nt + g] = (double)ice_precip;
  sfc[2LL * nt + g] = (double)snow_precip;
  sfc[3LL * nt + g] = (double)graupel_precip;
  sfc[4LL * nt + g] = (double)frz_rain;
  sfc[5LL * nt + g] = (double)frozen_fraction;
  sfc[6LL * nt + g] = (double)mh_sfc;
  sfc[7LL * nt + g] = (double)mh_col;
}
"""


#: gfs_snow_moments' second moment: TEMPO v3.2.5's flipped branches, and the mass moment itself at bm_s = 2
#: (woof.core.tempo_fast.corrected_snow_moments has the reason).
_SNOW_FLIPPED = """    smo2_ = tempo_pow(sb_val / a_, 1.0f / b_);
  } else {
    smo2_ = sb_val;
  }
"""
_SNOW_MASS = """    smo2_ = tempo_pow(sb_val / a_, 1.0f / b_);
  }
"""
_SNOW_TEST = ("  if (bm_s > 2.0f - 1.e-3f && bm_s < 2.0f + 1.e-3f) {\n",
              "  if (bm_s > 2.0f - 1.e-3f && bm_s < 2.0f + 1.e-3f) {\n    smo2_ = sb_val;\n  } else {\n")


def _kernel(snow_moments: str) -> str:
    if snow_moments != "mass":
        return KERNEL_GFS_FAST
    text = KERNEL_GFS_FAST
    for old, new in ((_SNOW_FLIPPED, _SNOW_MASS), _SNOW_TEST):
        if text.count(old) != 1:
            raise ValueError("GFS TEMPO: gfs_snow_moments' bm_s branch not found once")
        text = text.replace(old, new)
    return text


def gfs_fast_source(directory: Path, snow_moments: str = "upstream") -> str:
    """Expand ``tempo_common.cuh`` in binary32/tiled form with ``KERNEL_GFS_FAST``."""
    from woof.core.tempo_fast import _float_header
    from woof.core.tempo_runtime import _QUOTED_INCLUDE

    directory = directory.resolve()
    seen: set[Path] = set()

    def expand(source: str, base: Path) -> str:
        def one(match) -> str:
            path = (base / match.group(1)).resolve()
            if path in seen:
                return ""
            seen.add(path)
            text = path.read_text(encoding="utf-8")
            if path.parent == directory:
                text = _float_header(text, path.name, snow_moments)
            return expand(text, path.parent)
        return _QUOTED_INCLUDE.sub(one, source)

    from woof.core.pass_bound import bounded
    return bounded(expand(_kernel(snow_moments), directory))


def gfs_fast_fingerprint() -> str:
    return hashlib.sha256(KERNEL_GFS_FAST.encode("utf-8")).hexdigest()[:16]
