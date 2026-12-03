// SPDX-License-Identifier: Apache-2.0
// GENERATED FILE -- DO NOT EDIT BY HAND.
// Emitted by tools/ad/cuda-ad-gen (--compiled-rev-rrtmgp) directly from:
//   source: gpuwm/core/kernels/gfs_rrtmgp.cu
//   sha256: 4261fb575f51eedf161a8b7b03db071f3982776523a251d81e1e24b8ac4f064c
//
// Compiled zero-tape binary64 reverse-mode CUDA functions for:
//   1. lw_sources (longwave linear-in-tau layer sources)
//   2. gfs_rad_lw clear-sky optimal-angle two-stream solver
//   3. gfs_rad_lw Tang et al. (2018) layer rescaling & all-sky solver
//   4. sw_2stream (shortwave two-stream layer optics + adding solver, with gfs_sw_beam)
//   5. gfs_rad_sw surface albedo band split
//   6. gfs_rad_reduce g-point/band reverse seed & deterministic fixed-order warp band reduction
#pragma once

// --- Compiled forward & reverse of lw_sources (from gfs_rrtmgp.cu) ---
__device__ __forceinline__ void gad_gen_lw_sources_fwd(
    int L, const double* lsrc, const double* lev, const double* tl, const double* tr,
    double* sdn, double* sup) {
  const double thr = ::sqrt(::sqrt(((double)(((double)R_EPS)))));
  for (int k = 0; k < L; ++k) {
    const double t = tl[k];
    const double x = tr[k];
    double fact = 0.0;
    if ((t > thr)) {
      fact = (((((double)(1)) - x) / t) - x);
    } else {
      fact = (t * (((double)(0.5)) + (t * ((-((((double)(1)) / ((double)(3))))) + ((t * ((double)(1))) / ((double)(8)))))));
    }
    sup[k] = (((((double)(1)) - x) * lev[(k + 1)]) + ((((double)(2)) * fact) * (lsrc[k] - lev[(k + 1)])));
    sdn[k] = (((((double)(1)) - x) * lev[k]) + ((((double)(2)) * fact) * (lsrc[k] - lev[k])));
  }
}

__device__ __forceinline__ void gad_gen_lw_sources_rev(
    int L, const double* lsrc, const double* lev, const double* tl, const double* tr,
    double* a_lsrc, double* a_lev, double* a_tl, double* a_tr,
    double* a_sdn, double* a_sup) {
  const double thr = ::sqrt(::sqrt(((double)R_EPS)));
  for (int k = (L) - 1; k >= (0); --k) {
    const double t = tl[k];
    const double x = tr[k];
    double fact = 0.0;
    if ((t > thr)) {
      fact = (((((double)(1)) - x) / t) - x);
    } else {
      fact = (t * (((double)(0.5)) + (t * ((-((((double)(1)) / ((double)(3))))) + ((t * ((double)(1))) / ((double)(8)))))));
    }
    double a_t = 0.0;
    double a_x = 0.0;
    double a_fact = 0.0;
    if (a_sdn[k] != 0.0) {
      const double _a0 = a_sdn[k];
      a_sdn[k] = 0.0;
      const double _ad1 = (_a0);
      const double _ml2 = (_ad1);
      const double _mla3 = _ml2 * (lev[k]);
      const double _sb4 = (_mla3);
      const double _sbn5 = -_sb4;
      a_x += (_sbn5);
      const double _mlb6 = _ml2 * ((((double)(1)) - x));
      a_lev[k] += (_mlb6);
      const double _ml7 = (_ad1);
      const double _mla8 = _ml7 * ((lsrc[k] - lev[k]));
      const double _ml9 = (_mla8);
      const double _mlb10 = _ml9 * (((double)(2)));
      a_fact += (_mlb10);
      const double _mlb11 = _ml7 * ((((double)(2)) * fact));
      const double _sb12 = (_mlb11);
      a_lsrc[k] += (_sb12);
      const double _sbn13 = -_sb12;
      a_lev[k] += (_sbn13);
    }
    if (a_sup[k] != 0.0) {
      const double _a14 = a_sup[k];
      a_sup[k] = 0.0;
      const double _ad15 = (_a14);
      const double _ml16 = (_ad15);
      const double _mla17 = _ml16 * (lev[(k + 1)]);
      const double _sb18 = (_mla17);
      const double _sbn19 = -_sb18;
      a_x += (_sbn19);
      const double _mlb20 = _ml16 * ((((double)(1)) - x));
      a_lev[(k + 1)] += (_mlb20);
      const double _ml21 = (_ad15);
      const double _mla22 = _ml21 * ((lsrc[k] - lev[(k + 1)]));
      const double _ml23 = (_mla22);
      const double _mlb24 = _ml23 * (((double)(2)));
      a_fact += (_mlb24);
      const double _mlb25 = _ml21 * ((((double)(2)) * fact));
      const double _sb26 = (_mlb25);
      a_lsrc[k] += (_sb26);
      const double _sbn27 = -_sb26;
      a_lev[(k + 1)] += (_sbn27);
    }
    if ((t > thr)) {
      if (a_fact != 0.0) {
        const double _a28 = a_fact;
        a_fact = 0.0;
        const double _sb29 = (_a28);
        const double _dv30 = (_sb29);
        const double _dvb31 = (t);
        const double _inv32 = 1.0 / _dvb31;
        const double _dva33 = _dv30 * _inv32;
        const double _sb34 = (_dva33);
        const double _sbn35 = -_sb34;
        a_x += (_sbn35);
        const double _dvba36 = -_dv30 * ((((double)(1)) - x)) * _inv32 * _inv32;
        a_t += (_dvba36);
        const double _sbn37 = -_sb29;
        a_x += (_sbn37);
      }
    } else {
      if (a_fact != 0.0) {
        const double _a38 = a_fact;
        a_fact = 0.0;
        const double _ml39 = (_a38);
        const double _mla40 = _ml39 * ((((double)(0.5)) + (t * ((-((((double)(1)) / ((double)(3))))) + ((t * ((double)(1))) / ((double)(8)))))));
        a_t += (_mla40);
        const double _mlb41 = _ml39 * (t);
        const double _ad42 = (_mlb41);
        const double _ml43 = (_ad42);
        const double _mla44 = _ml43 * (((-((((double)(1)) / ((double)(3))))) + ((t * ((double)(1))) / ((double)(8)))));
        a_t += (_mla44);
        const double _mlb45 = _ml43 * (t);
        const double _ad46 = (_mlb45);
        const double _dv47 = (_ad46);
        const double _dvb48 = (((double)(8)));
        const double _inv49 = 1.0 / _dvb48;
        const double _dva50 = _dv47 * _inv49;
        const double _ml51 = (_dva50);
        const double _mla52 = _ml51 * (((double)(1)));
        a_t += (_mla52);
      }
    }
    if (a_x != 0.0) {
      const double _a53 = a_x;
      a_tr[k] += (_a53);
    }
    if (a_t != 0.0) {
      const double _a54 = a_t;
      a_tl[k] += (_a54);
    }
  }
}

// --- Compiled reverse of gfs_rad_lw clear-sky solver (from gfs_rrtmgp.cu) ---
__device__ __noinline__ void gad_gen_lw_clear_solver_rev(
    int L, double fit0, double fit1,
    const double* taucl, const double* lsrc, const double* lev,
    double emis, double sfc_src,
    const double* s_upc, const double* s_dnc,
    double* a_taucl, double* a_lsrc, double* a_lev,
    double& a_emis, double& a_sfc_src) {
  double tl[MAXLAY], tr[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  double rdn[MAXLAY + 1], rup[MAXLAY + 1];
  const double salb = (((double)(1)) - emis);
  double tsum = 0;
  for (int k = 0; k < L; ++k) {
    tsum = (tsum + taucl[k]);
  }
  const double D = ((fit0 * ::exp((-(tsum)))) + fit1);
  for (int k = 0; k < L; ++k) {
    tl[k] = (taucl[k] * D);
    tr[k] = ::exp((-(tl[k])));
  }
  gad_gen_lw_sources_fwd(L, lsrc, lev, tl, tr, sdn, sup);
  rdn[L] = ((double)(0));
  for (int k = (L - 1); k >= 0; --k) {
    rdn[k] = ((tr[k] * rdn[(k + 1)]) + sdn[k]);
  }
  rup[0] = ((rdn[0] * salb) + (emis * sfc_src));
  for (int k = 1; k <= L; ++k) {
    rup[k] = ((tr[(k - 1)] * rup[(k - 1)]) + sup[(k - 1)]);
  }
  double a_tl[MAXLAY], a_tr[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY];
  double a_rdn[MAXLAY + 1], a_rup[MAXLAY + 1];
  for (int _k = 0; _k < L; ++_k) { a_tl[_k] = 0.0; a_tr[_k] = 0.0; a_sdn[_k] = 0.0; a_sup[_k] = 0.0; }
  for (int _k = 0; _k <= L; ++_k) { a_rdn[_k] = 0.0; a_rup[_k] = 0.0; }
  double a_D = 0.0;
  double a_salb = 0.0;
  double a_tsum = 0.0;
  for (int k = (L); k >= (0); --k) {
    const double _s41 = s_dnc[k];
    if (_s41 != 0.0) {
      const double _ml42 = (_s41);
      const double _mlb43 = _ml42 * ((3.141592653589793 * ((double)(1))));
      a_rdn[k] += (_mlb43);
    }
    const double _s44 = s_upc[k];
    if (_s44 != 0.0) {
      const double _ml45 = (_s44);
      const double _mlb46 = _ml45 * ((3.141592653589793 * ((double)(1))));
      a_rup[k] += (_mlb46);
    }
  }
  for (int k = (L); k >= (1); --k) {
    if (a_rup[k] != 0.0) {
      const double _a36 = a_rup[k];
      a_rup[k] = 0.0;
      const double _ad37 = (_a36);
      const double _ml38 = (_ad37);
      const double _mla39 = _ml38 * (rup[(k - 1)]);
      a_tr[(k - 1)] += (_mla39);
      const double _mlb40 = _ml38 * (tr[(k - 1)]);
      a_rup[(k - 1)] += (_mlb40);
      a_sup[(k - 1)] += (_ad37);
    }
  }
  if (a_rup[0] != 0.0) {
    const double _a28 = a_rup[0];
    a_rup[0] = 0.0;
    const double _ad29 = (_a28);
    const double _ml30 = (_ad29);
    const double _mla31 = _ml30 * (salb);
    a_rdn[0] += (_mla31);
    const double _mlb32 = _ml30 * (rdn[0]);
    a_salb += (_mlb32);
    const double _ml33 = (_ad29);
    const double _mla34 = _ml33 * (sfc_src);
    a_emis += (_mla34);
    const double _mlb35 = _ml33 * (emis);
    a_sfc_src += (_mlb35);
  }
  for (int k = (0); k <= ((L - 1)); ++k) {
    if (a_rdn[k] != 0.0) {
      const double _a23 = a_rdn[k];
      a_rdn[k] = 0.0;
      const double _ad24 = (_a23);
      const double _ml25 = (_ad24);
      const double _mla26 = _ml25 * (rdn[(k + 1)]);
      a_tr[k] += (_mla26);
      const double _mlb27 = _ml25 * (tr[k]);
      a_rdn[(k + 1)] += (_mlb27);
      a_sdn[k] += (_ad24);
    }
  }
  if (a_rdn[L] != 0.0) {
    const double _a22 = a_rdn[L];
    a_rdn[L] = 0.0;
  }
  gad_gen_lw_sources_rev(L, lsrc, lev, tl, tr, a_lsrc, a_lev, a_tl, a_tr, a_sdn, a_sup);
  for (int k = (L) - 1; k >= (0); --k) {
    if (a_tr[k] != 0.0) {
      const double _a13 = a_tr[k];
      a_tr[k] = 0.0;
      const double _ex14 = (_a13);
      const double _exv15 = ::exp((-(tl[k])));
      const double _exa16 = _ex14 * _exv15;
      const double _u17 = -(_exa16);
      a_tl[k] += (_u17);
    }
    if (a_tl[k] != 0.0) {
      const double _a18 = a_tl[k];
      a_tl[k] = 0.0;
      const double _ml19 = (_a18);
      const double _mla20 = _ml19 * (D);
      a_taucl[k] += (_mla20);
      const double _mlb21 = _ml19 * (taucl[k]);
      a_D += (_mlb21);
    }
  }
  if (a_D != 0.0) {
    const double _a5 = a_D;
    a_D = 0.0;
    const double _ad6 = (_a5);
    const double _ml7 = (_ad6);
    const double _mlb8 = _ml7 * (fit0);
    const double _ex9 = (_mlb8);
    const double _exv10 = ::exp((-(tsum)));
    const double _exa11 = _ex9 * _exv10;
    const double _u12 = -(_exa11);
    a_tsum += (_u12);
  }
  for (int k = (L) - 1; k >= (0); --k) {
    if (a_tsum != 0.0) {
      const double _a3 = a_tsum;
      a_tsum = 0.0;
      const double _ad4 = (_a3);
      a_tsum += (_ad4);
      a_taucl[k] += (_ad4);
    }
  }
  if (a_salb != 0.0) {
    const double _a0 = a_salb;
    a_salb = 0.0;
    const double _sb1 = (_a0);
    const double _sbn2 = -_sb1;
    a_emis += (_sbn2);
  }
}

// --- Compiled forward & reverse of gfs_rad_lw Tang layer rescaling (from gfs_rrtmgp.cu) ---
__device__ __forceinline__ void gad_gen_lw_tang_scale_fwd(
    int k, double D, double tc, double sc, double gc, const double* taucl,
    double* Cn, double* tl, double* tr, double* An) {
  const double t12 = (tc + taucl[k]);
  const double ssal = ((tc * sc) / ((((double)(((double)OP_EPS)))) > (t12) ? (((double)(((double)OP_EPS)))) : (t12)));
  const double gl = gc;
  const double wb = ((ssal * (((double)(1)) - gl)) * ((double)(0.5)));
  const double scaleTau = ((((double)(1)) - ssal) + wb);
  Cn[k] = ((((double)(0.4)) * wb) / scaleTau);
  tl[k] = ((t12 * D) * scaleTau);
  tr[k] = ::exp((-(tl[k])));
  An[k] = (((double)(1)) - (tr[k] * tr[k]));
}

__device__ __forceinline__ void gad_gen_lw_tang_scale_rev(
    int k, double D, double tc, double sc, double gc, const double* taucl,
    double* Cn, double* tl, double* tr, double* An,
    double* a_Cn, double* a_tl, double* a_tr, double* a_An,
    double& a_tc, double& a_sc, double& a_gc, double* a_taucl) {
  const double t12 = (tc + taucl[k]);
  const double ssal = ((tc * sc) / ((((double)(((double)OP_EPS)))) > (t12) ? (((double)(((double)OP_EPS)))) : (t12)));
  const double gl = gc;
  const double wb = ((ssal * (((double)(1)) - gl)) * ((double)(0.5)));
  const double scaleTau = ((((double)(1)) - ssal) + wb);
  Cn[k] = ((((double)(0.4)) * wb) / scaleTau);
  tl[k] = ((t12 * D) * scaleTau);
  tr[k] = ::exp((-(tl[k])));
  An[k] = (((double)(1)) - (tr[k] * tr[k]));
  double a_t12 = 0.0;
  double a_ssal = 0.0;
  double a_gl = 0.0;
  double a_wb = 0.0;
  double a_scaleTau = 0.0;
  if (a_An[k] != 0.0) {
    const double _a0 = a_An[k];
    a_An[k] = 0.0;
    const double _sb1 = (_a0);
    const double _sbn2 = -_sb1;
    const double _ml3 = (_sbn2);
    const double _mla4 = _ml3 * (tr[k]);
    a_tr[k] += (_mla4);
    const double _mlb5 = _ml3 * (tr[k]);
    a_tr[k] += (_mlb5);
  }
  if (a_tr[k] != 0.0) {
    const double _a6 = a_tr[k];
    a_tr[k] = 0.0;
    const double _ex7 = (_a6);
    const double _exv8 = ::exp((-(tl[k])));
    const double _exa9 = _ex7 * _exv8;
    const double _u10 = -(_exa9);
    a_tl[k] += (_u10);
  }
  if (a_tl[k] != 0.0) {
    const double _a11 = a_tl[k];
    a_tl[k] = 0.0;
    const double _ml12 = (_a11);
    const double _mla13 = _ml12 * (scaleTau);
    const double _ml14 = (_mla13);
    const double _mla15 = _ml14 * (D);
    a_t12 += (_mla15);
    const double _mlb16 = _ml12 * ((t12 * D));
    a_scaleTau += (_mlb16);
  }
  if (a_Cn[k] != 0.0) {
    const double _a17 = a_Cn[k];
    a_Cn[k] = 0.0;
    const double _dv18 = (_a17);
    const double _dvb19 = (scaleTau);
    const double _inv20 = 1.0 / _dvb19;
    const double _dva21 = _dv18 * _inv20;
    const double _ml22 = (_dva21);
    const double _mlb23 = _ml22 * (((double)(0.4)));
    a_wb += (_mlb23);
    const double _dvba24 = -_dv18 * ((((double)(0.4)) * wb)) * _inv20 * _inv20;
    a_scaleTau += (_dvba24);
  }
  if (a_scaleTau != 0.0) {
    const double _a25 = a_scaleTau;
    const double _ad26 = (_a25);
    const double _sb27 = (_ad26);
    const double _sbn28 = -_sb27;
    a_ssal += (_sbn28);
    a_wb += (_ad26);
  }
  if (a_wb != 0.0) {
    const double _a29 = a_wb;
    const double _ml30 = (_a29);
    const double _mla31 = _ml30 * (((double)(0.5)));
    const double _ml32 = (_mla31);
    const double _mla33 = _ml32 * ((((double)(1)) - gl));
    a_ssal += (_mla33);
    const double _mlb34 = _ml32 * (ssal);
    const double _sb35 = (_mlb34);
    const double _sbn36 = -_sb35;
    a_gl += (_sbn36);
  }
  if (a_gl != 0.0) {
    const double _a37 = a_gl;
    a_gc += (_a37);
  }
  if (a_ssal != 0.0) {
    const double _a38 = a_ssal;
    const double _dv39 = (_a38);
    const double _dvb40 = (((((double)(((double)OP_EPS)))) > (t12) ? (((double)(((double)OP_EPS)))) : (t12)));
    const double _inv41 = 1.0 / _dvb40;
    const double _dva42 = _dv39 * _inv41;
    const double _ml43 = (_dva42);
    const double _mla44 = _ml43 * (sc);
    a_tc += (_mla44);
    const double _mlb45 = _ml43 * (tc);
    a_sc += (_mlb45);
    const double _dvba46 = -_dv39 * ((tc * sc)) * _inv41 * _inv41;
    const double _mx47 = (_dvba46);
    const double _mxa48 = (((double)(((double)OP_EPS))));
    const double _mxb49 = (t12);
    if (_mxa48 > _mxb49) {
    } else {
      a_t12 += (_mx47);
    }
  }
  if (a_t12 != 0.0) {
    const double _a50 = a_t12;
    const double _ad51 = (_a50);
    a_tc += (_ad51);
    a_taucl[k] += (_ad51);
  }
}

// --- Compiled reverse of gfs_rad_lw all-sky Tang solver (from gfs_rrtmgp.cu) ---
__device__ __noinline__ void gad_gen_lw_tang_solver_rev(
    int L, const double* lsrc, const double* lev,
    const double* Cn, const double* tl, const double* tr, const double* An,
    double emis, double sfc_src,
    const double* s_up, const double* s_dn,
    double* a_lsrc, double* a_lev,
    double* a_Cn, double* a_tl, double* a_tr, double* a_An,
    double& a_emis, double& a_sfc_src) {
  double sdn[MAXLAY], sup[MAXLAY], rdn[MAXLAY + 1], rup[MAXLAY + 1];
  double rdn__s0[MAXLAY + 1];
  const double salb = (((double)(1)) - emis);
  gad_gen_lw_sources_fwd(L, lsrc, lev, tl, tr, sdn, sup);
  rdn[L] = ((double)(0));
  for (int k = (L - 1); k >= 0; --k) {
    rdn[k] = ((tr[k] * rdn[(k + 1)]) + sdn[k]);
  }
  rup[0] = ((rdn[0] * salb) + (emis * sfc_src));
  for (int k = 0; k < L; ++k) {
    const double adj = (Cn[k] * (((An[k] * rdn[(k + 1)]) - (tr[k] * sdn[k])) - sup[k]));
    rup[(k + 1)] = (((tr[k] * rup[k]) + sup[k]) + adj);
  }
  for (int _si = 0; _si < (L + 1); ++_si) rdn__s0[_si] = rdn[_si];
  for (int k = (L - 1); k >= 0; --k) {
    const double adj = (Cn[k] * (((An[k] * rup[k]) - (tr[k] * sup[k])) - sdn[k]));
    rdn[k] = (((tr[k] * rdn[(k + 1)]) + sdn[k]) + adj);
  }
  double a_sdn[MAXLAY], a_sup[MAXLAY], a_rdn[MAXLAY + 1], a_rup[MAXLAY + 1];
  for (int _k = 0; _k < L; ++_k) { a_sdn[_k] = 0.0; a_sup[_k] = 0.0; }
  for (int _k = 0; _k <= L; ++_k) { a_rdn[_k] = 0.0; a_rup[_k] = 0.0; }
  double a_salb = 0.0;
  for (int k = (L); k >= (0); --k) {
    const double _s57 = s_dn[k];
    if (_s57 != 0.0) {
      const double _ml58 = (_s57);
      const double _mlb59 = _ml58 * ((3.141592653589793 * ((double)(1))));
      a_rdn[k] += (_mlb59);
    }
    const double _s60 = s_up[k];
    if (_s60 != 0.0) {
      const double _ml61 = (_s60);
      const double _mlb62 = _ml61 * ((3.141592653589793 * ((double)(1))));
      a_rup[k] += (_mlb62);
    }
  }
  for (int k = (0); k <= ((L - 1)); ++k) {
    const double adj = (Cn[k] * (((An[k] * rup[k]) - (tr[k] * sup[k])) - sdn[k]));
    double a_adj = 0.0;
    if (a_rdn[k] != 0.0) {
      const double _a37 = a_rdn[k];
      a_rdn[k] = 0.0;
      const double _ad38 = (_a37);
      const double _ad39 = (_ad38);
      const double _ml40 = (_ad39);
      const double _mla41 = _ml40 * (rdn[(k + 1)]);
      a_tr[k] += (_mla41);
      const double _mlb42 = _ml40 * (tr[k]);
      a_rdn[(k + 1)] += (_mlb42);
      a_sdn[k] += (_ad39);
      a_adj += (_ad38);
    }
    if (a_adj != 0.0) {
      const double _a43 = a_adj;
      const double _ml44 = (_a43);
      const double _mla45 = _ml44 * ((((An[k] * rup[k]) - (tr[k] * sup[k])) - sdn[k]));
      a_Cn[k] += (_mla45);
      const double _mlb46 = _ml44 * (Cn[k]);
      const double _sb47 = (_mlb46);
      const double _sb48 = (_sb47);
      const double _ml49 = (_sb48);
      const double _mla50 = _ml49 * (rup[k]);
      a_An[k] += (_mla50);
      const double _mlb51 = _ml49 * (An[k]);
      a_rup[k] += (_mlb51);
      const double _sbn52 = -_sb48;
      const double _ml53 = (_sbn52);
      const double _mla54 = _ml53 * (sup[k]);
      a_tr[k] += (_mla54);
      const double _mlb55 = _ml53 * (tr[k]);
      a_sup[k] += (_mlb55);
      const double _sbn56 = -_sb47;
      a_sdn[k] += (_sbn56);
    }
  }
  for (int k = (L) - 1; k >= (0); --k) {
    const double adj = (Cn[k] * (((An[k] * rdn__s0[(k + 1)]) - (tr[k] * sdn[k])) - sup[k]));
    double a_adj = 0.0;
    if (a_rup[(k + 1)] != 0.0) {
      const double _a17 = a_rup[(k + 1)];
      a_rup[(k + 1)] = 0.0;
      const double _ad18 = (_a17);
      const double _ad19 = (_ad18);
      const double _ml20 = (_ad19);
      const double _mla21 = _ml20 * (rup[k]);
      a_tr[k] += (_mla21);
      const double _mlb22 = _ml20 * (tr[k]);
      a_rup[k] += (_mlb22);
      a_sup[k] += (_ad19);
      a_adj += (_ad18);
    }
    if (a_adj != 0.0) {
      const double _a23 = a_adj;
      const double _ml24 = (_a23);
      const double _mla25 = _ml24 * ((((An[k] * rdn__s0[(k + 1)]) - (tr[k] * sdn[k])) - sup[k]));
      a_Cn[k] += (_mla25);
      const double _mlb26 = _ml24 * (Cn[k]);
      const double _sb27 = (_mlb26);
      const double _sb28 = (_sb27);
      const double _ml29 = (_sb28);
      const double _mla30 = _ml29 * (rdn__s0[(k + 1)]);
      a_An[k] += (_mla30);
      const double _mlb31 = _ml29 * (An[k]);
      a_rdn[(k + 1)] += (_mlb31);
      const double _sbn32 = -_sb28;
      const double _ml33 = (_sbn32);
      const double _mla34 = _ml33 * (sdn[k]);
      a_tr[k] += (_mla34);
      const double _mlb35 = _ml33 * (tr[k]);
      a_sdn[k] += (_mlb35);
      const double _sbn36 = -_sb27;
      a_sup[k] += (_sbn36);
    }
  }
  if (a_rup[0] != 0.0) {
    const double _a9 = a_rup[0];
    a_rup[0] = 0.0;
    const double _ad10 = (_a9);
    const double _ml11 = (_ad10);
    const double _mla12 = _ml11 * (salb);
    a_rdn[0] += (_mla12);
    const double _mlb13 = _ml11 * (rdn__s0[0]);
    a_salb += (_mlb13);
    const double _ml14 = (_ad10);
    const double _mla15 = _ml14 * (sfc_src);
    a_emis += (_mla15);
    const double _mlb16 = _ml14 * (emis);
    a_sfc_src += (_mlb16);
  }
  for (int k = (0); k <= ((L - 1)); ++k) {
    if (a_rdn[k] != 0.0) {
      const double _a4 = a_rdn[k];
      a_rdn[k] = 0.0;
      const double _ad5 = (_a4);
      const double _ml6 = (_ad5);
      const double _mla7 = _ml6 * (rdn__s0[(k + 1)]);
      a_tr[k] += (_mla7);
      const double _mlb8 = _ml6 * (tr[k]);
      a_rdn[(k + 1)] += (_mlb8);
      a_sdn[k] += (_ad5);
    }
  }
  if (a_rdn[L] != 0.0) {
    const double _a3 = a_rdn[L];
    a_rdn[L] = 0.0;
  }
  gad_gen_lw_sources_rev(L, lsrc, lev, tl, tr, a_lsrc, a_lev, a_tl, a_tr, a_sdn, a_sup);
  if (a_salb != 0.0) {
    const double _a0 = a_salb;
    a_salb = 0.0;
    const double _sb1 = (_a0);
    const double _sbn2 = -_sb1;
    a_emis += (_sbn2);
  }
}

// --- Compiled reverse of sw_2stream (from gfs_rrtmgp.cu, with gfs_sw_beam hook) ---
__device__ __noinline__ void gad_sw_2stream_rev(
    int /*t*/, int L,
    const double* tau, const double* ssa, const double* g,
    double mu0, double toa, double adir, double adif,
    const double* s_up, const double* s_dn, const double* s_dir,
    double* a_tau, double* a_ssa, double* a_g,
    double& a_mu0, double& a_adir, double& a_adif,
    int& /*local_maxcnt*/) {
  double up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1];
  double Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  double alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];
  double dn__s0[MAXLAY + 1];
  const double min_k = (((double)(1.e4)) * ((double)(2.220446049250313e-16)));
  const double min_mu0 = ::sqrt(((double)(2.220446049250313e-16)));
  dir[L] = (toa * mu0);
  dn[L] = 0;
  for (int j = 1; j <= L; ++j) {
    const int li = (L - j);
    const double inc = dir[(li + 1)];
    const double ts = ((double)(tau[li]));
    const double w0 = ((double)(ssa[li]));
    const double gs = ((double)(g[li]));
    const double gamma1 = ((((double)(8)) - (w0 * (((double)(5)) + (((double)(3)) * gs)))) * ((double)(.25)));
    const double gamma2 = ((((double)(3)) * (w0 * (((double)(1)) - gs))) * ((double)(.25)));
    const double k = ::sqrt(((((gamma1 - gamma2) * (gamma1 + gamma2))) > (min_k) ? (((gamma1 - gamma2) * (gamma1 + gamma2))) : (min_k)));
    const double e1 = ::exp(((-(ts)) * k));
    const double e2 = (e1 * e1);
    const double RT = (((double)(1)) / ((k * (((double)(1)) + e2)) + (gamma1 * (((double)(1)) - e2))));
    Rdif[li] = ((RT * gamma2) * (((double)(1)) - e2));
    Tdif[li] = (((RT * ((double)(2))) * k) * e1);
    const double mu = ((min_mu0) > (mu0) ? (min_mu0) : (mu0));
    const double k_mu = (k * mu);
    const double d1 = (((double)(1)) - (k_mu * k_mu));
    const double RT__v1 = ((w0 * RT) / (((::fabs((((double)(1)) - (k_mu * k_mu))) >= ((double)(2.220446049250313e-16)))) ? (d1) : (((double)(2.220446049250313e-16)))));
    const double gamma3 = ((((double)(2)) - ((((double)(3)) * mu) * gs)) * ((double)(.25)));
    const double gamma4 = (((double)(1)) - gamma3);
    const double alpha1 = ((gamma1 * gamma4) + (gamma2 * gamma3));
    const double alpha2 = ((gamma1 * gamma3) + (gamma2 * gamma4));
    const double kg3 = (k * gamma3);
    const double kg4 = (k * gamma4);
    const double Tn = ::exp(((-(ts)) / mu));
    const double Rdir = (RT__v1 * ((((((double)(1)) - k_mu) * (alpha2 + kg3)) - (((((double)(1)) + k_mu) * (alpha2 - kg3)) * e2)) - (((((double)(2.0)) * (kg3 - (alpha2 * k_mu))) * e1) * Tn)));
    const double Tdir = ((-(RT__v1)) * (((((((double)(1)) + k_mu) * (alpha1 + kg4)) * Tn) - ((((((double)(1)) - k_mu) * (alpha1 - kg4)) * e2) * Tn)) - ((((double)(2.0)) * (kg4 + (alpha1 * k_mu))) * e1)));
    const double Rdir__v1 = ((((double)(0.0))) > (((Rdir) < ((((double)(1.0)) - Tn)) ? (Rdir) : ((((double)(1.0)) - Tn)))) ? (((double)(0.0))) : (((Rdir) < ((((double)(1.0)) - Tn)) ? (Rdir) : ((((double)(1.0)) - Tn)))));
    const double Tdir__v1 = ((((double)(0.0))) > (((Tdir) < (((((double)(1.0)) - Tn) - Rdir__v1)) ? (Tdir) : (((((double)(1.0)) - Tn) - Rdir__v1)))) ? (((double)(0.0))) : (((Tdir) < (((((double)(1.0)) - Tn) - Rdir__v1)) ? (Tdir) : (((((double)(1.0)) - Tn) - Rdir__v1)))));
    sup[li] = (Rdir__v1 * inc);
    sdn[li] = (Tdir__v1 * inc);
    dir[li] = (Tn * inc);
  }
  const double ssrc = (((mu0 > ((double)(0)))) ? ((dir[0] * adir)) : (((double)(0))));
  if ((mu0 <= ((double)(0)))) {
    for (int k = 0; k < L; ++k) {
      sup[k] = 0;
      sdn[k] = 0;
    }
  }
  alb[0] = adif;
  src[0] = ssrc;
  for (int k = 0; k < L; ++k) {
    den[k] = (((double)(1)) / (((double)(1)) - (Rdif[k] * alb[k])));
    alb[(k + 1)] = (Rdif[k] + (((Tdif[k] * Tdif[k]) * alb[k]) * den[k]));
    src[(k + 1)] = (sup[k] + ((Tdif[k] * den[k]) * (src[k] + (alb[k] * sdn[k]))));
  }
  up[L] = ((dn[L] * alb[L]) + src[L]);
  for (int k = (L - 1); k >= 0; --k) {
    dn[k] = ((((Tdif[k] * dn[(k + 1)]) + (Rdif[k] * src[k])) + sdn[k]) * den[k]);
    up[k] = ((dn[k] * alb[k]) + src[k]);
  }
  for (int _si = 0; _si < (L + 1); ++_si) dn__s0[_si] = dn[_si];
  for (int k = 0; k <= L; ++k) {
    dn[k] = (dn[k] + dir[k]);
  }
  double a_up[MAXLAY + 1], a_dn[MAXLAY + 1], a_dir[MAXLAY + 1];
  double a_Rdif[MAXLAY], a_Tdif[MAXLAY], a_sdn[MAXLAY], a_sup[MAXLAY];
  double a_alb[MAXLAY + 1], a_src[MAXLAY + 1], a_den[MAXLAY];
  for (int _k = 0; _k < L; ++_k) {
    a_Rdif[_k] = 0.0; a_Tdif[_k] = 0.0; a_sdn[_k] = 0.0; a_sup[_k] = 0.0; a_den[_k] = 0.0;
  }
  for (int _k = 0; _k <= L; ++_k) {
    a_up[_k] = s_up[_k]; a_dn[_k] = s_dn[_k]; a_dir[_k] = s_dir[_k];
    a_alb[_k] = 0.0; a_src[_k] = 0.0;
  }
  double a_ssrc = 0.0;
  for (int k = (L); k >= (0); --k) {
    if (a_dn[k] != 0.0) {
      const double _a330 = a_dn[k];
      a_dn[k] = 0.0;
      const double _ad331 = (_a330);
      a_dn[k] += (_ad331);
      a_dir[k] += (_ad331);
    }
  }
  for (int k = (0); k <= ((L - 1)); ++k) {
    if (a_up[k] != 0.0) {
      const double _a313 = a_up[k];
      a_up[k] = 0.0;
      const double _ad314 = (_a313);
      const double _ml315 = (_ad314);
      const double _mla316 = _ml315 * (alb[k]);
      a_dn[k] += (_mla316);
      const double _mlb317 = _ml315 * (dn__s0[k]);
      a_alb[k] += (_mlb317);
      a_src[k] += (_ad314);
    }
    if (a_dn[k] != 0.0) {
      const double _a318 = a_dn[k];
      a_dn[k] = 0.0;
      const double _ml319 = (_a318);
      const double _mla320 = _ml319 * (den[k]);
      const double _ad321 = (_mla320);
      const double _ad322 = (_ad321);
      const double _ml323 = (_ad322);
      const double _mla324 = _ml323 * (dn__s0[(k + 1)]);
      a_Tdif[k] += (_mla324);
      const double _mlb325 = _ml323 * (Tdif[k]);
      a_dn[(k + 1)] += (_mlb325);
      const double _ml326 = (_ad322);
      const double _mla327 = _ml326 * (src[k]);
      a_Rdif[k] += (_mla327);
      const double _mlb328 = _ml326 * (Rdif[k]);
      a_src[k] += (_mlb328);
      a_sdn[k] += (_ad321);
      const double _mlb329 = _ml319 * ((((Tdif[k] * dn__s0[(k + 1)]) + (Rdif[k] * src[k])) + sdn[k]));
      a_den[k] += (_mlb329);
    }
  }
  if (a_up[L] != 0.0) {
    const double _a308 = a_up[L];
    a_up[L] = 0.0;
    const double _ad309 = (_a308);
    const double _ml310 = (_ad309);
    const double _mla311 = _ml310 * (alb[L]);
    a_dn[L] += (_mla311);
    const double _mlb312 = _ml310 * (dn__s0[L]);
    a_alb[L] += (_mlb312);
    a_src[L] += (_ad309);
  }
  for (int k = (L) - 1; k >= (0); --k) {
    if (a_src[(k + 1)] != 0.0) {
      const double _a275 = a_src[(k + 1)];
      a_src[(k + 1)] = 0.0;
      const double _ad276 = (_a275);
      a_sup[k] += (_ad276);
      const double _ml277 = (_ad276);
      const double _mla278 = _ml277 * ((src[k] + (alb[k] * sdn[k])));
      const double _ml279 = (_mla278);
      const double _mla280 = _ml279 * (den[k]);
      a_Tdif[k] += (_mla280);
      const double _mlb281 = _ml279 * (Tdif[k]);
      a_den[k] += (_mlb281);
      const double _mlb282 = _ml277 * ((Tdif[k] * den[k]));
      const double _ad283 = (_mlb282);
      a_src[k] += (_ad283);
      const double _ml284 = (_ad283);
      const double _mla285 = _ml284 * (sdn[k]);
      a_alb[k] += (_mla285);
      const double _mlb286 = _ml284 * (alb[k]);
      a_sdn[k] += (_mlb286);
    }
    if (a_alb[(k + 1)] != 0.0) {
      const double _a287 = a_alb[(k + 1)];
      a_alb[(k + 1)] = 0.0;
      const double _ad288 = (_a287);
      a_Rdif[k] += (_ad288);
      const double _ml289 = (_ad288);
      const double _mla290 = _ml289 * (den[k]);
      const double _ml291 = (_mla290);
      const double _mla292 = _ml291 * (alb[k]);
      const double _ml293 = (_mla292);
      const double _mla294 = _ml293 * (Tdif[k]);
      a_Tdif[k] += (_mla294);
      const double _mlb295 = _ml293 * (Tdif[k]);
      a_Tdif[k] += (_mlb295);
      const double _mlb296 = _ml291 * ((Tdif[k] * Tdif[k]));
      a_alb[k] += (_mlb296);
      const double _mlb297 = _ml289 * (((Tdif[k] * Tdif[k]) * alb[k]));
      a_den[k] += (_mlb297);
    }
    if (a_den[k] != 0.0) {
      const double _a298 = a_den[k];
      a_den[k] = 0.0;
      const double _dv299 = (_a298);
      const double _dvb300 = ((((double)(1)) - (Rdif[k] * alb[k])));
      const double _inv301 = 1.0 / _dvb300;
      const double _dvba302 = -_dv299 * (((double)(1))) * _inv301 * _inv301;
      const double _sb303 = (_dvba302);
      const double _sbn304 = -_sb303;
      const double _ml305 = (_sbn304);
      const double _mla306 = _ml305 * (alb[k]);
      a_Rdif[k] += (_mla306);
      const double _mlb307 = _ml305 * (Rdif[k]);
      a_alb[k] += (_mlb307);
    }
  }
  if (a_src[0] != 0.0) {
    const double _a274 = a_src[0];
    a_src[0] = 0.0;
    a_ssrc += (_a274);
  }
  if (a_alb[0] != 0.0) {
    const double _a273 = a_alb[0];
    a_alb[0] = 0.0;
    a_adif += (_a273);
  }
  if ((mu0 <= ((double)(0)))) {
    for (int k = (L) - 1; k >= (0); --k) {
      if (a_sdn[k] != 0.0) {
        const double _a271 = a_sdn[k];
        a_sdn[k] = 0.0;
      }
      if (a_sup[k] != 0.0) {
        const double _a272 = a_sup[k];
        a_sup[k] = 0.0;
      }
    }
  }
  if (a_ssrc != 0.0) {
    const double _a266 = a_ssrc;
    a_ssrc = 0.0;
    const double _tn267 = (_a266);
    if ((mu0 > ((double)(0)))) {
      const double _ml268 = (_tn267);
      const double _mla269 = _ml268 * (adir);
      a_dir[0] += (_mla269);
      const double _mlb270 = _ml268 * (dir[0]);
      a_adir += (_mlb270);
    } else {
    }
  }
  for (int j = (L); j >= (1); --j) {
    const int li = (L - j);
    const double inc = dir[(li + 1)];
    const double ts = ((double)(tau[li]));
    const double w0 = ((double)(ssa[li]));
    const double gs = ((double)(g[li]));
    const double gamma1 = ((((double)(8)) - (w0 * (((double)(5)) + (((double)(3)) * gs)))) * ((double)(.25)));
    const double gamma2 = ((((double)(3)) * (w0 * (((double)(1)) - gs))) * ((double)(.25)));
    const double k = ::sqrt(((((gamma1 - gamma2) * (gamma1 + gamma2))) > (min_k) ? (((gamma1 - gamma2) * (gamma1 + gamma2))) : (min_k)));
    const double e1 = ::exp(((-(ts)) * k));
    const double e2 = (e1 * e1);
    const double RT = (((double)(1)) / ((k * (((double)(1)) + e2)) + (gamma1 * (((double)(1)) - e2))));
    const double mu = ((min_mu0) > (mu0) ? (min_mu0) : (mu0));
    const double k_mu = (k * mu);
    const double d1 = (((double)(1)) - (k_mu * k_mu));
    const double RT__v1 = ((w0 * RT) / (((::fabs((((double)(1)) - (k_mu * k_mu))) >= ((double)(2.220446049250313e-16)))) ? (d1) : (((double)(2.220446049250313e-16)))));
    const double gamma3 = ((((double)(2)) - ((((double)(3)) * mu) * gs)) * ((double)(.25)));
    const double gamma4 = (((double)(1)) - gamma3);
    const double alpha1 = ((gamma1 * gamma4) + (gamma2 * gamma3));
    const double alpha2 = ((gamma1 * gamma3) + (gamma2 * gamma4));
    const double kg3 = (k * gamma3);
    const double kg4 = (k * gamma4);
    const double Tn = ::exp(((-(ts)) / mu));
    const double Rdir = (RT__v1 * ((((((double)(1)) - k_mu) * (alpha2 + kg3)) - (((((double)(1)) + k_mu) * (alpha2 - kg3)) * e2)) - (((((double)(2.0)) * (kg3 - (alpha2 * k_mu))) * e1) * Tn)));
    const double Tdir = ((-(RT__v1)) * (((((((double)(1)) + k_mu) * (alpha1 + kg4)) * Tn) - ((((((double)(1)) - k_mu) * (alpha1 - kg4)) * e2) * Tn)) - ((((double)(2.0)) * (kg4 + (alpha1 * k_mu))) * e1)));
    const double Rdir__v1 = ((((double)(0.0))) > (((Rdir) < ((((double)(1.0)) - Tn)) ? (Rdir) : ((((double)(1.0)) - Tn)))) ? (((double)(0.0))) : (((Rdir) < ((((double)(1.0)) - Tn)) ? (Rdir) : ((((double)(1.0)) - Tn)))));
    const double Tdir__v1 = ((((double)(0.0))) > (((Tdir) < (((((double)(1.0)) - Tn) - Rdir__v1)) ? (Tdir) : (((((double)(1.0)) - Tn) - Rdir__v1)))) ? (((double)(0.0))) : (((Tdir) < (((((double)(1.0)) - Tn) - Rdir__v1)) ? (Tdir) : (((((double)(1.0)) - Tn) - Rdir__v1)))));
    double a_inc = 0.0;
    double a_ts = 0.0;
    double a_w0 = 0.0;
    double a_gs = 0.0;
    double a_gamma1 = 0.0;
    double a_gamma2 = 0.0;
    double a_k = 0.0;
    double a_e1 = 0.0;
    double a_e2 = 0.0;
    double a_RT = 0.0;
    double a_mu = 0.0;
    double a_k_mu = 0.0;
    double a_d1 = 0.0;
    double a_RT__v1 = 0.0;
    double a_gamma3 = 0.0;
    double a_gamma4 = 0.0;
    double a_alpha1 = 0.0;
    double a_alpha2 = 0.0;
    double a_kg3 = 0.0;
    double a_kg4 = 0.0;
    double a_Tn = 0.0;
    double a_Rdir = 0.0;
    double a_Tdir = 0.0;
    double a_Rdir__v1 = 0.0;
    double a_Tdir__v1 = 0.0;
    if (a_dir[li] != 0.0) {
      const double _a4 = a_dir[li];
      a_dir[li] = 0.0;
      const double _ml5 = (_a4);
      const double _mla6 = _ml5 * (inc);
      a_Tn += (_mla6);
      const double _mlb7 = _ml5 * (Tn);
      a_inc += (_mlb7);
    }
    if (a_sdn[li] != 0.0) {
      const double _a8 = a_sdn[li];
      a_sdn[li] = 0.0;
      const double _ml9 = (_a8);
      const double _mla10 = _ml9 * (inc);
      a_Tdir__v1 += (_mla10);
      const double _mlb11 = _ml9 * (Tdir__v1);
      a_inc += (_mlb11);
    }
    if (a_sup[li] != 0.0) {
      const double _a12 = a_sup[li];
      a_sup[li] = 0.0;
      const double _ml13 = (_a12);
      const double _mla14 = _ml13 * (inc);
      a_Rdir__v1 += (_mla14);
      const double _mlb15 = _ml13 * (Rdir__v1);
      a_inc += (_mlb15);
    }
    if (a_Tdir__v1 != 0.0) {
      const double _a16 = a_Tdir__v1;
      const double _mx17 = (_a16);
      const double _mxa18 = (((double)(0.0)));
      const double _mxb19 = (((Tdir) < (((((double)(1.0)) - Tn) - Rdir__v1)) ? (Tdir) : (((((double)(1.0)) - Tn) - Rdir__v1))));
      if (_mxa18 > _mxb19) {
      } else {
        const double _mn20 = (_mx17);
        const double _mna21 = (Tdir);
        const double _mnb22 = (((((double)(1.0)) - Tn) - Rdir__v1));
        if (_mna21 < _mnb22) {
          a_Tdir += (_mn20);
        } else {
          const double _sb23 = (_mn20);
          const double _sb24 = (_sb23);
          const double _sbn25 = -_sb24;
          a_Tn += (_sbn25);
          const double _sbn26 = -_sb23;
          a_Rdir__v1 += (_sbn26);
        }
      }
    }
    if (a_Rdir__v1 != 0.0) {
      const double _a27 = a_Rdir__v1;
      const double _mx28 = (_a27);
      const double _mxa29 = (((double)(0.0)));
      const double _mxb30 = (((Rdir) < ((((double)(1.0)) - Tn)) ? (Rdir) : ((((double)(1.0)) - Tn))));
      if (_mxa29 > _mxb30) {
      } else {
        const double _mn31 = (_mx28);
        const double _mna32 = (Rdir);
        const double _mnb33 = ((((double)(1.0)) - Tn));
        if (_mna32 < _mnb33) {
          a_Rdir += (_mn31);
        } else {
          const double _sb34 = (_mn31);
          const double _sbn35 = -_sb34;
          a_Tn += (_sbn35);
        }
      }
    }
    if (gsb::near(k_mu)) {
      gsb::J jr, jt;
      gsb::beam(ts, w0, gs, mu, jr, jt);
      a_ts += jr.d[0] * a_Rdir + jt.d[0] * a_Tdir;
      a_w0 += jr.d[1] * a_Rdir + jt.d[1] * a_Tdir;
      a_gs += jr.d[2] * a_Rdir + jt.d[2] * a_Tdir;
      a_mu += jr.d[3] * a_Rdir + jt.d[3] * a_Tdir;
      a_Rdir = 0.0;
      a_Tdir = 0.0;
    }
    if (a_Tdir != 0.0) {
      const double _a36 = a_Tdir;
      const double _ml37 = (_a36);
      const double _mla38 = _ml37 * ((((((((double)(1)) + k_mu) * (alpha1 + kg4)) * Tn) - ((((((double)(1)) - k_mu) * (alpha1 - kg4)) * e2) * Tn)) - ((((double)(2.0)) * (kg4 + (alpha1 * k_mu))) * e1)));
      const double _u39 = -(_mla38);
      a_RT__v1 += (_u39);
      const double _mlb40 = _ml37 * ((-(RT__v1)));
      const double _sb41 = (_mlb40);
      const double _sb42 = (_sb41);
      const double _ml43 = (_sb42);
      const double _mla44 = _ml43 * (Tn);
      const double _ml45 = (_mla44);
      const double _mla46 = _ml45 * ((alpha1 + kg4));
      const double _ad47 = (_mla46);
      a_k_mu += (_ad47);
      const double _mlb48 = _ml45 * ((((double)(1)) + k_mu));
      const double _ad49 = (_mlb48);
      a_alpha1 += (_ad49);
      a_kg4 += (_ad49);
      const double _mlb50 = _ml43 * (((((double)(1)) + k_mu) * (alpha1 + kg4)));
      a_Tn += (_mlb50);
      const double _sbn51 = -_sb42;
      const double _ml52 = (_sbn51);
      const double _mla53 = _ml52 * (Tn);
      const double _ml54 = (_mla53);
      const double _mla55 = _ml54 * (e2);
      const double _ml56 = (_mla55);
      const double _mla57 = _ml56 * ((alpha1 - kg4));
      const double _sb58 = (_mla57);
      const double _sbn59 = -_sb58;
      a_k_mu += (_sbn59);
      const double _mlb60 = _ml56 * ((((double)(1)) - k_mu));
      const double _sb61 = (_mlb60);
      a_alpha1 += (_sb61);
      const double _sbn62 = -_sb61;
      a_kg4 += (_sbn62);
      const double _mlb63 = _ml54 * (((((double)(1)) - k_mu) * (alpha1 - kg4)));
      a_e2 += (_mlb63);
      const double _mlb64 = _ml52 * ((((((double)(1)) - k_mu) * (alpha1 - kg4)) * e2));
      a_Tn += (_mlb64);
      const double _sbn65 = -_sb41;
      const double _ml66 = (_sbn65);
      const double _mla67 = _ml66 * (e1);
      const double _ml68 = (_mla67);
      const double _mlb69 = _ml68 * (((double)(2.0)));
      const double _ad70 = (_mlb69);
      a_kg4 += (_ad70);
      const double _ml71 = (_ad70);
      const double _mla72 = _ml71 * (k_mu);
      a_alpha1 += (_mla72);
      const double _mlb73 = _ml71 * (alpha1);
      a_k_mu += (_mlb73);
      const double _mlb74 = _ml66 * ((((double)(2.0)) * (kg4 + (alpha1 * k_mu))));
      a_e1 += (_mlb74);
    }
    if (a_Rdir != 0.0) {
      const double _a75 = a_Rdir;
      const double _ml76 = (_a75);
      const double _mla77 = _ml76 * (((((((double)(1)) - k_mu) * (alpha2 + kg3)) - (((((double)(1)) + k_mu) * (alpha2 - kg3)) * e2)) - (((((double)(2.0)) * (kg3 - (alpha2 * k_mu))) * e1) * Tn)));
      a_RT__v1 += (_mla77);
      const double _mlb78 = _ml76 * (RT__v1);
      const double _sb79 = (_mlb78);
      const double _sb80 = (_sb79);
      const double _ml81 = (_sb80);
      const double _mla82 = _ml81 * ((alpha2 + kg3));
      const double _sb83 = (_mla82);
      const double _sbn84 = -_sb83;
      a_k_mu += (_sbn84);
      const double _mlb85 = _ml81 * ((((double)(1)) - k_mu));
      const double _ad86 = (_mlb85);
      a_alpha2 += (_ad86);
      a_kg3 += (_ad86);
      const double _sbn87 = -_sb80;
      const double _ml88 = (_sbn87);
      const double _mla89 = _ml88 * (e2);
      const double _ml90 = (_mla89);
      const double _mla91 = _ml90 * ((alpha2 - kg3));
      const double _ad92 = (_mla91);
      a_k_mu += (_ad92);
      const double _mlb93 = _ml90 * ((((double)(1)) + k_mu));
      const double _sb94 = (_mlb93);
      a_alpha2 += (_sb94);
      const double _sbn95 = -_sb94;
      a_kg3 += (_sbn95);
      const double _mlb96 = _ml88 * (((((double)(1)) + k_mu) * (alpha2 - kg3)));
      a_e2 += (_mlb96);
      const double _sbn97 = -_sb79;
      const double _ml98 = (_sbn97);
      const double _mla99 = _ml98 * (Tn);
      const double _ml100 = (_mla99);
      const double _mla101 = _ml100 * (e1);
      const double _ml102 = (_mla101);
      const double _mlb103 = _ml102 * (((double)(2.0)));
      const double _sb104 = (_mlb103);
      a_kg3 += (_sb104);
      const double _sbn105 = -_sb104;
      const double _ml106 = (_sbn105);
      const double _mla107 = _ml106 * (k_mu);
      a_alpha2 += (_mla107);
      const double _mlb108 = _ml106 * (alpha2);
      a_k_mu += (_mlb108);
      const double _mlb109 = _ml100 * ((((double)(2.0)) * (kg3 - (alpha2 * k_mu))));
      a_e1 += (_mlb109);
      const double _mlb110 = _ml98 * (((((double)(2.0)) * (kg3 - (alpha2 * k_mu))) * e1));
      a_Tn += (_mlb110);
    }
    if (a_Tn != 0.0) {
      const double _a111 = a_Tn;
      const double _ex112 = (_a111);
      const double _exv113 = ::exp(((-(ts)) / mu));
      const double _exa114 = _ex112 * _exv113;
      const double _dv115 = (_exa114);
      const double _dvb116 = (mu);
      const double _inv117 = 1.0 / _dvb116;
      const double _dva118 = _dv115 * _inv117;
      const double _u119 = -(_dva118);
      a_ts += (_u119);
      const double _dvba120 = -_dv115 * ((-(ts))) * _inv117 * _inv117;
      a_mu += (_dvba120);
    }
    if (a_kg4 != 0.0) {
      const double _a121 = a_kg4;
      const double _ml122 = (_a121);
      const double _mla123 = _ml122 * (gamma4);
      a_k += (_mla123);
      const double _mlb124 = _ml122 * (k);
      a_gamma4 += (_mlb124);
    }
    if (a_kg3 != 0.0) {
      const double _a125 = a_kg3;
      const double _ml126 = (_a125);
      const double _mla127 = _ml126 * (gamma3);
      a_k += (_mla127);
      const double _mlb128 = _ml126 * (k);
      a_gamma3 += (_mlb128);
    }
    if (a_alpha2 != 0.0) {
      const double _a129 = a_alpha2;
      const double _ad130 = (_a129);
      const double _ml131 = (_ad130);
      const double _mla132 = _ml131 * (gamma3);
      a_gamma1 += (_mla132);
      const double _mlb133 = _ml131 * (gamma1);
      a_gamma3 += (_mlb133);
      const double _ml134 = (_ad130);
      const double _mla135 = _ml134 * (gamma4);
      a_gamma2 += (_mla135);
      const double _mlb136 = _ml134 * (gamma2);
      a_gamma4 += (_mlb136);
    }
    if (a_alpha1 != 0.0) {
      const double _a137 = a_alpha1;
      const double _ad138 = (_a137);
      const double _ml139 = (_ad138);
      const double _mla140 = _ml139 * (gamma4);
      a_gamma1 += (_mla140);
      const double _mlb141 = _ml139 * (gamma1);
      a_gamma4 += (_mlb141);
      const double _ml142 = (_ad138);
      const double _mla143 = _ml142 * (gamma3);
      a_gamma2 += (_mla143);
      const double _mlb144 = _ml142 * (gamma2);
      a_gamma3 += (_mlb144);
    }
    if (a_gamma4 != 0.0) {
      const double _a145 = a_gamma4;
      const double _sb146 = (_a145);
      const double _sbn147 = -_sb146;
      a_gamma3 += (_sbn147);
    }
    if (a_gamma3 != 0.0) {
      const double _a148 = a_gamma3;
      const double _ml149 = (_a148);
      const double _mla150 = _ml149 * (((double)(.25)));
      const double _sb151 = (_mla150);
      const double _sbn152 = -_sb151;
      const double _ml153 = (_sbn152);
      const double _mla154 = _ml153 * (gs);
      const double _ml155 = (_mla154);
      const double _mlb156 = _ml155 * (((double)(3)));
      a_mu += (_mlb156);
      const double _mlb157 = _ml153 * ((((double)(3)) * mu));
      a_gs += (_mlb157);
    }
    if (a_RT__v1 != 0.0) {
      const double _a158 = a_RT__v1;
      const double _dv159 = (_a158);
      const double _dvb160 = ((((::fabs((((double)(1)) - (k_mu * k_mu))) >= ((double)(2.220446049250313e-16)))) ? (d1) : (((double)(2.220446049250313e-16)))));
      const double _inv161 = 1.0 / _dvb160;
      const double _dva162 = _dv159 * _inv161;
      const double _ml163 = (_dva162);
      const double _mla164 = _ml163 * (RT);
      a_w0 += (_mla164);
      const double _mlb165 = _ml163 * (w0);
      a_RT += (_mlb165);
      const double _dvba166 = -_dv159 * ((w0 * RT)) * _inv161 * _inv161;
      const double _tn167 = (_dvba166);
      if ((::fabs((((double)(1)) - (k_mu * k_mu))) >= ((double)(2.220446049250313e-16)))) {
        a_d1 += (_tn167);
      } else {
      }
    }
    if (a_d1 != 0.0) {
      const double _a168 = a_d1;
      const double _sb169 = (_a168);
      const double _sbn170 = -_sb169;
      const double _ml171 = (_sbn170);
      const double _mla172 = _ml171 * (k_mu);
      a_k_mu += (_mla172);
      const double _mlb173 = _ml171 * (k_mu);
      a_k_mu += (_mlb173);
    }
    if (a_k_mu != 0.0) {
      const double _a174 = a_k_mu;
      const double _ml175 = (_a174);
      const double _mla176 = _ml175 * (mu);
      a_k += (_mla176);
      const double _mlb177 = _ml175 * (k);
      a_mu += (_mlb177);
    }
    if (a_mu != 0.0) {
      const double _a178 = a_mu;
      const double _mx179 = (_a178);
      const double _mxa180 = (min_mu0);
      const double _mxb181 = (mu0);
      if (_mxa180 > _mxb181) {
      } else {
        a_mu0 += (_mx179);
      }
    }
    if (a_Tdif[li] != 0.0) {
      const double _a182 = a_Tdif[li];
      a_Tdif[li] = 0.0;
      const double _ml183 = (_a182);
      const double _mla184 = _ml183 * (e1);
      const double _ml185 = (_mla184);
      const double _mla186 = _ml185 * (k);
      const double _ml187 = (_mla186);
      const double _mla188 = _ml187 * (((double)(2)));
      a_RT += (_mla188);
      const double _mlb189 = _ml185 * ((RT * ((double)(2))));
      a_k += (_mlb189);
      const double _mlb190 = _ml183 * (((RT * ((double)(2))) * k));
      a_e1 += (_mlb190);
    }
    if (a_Rdif[li] != 0.0) {
      const double _a191 = a_Rdif[li];
      a_Rdif[li] = 0.0;
      const double _ml192 = (_a191);
      const double _mla193 = _ml192 * ((((double)(1)) - e2));
      const double _ml194 = (_mla193);
      const double _mla195 = _ml194 * (gamma2);
      a_RT += (_mla195);
      const double _mlb196 = _ml194 * (RT);
      a_gamma2 += (_mlb196);
      const double _mlb197 = _ml192 * ((RT * gamma2));
      const double _sb198 = (_mlb197);
      const double _sbn199 = -_sb198;
      a_e2 += (_sbn199);
    }
    if (a_RT != 0.0) {
      const double _a200 = a_RT;
      const double _dv201 = (_a200);
      const double _dvb202 = (((k * (((double)(1)) + e2)) + (gamma1 * (((double)(1)) - e2))));
      const double _inv203 = 1.0 / _dvb202;
      const double _dvba204 = -_dv201 * (((double)(1))) * _inv203 * _inv203;
      const double _ad205 = (_dvba204);
      const double _ml206 = (_ad205);
      const double _mla207 = _ml206 * ((((double)(1)) + e2));
      a_k += (_mla207);
      const double _mlb208 = _ml206 * (k);
      const double _ad209 = (_mlb208);
      a_e2 += (_ad209);
      const double _ml210 = (_ad205);
      const double _mla211 = _ml210 * ((((double)(1)) - e2));
      a_gamma1 += (_mla211);
      const double _mlb212 = _ml210 * (gamma1);
      const double _sb213 = (_mlb212);
      const double _sbn214 = -_sb213;
      a_e2 += (_sbn214);
    }
    if (a_e2 != 0.0) {
      const double _a215 = a_e2;
      const double _ml216 = (_a215);
      const double _mla217 = _ml216 * (e1);
      a_e1 += (_mla217);
      const double _mlb218 = _ml216 * (e1);
      a_e1 += (_mlb218);
    }
    if (a_e1 != 0.0) {
      const double _a219 = a_e1;
      const double _ex220 = (_a219);
      const double _exv221 = ::exp(((-(ts)) * k));
      const double _exa222 = _ex220 * _exv221;
      const double _ml223 = (_exa222);
      const double _mla224 = _ml223 * (k);
      const double _u225 = -(_mla224);
      a_ts += (_u225);
      const double _mlb226 = _ml223 * ((-(ts)));
      a_k += (_mlb226);
    }
    if (a_k != 0.0) {
      const double _a227 = a_k;
      const double _sq228 = (_a227);
      const double _sqx229 = (((((gamma1 - gamma2) * (gamma1 + gamma2))) > (min_k) ? (((gamma1 - gamma2) * (gamma1 + gamma2))) : (min_k)));
      const double _sqs230 = ::sqrt(_sqx229);
      if (_sqs230 > 0.0) {
        const double _sqa231 = _sq228 * (0.5 / _sqs230);
        const double _mx232 = (_sqa231);
        const double _mxa233 = (((gamma1 - gamma2) * (gamma1 + gamma2)));
        const double _mxb234 = (min_k);
        if (_mxa233 > _mxb234) {
          const double _ml235 = (_mx232);
          const double _mla236 = _ml235 * ((gamma1 + gamma2));
          const double _sb237 = (_mla236);
          a_gamma1 += (_sb237);
          const double _sbn238 = -_sb237;
          a_gamma2 += (_sbn238);
          const double _mlb239 = _ml235 * ((gamma1 - gamma2));
          const double _ad240 = (_mlb239);
          a_gamma1 += (_ad240);
          a_gamma2 += (_ad240);
        } else {
        }
      }
    }
    if (a_gamma2 != 0.0) {
      const double _a241 = a_gamma2;
      const double _ml242 = (_a241);
      const double _mla243 = _ml242 * (((double)(.25)));
      const double _ml244 = (_mla243);
      const double _mlb245 = _ml244 * (((double)(3)));
      const double _ml246 = (_mlb245);
      const double _mla247 = _ml246 * ((((double)(1)) - gs));
      a_w0 += (_mla247);
      const double _mlb248 = _ml246 * (w0);
      const double _sb249 = (_mlb248);
      const double _sbn250 = -_sb249;
      a_gs += (_sbn250);
    }
    if (a_gamma1 != 0.0) {
      const double _a251 = a_gamma1;
      const double _ml252 = (_a251);
      const double _mla253 = _ml252 * (((double)(.25)));
      const double _sb254 = (_mla253);
      const double _sbn255 = -_sb254;
      const double _ml256 = (_sbn255);
      const double _mla257 = _ml256 * ((((double)(5)) + (((double)(3)) * gs)));
      a_w0 += (_mla257);
      const double _mlb258 = _ml256 * (w0);
      const double _ad259 = (_mlb258);
      const double _ml260 = (_ad259);
      const double _mlb261 = _ml260 * (((double)(3)));
      a_gs += (_mlb261);
    }
    if (a_gs != 0.0) {
      const double _a262 = a_gs;
      a_g[li] += (_a262);
    }
    if (a_w0 != 0.0) {
      const double _a263 = a_w0;
      a_ssa[li] += (_a263);
    }
    if (a_ts != 0.0) {
      const double _a264 = a_ts;
      a_tau[li] += (_a264);
    }
    if (a_inc != 0.0) {
      const double _a265 = a_inc;
      a_dir[(li + 1)] += (_a265);
    }
  }
  if (a_dn[L] != 0.0) {
    const double _a3 = a_dn[L];
    a_dn[L] = 0.0;
  }
  if (a_dir[L] != 0.0) {
    const double _a0 = a_dir[L];
    a_dir[L] = 0.0;
    const double _ml1 = (_a0);
    const double _mlb2 = _ml1 * (toa);
    a_mu0 += (_mlb2);
  }
}

// --- Compiled forward & reverse of gfs_rad_sw albedo band split (from gfs_rrtmgp.cu) ---
__device__ __forceinline__ void gad_gen_sw_alb_fwd(
    double wn1, double nd, double nf, double vd, double vf,
    double& adir, double& adif) {
  if ((wn1 < ((double)(12850)))) {
    adir = nd;
    adif = nf;
  } else {
    if ((wn1 == ((double)(12850)))) {
      adir = (((double)(0.5)) * (nd + vd));
      adif = (((double)(0.5)) * (nf + vf));
    } else {
      adir = vd;
      adif = vf;
    }
  }
}

__device__ __forceinline__ void gad_gen_sw_alb_rev(
    double wn1, double a_adir, double a_adif,
    double& a_nd, double& a_nf, double& a_vd, double& a_vf) {
  if ((wn1 < ((double)(12850)))) {
    if (a_adif != 0.0) {
      const double _a0 = a_adif;
      a_adif = 0.0;
      a_nf += (_a0);
    }
    if (a_adir != 0.0) {
      const double _a1 = a_adir;
      a_adir = 0.0;
      a_nd += (_a1);
    }
  } else {
    if ((wn1 == ((double)(12850)))) {
      if (a_adif != 0.0) {
        const double _a2 = a_adif;
        a_adif = 0.0;
        const double _ml3 = (_a2);
        const double _mlb4 = _ml3 * (((double)(0.5)));
        const double _ad5 = (_mlb4);
        a_nf += (_ad5);
        a_vf += (_ad5);
      }
      if (a_adir != 0.0) {
        const double _a6 = a_adir;
        a_adir = 0.0;
        const double _ml7 = (_a6);
        const double _mlb8 = _ml7 * (((double)(0.5)));
        const double _ad9 = (_mlb8);
        a_nd += (_ad9);
        a_vd += (_ad9);
      }
    } else {
      if (a_adif != 0.0) {
        const double _a10 = a_adif;
        a_adif = 0.0;
        a_vf += (_a10);
      }
      if (a_adir != 0.0) {
        const double _a11 = a_adir;
        a_adir = 0.0;
        a_vd += (_a11);
      }
    }
  }
}

// --- Compiled reverse of gfs_rad_reduce (from gfs_rrtmgp.cu) ---
// Forward gfs_rad_reduce computes:
//   bs(b) = sum_{g=s(b)..e(b)} gflux[lv, g, i]
//   out[lv, col0 + i] = sum_{b=0..nbnd-1} bs(b)
//   if (bands_out && lv == band_level) bands_out[b, col0 + i] = bs(b)
// Exact transpose scatter into g-point (lv, g) belonging to band `band`:
__device__ __forceinline__ double gad_gen_reduce_rev_seed(
    int lv, int band, int band_level, double a_out,
    const double* a_bands_out, int nc, int i) {
  double s = a_out;
  if (a_bands_out && lv == band_level) {
    s += a_bands_out[(size_t)band * nc + i];
  }
  return s;
}

// --- Deterministic fixed-order warp band reduction (ZERO floating-point atomicAdd) ---
// One warp owns column `i` exclusively and sweeps g-points in ascending chunk order.
// Within each 32-lane warp chunk, lane 0 accumulates lanes l = 0..31 in strict ascending
// g-point order and flushes each contiguous band run once to `adj_band[b * stride_b + off]`.
__device__ __forceinline__ void gad_gen_warp_band_add(
    int lane, bool active, int band, double val,
    double* adj_band, size_t stride_b, size_t off) {
  if (!adj_band) return;
  const int my_b = active ? band : -1;
  const double my_v = active ? val : 0.0;
  int cur_b = -1;
  double acc = 0.0;
  for (int l = 0; l < 32; ++l) {
    const int b_l = __shfl_sync(0xffffffffu, my_b, l);
    const double v_l = __shfl_sync(0xffffffffu, my_v, l);
    if (lane == 0 && b_l >= 0) {
      if (b_l != cur_b) {
        if (cur_b >= 0 && acc != 0.0) {
          adj_band[(size_t)cur_b * stride_b + off] += acc;
        }
        cur_b = b_l;
        acc = v_l;
      } else {
        acc += v_l;
      }
    }
  }
  if (lane == 0 && cur_b >= 0 && acc != 0.0) {
    adj_band[(size_t)cur_b * stride_b + off] += acc;
  }
}
