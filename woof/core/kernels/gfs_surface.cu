// Apache-2.0. GFS v17 surface group on the column route (suite gfs_v17, experimental).
// Ported from ufs-community/ccpp-physics 8b1a00854f8355ce8860c5081c7e1e3bd5370834 (Apache-2.0,
// Copyright 2017 NOAA, UCAR/NCAR, CU/CIRES):
//   physics/Interstitials/UFS_SCM_NEPTUNE/GFS_surface_generic_pre.F90, GFS_surface_generic_post.F90,
//   GFS_surface_composites_pre.F90, GFS_surface_composites_inter.F90, GFS_surface_composites_post.F90,
//   GFS_surface_loop_control_part1.F90, GFS_surface_loop_control_part2.F90,
//   physics/SFC_Layer/UFS/sfc_diff.f, sfc_diag.f, sfc_diag_post.F90,
//   physics/SFC_Models/Ocean/UFS/sfc_ocean.F, physics/SFC_Models/SeaIce/CICE/sfc_sice.f.
// Every operation is written in the Fortran's order with correctly rounded primitives, so the
// binary64 instantiation reproduces the UFS 64-bit build (gfortran -O2 -fdefault-real-8
// -fdefault-double-8, as ufsatm ccpp/CMakeLists.txt compiles every scheme; Intel -real-size 64):
// literals without a kind are binary64 there, and here.  The binary32 one is the fast path.
//
// One structure-of-arrays buffer S[field*n + column] holds every surface field.  The field list
// below is the single source of truth: gpuwm/core/gfs_surface.py parses it.
#pragma once

#define GFS_SFC_FIELDS(X) \
 X(ps) X(t1) X(q1) X(z1) X(u1) X(v1) X(prsl1) X(prslki) X(prsik1) X(prslk1) X(garea) \
 X(wind) X(cnvwind) X(vfrac) X(phil1) \
 X(adjsfcdlw) X(adjsfcdsw) X(adjsfcnsw) X(adjsfcusw) X(semis_wat) X(semis_lnd) X(semis_ice) \
 X(gabsbdlw_wat) X(gabsbdlw_lnd) X(gabsbdlw_ice) X(srflag) X(tprcp) X(tgrs1) \
 X(landfrac) X(lakefrac) X(oceanfrac) X(vegtype) X(shdmax) X(z0pert) X(ztpert) X(z0rl_wav) \
 X(usfco) X(vsfco) \
 X(sigmaf) X(frland) X(dry) X(wet) X(icy) X(flag_iter) X(flag_guess) X(flag_lakefreeze) \
 X(islmsk) X(islmsk_cice) X(flag_cice) X(slmsk) X(zvfun) X(work3) X(zlvl) \
 X(tsfc) X(tsfco) X(tsfcl) X(tisfc) X(tsfc_wat) X(tsurf_wat) X(tsurf_lnd) X(tsurf_ice) \
 X(zorl) X(zorlo) X(zorll) X(zorli) X(uustar) X(uustar_wat) X(uustar_lnd) X(uustar_ice) \
 X(hice) X(cice) X(tiice1) X(tiice2) X(weasd) X(weasd_lnd) X(weasd_ice) \
 X(snowd) X(snowd_lnd) X(snowd_ice) X(tprcp_wat) X(tprcp_lnd) X(tprcp_ice) X(snowmt) \
 X(cm_wat) X(cm_lnd) X(cm_ice) X(ch_wat) X(ch_lnd) X(ch_ice) X(rb_wat) X(rb_lnd) X(rb_ice) \
 X(stress_wat) X(stress_lnd) X(stress_ice) X(fm_wat) X(fm_lnd) X(fm_ice) X(fh_wat) X(fh_lnd) X(fh_ice) \
 X(fm10_wat) X(fm10_lnd) X(fm10_ice) X(fh2_wat) X(fh2_lnd) X(fh2_ice) \
 X(ztmax_wat) X(ztmax_lnd) X(ztmax_ice) \
 X(cmm_wat) X(cmm_lnd) X(cmm_ice) X(chh_wat) X(chh_lnd) X(chh_ice) X(gflx_wat) X(gflx_lnd) X(gflx_ice) \
 X(ep1d_wat) X(ep1d_lnd) X(ep1d_ice) X(evap_wat) X(evap_lnd) X(evap_ice) X(hflx_wat) X(hflx_lnd) X(hflx_ice) \
 X(qss_wat) X(qss_lnd) X(qss_ice) \
 X(cd) X(cdq) X(rb) X(stress) X(ffmm) X(ffhh) X(fm10) X(fh2) X(cmm) X(chh) X(gflx) X(ep1d) \
 X(evap) X(hflx) X(qss) X(hflxq) X(hffac) \
 X(f10m) X(u10m) X(v10m) X(t2m) X(q2m) X(dpt2m) X(t2mmp) X(q2mp) \
 X(tmpmin) X(tmpmax) X(spfhmin) X(spfhmax) X(wind10mmax) X(u10mmax) X(v10mmax) \
 X(epi) X(gfluxi) X(ep) X(gflux) X(vegtype_save)

enum GfsSfcField {
#define GFS_SFC_ENUM(name) GF_##name,
 GFS_SFC_FIELDS(GFS_SFC_ENUM)
#undef GFS_SFC_ENUM
 GFS_SFC_NFIELDS
};

#define V(name) S[(long long)GF_##name * n + i]
#define B(name) (S[(long long)GF_##name * n + i] != (T)0)
#define SETB(name, val) (S[(long long)GF_##name * n + i] = (val) ? (T)1 : (T)0)

// ccpp physcons (physics/hooks/physcons.F90) beyond gfs_physcons.cuh
constexpr double gs_t0c = 2.7315e+2, gs_tice = 2.7120e+2, gs_sbc = 5.670400e-8;
constexpr double gs_rocp = gfs_physcons::con_rd / gfs_physcons::con_cp;
constexpr double gs_huge = 9.9692099683868690E36;   // Model%huge, the netCDF float fill value

// funcphys fpvs: the 7501-point table (satmedmf_fpvs_table) and its linear interpolation,
// always evaluated in binary64 (the table is binary64 in GFS).
template <class T> __device__ __forceinline__ T gs_fpvs(T t, const double* table) {
  return (T)sm_fpvs((double)t, table);
}
template <class T> __device__ __forceinline__ T gs_sign1(T x) { return x < (T)0 ? (T)-1 : (T)1; }
template <class T> __device__ __forceinline__ T F(double v) { return (T)v; }  // Fortran default real: real(8) under UFS's -fdefault-real-8 / -real-size 64

// ---------------------------------------------------------------------------------------------
// sfc_diff: stability (sfc_diff.f:469-640)
template <class T>
__device__ void gs_stability(T z1, T zvfun, T gdx, T tv1, T thv1, T wind, T z0max, T ztmax, T tvs,
                             T grav, bool thsfc_loc, T& rb, T& fm, T& fh, T& fm10, T& fh2, T& cm,
                             T& ch, T& stress, T& ustar) {
  const T alpha = (T)5.0, a0 = (T)-3.975, a1 = (T)12.32, alpha4 = sm_mul((T)4.0, alpha);
  const T b1 = (T)-7.755, b2 = (T)6.041, xkrefsqr = (T)0.3, xkmin = (T)0.05, xkgdx = (T)3000.0;
  const T a0p = (T)-7.941, a1p = (T)24.75, b1p = (T)-8.705, b2p = (T)7.899;
  const T zolmin = (T)-10.0, zero = (T)0, one = (T)1, ca = (T)0.4;
  T aa, aa0, bb, bb0, dtv, adtv, hl1, hl12, pm, ph, pm10, ph2, z1i, fms, fhs, hl0, hl0inf, hlinf,
      hl110, hlt, hltinf, olinf, tem1, tem2, zolmax, xkzo;
  z1i = sm_div(one, z1);
  if (gdx >= xkgdx) xkzo = one; else xkzo = sm_div(gdx, xkgdx);
  tem1 = sm_sub(tv1, tvs);
  if (tem1 > zero) {
    tem2 = sm_mul(xkzo, zvfun);
    xkzo = sm_min(sm_max(tem2, xkmin), xkzo);
  }
  zolmax = sm_div(xkrefsqr, sm_sqrt(xkzo));
  dtv = sm_sub(thv1, tvs);
  adtv = sm_max(sm_abs(dtv), (T)0.001);
  dtv = sm_mul(gs_sign1(dtv), adtv);
  if (thsfc_loc) {
    rb = sm_max((T)-5000.0, sm_div(sm_mul(sm_mul(sm_add(grav, grav), dtv), z1),
                                   sm_mul(sm_mul(sm_add(thv1, tvs), wind), wind)));
  } else {
    rb = sm_max((T)-5000.0, sm_div(sm_mul(sm_mul(grav, dtv), z1), sm_mul(sm_mul(tv1, wind), wind)));
  }
  tem1 = sm_div(one, z0max);
  tem2 = sm_div(one, ztmax);
  fm = sm_log(sm_mul(sm_add(z0max, z1), tem1));
  fh = sm_log(sm_mul(sm_add(ztmax, z1), tem2));
  fm10 = sm_log(sm_mul(sm_add(z0max, (T)10.0), tem1));
  fh2 = sm_log(sm_mul(sm_add(ztmax, (T)2.0), tem2));
  hlinf = sm_div(sm_mul(sm_mul(rb, fm), fm), fh);
  hlinf = sm_min(sm_max(hlinf, zolmin), zolmax);
  if (dtv >= zero) {
    hl1 = hlinf;
    if (hlinf > (T)0.25) {
      tem1 = sm_mul(hlinf, z1i);
      hl0inf = sm_mul(z0max, tem1);
      hltinf = sm_mul(ztmax, tem1);
      aa = sm_sqrt(sm_add(one, sm_mul(alpha4, hlinf)));
      aa0 = sm_sqrt(sm_add(one, sm_mul(alpha4, hl0inf)));
      bb = aa;
      bb0 = sm_sqrt(sm_add(one, sm_mul(alpha4, hltinf)));
      pm = sm_add(sm_sub(aa0, aa), sm_log(sm_div(sm_add(aa, one), sm_add(aa0, one))));
      ph = sm_add(sm_sub(bb0, bb), sm_log(sm_div(sm_add(bb, one), sm_add(bb0, one))));
      fms = sm_sub(fm, pm);
      fhs = sm_sub(fh, ph);
      hl1 = sm_div(sm_mul(sm_mul(fms, fms), rb), fhs);
      hl1 = sm_min(hl1, zolmax);
    }
    tem1 = sm_mul(hl1, z1i);
    hl0 = sm_mul(z0max, tem1);
    hlt = sm_mul(ztmax, tem1);
    aa = sm_sqrt(sm_add(one, sm_mul(alpha4, hl1)));
    aa0 = sm_sqrt(sm_add(one, sm_mul(alpha4, hl0)));
    bb = aa;
    bb0 = sm_sqrt(sm_add(one, sm_mul(alpha4, hlt)));
    pm = sm_add(sm_sub(aa0, aa), sm_log(sm_div(sm_add(one, aa), sm_add(one, aa0))));
    ph = sm_add(sm_sub(bb0, bb), sm_log(sm_div(sm_add(one, bb), sm_add(one, bb0))));
    hl110 = sm_mul(sm_mul(hl1, (T)10.0), z1i);
    aa = sm_sqrt(sm_add(one, sm_mul(alpha4, hl110)));
    pm10 = sm_add(sm_sub(aa0, aa), sm_log(sm_div(sm_add(one, aa), sm_add(one, aa0))));
    hl12 = sm_mul(sm_add(hl1, hl1), z1i);
    bb = sm_sqrt(sm_add(one, sm_mul(alpha4, hl12)));
    ph2 = sm_add(sm_sub(bb0, bb), sm_log(sm_div(sm_add(one, bb), sm_add(one, bb0))));
  } else {
    olinf = sm_div(z1, hlinf);
    tem1 = sm_mul((T)50.0, z0max);
    if (sm_abs(olinf) <= tem1) {
      hlinf = sm_div(-z1, tem1);
      hlinf = sm_max(hlinf, zolmin);
    }
    if (hlinf >= (T)-0.5) {
      hl1 = hlinf;
      pm = sm_div(sm_mul(sm_add(a0, sm_mul(a1, hl1)), hl1),
                  sm_add(one, sm_mul(sm_add(b1, sm_mul(b2, hl1)), hl1)));
      ph = sm_div(sm_mul(sm_add(a0p, sm_mul(a1p, hl1)), hl1),
                  sm_add(one, sm_mul(sm_add(b1p, sm_mul(b2p, hl1)), hl1)));
      hl110 = sm_mul(sm_mul(hl1, (T)10.0), z1i);
      pm10 = sm_div(sm_mul(sm_add(a0, sm_mul(a1, hl110)), hl110),
                    sm_add(one, sm_mul(sm_add(b1, sm_mul(b2, hl110)), hl110)));
      hl12 = sm_mul(sm_add(hl1, hl1), z1i);
      ph2 = sm_div(sm_mul(sm_add(a0p, sm_mul(a1p, hl12)), hl12),
                   sm_add(one, sm_mul(sm_add(b1p, sm_mul(b2p, hl12)), hl12)));
    } else {
      hl1 = -hlinf;
      tem1 = sm_div(one, sm_sqrt(hl1));
      pm = sm_sub(sm_add(sm_log(hl1), sm_mul((T)2.0, sm_sqrt(tem1))), (T).8776);
      ph = sm_add(sm_add(sm_log(hl1), sm_mul((T)0.5, tem1)), (T)1.386);
      hl110 = sm_mul(sm_mul(hl1, (T)10.0), z1i);
      pm10 = sm_sub(sm_add(sm_log(hl110), sm_div((T)2.0, sm_sqrt(sm_sqrt(hl110)))), (T)0.8776);
      hl12 = sm_mul(sm_add(hl1, hl1), z1i);
      ph2 = sm_add(sm_add(sm_log(hl12), sm_div((T)0.5, sm_sqrt(hl12))), (T)1.386);
    }
  }
  fm = sm_sub(fm, pm);
  fh = sm_sub(fh, ph);
  fm10 = sm_sub(fm10, pm10);
  fh2 = sm_sub(fh2, ph2);
  cm = sm_div(sm_mul(ca, ca), sm_mul(fm, fm));
  ch = sm_div(sm_mul(ca, ca), sm_mul(fm, fh));
  tem1 = sm_div((T)0.00001, z1);
  cm = sm_max(cm, tem1);
  ch = sm_max(ch, tem1);
  stress = sm_mul(sm_mul(cm, wind), wind);
  ustar = sm_sqrt(stress);
}

// Wang/Liu fitted ocean roughness (sfc_diff.f:646-870); Fortran default-real coefficients.
template <class T> __device__ T gs_poly5(T u, double c0, double c1, double c2, double c3, double c4, double c5) {
  return sm_add(F<T>(c0), sm_mul(u, sm_add(F<T>(c1), sm_mul(u, sm_add(F<T>(c2), sm_mul(u, sm_add(F<T>(c3),
         sm_mul(u, sm_add(F<T>(c4), sm_mul(u, F<T>(c5)))))))))));
}
template <class T> __device__ T gs_poly6(T u, double c0, double c1, double c2, double c3, double c4, double c5, double c6) {
  return sm_add(F<T>(c0), sm_mul(u, sm_add(F<T>(c1), sm_mul(u, sm_add(F<T>(c2), sm_mul(u, sm_add(F<T>(c3),
         sm_mul(u, sm_add(F<T>(c4), sm_mul(u, sm_add(F<T>(c5), sm_mul(u, F<T>(c6)))))))))))));
}
template <class T> __device__ T gs_znot_m(T uref, int v7) {
  const double p13 = -1.296521881682694e-02, p12 = 2.855780863283819e-01, p11 = -1.597898515251717e+00,
              p10 = -8.396975715683501e+00;
  if (uref >= (T)0 && uref <= F<T>(6.5))
    return sm_exp(sm_add(F<T>(p10), sm_mul(uref, sm_add(F<T>(p11), sm_mul(uref, sm_add(F<T>(p12), sm_mul(uref, F<T>(p13))))))));
  if (uref > F<T>(6.5) && uref <= F<T>(15.7))
    return gs_poly5<T>(uref, 2.147264020369413e-05, 1.739759082358234e-07, -1.240239171056262e-06,
                       1.962282433562894e-07, 3.281964357650687e-09, 3.790846746036765e-10);
  if (uref > F<T>(15.7) && uref <= F<T>(53.0)) {
    if (v7) return sm_exp(gs_poly5<T>(uref, -1.707846930193362e+01, 1.346757797103756e+00, -6.797293095862357e-02,
                                      1.931392924987349e-03, -3.019495980684978e-05, 1.897534489606422e-07));
    return sm_exp(gs_poly5<T>(uref, -1.663993561652530e+01, 1.255457892775006e+00, -6.139315534216305e-02,
                              1.735308193700643e-03, -2.793849676757154e-05, 1.840430200185075e-07));
  }
  if (uref > F<T>(53.0)) return v7 ? F<T>(3.371427455376717e-04) : F<T>(4.579369142033410e-04);
  return (T)0;  // the Fortran prints and leaves znotm undefined; never reached for uref >= 0
}
template <class T> __device__ T gs_znot_t(T uref, int v7) {
  if (uref >= (T)0 && uref < F<T>(5.9)) return F<T>(1.100000000000000e-04);
  if (!v7) {
    if (uref >= F<T>(5.9) && uref <= F<T>(15.4))
      return gs_poly5<T>(uref, 8.634221567969181e-04, -2.628501274963990e-04, 3.333848806567684e-05,
                         -2.155602086883837e-06, 7.020346616456421e-08, -9.144581627678278e-10);
    if (uref > F<T>(15.4) && uref <= F<T>(21.6))
      return gs_poly5<T>(uref, 1.428968311457630e-04, -2.552246987137160e-05, 1.871407733439947e-06,
                         -6.837922749505057e-08, 1.232380050058077e-09, -8.654513012535990e-12);
    if (uref > F<T>(21.6) && uref <= F<T>(42.2))
      return gs_poly5<T>(uref, 3.436721779020359e-05, -2.448983648874671e-06, -3.814457439412957e-08,
                         8.788972147364181e-09, -2.945761895342535e-10, 3.207515102100162e-12);
    if (uref > F<T>(42.2) && uref <= F<T>(53.3))
      return gs_poly5<T>(uref, -7.746288511324971e-03, 5.988240863928883e-04, -1.367469811838390e-05,
                         -1.227668406985956e-08, 3.939867958963747e-09, -3.530687797132211e-11);
    if (uref > F<T>(53.3) && uref <= F<T>(80.0))
      return gs_poly6<T>(uref, -1.036679430885215e-02, 9.503919224192534e-04, -3.581694433758150e-05,
                         7.169872601310186e-07, -8.049200462388188e-09, 4.801984186231693e-11,
                         -1.187982453329086e-13);
    if (uref > F<T>(80.0)) return F<T>(4.751256171799112e-05);
  } else {
    if (uref >= F<T>(5.9) && uref <= F<T>(15.4))
      return gs_poly5<T>(uref, 8.644979973037803e-04, -2.633566691328004e-04, 3.342963077911962e-05,
                         -2.163419217747114e-06, 7.052217518653943e-08, -9.193764479895316e-10);
    if (uref > F<T>(15.4) && uref <= F<T>(21.6))
      return gs_poly5<T>(uref, 1.484341646128200e-04, -2.680293455916390e-05, 1.982901461144764e-06,
                         -7.299148051141852e-08, 1.325396583616614e-09, -9.402722450219142e-12);
    if (uref > F<T>(21.6) && uref <= F<T>(42.6))
      return gs_poly5<T>(uref, -7.558911792344770e-05, 1.659454106237737e-05, -1.337841892062716e-06,
                         5.251986927351103e-08, -1.019028029546602e-09, 7.921446674311864e-12);
    if (uref > F<T>(42.6) && uref <= F<T>(53.0))
      return gs_poly5<T>(uref, 3.924356617245624e-02, -4.588070983722060e-03, 2.143803523428029e-04,
                         -5.000813324746342e-06, 5.817362913967911e-08, -2.694370426850801e-10);
    if (uref > F<T>(53.0) && uref <= F<T>(80.0))
      return gs_poly6<T>(uref, -1.450062148367566e-02, 1.329762020689302e-03, -5.012618091180904e-05,
                         1.003683177025925e-06, -1.127030176632823e-08, 6.724854483077447e-11,
                         -1.663918773476178e-13);
    if (uref > F<T>(80.0)) return F<T>(6.840803042788488e-05);
  }
  return (T)0;
}

struct GsDiffParams { int ivegsrc, sfc_z0_type, redrag, use_oceanuv, thsfc_loc; };

// sfc_diff_run (sfc_diff.f:59-465), one column.  Returns a nonzero error for an unknown z0 type.
template <class T>
__device__ int gs_sfc_diff_col(T* S, long long n, long long i, GsDiffParams p) {
  const T one = (T)1, zero = (T)0, half = (T)0.5, qmin = (T)1.0e-8;
  const T charnock = (T).018, z0s_max = (T).317e-2, zmin = (T)1.0e-6, vis = (T)1.4e-5;
  const T visi = sm_div(one, vis);
  const T log01 = sm_log((T)0.01), log05 = sm_log((T)0.05), log07 = sm_log((T)0.07);
  const T z0lo = F<T>(0.1), z0up = F<T>(1.0), ca = (T)0.4;
  const T grav = (T)gfs_physcons::con_g, rvrdm1 = (T)gfs_physcons::con_fvirt;
  if (!(B(flag_iter) || B(flag_lakefreeze))) return 0;
  V(ztmax_lnd) = (T)1.; V(ztmax_ice) = (T)1.; V(ztmax_wat) = (T)1.;
  T virtfac = sm_add(one, sm_mul(rvrdm1, sm_max(V(q1), qmin)));
  T tv1 = sm_mul(V(t1), virtfac), thv1;
  if (p.thsfc_loc) thv1 = sm_mul(sm_mul(V(t1), V(prslki)), virtfac);
  else thv1 = sm_mul(sm_div(V(t1), V(prslk1)), virtfac);
  V(zvfun) = zero;
  T gdx = sm_sqrt(V(garea));
  T tvs, z0, z0max, tem1, tem2, czilc;
  T rb, fm, fh, fm10, fh2, cm, ch, stress, ustar;
  if (B(dry)) {
    if (p.thsfc_loc) tvs = sm_mul(sm_mul(half, sm_add(V(tsurf_lnd), V(tsfcl))), virtfac);
    else tvs = sm_mul(sm_div(sm_mul(half, sm_add(V(tsurf_lnd), V(tsfcl))), V(prsik1)), virtfac);
    z0max = sm_max(zmin, sm_min(sm_mul((T)0.01, V(zorll)), V(z1)));
    tem1 = sm_sub(one, V(shdmax));
    tem2 = sm_mul(tem1, tem1);
    tem1 = sm_sub(one, tem2);
    int vt = (int)V(vegtype);
    if (p.ivegsrc == 1) {
      if (vt == 10) z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, log07)));
      else if (vt == 6) z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, log05)));
      else if (vt == 7) z0max = (T)0.01;
      else if (vt == 16) z0max = (T)0.01;
      else z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, sm_log(z0max))));
    } else if (p.ivegsrc == 2) {
      if (vt == 7) z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, log07)));
      else if (vt == 8) z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, log05)));
      else if (vt == 9) z0max = (T)0.01;
      else if (vt == 11) z0max = (T)0.01;
      else z0max = sm_exp(sm_add(sm_mul(tem2, log01), sm_mul(tem1, sm_log(z0max))));
    }
    if (V(z0pert) != zero) z0max = sm_mul(z0max, sm_pow((T)10.0, V(z0pert)));
    z0max = sm_max(z0max, zmin);
    czilc = sm_pow((T)10.0, sm_mul((T)-4.0, z0max));
    czilc = sm_max(sm_min(czilc, (T)0.8), (T)0.08);
    tem1 = sm_sub((T)1.0, V(sigmaf));
    czilc = sm_mul(sm_mul(czilc, tem1), tem1);
    V(ztmax_lnd) = sm_mul(z0max, sm_exp(-sm_mul(sm_mul(sm_mul(czilc, ca), (T)258.2), sm_sqrt(sm_mul(V(uustar_lnd), z0max)))));
    if (V(ztpert) != zero) V(ztmax_lnd) = sm_mul(V(ztmax_lnd), sm_pow((T)10.0, V(ztpert)));
    V(ztmax_lnd) = sm_max(V(ztmax_lnd), zmin);
    tem1 = sm_div(sm_sub(z0max, z0lo), sm_sub(z0up, z0lo));
    tem1 = sm_min(sm_max(tem1, zero), (T)1.0);
    tem2 = sm_max(V(sigmaf), (T)0.1);
    V(zvfun) = sm_sqrt(sm_mul(tem1, tem2));
    gs_stability<T>(V(z1), V(zvfun), gdx, tv1, thv1, V(wind), z0max, V(ztmax_lnd), tvs, grav, p.thsfc_loc,
                    rb, fm, fh, fm10, fh2, cm, ch, stress, ustar);
    V(rb_lnd) = rb; V(fm_lnd) = fm; V(fh_lnd) = fh; V(fm10_lnd) = fm10; V(fh2_lnd) = fh2;
    V(cm_lnd) = cm; V(ch_lnd) = ch; V(stress_lnd) = stress; V(uustar_lnd) = ustar;
  }
  if (B(icy)) {
    V(zvfun) = zero;
    if (p.thsfc_loc) tvs = sm_mul(sm_mul(half, sm_add(V(tsurf_ice), V(tisfc))), virtfac);
    else tvs = sm_mul(sm_div(sm_mul(half, sm_add(V(tsurf_ice), V(tisfc))), V(prsik1)), virtfac);
    z0max = sm_max(zmin, sm_min(sm_mul((T)0.01, V(zorli)), V(z1)));
    z0max = sm_max(z0max, zmin);
    czilc = sm_pow((T)10.0, sm_mul((T)-4.0, z0max));
    czilc = sm_max(sm_min(czilc, (T)0.8), (T)0.08);
    tem1 = sm_sub((T)1.0, V(sigmaf));
    czilc = sm_mul(sm_mul(czilc, tem1), tem1);
    V(ztmax_ice) = sm_mul(z0max, sm_exp(-sm_mul(sm_mul(sm_mul(czilc, ca), (T)258.2), sm_sqrt(sm_mul(V(uustar_ice), z0max)))));
    V(ztmax_ice) = sm_max(V(ztmax_ice), F<T>(1.0e-6));
    gs_stability<T>(V(z1), V(zvfun), gdx, tv1, thv1, V(wind), z0max, V(ztmax_ice), tvs, grav, p.thsfc_loc,
                    rb, fm, fh, fm10, fh2, cm, ch, stress, ustar);
    V(rb_ice) = rb; V(fm_ice) = fm; V(fh_ice) = fh; V(fm10_ice) = fm10; V(fh2_ice) = fh2;
    V(cm_ice) = cm; V(ch_ice) = ch; V(stress_ice) = stress; V(uustar_ice) = ustar;
  }
  if (B(wet)) {
    V(zvfun) = zero;
    if (p.thsfc_loc) tvs = sm_mul(sm_mul(half, sm_add(V(tsurf_wat), V(tsfc_wat))), virtfac);
    else tvs = sm_mul(sm_div(sm_mul(half, sm_add(V(tsurf_wat), V(tsfc_wat))), V(prsik1)), virtfac);
    T wind10m, windrel;
    if (p.use_oceanuv) {
      T du = sm_sub(V(u10m), V(usfco)), dv = sm_sub(V(v10m), V(vsfco));
      wind10m = sm_sqrt(sm_add(sm_mul(du, du), sm_mul(dv, dv)));
      du = sm_sub(V(u1), V(usfco)); dv = sm_sub(V(v1), V(vsfco));
      windrel = sm_sqrt(sm_add(sm_mul(du, du), sm_mul(dv, dv)));
    } else {
      wind10m = sm_sqrt(sm_add(sm_mul(V(u10m), V(u10m)), sm_mul(V(v10m), V(v10m))));
      windrel = V(wind);
    }
    z0 = sm_mul((T)0.01, V(zorlo));
    z0max = sm_max(zmin, sm_min(z0, V(z1)));
    T restar = sm_max(sm_mul(sm_mul(V(uustar_wat), z0max), visi), (T)0.000001);
    T rat = sm_min((T)7.0, sm_sub(sm_mul((T)2.67, sm_sqrt(sm_sqrt(restar))), (T)2.57));
    V(ztmax_wat) = sm_max(sm_mul(z0max, sm_exp(-rat)), zmin);
    if (p.sfc_z0_type == 6) V(ztmax_wat) = gs_znot_t<T>(wind10m, 0);
    else if (p.sfc_z0_type == 7) V(ztmax_wat) = gs_znot_t<T>(wind10m, 1);
    else if (p.sfc_z0_type > 0) return 1;
    gs_stability<T>(V(z1), V(zvfun), gdx, tv1, thv1, windrel, z0max, V(ztmax_wat), tvs, grav, p.thsfc_loc,
                    rb, fm, fh, fm10, fh2, cm, ch, stress, ustar);
    V(rb_wat) = rb; V(fm_wat) = fm; V(fh_wat) = fh; V(fm10_wat) = fm10; V(fh2_wat) = fh2;
    V(cm_wat) = cm; V(ch_wat) = ch; V(stress_wat) = stress; V(uustar_wat) = ustar;
    if ((p.sfc_z0_type == -1) && (V(lakefrac) == (T)0 && V(cice) == (T)0) &&
        (V(z0rl_wav) > (T)1.0e-7 && V(z0rl_wav) < (T)0.1)) {
      tem1 = sm_div(sm_mul(F<T>(0.11), vis), V(uustar_wat));
      z0 = sm_add(tem1, sm_mul((T)0.01, V(z0rl_wav)));
      if (p.redrag) V(zorlo) = sm_mul((T)100.0, sm_max(sm_min(z0, z0s_max), (T)1.0e-7));
      else V(zorlo) = sm_mul((T)100.0, sm_max(sm_min(z0, (T)0.1), (T)1.e-7));
    } else if ((p.sfc_z0_type == 0) ||
               ((p.sfc_z0_type == -1) && (V(z0rl_wav) <= (T)1.0e-7 || V(z0rl_wav) >= (T)0.1))) {
      tem1 = sm_div(sm_mul(F<T>(0.11), vis), V(uustar_wat));
      z0 = sm_add(tem1, sm_mul(sm_mul(sm_div(charnock, grav), V(uustar_wat)), V(uustar_wat)));
      if (p.redrag) V(zorlo) = sm_mul((T)100.0, sm_max(sm_min(z0, z0s_max), (T)1.0e-7));
      else V(zorlo) = sm_mul((T)100.0, sm_max(sm_min(z0, (T)0.1), (T)1.e-7));
    } else if (p.sfc_z0_type == 6) {
      z0 = gs_znot_m<T>(wind10m, 0);
      V(zorlo) = sm_mul((T)100.0, z0);
    } else if (p.sfc_z0_type == 7) {
      z0 = gs_znot_m<T>(wind10m, 1);
      V(zorlo) = sm_mul((T)100.0, z0);
    } else {
      V(zorlo) = (T)1.0e-4;
    }
  }
  return 0;
}

// ---------------------------------------------------------------------------------------------
// GFS_surface_generic_pre_run, the surface lines (GFS_surface_generic_pre.F90:155-180, 191-228).
// Soil and slope type swaps belong to the land model's statics; vegtype is swapped here and
// restored by generic_post through vegtype_save (the caller keeps the saved copy).
struct GsGenericParams { int ivegsrc, isot; };
template <class T>
__device__ void gs_generic_pre_col(T* S, long long n, long long i, GsGenericParams p) {
  const T zero = (T)0, one = (T)1;
  V(vegtype_save) = V(vegtype);
  // GFS_suite_interstitial_1: islmsk = nint(slmsk), read here before composites_pre rewrites it
  { T sl = V(slmsk); V(islmsk) = (T)(int)(sl < (T)0 ? sl - (T)0.5 : sl + (T)0.5); }
  if ((int)V(islmsk) == 2) {
    if (p.ivegsrc == 0 || p.ivegsrc == 4) V(vegtype) = (T)24;
    else if (p.ivegsrc == 1) V(vegtype) = (T)15;
    else if (p.ivegsrc == 2) V(vegtype) = (T)13;
    else if (p.ivegsrc == 3 || p.ivegsrc == 5) V(vegtype) = (T)15;
  } else {
    if (V(vegtype) < (T)1) V(vegtype) = (T)17;
  }
  V(sigmaf) = sm_max(V(vfrac), (T)0.01);
  V(islmsk_cice) = V(islmsk);
  V(work3) = sm_div(V(prsik1), V(prslk1));
  V(prslki) = V(work3);   // the schemes' prslki is this work3 (same standard name)
  V(zlvl) = sm_mul(V(phil1), sm_div(F<T>(1.0), (T)gfs_physcons::con_g));
  V(wind) = sm_max(sm_add(sm_sqrt(sm_add(sm_mul(V(u1), V(u1)), sm_mul(V(v1), V(v1)))),
                          sm_max(zero, sm_min(V(cnvwind), (T)30.0))), one);
  V(cnvwind) = zero;
}

// ---------------------------------------------------------------------------------------------
// GFS_surface_composites_pre_run (GFS_surface_composites_pre.F90:23-340) with the interstitial
// reset GFS_interstitial_reset applies to the flags it reads (CCPP_typedefs.F90:1407-1783).
struct GsCompPreParams { int frac_grid, cplflx, cplice, kdt; double min_lakeice, min_seaice; };
template <class T>
__device__ void gs_composites_pre_col(T* S, long long n, long long i, GsCompPreParams p) {
  const T zero = (T)0, one = (T)1, huge = (T)gs_huge, tgice = (T)gs_tice;
  const T min_seaice = (T)p.min_seaice, min_lakeice = (T)p.min_lakeice;
  if (p.frac_grid) {
    V(frland) = V(landfrac);
    if (V(frland) > zero) SETB(dry, true);
    if (V(frland) < one) {
      if (V(oceanfrac) > zero) {
        if (V(cice) >= min_seaice) {
          SETB(icy, true);
          if (p.cplflx) { V(islmsk_cice) = (T)4; SETB(flag_cice, true); }
          else { V(islmsk_cice) = (T)2; SETB(flag_cice, false); }
          V(islmsk) = (T)2;
        } else {
          V(cice) = zero; V(hice) = zero; SETB(flag_cice, false);
          V(islmsk_cice) = zero; V(islmsk) = zero; SETB(icy, false);
        }
        if (V(cice) < one) {
          SETB(wet, true);
          if (!p.cplflx && B(icy)) V(tsfco) = sm_max(V(tisfc), tgice);
        }
      } else {
        if (V(cice) >= min_lakeice) { SETB(icy, true); V(islmsk) = (T)2; }
        else { V(cice) = zero; V(hice) = zero; V(islmsk) = zero; SETB(icy, false); }
        V(islmsk_cice) = V(islmsk);
        SETB(flag_cice, false);
        if (V(cice) < one) {
          SETB(wet, true);
          if (B(icy)) V(tsfco) = sm_max(V(tisfc), tgice);
        }
      }
    } else {
      V(cice) = zero; V(hice) = zero; V(islmsk_cice) = one; V(islmsk) = one;
      SETB(wet, false); SETB(icy, false); SETB(flag_cice, false);
    }
  } else {
    if ((int)V(islmsk) == 1) {
      SETB(dry, true); V(frland) = one; V(cice) = zero; V(hice) = zero; SETB(icy, false);
    } else {
      V(frland) = zero;
      if (V(oceanfrac) > zero) {
        if (V(cice) >= min_seaice) {
          SETB(icy, true);
          if (p.cplice && p.cplflx) { V(islmsk_cice) = (T)4; SETB(flag_cice, true); }
          else { V(islmsk_cice) = (T)2; SETB(flag_cice, false); }
          V(islmsk) = (T)2;
        } else {
          V(cice) = zero; V(hice) = zero; SETB(flag_cice, false);
          V(islmsk) = zero; V(islmsk_cice) = zero; SETB(icy, false);
        }
        if (V(cice) < one) {
          SETB(wet, true);
          if (p.cplice) { if (!p.cplflx && B(icy)) V(tsfco) = sm_max(V(tisfc), tgice); }
          else { if (B(icy)) V(tsfco) = sm_max(V(tisfc), tgice); }
        } else {
          SETB(wet, false);
        }
        if (B(wet) && V(tsfco) < (T)0) V(tsfco) = V(tgrs1);
      } else {
        if (V(cice) >= min_lakeice) { SETB(icy, true); V(islmsk) = (T)2; }
        else { V(cice) = zero; V(hice) = zero; V(islmsk) = zero; SETB(icy, false); }
        V(islmsk_cice) = V(islmsk);
        SETB(flag_cice, false);
        if (V(cice) < one) {
          SETB(wet, true);
          if (B(icy)) V(tsfco) = sm_max(V(tisfc), tgice);
        }
      }
    }
  }
  V(tprcp_wat) = V(tprcp); V(tprcp_lnd) = V(tprcp); V(tprcp_ice) = V(tprcp);
  if (B(wet)) {
    V(uustar_wat) = V(uustar);
    V(tsfc_wat) = V(tsfco);
    V(tsurf_wat) = V(tsfco);
    V(zorlo) = sm_max(F<T>(1.0e-5), sm_min(one, V(zorlo)));
  } else {
    V(zorlo) = huge;
  }
  if (B(dry)) {
    V(uustar_lnd) = V(uustar);
    V(weasd_lnd) = V(weasd);   // lsm /= lsm_ruc
    V(tsurf_lnd) = V(tsfcl);
  } else {
    V(zorll) = huge;
    V(tsfcl) = huge;
  }
  if (B(icy) || B(wet)) V(uustar_ice) = V(uustar);
  if (B(icy)) {
    V(weasd_ice) = V(weasd);   // lsm /= lsm_ruc, no CLM lake
    V(tsurf_ice) = V(tisfc);
    V(ep1d_ice) = zero;
    V(gflx_ice) = zero;
    V(zorli) = sm_max(F<T>(1.0e-5), sm_min(one, V(zorli)));
  } else {
    V(zorli) = huge;
  }
  // nint(slmsk) /= 1
  { T s = V(slmsk); int ns = (int)(s < (T)0 ? s - (T)0.5 : s + (T)0.5); if (ns != 1) V(slmsk) = V(islmsk); }
  if (p.frac_grid) {
    if (B(dry)) {
      if (B(icy)) {
        if (p.kdt == 1 || (!p.cplflx || V(lakefrac) > zero)) {
          T tem = sm_div(one, sm_mul(V(cice), sm_sub(one, V(frland))));
          V(snowd_ice) = sm_max(zero, sm_mul(sm_sub(V(snowd), sm_mul(V(snowd_lnd), V(frland))), tem));
          V(weasd_ice) = sm_max(zero, sm_mul(sm_sub(V(weasd), sm_mul(V(weasd_lnd), V(frland))), tem));
        }
      }
    } else if (B(icy)) {
      if (p.kdt == 1 || (!p.cplflx || V(lakefrac) > zero)) {
        T tem = sm_div(one, V(cice));
        V(snowd_lnd) = zero; V(snowd_ice) = sm_mul(V(snowd), tem);
        V(weasd_lnd) = zero; V(weasd_ice) = sm_mul(V(weasd), tem);
      }
    }
  } else {
    if (B(icy)) {
      if (p.kdt == 1 || (!p.cplflx || V(lakefrac) > zero)) {
        V(snowd_lnd) = zero; V(weasd_lnd) = zero;
        T tem = sm_div(one, V(cice));
        V(snowd_ice) = sm_mul(V(snowd), tem); V(weasd_ice) = sm_mul(V(weasd), tem);
      }
    }
  }
}

// GFS_surface_composites_inter_run (GFS_surface_composites_inter.F90:63-68)
template <class T>
__device__ void gs_composites_inter_col(T* S, long long n, long long i) {
  if (B(dry)) V(gabsbdlw_lnd) = sm_mul(V(semis_lnd), V(adjsfcdlw));
  if (B(icy)) V(gabsbdlw_ice) = sm_mul(V(semis_ice), V(adjsfcdlw));
  if (B(wet)) V(gabsbdlw_wat) = sm_mul(V(semis_wat), V(adjsfcdlw));
  V(adjsfcusw) = sm_sub(V(adjsfcdsw), V(adjsfcnsw));
}

// GFS_surface_loop_control_part1/part2
template <class T>
__device__ void gs_loop_part1_col(T* S, long long n, long long i, int iter) {
  if (iter == 1 && V(wind) < (T)2.0) SETB(flag_guess, true);
}
template <class T>
__device__ void gs_loop_part2_col(T* S, long long n, long long i, int iter, int lsm_is_noahmp, int nstf_name1) {
  SETB(flag_iter, false);
  SETB(flag_guess, false);
  if (iter == 1 && V(wind) < (T)2.0) {
    if ((B(dry) && !lsm_is_noahmp) || (B(wet) && nstf_name1 > 0)) SETB(flag_iter, true);
  }
}

// ---------------------------------------------------------------------------------------------
// sfc_ocean_run (sfc_ocean.F:23-274), use_med_flux false, no lake model.
struct GsOceanParams { int lseaspray, use_oceanuv; };
template <class T>
__device__ void gs_sfc_ocean_col(T* S, long long n, long long i, GsOceanParams p, const double* table) {
  const T one = (T)1, zero = (T)0, qmin = (T)1.0e-8;
  const T hvap = (T)gfs_physcons::con_hvap, cp = (T)gfs_physcons::con_cp, rd = (T)gfs_physcons::con_rd;
  const T eps = (T)gfs_physcons::con_eps, epsm1 = (T)gfs_physcons::con_epsm1, rvrdm1 = (T)gfs_physcons::con_fvirt;
  const T cpinv = sm_div(one, cp), hvapi = sm_div(one, hvap), elocp = sm_div(hvap, cp);
  const T alps = F<T>(0.75), bets = F<T>(0.75), gams = F<T>(0.15), ws10cr = F<T>(30.);
  const T conlf = F<T>(7.2e-9), consf = F<T>(6.4e-8);
  if (!(B(wet) && B(flag_iter))) return;
  T q0 = sm_max(V(q1), qmin);
  T rho = sm_div(V(prsl1), sm_mul(sm_mul(rd, V(t1)), sm_add(one, sm_mul(rvrdm1, q0))));
  T qss = gs_fpvs<T>(V(tsfc_wat), table);
  qss = sm_div(sm_mul(eps, qss), sm_add(V(ps), sm_mul(epsm1, qss)));
  T rch, tem;
  if (p.use_oceanuv) {
    T du = sm_sub(V(u1), V(usfco)), dv = sm_sub(V(v1), V(vsfco));
    T windrel = sm_sqrt(sm_add(sm_mul(du, du), sm_mul(dv, dv)));
    rch = sm_mul(sm_mul(sm_mul(rho, cp), V(ch_wat)), windrel);
    tem = sm_mul(V(ch_wat), windrel);
    V(cmm_wat) = sm_mul(V(cm_wat), windrel);
  } else {
    rch = sm_mul(sm_mul(sm_mul(rho, cp), V(ch_wat)), V(wind));
    tem = sm_mul(V(ch_wat), V(wind));
    V(cmm_wat) = sm_mul(V(cm_wat), V(wind));
  }
  V(chh_wat) = sm_mul(rho, tem);
  T hflx = sm_mul(rch, sm_sub(V(tsfc_wat), sm_mul(V(t1), V(prslki))));
  T evap = sm_mul(sm_mul(elocp, rch), sm_sub(qss, q0));
  V(qss_wat) = qss;
  V(gflx_wat) = zero;
  if (p.lseaspray) {
    T f10m = sm_div(V(fm10_wat), V(fm_wat));
    T u10m = sm_mul(f10m, V(u1)), v10m = sm_mul(f10m, V(v1));
    T ws10 = sm_sqrt(sm_add(sm_mul(u10m, u10m), sm_mul(v10m, v10m)));
    ws10 = sm_max(ws10, F<T>(1.));
    ws10 = sm_min(ws10, ws10cr);
    tem = sm_mul(sm_mul(F<T>(.015), ws10), ws10);
    T ru10 = sm_sub(F<T>(1.), sm_mul(F<T>(.087), sm_log(sm_div(F<T>(10.), tem))));
    T qss1 = gs_fpvs<T>(V(t1), table);
    qss1 = sm_div(sm_mul(eps, qss1), sm_add(V(prsl1), sm_mul(epsm1, qss1)));
    tem = sm_mul(sm_mul(sm_mul(rd, cp), V(t1)), V(t1));
    tem = sm_add(F<T>(1.), sm_div(sm_mul(sm_mul(sm_mul(eps, hvap), hvap), qss1), tem));
    T bb1 = sm_div(F<T>(1.), tem);
    T evaps = sm_mul(sm_mul(sm_mul(conlf, sm_pow(ws10, F<T>(5.4))), ru10), bb1);
    evaps = sm_mul(sm_mul(sm_mul(evaps, rho), hvap), sm_sub(qss1, q0));
    evap = sm_add(evap, sm_mul(alps, evaps));
    T hflxs = sm_mul(sm_mul(consf, sm_pow(ws10, F<T>(3.4))), ru10);
    hflxs = sm_mul(sm_mul(sm_mul(hflxs, rho), cp), sm_sub(V(tsfc_wat), V(t1)));
    T ptem = sm_sub(alps, gams);
    hflx = sm_sub(sm_add(hflx, sm_mul(bets, hflxs)), sm_mul(ptem, evaps));
  }
  tem = sm_div(F<T>(1.0), rho);
  V(hflx_wat) = sm_mul(sm_mul(hflx, tem), cpinv);
  V(evap_wat) = sm_mul(sm_mul(evap, tem), hvapi);
  V(ep1d_wat) = V(evap_wat);
}

// ---------------------------------------------------------------------------------------------
// sfc_sice_run with ice3lay (sfc_sice.f:37-772), kice = 2, no lake model.
struct GsSiceParams { double delt; int thsfc_loc; };
template <class T>
__device__ void gs_sfc_sice_col(T* S, long long n, long long i, GsSiceParams p, const double* table) {
  const T zero = (T)0, one = (T)1, himax = (T)8.0, himin = (T)0.1, hsmax = (T)2.0, timin = (T)173.0;
  const T albfw = (T)0.06, dsi = sm_div(one, (T)0.33), qmin = (T)1.0e-8;
  const T hvap = (T)gfs_physcons::con_hvap, cp = (T)gfs_physcons::con_cp, rd = (T)gfs_physcons::con_rd;
  const T eps = (T)gfs_physcons::con_eps, epsm1 = (T)gfs_physcons::con_epsm1, rvrdm1 = (T)gfs_physcons::con_fvirt;
  const T tgice = (T)gs_tice, sbc = (T)gs_sbc, t0c = (T)gs_t0c;
  const T delt = (T)p.delt;
  const T cpinv = sm_div(one, cp), hvapi = sm_div(one, hvap), elocp = sm_div(hvap, cp);
  if (!((int)V(islmsk_cice) == 2 && B(flag_iter))) return;   // islmsk is the cice mask (sfc_sice.meta)
  if (V(srflag) > zero) {
    V(ep1d_ice) = sm_mul(V(ep1d_ice), sm_sub(one, V(srflag)));
    V(weasd_ice) = sm_add(V(weasd_ice), sm_mul(sm_mul((T)1000.0, V(tprcp_ice)), V(srflag)));
    V(tprcp_ice) = sm_mul(V(tprcp_ice), sm_sub(one, V(srflag)));
  }
  T stsice1 = V(tiice1), stsice2 = V(tiice2);
  T q0 = sm_max(V(q1), qmin), theta1;
  if (p.thsfc_loc) theta1 = sm_mul(V(t1), V(prslki));
  else theta1 = sm_div(V(t1), V(prslk1));
  T rho = sm_div(V(prsl1), sm_mul(sm_mul(rd, V(t1)), sm_add(one, sm_mul(rvrdm1, q0))));
  T qs1 = gs_fpvs<T>(V(t1), table);
  qs1 = sm_max(sm_div(sm_mul(eps, qs1), sm_add(V(prsl1), sm_mul(epsm1, qs1))), qmin);
  q0 = sm_min(qs1, q0);
  T fice = V(cice);
  T ffw = sm_sub(one, fice);
  T tice = V(tisfc);
  T qssi = gs_fpvs<T>(tice, table);
  qssi = sm_div(sm_mul(eps, qssi), sm_add(V(ps), sm_mul(epsm1, qssi)));
  T qssw = gs_fpvs<T>(tgice, table);
  qssw = sm_div(sm_mul(eps, qssw), sm_add(V(ps), sm_mul(epsm1, qssw)));
  T snowd = sm_mul(V(weasd_ice), (T)0.001);
  V(cmm_ice) = sm_mul(V(cm_ice), V(wind));
  V(chh_ice) = sm_mul(sm_mul(rho, V(ch_ice)), V(wind));
  T rch = sm_mul(V(chh_ice), cp);
  T evapi = sm_mul(sm_mul(elocp, rch), sm_sub(qssi, q0));
  T evapw = sm_mul(sm_mul(elocp, rch), sm_sub(qssw, q0));
  T snetw = sm_mul(V(adjsfcdsw), sm_sub(one, albfw));
  snetw = sm_min(sm_div(sm_mul((T)3.0, V(adjsfcnsw)), sm_add(one, sm_mul((T)2.0, ffw))), snetw);
  T sneti = sm_div(sm_sub(V(adjsfcnsw), sm_mul(ffw, snetw)), fice);
  T t12 = sm_mul(tice, tice), t14 = sm_mul(t12, t12);
  T hfi;
  if (p.thsfc_loc)
    hfi = sm_add(sm_add(sm_add(-V(gabsbdlw_ice), sm_mul(sm_mul(V(semis_ice), sbc), t14)), evapi),
                 sm_mul(rch, sm_sub(tice, theta1)));
  else
    hfi = sm_add(sm_add(sm_add(-V(gabsbdlw_ice), sm_mul(sm_mul(V(semis_ice), sbc), t14)), evapi),
                 sm_mul(rch, sm_sub(sm_div(tice, V(prsik1)), theta1)));
  T hfd = sm_add(sm_mul(sm_mul(sm_mul(sm_mul((T)4.0, V(semis_ice)), sbc), tice), t12),
                 sm_mul(sm_add(one, sm_div(sm_mul(sm_mul(sm_mul(elocp, eps), hvap), qs1), sm_mul(rd, t12))), rch));
  T focn = (T)2.0, snof = zero;
  T hice = sm_max(sm_min(V(hice), himax), himin);
  snowd = sm_min(snowd, hsmax);
  if (snowd > sm_mul((T)2.0, hice)) snowd = sm_add(hice, hice);
  // ice3lay
  {
    const T ds = (T)330.0, dw = (T)1000.0, dsdw = sm_div(ds, dw), dwds = sm_div(dw, ds);
    const T ks = (T)0.31, i0 = (T)0.3, ki = (T)2.03, di = (T)917.0, didw = sm_div(di, dw), dsdi = sm_div(ds, di);
    const T ci = (T)2054.0, li = (T)3.34e5, si = (T)1.0, mu = (T)0.054, tfi = sm_mul(-mu, si), tfw = (T)-1.8;
    const T tfi0 = sm_sub(tfi, (T)0.0001), dici = sm_mul(di, ci), dili = sm_mul(di, li), dsli = sm_mul(ds, li);
    const T ki4 = sm_mul(ki, (T)4.0);
    T dt2 = sm_add(delt, delt), dt4 = sm_add(dt2, dt2), dt6 = sm_add(dt2, dt4), dt2i = sm_div(one, dt2);
    T h1, h2, dh, wrk, wrk1, hdi, hsni, ai, bi, a1, b1, a10, b10, c1, ip, k12, k32, tsf, f1, tmelt, bmelt, snowmt, gflux;
    snowd = sm_mul(snowd, dwds);
    hdi = sm_add(sm_mul(dsdw, snowd), sm_mul(didw, hice));
    if (hice < hdi) {
      snowd = sm_sub(sm_add(snowd, hice), hdi);
      hsni = sm_mul(sm_sub(hdi, hice), dsdi);
      hice = sm_add(hice, hsni);
    }
    snof = sm_mul(snof, dwds);
    tice = sm_sub(tice, t0c);
    stsice1 = sm_min(sm_sub(stsice1, t0c), tfi0);
    stsice2 = sm_min(sm_sub(stsice2, t0c), tfi0);
    ip = sm_mul(i0, sneti);
    if (snowd > zero) { tsf = zero; ip = zero; }
    else { tsf = tfi; ip = sm_mul(i0, sneti); }
    tice = sm_min(tice, tsf);
    bi = hfd;
    ai = sm_sub(sm_add(sm_sub(hfi, sneti), ip), sm_mul(tice, bi));
    k12 = sm_div(sm_mul(ki4, ks), sm_add(sm_mul(ks, hice), sm_mul(ki4, snowd)));
    k32 = sm_div(sm_add(ki, ki), hice);
    wrk = sm_div(one, sm_add(sm_mul(dt6, k32), sm_mul(dici, hice)));
    a10 = sm_add(sm_mul(sm_mul(dici, hice), dt2i),
                 sm_mul(sm_mul(k32, sm_add(sm_mul(dt4, k32), sm_mul(dici, hice))), wrk));
    b10 = sm_sub(sm_sub(sm_mul(sm_mul(sm_mul(-di, hice), sm_add(sm_mul(ci, stsice1), sm_div(sm_mul(li, tfi), stsice1))), dt2i), ip),
                 sm_mul(sm_mul(k32, sm_add(sm_mul(sm_mul(dt4, k32), tfw), sm_mul(sm_mul(dici, hice), stsice2))), wrk));
    wrk1 = sm_div(k12, sm_add(k12, bi));
    a1 = sm_add(a10, sm_mul(bi, wrk1));
    b1 = sm_add(b10, sm_mul(ai, wrk1));
    c1 = sm_mul(sm_mul(sm_mul(dili, tfi), dt2i), hice);
    stsice1 = sm_div(-sm_add(sm_sqrt(sm_sub(sm_mul(b1, b1), sm_mul(sm_mul((T)4.0, a1), c1))), b1), sm_add(a1, a1));
    tice = sm_div(sm_sub(sm_mul(k12, stsice1), ai), sm_add(k12, bi));
    if (tice > tsf) {
      a1 = sm_add(a10, k12);
      b1 = sm_sub(b10, sm_mul(k12, tsf));
      stsice1 = sm_div(-sm_add(sm_sqrt(sm_sub(sm_mul(b1, b1), sm_mul(sm_mul((T)4.0, a1), c1))), b1), sm_add(a1, a1));
      tice = tsf;
      tmelt = sm_mul(sm_sub(sm_mul(k12, sm_sub(stsice1, tsf)), sm_add(ai, sm_mul(bi, tsf))), delt);
    } else {
      tmelt = zero;
      snowd = sm_add(snowd, sm_mul(snof, delt));
    }
    stsice2 = sm_mul(sm_add(sm_mul(sm_mul(dt2, k32), sm_add(sm_add(stsice1, tfw), tfw)),
                            sm_mul(sm_mul(dici, hice), stsice2)), wrk);
    bmelt = sm_mul(sm_add(focn, sm_div(sm_mul(ki4, sm_sub(stsice2, tfw)), hice)), delt);
    h1 = sm_mul((T)0.5, hice);
    h2 = sm_mul((T)0.5, hice);
    if (tmelt <= sm_mul(snowd, dsli)) {
      snowmt = sm_div(tmelt, dsli);
      snowd = sm_sub(snowd, snowmt);
    } else {
      snowmt = snowd;
      h1 = sm_max(zero, sm_sub(h1, sm_div(sm_sub(tmelt, sm_mul(snowd, dsli)),
                                          sm_mul(sm_mul(di, sm_sub(ci, sm_div(li, stsice1))), sm_sub(tfi, stsice1)))));
      snowd = zero;
    }
    if (bmelt < zero) {
      dh = sm_div(-bmelt, sm_add(dili, sm_mul(dici, sm_sub(tfi, tfw))));
      stsice2 = sm_div(sm_add(sm_mul(h2, stsice2), sm_mul(dh, tfw)), sm_add(h2, dh));
      h2 = sm_add(h2, dh);
    } else {
      h2 = sm_sub(h2, sm_div(bmelt, sm_add(dili, sm_mul(dici, sm_sub(tfi, stsice2)))));
    }
    h2 = sm_max(h2, zero);
    hice = sm_add(h1, h2);
    if (hice > zero) {
      if (h1 > sm_mul((T)0.5, hice)) {
        f1 = sm_sub(one, sm_div(sm_add(h2, h2), hice));
        stsice2 = sm_add(sm_mul(f1, sm_add(stsice1, sm_div(sm_mul(li, tfi), sm_mul(ci, stsice1)))),
                         sm_mul(sm_sub(one, f1), stsice2));
        if (stsice2 > tfi) {
          hice = sm_sub(hice, sm_div(sm_mul(sm_mul(h2, ci), sm_sub(stsice2, tfi)), sm_mul(li, delt)));
          stsice2 = tfi;
        }
      } else {
        f1 = sm_div(sm_add(h1, h1), hice);
        stsice1 = sm_add(sm_mul(f1, sm_add(stsice1, sm_div(sm_mul(li, tfi), sm_mul(ci, stsice1)))),
                         sm_mul(sm_sub(one, f1), stsice2));
        stsice1 = sm_mul(sm_sub(stsice1, sm_sqrt(sm_sub(sm_mul(stsice1, stsice1), sm_div(sm_mul(sm_mul((T)4.0, tfi), li), ci)))),
                         (T)0.5);
      }
      k12 = sm_div(sm_mul(ki4, ks), sm_add(sm_mul(ks, hice), sm_mul(ki4, snowd)));
      gflux = sm_mul(k12, sm_sub(stsice1, tice));
    } else {
      snowd = sm_add(snowd, sm_div(sm_add(sm_mul(h1, sm_sub(sm_mul(ci, sm_sub(stsice1, tfi)), sm_mul(li, sm_sub(one, sm_div(tfi, stsice1))))),
                                          sm_mul(h2, sm_sub(sm_mul(ci, sm_sub(stsice2, tfi)), li))), li));
      hice = sm_max(zero, sm_mul(snowd, dsdi));
      snowd = zero;
      stsice1 = tfw;
      stsice2 = tfw;
      gflux = zero;
    }
    gflux = sm_mul(fice, gflux);
    snowmt = sm_mul(snowmt, dsdw);
    snowd = sm_mul(snowd, dsdw);
    tice = sm_add(tice, t0c);
    stsice1 = sm_add(stsice1, t0c);
    stsice2 = sm_add(stsice2, t0c);
    V(snowmt) = snowmt;
    V(gflx_ice) = gflux;
  }
  if (tice < timin) tice = timin;
  if (stsice1 < timin) stsice1 = timin;
  if (stsice2 < timin) stsice2 = timin;
  V(tiice1) = sm_min(stsice1, t0c);
  V(tiice2) = sm_min(stsice2, t0c);
  T hflxi, hflxw;
  if (p.thsfc_loc) {
    hflxi = sm_mul(rch, sm_sub(tice, theta1));
    hflxw = sm_mul(rch, sm_sub(tgice, theta1));
  } else {
    T tem = sm_div(one, V(prsik1));
    hflxi = sm_mul(rch, sm_sub(sm_mul(tice, tem), theta1));
    hflxw = sm_mul(rch, sm_sub(sm_mul(tgice, tem), theta1));
  }
  V(tsfc_wat) = tgice;
  V(qss_ice) = sm_add(V(q1), sm_div(evapi, sm_mul(elocp, rch)));
  V(qss_wat) = sm_add(V(q1), sm_div(evapw, sm_mul(elocp, rch)));
  V(weasd_ice) = sm_mul(snowd, (T)1000.0);
  V(snowd_ice) = sm_mul(V(weasd_ice), dsi);
  T tem = sm_div(one, rho);
  V(hflx_ice) = sm_mul(sm_mul(hflxi, tem), cpinv);
  V(hflx_wat) = sm_mul(sm_mul(hflxw, tem), cpinv);
  V(evap_ice) = sm_mul(sm_mul(evapi, tem), hvapi);
  V(evap_wat) = sm_mul(sm_mul(evapw, tem), hvapi);
  V(hice) = hice;
  V(tisfc) = tice;
}

// ---------------------------------------------------------------------------------------------
// GFS_surface_composites_post_run (GFS_surface_composites_post.F90:25-446), no lake model, no
// CDEPS, no fire coupling.  The non-fractional icy branch's copy of tiice into the soil
// temperature (stc) is an output-size shortcut and is not made here.
struct GsCompPostParams { int frac_grid, thsfc_loc, lheatstrg; double h0facu, h0facs; };
template <class T>
__device__ void gs_composites_post_col(T* S, long long n, long long i, GsCompPostParams p) {
  const T zero = (T)0, one = (T)1, half = (T)0.5, qmin = (T)1.0e-8, huge = (T)gs_huge;
  const T z0lo = F<T>(0.1), z0up = F<T>(1.0);
  const T rd = (T)gfs_physcons::con_rd, rvrdm1 = (T)gfs_physcons::con_fvirt, grav = (T)gfs_physcons::con_g;
  T txl, txi, txo, wfrac, q0, rho, tsurf, virtfac, tv1, thv1, tvs, z0max, ztmax, lnzorll, lnzorli, lnzorlo;
  T tem1, tem2, gdx;
  if (p.frac_grid) {
    txl = V(landfrac);
    wfrac = sm_sub(one, txl);
    txi = sm_mul(V(cice), wfrac);
    txo = sm_max(zero, sm_sub(wfrac, txi));
    V(ep1d) = sm_add(sm_add(sm_mul(txl, V(ep1d_lnd)), sm_mul(txi, V(ep1d_ice))), sm_mul(txo, V(ep1d_wat)));
    V(weasd) = sm_add(sm_mul(txl, V(weasd_lnd)), sm_mul(txi, V(weasd_ice)));
    V(snowd) = sm_add(sm_mul(txl, V(snowd_lnd)), sm_mul(txi, V(snowd_ice)));
    V(sigmaf) = sm_mul(txl, V(sigmaf));
    V(evap) = sm_add(sm_add(sm_mul(txl, V(evap_lnd)), sm_mul(txi, V(evap_ice))), sm_mul(txo, V(evap_wat)));
    V(hflx) = sm_add(sm_add(sm_mul(txl, V(hflx_lnd)), sm_mul(txi, V(hflx_ice))), sm_mul(txo, V(hflx_wat)));
    V(qss) = sm_add(sm_add(sm_mul(txl, V(qss_lnd)), sm_mul(txi, V(qss_ice))), sm_mul(txo, V(qss_wat)));
    V(gflx) = sm_add(sm_add(sm_mul(txl, V(gflx_lnd)), sm_mul(txi, V(gflx_ice))), sm_mul(txo, V(gflx_wat)));
    T den = sm_add(sm_add(sm_mul(txl, V(ch_lnd)), sm_mul(txi, V(ch_ice))), sm_mul(txo, V(ch_wat)));
    V(tsfc) = sm_div(sm_add(sm_add(sm_mul(sm_mul(txl, V(ch_lnd)), V(tsfcl)), sm_mul(sm_mul(txi, V(ch_ice)), V(tisfc))),
                            sm_mul(sm_mul(txo, V(ch_wat)), V(tsfc_wat))), den);
    tsurf = sm_div(sm_add(sm_add(sm_mul(sm_mul(txl, V(ch_lnd)), V(tsurf_lnd)), sm_mul(sm_mul(txi, V(ch_ice)), V(tsurf_ice))),
                          sm_mul(sm_mul(txo, V(ch_wat)), V(tsurf_wat))), den);
    q0 = sm_max(V(q1), qmin);
    virtfac = sm_add(one, sm_mul(rvrdm1, q0));
    tv1 = sm_mul(V(t1), virtfac);
    if (p.thsfc_loc) {
      thv1 = sm_mul(sm_mul(V(t1), V(prslki)), virtfac);
      tvs = sm_mul(sm_mul(half, sm_add(V(tsfc), tsurf)), virtfac);
    } else {
      thv1 = sm_mul(sm_div(V(t1), V(prslk1)), virtfac);
      tvs = sm_mul(sm_div(sm_mul(half, sm_add(V(tsfc), tsurf)), V(prsik1)), virtfac);
    }
    lnzorll = zero; lnzorli = zero; lnzorlo = zero;
    if (V(zorll) != huge) lnzorll = sm_log(V(zorll));
    if (V(zorli) != huge) lnzorli = sm_log(V(zorli));
    if (V(zorlo) != huge) lnzorlo = sm_log(V(zorlo));
    V(zorl) = sm_exp(sm_add(sm_add(sm_mul(txl, lnzorll), sm_mul(txi, lnzorli)), sm_mul(txo, lnzorlo)));
    z0max = sm_mul((T)0.01, V(zorl));
    ztmax = sm_exp(sm_add(sm_add(sm_mul(txl, sm_log(V(ztmax_lnd))), sm_mul(txi, sm_log(V(ztmax_ice)))),
                          sm_mul(txo, sm_log(V(ztmax_wat)))));
    if (txl == one) {
      V(rb) = V(rb_lnd); V(ffmm) = V(fm_lnd); V(ffhh) = V(fh_lnd); V(fm10) = V(fm10_lnd); V(fh2) = V(fh2_lnd);
      V(cd) = V(cm_lnd); V(cdq) = V(ch_lnd); V(stress) = V(stress_lnd); V(uustar) = V(uustar_lnd);
    } else if (txo == one) {
      V(rb) = V(rb_wat); V(ffmm) = V(fm_wat); V(ffhh) = V(fh_wat); V(fm10) = V(fm10_wat); V(fh2) = V(fh2_wat);
      V(cd) = V(cm_wat); V(cdq) = V(ch_wat); V(stress) = V(stress_wat); V(uustar) = V(uustar_wat);
    } else if (txi == one) {
      V(rb) = V(rb_ice); V(ffmm) = V(fm_ice); V(ffhh) = V(fh_ice); V(fm10) = V(fm10_ice); V(fh2) = V(fh2_ice);
      V(cd) = V(cm_ice); V(cdq) = V(ch_ice); V(stress) = V(stress_ice); V(uustar) = V(uustar_ice);
    } else {
      tem1 = sm_div(sm_sub(z0max, z0lo), sm_sub(z0up, z0lo));
      tem1 = sm_min(sm_max(tem1, zero), one);
      tem2 = sm_max(V(sigmaf), F<T>(0.1));
      V(zvfun) = sm_sqrt(sm_mul(tem1, tem2));
      gdx = sm_sqrt(V(garea));
      V(hflxq) = V(hflx);
      V(hffac) = F<T>(1.0);
      if (p.lheatstrg) {
        if (V(hflx) > F<T>(0.)) V(hffac) = sm_mul((T)p.h0facu, V(zvfun));
        else V(hffac) = sm_mul((T)p.h0facs, V(zvfun));
        V(hffac) = sm_add(F<T>(1.), V(hffac));
        V(hflxq) = sm_div(V(hflx), V(hffac));
      }
      T rb, fm, fh, fm10, fh2, cd, cdq, stress, ustar;
      gs_stability<T>(V(z1), V(zvfun), gdx, tv1, thv1, V(wind), z0max, ztmax, tvs, grav, p.thsfc_loc,
                      rb, fm, fh, fm10, fh2, cd, cdq, stress, ustar);
      V(rb) = rb; V(ffmm) = fm; V(ffhh) = fh; V(fm10) = fm10; V(fh2) = fh2; V(cd) = cd; V(cdq) = cdq;
      V(stress) = stress; V(uustar) = ustar;
    }
    rho = sm_div(V(prsl1), sm_mul(rd, tv1));
    V(cmm) = sm_mul(V(cd), V(wind));
    V(chh) = sm_mul(sm_mul(rho, V(cdq)), V(wind));
    if (B(dry)) {
    } else if (B(wet)) {
      V(tsfcl) = V(tsfc_wat);
    } else {
      V(tsfcl) = V(tisfc);
    }
    if (B(wet)) V(tsfco) = V(tsfc_wat);
    else if (B(icy)) V(tsfco) = V(tisfc);
    else V(tsfco) = V(tsfcl);
    if (B(icy)) {
    } else if (B(wet)) {
      V(tisfc) = V(tsfc_wat);
    } else {
      V(tisfc) = V(tsfcl);
    }
    if (!B(icy)) { V(hice) = zero; V(cice) = zero; }
  } else {
    int msk = (int)V(islmsk);
    if (msk == 1) {
      V(zorl) = V(zorll); V(cd) = V(cm_lnd); V(cdq) = V(ch_lnd); V(rb) = V(rb_lnd); V(stress) = V(stress_lnd);
      V(ffmm) = V(fm_lnd); V(ffhh) = V(fh_lnd); V(uustar) = V(uustar_lnd); V(fm10) = V(fm10_lnd); V(fh2) = V(fh2_lnd);
      V(tsfc) = V(tsfcl); V(tsfco) = V(tsfc); V(tisfc) = V(tsfc);
      V(cmm) = V(cmm_lnd); V(chh) = V(chh_lnd); V(gflx) = V(gflx_lnd); V(ep1d) = V(ep1d_lnd);
      V(weasd) = V(weasd_lnd); V(snowd) = V(snowd_lnd); V(evap) = V(evap_lnd); V(hflx) = V(hflx_lnd);
      V(qss) = V(qss_lnd); V(hice) = zero; V(cice) = zero;
    } else if (msk == 0) {
      V(zorl) = V(zorlo); V(cd) = V(cm_wat); V(cdq) = V(ch_wat); V(rb) = V(rb_wat); V(stress) = V(stress_wat);
      V(ffmm) = V(fm_wat); V(ffhh) = V(fh_wat); V(uustar) = V(uustar_wat); V(fm10) = V(fm10_wat); V(fh2) = V(fh2_wat);
      V(tsfco) = V(tsfc_wat); V(tsfc) = V(tsfco); V(tsfcl) = V(tsfc); V(tisfc) = V(tsfc);
      V(cmm) = V(cmm_wat); V(chh) = V(chh_wat); V(gflx) = V(gflx_wat); V(ep1d) = V(ep1d_wat);
      V(weasd) = zero; V(snowd) = zero; V(evap) = V(evap_wat); V(hflx) = V(hflx_wat); V(qss) = V(qss_wat);
      V(hice) = zero; V(cice) = zero;
    } else {
      V(zorl) = V(zorli); V(cd) = V(cm_ice); V(cdq) = V(ch_ice); V(rb) = V(rb_ice); V(ffmm) = V(fm_ice);
      V(ffhh) = V(fh_ice); V(uustar) = V(uustar_ice); V(fm10) = V(fm10_ice); V(fh2) = V(fh2_ice);
      V(stress) = V(stress_ice); V(cmm) = V(cmm_ice); V(chh) = V(chh_ice); V(gflx) = V(gflx_ice);
      V(ep1d) = V(ep1d_ice);
      V(weasd) = sm_mul(V(weasd_ice), V(cice)); V(snowd) = sm_mul(V(snowd_ice), V(cice));
      V(qss) = V(qss_ice); V(evap) = V(evap_ice); V(hflx) = V(hflx_ice);
      txi = V(cice); txo = sm_sub(one, txi);
      V(evap) = sm_add(sm_mul(txi, V(evap_ice)), sm_mul(txo, V(evap_wat)));
      V(hflx) = sm_add(sm_mul(txi, V(hflx_ice)), sm_mul(txo, V(hflx_wat)));
      V(tsfc) = sm_add(sm_mul(txi, V(tisfc)), sm_mul(txo, V(tsfc_wat)));
      V(stress) = sm_add(sm_mul(txi, V(stress_ice)), sm_mul(txo, V(stress_wat)));
      V(qss) = sm_add(sm_mul(txi, V(qss_ice)), sm_mul(txo, V(qss_wat)));
      V(ep1d) = sm_add(sm_mul(txi, V(ep1d_ice)), sm_mul(txo, V(ep1d_wat)));
      lnzorli = zero; lnzorlo = zero;
      if (V(zorli) != huge) lnzorli = sm_log(V(zorli));
      if (V(zorlo) != huge) lnzorlo = sm_log(V(zorlo));
      V(zorl) = sm_exp(sm_add(sm_mul(txi, lnzorli), sm_mul(txo, lnzorlo)));
      if (B(wet)) V(tsfco) = V(tsfc_wat); else V(tsfco) = V(tsfc);
      V(tsfcl) = V(tsfc);
    }
  }
}

// sfc_diag_run, the non-RUC branch (sfc_diag.f:92-131), no lake 2 m.
struct GsDiagParams { int use_oceanuv, thsfc_loc; };
template <class T>
__device__ void gs_sfc_diag_col(T* S, long long n, long long i, GsDiagParams p, const double* table) {
  const T qmin = F<T>(1.0e-8), grav = (T)gfs_physcons::con_g, cp = (T)gfs_physcons::con_cp;
  const T eps = (T)gfs_physcons::con_eps, epsm1 = (T)gfs_physcons::con_epsm1;
  V(f10m) = sm_div(V(fm10), V(ffmm));
  if (p.use_oceanuv) {
    V(u10m) = sm_add(V(usfco), sm_mul(V(f10m), sm_sub(V(u1), V(usfco))));
    V(v10m) = sm_add(V(vsfco), sm_mul(V(f10m), sm_sub(V(v1), V(vsfco))));
  } else {
    V(u10m) = sm_mul(V(f10m), V(u1));
    V(v10m) = sm_mul(V(f10m), V(v1));
  }
  T fhi = sm_div(V(fh2), V(ffhh));
  T wrk = sm_sub(F<T>(1.0), fhi);
  const T g2cp = sm_div(sm_add(grav, grav), cp);
  if (p.thsfc_loc) V(t2m) = sm_sub(sm_add(sm_mul(V(tsfc), wrk), sm_mul(sm_mul(V(t1), V(prslki)), fhi)), g2cp);
  else V(t2m) = sm_sub(sm_add(sm_mul(V(tsfc), wrk), sm_mul(V(t1), fhi)), g2cp);
  T qss;
  if (V(evap) >= F<T>(0.)) {
    V(q2m) = sm_add(sm_mul(V(qss), wrk), sm_mul(sm_max(qmin, V(q1)), fhi));
  } else {
    qss = gs_fpvs<T>(V(tsfc), table);
    qss = sm_div(sm_mul(eps, qss), sm_add(V(ps), sm_mul(epsm1, qss)));
    V(q2m) = sm_add(sm_mul(qss, wrk), sm_mul(sm_max(qmin, V(q1)), fhi));
  }
  qss = gs_fpvs<T>(V(t2m), table);
  qss = sm_div(sm_mul(eps, qss), sm_add(V(ps), sm_mul(epsm1, qss)));
  V(q2m) = sm_min(V(q2m), qss);
}

// sfc_diag_post_run (sfc_diag_post.F90:16-76); the dew point is binary64 in the source.
struct GsDiagPostParams { int lsm_is_noahmp, opt_diag, lssav; };
template <class T>
__device__ void gs_sfc_diag_post_col(T* S, long long n, long long i, GsDiagPostParams p) {
  if (p.lsm_is_noahmp && (p.opt_diag == 2 || p.opt_diag == 3)) {
    if (B(dry)) { V(t2m) = V(t2mmp); V(q2m) = V(q2mp); }
  }
  if (p.lssav) {
    V(tmpmax) = sm_max(V(tmpmax), V(t2m));
    V(tmpmin) = sm_min(V(tmpmin), V(t2m));
    V(spfhmax) = sm_max(V(spfhmax), V(q2m));
    V(spfhmin) = sm_min(V(spfhmin), V(q2m));
    double u = (double)V(u10m), v = (double)V(v10m);
    double tem = sm_sqrt(sm_add(sm_mul(u, u), sm_mul(v, v)));
    if (tem > (double)V(wind10mmax)) { V(wind10mmax) = (T)tem; V(u10mmax) = V(u10m); V(v10mmax) = V(v10m); }
    const double eps = gfs_physcons::con_eps, epsm1 = gfs_physcons::con_epsm1;
    double q = (double)V(q2m);
    tem = sm_max(sm_div(sm_mul((double)V(ps), q), sm_sub(eps, sm_mul(epsm1, q))), 1.e-8);
    V(dpt2m) = (T)sm_add(sm_div(243.5, sm_sub(sm_div(17.67, sm_log(sm_div(tem, 611.2))), 1.)), 273.14);
  }
}

// GFS_surface_generic_post_run, the uncoupled lines (GFS_surface_generic_post.F90:108-118, 246-300).
struct GsGenericPostParams { int lssav, lheatstrg; double dtf, h0facu, h0facs; };
template <class T>
__device__ void gs_generic_post_col(T* S, long long n, long long i, GsGenericPostParams p) {
  V(epi) = V(ep1d);
  V(gfluxi) = V(gflx);
  if (p.lssav) {
    V(gflux) = sm_add(V(gflux), sm_mul(V(gflx), (T)p.dtf));
    V(ep) = sm_add(V(ep), sm_mul(V(ep1d), (T)p.dtf));
  }
  V(hflxq) = V(hflx);
  V(hffac) = F<T>(1.0);
  if (p.lheatstrg && B(dry)) {
    if (V(hflx) > F<T>(0.)) V(hffac) = sm_mul((T)p.h0facu, V(zvfun));
    else V(hffac) = sm_mul((T)p.h0facs, V(zvfun));
    V(hffac) = sm_add(F<T>(1.), V(hffac));
    V(hflxq) = sm_div(V(hflx), V(hffac));
  }
  V(vegtype) = V(vegtype_save);
}

// ---------------------------------------------------------------------------------------------
// Entry points: one launch per scheme, one thread per column; _f64 strict, _f32 fast.
#define GS_IDX long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
#define GS_ENTRIES(T, SFX)                                                                              \
extern "C" __global__ void gfs_generic_pre_##SFX(T* S, long long n, int ivegsrc, int isot) {            \
  GS_IDX GsGenericParams p{ivegsrc, isot}; gs_generic_pre_col<T>(S, n, i, p); }                          \
extern "C" __global__ void gfs_composites_pre_##SFX(T* S, long long n, int frac_grid, int cplflx,       \
    int cplice, int kdt, double min_lakeice, double min_seaice) {                                       \
  GS_IDX                                                                                                \
  S[(long long)GF_dry * n + i] = (T)0; S[(long long)GF_wet * n + i] = (T)0;                              \
  S[(long long)GF_icy * n + i] = (T)0; S[(long long)GF_flag_cice * n + i] = (T)0;                        \
  GsCompPreParams p{frac_grid, cplflx, cplice, kdt, min_lakeice, min_seaice};                           \
  gs_composites_pre_col<T>(S, n, i, p); }                                                                \
extern "C" __global__ void gfs_composites_inter_##SFX(T* S, long long n) {                              \
  GS_IDX gs_composites_inter_col<T>(S, n, i); }                                                          \
extern "C" __global__ void gfs_sfc_diff_##SFX(T* S, long long n, int ivegsrc, int sfc_z0_type,          \
    int redrag, int use_oceanuv, int thsfc_loc, int* err) {                                             \
  GS_IDX GsDiffParams p{ivegsrc, sfc_z0_type, redrag, use_oceanuv, thsfc_loc};                          \
  if (gs_sfc_diff_col<T>(S, n, i, p)) atomicOr(err, 1); }                                                \
extern "C" __global__ void gfs_loop_part1_##SFX(T* S, long long n, int iter) {                          \
  GS_IDX gs_loop_part1_col<T>(S, n, i, iter); }                                                          \
extern "C" __global__ void gfs_loop_part2_##SFX(T* S, long long n, int iter, int lsm_is_noahmp,         \
    int nstf_name1) {                                                                                   \
  GS_IDX gs_loop_part2_col<T>(S, n, i, iter, lsm_is_noahmp, nstf_name1); }                               \
extern "C" __global__ void gfs_sfc_ocean_##SFX(T* S, long long n, int lseaspray, int use_oceanuv,       \
    const double* table) {                                                                              \
  GS_IDX GsOceanParams p{lseaspray, use_oceanuv}; gs_sfc_ocean_col<T>(S, n, i, p, table); }              \
extern "C" __global__ void gfs_sfc_sice_##SFX(T* S, long long n, double delt, int thsfc_loc,           \
    const double* table) {                                                                              \
  GS_IDX GsSiceParams p{delt, thsfc_loc}; gs_sfc_sice_col<T>(S, n, i, p, table); }                       \
extern "C" __global__ void gfs_composites_post_##SFX(T* S, long long n, int frac_grid, int thsfc_loc,   \
    int lheatstrg, double h0facu, double h0facs) {                                                      \
  GS_IDX GsCompPostParams p{frac_grid, thsfc_loc, lheatstrg, h0facu, h0facs};                           \
  gs_composites_post_col<T>(S, n, i, p); }                                                               \
extern "C" __global__ void gfs_sfc_diag_##SFX(T* S, long long n, int use_oceanuv, int thsfc_loc,       \
    const double* table) {                                                                              \
  GS_IDX GsDiagParams p{use_oceanuv, thsfc_loc}; gs_sfc_diag_col<T>(S, n, i, p, table); }                \
extern "C" __global__ void gfs_sfc_diag_post_##SFX(T* S, long long n, int lsm_is_noahmp, int opt_diag,  \
    int lssav) {                                                                                        \
  GS_IDX GsDiagPostParams p{lsm_is_noahmp, opt_diag, lssav}; gs_sfc_diag_post_col<T>(S, n, i, p); }      \
extern "C" __global__ void gfs_generic_post_##SFX(T* S, long long n, int lssav, int lheatstrg,          \
    double dtf, double h0facu, double h0facs) {                                                         \
  GS_IDX GsGenericPostParams p{lssav, lheatstrg, dtf, h0facu, h0facs}; gs_generic_post_col<T>(S, n, i, p); }

GS_ENTRIES(double, f64)
GS_ENTRIES(float, f32)
