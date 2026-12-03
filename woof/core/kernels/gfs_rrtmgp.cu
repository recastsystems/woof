// GFS v17 radiation group on the GPU: RTE+RRTMGP as GFS configures it (UFS's control_p8_rrtmgp:
// do_RRTMGP, LW g128 / SW g112, McICA isubc 2 with iovr 3 and idcor 1, doGP_lwscat,
// doGP_smearclds, ico2 2, isol 2), the GFS preparation and post-processing around it, and
// dcyc2t3, the every-step solar-zenith and surface-temperature adjustment.
//
// Transcribed from, statement by statement and in the same association:
//   ccpp-physics 8b1a008 (Apache-2.0):
//     physics/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_pre.F90 (run)
//     physics/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_cloud_mp.F90 (cloud_mp_thompson;
//       TEMPO is routed through the Thompson branch, see gfs_radiation.py)
//     physics/Interstitials/UFS_SCM_NEPTUNE/GFS_rrtmgp_cloud_overlap.F90
//     physics/Radiation/radiation_cloud_overlap.F90 (cmp_dcorr_lgth_hogan, get_alpha_exper)
//     physics/Radiation/radiation_clouds.F90 (cld_frac_XuRandall)
//     physics/Radiation/radiation_tools.F90 (cmp_tlev)
//     physics/Radiation/radiation_gases.F90 (getgases, ico2 2)
//     physics/Radiation/radiation_astronomy.F90 (coszmn)
//     physics/Radiation/mersenne_twister.F90 (random_setseed_t, random_number_t, random_index_t)
//     physics/Radiation/RRTMGP/rrtmgp_sampling.F90 (sampled_mask, draw_samples)
//     physics/Radiation/RRTMGP/rrtmgp_lw_main.F90, rrtmgp_sw_main.F90 (run)
//     physics/Interstitials/UFS_SCM_NEPTUNE/GFS_radiation_post.F90 (RRTMGP branch)
//     physics/Interstitials/UFS_SCM_NEPTUNE/dcyc2t3.f
//     physics/Interstitials/UFS_SCM_NEPTUNE/GFS_rad_time_vary.mpas.F90 (seeds)
//     physics/tools/funcphys.f90 (fpvs table lookup; table built on the host)
//   rte-rrtmgp v1.9.3 c4098f55 (BSD-3-Clause), the submodule ccpp-physics pins:
//     rrtmgp/kernels/mo_gas_optics_rrtmgp_kernels.F90 (interpolation, compute_tau_absorption,
//       compute_tau_rayleigh, compute_Planck_source)
//     rrtmgp/frontend/mo_gas_optics_rrtmgp.F90 (get_col_dry, compute_gas_taus,
//       combine_abs_and_rayleigh, compute_optimal_angles)
//     rrtmgp/kernels/mo_cloud_optics_rrtmgp_kernels.F90, frontend/mo_cloud_optics_rrtmgp.F90
//     rte/kernels/mo_optical_props_kernels.F90 (increment kernels)
//     rte/kernels/mo_rte_solver_kernels.F90 (lw_solver_noscat_oneangle with and without the
//       Tang et al. 2018 rescaling, sw_solver_2stream, sw_dif_and_source, adding)
//     rte/extensions/mo_fluxes_byband.F90 (sum_byband), mo_heating_rates.F90
//
// Real type R is double (strict: compiled with --fmad=false, reproduces the Fortran to
// rounding) or float (fast path). Random numbers, seeds and McICA masks are always double
// and integer, so both paths sample the same cloud subcolumns.
//
// Layout: column arrays are level-major, column fastest: a[k*ncol + i]; levels bottom-first
// (k = 0 at the surface), as GFS orders them (top_at_1 false). Tables are prepared by
// gfs_radiation.py in the orders noted at each use.

#ifdef GFS_FP64
typedef double R;
#else
typedef float R;
#endif
#ifndef MAXLAY
#define MAXLAY 128
#endif
#ifndef NGPT_LW
#define NGPT_LW 128
#endif
#ifndef NGPT_SW
#define NGPT_SW 112
#endif
__device__ __forceinline__ float gfs_divc(float x, float c) { return __fdiv_rn(x, c); }   // x / C for a compile-time constant C: under -ftz=true NVVM writes a plain binary32 x / C as x * RN(1/C) for compute_100 and compute_120; __fdiv_rn is the correctly rounded quotient on every card
#define DEPS 2.220446049250313e-16   /* epsilon(1._dp) */
template <class T> __device__ __forceinline__ T gfs_divc(T x, T c) { return x / c; }   // binary64 and the derivative twins' real types: the plain quotient, as before
// ------------------------------------------------------------------------------------------
// Gas-optics table set, one for LW and one for SW (pointers into one device blob).
// ------------------------------------------------------------------------------------------
struct GasTab {
  int ngpt, nbnd, ntemp, neta, npres, nflav, ngas, idx_h2o;   // idx_h2o 1-based in col_gas
  int nminor[2];                 // lower, upper
  int nplanck;                   // nPlanckTemp (LW)
  const int* band_lims;          // [nbnd][2], 1-based g-points
  const int* gpt_band;           // [ngpt], 0-based band
  const int* gpoint_flavor;      // [ngpt][2] (lower, upper), 1-based flavor
  const int* flavor;             // [nflav][2], gas index 0..ngas
  const R* kmajor;               // [ngpt][npres+1][neta][ntemp]
  const R* vmr_ref;              // [ntemp][ngas+1][2]
  const R* press_ref_log;        // [npres]
  const R* temp_ref;             // [ntemp]
  R press_ref_log_delta, temp_ref_min, temp_ref_delta, press_ref_trop;
  // minors: [2 atm][...]
  const int* minor_lims[2];      // [nminor][2] 1-based g-points
  const int* minor_dens[2];      // scales with density
  const int* minor_compl[2];     // scale by complement
  const int* minor_idx[2];       // col_gas index (1-based)
  const int* minor_scal[2];      // scaling gas index (<=0: none)
  const int* minor_kstart[2];    // 1-based start in kminor
  const R* kminor[2];            // [ncontrib][neta][ntemp]
  int ncontrib[2];
  const int* minor_gstart[2];    // [ngpt+1]: CSR of the minors covering each g-point, list order kept
  const int* minor_glist[2];
  // LW
  const R* pfrac;                // like kmajor
  const R* totplnk;              // [nbnd][nplanck]
  R totplnk_delta;
  const R* opt_angle_fit;        // [nbnd][2]
  // SW
  const R* krayl;                // [2][ngpt][neta][ntemp]
  const R* toa;                  // [ngpt] incident flux scaled to solcon (host-computed per call)
  const R* band_wn;              // [nbnd][2] wavenumber limits
};

struct CldTab {                  // LUT cloud optics by band, ice roughness already chosen
  int nbnd, nliq, nice;
  R liq_off, liq_step, ice_off, ice_step;
  const R* extliq; const R* ssaliq; const R* asyliq;  // [nbnd][nliq]
  const R* extice; const R* ssaice; const R* asyice;  // [nbnd][nice]
};

__device__ __forceinline__ R rmax(R a, R b) { return a > b ? a : b; }
__device__ __forceinline__ R rmin(R a, R b) { return a < b ? a : b; }

// interpolation() for one (layer, flavor, itropo): returns jeta[2], col_mix[2], fminor[2][2]
// (fminor[eta][itemp]).  jtemp/fpress/tropo come from the per-layer prepass.
struct Interp { int jeta[2]; R colmix[2]; R fmin[2][2]; };

__device__ __forceinline__ void interp_flavor(const GasTab& T, int iflav1, int itropo1, int jtemp1,
                                              R ftemp, const R* colgas, Interp& o) {
  const int ig1 = T.flavor[(iflav1 - 1) * 2 + 0];
  const int ig2 = T.flavor[(iflav1 - 1) * 2 + 1];
  for (int itemp = 1; itemp <= 2; ++itemp) {
    const int jt = jtemp1 + itemp - 1;   // 1-based temperature index
    const R* vr = T.vmr_ref + (size_t)(jt - 1) * (T.ngas + 1) * 2;
    const R ratio = vr[ig1 * 2 + (itropo1 - 1)] / vr[ig2 * 2 + (itropo1 - 1)];
    const R cm = colgas[ig1] + ratio * colgas[ig2];
    o.colmix[itemp - 1] = cm;
    R eta;
#ifdef GFS_FP64
    if (cm > 2.0 * 2.2250738585072014e-308) eta = colgas[ig1] / cm; else eta = 0.5;
#else
    if (cm > 2.0f * 1.17549435e-38f) eta = colgas[ig1] / cm; else eta = 0.5f;
#endif
    const R loceta = eta * (R)(T.neta - 1);
    int je = (int)loceta + 1;
    if (je > T.neta - 1) je = T.neta - 1;
    o.jeta[itemp - 1] = je;
    const R feta = loceta - trunc(loceta);
    const R ftt = ((R)(2 - itemp) + (R)(2 * itemp - 3) * ftemp);
    o.fmin[0][itemp - 1] = ((R)1 - feta) * ftt;
    o.fmin[1][itemp - 1] = feta * ftt;
  }
}

// k(jtemp, jeta, jpress, g) with layout [g][p][e][t]; all indices 1-based.
__device__ __forceinline__ R kmaj(const R* k, const GasTab& T, int g1, int jt, int je, int jp) {
  return k[(((size_t)(g1 - 1) * (T.npres + 1) + (jp - 1)) * T.neta + (je - 1)) * T.ntemp + (jt - 1)];
}

// interpolate3D_byflav for one g-point; scaling (s1, s2).
__device__ __forceinline__ R interp3d(const R* k, const GasTab& T, int g1, R s1, R s2,
                                      const Interp& I, R fpress, int jtemp1, int jpress1) {
  const R f111 = ((R)1 - fpress) * I.fmin[0][0], f211 = ((R)1 - fpress) * I.fmin[1][0];
  const R f121 = fpress * I.fmin[0][0], f221 = fpress * I.fmin[1][0];
  const R f112 = ((R)1 - fpress) * I.fmin[0][1], f212 = ((R)1 - fpress) * I.fmin[1][1];
  const R f122 = fpress * I.fmin[0][1], f222 = fpress * I.fmin[1][1];
  const int je1 = I.jeta[0], je2 = I.jeta[1];
  return s1 * (f111 * kmaj(k, T, g1, jtemp1, je1, jpress1 - 1) +
               f211 * kmaj(k, T, g1, jtemp1, je1 + 1, jpress1 - 1) +
               f121 * kmaj(k, T, g1, jtemp1, je1, jpress1) +
               f221 * kmaj(k, T, g1, jtemp1, je1 + 1, jpress1)) +
         s2 * (f112 * kmaj(k, T, g1, jtemp1 + 1, je2, jpress1 - 1) +
               f212 * kmaj(k, T, g1, jtemp1 + 1, je2 + 1, jpress1 - 1) +
               f122 * kmaj(k, T, g1, jtemp1 + 1, je2, jpress1) +
               f222 * kmaj(k, T, g1, jtemp1 + 1, je2 + 1, jpress1));
}

// interpolate2D_byflav: k layout [c][e][t]; kidx 1-based contributor.
__device__ __forceinline__ R interp2d(const R* k, int neta, int ntemp, int kidx, const Interp& I, int jtemp1) {
  const R* b = k + (size_t)(kidx - 1) * neta * ntemp;
  return I.fmin[0][0] * b[(I.jeta[0] - 1) * ntemp + (jtemp1 - 1)] +
         I.fmin[1][0] * b[(I.jeta[0]) * ntemp + (jtemp1 - 1)] +
         I.fmin[0][1] * b[(I.jeta[1] - 1) * ntemp + (jtemp1)] +
         I.fmin[1][1] * b[(I.jeta[1]) * ntemp + (jtemp1)];
}

// Per-layer prepass of interpolation(): jtemp, ftemp, jpress, fpress, tropo.
__device__ __forceinline__ void layer_prepass(const GasTab& T, R p, R t, int& jtemp1, R& ftemp,
                                              int& jpress1, R& fpress, int& itropo1) {
  const R tinv = (R)1 / T.temp_ref_delta;
  const int jt_ = (int)((t - (T.temp_ref_min - T.temp_ref_delta)) * tinv);
  int jt = jt_ < 1 ? 1 : jt_;
  if (jt > T.ntemp - 1) jt = T.ntemp - 1;
  jtemp1 = jt;
  ftemp = (t - T.temp_ref[jt_ - 1]) * tinv;                   // temp_ref(jtemp_), unclamped as upstream
  const R pinv = (R)1 / T.press_ref_log_delta;
  const R locpress = (R)1 + (log(p) - T.press_ref_log[0]) * pinv;
  R ja = trunc(locpress);
  ja = ja < (R)1 ? (R)1 : ja;
  ja = ja > (R)(T.npres - 1) ? (R)(T.npres - 1) : ja;
  jpress1 = (int)ja;
  fpress = locpress - ja;
  itropo1 = (p > T.press_ref_trop) ? 1 : 2;
}

// Absorption optical depth of one g-point in one layer (major + minors, upstream order).
__device__ R gas_tau(const GasTab& T, int g1, R p, R t, const R* colgas, int jtemp1, R ftemp,
                     int jpress1, R fpress, int itropo1, Interp& Imaj) {
  const int band = T.gpt_band[g1 - 1];
  const int gptS = T.band_lims[band * 2 + 0];
  const int iflav = T.gpoint_flavor[(gptS - 1) * 2 + (itropo1 - 1)];
  interp_flavor(T, iflav, itropo1, jtemp1, ftemp, colgas, Imaj);
  R tau = (R)0 + interp3d(T.kmajor, T, g1, Imaj.colmix[0], Imaj.colmix[1], Imaj, fpress, jtemp1, jpress1 + itropo1);
  const int a = itropo1 - 1;                        // minors of this atmosphere only
  const int m0 = T.minor_gstart[a][g1 - 1], m1 = T.minor_gstart[a][g1];
  for (int jm = m0; jm < m1; ++jm) {               // the minors covering g1, in list order
    const int im = T.minor_glist[a][jm];
    const int s = T.minor_lims[a][im * 2 + 0];
    R scaling = colgas[T.minor_idx[a][im]];
    if (T.minor_dens[a][im]) {
      scaling = scaling * (((R)0.01 * p) / t);
      if (T.minor_scal[a][im] > 0) {
        const R vmr_fact = (R)1 / colgas[0];
        const R dry_fact = (R)1 / ((R)1 + colgas[T.idx_h2o] * vmr_fact);
        if (T.minor_compl[a][im])
          scaling = scaling * ((R)1 - colgas[T.minor_scal[a][im]] * vmr_fact * dry_fact);
        else
          scaling = scaling * (colgas[T.minor_scal[a][im]] * vmr_fact * dry_fact);
      }
    }
    const int iflv = T.gpoint_flavor[(s - 1) * 2 + a];
    R tm;
    if (iflv == iflav) {                           // same flavour as the major: same interpolation
      tm = interp2d(T.kminor[a], T.neta, T.ntemp, T.minor_kstart[a][im] + (g1 - s), Imaj, jtemp1);
    } else {
      Interp Im;
      interp_flavor(T, iflv, itropo1, jtemp1, ftemp, colgas, Im);
      tm = interp2d(T.kminor[a], T.neta, T.ntemp, T.minor_kstart[a][im] + (g1 - s), Im, jtemp1);
    }
    tau = tau + scaling * tm;
  }
  return tau;
}

__device__ __forceinline__ R planck_band(const GasTab& T, int band, R temp) {
  const R delta_r = (R)1 / T.totplnk_delta;
  const R val0 = (temp - T.temp_ref_min) * delta_r;
  const R frac = val0 - trunc(val0);
  int idx = (int)val0 + 1;
  idx = idx < 1 ? 1 : idx;
  if (idx > T.nplanck - 1) idx = T.nplanck - 1;
  const R* tb = T.totplnk + (size_t)band * T.nplanck;
  return tb[idx - 1] + frac * (tb[idx] - tb[idx - 1]);
}

// ------------------------------------------------------------------------------------------
// Column inputs, chunk view.  All [k*nc + i].
// ------------------------------------------------------------------------------------------
struct ColIn {
  int nc, nlay;
  const R* prsl; const R* tgrs; const R* prsi;     // prsi has nlay+1 levels
  const R* q; const R* o3; const R* qc; const R* qi; const R* qr; const R* qs;
  const R* effc; const R* effi; const R* effs; const R* cnvw;
  const R* tsfc; const R* semis; const R* lat; const R* lon;
  const R* alb_nir_dir; const R* alb_nir_dif; const R* alb_vis_dir; const R* alb_vis_dif;
};
struct ColWork {                                   // per-chunk work arrays written by prep
  R* p_lay; R* t_lay; R* p_lev; R* t_lev; R* vmr_h2o; R* vmr_o3; R* vmr_co2; R* col_dry;
  R* cf; R* lwp; R* iwp; R* rwp; R* swp; R* reliq; R* reice; R* resnow; R* alpha;
  R* qs_lay; R* relhum; R* dzc;
  R* coszen; R* coszdg; R* tsfg; R* tsfa; R* cldfra2d; R* de_lgth;
  int* cloudy_lw;                                // zcf1 > eps
};
struct PrepCfg {
  R lw_tmin, lw_tmax, lw_pmin, lw_pmax;
  R radliq_lwr, radliq_upr, radice_lwr, radice_upr;
  // physical constants as GFS physcons gives them
  R con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, con_ttp, con_pi;
  R alpha0;                                         // Xu-Randall alpha (200: SAMF deep + shallow)
  int smear;                                        // doGP_smearclds
  // fpvs table
  const R* tbpvs; int nxpvs; R c1xpvs, c2xpvs;
  // co2 (ico2 2): month's 24x12 map, the value above prsco2, the map's grid
  const R* co2map; R co2_glb_cyc; R prsco2; R resco2_tmp; R hfpi;
  R ch4, n2o, o2;
  // astronomy (coszmn)
  R sdec, cdec, slag, solhr, anginc, pid12; int nstp;
};

__device__ __forceinline__ R fpvs_d(const PrepCfg& C, R t) {
  R xj = C.c1xpvs + C.c2xpvs * t;
  xj = xj < (R)1 ? (R)1 : xj;
  xj = xj > (R)C.nxpvs ? (R)C.nxpvs : xj;
  const R lim = (R)C.nxpvs - (R)1;
  const int jx = (int)(xj < lim ? xj : lim);
  return C.tbpvs[jx - 1] + (xj - (R)jx) * (C.tbpvs[jx] - C.tbpvs[jx - 1]);
}

extern "C" __global__ void gfs_rad_prep(const ColIn* inp, const ColWork* wp, const PrepCfg* Cp) {
  const ColIn in = *inp; const ColWork w = *wp; const PrepCfg C = *Cp;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int nc = in.nc, L = in.nlay;
  if (i >= nc) return;
#define A(a, k) a[(size_t)(k) * nc + i]
  // ---- GFS_rrtmgp_pre: bound T and p, levels, saturation, thickness
  for (int k = 0; k < L; ++k) {
    R t = A(in.tgrs, k), p = A(in.prsl, k);
    if (t <= C.lw_tmin) t = C.lw_tmin + (R)DEPS;
    if (p <= C.lw_pmin) p = C.lw_pmin + (R)DEPS;
    if (t >= C.lw_tmax) t = C.lw_tmax - (R)DEPS;
    if (p >= C.lw_pmax) p = C.lw_pmax - (R)DEPS;
    A(w.t_lay, k) = t; A(w.p_lay, k) = p;
  }
  for (int k = 0; k <= L; ++k) A(w.p_lev, k) = A(in.prsi, k);
  // cmp_tlev, bottom-first branch (iTOA = nlay)
  {
    const R tsfc = in.tsfc[i];
    A(w.t_lev, 0) = tsfc;
    for (int k = 1; k <= L - 1; ++k) {   // Fortran iLay = k (1..iTOA-1), writes t_lev(iLay+1)
      const R da_k = log(A(w.p_lay, k - 1)), da_k1 = log(A(w.p_lay, k));
      R db_k1;
      if (k == L - 1) db_k1 = log(rmax(C.lw_pmin, A(w.p_lev, k)));   // tem2db(iTOA)
      else db_k1 = log(A(w.p_lev, k));
      const R tl = A(w.t_lay, k - 1), tu = A(w.t_lay, k);
      const R denom = da_k1 - da_k;
      if (denom != (R)0) {
        A(w.t_lev, k) = tl + (tu - tl) * (db_k1 - da_k) / denom;
      } else {
        const R ua_k = log(rmax((R)1e-6, A(in.prsl, k - 1))), ua_k1 = log(rmax((R)1e-6, A(in.prsl, k)));
        const R ub_k1 = log(rmax((R)1e-6, A(in.prsi, k)));
        const R udenom = ua_k1 - ua_k;
        A(w.t_lev, k) = (udenom != (R)0) ? (tl + (tu - tl) * (ub_k1 - ua_k) / udenom) : ((R)0.5 * (tl + tu));
      }
    }
    A(w.t_lev, L) = A(w.t_lay, L - 1);
    for (int k = 0; k <= L; ++k) {
      R t = A(w.t_lev, k);
      if (t <= C.lw_tmin) t = C.lw_tmin + (R)DEPS;
      if (t >= C.lw_tmax) t = C.lw_tmax - (R)DEPS;
      A(w.t_lev, k) = t;
    }
  }
  const R amdw = (R)(28.9644 / 18.0154), amdo3 = (R)(28.9644 / 47.9982);
  for (int k = 0; k < L; ++k) {
    const R t = A(w.t_lay, k), p = A(w.p_lay, k);
    R q = A(in.q, k); if (q < (R)1.e-6) q = (R)1.e-6;
    const R es = rmin(p, fpvs_d(C, t));
    const R qs = rmax(C.con_epsqs, C.con_eps * es / (p + C.con_epsm1 * es));
    A(w.qs_lay, k) = qs;
    A(w.relhum, k) = rmax((R)0, rmin((R)1, rmax(C.con_epsqs, q) / qs));
    // vmr: h2o relative to dry air, o3 from the prognostic mmr, co2 from getgases
    A(w.vmr_h2o, k) = (q != (R)1) ? (q / ((R)1 - q)) * amdw : (R)0;
    R o3 = rmax(C.con_epsqs, A(in.o3, k));
    A(w.vmr_o3, k) = (o3 > (R)0) ? o3 * amdo3 : (R)0;
  }
  {  // getgases, ico2 2, bottom-first: layer k uses its top interface plvl(k+1)
    const R tmp = C.resco2_tmp;
    R xlon1 = in.lon[i];
    if (xlon1 < (R)0) xlon1 = xlon1 + C.con_pi;
    const R xlat1 = C.hfpi - in.lat[i];
    int ilon = (int)(xlon1 * tmp + (R)1); if (ilon > 24) ilon = 24;
    int ilat = (int)(xlat1 * tmp + (R)1); if (ilat > 12) ilat = 12;
    const R v2d = C.co2map[(ilat - 1) * 24 + (ilon - 1)];
    for (int k = 0; k < L; ++k)
      A(w.vmr_co2, k) = (gfs_divc(A(w.p_lev, k + 1), (R)100) >= C.prsco2) ? v2d : C.co2_glb_cyc;
  }
  // col_dry (get_col_dry, no latitude): m_dry 0.028964, m_h2o 0.018016, grav 9.80665
  for (int k = 0; k < L; ++k) {
    const R dp = fabs(A(w.p_lev, k) - A(w.p_lev, k + 1));
    const R vh = A(w.vmr_h2o, k);
    const R fact = (R)1 / ((R)1 + vh);
    const R m_air = ((R)0.028964 + (R)0.018016 * vh) * fact;
    A(w.col_dry, k) = (R)10 * dp * (R)6.02214076e23 * fact / ((R)1000 * m_air * (R)100 * (R)9.80665);
  }
  // layer thickness between centres (deltaZc), bottom-first
  {
    const R rdog = C.con_rd / C.con_g;
    R hb = 0, hc_prev = 0;
    for (int k = 0; k < L; ++k) {
      R q = A(in.q, k); if (q < (R)1.e-6) q = (R)1.e-6;
      const R tv = A(w.t_lay, k) * ((R)1 + C.con_fvirt * q);
      const R lb = log(A(w.p_lev, k)), lt = log(A(w.p_lev, k + 1)), lc = log(A(w.p_lay, k));
      const R dz = rdog * fabs(lb - lt) * tv;
      const R hb1 = hb + dz;
      const R pfac = fabs(lb - lc) / fabs(lb - lt);
      const R hc = hb + pfac * (hb1 - hb);
      A(w.dzc, k) = (k == 0) ? (hc - (R)0) : (hc - hc_prev);
      hc_prev = hc; hb = hb1;
    }
  }
  w.tsfg[i] = A(w.t_lev, 0);
  w.tsfa[i] = A(w.t_lay, 0);
  // coszmn
  {
    const R sinl = sin(in.lat[i]), cosl = cos(in.lat[i]);
    const R solang = C.pid12 * (C.solhr - (R)12);
    R cz = 0; int ist = 0;
    for (int it = 1; it <= C.nstp; ++it) {
      const R cns = solang + ((R)it - (R)0.5) * C.anginc + C.slag;
      const R czn = C.sdec * sinl + C.cdec * cosl * cos(cns + in.lon[i]);
      cz = cz + rmax((R)0, czn);
      if (czn > (R)0.0001) ist = ist + 1;
    }
    w.coszdg[i] = cz * ((R)1 / (R)C.nstp);
    if (ist > 0 && cz != (R)0) cz = cz / (R)ist;
    w.coszen[i] = cz;
  }
  // ---- cloud_mp_thompson (TEMPO routed as Thompson), cond_cfrac_onRH, lambda 0.5
  const R tem1 = (R)1.0e5 / C.con_g;
  R cf2d = 0;
  for (int k = 0; k < L; ++k) {
    if (k == L - 1) {   // the top layer is not touched (do iLay = 1, nLev-1)
      A(w.cf, k) = 0; A(w.lwp, k) = 0; A(w.iwp, k) = 0; A(w.rwp, k) = 0; A(w.swp, k) = 0;
    } else {
      R c1 = A(in.qc, k), c2 = A(in.qi, k);
      const R c3 = A(in.qr, k), c4 = A(in.qs, k);
      if (C.smear) {
        const R t2 = rmin((R)1, rmax((R)0, (C.con_ttp - A(w.t_lay, k)) * (R)0.05));
        c1 = c1 + A(in.cnvw, k) * ((R)1 - t2);
        c2 = c2 + A(in.cnvw, k) * t2;
      }
      const R dP = fabs(A(w.p_lev, k + 1) - A(w.p_lev, k)) * (R)0.01;
      A(w.lwp, k) = rmax((R)0, c1 * tem1 * dP);
      A(w.iwp, k) = rmax((R)0, c2 * tem1 * dP);
      A(w.rwp, k) = rmax((R)0, c3 * tem1 * dP);
      A(w.swp, k) = rmax((R)0, c4 * tem1 * dP);
      const R mr = c1 + c2 + c3 + c4;
      // cld_frac_XuRandall(p_lay*0.01, qs, rh, mr, alpha0, 0.5, 1.0, .true.)
      const R pl = A(w.p_lay, k) * (R)0.01;
      const R rh = A(w.relhum, k), qsl = A(w.qs_lay, k);
      const R clwt = (R)1.0e-6 * (pl * (R)0.001);
      const R clwm = clwt * (R)1.0;
      R f;
      if (mr > clwt) {
        if (rh > (R)0.99) f = 1;
        else {
          const R onemrh = rmax((R)1.e-10, (R)1.0 - rh);
          const R t1 = C.alpha0 / rmin(rmax(pow(onemrh * qsl, (R)0.5), (R)0.0001), (R)1.0);
          const R t2 = rmax(rmin(t1 * (mr - clwm), (R)50.0), (R)0.0);
          const R t3 = sqrt(sqrt(rh));
          f = rmax(t3 * ((R)1.0 - exp(-t2)), (R)0.0);
        }
      } else f = 0;
      A(w.cf, k) = f;
      cf2d = rmax(cf2d, f);
    }
    R rl = A(in.effc, k), ri = A(in.effi, k);
    if (rl < C.radliq_lwr) rl = C.radliq_lwr;
    if (rl > C.radliq_upr) rl = C.radliq_upr;
    if (ri < C.radice_lwr) ri = C.radice_lwr;
    if (ri > C.radice_upr) ri = C.radice_upr;
    A(w.reliq, k) = rl; A(w.reice, k) = ri; A(w.resnow, k) = A(in.effs, k);
  }
  w.cldfra2d[i] = cf2d;
  // ---- cloud overlap: Hogan decorrelation length, get_alpha_exper (iovr 3)
  {
    const R dl = rmax((R)0.6, (R)2.78 - (R)4.6 * fabs(in.lat[i] / C.con_pi));
    w.de_lgth[i] = dl;
    A(w.alpha, 0) = 0;
    for (int k = 1; k < L; ++k) A(w.alpha, k) = exp(-(A(w.dzc, k) * (R)0.001) / dl);
  }
  // clear / cloudy indicator (both mains): zcf0 = min(1 - cf), thresholds eps 1e-6, ftiny 1e-12
  {
    R z0 = 1;
    for (int k = 0; k < L; ++k) z0 = rmin(z0, (R)1 - A(w.cf, k));
    if (z0 <= (R)1.0e-12) z0 = 0;
    if (z0 > (R)1 - (R)1.0e-6) z0 = 1;
    const R z1 = (R)1 - z0;
    w.cloudy_lw[i] = (z1 > (R)1.0e-6) ? 1 : 0;
  }
#undef A
}

// ------------------------------------------------------------------------------------------
// Mersenne twister as physics/Radiation/mersenne_twister.F90 (thread-safe mode).
// ------------------------------------------------------------------------------------------
#define MT_N 624
#define MT_M 397
struct MT { unsigned int mt[MT_N]; int mti; };

__device__ __forceinline__ void mt_seed(MT& s, int inseed) {
  int ii = inseed;
  if (ii == 0) ii = 4357;
  s.mti = MT_N;
  s.mt[0] = (unsigned int)ii;
  for (int k = 1; k < MT_N; ++k) s.mt[k] = 69069u * s.mt[k - 1];
}
__device__ __forceinline__ double mt_next(MT& s) {
  if (s.mti >= MT_N) {
    unsigned int y; int kk;
    for (kk = 0; kk < MT_N - MT_M; ++kk) {
      y = (s.mt[kk] & 0x80000000u) | (s.mt[kk + 1] & 0x7fffffffu);
      s.mt[kk] = s.mt[kk + MT_M] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    for (; kk < MT_N - 1; ++kk) {
      y = (s.mt[kk] & 0x80000000u) | (s.mt[kk + 1] & 0x7fffffffu);
      s.mt[kk] = s.mt[kk + (MT_M - MT_N)] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    }
    y = (s.mt[MT_N - 1] & 0x80000000u) | (s.mt[0] & 0x7fffffffu);
    s.mt[MT_N - 1] = s.mt[MT_M - 1] ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
    s.mti = 0;
  }
  unsigned int y = s.mt[s.mti];
  y ^= (y >> 11);
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= (y >> 18);
  s.mti += 1;
  // UFS physics is built with default reals promoted to 8 bytes: both branches of the
  // Fortran give the unsigned value over 2**32 - 1.
  return (double)y / 4294967295.0;
}

// Seeds for the whole mesh (GFS_rad_time_vary, MPAS block = the mesh): one thread, sequential.
extern "C" __global__ void gfs_rad_seeds(int nmesh, int ipseed, int ipsdlim, int* icsdsw, int* icsdlw) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  MT s;
  mt_seed(s, ipseed);
  for (int ix = 0; ix < 2 * nmesh; ++ix) {
    const double h = mt_next(s);
    double c = ceil(h * (double)ipsdlim);
    int v = (int)c; if (v < 1) v = 1;
    if ((ix & 1) == 0) icsdsw[ix >> 1] = v; else icsdlw[ix >> 1] = v;
  }
}

// The same stream drawn cooperatively by one block of 624 threads: the seeding recurrence in
// closed form (69069**k * seed mod 2**32) and each regeneration of the state vector in the four
// dependency phases of the twist (0..226 from old words, 227..453 and 454..622 from words the
// earlier phase renewed, 623 last), every phase reading before any thread writes.
__device__ __forceinline__ unsigned int mt_mix(unsigned int a, unsigned int b, unsigned int c) {
  const unsigned int y = (a & 0x80000000u) | (b & 0x7fffffffu);
  return c ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}
extern "C" __global__ void gfs_rad_seeds_coop(int nmesh, int ipseed, int ipsdlim, int* icsdsw, int* icsdlw) {
  __shared__ unsigned int mt[MT_N];
  const int t = threadIdx.x;
  {
    unsigned int p = 1u, base = 69069u;
    int e = t;
    while (e) { if (e & 1) p *= base; base *= base; e >>= 1; }
    const unsigned int s0 = (unsigned int)(ipseed == 0 ? 4357 : ipseed);
    mt[t] = s0 * p;
  }
  __syncthreads();
  const long long total = 2LL * nmesh;
  for (long long produced = 0; produced < total; produced += MT_N) {
    unsigned int v = 0;
    if (t < MT_N - MT_M) v = mt_mix(mt[t], mt[t + 1], mt[t + MT_M]);
    __syncthreads();
    if (t < MT_N - MT_M) mt[t] = v;
    __syncthreads();
    if (t >= MT_N - MT_M && t < 2 * (MT_N - MT_M)) v = mt_mix(mt[t], mt[t + 1], mt[t + (MT_M - MT_N)]);
    __syncthreads();
    if (t >= MT_N - MT_M && t < 2 * (MT_N - MT_M)) mt[t] = v;
    __syncthreads();
    if (t >= 2 * (MT_N - MT_M) && t < MT_N - 1) v = mt_mix(mt[t], mt[t + 1], mt[t + (MT_M - MT_N)]);
    __syncthreads();
    if (t >= 2 * (MT_N - MT_M) && t < MT_N - 1) mt[t] = v;
    __syncthreads();
    if (t == MT_N - 1) mt[t] = mt_mix(mt[MT_N - 1], mt[0], mt[MT_M - 1]);
    __syncthreads();
    unsigned int y = mt[t];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    const long long ix = produced + t;
    if (ix < total) {
      const double h = (double)y / 4294967295.0;
      int val = (int)ceil(h * (double)ipsdlim);
      if (val < 1) val = 1;
      if ((ix & 1) == 0) icsdsw[ix >> 1] = val; else icsdlw[ix >> 1] = val;
    }
    __syncthreads();
  }
}

// McICA cloud masks, sampled_mask with overlap_param and randoms2 (iovr 3). The second stream
// is the same seed drawn again, so randoms2 equals randoms. Bit (k, g) of a column is set
// when g-point g sees cloud in layer k. Cloud fraction is read in double from cf64 so the
// FP32 path samples the same subcolumns.
extern "C" __global__ void gfs_rad_mask(int nc, int nlay, int ngpt, const int* seeds,
                                        const double* cf64, const double* alpha64,
                                        const int* active, unsigned int* mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const int words = (ngpt + 31) / 32;
  unsigned int* m = mask + (size_t)i * nlay * words;
  for (int w = 0; w < nlay * words; ++w) m[w] = 0u;
  if (!active[i]) return;
  int fst = -1, lst = -1;
  for (int k = 0; k < nlay; ++k) if (cf64[(size_t)k * nc + i] > 0.0) { if (fst < 0) fst = k; lst = k; }
  if (fst < 0) return;
  MT s;
  mt_seed(s, seeds[i]);
  double prev[NGPT_LW], cur[NGPT_LW];
  for (int k = 0; k <= lst; ++k) {
    for (int g = 0; g < ngpt; ++g) cur[g] = mt_next(s);
    if (k >= fst) {
      const double thr = 1.0 - cf64[(size_t)k * nc + i];
      for (int g = 0; g < ngpt; ++g) {
        bool c;
        if (k == fst) c = cur[g] > thr;
        else {
          const double rho = alpha64[(size_t)(k - 1) * nc + i];   // overlap_param(ilay-1)
          c = (cur[g] <= rho) ? (prev[g] > thr) : (cur[g] > thr);
        }
        if (c) m[k * words + (g >> 5)] |= (1u << (g & 31));
      }
    }
    for (int g = 0; g < ngpt; ++g) prev[g] = cur[g];
  }
}

// ------------------------------------------------------------------------------------------
// Cloud optics by band (LUT, 2str) incremented by precipitation, for one layer.
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ void lut_one(R path, R re, int nsteps, R step, R off, const R* tt,
                                        const R* ts, const R* ta, R& t, R& tss, R& tssg) {
  if (path > (R)0) {
    int index = (int)floor((re - off) / step) + 1;
    if (index > nsteps - 1) index = nsteps - 1;
    const R fint = (re - off) / step - (R)(index - 1);
    t = path * (tt[index - 1] + fint * (tt[index] - tt[index - 1]));
    tss = t * (ts[index - 1] + fint * (ts[index] - ts[index - 1]));
    tssg = tss * (ta[index - 1] + fint * (ta[index] - ta[index - 1]));
  } else { t = 0; tss = 0; tssg = 0; }
}
__device__ __forceinline__ void cloud_band(const CldTab& C, int b, R lwp, R reliq, R iwp, R reice,
                                           R& tau, R& ssa, R& g) {
  R lt, ls, lg, it, is, ig;
  lut_one(lwp, reliq, C.nliq, C.liq_step, C.liq_off, C.extliq + (size_t)b * C.nliq,
          C.ssaliq + (size_t)b * C.nliq, C.asyliq + (size_t)b * C.nliq, lt, ls, lg);
  lut_one(iwp, reice, C.nice, C.ice_step, C.ice_off, C.extice + (size_t)b * C.nice,
          C.ssaice + (size_t)b * C.nice, C.asyice + (size_t)b * C.nice, it, is, ig);
  const R t = lt + it, ts = ls + is;
#ifdef GFS_FP64
  const R epst = (R)DEPS;
#else
  const R epst = (R)1.1920929e-07f;
#endif
  g = (lg + ig) / rmax(epst, ts);
  ssa = ts / rmax(epst, t);
  tau = t;
}
#ifdef GFS_FP64
#define OP_EPS (3.0 * 2.2250738585072014e-308)
#else
#define OP_EPS (3.0f * 1.17549435e-38f)
#endif
// increment_2stream_by_2stream: (t1,s1,g1) += (t2,s2,g2)
__device__ __forceinline__ void inc2(R& t1, R& s1, R& g1, R t2, R s2, R g2) {
  const R t12 = t1 + t2;
  const R ts12 = t1 * s1 + t2 * s2;
  g1 = (t1 * s1 * g1 + t2 * s2 * g2) / rmax((R)OP_EPS, ts12);
  s1 = ts12 / rmax((R)OP_EPS, t12);
  t1 = t12;
}


// Column gas amounts for one layer: col_gas(0) = col_dry; col_gas(j) = vmr_j * col_dry for the
// reduced gas list (table order). gas_src[j-1] names the source of gas j:
// 0 h2o, 1 co2, 2 o3, 3 n2o, 4 ch4, 5 o2.
struct GasVmr { R ch4, n2o, o2; };
__device__ __forceinline__ void fill_colgas(const ColWork& w, int nc, int i, int k, int ngas, const int* gas_src,
                                            const GasVmr& V, R* colgas) {
  const R cd = w.col_dry[(size_t)k * nc + i];
  colgas[0] = cd;
  for (int j = 1; j <= ngas; ++j) {
    R v;
    switch (gas_src[j - 1]) {
      case 0: v = w.vmr_h2o[(size_t)k * nc + i]; break;
      case 1: v = w.vmr_co2[(size_t)k * nc + i]; break;
      case 2: v = w.vmr_o3[(size_t)k * nc + i]; break;
      case 3: v = V.n2o; break;
      case 4: v = V.ch4; break;
      default: v = V.o2; break;
    }
    colgas[j] = v * cd;
  }
}

#ifdef GFS_FP64
#define R_EPS 2.220446049250313e-16
#else
#define R_EPS 1.1920928955078125e-07f
#endif
#define R_PI ((R)3.141592653589793)

// lw_source_noscat, bottom-first: source_up uses the level above, source_dn the level below.
__device__ __forceinline__ void lw_sources(int L, const R* lsrc, const R* lev, const R* tl, const R* tr,
                                           R* sdn, R* sup) {
  const R thr = sqrt(sqrt((R)R_EPS));
  for (int k = 0; k < L; ++k) {
    const R t = tl[k], x = tr[k];
    R fact;
    if (t > thr) fact = ((R)1 - x) / t - x;
    else fact = t * ((R)0.5 + t * (-((R)1 / (R)3) + t * (R)1 / (R)8));
    sup[k] = ((R)1 - x) * lev[k + 1] + (R)2 * fact * (lsrc[k] - lev[k + 1]);
    sdn[k] = ((R)1 - x) * lev[k] + (R)2 * fact * (lsrc[k] - lev[k]);
  }
}

struct LwOut { R* up; R* dn; R* upc; R* dnc; };   // [lev][g][col] for the chunk
extern "C" __global__ void gfs_rad_lw(const GasTab* Tp, const CldTab* Clp, const ColWork* wp, int nc, int nlay,
                                      const int* gas_src, const GasVmr* Vp, const R* semis,
                                      const unsigned int* mask, const R* aer_tau, const LwOut* op,
                                      int col0, int nck, int clear_sky) {
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWork w = *wp; const GasVmr V = *Vp; const LwOut o = *op;
  const int il = blockIdx.x;
  const int i = col0 + il;
  const int g1 = threadIdx.x + 1;
  if (il >= nck || i >= nc || g1 > T.ngpt) return;
  const int L = nlay, ng = T.ngpt;
  const int band = T.gpt_band[g1 - 1];
  const int words = (ng + 31) / 32;
  R taucl[MAXLAY], lsrc[MAXLAY], lev[MAXLAY + 1], tl[MAXLAY], tr[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  R An[MAXLAY], Cn[MAXLAY], rdn[MAXLAY + 1], rup[MAXLAY + 1];
  R colgas[16];
#define A(a, k) a[(size_t)(k) * nc + i]
  R pf_prev = 0, pf0 = 0;
  for (int k = 0; k < L; ++k) {
    const R p = A(w.p_lay, k), t = A(w.t_lay, k);
    fill_colgas(w, nc, i, k, T.ngas, gas_src, V, colgas);
    int jt, jp, itr; R ft, fp;
    layer_prepass(T, p, t, jt, ft, jp, fp, itr);
    Interp Im;
    const R tg = gas_tau(T, g1, p, t, colgas, jt, ft, jp, fp, itr, Im);
    const R pf = interp3d(T.pfrac, T, g1, (R)1, (R)1, Im, fp, jt, jp + itr);
    lsrc[k] = pf * planck_band(T, band, t);
    if (k == 0) { lev[0] = pf * planck_band(T, band, A(w.t_lev, 0)); pf0 = pf; }
    else lev[k] = sqrt(pf_prev * pf) * planck_band(T, band, A(w.t_lev, k));
    pf_prev = pf;
    taucl[k] = tg + aer_tau[((size_t)band * L + k) * nc + i];   // inc_1scalar_by_1scalar_bybnd
  }
  lev[L] = pf_prev * planck_band(T, band, A(w.t_lev, L));
  const R sfc_src = pf0 * planck_band(T, band, w.tsfg[i]);
  R emis = semis[i];
  if (!(emis > (R)1.0e-6 && emis <= (R)1)) emis = 1;
  const R salb = (R)1 - emis;
  // ---- clear sky, optimal angle (compute_optimal_angles), no scattering (diagnostic only:
  //      GFS's lwhtr; clear_sky 0 skips it and writes zeros)
  if (!clear_sky) {
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = 0; o.dnc[idx] = 0;
    }
  } else {
    R tsum = 0;
    for (int k = 0; k < L; ++k) tsum = tsum + taucl[k];
    const R D = T.opt_angle_fit[band * 2 + 0] * exp(-tsum) + T.opt_angle_fit[band * 2 + 1];
    for (int k = 0; k < L; ++k) { tl[k] = taucl[k] * D; tr[k] = exp(-tl[k]); }
    lw_sources(L, lsrc, lev, tl, tr, sdn, sup);
    rdn[L] = (R)0;
    for (int k = L - 1; k >= 0; --k) rdn[k] = tr[k] * rdn[k + 1] + sdn[k];
    rup[0] = rdn[0] * salb + emis * sfc_src;
    for (int k = 1; k <= L; ++k) rup[k] = tr[k - 1] * rup[k - 1] + sup[k - 1];
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = R_PI * (R)1 * rup[k];
      o.dnc[idx] = R_PI * (R)1 * rdn[k];
    }
  }
  // ---- all sky: McICA clouds (by band, plus precipitation) into the g-point, LW scattering
  //      by the Tang et al. (2018) rescaling, one Gauss angle
  {
    const bool cloudy = w.cloudy_lw[i] != 0;
    const unsigned int* m = mask + (size_t)i * L * words;
    const R D = (R)(1.0 / 0.6096748751);
    for (int k = 0; k < L; ++k) {
      R tc = 0, sc = 0, gc = 0;
      if (cloudy) {
        R ct, cs, cg;
        cloud_band(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
        R ptau = 0;
        if (A(w.cf, k) > (R)1.0e-6) {
          const R tau_rain = (R)0.33e-3 * A(w.rwp, k);
          const R swp = A(w.swp, k), rs = A(w.resnow, k);
          R tau_snow;
          if (swp > (R)0 && rs > (R)10) tau_snow = (R)1.5 * (R)1.05756 * swp / rs;
          else tau_snow = 0;
          ptau = tau_rain + tau_snow;
        }
        inc2(ct, cs, cg, ptau, (R)0, (R)0);
        if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) { tc = ct; sc = cs; gc = cg; }
      }
      // increment_2stream_by_1scalar: clouds += clear sky
      const R t12 = tc + taucl[k];
      const R ssal = tc * sc / rmax((R)OP_EPS, t12);
      const R gl = gc;
      const R wb = ssal * ((R)1 - gl) * (R)0.5;
      const R scaleTau = ((R)1 - ssal + wb);
      Cn[k] = (R)0.4 * wb / scaleTau;
      tl[k] = t12 * D * scaleTau;
      tr[k] = exp(-tl[k]);
      An[k] = ((R)1 - tr[k] * tr[k]);
    }
    lw_sources(L, lsrc, lev, tl, tr, sdn, sup);
    rdn[L] = (R)0;
    for (int k = L - 1; k >= 0; --k) rdn[k] = tr[k] * rdn[k + 1] + sdn[k];
    rup[0] = rdn[0] * salb + emis * sfc_src;
    for (int k = 0; k < L; ++k) {
      rup[k + 1] = tr[k] * rup[k] + sup[k];
      const R adj = Cn[k] * (An[k] * rdn[k + 1] - tr[k] * sdn[k] - sup[k]);
      rup[k + 1] = tr[k] * rup[k] + sup[k] + adj;
    }
    for (int k = L - 1; k >= 0; --k) {
      const R adj = Cn[k] * (An[k] * rup[k] - tr[k] * sup[k] - sdn[k]);
      rdn[k] = tr[k] * rdn[k + 1] + sdn[k] + adj;
    }
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.up[idx] = R_PI * (R)1 * rup[k];
      o.dn[idx] = R_PI * (R)1 * rdn[k];
    }
  }
#undef A
}

// ------------------------------------------------------------------------------------------
// Shortwave: one block per column, one thread per g-point; night columns write zeros.
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ double dmax(double a, double b) { return a > b ? a : b; }
__device__ __forceinline__ double dmin(double a, double b) { return a < b ? a : b; }
// The two-stream solver runs in double on both paths: in binary32 the k floor of RTE's
// single-precision build (1e4*epsilon, k >= 0.035) turns thick, nearly conservative cloud into
// an absorber (400 W/m2 errors in the 2,048-column test); in double it is the reference's.
typedef double D;
__device__ void sw_2stream(int L, const R* tau, const R* ssa, const R* g, D mu0, D toa, D adir, D adif,
                           D* up, D* dn, D* dir, D* Rdif, D* Tdif, D* sdn, D* sup, D* alb, D* src, D* den) {
  const D min_k = (D)1.e4 * (D)2.220446049250313e-16;
  const D min_mu0 = sqrt((D)2.220446049250313e-16);
  dir[L] = toa * mu0;
  dn[L] = 0;
  for (int j = 1; j <= L; ++j) {
    const int li = L - j;                       // 0-based layer, from the top down
    const D inc = dir[li + 1];
    const D ts = (D)tau[li], w0 = (D)ssa[li], gs = (D)g[li];
    const D gamma1 = ((D)8 - w0 * ((D)5 + (D)3 * gs)) * (D).25;
    const D gamma2 = (D)3 * (w0 * ((D)1 - gs)) * (D).25;
    const D k = sqrt(dmax((gamma1 - gamma2) * (gamma1 + gamma2), min_k));
    const D e1 = exp(-ts * k);
    const D e2 = e1 * e1;
    D RT = (D)1 / (k * ((D)1 + e2) + gamma1 * ((D)1 - e2));
    Rdif[li] = RT * gamma2 * ((D)1 - e2);
    Tdif[li] = RT * (D)2 * k * e1;
    const D mu = dmax(min_mu0, mu0);
    const D k_mu = k * mu;
    const D d1 = (D)1 - k_mu * k_mu;
    RT = w0 * RT / ((fabs((D)1 - k_mu * k_mu) >= (D)2.220446049250313e-16) ? d1 : (D)2.220446049250313e-16);
    const D gamma3 = ((D)2 - (D)3 * mu * gs) * (D).25;
    const D gamma4 = (D)1 - gamma3;
    const D alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
    const D alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
    const D kg3 = k * gamma3, kg4 = k * gamma4;
    const D Tn = exp(-ts / mu);
    D Rdir = RT * (((D)1 - k_mu) * (alpha2 + kg3) - ((D)1 + k_mu) * (alpha2 - kg3) * e2 -
                   (D)2.0 * (kg3 - alpha2 * k_mu) * e1 * Tn);
    D Tdir = -RT * (((D)1 + k_mu) * (alpha1 + kg4) * Tn - ((D)1 - k_mu) * (alpha1 - kg4) * e2 * Tn -
                    (D)2.0 * (kg4 + alpha1 * k_mu) * e1);
    Rdir = dmax((D)0.0, dmin(Rdir, ((D)1.0 - Tn)));
    Tdir = dmax((D)0.0, dmin(Tdir, ((D)1.0 - Tn - Rdir)));
    sup[li] = Rdir * inc;
    sdn[li] = Tdir * inc;
    dir[li] = Tn * inc;
  }
  const D ssrc = (mu0 > (D)0) ? dir[0] * adir : (D)0;
  if (mu0 <= (D)0) for (int k = 0; k < L; ++k) { sup[k] = 0; sdn[k] = 0; }
  // adding, bottom-first
  alb[0] = adif;
  src[0] = ssrc;
  for (int k = 0; k < L; ++k) {
    den[k] = (D)1 / ((D)1 - Rdif[k] * alb[k]);
    alb[k + 1] = Rdif[k] + Tdif[k] * Tdif[k] * alb[k] * den[k];
    src[k + 1] = sup[k] + Tdif[k] * den[k] * (src[k] + alb[k] * sdn[k]);
  }
  up[L] = dn[L] * alb[L] + src[L];
  for (int k = L - 1; k >= 0; --k) {
    dn[k] = (Tdif[k] * dn[k + 1] + Rdif[k] * src[k] + sdn[k]) * den[k];
    up[k] = dn[k] * alb[k] + src[k];
  }
  for (int k = 0; k <= L; ++k) dn[k] = dn[k] + dir[k];
}

struct SwOut { R* up; R* dn; R* dir; R* upc; R* dnc; };   // [lev][g][col]
struct SwPrecip { R a0r, a0s, a1s; const R* b0r; const R* b0s; const R* b1s; const R* c0r; const R* c0s; };
extern "C" __global__ void gfs_rad_sw(const GasTab* Tp, const CldTab* Clp, const ColWork* wp, int nc, int nlay,
                                      const int* gas_src, const GasVmr* Vp, const unsigned int* mask,
                                      const R* aer_tau, const R* aer_ssa, const R* aer_g,
                                      const R* alb4,    // [4][col]: nir_dir, nir_dif, vis_dir, vis_dif
                                      const SwPrecip* Pp, const SwOut* op, int col0, int nck, int clear_sky) {
  const GasTab T = *Tp; const CldTab Cl = *Clp; const ColWork w = *wp; const GasVmr V = *Vp;
  const SwPrecip P = *Pp; const SwOut o = *op;
  const int il = blockIdx.x;
  const int i = col0 + il;
  const int g1 = threadIdx.x + 1;
  if (il >= nck || i >= nc || g1 > T.ngpt) return;
  const int L = nlay, ng = T.ngpt;
  const R mu0 = w.coszen[i];
  if (!(mu0 >= (R)0.0001)) {
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.up[idx] = 0; o.dn[idx] = 0; o.dir[idx] = 0; o.upc[idx] = 0; o.dnc[idx] = 0;
    }
    return;
  }
  const int band = T.gpt_band[g1 - 1];
  const int words = (ng + 31) / 32;
  R ta[MAXLAY], sa[MAXLAY], ga[MAXLAY], t2[MAXLAY], s2[MAXLAY], q2[MAXLAY];
  D up[MAXLAY + 1], dn[MAXLAY + 1], dir[MAXLAY + 1], Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup[MAXLAY];
  D alb[MAXLAY + 1], src[MAXLAY + 1], den[MAXLAY];
  R colgas[16];
#define A(a, k) a[(size_t)(k) * nc + i]
  for (int k = 0; k < L; ++k) {
    const R p = A(w.p_lay, k), t = A(w.t_lay, k);
    fill_colgas(w, nc, i, k, T.ngas, gas_src, V, colgas);
    int jt, jp, itr; R ft, fp;
    layer_prepass(T, p, t, jt, ft, jp, fp, itr);
    Interp Im;
    const R tabs = gas_tau(T, g1, p, t, colgas, jt, ft, jp, fp, itr, Im);
    const R kr = interp2d(T.krayl + (size_t)(itr - 1) * T.ngpt * T.neta * T.ntemp, T.neta, T.ntemp, g1, Im, jt);
    const R tray = kr * (colgas[T.idx_h2o] + colgas[0]);
    const R tt = tabs + tray;
#ifdef GFS_FP64
    const R tiny2 = (R)(2.0 * 2.2250738585072014e-308);
#else
    const R tiny2 = (R)(2.0f * 1.17549435e-38f);
#endif
    R s = (tt > tiny2) ? tray / tt : (R)0;
    R gg = 0, tv = tt;
    inc2(tv, s, gg, aer_tau[((size_t)band * L + k) * nc + i], aer_ssa[((size_t)band * L + k) * nc + i],
         aer_g[((size_t)band * L + k) * nc + i]);
    ta[k] = tv; sa[k] = s; ga[k] = gg;
  }
  // surface albedo by band (near-IR below 12850 cm-1, uv-vis from 16000, average between)
  const R wn1 = T.band_wn[band * 2 + 0];
  R adir, adif;
  const R nd = alb4[0 * (size_t)nc + i], nf = alb4[1 * (size_t)nc + i];
  const R vd = alb4[2 * (size_t)nc + i], vf = alb4[3 * (size_t)nc + i];
  if (wn1 < (R)12850) { adir = nd; adif = nf; }
  else if (wn1 == (R)12850) { adir = (R)0.5 * (nd + vd); adif = (R)0.5 * (nf + vf); }
  else { adir = vd; adif = vf; }   // band limits are 12850 and >= 16000 only
  const R toa = T.toa[g1 - 1];
  const bool cloudy = w.cloudy_lw[i] != 0;
  // clear sky: always for a clear column (it is the all-sky answer there); for a cloudy column only
  // as GFS's swhtr diagnostic (clear_sky 0 skips it and writes zeros)
  if (!cloudy || clear_sky) {
    sw_2stream(L, ta, sa, ga, mu0, toa, adir, adif, up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = (R)up[k]; o.dnc[idx] = (R)dn[k];
    }
  } else {
    for (int k = 0; k <= L; ++k) {
      const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
      o.upc[idx] = 0; o.dnc[idx] = 0;
    }
  }
  if (cloudy) {
    const unsigned int* m = mask + (size_t)i * L * words;
    for (int k = 0; k < L; ++k) {
      R ct, cs, cg;
      cloud_band(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
      R pt = 0, ps = 0, pg = 0;
      if (A(w.cf, k) > (R)1.0e-12) {
        const R rwp = A(w.rwp, k), swp = A(w.swp, k), rs = A(w.resnow, k);
        const R tau_rain = rwp * P.a0r;
        R tau_snow;
        if (swp > (R)0 && rs > (R)10) tau_snow = swp * (R)1.09087 * (P.a0s + P.a1s / ((R)1.0315 * rs));
        else tau_snow = 0;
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
      R tc = 0, sc = 0, gc = 0;
      if (m[k * words + ((g1 - 1) >> 5)] & (1u << ((g1 - 1) & 31))) { tc = ct; sc = cs; gc = cg; }
      R tv = ta[k], sv = sa[k], gv = ga[k];
      inc2(tv, sv, gv, tc, sc, gc);          // clouds%increment(accum)
      t2[k] = tv; s2[k] = sv; q2[k] = gv;
    }
    sw_2stream(L, t2, s2, q2, mu0, toa, adir, adif, up, dn, dir, Rdif, Tdif, sdn, sup, alb, src, den);
  }
  for (int k = 0; k <= L; ++k) {
    const size_t idx = ((size_t)k * ng + (g1 - 1)) * nck + il;
    o.up[idx] = (R)up[k]; o.dn[idx] = (R)dn[k]; o.dir[idx] = (R)dir[k];
  }
#undef A
}

// ------------------------------------------------------------------------------------------
// sum_byband then the sum over bands, in index order. One thread per (column, level).
// bands_out (optional) receives the per-band sums at that level: [b][lev][col].
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_rad_reduce(const R* gflux, int nc, int nlev, int ng, int nbnd,
                                          const int* band_lims, R* out, R* bands_out, int band_level,
                                          int ntot, int col0) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)nc * nlev) return;
  const int i = (int)(t % nc), lv = (int)(t / nc);
  R tot = 0;
  for (int b = 0; b < nbnd; ++b) {
    const int s = band_lims[b * 2] - 1, e = band_lims[b * 2 + 1] - 1;
    R bs = gflux[((size_t)lv * ng + s) * nc + i];
    for (int g = s + 1; g <= e; ++g) bs = bs + gflux[((size_t)lv * ng + g) * nc + i];
    if (b == 0) tot = bs; else tot = tot + bs;
    if (bands_out && lv == band_level) bands_out[(size_t)b * ntot + col0 + i] = bs;
  }
  out[(size_t)lv * ntot + col0 + i] = tot;
}

// ------------------------------------------------------------------------------------------
// GFS_radiation_post (RRTMGP branch) and the surface split of rrtmgp_sw_main.
// ------------------------------------------------------------------------------------------
struct PostIn {
  const R* flwu; const R* flwd; const R* fswu; const R* fswd; const R* fswuc; const R* fswdc; // [lev][col]
  const R* sw_bdn; const R* sw_bdir; const R* sw_bdnc;   // [band][col] at the surface
  const R* band_wn;                                      // SW [nbnd][2]
  int nbs;
};
struct PostOut {
  R* htrlw; R* htrsw;                                    // [lay][col] K/s
  R* nirbm; R* nirdf; R* visbm; R* visdf; R* uvbfc; R* uvbf0;
  R* sfcdlw; R* sfculw; R* sfcdsw; R* sfcnsw; R* sfcdswc; R* topflw_up; R* topfsw_up; R* topfsw_dn;
};
extern "C" __global__ void gfs_rad_post(const ColWork* wp, int nc, int nlay, const PostIn* Pp, const PostOut* op) {
  const ColWork w = *wp; const PostIn P = *Pp; const PostOut o = *op;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const int L = nlay;
  const R grav = (R)9.80665, cp = (R)1004.64;
#define A(a, k) a[(size_t)(k) * nc + i]
  for (int k = 0; k < L; ++k) {
    const R dp = A(w.p_lev, k + 1) - A(w.p_lev, k);
    A(o.htrlw, k) = (A(P.flwu, k + 1) - A(P.flwu, k) - A(P.flwd, k + 1) + A(P.flwd, k)) * grav / (cp * dp);
  }
  const bool day = w.coszen[i] >= (R)0.0001;
  for (int k = 0; k < L; ++k) {
    const R dp = A(w.p_lev, k + 1) - A(w.p_lev, k);
    A(o.htrsw, k) = day ? (A(P.fswu, k + 1) - A(P.fswu, k) - A(P.fswd, k + 1) + A(P.fswd, k)) * grav / (cp * dp)
                        : (R)0;
  }
  o.sfcdlw[i] = A(P.flwd, 0);
  o.sfculw[i] = A(P.flwu, 0);
  o.topflw_up[i] = A(P.flwu, L);
  R nb = 0, nd = 0, vb = 0, vd = 0, uvc = 0, uv0 = 0;
  if (day) {
    int ibd = -1, ibd_uv = -1;
    for (int b = 0; b < P.nbs; ++b) {
      if (P.band_wn[b * 2] == (R)12850) ibd = b;
      if (P.band_wn[b * 2] == (R)29000) ibd_uv = b;
    }
    const bool cloudy = w.cloudy_lw[i] != 0;
    for (int b = 0; b < P.nbs; ++b) {
      R fdir, fdif;
      if (cloudy) { fdir = P.sw_bdir[(size_t)b * nc + i]; fdif = P.sw_bdn[(size_t)b * nc + i] - P.sw_bdir[(size_t)b * nc + i]; }
      else { fdir = P.sw_bdnc[(size_t)b * nc + i]; fdif = 0; }      // clear-sky split as GFS writes it
      if (b < ibd) { nb = nb + fdir; nd = nd + fdif; }
      if (b == ibd) { nb = nb + fdir * (R)0.5; nd = nd + fdif * (R)0.5; vb = vb + fdir * (R)0.5; vd = vd + fdif * (R)0.5; }
      if (b > ibd) { vb = vb + fdir; vd = vd + fdif; }
    }
    uvc = cloudy ? P.sw_bdn[(size_t)ibd_uv * nc + i] : P.sw_bdnc[(size_t)ibd_uv * nc + i];
    uv0 = P.sw_bdnc[(size_t)ibd_uv * nc + i];
    o.sfcdsw[i] = A(P.fswd, 0);
    o.sfcnsw[i] = A(P.fswd, 0) - A(P.fswu, 0);
    o.sfcdswc[i] = A(P.fswdc, 0);
    o.topfsw_up[i] = A(P.fswu, L);
    o.topfsw_dn[i] = A(P.fswd, L);
  } else {
    o.sfcdsw[i] = 0; o.sfcnsw[i] = 0; o.sfcdswc[i] = 0; o.topfsw_up[i] = 0; o.topfsw_dn[i] = 0;
  }
  o.nirbm[i] = nb; o.nirdf[i] = nd; o.visbm[i] = vb; o.visdf[i] = vd; o.uvbfc[i] = uvc; o.uvbf0[i] = uv0;
#undef A
}

// ------------------------------------------------------------------------------------------
// dcyc2t3 (no LW Jacobian, no SPPT): every physics step.
// ------------------------------------------------------------------------------------------
struct DcycIn {
  const R* coszen; const R* lon; const R* lat; const R* tf; const R* tsflw; const R* sfcdlw;
  const R* tsfc_lnd; const R* tsfc_ice; const R* tsfc_wat; const R* emis_lnd; const R* emis_ice; const R* emis_wat;
  const int* surf;    // bit 0 dry, bit 1 icy, bit 2 wet
  const R* sfcnsw; const R* sfcdsw; const R* sfcdswc;
  const R* nirbmu; const R* nirdfu; const R* visbmu; const R* visdfu;
  const R* nirbmd; const R* nirdfd; const R* visbmd; const R* visdfd;
  const R* swh; const R* hlw;   // [lay][col]
};
struct DcycOut {
  R* xcosz; R* xmu; R* adjsfcdlw; R* adjulw_lnd; R* adjulw_ice; R* adjulw_wat;
  R* adjsfcnsw; R* adjsfcdsw; R* adjsfcdswc;
  R* adjnirbmu; R* adjnirdfu; R* adjvisbmu; R* adjvisdfu; R* adjnirbmd; R* adjnirdfd; R* adjvisbmd; R* adjvisdfd;
  R* ten_t;   // [lay][col]
};
struct DcycCfg { R solhr, slag, sdec, cdec, deltim, fhswr, con_pi, con_sbc; int nlay; };
extern "C" __global__ void gfs_dcyc2t3(int nc, const DcycIn* inp, const DcycOut* op, const DcycCfg* Cp) {
  const DcycIn in = *inp; const DcycOut o = *op; const DcycCfg C = *Cp;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const R f_eps = (R)0.0001, hour12 = (R)12.0, f3600 = (R)1 / (R)3600.0, f7200 = (R)1 / (R)7200.0;
  const R tem1r = C.fhswr / C.deltim;
  int nstp = (int)round(tem1r); if (nstp < 6) nstp = 6;           // nint
  int nstl = (int)round((R)nstp / tem1r); if (nstl < 1) nstl = 1;
  const R pid12 = gfs_divc(C.con_pi, hour12);
  const R sinl = sin(in.lat[i]), cosl = cos(in.lat[i]);
  R xcosz;
  if (nstl == 1) {
    const R cns = pid12 * (C.solhr + C.deltim * f7200 - hour12) + C.slag;
    xcosz = C.sdec * sinl + C.cdec * cosl * cos(cns + in.lon[i]);
  } else if (nstl == nstp) {
    xcosz = in.coszen[i];
  } else {
    const R rstl = (R)1 / (R)nstl;
    const R solang = pid12 * (C.solhr - hour12);
    const R anginc = pid12 * C.deltim * f3600 * rstl;
    xcosz = 0; int ist = 0;
    for (int it = 1; it <= nstl; ++it) {
      const R cns = solang + ((R)it - (R)0.5) * anginc + C.slag;
      const R czn = C.sdec * sinl + C.cdec * cosl * cos(cns + in.lon[i]);
      xcosz = xcosz + rmax((R)0, czn);
      if (czn > (R)0.0001) ist = ist + 1;
    }
    if (ist > 0) xcosz = xcosz / (R)ist;
  }
  o.xcosz[i] = xcosz;
  const R t1 = in.tf[i] / in.tsflw[i];
  R t2 = t1 * t1;
  const R adl = in.sfcdlw[i] * t2 * t2;
  o.adjsfcdlw[i] = adl;
  const int sf = in.surf[i];
  if (sf & 1) { t2 = in.tsfc_lnd[i] * in.tsfc_lnd[i]; o.adjulw_lnd[i] = in.emis_lnd[i] * C.con_sbc * t2 * t2 + ((R)1 - in.emis_lnd[i]) * adl; }
  if (sf & 2) { t2 = in.tsfc_ice[i] * in.tsfc_ice[i]; o.adjulw_ice[i] = in.emis_ice[i] * C.con_sbc * t2 * t2 + ((R)1 - in.emis_ice[i]) * adl; }
  if (sf & 4) { t2 = in.tsfc_wat[i] * in.tsfc_wat[i]; o.adjulw_wat[i] = in.emis_wat[i] * C.con_sbc * t2 * t2 + ((R)1 - in.emis_wat[i]) * adl; }
  const R xmu = (xcosz > f_eps && in.coszen[i] > f_eps) ? xcosz / in.coszen[i] : (R)0;
  o.xmu[i] = xmu;
  o.adjsfcnsw[i] = in.sfcnsw[i] * xmu; o.adjsfcdsw[i] = in.sfcdsw[i] * xmu; o.adjsfcdswc[i] = in.sfcdswc[i] * xmu;
  o.adjnirbmu[i] = in.nirbmu[i] * xmu; o.adjnirdfu[i] = in.nirdfu[i] * xmu;
  o.adjvisbmu[i] = in.visbmu[i] * xmu; o.adjvisdfu[i] = in.visdfu[i] * xmu;
  o.adjnirbmd[i] = in.nirbmd[i] * xmu; o.adjnirdfd[i] = in.nirdfd[i] * xmu;
  o.adjvisbmd[i] = in.visbmd[i] * xmu; o.adjvisdfd[i] = in.visdfd[i] * xmu;
  for (int k = 0; k < C.nlay; ++k)
    o.ten_t[(size_t)k * nc + i] = in.swh[(size_t)k * nc + i] * xmu + in.hlw[(size_t)k * nc + i];
}
