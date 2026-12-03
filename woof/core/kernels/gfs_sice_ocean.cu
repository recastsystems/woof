// Apache-2.0.  GFS v17 sea ice and open-water surface fluxes on the column route (suite gfs_v17).
//
// Ported from ufs-community/ccpp-physics 8b1a00854f (Apache-2.0; NOAA code), statement for statement:
//   sfc_sice_run + ice3lay   physics/SFC_Models/SeaIce/CICE/sfc_sice.f   (Winton 2000 three-layer
//                            thermodynamics: zero-heat-capacity snow over two ice layers, kice = 2)
//   sfc_ocean_run            physics/SFC_Models/Ocean/UFS/sfc_ocean.F    (open-water bulk fluxes with the
//                            sea-spray terms; use_med_flux false, the uncoupled forecast)
//   fpvs                     physics/tools/funcphys.f90 (7501-point table, linear interpolation)
// UFS compiles CCPP schemes with -fdefault-real-8 -fdefault-double-8, so every literal below is
// binary64, as GFS runs it (sfc_ocean's .015, .087, 7.2e-9 and 6.4e-8 included).  The parenthesised
// order of each expression is Fortran's left-to-right evaluation of the source statement.
//
// One thread per column.  Every argument is a separate 1-D array named by the scheme's Fortran
// argument; the surface composite owns them (gpuwm/core/gfs_sice_ocean.py documents the binding).
// SIO_T = double (strict, binary64 like kind_phys) or float (fast).
#ifndef SIO_T
#define SIO_T double
#endif
typedef SIO_T T;

#define SIO_NXPVS 7501

__device__ __forceinline__ T sio_min(T a, T b) { return a < b ? a : b; }
__device__ __forceinline__ T sio_max(T a, T b) { return a > b ? a : b; }

// funcphys fpvs: xj = min(max(c1xpvs + c2xpvs*t, 1), nxpvs); jx = int(min(xj, nxpvs-1))
__device__ __forceinline__ T sio_fpvs(T t, const T* __restrict__ tb, T c1, T c2) {
  T xj = sio_min(sio_max(c1 + c2 * t, (T)1), (T)SIO_NXPVS);
  int jx = (int)sio_min(xj, (T)(SIO_NXPVS - 1));
  return tb[jx - 1] + (xj - (T)jx) * (tb[jx] - tb[jx - 1]);
}

struct SioConst {               // physcons values (kind_phys) handed in by the launcher
  T hvap, cp, rd, eps, epsm1, rvrdm1, sbc, tgice, t0c;
};

// ---------------------------------------------------------------- sfc_ocean_run (sfc_ocean.F:23-274)
extern "C" __global__ void gfs_sfc_ocean(
    long long im, SioConst k, int lseaspray, int use_oceanuv,
    const T* __restrict__ tb, T c1xpvs, T c2xpvs,
    const T* ps, const T* u1, const T* v1, const T* t1, const T* q1, const T* tskin,
    const T* cm, const T* ch, const T* fm, const T* fm10, const T* usfco, const T* vsfco,
    const T* prsl1, const T* prslki, const unsigned char* wet, const int* use_lake_model,
    const T* wind, const unsigned char* flag_iter,
    T* qsurf, T* cmm, T* chh, T* gflux, T* evap, T* hflx, T* ep) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= im) return;
  if (!(wet[i] && flag_iter[i] && use_lake_model[i] != 1)) return;
  const T one = (T)1.0, zero = (T)0.0, qmin = (T)1.0e-8;
  const T alps = (T)0.75, bets = (T)0.75, gams = (T)0.15, ws10cr = (T)30.0;
  const T conlf = (T)7.2e-9, consf = (T)6.4e-8;
  const T cpinv = one / k.cp, hvapi = one / k.hvap, elocp = k.hvap / k.cp;

  T q0 = sio_max(q1[i], qmin);
  T rho = prsl1[i] / ((k.rd * t1[i]) * (one + k.rvrdm1 * q0));
  T qss = sio_fpvs(tskin[i], tb, c1xpvs, c2xpvs);
  qss = (k.eps * qss) / (ps[i] + k.epsm1 * qss);
  T rch, tem;
  if (use_oceanuv) {
    T du = u1[i] - usfco[i], dv = v1[i] - vsfco[i];
    T windrel = sqrt(du * du + dv * dv);
    rch = ((rho * k.cp) * ch[i]) * windrel;
    tem = ch[i] * windrel;
    cmm[i] = cm[i] * windrel;
  } else {
    rch = ((rho * k.cp) * ch[i]) * wind[i];
    tem = ch[i] * wind[i];
    cmm[i] = cm[i] * wind[i];
  }
  chh[i] = rho * tem;
  T hf = rch * (tskin[i] - t1[i] * prslki[i]);
  T ev = (elocp * rch) * (qss - q0);
  qsurf[i] = qss;
  gflux[i] = zero;

  if (lseaspray) {                                   // sea spray (sfc_ocean.F:238-261)
    T f10m = fm10[i] / fm[i];
    T u10m = f10m * u1[i], v10m = f10m * v1[i];
    T ws10 = sqrt(u10m * u10m + v10m * v10m);
    ws10 = sio_max(ws10, one);
    ws10 = sio_min(ws10, ws10cr);
    T t = ((T)0.015 * ws10) * ws10;
    T ru10 = one - (T)0.087 * log((T)10.0 / t);
    T qss1 = sio_fpvs(t1[i], tb, c1xpvs, c2xpvs);
    qss1 = (k.eps * qss1) / (prsl1[i] + k.epsm1 * qss1);
    t = ((k.rd * k.cp) * t1[i]) * t1[i];
    t = one + (((k.eps * k.hvap) * k.hvap) * qss1) / t;
    T bb1 = one / t;
    T evaps = ((conlf * pow(ws10, (T)5.4)) * ru10) * bb1;
    evaps = ((evaps * rho) * k.hvap) * (qss1 - q0);
    ev = ev + alps * evaps;
    T hflxs = (consf * pow(ws10, (T)3.4)) * ru10;
    hflxs = ((hflxs * rho) * k.cp) * (tskin[i] - t1[i]);
    T ptem = alps - gams;
    hf = (hf + bets * hflxs) - ptem * evaps;
  }
  T rinv = one / rho;
  hf = (hf * rinv) * cpinv;
  ev = (ev * rinv) * hvapi;
  hflx[i] = hf;
  evap[i] = ev;
  ep[i] = ev;
}

// ------------------------------------------------------------ sfc_sice_run (sfc_sice.f:37-436, 466-763)
extern "C" __global__ void gfs_sfc_sice(
    long long im, SioConst k, T delt, int thsfc_loc,
    const T* __restrict__ tb, T c1xpvs, T c2xpvs,
    const T* ps, const T* t1, const T* q1, const T* sfcemis, const T* dlwflx, const T* sfcnsw,
    const T* sfcdsw, const T* srflag, const T* cm, const T* ch, const T* prsl1, const T* prslki,
    const T* prsik1, const T* prslk1, const T* wind, const unsigned char* flag_iter,
    const int* use_lake_model, const int* islmsk,
    T* hice, T* fice, T* tice, T* weasd, T* tsfc_wat, T* tprcp, T* tiice1, T* tiice2, T* ep,
    T* snwdph, T* qss_i, T* qss_w, T* snowmt, T* gflux, T* cmm, T* chh,
    T* evapi, T* evapw, T* hflxi, T* hflxw) {
  long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= im) return;
  if (!(islmsk[i] == 2 && flag_iter[i] && use_lake_model[i] != 1)) return;

  // sfc_sice_run constants
  const T zero = (T)0.0, one = (T)1.0;
  const T himax = (T)8.0, himin = (T)0.1, hsmax = (T)2.0, timin = (T)173.0;
  const T albfw = (T)0.06, dsi = (T)(1.0 / 0.33), qmin = (T)1.0e-8;
  // ice3lay constants (folded in binary64 as gfortran folds the parameters)
  const T ds = (T)330.0, dw = (T)1000.0;
  const T dsdw = (T)(330.0 / 1000.0), dwds = (T)(1000.0 / 330.0);
  const T ks = (T)0.31, i0 = (T)0.3, ki = (T)2.03, di = (T)917.0;
  const T didw = (T)(917.0 / 1000.0), dsdi = (T)(330.0 / 917.0);
  const T ci = (T)2054.0, li = (T)3.34e5;
  const T tfi = (T)(-(0.054 * 1.0));
  const T tfw = (T)-1.8;
  const T tfi0 = (T)(-(0.054 * 1.0) - 0.0001);
  const T dici = (T)(917.0 * 2054.0), dili = (T)(917.0 * 3.34e5), dsli = (T)(330.0 * 3.34e5);
  const T ki4 = (T)(2.03 * 4.0);
  (void)ds; (void)dw;

  const T cpinv = one / k.cp, hvapi = one / k.hvap, elocp = k.hvap / k.cp;

  T ep_i = ep[i], weasd_i = weasd[i], tprcp_i = tprcp[i];
  if (srflag[i] > zero) {
    ep_i = ep_i * (one - srflag[i]);
    weasd_i = weasd_i + ((T)1000.0 * tprcp_i) * srflag[i];
    tprcp_i = tprcp_i * (one - srflag[i]);
  }
  ep[i] = ep_i; tprcp[i] = tprcp_i;
  T st1 = tiice1[i], st2 = tiice2[i];

  T q0 = sio_max(q1[i], qmin);
  T theta1 = thsfc_loc ? t1[i] * prslki[i] : t1[i] / prslk1[i];
  T rho = prsl1[i] / ((k.rd * t1[i]) * (one + k.rvrdm1 * q0));
  T qs1 = sio_fpvs(t1[i], tb, c1xpvs, c2xpvs);
  qs1 = sio_max((k.eps * qs1) / (prsl1[i] + k.epsm1 * qs1), qmin);
  q0 = sio_min(qs1, q0);
  const T fice_i = fice[i];
  T ffw = one - fice_i;
  T tice_i = tice[i];
  T qssi = sio_fpvs(tice_i, tb, c1xpvs, c2xpvs);
  qssi = (k.eps * qssi) / (ps[i] + k.epsm1 * qssi);
  T qssw = sio_fpvs(k.tgice, tb, c1xpvs, c2xpvs);
  qssw = (k.eps * qssw) / (ps[i] + k.epsm1 * qssw);
  T snowd = weasd_i * (T)0.001;
  T cmm_i = cm[i] * wind[i];
  T chh_i = (rho * ch[i]) * wind[i];
  T rch = chh_i * k.cp;
  T evapi_i = (elocp * rch) * (qssi - q0);
  T evapw_i = (elocp * rch) * (qssw - q0);
  T snetw = sfcdsw[i] * (one - albfw);
  snetw = sio_min(((T)3.0 * sfcnsw[i]) / (one + (T)2.0 * ffw), snetw);
  T sneti = (sfcnsw[i] - ffw * snetw) / fice_i;
  T t12 = tice_i * tice_i;
  T t14 = t12 * t12;
  T hfi;
  if (thsfc_loc)
    hfi = ((-dlwflx[i] + (sfcemis[i] * k.sbc) * t14) + evapi_i) + rch * (tice_i - theta1);
  else
    hfi = ((-dlwflx[i] + (sfcemis[i] * k.sbc) * t14) + evapi_i) + rch * (tice_i / prsik1[i] - theta1);
  T hfd = ((((T)4.0 * sfcemis[i]) * k.sbc) * tice_i) * t12
        + (one + (((elocp * k.eps) * k.hvap) * qs1) / (k.rd * t12)) * rch;
  const T focn = (T)2.0;
  T snof = zero;
  T hice_i = sio_max(sio_min(hice[i], himax), himin);
  snowd = sio_min(snowd, hsmax);
  if (snowd > ((T)2.0 * hice_i)) snowd = hice_i + hice_i;

  // ---------------------------------------------------------------- ice3lay
  T dt2 = delt + delt, dt4 = dt2 + dt2, dt6 = dt2 + dt4, dt2i = one / dt2;
  T snowmt_i, gflux_i;
  {
    snowd = snowd * dwds;
    T hdi = dsdw * snowd + didw * hice_i;
    if (hice_i < hdi) {
      snowd = (snowd + hice_i) - hdi;
      T hsni = (hdi - hice_i) * dsdi;
      hice_i = hice_i + hsni;
    }
    snof = snof * dwds;
    tice_i = tice_i - k.t0c;
    st1 = sio_min(st1 - k.t0c, tfi0);
    st2 = sio_min(st2 - k.t0c, tfi0);
    T ip = i0 * sneti;
    T tsf;
    if (snowd > zero) { tsf = zero; ip = zero; }
    else { tsf = tfi; ip = i0 * sneti; }
    tice_i = sio_min(tice_i, tsf);

    T bi = hfd;
    T ai = ((hfi - sneti) + ip) - tice_i * bi;
    T k12 = (ki4 * ks) / (ks * hice_i + ki4 * snowd);
    T k32 = (ki + ki) / hice_i;
    T wrk = one / (dt6 * k32 + dici * hice_i);
    T a10 = (dici * hice_i) * dt2i + (k32 * ((dt4 * k32) + dici * hice_i)) * wrk;
    T b10 = (-(((di * hice_i) * (ci * st1 + (li * tfi) / st1)) * dt2i) - ip)
          - (k32 * ((dt4 * k32) * tfw + (dici * hice_i) * st2)) * wrk;
    T wrk1 = k12 / (k12 + bi);
    T a1 = a10 + bi * wrk1;
    T b1 = b10 + ai * wrk1;
    T c1 = ((dili * tfi) * dt2i) * hice_i;
    st1 = -(sqrt(b1 * b1 - ((T)4.0 * a1) * c1) + b1) / (a1 + a1);
    tice_i = (k12 * st1 - ai) / (k12 + bi);
    T tmelt;
    if (tice_i > tsf) {
      a1 = a10 + k12;
      b1 = b10 - k12 * tsf;
      st1 = -(sqrt(b1 * b1 - ((T)4.0 * a1) * c1) + b1) / (a1 + a1);
      tice_i = tsf;
      tmelt = (k12 * (st1 - tsf) - (ai + bi * tsf)) * delt;
    } else {
      tmelt = zero;
      snowd = snowd + snof * delt;
    }
    st2 = ((dt2 * k32) * ((st1 + tfw) + tfw) + (dici * hice_i) * st2) * wrk;
    T bmelt = (focn + (ki4 * (st2 - tfw)) / hice_i) * delt;
    T h1 = (T)0.5 * hice_i;
    T h2 = (T)0.5 * hice_i;
    if (tmelt <= snowd * dsli) {
      snowmt_i = tmelt / dsli;
      snowd = snowd - snowmt_i;
    } else {
      snowmt_i = snowd;
      h1 = sio_max(zero, h1 - (tmelt - snowd * dsli) / ((di * (ci - li / st1)) * (tfi - st1)));
      snowd = zero;
    }
    if (bmelt < zero) {
      T dh = -bmelt / (dili + dici * (tfi - tfw));
      st2 = (h2 * st2 + dh * tfw) / (h2 + dh);
      h2 = h2 + dh;
    } else {
      h2 = h2 - bmelt / (dili + dici * (tfi - st2));
    }
    h2 = sio_max(h2, zero);
    hice_i = h1 + h2;
    if (hice_i > zero) {
      if (h1 > (T)0.5 * hice_i) {
        T f1 = one - (h2 + h2) / hice_i;
        st2 = f1 * (st1 + (li * tfi) / (ci * st1)) + (one - f1) * st2;
        if (st2 > tfi) {
          hice_i = hice_i - ((h2 * ci) * (st2 - tfi)) / (li * delt);
          st2 = tfi;
        }
      } else {
        T f1 = (h1 + h1) / hice_i;
        st1 = f1 * (st1 + (li * tfi) / (ci * st1)) + (one - f1) * st2;
        st1 = (st1 - sqrt(st1 * st1 - (((T)4.0 * tfi) * li) / ci)) * (T)0.5;
      }
      k12 = (ki4 * ks) / (ks * hice_i + ki4 * snowd);
      gflux_i = k12 * (st1 - tice_i);
    } else {
      snowd = snowd + (h1 * (ci * (st1 - tfi) - li * (one - tfi / st1))
                       + h2 * (ci * (st2 - tfi) - li)) / li;
      hice_i = sio_max(zero, snowd * dsdi);
      snowd = zero;
      st1 = tfw;
      st2 = tfw;
      gflux_i = zero;
    }
    gflux_i = fice_i * gflux_i;
    snowmt_i = snowmt_i * dsdw;
    snowd = snowd * dsdw;
    tice_i = tice_i + k.t0c;
    st1 = st1 + k.t0c;
    st2 = st2 + k.t0c;
  }
  // ---------------------------------------------------------------- back in sfc_sice_run
  if (tice_i < timin) tice_i = timin;
  if (st1 < timin) st1 = timin;
  if (st2 < timin) st2 = timin;
  tiice1[i] = sio_min(st1, k.t0c);
  tiice2[i] = sio_min(st2, k.t0c);
  T hflxi_i, hflxw_i;
  if (thsfc_loc) {
    hflxi_i = rch * (tice_i - theta1);
    hflxw_i = rch * (k.tgice - theta1);
  } else {
    T tem = one / prsik1[i];
    hflxi_i = rch * (tice_i * tem - theta1);
    hflxw_i = rch * (k.tgice * tem - theta1);
  }
  tsfc_wat[i] = k.tgice;
  qss_i[i] = q1[i] + evapi_i / (elocp * rch);
  qss_w[i] = q1[i] + evapw_i / (elocp * rch);
  weasd_i = snowd * (T)1000.0;
  weasd[i] = weasd_i;
  snwdph[i] = weasd_i * dsi;
  T tem = one / rho;
  hflxi[i] = (hflxi_i * tem) * cpinv;
  hflxw[i] = (hflxw_i * tem) * cpinv;
  evapi[i] = (evapi_i * tem) * hvapi;
  evapw[i] = (evapw_i * tem) * hvapi;
  hice[i] = hice_i;
  tice[i] = tice_i;
  snowmt[i] = snowmt_i;
  gflux[i] = gflux_i;
  cmm[i] = cmm_i;
  chh[i] = chh_i;
}
