// Apache-2.0.  GPU port of the GFS near-surface sea temperature scheme (NSST):
// ccpp-physics sfc_nst_pre, sfc_nst, sfc_nst_post and the modules they call
// (module_nst_model, module_nst_water_prop, module_nst_parameters).
// Source: ufs-community/ccpp-physics 8b1a00854f8355ce8860c5081c7e1e3bd5370834,
// physics/SFC_Layer/UFS/*nst*.f90 (Apache-2.0; NOAA/NCEP code by Xu Li et al.).
// See NOTICE-CCPP-NSST.txt.  Operation order follows the Fortran exactly as the
// UFS GNU build evaluates it (-fdefault-real-8, -O2, no contraction): literal
// products such as 2.0*9.095290e-3 are folded first, integer powers follow
// GCC's powi multiplication chains, real powers call pow.
//
// One thread is one surface point; one launch is one pass of the GFS surface
// loop (pre + run + post for that pass).  The column test is
// tests/test_gfs_nsst_columns.py against the Fortran driven by the same inputs.

#ifndef NSST_FAST
#define NSST_FAST 0
#endif

namespace nsst {

template <typename R> struct M;
template <> struct M<double> {
  __device__ static __forceinline__ double exp_(double x) {
#if NSST_FAST
    return ::exp(x);
#else
    return glibc_exp(x);
#endif
  }
  __device__ static __forceinline__ double pow_(double x, double y) {
#if NSST_FAST
    return ::pow(x, y);
#else
    return glibc_pow(x, y);
#endif
  }
  __device__ static __forceinline__ double log_(double x) {
#if NSST_FAST
    return ::log(x);
#else
    return glibc_log(x);
#endif
  }
  __device__ static __forceinline__ double cos_(double x) {
#if NSST_FAST
    return ::cos(x);
#else
    return uw_cos(x);
#endif
  }
  __device__ static __forceinline__ double sqrt_(double x) { return ::sqrt(x); }
  __device__ static __forceinline__ double fmod_(double x, double y) { return ::fmod(x, y); }
  __device__ static __forceinline__ double asin_(double x) { return ::asin(x); }
};
template <> struct M<float> {
  __device__ static __forceinline__ float exp_(float x) { return ::expf(x); }
  __device__ static __forceinline__ float pow_(float x, float y) { return ::powf(x, y); }
  __device__ static __forceinline__ float log_(float x) { return ::logf(x); }
  __device__ static __forceinline__ float cos_(float x) { return ::cosf(x); }
  __device__ static __forceinline__ float sqrt_(float x) { return ::sqrtf(x); }
  __device__ static __forceinline__ float fmod_(float x, float y) { return ::fmodf(x, y); }
  __device__ static __forceinline__ float asin_(float x) { return ::asinf(x); }
};

// GCC powi chains (tree-ssa-math-opts powi_table): x^3 = x*x^2, x^4 = x^2*x^2,
// x^5 = x^2*x^3, x^6 = x^3*x^3, x^8 = x^4*x^4.
template <typename R> __device__ __forceinline__ R p2(R x) { return x * x; }
template <typename R> __device__ __forceinline__ R p3(R x) { return x * (x * x); }
template <typename R> __device__ __forceinline__ R p4(R x) { R y = x * x; return y * y; }
template <typename R> __device__ __forceinline__ R p5(R x) { R y = x * x; return y * (x * y); }
template <typename R> __device__ __forceinline__ R p6(R x) { R y = x * (x * x); return y * y; }
template <typename R> __device__ __forceinline__ R p8(R x) { R y = x * x; R z = y * y; return z * z; }
template <typename R> __device__ __forceinline__ R fmax_(R a, R b) { return a > b ? a : b; }
template <typename R> __device__ __forceinline__ R fmin_(R a, R b) { return a < b ? a : b; }

// module_nst_parameters
constexpr double con_pi = 3.141592653589793;
constexpr double solar_time_6am = 21600.0, const_rot = 0.000073, ri_c = 0.65;
constexpr double eps_z_w = 0.01, eps_conv = 0.01, z_w_max = 20.0, z_w_min = 0.2, z_w_ini = 0.2;
constexpr double z_c_max = 0.01, z_c_ini = 0.001, ustar_a_min = 0.031, tau_min = 0.005;
constexpr double delz = 0.1, t0k = 273.16, sst_max = 308.16, tw_max = 5.0;
constexpr double omg_m = 1.0, omg_sh = 1.0, visw = 1.e-6, cp_w = 4000., tc_w = 0.6;
constexpr double rad2deg = 180. / con_pi;
constexpr int niter_conv = 5, niter_z_w = 5;

// module_nst_water_prop: sw_ps_9b (Paulson and Simpson 1981)
template <typename R> __device__ R sw_ps_9b(R z) {
  typedef M<R> m;
  if (z > R(0)) {
    return R(1) - (R(0.237) * m::exp_(-(z / R(34.8))) + R(0.36) * m::exp_(-(z / R(2.27))) +
                   R(0.179) * m::exp_(-(z / R(3.15e-2))) + R(0.087) * m::exp_(-(z / R(5.48e-3))) +
                   R(0.08) * m::exp_(-(z / R(8.32e-4))) + R(0.0246) * m::exp_(-(z / R(1.26e-4))) +
                   R(0.025) * m::exp_(-(z / R(3.13e-4))) + R(0.007) * m::exp_(-(z / R(7.82e-5))) +
                   R(0.0004) * m::exp_(-(z / R(1.44e-5))));
  }
  return R(0);
}
// sw_ps_9b_aw, with the coefficient pairs exactly as the Fortran writes them.
template <typename R> __device__ R sw_ps_9b_aw(R z) {
  typedef M<R> m;
  if (z > R(0)) {
    return R(0.237 / 34.8) * m::exp_(-(z / R(34.8))) + R(0.36 / 2.27) * m::exp_(-(z / R(2.27))) +
           R(0.179 / 3.15e-2) * m::exp_(-(z / R(3.15e-2))) + R(0.237 / 5.48e-3) * m::exp_(-(z / R(5.48e-3))) +
           R(0.36 / 8.32e-4) * m::exp_(-(z / R(8.32e-4))) + R(0.0246 / 1.26e-4) * m::exp_(-(z / R(1.26e-4))) +
           R(0.237 / 3.13e-4) * m::exp_(-(z / R(3.13e-4))) + R(0.36 / 7.82e-5) * m::exp_(-(z / R(7.82e-5))) +
           R(0.0004 / 1.44e-5) * m::exp_(-(z / R(1.44e-5)));
  }
  return R(0);
}
// sw_ohlmann_v1 (sw_rad_skin)
template <typename R> __device__ R sw_rad_skin(R z) {
  if (z > R(0)) return (R(.065) + R(11.) * z) - (R(6.6e-5) / z) * (R(1) - M<R>::exp_(-(z / R(8.0e-4))));
  return R(0);
}
template <typename R> __device__ R grv(R x) {
  return R(9.7803267715) * (((((R(1) + R(0.0052790414) * p2(x)) + R(0.0000232718) * p4(x)) +
                              R(0.0000001262) * p6(x)) + R(0.0000000007) * p8(x)));
}
template <typename R> __device__ R density(R t, R s) {
  typedef M<R> m;
  R tc = t - R(t0k);
  R s15 = m::pow_(s, R(1.5));
  return R(999.842594) + R(6.793952e-2) * tc - R(9.095290e-3) * p2(tc) + R(1.001685e-4) * p3(tc) -
         R(1.120083e-6) * p4(tc) + R(6.536332e-9) * p5(tc) + R(8.24493e-1) * s - R(4.0899e-3) * tc * s +
         R(7.6438e-5) * p2(tc) * s - R(8.2467e-7) * p3(tc) * s + R(5.3875e-9) * p4(tc) * s -
         R(5.72466e-3) * s15 + R(1.0227e-4) * tc * s15 - R(1.6546e-6) * p2(tc) * s15 + R(4.8314e-4) * p2(s);
}
template <typename R> __device__ void rhocoef(R t, R s, R rhoref, R& alpha, R& beta) {
  typedef M<R> m;
  R tc = t - R(t0k);
  R s15 = m::pow_(s, R(1.5));
  R s05 = m::pow_(s, R(.5));
  alpha = R(6.793952e-2) - R(2.0 * 9.095290e-3) * tc + R(3.0 * 1.001685e-4) * p2(tc) -
          R(4.0 * 1.120083e-6) * p3(tc) + R(5.0 * 6.536332e-9) * p4(tc) - R(4.0899e-3) * s +
          R(2.0 * 7.6438e-5) * tc * s - R(3.0 * 8.2467e-7) * p2(tc) * s + R(4.0 * 5.3875e-9) * p3(tc) * s +
          R(1.0227e-4) * s15 - R(2.0 * 1.6546e-6) * tc * s15;
  alpha = -alpha / rhoref;
  beta = R(8.24493e-1) - R(4.0899e-3) * tc + R(7.6438e-5) * p2(tc) - R(8.2467e-7) * p3(tc) +
         R(5.3875e-9) * p4(tc) - R(1.5 * 5.72466e-3) * s05 + R(1.5 * 1.0227e-4) * tc * s05 -
         R(1.5 * 1.6546e-6) * p2(tc) * s05 + R(2.0 * 4.8314e-4) * s;
  beta = beta / rhoref;
}

template <typename R> struct Dtl { R xt, xs, xu, xv, xz, xzts, xtts; };
template <typename R> __device__ __forceinline__ void dtl_reset(Dtl<R>& d) {
  d.xt = R(0); d.xs = R(0); d.xu = R(0); d.xv = R(0); d.xz = R(z_w_max); d.xtts = R(0); d.xzts = R(0);
}

// cool_skin (Fairall et al. 1996)
template <typename R>
__device__ void cool_skin(R ustar_a, R f_nsol, R f_sol_0, R evap, R sss, R alpha, R beta, R rho_w, R rho_a,
                          R ts, R q_ts, R hl_ts, R grav, R le, R& deltat_c, R& z_c, R& c_0, R& c_d) {
  typedef M<R> m;
  const R a2 = R(11.0), a3 = R(6.6e-5), a4 = R(8.0e-4), tcw = R(0.6), tcwi = R(1.0 / 0.6), kw = R(tc_w);
  z_c = R(z_c_ini);
  R ustar1_a = fmax_(ustar_a, R(ustar_a_min));
  R fxp = sw_rad_skin(z_c);
  R deltaf = f_sol_0 * fxp;
  R hb = alpha * (f_nsol - deltaf) + beta * sss * R(cp_w) * evap / le;
  R bigc = R(16) * grav * R(cp_w) * p3(rho_w * R(visw)) / (rho_a * rho_a * kw * kw);
  R xi;
  if (hb > R(0)) {
    xi = R(6.) / m::pow_(R(1) + m::pow_(bigc * hb / p4(ustar1_a), R(0.75)), R(0.3333333));
  } else {
    xi = R(6.0);
  }
  z_c = fmin_(R(z_c_max), xi * R(visw) / (m::sqrt_(rho_a / rho_w) * ustar1_a));
  fxp = sw_rad_skin(z_c);
  deltaf = f_sol_0 * fxp;
  deltaf = f_nsol - deltaf;
  if (deltaf > R(0)) {
    deltat_c = deltaf * z_c / kw;
  } else {
    deltat_c = R(0);
    z_c = R(0);
  }
  if (z_c > R(0)) {
    R cc1 = R(6.0) * R(visw) / (tcw * ustar1_a * m::sqrt_(rho_a / rho_w));
    R cc2 = bigc * alpha / p4(fmax_(ustar_a, R(ustar_a_min)));
    R cc3 = beta * sss * R(cp_w) / (alpha * le);
    R zcsq = z_c * z_c;
    R a_c = a2 + a3 / zcsq - (a3 / (a4 * z_c) + a3 / zcsq) * m::exp_(-(z_c / a4));
    R b_c;
    if (hb > R(0) && zcsq > R(0) && alpha > R(0)) {
      b_c = (q_ts + cc3 * hl_ts) /
            (f_sol_0 * a_c - R(4.0) * p3(cc1 * tcw) * m::pow_(hb / alpha, R(0.25)) /
                                 (m::pow_(cc2, R(0.75)) * zcsq * zcsq));
      c_0 = (z_c * q_ts + (f_nsol - deltaf - f_sol_0 * a_c * z_c) * b_c) * tcwi;
      c_d = (f_sol_0 * a_c * z_c * b_c - q_ts) * tcwi;
    } else {
      c_0 = z_c * q_ts * tcwi;
      c_d = -q_ts * tcwi;
    }
  } else {
    c_0 = R(0);
    c_d = R(0);
  }
}

// convdepth
template <typename R>
__device__ R convdepth(R timestep, R i0, R q, R sss, R sep, R rho, R alpha, R beta, R xt, R xs, R xz) {
  typedef M<R> m;
  R t = R(2.0) * xt / xz;
  R s = R(2.0) * xs / xz;
  R s1 = alpha * rho * t - R(omg_m) * beta * rho * s;
  R d_conv = R(0);
  if (s1 == R(0)) return R(0);
  R fac1 = alpha * q / R(cp_w) + R(omg_m) * beta * rho * sep;
  if (i0 <= R(0)) {
    R d_conv2 = (R(2.0) * xz * timestep / s1) * fac1;
    d_conv = d_conv2 > R(0) ? m::sqrt_(d_conv2) : R(0);
  } else if (i0 > R(0)) {
    R d_conv_ini = R(0);
    for (int n = 1; n <= niter_conv; ++n) {
      R fxp = sw_ps_9b(d_conv_ini);
      R aw = sw_ps_9b_aw(d_conv_ini);
      R s2 = alpha * (q - (fxp - aw * d_conv_ini) * i0) / R(cp_w) + R(omg_m) * beta * rho * sep;
      R d_conv2 = (R(2.0) * xz * timestep / s1) * s2;
      if (d_conv2 < R(0)) { d_conv = R(0); break; }
      d_conv = m::sqrt_(d_conv2);
      if (fabs(d_conv - d_conv_ini) < R(eps_conv) && n <= niter_conv) break;
      d_conv_ini = d_conv;
    }
    d_conv = fmax_(R(0), fmin_(d_conv, R(z_w_max)));
  }
  return d_conv;
}

// dtm_onset: xt..xtts are the caller's values on entry (intent(out) dummies the
// Fortran leaves unassigned on some paths keep the caller's words there).
template <typename R>
__device__ void dtm_onset(R timestep, R rich, R tox, R toy, R i0, R q, R sss, R sep, R q_ts, R hl_ts, R rho,
                          R alpha, R beta, R sinlat, R grav, R le, Dtl<R>& d) {
  typedef M<R> m;
  R fc = R(1.46 / 10000.0 / 2.0) * sinlat;
  R alat = m::asin_(sinlat);
  R xt0 = R(0), xs0 = R(0), xu0 = R(0), xv0 = R(0);
  R z_w_tmp = R(z_w_ini);
  R fw = sw_ps_9b(z_w_tmp);
  R q_warm = fw * i0 - q;
  R ftime;
  if (fabs(alat) > R(1.0)) {
    ftime = m::sqrt_((R(2.0) - R(2.0) * m::cos_(fc * timestep)) / (fc * fc * timestep));
  } else {
    ftime = timestep;
  }
  R coeff1 = alpha * grav / R(cp_w);
  R coeff2 = R(omg_m) * beta * grav * rho;
  R warml = coeff1 * q_warm - coeff2 * sep;
  R z_w;
  if (warml > R(0) && q_warm > R(0)) {
    for (int n = 1; n <= niter_z_w; ++n) {
      if (warml > R(0) && q_warm > R(0)) {
        z_w = m::sqrt_(R(2.0) * rich * ftime / rho) * m::sqrt_(p2(tox) + p2(toy)) / m::sqrt_(warml);
      } else {
        z_w = R(z_w_max);
        break;
      }
      if (fabs(z_w - z_w_tmp) < R(eps_z_w) && z_w != R(z_w_max) && n < niter_z_w) break;
      z_w_tmp = z_w;
      fw = sw_ps_9b(z_w_tmp);
      q_warm = fw * i0 - q;
      warml = coeff1 * q_warm - coeff2 * sep;
    }
  } else {
    z_w = R(z_w_max);
  }
  R xz0 = fmax_(z_w, R(z_w_min));
  if (z_w < R(z_w_max) && q_warm > R(0)) {
    fw = sw_ps_9b(z_w);
    q_warm = fw * i0 - q;
    R ft0 = q_warm / (rho * R(cp_w));
    R fs0 = sep;
    R fu0 = fc * xv0 + tox / rho;
    R fv0 = -fc * xu0 + toy / rho;
    R xt1 = xt0 + timestep * ft0;
    R xs1 = xs0 + timestep * fs0;
    R xu1 = xu0 + timestep * fu0;
    R xv1 = xv0 + timestep * fv0;
    R fz0 = xz0 * ((tox * xu1 + toy * xv1) / rho + R(omg_m) * beta * grav * sep * xz0 * xz0 / (R(4.0) * rich) -
                   alpha * grav * q_warm * xz0 * xz0 / (R(4.0) * rich * R(cp_w) * rho)) /
            (xu1 * xu1 + xv1 * xv1);
    R xz1 = xz0 + timestep * fz0;
    xz1 = fmax_(xz1, R(z_w_min));
    if (xt1 < R(0) || xz1 > R(z_w_max)) {
      dtl_reset(d);
      return;
    }
    fw = sw_ps_9b(xz1);
    q_warm = fw * i0 - q;
    R ft1 = q_warm / (rho * R(cp_w));
    R fs1 = sep;
    R fu1 = fc * xv1 + tox / rho;
    R fv1 = -fc * xu1 + toy / rho;
    R fz1 = xz1 * ((tox * xu1 + toy * xv1) / rho + R(omg_m) * beta * grav * sep * xz1 * xz1 / (R(4.0) * rich) -
                   alpha * grav * q_warm * xz1 * xz1 / (R(4.0) * rich * R(cp_w) * rho)) /
            (xu1 * xu1 + xv1 * xv1);
    d.xt = xt0 + R(0.5) * timestep * (ft0 + ft1);
    d.xs = xs0 + R(0.5) * timestep * (fs0 + fs1);
    d.xu = xu0 + R(0.5) * timestep * (fu0 + fu1);
    d.xv = xv0 + R(0.5) * timestep * (fv0 + fv1);
    d.xz = xz0 + R(0.5) * timestep * (fz0 + fz1);
    d.xz = fmax_(d.xz, R(z_w_min));
    R aw = sw_ps_9b_aw(d.xz);
    d.xzts = (q_ts + R(omg_m) * rho * R(cp_w) * beta * sss * hl_ts * d.xz / (le * alpha)) /
             (i0 * d.xz * aw + R(2.0) * q_warm -
              R(2.0 * omg_m) * rho * R(cp_w) * beta * sss * sep / (le * alpha));
    d.xtts = timestep * (i0 * aw * d.xzts - q_ts) / (rho * R(cp_w));
  }
  if (d.xt < R(0) || d.xz > R(z_w_max)) dtl_reset(d);
}

// eulerm: one modified-Euler step of the DTM-1p system.
template <typename R>
__device__ void eulerm(R timestep, R rich, R tox, R toy, R i0, R q, R sss, R sep, R q_ts, R hl_ts, R rho, R alpha,
                       R beta, R sinlat, R grav, R le, Dtl<R>& d) {
  R xt0 = d.xt, xs0 = d.xs, xu0 = d.xu, xv0 = d.xv, xz0 = d.xz, xtts0 = d.xtts, xzts0 = d.xzts;
  R speed = fmax_(R(1.0e-8), xu0 * xu0 + xv0 * xv0);
  R fc = R(const_rot) * sinlat;
  R fw = sw_ps_9b(xz0);
  R q_warm = fw * i0 - q;
  R aw = sw_ps_9b_aw(xz0);
  R drho = -alpha * q_warm / (rho * R(cp_w)) + R(omg_m) * beta * sep;
  R dzw = xz0 * ((tox * xu0 + toy * xv0) / (rho * speed) + xz0 * xz0 * drho * grav / (R(4.0) * rich * speed));
  R xt1 = xt0 + timestep * q_warm / (rho * R(cp_w));
  R xs1 = xs0 + timestep * sep;
  R xu1 = xu0 + timestep * (fc * xv0 + tox / rho);
  R xv1 = xv0 + timestep * (-fc * xu0 + toy / rho);
  R xz1 = xz0 + timestep * dzw;
  if (xt1 <= R(0) || xz1 <= R(0) || xz1 > R(z_w_max)) { dtl_reset(d); return; }
  R A = alpha * q_ts / R(cp_w) + R(omg_m) * beta * sss * hl_ts / le;
  R xzts1 = xzts0 + timestep * ((R(1.0) / (xu0 * xu0 + xv0 * xv0)) *
                                (A * grav * p3(xz0) / (R(4.0) * rich * rho) +
                                 ((tox * xu0 + toy * xv0) / rho +
                                  (R(3.0) * drho - alpha * i0 * aw * xz0 / (rho * R(cp_w))) * grav * xz0 * xz0 /
                                      (R(4.0) * rich)) * xzts0));
  R xtts1 = xtts0 + timestep * (i0 * aw * xzts0 - q_ts) / (rho * R(cp_w));
  fw = sw_ps_9b(xz1);
  q_warm = fw * i0 - q;
  aw = sw_ps_9b_aw(xz1);
  drho = -alpha * q_warm / (rho * R(cp_w)) + R(omg_m) * beta * sep;
  dzw = xz1 * (tox * xu1 + toy * xv1) / (rho * (xu1 * xu1 + xv1 * xv1)) +
        xz1 * xz1 * xz1 * drho * grav / (R(4.0) * rich * (xu1 * xu1 + xv1 * xv1));
  R xt2 = xt0 + timestep * q_warm / (rho * R(cp_w));
  R xs2 = xs0 + timestep * sep;
  R xu2 = xu0 + timestep * (fc * xv1 + tox / rho);
  R xv2 = xv0 + timestep * (-fc * xu1 + toy / rho);
  R xz2 = xz0 + timestep * dzw;
  if (xt2 <= R(0) || xz2 <= R(0) || xz2 > R(z_w_max)) { dtl_reset(d); return; }
  R xzts2 = xzts0 + timestep * ((R(1.0) / (xu1 * xu1 + xv1 * xv1)) *
                                (A * grav * p3(xz1) / (R(4.0) * rich * rho) +
                                 ((tox * xu1 + toy * xv1) / rho +
                                  (R(3.0) * drho - alpha * i0 * aw * xz1 / (rho * R(cp_w))) * grav * xz1 * xz1 /
                                      (R(4.0) * rich)) * xzts1));
  R xtts2 = xtts0 + timestep * (i0 * aw * xzts1 - q_ts) / (rho * R(cp_w));
  d.xt = R(0.5) * (xt1 + xt2);
  d.xs = R(0.5) * (xs1 + xs2);
  d.xu = R(0.5) * (xu1 + xu2);
  d.xv = R(0.5) * (xv1 + xv2);
  d.xz = R(0.5) * (xz1 + xz2);
  d.xzts = R(0.5) * (xzts1 + xzts2);
  d.xtts = R(0.5) * (xtts1 + xtts2);
  if (d.xt <= R(0) || d.xz < R(0) || d.xz > R(z_w_max)) dtl_reset(d);
}

template <typename R> __device__ R get_dtzm_point(R xt, R xz, R dt_cool, R zc, R z1, R z2) {
  R dtw = R(0);
  if (xt > R(0)) {
    R dt_warm = (xt + xt) / xz;
    if (z1 < z2) {
      if (z2 < xz) dtw = dt_warm * (R(1) - (z1 + z2) / (xz + xz));
      else if (z1 < xz && z2 >= xz) dtw = R(0.5) * (R(1) - z1 / xz) * dt_warm * (xz - z1) / (z2 - z1);
    } else if (z1 == z2) {
      if (z1 < xz) dtw = dt_warm * (R(1) - z1 / xz);
    }
  }
  R dtc = R(0);
  if (zc > R(0)) {
    if (z1 < z2) {
      if (z2 < zc) dtc = dt_cool * (R(1) - (z1 + z2) / (zc + zc));
      else if (z1 < zc && z2 >= zc) dtc = R(0.5) * (R(1) - z1 / zc) * dt_cool * (zc - z1) / (z2 - z1);
    } else if (z1 == z2) {
      if (z1 < zc) dtc = dt_cool * (R(1) - z1 / zc);
    }
  }
  return dtw - dtc;
}

// get_dtzm_2d (sfc_nst_post): the reciprocal form the 2-D routine writes.
template <typename R> __device__ R get_dtzm_2d(R xt, R xz, R dt_cool, R zc, R z1, R z2) {
  R dtw = R(0);
  if (xt > R(0)) {
    R xzi = R(1) / xz;
    R dt_warm = (xt + xt) * xzi;
    if (z1 < z2) {
      if (z2 < xz) dtw = dt_warm * (R(1) - R(0.5) * (z1 + z2) * xzi);
      else if (z1 < xz && z2 >= xz) dtw = R(0.5) * (R(1) - z1 * xzi) * dt_warm * (xz - z1) / (z2 - z1);
    } else if (z1 == z2) {
      if (z1 < xz) dtw = dt_warm * (R(1) - z1 * xzi);
    }
  }
  R dtc = R(0);
  if (zc > R(0)) {
    if (z1 < z2) {
      if (z2 < zc) dtc = dt_cool * (R(1) - (z1 + z2) / (zc + zc));
      else if (z1 < zc && z2 >= zc) dtc = R(0.5) * (R(1) - z1 / zc) * dt_cool * (zc - z1) / (z2 - z1);
    } else if (z1 == z2) {
      if (z1 < zc) dtc = dt_cool * (R(1) - z1 / zc);
    }
  }
  return dtw - dtc;
}

// funcphys fpvs: linear interpolation in the 7501-entry table (180 K to 330 K).
template <typename R> __device__ __forceinline__ R fpvs(R t, const double* __restrict__ tb) {
  R xj = fmin_(fmax_(R(-8999.) + R(50.) * t, R(1.)), R(7501.));
  int jx = (int)fmin_(xj, R(7500.));
  R a = R(tb[jx - 1]), b = R(tb[jx]);
  return a + (xj - R(jx)) * (b - a);
}

}  // namespace nsst

// Field order of the pointer table (kept in step with gpuwm/ocean/nsst/__init__.py).
enum NsstIn { I_PS, I_U1, I_V1, I_T1, I_Q1, I_CM, I_CH, I_FM, I_FM10, I_PRSL1, I_PRSLKI, I_PRSIK1, I_PRSLK1,
              I_STRESS, I_SFCEMIS, I_DLWFLX, I_SFCNSW, I_RAIN, I_WIND, I_TSFCO, I_XLON, I_SINLAT, I_OCEANFRAC,
              I_COUNT };
enum NsstState { S_TSURF_WAT, S_TSEAL, S_TSFC_WAT, S_TREF, S_XT, S_XS, S_XU, S_XV, S_XZ, S_ZM, S_XTTS, S_XZTS,
                 S_DT_COOL, S_Z_C, S_C_0, S_C_D, S_W_0, S_W_D, S_D_CONV, S_IFD, S_QRAIN, S_QSURF, S_GFLUX, S_CMM,
                 S_CHH, S_EVAP, S_HFLX, S_EP, S_DTZM, S_COUNT };
// Flag bytes: bit 0 wet, bit 1 flag_iter, bit 2 flag_guess, bit 3 use_lake_model==1.

struct NsstScalars {
  double timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc;
  int kdt, nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n;
};

template <typename R>
__device__ void nsst_point(int i, const double* const* __restrict__ in, double* const* __restrict__ st,
                           const unsigned char* __restrict__ flags, const double* __restrict__ tbpvs,
                           const NsstScalars& c) {
  using namespace nsst;
  typedef M<R> m;
  const unsigned char fl = flags[i];
  const bool wet = fl & 1, flag_iter = fl & 2, flag_guess = fl & 4, lake = fl & 8;
#define IN(k) R(in[k][i])
#define ST(k) st[k][i]
  // sfc_nst_pre (cplflx false): tseal = tsfco over ocean
  if (wet && in[I_OCEANFRAC][i] > 0.0) ST(S_TSEAL) = in[I_TSFCO][i];
  const R hvap = R(c.hvap), cp = R(c.cp), eps = R(c.eps), epsm1 = R(c.epsm1), rd = R(c.rd);
  const R cpinv = R(1) / cp, hvapi = R(1) / hvap, elocp = hvap / cp;
  const R timestep = R(c.timestep);
  const R sss = R(34.0);
  const bool flag = wet && flag_iter && !lake;
  if (c.nstf_name1 != 0) {
    R tskin = R(ST(S_TSEAL)), tsurf = R(ST(S_TSURF_WAT));
    Dtl<R> d{R(ST(S_XT)), R(ST(S_XS)), R(ST(S_XU)), R(ST(S_XV)), R(ST(S_XZ)), R(ST(S_XZTS)), R(ST(S_XTTS))};
    R zm = R(ST(S_ZM)), dt_cool = R(ST(S_DT_COOL)), z_c = R(ST(S_Z_C)), c_0 = R(ST(S_C_0)), c_d = R(ST(S_C_D));
    R w_0 = R(ST(S_W_0)), w_d = R(ST(S_W_D)), d_conv = R(ST(S_D_CONV)), ifd = R(ST(S_IFD)), qrain = R(ST(S_QRAIN));
    R qsurf = R(ST(S_QSURF)), gflux = R(ST(S_GFLUX)), cmm = R(ST(S_CMM)), chh = R(ST(S_CHH));
    R evap = R(ST(S_EVAP)), hflx = R(ST(S_HFLX)), ep = R(ST(S_EP));
    const R tref = R(ST(S_TREF));
    // saved for the guess pass
    const bool save = wet && flag_guess && !lake;
    Dtl<R> d_old = d;
    R zm_old = zm, ifd_old = ifd, tskin_old = tskin, dt_cool_old = dt_cool, z_c_old = z_c;
    R q0 = R(0), rho_a = R(0), theta1 = R(0), rch = R(0);
    if (flag) {
      const R u1 = IN(I_U1), v1 = IN(I_V1), t1 = IN(I_T1), ps = IN(I_PS), prsl1 = IN(I_PRSL1);
      const R wind = IN(I_WIND), ch = IN(I_CH), cm = IN(I_CM);
      const R nswsfc = IN(I_SFCNSW);
      const R wndmag = m::sqrt_(u1 * u1 + v1 * v1);
      q0 = fmax_(IN(I_Q1), R(1.0e-8));
      if (c.thsfc_loc) theta1 = t1 * IN(I_PRSLKI);
      else theta1 = t1 / IN(I_PRSLK1);
      const R tv1 = t1 * (R(1) + R(c.rvrdm1) * q0);
      rho_a = prsl1 / (rd * tv1);
      R qss = fpvs(tsurf, tbpvs);
      qss = eps * qss / (ps + epsm1 * qss);
      evap = R(0); hflx = R(0); gflux = R(0); ep = R(0);
      rch = rho_a * cp * ch * wind;
      cmm = cm * wind;
      chh = rho_a * ch * wind;
      evap = elocp * rch * (qss - q0);
      qsurf = qss;
      if (c.thsfc_loc) hflx = rch * (tsurf - theta1);
      else hflx = rch * (tsurf / IN(I_PRSIK1) - theta1);

      const R zsea1 = R(0.001) * R(c.nstf_name4), zsea2 = R(0.001) * R(c.nstf_name5);
      const R tsea = tsurf;
      const R t12 = tsea * tsea;
      const R ulwflx = IN(I_SFCEMIS) * R(c.sbc) * t12 * t12;
      const R alon = IN(I_XLON) * R(rad2deg);
      const R sinlat = IN(I_SINLAT);
      const R grav = grv(sinlat);
      const R soltim = m::fmod_(alon / R(15.0) + R(c.solhr), R(24.0)) * R(3600.0);
      const R rho_w = density(tsea, sss);
      R alpha, beta;
      rhocoef(tsea, sss, rho_w, alpha, beta);
#if NSST_FAST
      const R le = (R(2.501) - R(0.00237) * (tsea - R(t0k))) * R(1.0e6);   // the fit is in Celsius (COARE)
#else
      const R le = (R(2.501) - R(0.00237) * tsea) * R(1.0e6);              // sfc_nst puts kelvin in: 1.79e6 for 2.44e6
#endif
      const R dwat = R(2.11e-5) * m::pow_(t1 / R(t0k), R(1.94));
      const R dtmp = (R(1) + R(3.309e-3) * (t1 - R(t0k)) - R(1.44e-6) * (t1 - R(t0k)) * (t1 - R(t0k))) *
                     R(0.02411) / (rho_a * cp);
#if NSST_FAST
      // Rain's heat and fresh water (Gosnell et al. 1995, as in COARE).  sfc_nst takes a rain rate in kg m-2 s-1, and
      // its host hands it the step's rain in metres: 10 mm h-1 arrived as 0.15 of itself at a 150 s step and 0.09 at
      // 90 s, so the skin under rain moved with the time step.  Its humidities are kg kg-1 and carried the factors of
      // g kg-1.  Strict numerics keeps the scheme as GFS runs it.
      const R rain = R(1.0e3) * IN(I_RAIN) / timestep;
      const R wetc = R(0.622) * le * qss / (rd * t1 * t1);
      const R alfac = R(1) / (R(1) + (wetc * le * dwat) / (cp * dtmp));
      R tem = rain * alfac * R(cp_w);
      qrain = tem * (tsea - t1 + (qss - q0) * le / cp);
#else
      const R rain = IN(I_RAIN);
      const R wetc = R(622.0) * le * qss / (rd * t1 * t1);
      const R alfac = R(1) / (R(1) + (wetc * le * dwat) / (cp * dtmp));
      R tem = (R(1.0e3) * IN(I_RAIN) / rho_w) * alfac * R(cp_w);
      qrain = tem * (tsea - t1 + R(1.0e3) * (qss - q0) * le / cp);
#endif
      const R f_nsol = hflx + evap + ulwflx - IN(I_DLWFLX) + R(omg_sh) * qrain;
      const R sep = sss * (evap / le - rain) / rho_w;
      const R ustar_a = m::sqrt_(IN(I_STRESS) / rho_a);
      const R rnl_ts = R(4.0) * IN(I_SFCEMIS) * R(c.sbc) * tsea * tsea * tsea;
      const R hs_ts = rch;
      const R hl_ts = rch * elocp * eps * hvap * qss / (rd * t12);
#if NSST_FAST
      const R rf_ts = tem * (R(1) + elocp * eps * hvap * qss / (rd * t12));   // d(qrain)/d(tsea)
#else
      const R rf_ts = tem * (R(1) + rch * hl_ts);
#endif
      const R q_ts = rnl_ts + hs_ts + hl_ts + R(omg_sh) * rf_ts;
      cool_skin(ustar_a, f_nsol, nswsfc, evap, sss, alpha, beta, rho_w, rho_a, tsea, q_ts, hl_ts, grav, le,
                dt_cool, z_c, c_0, c_d);
      tem = R(1) / wndmag;
      const R cosa = u1 * tem, sina = v1 * tem;
      const R stressv = IN(I_STRESS);
      const R taux = fmax_(stressv, R(tau_min)) * cosa;
      const R tauy = fmax_(stressv, R(tau_min)) * sina;
      if (soltim > R(solar_time_6am) && ifd == R(0)) {
      } else {
        ifd = R(1);
        if (f_nsol > R(0) && d.xt > R(0)) {
          d_conv = convdepth(timestep, nswsfc, f_nsol, sss, sep, rho_w, alpha, beta, d.xt, d.xs, d.xz);
        } else {
          d_conv = R(0);
        }
        const R rich = R(ri_c);
        if (d.xt <= R(0)) {
          dtm_onset(timestep, rich, taux, tauy, nswsfc, f_nsol, sss, sep, q_ts, hl_ts, rho_w, alpha, beta, sinlat,
                    grav, le, d);
        } else if (d.xt > R(0)) {
          eulerm(timestep, rich, taux, tauy, nswsfc, f_nsol, sss, sep, q_ts, hl_ts, rho_w, alpha, beta, sinlat,
                 grav, le, d);
        }
        if (d.xt > R(0)) {
          d.xz = fmax_(R(z_w_min), d.xz);                               // mda
          if (d.xz >= R(z_w_max)) dtl_reset(d);
          if (d_conv > R(0) && d.xt > R(0)) {                           // fca
            R t0 = R(2.0) * d.xt / d.xz;
            R t_fcl = t0 * (R(1.0) - d_conv / (R(2.0) * d.xz));
            d.xz = R(2.0) * d.xt / t_fcl;
            if (d.xz >= R(z_w_max)) dtl_reset(d);
          }
          const R dz = fmin_(d.xz, fmax_(d_conv, R(delz)));             // tla
          const R fw = sw_ps_9b(R(delz));
          const R q_warm = fw * nswsfc - f_nsol;
          if (q_warm > R(0)) {
            const R dt_warm = (d.xt + d.xt) / d.xz;
            const R t0c = dt_warm * (R(1.0) - dz / (d.xz + d.xz));
            const R ttop0 = t0c + q_warm * timestep / (rho_w * R(cp_w) * dz);
            const R ttop = ((d.xt + d.xt) / d.xz) * (R(1) - dz / ((d.xz + d.xz)));
            if (ttop > ttop0) {
              const R tem2 = d.xt * (d.xt - dz * ttop0);
              if (tem2 > R(0)) d.xz = (d.xt + m::sqrt_(d.xt * (d.xt - dz * ttop0))) / ttop0;
              else d.xz = R(z_w_max);
              if (d.xz >= R(z_w_max)) dtl_reset(d);
            }
          }
          const R t0 = (d.xt + d.xt) / d.xz;                            // mwa
          if (t0 > R(tw_max)) {
            d.xz = R(2.0) * d.xt / R(tw_max);
            if (d.xz >= R(z_w_max)) dtl_reset(d);
          }
          const R sstc = tref + (d.xt + d.xt) / d.xz - dt_cool;         // mta
          if (sstc > R(sst_max)) {
            const R dta = sstc - R(sst_max);
            const R ta = fmax_(R(0), R(2.0) * d.xt / d.xz - dta);
            if (ta > R(0)) d.xz = R(2.0) * d.xt / ta;
            else d.xz = R(z_w_max);
            if (d.xz >= R(z_w_max)) dtl_reset(d);
          }
        }
        if (fabs(soltim) < R(2.0) * timestep) dtl_reset(d);
      }
      const R dtz = get_dtzm_point(d.xt, d.xz, dt_cool, z_c, zsea1, zsea2);
      tsurf = fmax_(R(c.tgice), tref + dtz);
      if (d.xt > R(0)) {
        w_0 = R(2.0) * (d.xtts - d.xt * d.xzts / d.xz) / d.xz;
        w_d = (R(2.0) * d.xt * d.xzts / (d.xz * d.xz) - w_0) / d.xz;
      } else {
        w_0 = R(0);
        w_d = R(0);
      }
      zm = wind;
    }
    if (wet && !lake) {
      if (flag_guess) {
        if (save) {
          d.xt = d_old.xt; d.xs = d_old.xs; d.xu = d_old.xu; d.xv = d_old.xv; d.xz = d_old.xz;
          d.xtts = d_old.xtts; d.xzts = d_old.xzts;
          zm = zm_old; ifd = ifd_old; tskin = tskin_old; dt_cool = dt_cool_old; z_c = z_c_old;
        }
      } else if (c.nstf_name1 > 1) {
        tskin = tsurf;
      }
    }
    if (c.nstf_name1 > 1 && flag) {
      R qss = fpvs(tskin, tbpvs);
      qss = eps * qss / (IN(I_PS) + epsm1 * qss);
      qsurf = qss;
      evap = elocp * rch * (qss - q0);
      if (c.thsfc_loc) hflx = rch * (tskin - theta1);
      else hflx = rch * (tskin / IN(I_PRSIK1) - theta1);
    }
    if (c.lseaspray && flag) {
      const R t1 = IN(I_T1), prsl1 = IN(I_PRSL1), u1 = IN(I_U1), v1 = IN(I_V1);
      const R alps = R(0.75), bets = R(0.75), gams = R(0.15), ws10cr = R(30.), conlf = R(7.2e-9), consf = R(6.4e-8);
      const R f10m = IN(I_FM10) / IN(I_FM);
      const R u10m = f10m * u1, v10m = f10m * v1;
      R ws10 = m::sqrt_(u10m * u10m + v10m * v10m);
      ws10 = fmax_(ws10, R(1.));
      ws10 = fmin_(ws10, ws10cr);
      R tem = R(.015) * ws10 * ws10;
      const R ru10 = R(1.) - R(.087) * m::log_(R(10.) / tem);
      R qss1 = fpvs(t1, tbpvs);
      qss1 = eps * qss1 / (prsl1 + epsm1 * qss1);
      tem = rd * cp * t1 * t1;
      tem = R(1.) + eps * hvap * hvap * qss1 / tem;
      const R bb1 = R(1.) / tem;
      R evaps = conlf * m::pow_(ws10, R(5.4)) * ru10 * bb1;
      evaps = evaps * rho_a * hvap * (qss1 - q0);
      evap = evap + alps * evaps;
      R hflxs = consf * m::pow_(ws10, R(3.4)) * ru10;
      hflxs = hflxs * rho_a * cp * (tskin - t1);
      const R ptem = alps - gams;
      hflx = hflx + bets * hflxs - ptem * evaps;
    }
    if (flag) {
      const R tem = R(1) / rho_a;
      hflx = hflx * tem * cpinv;
      evap = evap * tem * hvapi;
    }
    ST(S_TSEAL) = double(tskin); ST(S_TSURF_WAT) = double(tsurf);
    ST(S_XT) = double(d.xt); ST(S_XS) = double(d.xs); ST(S_XU) = double(d.xu); ST(S_XV) = double(d.xv);
    ST(S_XZ) = double(d.xz); ST(S_XTTS) = double(d.xtts); ST(S_XZTS) = double(d.xzts);
    ST(S_ZM) = double(zm); ST(S_DT_COOL) = double(dt_cool); ST(S_Z_C) = double(z_c);
    ST(S_C_0) = double(c_0); ST(S_C_D) = double(c_d); ST(S_W_0) = double(w_0); ST(S_W_D) = double(w_d);
    ST(S_D_CONV) = double(d_conv); ST(S_IFD) = double(ifd); ST(S_QRAIN) = double(qrain);
    ST(S_QSURF) = double(qsurf); ST(S_GFLUX) = double(gflux); ST(S_CMM) = double(cmm); ST(S_CHH) = double(chh);
    ST(S_EVAP) = double(evap); ST(S_HFLX) = double(hflx); ST(S_EP) = double(ep);
  }
  // sfc_nst_post (nstf_name1 > 1): tsfc_wat = max(tgice, tref + dtzm) over wet non-lake points
  double dtzm = 0.0;
  if (wet) {
    if (c.nstf_name1 > 1) {
      const R zsea1 = R(0.001) * R(c.nstf_name4), zsea2 = R(0.001) * R(c.nstf_name5);
      const R v = get_dtzm_2d(R(ST(S_XT)), R(ST(S_XZ)), R(ST(S_DT_COOL)), R(ST(S_Z_C)), zsea1, zsea2);
      dtzm = double(v);
      if (!lake) ST(S_TSFC_WAT) = double(fmax_(R(c.tgice), R(ST(S_TREF)) + v));
    }
  }
  if (c.nstf_name1 > 1) ST(S_DTZM) = dtzm;
#undef IN
#undef ST
}

template <typename R>
__device__ __forceinline__ void nsst_pass(const double* const* in, double* const* st, const unsigned char* flags,
                                          const double* tbpvs, double timestep, double solhr, double hvap,
                                          double cp, double eps, double epsm1, double rvrdm1, double rd,
                                          double tgice, double sbc, int kdt, int nstf_name1, int nstf_name4,
                                          int nstf_name5, int lseaspray, int thsfc_loc, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  NsstScalars c{timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc,
                kdt, nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n};
  nsst_point<R>(i, in, st, flags, tbpvs, c);
}

extern "C" __global__ void gfs_nsst_pass_f64(const double* const* __restrict__ in, double* const* __restrict__ st,
                                             const unsigned char* __restrict__ flags,
                                             const double* __restrict__ tbpvs, double timestep, double solhr,
                                             double hvap, double cp, double eps, double epsm1, double rvrdm1,
                                             double rd, double tgice, double sbc, int kdt, int nstf_name1,
                                             int nstf_name4, int nstf_name5, int lseaspray, int thsfc_loc, int n) {
  nsst_pass<double>(in, st, flags, tbpvs, timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc, kdt,
                    nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n);
}

extern "C" __global__ void gfs_nsst_pass_f32(const double* const* __restrict__ in, double* const* __restrict__ st,
                                             const unsigned char* __restrict__ flags,
                                             const double* __restrict__ tbpvs, double timestep, double solhr,
                                             double hvap, double cp, double eps, double epsm1, double rvrdm1,
                                             double rd, double tgice, double sbc, int kdt, int nstf_name1,
                                             int nstf_name4, int nstf_name5, int lseaspray, int thsfc_loc, int n) {
  nsst_pass<float>(in, st, flags, tbpvs, timestep, solhr, hvap, cp, eps, epsm1, rvrdm1, rd, tgice, sbc, kdt,
                   nstf_name1, nstf_name4, nstf_name5, lseaspray, thsfc_loc, n);
}
