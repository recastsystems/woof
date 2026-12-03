// SPDX-License-Identifier: Apache-2.0
// The direct-beam terms of the shortwave two-stream (sw_2stream of gpuwm/core/kernels/gfs_rrtmgp.cu) near k mu0 = 1.
//
// The forward writes a layer's direct reflectance and transmittance as a bracket over 1 - (k mu0)^2. The bracket
// holds the factor 1 - k mu0, so the quotient is finite at k mu0 = 1, but there the forward forms it as a
// difference of nearly equal numbers over a small one: its value carries rounding of relative size
// eps / |1 - k mu0|, and a derivative taken through the same operations carries eps / (1 - k mu0)^2 (1.5 per cent
// of the word at 1e-7 from the point: about one layer and g-point in 2,048 real columns).
//
// Here the same two terms are written with the factor divided out,
//     Rdir =  w0 RT [ (alpha2 + k gamma3) (1 - e2) - 2 (k gamma3 - alpha2 x) e1 D ] / (1 + x)
//     Tdir = -w0 RT [ (alpha1 - k gamma4) (e1 - e2 Tn) + (1 + x) (alpha1 + k gamma4) D ] / (1 + x)
//     x = k mu0,   D = (Tn - e1) / (1 - x) = -(tau / mu0) e1 (exp(u) - 1) / u,   u = tau (k - 1 / mu0)
// which is an identity in tau, ssa, g and mu0 (tests/_gfsv17_sw_beam_reference.py evaluates both in 60 digits), and
// differentiated by a forward-mode number with four partials (tau, ssa, g, mu0).
//
// The twin keeps the forward's own VALUE of Rdir and Tdir. Where |1 - k mu0| < GFS_SW_BEAM_NEAR it takes their
// partials from this form; elsewhere the forward's operations are differentiated as everywhere else. The
// tangent-linear and the reverse read the same eight numbers, so one is the transpose of the other there.
#pragma once

#define GFS_SW_BEAM_NEAR 0.015625   /* 1/64: beyond it the forward's own operations lose under 1e-12 */

namespace gsb {

struct J {                                   // a value and its partials by (tau, ssa, g, mu0)
  double v; double d[4];
  __device__ __forceinline__ J() : v(0.0) { d[0] = d[1] = d[2] = d[3] = 0.0; }
  __device__ __forceinline__ J(double c) : v(c) { d[0] = d[1] = d[2] = d[3] = 0.0; }
};
__device__ __forceinline__ J var(double x, int i) { J r(x); r.d[i] = 1.0; return r; }
__device__ __forceinline__ J operator-(const J& a) { J r(-a.v); for (int i = 0; i < 4; ++i) r.d[i] = -a.d[i]; return r; }
__device__ __forceinline__ J operator+(const J& a, const J& b) {
  J r(a.v + b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] + b.d[i]; return r;
}
__device__ __forceinline__ J operator-(const J& a, const J& b) {
  J r(a.v - b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] - b.d[i]; return r;
}
__device__ __forceinline__ J operator*(const J& a, const J& b) {
  J r(a.v * b.v); for (int i = 0; i < 4; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r;
}
__device__ __forceinline__ J operator/(const J& a, const J& b) {
  const double q = a.v / b.v;
  J r(q); for (int i = 0; i < 4; ++i) r.d[i] = (a.d[i] - q * b.d[i]) / b.v; return r;
}
__device__ __forceinline__ J chain(double f, double df, const J& a) {
  J r(f); for (int i = 0; i < 4; ++i) r.d[i] = df * a.d[i]; return r;
}
__device__ __forceinline__ J sqrt(const J& a) { const double s = ::sqrt(a.v); return chain(s, 0.5 / s, a); }
__device__ __forceinline__ J exp(const J& a) { const double e = ::exp(a.v); return chain(e, e, a); }
__device__ __forceinline__ J expm1(const J& a) { return chain(::expm1(a.v), ::exp(a.v), a); }
// (exp(u) - 1) / u and its slope, with no 0 / 0 at u = 0: the series inside |u| < 1/2, the closed forms outside
__device__ __forceinline__ J exprel(const J& a) {
  const double u = a.v;
  double f = 0.0, df = 0.0;
  if (::fabs(u) < 0.5) {
    double t = 1.0;                                            // u^n / n!
    for (int n = 0; n < 22; ++n) { f += t / (double)(n + 1); df += t / (double)(n + 2); t *= u / (double)(n + 1); }
  } else {
    f = ::expm1(u) / u;
    df = (::exp(u) - f) / u;
  }
  return chain(f, df, a);
}

__device__ __forceinline__ bool near(double k_mu) { return ::fabs(1.0 - k_mu) < GFS_SW_BEAM_NEAR; }

// Rdir and Tdir of one layer before the forward's two limits, with their partials by (tau, ssa, g, mu).
// mu is the forward's dmax(min_mu0, mu0).
__device__ __noinline__ void beam(double tau, double ssa, double g, double mu_, J& Rdir, J& Tdir) {
  const double min_k = 1.e4 * 2.220446049250313e-16;
  const J ts = var(tau, 0), w0 = var(ssa, 1), gs = var(g, 2), mu = var(mu_, 3);
  const J gamma1 = (8.0 - w0 * (5.0 + 3.0 * gs)) * 0.25;
  const J gamma2 = 3.0 * (w0 * (1.0 - gs)) * 0.25;
  const J g12 = (gamma1 - gamma2) * (gamma1 + gamma2);
  const J k = sqrt(g12.v > min_k ? g12 : J(min_k));
  const J w = ts * k;
  const J e1 = exp(-w);
  const J e2 = e1 * e1;
  const J om2 = -expm1(-2.0 * w);                               // 1 - e2
  const J x = k * mu;
  const J q = w0 / (k * (1.0 + e2) + gamma1 * om2) / (1.0 + x);
  const J gamma3 = (2.0 - 3.0 * mu * gs) * 0.25;
  const J gamma4 = 1.0 - gamma3;
  const J alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
  const J alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
  const J kg3 = k * gamma3, kg4 = k * gamma4;
  const J b = ts / mu;
  const J Tn = exp(-b);
  const J u = w - b;                                            // -(tau / mu) (1 - x)
  const J D = (u.v <= 0.0) ? -(b * e1 * exprel(u)) : -(b * Tn * exprel(-u));   // (Tn - e1) / (1 - x)
  const J S = -(e1 * expm1(-(w + b)));                          // e1 - e2 Tn
  Rdir = q * ((alpha2 + kg3) * om2 - 2.0 * (kg3 - alpha2 * x) * e1 * D);
  Tdir = -(q * ((alpha1 - kg4) * S + (1.0 + x) * (alpha1 + kg4) * D));
}

}  // namespace gsb

#ifdef GFS_SW_BEAM_TL
// tangent-linear twin: the forward's values stay; near the point the tangents are the form's
__device__ __forceinline__ void gfs_sw_beam(const ad::Dual<double>& ts, const ad::Dual<double>& w0,
                                            const ad::Dual<double>& gs, const ad::Dual<double>& mu,
                                            const ad::Dual<double>& k_mu, ad::Dual<double>& Rdir,
                                            ad::Dual<double>& Tdir) {
  if (!gsb::near(k_mu.v)) return;
  gsb::J r, t;
  gsb::beam(ts.v, w0.v, gs.v, mu.v, r, t);
  Rdir.d = r.d[0] * ts.d + r.d[1] * w0.d + r.d[2] * gs.d + r.d[3] * mu.d;
  Tdir.d = t.d[0] * ts.d + t.d[1] * w0.d + t.d[2] * gs.d + t.d[3] * mu.d;
}
#endif

#ifdef GFS_SW_BEAM_AD
// taped twin: the forward's values stay; near the point the nodes of Rdir and Tdir hold the form's partials
__device__ __forceinline__ void gfs_sw_beam(const gad::AV& ts, const gad::AV& w0, const gad::AV& gs,
                                            const gad::AV& mu, const gad::AV& k_mu, gad::AV& Rdir, gad::AV& Tdir) {
  if (!gsb::near(k_mu.v)) return;
  gsb::J r, t;
  gsb::beam(ts.v, w0.v, gs.v, mu.v, r, t);
  Rdir = gad::AV(Rdir.v, gad::push(gad::push(ts.i, r.d[0], w0.i, r.d[1]), 1.0, gad::push(gs.i, r.d[2], mu.i, r.d[3]), 1.0));
  Tdir = gad::AV(Tdir.v, gad::push(gad::push(ts.i, t.d[0], w0.i, t.d[1]), 1.0, gad::push(gs.i, t.d[2], mu.i, t.d[3]), 1.0));
}
#endif
