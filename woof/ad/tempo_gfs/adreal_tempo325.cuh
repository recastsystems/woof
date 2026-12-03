// SPDX-License-Identifier: Apache-2.0
// adreal_tempo325.cuh: the engine TEMPO v3.2.5 device libm wrappers on active values (gpuwm.ad.tempo_gfs).
// Each primal is the forward's own wrapper (tempo_exp / tempo_log / tempo_pow / tempo_log10: the glibc-exact
// binary64 functions of kernels/glibc_flt64.cuh) on the primal operand, so the recorded primal is the
// forward's word for word; each partial is the analytic derivative evaluated in binary64.  trunc is a
// step function: its value is the forward's, its derivative zero (and Fortran NINT's integer goes through
// the integer log, as every conversion to an integer does).
namespace adr {
__device__ __forceinline__ AR<double> tempo_exp(const AR<double>& x) {
  const double z = ::tempo_exp(x.v);
  return ad_mk(z, x.i ? ad_node1(x.i, z) : 0);
}
__device__ __forceinline__ AR<double> tempo_log(const AR<double>& x) {
  const double z = ::tempo_log(x.v);
  return ad_mk(z, x.i ? ad_node1(x.i, 1.0 / x.v) : 0);
}
__device__ __forceinline__ AR<double> tempo_log10(const AR<double>& x) {
  const double z = ::tempo_log10(x.v);
  return ad_mk(z, x.i ? ad_node1(x.i, 1.0 / (x.v * 2.302585092994045684)) : 0);
}
__device__ __forceinline__ AR<double> tempo_pow(const AR<double>& x, const AR<double>& y) {
  return ad_pow_out(::tempo_pow(x.v, y.v), x, y);
}
__device__ __forceinline__ AR<double> tempo_pow(const AR<double>& x, double y) {
  return ad_pow_out(::tempo_pow(x.v, y), x, AR<double>(y));
}
__device__ __forceinline__ AR<double> tempo_pow(double x, const AR<double>& y) {
  return ad_pow_out(::tempo_pow(x, y.v), AR<double>(x), y);
}
__device__ __forceinline__ AR<double> trunc(const AR<double>& x) { return ad_mk(::trunc(x.v), 0); }
__device__ __forceinline__ AR<double> hypot(const AR<double>& x, const AR<double>& y) {
  return ad_hypot_out(::hypot(x.v, y.v), x, y);
}
} // namespace adr
