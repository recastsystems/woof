// SPDX-License-Identifier: Apache-2.0
// ======================================================================
// adreal_compact.cuh: compact jagged/slab-tape active real for the generated
// TEMPO v3.2.5 tangent-linear and adjoint (gpuwm.ad.tempo_gfs).
//
// Primal semantics are bit-for-bit identical to adreal.cuh (same value v,
// same operation, same operands, same order).  Derivative storage uses:
//   * algebraic pruning (zero partials dropped, pa==1 identity forwarded,
//     repeated parent a==b folded into one unary edge, input leaves 1..nin
//     not written to tape arrays);
//   * 7 compact opcodes packed in the top 3 bits of uint32 tag:
//       0 NEG (4 B), 1 ADD (8 B), 2 SUB (8 B), 3 UNARY (12 B),
//       4 BIN_PA1 (16 B), 5 BIN_PAM1 (16 B), 6 BIN (24 B);
//   * bounds-checked single-pass slab or jagged per-column buffers, followed
//     by GPU backward-liveness dead-node compaction;
//   * opt-in branch/int logging (zero cost & zero memory when log_br==0);
//   * AdHoldScope RAII guard for named regularized (held_precip) mode.
// ======================================================================
#ifndef AD_BLOCK
#define AD_BLOCK 32
#endif

enum : unsigned {
  AD_OP_NEG      = 0u,
  AD_OP_ADD      = 1u,
  AD_OP_SUB      = 2u,
  AD_OP_UNARY    = 3u,
  AD_OP_BIN_PA1  = 4u,
  AD_OP_BIN_PAM1 = 5u,
  AD_OP_BIN      = 6u,
};

struct AdTape {
  unsigned* tag;             // [total_ops] or [T * slab_ops] (null => count-only)
  unsigned* b_buf;           // [total_b]   or [T * slab_b]
  double* p_buf;             // [total_p]   or [T * slab_p]
  const long long* tag_off;  // [T+1] (null => single-pass slab mode if tag!=null)
  const long long* b_off;    // [T+1]
  const long long* p_off;    // [T+1]
  const long long* av_off;   // [T+1]
  const int* order;          // [T] optional execution permutation (null => identity)
  unsigned* br;              // [bwords][T] (null when !log_br)
  int* il;                   // [icap][T]   (null when !log_br)
  int* count;                // [T][6]: N, n_br, n_il, ovf, n_b, n_p
  const unsigned* rbr;       // replay branch bits (null: free run)
  const int* ril;            // replay int log (null: free run)
  long long T;               // columns in tile
  long long bcap;            // branch bit cap per col
  long long icap;            // int log cap per col
  int nin;                   // number of input leaves (1..nin)
  int log_br;                // 1 to log branch/int, 0 to skip
  int slab_ops;              // per-col tag capacity in single-pass slab mode
  int slab_b;                // per-col b_buf capacity in single-pass slab mode
  int slab_p;                // per-col p_buf capacity in single-pass slab mode
  int _pad;
};
__device__ AdTape g_ad;

struct AdThreadState {
  int n;
  int nb;
  int np;
  int br;
  int il;
  int ovf;
  int held;
  int col;
  long long tag_base;
  long long b_base;
  long long p_base;
  int tag_cap;
  int b_cap;
  int p_cap;
};
__shared__ AdThreadState ad_st[AD_BLOCK];

__device__ __forceinline__ int ad_col() { return ad_st[threadIdx.x].col; }

__device__ __forceinline__ bool ad_begin(int ntile) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return false;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  AdThreadState& s = ad_st[threadIdx.x];
  s.n = g_ad.nin + 1;
  s.nb = 0;
  s.np = 0;
  s.br = 0;
  s.il = 0;
  s.ovf = 0;
  s.held = 0;
  s.col = t;
  if (g_ad.tag) {
    if (g_ad.tag_off) {
      s.tag_base = g_ad.tag_off[t];
      s.b_base = g_ad.b_off[t];
      s.p_base = g_ad.p_off[t];
      s.tag_cap = (int)(g_ad.tag_off[t + 1] - s.tag_base);
      s.b_cap = (int)(g_ad.b_off[t + 1] - s.b_base);
      s.p_cap = (int)(g_ad.p_off[t + 1] - s.p_base);
    } else {
      s.tag_base = (long long)t * g_ad.slab_ops;
      s.b_base = (long long)t * g_ad.slab_b;
      s.p_base = (long long)t * g_ad.slab_p;
      s.tag_cap = g_ad.slab_ops;
      s.b_cap = g_ad.slab_b;
      s.p_cap = g_ad.slab_p;
    }
  } else {
    s.tag_base = 0; s.b_base = 0; s.p_base = 0;
    s.tag_cap = 0; s.b_cap = 0; s.p_cap = 0;
  }
  return true;
}

__device__ __forceinline__ void ad_end() {
  const AdThreadState& s = ad_st[threadIdx.x];
  const long long o = (long long)s.col * 6;
  g_ad.count[o + 0] = s.n;
  g_ad.count[o + 1] = s.br;
  g_ad.count[o + 2] = s.il;
  g_ad.count[o + 3] = s.ovf;
  g_ad.count[o + 4] = s.nb;
  g_ad.count[o + 5] = s.np;
}

struct AdHoldScope {
  int prev;
  __device__ __forceinline__ AdHoldScope() {
    prev = ad_st[threadIdx.x].held;
    ad_st[threadIdx.x].held = 1;
  }
  __device__ __forceinline__ ~AdHoldScope() {
    ad_st[threadIdx.x].held = prev;
  }
};

__device__ __noinline__ int ad_push1_slow(int a, double pa) {
  AdThreadState& s = ad_st[threadIdx.x];
  const int n = s.n++;
  const int k = n - g_ad.nin - 1;
  if (pa == -1.0) {
    if (g_ad.tag) {
      if (k < s.tag_cap) g_ad.tag[s.tag_base + k] = (AD_OP_NEG << 29) | (unsigned)a;
      else s.ovf |= 1;
    }
    return n;
  }
  const int ip = s.np++;
  if (g_ad.tag) {
    if (k < s.tag_cap && ip < s.p_cap) {
      g_ad.tag[s.tag_base + k] = (AD_OP_UNARY << 29) | (unsigned)a;
      g_ad.p_buf[s.p_base + ip] = pa;
    } else {
      s.ovf |= 1;
    }
  }
  return n;
}

__device__ __noinline__ int ad_push2_slow(int a, double pa, int b, double pb) {
  AdThreadState& s = ad_st[threadIdx.x];
  const int n = s.n++;
  const int k = n - g_ad.nin - 1;
  const int ib = s.nb++;
  if (pa == 1.0 && pb == 1.0) {
    if (g_ad.tag) {
      if (k < s.tag_cap && ib < s.b_cap) {
        g_ad.tag[s.tag_base + k] = (AD_OP_ADD << 29) | (unsigned)a;
        g_ad.b_buf[s.b_base + ib] = (unsigned)b;
      } else s.ovf |= 1;
    }
    return n;
  }
  if (pa == 1.0 && pb == -1.0) {
    if (g_ad.tag) {
      if (k < s.tag_cap && ib < s.b_cap) {
        g_ad.tag[s.tag_base + k] = (AD_OP_SUB << 29) | (unsigned)a;
        g_ad.b_buf[s.b_base + ib] = (unsigned)b;
      } else s.ovf |= 1;
    }
    return n;
  }
  if (pa == -1.0 && pb == 1.0) {
    if (g_ad.tag) {
      if (k < s.tag_cap && ib < s.b_cap) {
        g_ad.tag[s.tag_base + k] = (AD_OP_SUB << 29) | (unsigned)b;
        g_ad.b_buf[s.b_base + ib] = (unsigned)a;
      } else s.ovf |= 1;
    }
    return n;
  }
  if (pa == 1.0 || pb == 1.0) {
    const int ip = s.np++;
    if (g_ad.tag) {
      if (k < s.tag_cap && ib < s.b_cap && ip < s.p_cap) {
        if (pa == 1.0) {
          g_ad.tag[s.tag_base + k] = (AD_OP_BIN_PA1 << 29) | (unsigned)a;
          g_ad.b_buf[s.b_base + ib] = (unsigned)b;
          g_ad.p_buf[s.p_base + ip] = pb;
        } else {
          g_ad.tag[s.tag_base + k] = (AD_OP_BIN_PA1 << 29) | (unsigned)b;
          g_ad.b_buf[s.b_base + ib] = (unsigned)a;
          g_ad.p_buf[s.p_base + ip] = pa;
        }
      } else s.ovf |= 1;
    }
    return n;
  }
  if (pa == -1.0 || pb == -1.0) {
    const int ip = s.np++;
    if (g_ad.tag) {
      if (k < s.tag_cap && ib < s.b_cap && ip < s.p_cap) {
        if (pa == -1.0) {
          g_ad.tag[s.tag_base + k] = (AD_OP_BIN_PAM1 << 29) | (unsigned)a;
          g_ad.b_buf[s.b_base + ib] = (unsigned)b;
          g_ad.p_buf[s.p_base + ip] = pb;
        } else {
          g_ad.tag[s.tag_base + k] = (AD_OP_BIN_PAM1 << 29) | (unsigned)b;
          g_ad.b_buf[s.b_base + ib] = (unsigned)a;
          g_ad.p_buf[s.p_base + ip] = pa;
        }
      } else s.ovf |= 1;
    }
    return n;
  }
  const int ip = s.np;
  s.np = ip + 2;
  if (g_ad.tag) {
    if (k < s.tag_cap && ib < s.b_cap && ip + 1 < s.p_cap) {
      g_ad.tag[s.tag_base + k] = (AD_OP_BIN << 29) | (unsigned)a;
      g_ad.b_buf[s.b_base + ib] = (unsigned)b;
      g_ad.p_buf[s.p_base + ip] = pa;
      g_ad.p_buf[s.p_base + ip + 1] = pb;
    } else s.ovf |= 1;
  }
  return n;
}

__device__ __forceinline__ int ad_node1(int a, double pa) {
  if (!a || ad_st[threadIdx.x].held || pa == 0.0) return 0;
  if (pa == 1.0) return a;
  return ad_push1_slow(a, pa);
}

__device__ __forceinline__ int ad_node2(int a, double pa, int b, double pb) {
  if (ad_st[threadIdx.x].held) return 0;
  const bool ha = (a != 0) && (pa != 0.0);
  const bool hb = (b != 0) && (pb != 0.0);
  if (!ha) return hb ? (pb == 1.0 ? b : ad_push1_slow(b, pb)) : 0;
  if (!hb) return pa == 1.0 ? a : ad_push1_slow(a, pa);
  if (a == b) {
    const double p = pa + pb;
    if (p == 0.0) return 0;
    if (p == 1.0) return a;
    return ad_push1_slow(a, p);
  }
  return ad_push2_slow(a, pa, b, pb);
}

__device__ __noinline__ bool ad_bit_slow(bool r) {
  AdThreadState& s = ad_st[threadIdx.x];
  const int n = s.br++;
  if (n < g_ad.bcap) {
    const long long o = (long long)(n >> 5) * g_ad.T + s.col;
    if (g_ad.rbr) r = (g_ad.rbr[o] >> (n & 31)) & 1u;
    if (g_ad.br && r) g_ad.br[o] |= 1u << (n & 31);
  } else if (g_ad.bcap > 0) {
    s.ovf |= 2;
  }
  return r;
}

__device__ __noinline__ long long ad_int_slow(long long v) {
  AdThreadState& s = ad_st[threadIdx.x];
  const int n = s.il++;
  if (n < g_ad.icap) {
    const long long o = (long long)n * g_ad.T + s.col;
    if (g_ad.ril) v = g_ad.ril[o];
    if (g_ad.il) g_ad.il[o] = (int)v;
  } else if (g_ad.icap > 0) {
    s.ovf |= 4;
  }
  return v;
}

__device__ __forceinline__ bool ad_bit(bool r) {
  if (!g_ad.log_br && !g_ad.rbr) return r;
  return ad_bit_slow(r);
}

__device__ __forceinline__ long long ad_int(long long v) {
  if (!g_ad.log_br && !g_ad.ril) return v;
  return ad_int_slow(v);
}

// ---------------------------------------------------------------- traits
namespace adr {
template<class T> struct ad_arith { static const bool value = false; };
template<> struct ad_arith<float> { static const bool value = true; };
template<> struct ad_arith<double> { static const bool value = true; };
template<> struct ad_arith<int> { static const bool value = true; };
template<> struct ad_arith<unsigned> { static const bool value = true; };
template<> struct ad_arith<long> { static const bool value = true; };
template<> struct ad_arith<unsigned long> { static const bool value = true; };
template<> struct ad_arith<long long> { static const bool value = true; };
template<> struct ad_arith<unsigned long long> { static const bool value = true; };
template<> struct ad_arith<short> { static const bool value = true; };
template<bool B, class T = void> struct ad_if {};
template<class T> struct ad_if<true, T> { typedef T type; };
template<class T> T ad_val();

template<class T> struct AR {
  T v; int i;
  AR() = default;
  __device__ __forceinline__ AR(T x) : v(x), i(0) {}
  template<class S, class = typename ad_if<ad_arith<S>::value>::type>
  __device__ __forceinline__ AR(S x) : v((T)x), i(0) {}
  template<class U> __device__ __forceinline__ AR(const AR<U>& o) : v((T)o.v), i(o.i) {}
  __device__ __forceinline__ explicit operator int() const { return (int)ad_int((int)v); }
  __device__ __forceinline__ explicit operator long long() const { return (long long)ad_int((long long)v); }
  __device__ __forceinline__ explicit operator long() const { return (long)ad_int((long)v); }
  __device__ __forceinline__ explicit operator unsigned() const { return (unsigned)ad_int((unsigned)v); }
  __device__ __forceinline__ explicit operator bool() const { return ad_bit((bool)v); }
};
template<class T> struct ad_is_ar { static const bool value = false; };
template<class T> struct ad_is_ar<AR<T> > { static const bool value = true; };
template<class T> __device__ __forceinline__ AR<T> ad_mk(T v, int i) { AR<T> z; z.v = v; z.i = i; return z; }

// ---------------------------------------------------------------- arithmetic
#define AD_BIN(OP, PA, PB)                                                                         \
template<class A, class B> __device__ __forceinline__ AR<decltype(ad_val<A>() OP ad_val<B>())>    \
operator OP(const AR<A>& x, const AR<B>& y) {                                                      \
  const double xa = (double)x.v, yb = (double)y.v; (void)xa; (void)yb;                             \
  return ad_mk(x.v OP y.v, ad_node2(x.i, (PA), y.i, (PB))); }                                      \
template<class A, class S, class = typename ad_if<ad_arith<S>::value>::type>                       \
__device__ __forceinline__ AR<decltype(ad_val<A>() OP ad_val<S>())> operator OP(const AR<A>& x, S y) { \
  const double xa = (double)x.v, yb = (double)y; (void)xa; (void)yb;                               \
  return ad_mk(x.v OP y, ad_node1(x.i, (PA))); }                                                   \
template<class S, class B, class = typename ad_if<ad_arith<S>::value>::type>                       \
__device__ __forceinline__ AR<decltype(ad_val<S>() OP ad_val<B>())> operator OP(S x, const AR<B>& y) { \
  const double xa = (double)x, yb = (double)y.v; (void)xa; (void)yb;                               \
  return ad_mk(x OP y.v, ad_node1(y.i, (PB))); }
AD_BIN(+, 1.0, 1.0)
AD_BIN(-, 1.0, -1.0)
AD_BIN(*, yb, xa)
AD_BIN(/, 1.0 / yb, -xa / (yb * yb))
#undef AD_BIN

template<class A> __device__ __forceinline__ AR<A> operator-(const AR<A>& x) { return ad_mk((A)(-x.v), ad_node1(x.i, -1.0)); }
template<class A> __device__ __forceinline__ AR<A> operator+(const AR<A>& x) { return x; }

#define AD_CMP(OP)                                                                                 \
template<class A, class B> __device__ __forceinline__ bool operator OP(const AR<A>& x, const AR<B>& y) { \
  return ad_bit(x.v OP y.v); }                                                                     \
template<class A, class S, class = typename ad_if<ad_arith<S>::value>::type>                       \
__device__ __forceinline__ bool operator OP(const AR<A>& x, S y) { return ad_bit(x.v OP y); }      \
template<class S, class B, class = typename ad_if<ad_arith<S>::value>::type>                       \
__device__ __forceinline__ bool operator OP(S x, const AR<B>& y) { return ad_bit(x OP y.v); }
AD_CMP(<) AD_CMP(>) AD_CMP(<=) AD_CMP(>=) AD_CMP(==) AD_CMP(!=)
#undef AD_CMP

#define AD_CAS(OP)                                                                                 \
template<class A, class Y> __device__ __forceinline__ AR<A>& operator OP##=(AR<A>& x, const Y& y) { \
  x = AR<A>(x OP y); return x; }
AD_CAS(+) AD_CAS(-) AD_CAS(*) AD_CAS(/)
#undef AD_CAS

#define AD_RN2(NAME, T, OP)                                                                        \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x, const AR<T>& y) { return AR<T>(x OP y); }    \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x, T y) { return AR<T>(x OP y); }               \
__device__ __forceinline__ AR<T> NAME(T x, const AR<T>& y) { return AR<T>(x OP y); }
AD_RN2(__fadd_rn, float, +) AD_RN2(__fsub_rn, float, -) AD_RN2(__fmul_rn, float, *) AD_RN2(__fdiv_rn, float, /)
AD_RN2(__dadd_rn, double, +) AD_RN2(__dsub_rn, double, -) AD_RN2(__dmul_rn, double, *) AD_RN2(__ddiv_rn, double, /)
#undef AD_RN2
template<class T> __device__ __forceinline__ AR<T> ad_fma3(T z, const AR<T>& a, const AR<T>& b, const AR<T>& c) {
  const int m = ad_node2(a.i, (double)b.v, b.i, (double)a.v);
  return ad_mk(z, ad_node2(m, 1.0, c.i, 1.0));
}
__device__ __forceinline__ AR<float> __fmaf_rn(const AR<float>& a, const AR<float>& b, const AR<float>& c) {
  return ad_fma3(::__fmaf_rn(a.v, b.v, c.v), a, b, c); }
__device__ __forceinline__ AR<double> __fma_rn(const AR<double>& a, const AR<double>& b, const AR<double>& c) {
  return ad_fma3(::__fma_rn(a.v, b.v, c.v), a, b, c); }

// ---------------------------------------------------------------- unary maths
#define AD_UN(NAME, T, PRIMAL, DERIV)                                                              \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x) {                                            \
  const T z = ::PRIMAL(x.v); const double xd = (double)x.v, zd = (double)z; (void)xd; (void)zd;    \
  return ad_mk(z, x.i ? ad_node1(x.i, (DERIV)) : 0); }

__device__ __forceinline__ double ad_dsqrt(double x, double z) { return x > 0.0 ? 0.5 / z : 0.0; }
__device__ __noinline__ double ad_digamma(double x) {
  double r = 0.0;
  if (x <= 0.0 && x == ::floor(x)) return 0.0;
  if (x < 0.0) { r = -3.14159265358979323846 / ::tan(3.14159265358979323846 * x); x = 1.0 - x; }
  while (x < 6.0) { r -= 1.0 / x; x += 1.0; }
  const double f = 1.0 / (x * x);
  return r + ::log(x) - 0.5 / x - f * (1.0 / 12 - f * (1.0 / 120 - f * (1.0 / 252 - f * (1.0 / 240 - f * (1.0 / 132)))));
}
AD_UN(sqrtf, float, sqrtf, ad_dsqrt(xd, ::sqrt(xd)))
AD_UN(sqrt, float, sqrtf, ad_dsqrt(xd, ::sqrt(xd)))
AD_UN(sqrt, double, sqrt, ad_dsqrt(xd, zd))
AD_UN(__fsqrt_rn, float, __fsqrt_rn, ad_dsqrt(xd, ::sqrt(xd)))
AD_UN(__dsqrt_rn, double, __dsqrt_rn, ad_dsqrt(xd, zd))
AD_UN(thompson_aa_expf, float, thompson_aa_expf, ::exp(xd))
AD_UN(thompson_aa_exp, double, thompson_aa_exp, ::exp(xd))
AD_UN(thompson_aa_logf, float, thompson_aa_logf, 1.0 / xd)
AD_UN(thompson_aa_log, double, thompson_aa_log, 1.0 / xd)
AD_UN(thompson_aa_log10f, float, thompson_aa_log10f, 1.0 / (xd * 2.302585092994045684))
AD_UN(thompson_aa_log10, double, thompson_aa_log10, 1.0 / (xd * 2.302585092994045684))
AD_UN(ubm_log10f, float, ubm_log10f, 1.0 / (xd * 2.302585092994045684))
AD_UN(gfk_exp, float, gfk_exp, ::exp(xd))
AD_UN(gfk_log, float, gfk_log, 1.0 / xd)
AD_UN(exp, double, exp, ::exp(xd))
AD_UN(expf, float, expf, ::exp(xd))
AD_UN(log, double, log, 1.0 / xd)
AD_UN(logf, float, logf, 1.0 / xd)
AD_UN(log10, double, log10, 1.0 / (xd * 2.302585092994045684))
AD_UN(sin, double, sin, ::cos(xd))
AD_UN(cos, double, cos, -::sin(xd))
AD_UN(glibc_cosf, float, glibc_cosf, -::sin(xd))
AD_UN(glibc_sinf, float, glibc_sinf, ::cos(xd))
AD_UN(atan, double, atan, 1.0 / (1.0 + xd * xd))
AD_UN(atanf, float, atanf, 1.0 / (1.0 + xd * xd))
AD_UN(tgammaf, float, tgammaf, ::tgamma(xd) * ad_digamma(xd))
AD_UN(tgamma, double, tgamma, ::tgamma(xd) * ad_digamma(xd))
AD_UN(gfk_tgamma, float, gfk_tgamma, ::tgamma(xd) * ad_digamma(xd))
AD_UN(fabs, double, fabs, ::signbit(xd) ? -1.0 : 1.0)
AD_UN(fabs, float, fabsf, ::signbit(xd) ? -1.0 : 1.0)
AD_UN(fabsf, float, fabsf, ::signbit(xd) ? -1.0 : 1.0)
AD_UN(floor, double, floor, 0.0)
AD_UN(floorf, float, floorf, 0.0)
AD_UN(floor, float, floorf, 0.0)
AD_UN(ceil, double, ceil, 0.0)
AD_UN(ceilf, float, ceilf, 0.0)
#undef AD_UN

__device__ __forceinline__ long lroundf(const AR<float>& x) { return (long)ad_int(::lroundf(x.v)); }
__device__ __forceinline__ long lround(const AR<double>& x) { return (long)ad_int(::lround(x.v)); }
__device__ __forceinline__ bool isnan(const AR<float>& x) { return ad_bit(::isnan(x.v)); }
__device__ __forceinline__ bool isnan(const AR<double>& x) { return ad_bit(::isnan(x.v)); }
__device__ __forceinline__ bool isinf(const AR<float>& x) { return ad_bit(::isinf(x.v)); }
__device__ __forceinline__ bool isinf(const AR<double>& x) { return ad_bit(::isinf(x.v)); }
__device__ __forceinline__ bool signbit(const AR<float>& x) { return ad_bit(::signbit(x.v)); }
__device__ __forceinline__ bool signbit(const AR<double>& x) { return ad_bit(::signbit(x.v)); }

template<class T> __device__ __forceinline__ AR<T> ad_copysign(const AR<T>& a, const AR<T>& b) {
  const T z = ::copysign(a.v, b.v);
  const double s = (::signbit(a.v) != ::signbit(b.v)) ? -1.0 : 1.0;
  return ad_mk(z, ad_node1(a.i, s));
}
__device__ __forceinline__ AR<double> copysign(const AR<double>& a, const AR<double>& b) { return ad_copysign(a, b); }
__device__ __forceinline__ AR<float> copysign(const AR<float>& a, const AR<float>& b) { return ad_copysign(a, b); }
__device__ __forceinline__ AR<float> copysignf(const AR<float>& a, const AR<float>& b) { return ad_copysign(a, b); }

// ---------------------------------------------------------------- binary maths
template<class T> __device__ __forceinline__ AR<T> ad_pow_out(T z, const AR<T>& x, const AR<T>& y) {
  if ((!x.i && !y.i) || ad_st[threadIdx.x].held) return ad_mk(z, 0);
  const double xv = (double)x.v, yv = (double)y.v, zv = (double)z;
  const double px = x.i ? ((yv == 0.0) ? 0.0 : (xv != 0.0 ? yv * ::pow(xv, yv - 1.0) : (yv == 1.0 ? 1.0 : 0.0))) : 0.0;
  const double py = y.i ? ((xv > 0.0) ? zv * ::log(xv) : 0.0) : 0.0;
  return ad_mk(z, ad_node2(x.i, px, y.i, py));
}
#define AD_POW(NAME, T)                                                                            \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x, const AR<T>& y) { return ad_pow_out(::NAME(x.v, y.v), x, y); } \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x, T y) { return ad_pow_out(::NAME(x.v, y), x, AR<T>(y)); } \
__device__ __forceinline__ AR<T> NAME(T x, const AR<T>& y) { return ad_pow_out(::NAME(x, y.v), AR<T>(x), y); }
AD_POW(thompson_aa_powf, float)
AD_POW(thompson_aa_pow, double)
AD_POW(gfk_pow, float)
AD_POW(pow, double)
AD_POW(powf, float)
#undef AD_POW

template<class T> __device__ __forceinline__ AR<T> ad_hypot_out(T z, const AR<T>& x, const AR<T>& y) {
  const double h = (double)z;
  const double px = h > 0.0 ? (double)x.v / h : 0.0, py = h > 0.0 ? (double)y.v / h : 0.0;
  return ad_mk(z, ad_node2(x.i, px, y.i, py));
}
__device__ __forceinline__ AR<double> thompson_aa_hypot(const AR<double>& x, const AR<double>& y) {
  return ad_hypot_out(::thompson_aa_hypot(x.v, y.v), x, y); }
template<class T> __device__ __forceinline__ AR<T> ad_atan2_out(T z, const AR<T>& y, const AR<T>& x) {
  const double xd = (double)x.v, yd = (double)y.v, r = xd * xd + yd * yd;
  return ad_mk(z, ad_node2(y.i, r > 0.0 ? xd / r : 0.0, x.i, r > 0.0 ? -yd / r : 0.0));
}
__device__ __forceinline__ AR<double> atan2(const AR<double>& y, const AR<double>& x) { return ad_atan2_out(::atan2(y.v, x.v), y, x); }
__device__ __forceinline__ AR<double> thompson_aa_atan2(const AR<double>& y, const AR<double>& x) {
  return ad_atan2_out(::thompson_aa_atan2(y.v, x.v), y, x); }

#define AD_MM(NAME, T, PRIMAL, CMP)                                                                \
__device__ __forceinline__ AR<T> NAME(const AR<T>& x, const AR<T>& y) {                            \
  T z = ::PRIMAL(x.v, y.v); const bool r0 = (x.v CMP y.v) || ::isnan(y.v); const bool r = ad_bit(r0); \
  if (r != r0) z = r ? x.v : y.v;                                                                  \
  return ad_mk(z, r ? x.i : y.i); }
AD_MM(fminf, float, fminf, <=) AD_MM(fmaxf, float, fmaxf, >=)
AD_MM(fmin, double, fmin, <=) AD_MM(fmax, double, fmax, >=)
#undef AD_MM
} // namespace adr
using adr::AR;
using adr::ad_mk;
