// Pure-FP32 Dekker df32 tangent-linear vocabulary for generated SA-TKE-EDMF GFS v17 column (0 .f64 PTX ops).
#pragma once

namespace sm_tl_f32 {

struct alignas(16) SMDualF32 {
    df32 v;
    df32 d;

    __device__ __forceinline__ SMDualF32() : v(0.0f), d(0.0f) {}
    __device__ __forceinline__ SMDualF32(df32 val) : v(val), d(0.0f) {}
    __device__ __forceinline__ SMDualF32(float val) : v(val), d(0.0f) {}
    __device__ __forceinline__ SMDualF32(int val) : v(val), d(0.0f) {}
    __device__ __forceinline__ SMDualF32(df32 val, df32 der) : v(val), d(der) {}

    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(v); }
    __device__ __forceinline__ explicit operator bool() const { return static_cast<bool>(v); }

    __device__ __forceinline__ SMDualF32 operator+() const { return *this; }
    __device__ __forceinline__ SMDualF32 operator-() const { return SMDualF32(-v, -d); }
};

using ad_t = SMDualF32;

__device__ __forceinline__ bool operator==(const ad_t& a, const ad_t& b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(const ad_t& a, const ad_t& b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<(const ad_t& a, const ad_t& b)  { return a.v < b.v; }
__device__ __forceinline__ bool operator<=(const ad_t& a, const ad_t& b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>(const ad_t& a, const ad_t& b)  { return a.v > b.v; }
__device__ __forceinline__ bool operator>=(const ad_t& a, const ad_t& b) { return a.v >= b.v; }
#define SMTL_MIX_CMP(T) \
  __device__ __forceinline__ bool operator==(const ad_t& a, T b) { return a.v == b; } \
  __device__ __forceinline__ bool operator!=(const ad_t& a, T b) { return a.v != b; } \
  __device__ __forceinline__ bool operator<(const ad_t& a, T b)  { return a.v < b; } \
  __device__ __forceinline__ bool operator<=(const ad_t& a, T b) { return a.v <= b; } \
  __device__ __forceinline__ bool operator>(const ad_t& a, T b)  { return a.v > b; } \
  __device__ __forceinline__ bool operator>=(const ad_t& a, T b) { return a.v >= b; } \
  __device__ __forceinline__ bool operator==(T a, const ad_t& b) { return a == b.v; } \
  __device__ __forceinline__ bool operator!=(T a, const ad_t& b) { return a != b.v; } \
  __device__ __forceinline__ bool operator<(T a, const ad_t& b)  { return a < b.v; } \
  __device__ __forceinline__ bool operator<=(T a, const ad_t& b) { return a <= b.v; } \
  __device__ __forceinline__ bool operator>(T a, const ad_t& b)  { return a > b.v; } \
  __device__ __forceinline__ bool operator>=(T a, const ad_t& b) { return a >= b.v; }
SMTL_MIX_CMP(df32)
SMTL_MIX_CMP(float)
SMTL_MIX_CMP(int)
#undef SMTL_MIX_CMP

constexpr df32 sm_g     = df_c(gfs_physcons::con_g);
constexpr df32 sm_rd    = df_c(gfs_physcons::con_rd);
constexpr df32 sm_cp    = df_c(gfs_physcons::con_cp);
constexpr df32 sm_rv    = df_c(gfs_physcons::con_rv);
constexpr df32 sm_hvap  = df_c(gfs_physcons::con_hvap);
constexpr df32 sm_hfus  = df_c(gfs_physcons::con_hfus);
constexpr df32 sm_eps   = df_c(gfs_physcons::con_eps);
constexpr df32 sm_epsm1 = df_c(gfs_physcons::con_epsm1);
constexpr df32 sm_fvirt = df_c(gfs_physcons::con_fvirt);

__device__ __forceinline__ ad_t sm_add(const ad_t& a, const ad_t& b) { return ad_t(a.v + b.v, a.d + b.d); }
__device__ __forceinline__ ad_t sm_sub(const ad_t& a, const ad_t& b) { return ad_t(a.v - b.v, a.d - b.d); }
__device__ __forceinline__ ad_t sm_mul(const ad_t& a, const ad_t& b) { return ad_t(a.v * b.v, a.d * b.v + a.v * b.d); }
__device__ __forceinline__ ad_t sm_div(const ad_t& a, const ad_t& b) {
    df32 q = a.v / b.v;
    df32 inv_b = df32(1.0f) / b.v;
    return ad_t(q, a.d * inv_b + ((-q) * inv_b) * b.d);
}
__device__ __forceinline__ ad_t sm_sqrt(const ad_t& a) {
    df32 v = df_sqrt(a.v);
    df32 w = (v > 0.0f) ? (df32(0.5f) / v) : df32(0.0f);
    return ad_t(v, w * a.d);
}
__device__ __forceinline__ ad_t sm_exp(const ad_t& a) {
    df32 v = df_exp(a.v);
    return ad_t(v, v * a.d);
}
__device__ __forceinline__ ad_t sm_log(const ad_t& a) {
    df32 v = df_log(a.v);
    df32 w = (a.v > 0.0f) ? (df32(1.0f) / a.v) : df32(0.0f);
    return ad_t(v, w * a.d);
}
__device__ __forceinline__ ad_t sm_pow(const ad_t& a, const ad_t& b) {
    df32 v = df_pow(a.v, b.v);
    df32 da(0.0f);
    if (b.v != 0.0f) {
        if (a.v != 0.0f) da = (b.v * v) / a.v;
        else if (b.v == 1.0f) da = df32(1.0f);
    }
    df32 db = (b.d != 0.0f && a.v > 0.0f) ? (v * df_log(a.v)) : df32(0.0f);
    return ad_t(v, da * a.d + db * b.d);
}
__device__ __forceinline__ ad_t sm_abs(const ad_t& a) {
    df32 v = df_fabs(a.v);
    df32 w = (a.v > 0.0f) ? df32(1.0f) : ((a.v < 0.0f) ? df32(-1.0f) : df32(0.0f));
    return ad_t(v, w * a.d);
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_max(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta > tb || ta != ta) ? ta : tb;
}
template<class T, class A, class B>
__device__ __forceinline__ T sm_min(const A& a, const B& b) {
    T ta(a); T tb(b);
    return (ta < tb || ta != ta) ? ta : tb;
}
template<class T>
__device__ __forceinline__ T sm_powi(T x, int m) {
    if (m == 0) return T(df32(1.0f));
    if (m == 1) return x;
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    df32 base = x.v;
    df32 ym1(1.0f);
    unsigned int k = n - 1u;
    df32 bx = base;
    while (k) {
        if (k & 1u) ym1 = ym1 * bx;
        bx = bx * bx;
        k >>= 1;
    }
    df32 y = ym1 * base;
    if (m < 0) {
        df32 inv_y = df32(1.0f) / y;
        df32 deriv = df32(m) * (inv_y / base);
        return T(inv_y, deriv * x.d);
    }
    df32 deriv = df32(m) * ym1;
    return T(y, deriv * x.d);
}
__device__ __forceinline__ ad_t sm_fpvs(const ad_t& t, const uint64_t* table) {
    df32 xj_raw = df32(-8999.0f) + df32(50.0f) * t.v;
    bool in_range = (xj_raw > 1.0f && xj_raw < 7501.0f);
    df32 xj = (xj_raw > 1.0f || df_isnan(xj_raw)) ? xj_raw : df32(1.0f);
    xj = (xj < 7501.0f || df_isnan(xj)) ? xj : df32(7501.0f);
    df32 xj_c = (xj < 7500.0f || df_isnan(xj)) ? xj : df32(7500.0f);
    int jx = (int)xj_c;
    df32 tlo = ieee64_to_df32(table[jx - 1]);
    df32 thi = ieee64_to_df32(table[jx]);
    df32 diff = thi - tlo;
    df32 val = tlo + (xj - df32(jx)) * diff;
    df32 deriv = in_range ? (df32(50.0f) * diff) : df32(0.0f);
    return ad_t(val, deriv * t.d);
}

// Warp-coalesced SMWorkspace (SM_TILE = 32 stride, 16-byte ad_t slots)
template<class T>
__device__ __forceinline__ T& sm_at(T* p, int j) {
    return *reinterpret_cast<T*>(reinterpret_cast<char*>(p) + (size_t)j * (32ULL * sizeof(ad_t)));
}

struct SMWorkspace {
    ad_t* base; const uint64_t* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(ad_t* p, const uint64_t* t, int n) : base(p), table(t), capacity(n) {}
    template<class T> __device__ T* alloc(int n) {
        T* p = reinterpret_cast<T*>(base + (size_t)offset * 32ULL);
        offset += n;
        if (offset > highwater) highwater = offset;
        for (int i = 0; i < n; ++i) sm_at(p, i) = T();
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ ~SMFrame() { ws.offset = mark; }
};
template<class T> struct SMScalar {
    T v;
    __device__ __forceinline__ SMScalar() : v() {}
    __device__ __forceinline__ T& operator()(int) { return v; }
    __device__ __forceinline__ const T& operator()(int) const { return v; }
};
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i, int j = 1, int k = 1) {
        int flat = (i - l1) + n1 * ((j - l2) + n2 * (k - l3));
        return sm_at(p, flat);
    }
};
