namespace sm_ad {
using ad_t = ad::RevVar<double>;

constexpr double sm_g     = gfs_physcons::con_g;
constexpr double sm_rd    = gfs_physcons::con_rd;
constexpr double sm_cp    = gfs_physcons::con_cp;
constexpr double sm_rv    = gfs_physcons::con_rv;
constexpr double sm_hvap  = gfs_physcons::con_hvap;
constexpr double sm_hfus  = gfs_physcons::con_hfus;
constexpr double sm_eps   = gfs_physcons::con_eps;
constexpr double sm_epsm1 = gfs_physcons::con_epsm1;
constexpr double sm_fvirt = gfs_physcons::con_fvirt;

__device__ __forceinline__ ad_t sm_add(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dadd_rn(a.v, b.v), 1.0, 1.0);
}
__device__ __forceinline__ ad_t sm_sub(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dsub_rn(a.v, b.v), 1.0, -1.0);
}
__device__ __forceinline__ ad_t sm_mul(const ad_t& a, const ad_t& b) {
    return ad::rev_binary(a, b, __dmul_rn(a.v, b.v), b.v, a.v);
}
__device__ __forceinline__ ad_t sm_div(const ad_t& a, const ad_t& b) {
    double q = __ddiv_rn(a.v, b.v);
    double inv_b = 1.0 / b.v;
    return ad::rev_binary(a, b, q, inv_b, -q * inv_b);
}
__device__ __forceinline__ ad_t sm_sqrt(const ad_t& a) {
    double v = __dsqrt_rn(a.v);
    double w = (v > 0.0) ? (0.5 / v) : 0.0;
    return ad::rev_unary(a, v, w);
}
__device__ __forceinline__ ad_t sm_exp(const ad_t& a) {
    double v = glibc_exp(a.v);
    return ad::rev_unary(a, v, v);
}
__device__ __forceinline__ ad_t sm_log(const ad_t& a) {
    double v = glibc_log(a.v);
    double w = (a.v > 0.0) ? (1.0 / a.v) : 0.0;
    return ad::rev_unary(a, v, w);
}
__device__ __forceinline__ ad_t sm_pow(const ad_t& a, const ad_t& b) {
    double v = glibc_pow(a.v, b.v);
    double da = 0.0;
    if (b.v != 0.0) {
        if (a.v != 0.0) da = b.v * v / a.v;
        else if (b.v == 1.0) da = 1.0;
    }
    double db = (b.idx != ad::AD_NONE && a.v > 0.0) ? (v * glibc_log(a.v)) : 0.0;
    return ad::rev_binary(a, b, v, da, db);
}
__device__ __forceinline__ ad_t sm_abs(const ad_t& a) {
    double v = fabs(a.v);
    double w = (a.v > 0.0) ? 1.0 : ((a.v < 0.0) ? -1.0 : 0.0);
    return ad::rev_unary(a, v, w);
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
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    T y = (n & 1u) ? x : T(1.0);
    while (n >>= 1) {
        x = sm_mul(x, x);
        if (n & 1u) y = sm_mul(y, x);
    }
    return m < 0 ? sm_div(T(1.0), y) : y;
}
__device__ __forceinline__ ad_t sm_fpvs(const ad_t& t, const double* table) {
    ad_t xj = sm_min<ad_t>(sm_max<ad_t>(sm_add(ad_t(-8999.0), sm_mul(ad_t(50.0), t)), ad_t(1.0)), ad_t(7501.0));
    double xj_clamped = (xj.v < 7500.0 || xj.v != xj.v) ? xj.v : 7500.0;
    int jx = (int)xj_clamped;
    double tlo = table[jx - 1];
    double thi = table[jx];
    return sm_add(ad_t(tlo), sm_mul(sm_sub(xj, ad_t((double)jx)), ad_t(__dsub_rn(thi, tlo))));
}
struct SMWorkspace {
    ad_t* base; const double* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(ad_t* p, const double* t, int n) : base(p), table(t), capacity(n) {}
    template<class T> __device__ T* alloc(int n) {
        T* p = (T*)(base + offset); offset += n;
        if (offset > highwater) highwater = offset;
        for (int i = 0; i < n; ++i) p[i] = T();
        return p;
    }
};
struct SMFrame {
    SMWorkspace& ws; int mark;
    __device__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ ~SMFrame() { ws.offset = mark; }
};
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i, int j = 1, int k = 1) {
        return p[(i - l1) + n1 * ((j - l2) + n2 * (k - l3))];
    }
};
