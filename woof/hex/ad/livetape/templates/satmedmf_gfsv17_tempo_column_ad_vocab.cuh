#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
#endif

namespace sm_ad {

static constexpr uint32_t SM_NONE = 0xFFFFu;
static constexpr uint8_t OP_LEAF      = 0u;
static constexpr uint8_t OP_ADD       = 1u;
static constexpr uint8_t OP_SUB       = 2u;
static constexpr uint8_t OP_NEG       = 3u;
static constexpr uint8_t OP_UNARY     = 4u;
static constexpr uint8_t OP_BINARY    = 5u;
static constexpr uint8_t OP_TRIDI_OUT = 6u;
static constexpr uint8_t OP_TRIDI     = 7u;

struct TridiRec {
    int n;
    int n_rhs;
    int dbl_off;
    int idx_off;
};

struct CompactTape {
    // Warp-interleaved SoA layout: lane accesses base[pos * 32] (100% coalesced, zero cross-warp overlap)
    uint8_t*  op_base;
    uint32_t* pp_base;
    double*   w_base;
    double*   adj_base;      // aliased over warp scratch slab after __syncwarp!
    double*   tridi_dbl;     // warp-interleaved doubles for tridi records + work
    uint16_t* tridi_idx;     // warp-interleaved uint16s for tridi indices + output ids
    double*   tridi_work;    // 3 * km doubles (warp-interleaved)
    uint32_t  max_nodes;
    uint32_t  max_weights;
    uint32_t  n_nodes;
    uint32_t  n_weights;
    int       tridi_dbl_used;
    int       tridi_idx_used;
    int       n_tridi;
    TridiRec  tridi_recs[4];
    int*      overflow;
    uint32_t* peak_nodes;
    uint32_t* peak_weights;

    __device__ __forceinline__ CompactTape(
        uint8_t* op_b, uint32_t* pp_b, double* w_b, double* adj_b,
        double* td_b, uint16_t* ti_b, double* tw_b,
        uint32_t mn, uint32_t mw, int* ovf, uint32_t* pn, uint32_t* pw)
        : op_base(op_b), pp_base(pp_b), w_base(w_b), adj_base(adj_b),
          tridi_dbl(td_b), tridi_idx(ti_b), tridi_work(tw_b),
          max_nodes(mn), max_weights(mw), n_nodes(0u), n_weights(0u),
          tridi_dbl_used(0), tridi_idx_used(0), n_tridi(0),
          overflow(ovf), peak_nodes(pn), peak_weights(pw) {}

    __device__ __forceinline__ uint32_t push_leaf(uint32_t input_off) {
        if (n_nodes >= max_nodes || n_nodes >= SM_NONE) {
            if (overflow) atomicExch(overflow, 1);
            return SM_NONE;
        }
        uint32_t id = n_nodes++;
        size_t pos = (size_t)id * 32ULL;
        op_base[pos] = OP_LEAF;
        pp_base[pos] = (input_off << 16) | SM_NONE;
        return id;
    }

    __device__ __noinline__ uint32_t _mark_overflow() {
        if (overflow) atomicExch(overflow, 1);
        return SM_NONE;
    }

    __device__ __forceinline__ uint32_t push_op0(uint8_t op, uint32_t p0, uint32_t p1) {
        uint32_t id = n_nodes;
        if (id >= max_nodes) return _mark_overflow();
        n_nodes = id + 1u;
        size_t pos = (size_t)id * 32ULL;
        op_base[pos] = op;
        pp_base[pos] = (p0 << 16) | (p1 & 0xFFFFu);
        return id;
    }

    __device__ __forceinline__ uint32_t push_unary_raw(uint32_t p0, double w0) {
        uint32_t id = n_nodes;
        uint32_t wp = n_weights;
        if (id >= max_nodes || wp >= max_weights) return _mark_overflow();
        n_nodes = id + 1u;
        n_weights = wp + 1u;
        op_base[(size_t)id * 32ULL] = OP_UNARY;
        pp_base[(size_t)id * 32ULL] = (p0 << 16) | SM_NONE;
        w_base[(size_t)wp * 32ULL] = w0;
        return id;
    }

    __device__ __forceinline__ uint32_t push_binary_raw(uint32_t p0, uint32_t p1, double w0, double w1) {
        uint32_t id = n_nodes;
        uint32_t wp = n_weights;
        if (id >= max_nodes || (wp + 2u) > max_weights) return _mark_overflow();
        n_nodes = id + 1u;
        n_weights = wp + 2u;
        op_base[(size_t)id * 32ULL] = OP_BINARY;
        pp_base[(size_t)id * 32ULL] = (p0 << 16) | (p1 & 0xFFFFu);
        w_base[(size_t)wp * 32ULL] = w0;
        w_base[(size_t)(wp + 1u) * 32ULL] = w1;
        return id;
    }

    __device__ __forceinline__ uint32_t push_unary(uint32_t p0, double w0) {
        if (p0 == SM_NONE || w0 == 0.0) return SM_NONE;
        if (w0 == 1.0) return p0;
        return push_unary_raw(p0, w0);
    }

    __device__ __noinline__ uint32_t push_binary(uint32_t p0, uint32_t p1, double w0, double w1) {
        const bool a0 = (p0 != SM_NONE && w0 != 0.0);
        const bool a1 = (p1 != SM_NONE && w1 != 0.0);
        if (!a0 && !a1) return SM_NONE;
        if (a0 && !a1) return push_unary(p0, w0);
        if (!a0 && a1) return push_unary(p1, w1);
        if (p0 == p1) return push_unary(p0, w0 + w1);
        return push_binary_raw(p0, p1, w0, w1);
    }

    __device__ __forceinline__ void add_adj(uint32_t idx, double val) {
        if (idx != SM_NONE && val != 0.0) {
            adj_base[(size_t)idx * 32ULL] += val;
        }
    }

    __device__ void reverse_tridi(int rec_id) {
        const TridiRec& r = tridi_recs[rec_id];
        const int n = r.n;
        const int n_rhs = r.n_rhs;
        const double* cl = tridi_dbl + (size_t)r.dbl_off * 32ULL;
        const double* cm = tridi_dbl + (size_t)(r.dbl_off + n) * 32ULL;
        const double* cu = tridi_dbl + (size_t)(r.dbl_off + 2 * n) * 32ULL;
        const double* x_all = tridi_dbl + (size_t)(r.dbl_off + 3 * n) * 32ULL;
        const uint16_t* cl_id = tridi_idx + (size_t)r.idx_off * 32ULL;
        const uint16_t* cm_id = tridi_idx + (size_t)(r.idx_off + n) * 32ULL;
        const uint16_t* cu_id = tridi_idx + (size_t)(r.idx_off + 2 * n) * 32ULL;
        const uint16_t* r_ids = tridi_idx + (size_t)(r.idx_off + 3 * n) * 32ULL;
        const uint16_t* o_ids = tridi_idx + (size_t)(r.idx_off + (3 + n_rhs) * n) * 32ULL;

        double* inv_d = tridi_work;
        double* u_t   = tridi_work + (size_t)n * 32ULL;
        double* lam   = tridi_work + (size_t)(2 * n) * 32ULL;

        // Factor A^T once for all n_rhs: subdiag cu[k-1], diag cm[k], superdiag cl[k]
        double id0 = 1.0 / cm[0];
        inv_d[0] = id0;
        u_t[0] = cl[0] * id0;
        for (int k = 1; k < n - 1; ++k) {
            double dk = 1.0 / (cm[(size_t)k * 32ULL] - cu[(size_t)(k - 1) * 32ULL] * u_t[(size_t)(k - 1) * 32ULL]);
            inv_d[(size_t)k * 32ULL] = dk;
            u_t[(size_t)k * 32ULL] = cl[(size_t)k * 32ULL] * dk;
        }
        if (n > 1) {
            inv_d[(size_t)(n - 1) * 32ULL] =
                1.0 / (cm[(size_t)(n - 1) * 32ULL] - cu[(size_t)(n - 2) * 32ULL] * u_t[(size_t)(n - 2) * 32ULL]);
        }

        for (int m = 0; m < n_rhs; ++m) {
            const double* xm = x_all + (size_t)(m * n) * 32ULL;
            const uint16_t* rm_id = r_ids + (size_t)(m * n) * 32ULL;
            const uint16_t* om_id = o_ids + (size_t)(m * n) * 32ULL;
            bool nonzero = false;
            for (int k = 0; k < n; ++k) {
                uint32_t oid = (uint32_t)om_id[(size_t)k * 32ULL];
                double xb = (oid != SM_NONE) ? adj_base[(size_t)oid * 32ULL] : 0.0;
                lam[(size_t)k * 32ULL] = xb;
                if (xb != 0.0) nonzero = true;
            }
            if (!nonzero) continue;
            // Forward sweep for A^T lam = x_bar
            lam[0] = lam[0] * inv_d[0];
            for (int k = 1; k < n; ++k) {
                lam[(size_t)k * 32ULL] =
                    (lam[(size_t)k * 32ULL] - cu[(size_t)(k - 1) * 32ULL] * lam[(size_t)(k - 1) * 32ULL]) *
                    inv_d[(size_t)k * 32ULL];
            }
            // Back substitution
            for (int k = n - 2; k >= 0; --k) {
                lam[(size_t)k * 32ULL] =
                    lam[(size_t)k * 32ULL] - u_t[(size_t)k * 32ULL] * lam[(size_t)(k + 1) * 32ULL];
            }
            // Accumulate adjoints into r, cm, cl, cu
            for (int k = 0; k < n; ++k) {
                double lk = lam[(size_t)k * 32ULL];
                add_adj((uint32_t)rm_id[(size_t)k * 32ULL], lk);
                add_adj((uint32_t)cm_id[(size_t)k * 32ULL], -lk * xm[(size_t)k * 32ULL]);
            }
            for (int k = 1; k < n; ++k) {
                double lk = lam[(size_t)k * 32ULL];
                add_adj((uint32_t)cl_id[(size_t)(k - 1) * 32ULL], -lk * xm[(size_t)(k - 1) * 32ULL]);
            }
            for (int k = 0; k < n - 1; ++k) {
                double lk = lam[(size_t)k * 32ULL];
                add_adj((uint32_t)cu_id[(size_t)k * 32ULL], -lk * xm[(size_t)(k + 1) * 32ULL]);
            }
        }
    }

    __device__ void reverse_sweep(double* g_input, int nc, int col) {
        if (peak_nodes) atomicMax(peak_nodes, n_nodes);
        if (peak_weights) atomicMax(peak_weights, n_weights);
        if (overflow && *overflow != 0) return;
        uint32_t wp = n_weights;
        const uint8_t*  __restrict__ op_b  = op_base;
        const uint32_t* __restrict__ pp_b  = pp_base;
        const double*   __restrict__ w_b   = w_base;
        double*         __restrict__ adj_b = adj_base;
        for (int32_t i = (int32_t)n_nodes - 1; i >= 0; --i) {
            const size_t pos = (size_t)i * 32ULL;
            const uint8_t op = op_b[pos];
            if (op == OP_TRIDI) {
                const uint32_t rec_id = pp_b[pos] >> 16;
                reverse_tridi((int)rec_id);
                continue;
            }
            if (op == OP_TRIDI_OUT) continue;
            const double a = adj_b[pos];
            if (op == OP_BINARY) {
                double w1 = w_b[(size_t)(--wp) * 32ULL];
                double w0 = w_b[(size_t)(--wp) * 32ULL];
                if (a != 0.0) {
                    uint32_t pp = pp_b[pos];
                    uint32_t p0 = pp >> 16;
                    uint32_t p1 = pp & 0xFFFFu;
                    adj_b[(size_t)p0 * 32ULL] += a * w0;
                    adj_b[(size_t)p1 * 32ULL] += a * w1;
                }
            } else if (op == OP_UNARY) {
                double w0 = w_b[(size_t)(--wp) * 32ULL];
                if (a != 0.0) {
                    uint32_t p0 = pp_b[pos] >> 16;
                    adj_b[(size_t)p0 * 32ULL] += a * w0;
                }
            } else if (op == OP_ADD) {
                if (a != 0.0) {
                    uint32_t pp = pp_b[pos];
                    adj_b[(size_t)(pp >> 16) * 32ULL] += a;
                    adj_b[(size_t)(pp & 0xFFFFu) * 32ULL] += a;
                }
            } else if (op == OP_SUB) {
                if (a != 0.0) {
                    uint32_t pp = pp_b[pos];
                    adj_b[(size_t)(pp >> 16) * 32ULL] += a;
                    adj_b[(size_t)(pp & 0xFFFFu) * 32ULL] -= a;
                }
            } else if (op == OP_NEG) {
                if (a != 0.0) {
                    uint32_t p0 = pp_b[pos] >> 16;
                    adj_b[(size_t)p0 * 32ULL] -= a;
                }
            } else if (op == OP_LEAF) {
                if (a != 0.0) {
                    uint32_t in_off = pp_b[pos] >> 16;
                    g_input[(size_t)in_off * (size_t)nc + (size_t)col] += a;
                }
            }
        }
    }
};

__shared__ CompactTape* sm_tape_s[128];

struct alignas(16) SMRevVar {
    double v;
    uint32_t idx;
    uint32_t _pad;

    __device__ __forceinline__ SMRevVar() : v(0.0), idx(SM_NONE), _pad(0u) {}
    __device__ __forceinline__ SMRevVar(double val) : v(val), idx(SM_NONE), _pad(0u) {}
    __device__ __forceinline__ SMRevVar(int val) : v((double)val), idx(SM_NONE), _pad(0u) {}
    __device__ __forceinline__ SMRevVar(double val, uint32_t id) : v(val), idx(id), _pad(0u) {}

    __device__ __forceinline__ explicit operator int() const { return static_cast<int>(v); }
    __device__ __forceinline__ explicit operator unsigned int() const { return static_cast<unsigned int>(v); }
    __device__ __forceinline__ explicit operator long long() const { return static_cast<long long>(v); }
    __device__ __forceinline__ explicit operator size_t() const { return static_cast<size_t>(v); }
    __device__ __forceinline__ explicit operator bool() const { return v != 0.0; }

    __device__ __forceinline__ SMRevVar operator+() const { return *this; }
    __device__ __forceinline__ SMRevVar operator-() const {
        if (idx == SM_NONE) return SMRevVar(-v);
        return SMRevVar(-v, sm_tape_s[threadIdx.x]->push_op0(OP_NEG, idx, SM_NONE));
    }
};

using ad_t = SMRevVar;

__device__ __forceinline__ bool operator==(const ad_t& a, const ad_t& b) { return a.v == b.v; }
__device__ __forceinline__ bool operator!=(const ad_t& a, const ad_t& b) { return a.v != b.v; }
__device__ __forceinline__ bool operator<(const ad_t& a, const ad_t& b)  { return a.v < b.v; }
__device__ __forceinline__ bool operator<=(const ad_t& a, const ad_t& b) { return a.v <= b.v; }
__device__ __forceinline__ bool operator>(const ad_t& a, const ad_t& b)  { return a.v > b.v; }
__device__ __forceinline__ bool operator>=(const ad_t& a, const ad_t& b) { return a.v >= b.v; }
__device__ __forceinline__ bool operator==(const ad_t& a, double b) { return a.v == b; }
__device__ __forceinline__ bool operator!=(const ad_t& a, double b) { return a.v != b; }
__device__ __forceinline__ bool operator<(const ad_t& a, double b)  { return a.v < b; }
__device__ __forceinline__ bool operator<=(const ad_t& a, double b) { return a.v <= b; }
__device__ __forceinline__ bool operator>(const ad_t& a, double b)  { return a.v > b; }
__device__ __forceinline__ bool operator>=(const ad_t& a, double b) { return a.v >= b; }
__device__ __forceinline__ bool operator==(double a, const ad_t& b) { return a == b.v; }
__device__ __forceinline__ bool operator!=(double a, const ad_t& b) { return a != b.v; }
__device__ __forceinline__ bool operator<(double a, const ad_t& b)  { return a < b.v; }
__device__ __forceinline__ bool operator<=(double a, const ad_t& b) { return a <= b.v; }
__device__ __forceinline__ bool operator>(double a, const ad_t& b)  { return a > b.v; }
__device__ __forceinline__ bool operator>=(double a, const ad_t& b) { return a >= b.v; }

constexpr double sm_g     = gfs_physcons::con_g;
constexpr double sm_rd    = gfs_physcons::con_rd;
constexpr double sm_cp    = gfs_physcons::con_cp;
constexpr double sm_rv    = gfs_physcons::con_rv;
constexpr double sm_hvap  = gfs_physcons::con_hvap;
constexpr double sm_hfus  = gfs_physcons::con_hfus;
constexpr double sm_eps   = gfs_physcons::con_eps;
constexpr double sm_epsm1 = gfs_physcons::con_epsm1;
constexpr double sm_fvirt = gfs_physcons::con_fvirt;

// Exact FP64 arithmetic with zero-node no-op elision
__device__ __forceinline__ ad_t sm_add(const ad_t& a, const ad_t& b) {
    double v = __dadd_rn(a.v, b.v);
    if (a.idx == SM_NONE) return ad_t(v, b.idx);
    if (b.idx == SM_NONE) return ad_t(v, a.idx);
    return ad_t(v, sm_tape_s[threadIdx.x]->push_op0(OP_ADD, a.idx, b.idx));
}
__device__ __forceinline__ ad_t sm_sub(const ad_t& a, const ad_t& b) {
    double v = __dsub_rn(a.v, b.v);
    if (b.idx == SM_NONE) return ad_t(v, a.idx);
    if (a.idx == SM_NONE) return ad_t(v, sm_tape_s[threadIdx.x]->push_op0(OP_NEG, b.idx, SM_NONE));
    return ad_t(v, sm_tape_s[threadIdx.x]->push_op0(OP_SUB, a.idx, b.idx));
}
__device__ __forceinline__ ad_t sm_mul(const ad_t& a, const ad_t& b) {
    double v = __dmul_rn(a.v, b.v);
    if (a.idx == SM_NONE && b.idx == SM_NONE) return ad_t(v);
    CompactTape* t = sm_tape_s[threadIdx.x];
    if (a.idx == SM_NONE) return ad_t(v, (a.v == 0.0) ? SM_NONE : t->push_unary_raw(b.idx, a.v));
    if (b.idx == SM_NONE) return ad_t(v, (b.v == 0.0) ? SM_NONE : t->push_unary_raw(a.idx, b.v));
    return ad_t(v, t->push_binary_raw(a.idx, b.idx, b.v, a.v));
}
__device__ __forceinline__ ad_t sm_div(const ad_t& a, const ad_t& b) {
    double q = __ddiv_rn(a.v, b.v);
    if (a.idx == SM_NONE && b.idx == SM_NONE) return ad_t(q);
    CompactTape* t = sm_tape_s[threadIdx.x];
    double inv_b = 1.0 / b.v;
    if (b.idx == SM_NONE) return ad_t(q, t->push_unary_raw(a.idx, inv_b));
    if (a.idx == SM_NONE) return ad_t(q, (a.v == 0.0) ? SM_NONE : t->push_unary_raw(b.idx, -q * inv_b));
    return ad_t(q, t->push_binary_raw(a.idx, b.idx, inv_b, -q * inv_b));
}
__device__ __noinline__ ad_t sm_sqrt(const ad_t& a) {
    double v = __dsqrt_rn(a.v);
    if (a.idx == SM_NONE) return ad_t(v);
    double w = (v > 0.0) ? (0.5 / v) : 0.0;
    return ad_t(v, sm_tape_s[threadIdx.x]->push_unary(a.idx, w));
}
__device__ __noinline__ ad_t sm_exp(const ad_t& a) {
    double v = glibc_exp(a.v);
    if (a.idx == SM_NONE) return ad_t(v);
    return ad_t(v, sm_tape_s[threadIdx.x]->push_unary(a.idx, v));
}
__device__ __noinline__ ad_t sm_log(const ad_t& a) {
    double v = glibc_log(a.v);
    if (a.idx == SM_NONE) return ad_t(v);
    double w = (a.v > 0.0) ? (1.0 / a.v) : 0.0;
    return ad_t(v, sm_tape_s[threadIdx.x]->push_unary(a.idx, w));
}
__device__ __noinline__ ad_t sm_pow(const ad_t& a, const ad_t& b) {
    double v = glibc_pow(a.v, b.v);
    if (a.idx == SM_NONE && b.idx == SM_NONE) return ad_t(v);
    double da = 0.0;
    if (b.v != 0.0) {
        if (a.v != 0.0) da = b.v * v / a.v;
        else if (b.v == 1.0) da = 1.0;
    }
    double db = (b.idx != SM_NONE && a.v > 0.0) ? (v * glibc_log(a.v)) : 0.0;
    return ad_t(v, sm_tape_s[threadIdx.x]->push_binary(a.idx, b.idx, da, db));
}
__device__ __noinline__ ad_t sm_abs(const ad_t& a) {
    double v = fabs(a.v);
    if (a.idx == SM_NONE) return ad_t(v);
    double w = (a.v > 0.0) ? 1.0 : ((a.v < 0.0) ? -1.0 : 0.0);
    return ad_t(v, sm_tape_s[threadIdx.x]->push_unary(a.idx, w));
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
__device__ __noinline__ ad_t sm_fpvs(const ad_t& t, const double* table) {
    ad_t xj = sm_min<ad_t>(sm_max<ad_t>(sm_add(ad_t(-8999.0), sm_mul(ad_t(50.0), t)), ad_t(1.0)), ad_t(7501.0));
    double xj_clamped = (xj.v < 7500.0 || xj.v != xj.v) ? xj.v : 7500.0;
    int jx = (int)xj_clamped;
    double tlo = table[jx - 1];
    double thi = table[jx];
    return sm_add(ad_t(tlo), sm_mul(sm_sub(xj, ad_t((double)jx)), ad_t(__dsub_rn(thi, tlo))));
}

// Warp-coalesced SMWorkspace (SM_TILE = 32 slots stride, 16-byte slots)
template<class T>
__device__ __forceinline__ T& sm_at(T* p, int j) {
    return *reinterpret_cast<T*>(reinterpret_cast<char*>(p) + (size_t)j * (32ULL * sizeof(ad_t)));
}

struct SMWorkspace {
    ad_t* base; const double* table; int offset = 0, capacity, highwater = 0;
    __device__ SMWorkspace(ad_t* p, const double* t, int n) : base(p), table(t), capacity(n) {}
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
template<class T> struct SMView {
    T* p; int n1, n2, n3, l1, l2, l3;
    __device__ SMView(T* q, int a, int b = 1, int c = 1, int x = 1, int y = 1, int z = 1)
        : p(q), n1(a), n2(b), n3(c), l1(x), l2(y), l3(z) {}
    __device__ __forceinline__ T& operator()(int i, int j = 1, int k = 1) {
        int flat = (i - l1) + n1 * ((j - l2) + n2 * (k - l3));
        return sm_at(p, flat);
    }
};

// Helper: combine up to 4 (idx, deriv) pairs into a single compact tape node
__device__ __forceinline__ uint32_t sm_combine4(
    CompactTape* t,
    uint32_t i0, double w0, uint32_t i1, double w1,
    uint32_t i2, double w2, uint32_t i3, double w3)
{
    uint32_t a = t->push_binary(i0, i1, w0, w1);
    uint32_t b = t->push_binary(i2, i3, w2, w3);
    if (a == SM_NONE) return b;
    if (b == SM_NONE) return a;
    return t->push_op0(OP_ADD, a, b);
}

// Exact register-mode forward sensitivity for TKE substepping (satmedmfvdifq.F:1441-1455)
// Primal is bitwise identical to satmedmf_column_gfsv17.cuh; emits <= 6 nodes per level instead of ~180.
__device__ void sm_tke_substep_exact(
    int im, int km1, int ndt, const ad_t& dt2, const ad_t& ce0,
    SMView<ad_t>& tke, SMView<ad_t>& prod, SMView<ad_t>& ele,
    SMView<ad_t>& tkmnz, SMView<ad_t>& diss)
{
    CompactTape* tape = sm_tape_s[threadIdx.x];
    const double dtn = __ddiv_rn(dt2.v, (double)ndt);
    const double inv_dtn = 1.0 / dtn;
    for (int k = 1; k <= km1; ++k) {
        for (int i = 1; i <= im; ++i) {
            const ad_t tk0 = tke(i, k);
            const ad_t pr  = prod(i, k);
            const ad_t el  = ele(i, k);
            const ad_t tmn = tkmnz(i, k);
            double tk = tk0.v;
            const double ptem = __ddiv_rn(ce0.v, el.v);
            const double dptem_del = -ptem / el.v;
            double gt = 1.0, gp = 0.0, ge = 0.0, gm = 0.0;
            double ds = 0.0;
            double dt_d = 0.0, dp_d = 0.0, de_d = 0.0, dm_d = 0.0;
            for (int n = 1; n <= ndt; ++n) {
                const double tem = __dsqrt_rn(tk);
                const double dtem_dtk = (tem > 0.0) ? (0.5 / tem) : 0.0;
                const double ptem_tk = __dmul_rn(ptem, tk);
                const double d_raw = __dmul_rn(ptem_tk, tem);
                const double dd_dtk = ptem * tem + ptem_tk * dtem_dtk;
                const double dd_del = (dptem_del * tk) * tem;
                double d_t = dd_dtk * gt;
                double d_p = dd_dtk * gp;
                double d_e = dd_dtk * ge + dd_del;
                double d_m = dd_dtk * gm;

                const double tem1 = __dadd_rn(pr.v, __ddiv_rn(tk, dtn));
                double d_min;
                if (d_raw < tem1 || d_raw != d_raw) {
                    d_min = d_raw;
                } else {
                    d_min = tem1;
                    d_t = gt * inv_dtn;
                    d_p = 1.0 + gp * inv_dtn;
                    d_e = ge * inv_dtn;
                    d_m = gm * inv_dtn;
                }
                if (d_min > 0.0 || d_min != d_min) {
                    ds = d_min;
                    dt_d = d_t; dp_d = d_p; de_d = d_e; dm_d = d_m;
                } else {
                    ds = 0.0;
                    dt_d = 0.0; dp_d = 0.0; de_d = 0.0; dm_d = 0.0;
                }
                const double tk_new = __dadd_rn(tk, __dmul_rn(dtn, __dsub_rn(pr.v, ds)));
                const double ngt = gt + dtn * (-dt_d);
                const double ngp = gp + dtn * (1.0 - dp_d);
                const double nge = ge + dtn * (-de_d);
                const double ngm = gm + dtn * (-dm_d);
                if (tk_new > tmn.v || tk_new != tk_new) {
                    tk = tk_new;
                    gt = ngt; gp = ngp; ge = nge; gm = ngm;
                } else {
                    tk = tmn.v;
                    gt = 0.0; gp = 0.0; ge = 0.0; gm = 1.0;
                }
            }
            diss(i, k) = ad_t(ds, sm_combine4(tape, tk0.idx, dt_d, pr.idx, dp_d, el.idx, de_d, tmn.idx, dm_d));
            tke(i, k)  = ad_t(tk, sm_combine4(tape, tk0.idx, gt,   pr.idx, gp,   el.idx, ge,   tmn.idx, gm));
        }
    }
}

// Exact analytic tridiagonal forward + tape record (bitwise identical primal to tridi.f)
__device__ void sm_tridi_analytic(
    int n, int n_rhs1, int n_rhs2,
    ad_t* raw_cl, ad_t* raw_cm, ad_t* raw_cu,
    ad_t* raw_r1, ad_t* raw_r2,
    ad_t* raw_au, ad_t* raw_a1, ad_t* raw_a2)
{
    CompactTape* tape = sm_tape_s[threadIdx.x];
    const int n_rhs = n_rhs1 + n_rhs2;
    const int rec_id = tape->n_tridi++;
    TridiRec& rec = tape->tridi_recs[rec_id];
    rec.n = n;
    rec.n_rhs = n_rhs;
    rec.dbl_off = tape->tridi_dbl_used;
    rec.idx_off = tape->tridi_idx_used;
    tape->tridi_dbl_used += (3 + n_rhs) * n;
    tape->tridi_idx_used += (3 + 2 * n_rhs) * n;

    double* cl_v = tape->tridi_dbl + (size_t)rec.dbl_off * 32ULL;
    double* cm_v = tape->tridi_dbl + (size_t)(rec.dbl_off + n) * 32ULL;
    double* cu_v = tape->tridi_dbl + (size_t)(rec.dbl_off + 2 * n) * 32ULL;
    double* x_all = tape->tridi_dbl + (size_t)(rec.dbl_off + 3 * n) * 32ULL;
    uint16_t* cl_id = tape->tridi_idx + (size_t)rec.idx_off * 32ULL;
    uint16_t* cm_id = tape->tridi_idx + (size_t)(rec.idx_off + n) * 32ULL;
    uint16_t* cu_id = tape->tridi_idx + (size_t)(rec.idx_off + 2 * n) * 32ULL;
    uint16_t* r_ids = tape->tridi_idx + (size_t)(rec.idx_off + 3 * n) * 32ULL;
    uint16_t* o_ids = tape->tridi_idx + (size_t)(rec.idx_off + (3 + n_rhs) * n) * 32ULL;

    // 1. Snapshot matrix diagonals & indices before in-place overwrite of au
    for (int k = 0; k < n - 1; ++k) {
        ad_t c = sm_at(raw_cl, k);
        cl_v[(size_t)k * 32ULL] = c.v;
        cl_id[(size_t)k * 32ULL] = (uint16_t)c.idx;
        ad_t u = sm_at(raw_cu, k);
        cu_v[(size_t)k * 32ULL] = u.v;
        cu_id[(size_t)k * 32ULL] = (uint16_t)u.idx;
    }
    cl_v[(size_t)(n - 1) * 32ULL] = 0.0; cl_id[(size_t)(n - 1) * 32ULL] = (uint16_t)SM_NONE;
    cu_v[(size_t)(n - 1) * 32ULL] = 0.0; cu_id[(size_t)(n - 1) * 32ULL] = (uint16_t)SM_NONE;
    for (int k = 0; k < n; ++k) {
        ad_t d = sm_at(raw_cm, k);
        cm_v[(size_t)k * 32ULL] = d.v;
        cm_id[(size_t)k * 32ULL] = (uint16_t)d.idx;
    }

    // 2. Snapshot RHS values into x_all and RHS indices into r_ids before in-place overwrite
    for (int m = 0; m < n_rhs1; ++m) {
        double* xm = x_all + (size_t)(m * n) * 32ULL;
        uint16_t* rm = r_ids + (size_t)(m * n) * 32ULL;
        for (int k = 0; k < n; ++k) {
            ad_t rv = sm_at(raw_r1, m * n + k);
            xm[(size_t)k * 32ULL] = rv.v;
            rm[(size_t)k * 32ULL] = (uint16_t)rv.idx;
        }
    }
    for (int m = 0; m < n_rhs2; ++m) {
        double* xm = x_all + (size_t)((n_rhs1 + m) * n) * 32ULL;
        uint16_t* rm = r_ids + (size_t)((n_rhs1 + m) * n) * 32ULL;
        for (int k = 0; k < n; ++k) {
            ad_t rv = sm_at(raw_r2, m * n + k);
            xm[(size_t)k * 32ULL] = rv.v;
            rm[(size_t)k * 32ULL] = (uint16_t)rv.idx;
        }
    }

    // 3. Bitwise-identical primal Thomas elimination (matches tridi.f rounding)
    double* au_w = tape->tridi_work;
    {
        double fk = __ddiv_rn(1.0, cm_v[0]);
        au_w[0] = __dmul_rn(fk, cu_v[0]);
        for (int m = 0; m < n_rhs; ++m) {
            double* xm = x_all + (size_t)(m * n) * 32ULL;
            xm[0] = __dmul_rn(fk, xm[0]);
        }
    }
    for (int k = 1; k < n - 1; ++k) {
        double clk = cl_v[(size_t)(k - 1) * 32ULL];
        double fk = __ddiv_rn(1.0, __dsub_rn(cm_v[(size_t)k * 32ULL], __dmul_rn(clk, au_w[(size_t)(k - 1) * 32ULL])));
        au_w[(size_t)k * 32ULL] = __dmul_rn(fk, cu_v[(size_t)k * 32ULL]);
        for (int m = 0; m < n_rhs; ++m) {
            double* xm = x_all + (size_t)(m * n) * 32ULL;
            xm[(size_t)k * 32ULL] = __dmul_rn(fk, __dsub_rn(xm[(size_t)k * 32ULL], __dmul_rn(clk, xm[(size_t)(k - 1) * 32ULL])));
        }
    }
    if (n > 1) {
        double cln = cl_v[(size_t)(n - 2) * 32ULL];
        double fk = __ddiv_rn(1.0, __dsub_rn(cm_v[(size_t)(n - 1) * 32ULL], __dmul_rn(cln, au_w[(size_t)(n - 2) * 32ULL])));
        for (int m = 0; m < n_rhs; ++m) {
            double* xm = x_all + (size_t)(m * n) * 32ULL;
            xm[(size_t)(n - 1) * 32ULL] = __dmul_rn(fk, __dsub_rn(xm[(size_t)(n - 1) * 32ULL], __dmul_rn(cln, xm[(size_t)(n - 2) * 32ULL])));
        }
    }
    for (int m = 0; m < n_rhs; ++m) {
        double* xm = x_all + (size_t)(m * n) * 32ULL;
        for (int k = n - 2; k >= 0; --k) {
            xm[(size_t)k * 32ULL] = __dsub_rn(xm[(size_t)k * 32ULL], __dmul_rn(au_w[(size_t)k * 32ULL], xm[(size_t)(k + 1) * 32ULL]));
        }
    }

    // 4. Write primal au and allocate OP_TRIDI_OUT nodes for outputs
    for (int k = 0; k < n - 1; ++k) {
        sm_at(raw_au, k) = ad_t(au_w[(size_t)k * 32ULL]);
    }
    for (int m = 0; m < n_rhs1; ++m) {
        double* xm = x_all + (size_t)(m * n) * 32ULL;
        uint16_t* om = o_ids + (size_t)(m * n) * 32ULL;
        for (int k = 0; k < n; ++k) {
            uint32_t oid = tape->push_op0(OP_TRIDI_OUT, SM_NONE, SM_NONE);
            om[(size_t)k * 32ULL] = (uint16_t)oid;
            sm_at(raw_a1, m * n + k) = ad_t(xm[(size_t)k * 32ULL], oid);
        }
    }
    for (int m = 0; m < n_rhs2; ++m) {
        double* xm = x_all + (size_t)((n_rhs1 + m) * n) * 32ULL;
        uint16_t* om = o_ids + (size_t)((n_rhs1 + m) * n) * 32ULL;
        for (int k = 0; k < n; ++k) {
            uint32_t oid = tape->push_op0(OP_TRIDI_OUT, SM_NONE, SM_NONE);
            om[(size_t)k * 32ULL] = (uint16_t)oid;
            sm_at(raw_a2, m * n + k) = ad_t(xm[(size_t)k * 32ULL], oid);
        }
    }

    // 5. Push single OP_TRIDI trigger node AFTER all OP_TRIDI_OUT nodes!
    tape->push_op0(OP_TRIDI, (uint32_t)rec_id, SM_NONE);
}

