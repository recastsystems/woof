// Pure-FP32 Dekker df32 zero-Wengert-tape source-to-source AD vocabulary for GFS v17 SA-TKE-EDMF (0 .f64 PTX ops).
#pragma once

namespace sm_s2s_f32 {

constexpr df32 sm_g     = df_c(gfs_physcons::con_g);
constexpr df32 sm_rd    = df_c(gfs_physcons::con_rd);
constexpr df32 sm_cp    = df_c(gfs_physcons::con_cp);
constexpr df32 sm_rv    = df_c(gfs_physcons::con_rv);
constexpr df32 sm_hvap  = df_c(gfs_physcons::con_hvap);
constexpr df32 sm_hfus  = df_c(gfs_physcons::con_hfus);
constexpr df32 sm_eps   = df_c(gfs_physcons::con_eps);
constexpr df32 sm_epsm1 = df_c(gfs_physcons::con_epsm1);
constexpr df32 sm_fvirt = df_c(gfs_physcons::con_fvirt);

__device__ __forceinline__ df32 sm_add(df32 a, df32 b) { return a + b; }
__device__ __forceinline__ df32 sm_sub(df32 a, df32 b) { return a - b; }
__device__ __forceinline__ df32 sm_mul(df32 a, df32 b) { return a * b; }
__device__ __forceinline__ df32 sm_div(df32 a, df32 b) { return a / b; }
__device__ __forceinline__ df32 sm_sqrt(df32 a) { return df_sqrt(a); }
__device__ __forceinline__ df32 sm_exp(df32 a)  { return df_exp(a); }
__device__ __forceinline__ df32 sm_log(df32 a)  { return df_log(a); }
__device__ __forceinline__ df32 sm_pow(df32 a, df32 b) { return df_pow(a, b); }
__device__ __forceinline__ df32 sm_abs(df32 a)  { return df_fabs(a); }

template<class T>
__device__ __forceinline__ T sm_max(T a, T b) { return (a > b || a != a) ? a : b; }
template<class T>
__device__ __forceinline__ T sm_min(T a, T b) { return (a < b || a != a) ? a : b; }

__device__ __forceinline__ df32 sm_powi(df32 x, int m) {
    if (m == 0) return df32(1.0f);
    if (m == 1) return x;
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    df32 ym1(1.0f);
    unsigned int k = n - 1u;
    df32 bx = x;
    while (k) {
        if (k & 1u) ym1 = ym1 * bx;
        bx = bx * bx;
        k >>= 1;
    }
    df32 y = ym1 * x;
    return (m < 0) ? (df32(1.0f) / y) : y;
}

__device__ __forceinline__ df32 sm_powi_d(df32 x, int m) {
    if (m == 0) return df32(0.0f);
    if (m == 1) return df32(1.0f);
    unsigned int n = m < 0 ? (unsigned)(-m) : (unsigned)m;
    df32 ym1(1.0f);
    unsigned int k = n - 1u;
    df32 bx = x;
    while (k) {
        if (k & 1u) ym1 = ym1 * bx;
        bx = bx * bx;
        k >>= 1;
    }
    if (m < 0) {
        df32 y = ym1 * x;
        df32 inv_y = df32(1.0f) / y;
        return df32(m) * (inv_y / x);
    }
    return df32(m) * ym1;
}

__device__ __forceinline__ df32 sm_fpvs(df32 t, const uint64_t* table) {
    df32 xj_raw = df32(-8999.0f) + df32(50.0f) * t;
    df32 xj = (xj_raw > 1.0f || df_isnan(xj_raw)) ? xj_raw : df32(1.0f);
    xj = (xj < 7501.0f || df_isnan(xj)) ? xj : df32(7501.0f);
    df32 xj_c = (xj < 7500.0f || df_isnan(xj)) ? xj : df32(7500.0f);
    int jx = (int)xj_c;
    df32 tlo = ieee64_to_df32(table[jx - 1]);
    df32 thi = ieee64_to_df32(table[jx]);
    return tlo + (xj - df32(jx)) * (thi - tlo);
}

__device__ __forceinline__ df32 sm_fpvs_d(df32 t, const uint64_t* table) {
    df32 xj_raw = df32(-8999.0f) + df32(50.0f) * t;
    if (!(xj_raw > 1.0f && xj_raw < 7501.0f)) return df32(0.0f);
    df32 xj_c = (xj_raw < 7500.0f) ? xj_raw : df32(7500.0f);
    int jx = (int)xj_c;
    df32 tlo = ieee64_to_df32(table[jx - 1]);
    df32 thi = ieee64_to_df32(table[jx]);
    return df32(50.0f) * (thi - tlo);
}

template<class T>
__device__ __forceinline__ T& sm_at(T* p, int j) {
    return *reinterpret_cast<T*>(reinterpret_cast<char*>(p) + (size_t)j * (32ULL * sizeof(df32)));
}
template<class T>
__device__ __forceinline__ const T& sm_at(const T* p, int j) {
    return *reinterpret_cast<const T*>(reinterpret_cast<const char*>(p) + (size_t)j * (32ULL * sizeof(df32)));
}

struct SMWorkspace {
    df32* base;
    const uint64_t* table;
    int offset = 0;
    int capacity;
    int highwater = 0;
    __device__ __forceinline__ SMWorkspace(df32* p, const uint64_t* t, int n)
        : base(p), table(t), capacity(n) {}
    template<class T> __device__ __forceinline__ T* alloc(int n) {
        T* p = reinterpret_cast<T*>(base + (size_t)offset * 32ULL);
        offset += n;
        if (offset > highwater) highwater = offset;
        for (int i = 0; i < n; ++i) sm_at(p, i) = T();
        return p;
    }
    template<class T> __device__ __forceinline__ T* alloc_raw(int n) {
        T* p = reinterpret_cast<T*>(base + (size_t)offset * 32ULL);
        offset += n;
        if (offset > highwater) highwater = offset;
        return p;
    }
};

struct SMFrame {
    SMWorkspace& ws;
    int mark;
    __device__ __forceinline__ SMFrame(SMWorkspace& w) : ws(w), mark(w.offset) {}
    __device__ __forceinline__ ~SMFrame() { ws.offset = mark; }
};

template<class T> struct SMScalar {
    T v;
    __device__ __forceinline__ SMScalar() : v() {}
    __device__ __forceinline__ T& operator()(int) { return v; }
    __device__ __forceinline__ const T& operator()(int) const { return v; }
};

template<class T> struct SMView {
    T* p;
    int n2, l2;
    __device__ __forceinline__ SMView(T* q, int /*a*/, int b = 1, int /*c*/ = 1, int /*x*/ = 1, int y = 1, int /*z*/ = 1)
        : p(q), n2(b), l2(y) {}
    __device__ __forceinline__ T& operator()(int /*i*/, int j = 1, int k = 1) {
        return sm_at(p, (j - l2) + n2 * (k - 1));
    }
};

struct S2SStack {
    df32*     fbuf;
    int*      ibuf;
    uint32_t* bbuf;
    int ftop = 0, fcap = 0, fpeak = 0;
    int itop = 0, icap = 0, ipeak = 0;
    int btop = 0, bcap_bits = 0, bpeak = 0;
    uint32_t bword = 0u;
    int bbit = 0;
    int* overflow;

    __device__ __forceinline__ S2SStack(
        df32* fb, int fc, int* ib, int ic, uint32_t* bb, int bc_words, int* ovf)
        : fbuf(fb), ibuf(ib), bbuf(bb), fcap(fc), icap(ic), bcap_bits(bc_words * 32), overflow(ovf) {}

    __device__ __noinline__ void _ovf() {
        if (overflow) atomicExch(overflow, 1);
    }

    __device__ __forceinline__ void push_f(df32 v) {
        if (ftop >= fcap) { _ovf(); return; }
        fbuf[ftop++] = v;
        if (ftop > fpeak) fpeak = ftop;
    }
    __device__ __forceinline__ df32 pop_f() {
        if (ftop <= 0) { _ovf(); return df32(0.0f); }
        return fbuf[--ftop];
    }

    __device__ __forceinline__ void push_i(int v) {
        if (itop >= icap) { _ovf(); return; }
        ibuf[itop++] = v;
        if (itop > ipeak) ipeak = itop;
    }
    __device__ __forceinline__ int pop_i() {
        if (itop <= 0) { _ovf(); return 0; }
        return ibuf[--itop];
    }

    __device__ __forceinline__ void push_b(bool v) {
        if (btop >= bcap_bits) { _ovf(); return; }
        if (v) bword |= (1u << bbit);
        else   bword &= ~(1u << bbit);
        ++bbit;
        ++btop;
        if (btop > bpeak) bpeak = btop;
        if (bbit == 32) {
            bbuf[(btop >> 5) - 1] = bword;
            bword = 0u;
            bbit = 0;
        }
    }
    __device__ __forceinline__ bool pop_b() {
        if (btop <= 0) { _ovf(); return false; }
        if (bbit == 0) {
            bword = bbuf[(btop >> 5) - 1];
            bbit = 32;
        }
        --bbit;
        --btop;
        return ((bword >> bbit) & 1u) != 0u;
    }
};

__device__ __noinline__ void sm_tke_substep_s2s_fwd(
    int km1, int ndt, df32 dt2, df32 ce0,
    SMView<df32>& tke, SMView<df32>& prod, SMView<df32>& ele,
    SMView<df32>& tkmnz, SMView<df32>& diss, S2SStack& stk)
{
    const df32 dtn = dt2 / df32(ndt);
    for (int k = 1; k <= km1; ++k) {
        df32 tk = tke(1, k);
        stk.push_f(tk);
        stk.push_f(diss(1, k));
        const df32 pr  = prod(1, k);
        const df32 el  = ele(1, k);
        const df32 tmn = tkmnz(1, k);
        const df32 ptem = ce0 / el;
        df32 ds(0.0f);
        for (int n = 1; n <= ndt; ++n) {
            const df32 tem = df_sqrt(tk);
            const df32 d_raw = (ptem * tk) * tem;
            const df32 tem1 = pr + (tk / dtn);
            const df32 d_min = (d_raw < tem1 || df_isnan(d_raw)) ? d_raw : tem1;
            ds = (d_min > 0.0f || df_isnan(d_min)) ? d_min : df32(0.0f);
            const df32 tk_new = tk + dtn * (pr - ds);
            tk = (tk_new > tmn || df_isnan(tk_new)) ? tk_new : tmn;
        }
        diss(1, k) = ds;
        tke(1, k)  = tk;
    }
}

__device__ __noinline__ void sm_tke_substep_s2s_rev(
    int km1, int ndt, df32 dt2, df32 ce0,
    SMView<df32>& tke, SMView<df32>& prod, SMView<df32>& ele,
    SMView<df32>& tkmnz, SMView<df32>& diss,
    SMView<df32>& a_tke, SMView<df32>& a_prod, SMView<df32>& a_ele,
    SMView<df32>& a_tkmnz, SMView<df32>& a_diss, S2SStack& stk)
{
    const df32 dtn = dt2 / df32(ndt);
    const df32 inv_dtn = df32(1.0f) / dtn;
    for (int k = km1; k >= 1; --k) {
        const df32 ds_old = stk.pop_f();
        const df32 tk0    = stk.pop_f();
        diss(1, k) = ds_old;
        tke(1, k)  = tk0;

        const df32 adj_tk = a_tke(1, k);
        const df32 adj_ds = a_diss(1, k);
        a_tke(1, k)  = df32(0.0f);
        a_diss(1, k) = df32(0.0f);
        if (adj_tk == 0.0f && adj_ds == 0.0f) continue;

        df32 tk = tk0;
        const df32 pr  = prod(1, k);
        const df32 el  = ele(1, k);
        const df32 tmn = tkmnz(1, k);
        const df32 ptem = ce0 / el;
        const df32 dptem_del = (-ptem) / el;
        df32 gt(1.0f), gp(0.0f), ge(0.0f), gm(0.0f);
        df32 dt_d(0.0f), dp_d(0.0f), de_d(0.0f), dm_d(0.0f);
        for (int n = 1; n <= ndt; ++n) {
            const df32 tem = df_sqrt(tk);
            const df32 dtem_dtk = (tem > 0.0f) ? (df32(0.5f) / tem) : df32(0.0f);
            const df32 ptem_tk = ptem * tk;
            const df32 d_raw = ptem_tk * tem;
            const df32 dd_dtk = ptem * tem + ptem_tk * dtem_dtk;
            const df32 dd_del = (dptem_del * tk) * tem;
            df32 d_t = dd_dtk * gt;
            df32 d_p = dd_dtk * gp;
            df32 d_e = dd_dtk * ge + dd_del;
            df32 d_m = dd_dtk * gm;

            const df32 tem1 = pr + (tk / dtn);
            df32 d_min;
            if (d_raw < tem1 || df_isnan(d_raw)) {
                d_min = d_raw;
            } else {
                d_min = tem1;
                d_t = gt * inv_dtn;
                d_p = df32(1.0f) + gp * inv_dtn;
                d_e = ge * inv_dtn;
                d_m = gm * inv_dtn;
            }
            df32 ds;
            if (d_min > 0.0f || df_isnan(d_min)) {
                ds = d_min;
                dt_d = d_t; dp_d = d_p; de_d = d_e; dm_d = d_m;
            } else {
                ds = df32(0.0f);
                dt_d = df32(0.0f); dp_d = df32(0.0f); de_d = df32(0.0f); dm_d = df32(0.0f);
            }
            const df32 tk_new = tk + dtn * (pr - ds);
            const df32 ngt = gt + dtn * (-dt_d);
            const df32 ngp = gp + dtn * (df32(1.0f) - dp_d);
            const df32 nge = ge + dtn * (-de_d);
            const df32 ngm = gm + dtn * (-dm_d);
            if (tk_new > tmn || df_isnan(tk_new)) {
                tk = tk_new;
                gt = ngt; gp = ngp; ge = nge; gm = ngm;
            } else {
                tk = tmn;
                gt = df32(0.0f); gp = df32(0.0f); ge = df32(0.0f); gm = df32(1.0f);
            }
        }
        a_tke(1, k)   += adj_tk * gt + adj_ds * dt_d;
        a_prod(1, k)  += adj_tk * gp + adj_ds * dp_d;
        a_ele(1, k)   += adj_tk * ge + adj_ds * de_d;
        a_tkmnz(1, k) += adj_tk * gm + adj_ds * dm_d;
    }
}

__device__ __noinline__ void sm_tridi_s2s_fwd(
    int n, int n_rhs1, int n_rhs2,
    const df32* cl, const df32* cm, df32* cu,
    df32* r1, df32* r2,
    df32* au, df32* a1, df32* a2,
    SMWorkspace& ws, S2SStack& stk)
{
    SMFrame frame(ws);
    df32* au_w = ws.alloc<df32>(n);
    for (int m = 0; m < n_rhs2; ++m)
        for (int k = 0; k < n; ++k) stk.push_f(sm_at(r2, m * n + k));
    for (int m = 0; m < n_rhs1; ++m)
        for (int k = 0; k < n; ++k) stk.push_f(sm_at(r1, m * n + k));
    for (int k = 0; k < n - 1; ++k) stk.push_f(sm_at(cu, k));

    {
        df32 fk = df32(1.0f) / sm_at(cm, 0);
        sm_at(au_w, 0) = fk * sm_at(cu, 0);
        for (int m = 0; m < n_rhs1; ++m) sm_at(a1, m * n + 0) = fk * sm_at(r1, m * n + 0);
        for (int m = 0; m < n_rhs2; ++m) sm_at(a2, m * n + 0) = fk * sm_at(r2, m * n + 0);
    }
    for (int k = 1; k < n - 1; ++k) {
        df32 clk = sm_at(cl, k - 1);
        df32 fk = df32(1.0f) / (sm_at(cm, k) - clk * sm_at(au_w, k - 1));
        sm_at(au_w, k) = fk * sm_at(cu, k);
        for (int m = 0; m < n_rhs1; ++m)
            sm_at(a1, m * n + k) = fk * (sm_at(r1, m * n + k) - clk * sm_at(a1, m * n + k - 1));
        for (int m = 0; m < n_rhs2; ++m)
            sm_at(a2, m * n + k) = fk * (sm_at(r2, m * n + k) - clk * sm_at(a2, m * n + k - 1));
    }
    if (n > 1) {
        df32 cln = sm_at(cl, n - 2);
        df32 fk = df32(1.0f) / (sm_at(cm, n - 1) - cln * sm_at(au_w, n - 2));
        for (int m = 0; m < n_rhs1; ++m)
            sm_at(a1, m * n + n - 1) = fk * (sm_at(r1, m * n + n - 1) - cln * sm_at(a1, m * n + n - 2));
        for (int m = 0; m < n_rhs2; ++m)
            sm_at(a2, m * n + n - 1) = fk * (sm_at(r2, m * n + n - 1) - cln * sm_at(a2, m * n + n - 2));
    }
    for (int m = 0; m < n_rhs1; ++m)
        for (int k = n - 2; k >= 0; --k)
            sm_at(a1, m * n + k) = sm_at(a1, m * n + k) - sm_at(au_w, k) * sm_at(a1, m * n + k + 1);
    for (int m = 0; m < n_rhs2; ++m)
        for (int k = n - 2; k >= 0; --k)
            sm_at(a2, m * n + k) = sm_at(a2, m * n + k) - sm_at(au_w, k) * sm_at(a2, m * n + k + 1);
    for (int k = 0; k < n - 1; ++k) sm_at(au, k) = sm_at(au_w, k);
}

__device__ __noinline__ void sm_tridi_s2s_rev(
    int n, int n_rhs1, int n_rhs2,
    const df32* cl, const df32* cm, df32* cu,
    df32* r1, df32* r2,
    df32* a_cl, df32* a_cm, df32* a_cu,
    df32* a_r1, df32* a_r2,
    SMWorkspace& ws, S2SStack& stk)
{
    SMFrame frame(ws);
    df32* inv_d  = ws.alloc_raw<df32>(n);
    df32* u_t    = ws.alloc_raw<df32>(n);
    df32* lam    = ws.alloc_raw<df32>(n);
    df32* cu_old = ws.alloc_raw<df32>(n);

    for (int k = n - 2; k >= 0; --k) {
        df32 v = stk.pop_f();
        sm_at(cu_old, k) = v;
        sm_at(cu, k) = v;
    }

    for (int k = 0; k < n - 1; ++k) sm_at(a_cu, k) = df32(0.0f);

    {
        df32 id0 = df32(1.0f) / sm_at(cm, 0);
        sm_at(inv_d, 0) = id0;
        sm_at(u_t, 0) = sm_at(cl, 0) * id0;
        for (int k = 1; k < n - 1; ++k) {
            df32 dk = df32(1.0f) / (sm_at(cm, k) - sm_at(cu_old, k - 1) * sm_at(u_t, k - 1));
            sm_at(inv_d, k) = dk;
            sm_at(u_t, k) = sm_at(cl, k) * dk;
        }
        if (n > 1) {
            sm_at(inv_d, n - 1) = df32(1.0f) / (sm_at(cm, n - 1) - sm_at(cu_old, n - 2) * sm_at(u_t, n - 2));
        }
    }

    auto solve_rhs = [&](df32* x_buf, df32* a_buf, int n_rhs) {
        for (int m = n_rhs - 1; m >= 0; --m) {
            const int base = m * n;
            bool nz = false;
            for (int k = 0; k < n; ++k) {
                df32 xb = sm_at(a_buf, base + k);
                sm_at(a_buf, base + k) = df32(0.0f);
                sm_at(lam, k) = xb;
                if (xb != 0.0f) nz = true;
            }
            if (nz) {
                sm_at(lam, 0) = sm_at(lam, 0) * sm_at(inv_d, 0);
                for (int k = 1; k < n; ++k) {
                    sm_at(lam, k) = (sm_at(lam, k) - sm_at(cu_old, k - 1) * sm_at(lam, k - 1)) * sm_at(inv_d, k);
                }
                for (int k = n - 2; k >= 0; --k) {
                    sm_at(lam, k) = sm_at(lam, k) - sm_at(u_t, k) * sm_at(lam, k + 1);
                }
                for (int k = 0; k < n; ++k) {
                    df32 lk = sm_at(lam, k);
                    sm_at(a_buf, base + k) += lk;
                    sm_at(a_cm, k) -= lk * sm_at(x_buf, base + k);
                }
                for (int k = 1; k < n; ++k) {
                    sm_at(a_cl, k - 1) -= sm_at(lam, k) * sm_at(x_buf, base + k - 1);
                }
                for (int k = 0; k < n - 1; ++k) {
                    sm_at(a_cu, k) -= sm_at(lam, k) * sm_at(x_buf, base + k + 1);
                }
            }
            for (int k = n - 1; k >= 0; --k) sm_at(x_buf, base + k) = stk.pop_f();
        }
    };

    if (n_rhs1 > 0) solve_rhs(r1, a_r1, n_rhs1);
    if (n_rhs2 > 0) solve_rhs(r2, a_r2, n_rhs2);
}
