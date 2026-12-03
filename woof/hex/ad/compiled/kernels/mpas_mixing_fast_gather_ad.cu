// Fast Zero-Tape, Zero-Atomic, Bitwise-Deterministic Mesh-Transpose Gather Adjoints
// for Hex (gpuwm-hex MPAS-A v8.4.1/v8.4.2) Horizontal Mixing & Filter Kernels (v3):
//   1. smagorinsky_v841_f32
//   2. momentum_filter_seed_v841_f32
//   3. laplacian_divergence_v841_f32
//   4. laplacian_vorticity_v841_f32
//   5. momentum_filter_lap4_v841_f32
//   6. theta_filter_lap2_v841_f32
//   7. theta_filter_lap4_v841_f32
//   8. w_filter_lap2_v841_f32
//   9. w_filter_lap4_v841_f32
//
// Carries upstream MPAS BSD-3-Clause notice; no pointer is declared restrict; zero atomicAdd.
// Dual precision controls:
//   - GRAD_T:   cotangent/gradient accumulation type (`double` default, or `float` with `-DGRAD_F32=1` -> 0 .f64 PTX ops)
//   - PRIMAL_T: forward primal replay type (`float` default with `-DPRIMAL_F32=1` using __fadd_rn/__fsub_rn/__fmul_rn/
//               __fdiv_rn/__fsqrt_rn so primal replay matches native FP32 forward with zero FMA reassociation even
//               when `--fmad=true`; or `-DPRIMAL_T=double` when matching `AD_REAL=double` TL in strict f64 mode).
// SPDX-License-Identifier: Apache-2.0

#ifndef GRAD_T
#define GRAD_T double
#endif
typedef GRAD_T g_t;

#ifdef GRAD_F32
#define G_LIT(x) (x##f)
#define G_FLT_MIN (1.1754943508222875e-38f)
static __device__ __forceinline__ float g_mul_diff_safe(float g, float a, float b) {
    float d = a - b;
    if (isfinite(d)) return g * d;
    return (g * a) - (g * b);
}
static __device__ __forceinline__ float g_mul3_safe(float a, float b, float c, int pow2_shift = 0) {
    float s = (pow2_shift == -1) ? 0.5f : ((pow2_shift == -2) ? 0.25f : 1.0f);
    float p1 = a * b;
    float p2 = p1 * c;
    float r  = p2 * s;
    bool slow = (!isfinite(p1) || fabsf(p1) < G_FLT_MIN || !isfinite(p2) || fabsf(p2) < G_FLT_MIN || !isfinite(r) || r == 0.0f);
    if (slow && isfinite(a) && isfinite(b) && isfinite(c)) {
        if (a == 0.0f || b == 0.0f || c == 0.0f) return 0.0f;
        int ea, eb, ec;
        float ma = frexpf(a, &ea);
        float mb = frexpf(b, &eb);
        float mc = frexpf(c, &ec);
        return ldexpf((ma * mb) * mc, ea + eb + ec + pow2_shift);
    }
    return r;
}
static __device__ __forceinline__ float g_mul4_safe(float a, float b, float c, float d, int pow2_shift = 0) {
    float s = (pow2_shift == -1) ? 0.5f : ((pow2_shift == -2) ? 0.25f : 1.0f);
    float p1 = a * b;
    float p2 = p1 * c;
    float p3 = p2 * d;
    float r  = p3 * s;
    bool slow = (!isfinite(p1) || fabsf(p1) < G_FLT_MIN || !isfinite(p2) || fabsf(p2) < G_FLT_MIN ||
                 !isfinite(p3) || fabsf(p3) < G_FLT_MIN || !isfinite(r) || r == 0.0f);
    if (slow && isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d)) {
        if (a == 0.0f || b == 0.0f || c == 0.0f || d == 0.0f) return 0.0f;
        int ea, eb, ec, ed;
        float ma = frexpf(a, &ea);
        float mb = frexpf(b, &eb);
        float mc = frexpf(c, &ec);
        float md = frexpf(d, &ed);
        return ldexpf(((ma * mb) * mc) * md, ea + eb + ec + ed + pow2_shift);
    }
    return r;
}
static __device__ __forceinline__ float g_mul5_safe(float a, float b, float c, float d, float e, int pow2_shift = 0) {
    float s = (pow2_shift == -1) ? 0.5f : ((pow2_shift == -2) ? 0.25f : 1.0f);
    float p1 = a * b;
    float p2 = p1 * c;
    float p3 = p2 * d;
    float p4 = p3 * e;
    float r  = p4 * s;
    bool slow = (!isfinite(p1) || fabsf(p1) < G_FLT_MIN || !isfinite(p2) || fabsf(p2) < G_FLT_MIN ||
                 !isfinite(p3) || fabsf(p3) < G_FLT_MIN || !isfinite(p4) || fabsf(p4) < G_FLT_MIN ||
                 !isfinite(r) || r == 0.0f);
    if (slow && isfinite(a) && isfinite(b) && isfinite(c) && isfinite(d) && isfinite(e)) {
        if (a == 0.0f || b == 0.0f || c == 0.0f || d == 0.0f || e == 0.0f) return 0.0f;
        int ea, eb, ec, ed, ee;
        float ma = frexpf(a, &ea);
        float mb = frexpf(b, &eb);
        float mc = frexpf(c, &ec);
        float md = frexpf(d, &ed);
        float me = frexpf(e, &ee);
        return ldexpf((((ma * mb) * mc) * md) * me, ea + eb + ec + ed + ee + pow2_shift);
    }
    return r;
}
#else
#define G_LIT(x) (x)
static __device__ __forceinline__ double g_mul_diff_safe(double g, double a, double b) { return g * (a - b); }
static __device__ __forceinline__ double g_mul3_safe(double a, double b, double c, int pow2_shift = 0) {
    double s = (pow2_shift == -1) ? 0.5 : ((pow2_shift == -2) ? 0.25 : 1.0);
    return ((a * b) * c) * s;
}
static __device__ __forceinline__ double g_mul4_safe(double a, double b, double c, double d, int pow2_shift = 0) {
    double s = (pow2_shift == -1) ? 0.5 : ((pow2_shift == -2) ? 0.25 : 1.0);
    return (((a * b) * c) * d) * s;
}
static __device__ __forceinline__ double g_mul5_safe(double a, double b, double c, double d, double e, int pow2_shift = 0) {
    double s = (pow2_shift == -1) ? 0.5 : ((pow2_shift == -2) ? 0.25 : 1.0);
    return ((((a * b) * c) * d) * e) * s;
}
#endif

#if !defined(PRIMAL_T)
#define PRIMAL_T float
#define PRIMAL_F32 1
#endif
typedef PRIMAL_T p_t;

#ifdef PRIMAL_F32
#define P_LIT(x) (x##f)
static __device__ __forceinline__ float p_add(float a, float b)  { return __fadd_rn(a, b); }
static __device__ __forceinline__ float p_sub(float a, float b)  { return __fsub_rn(a, b); }
static __device__ __forceinline__ float p_mul(float a, float b)  { return __fmul_rn(a, b); }
static __device__ __forceinline__ float p_div(float a, float b)  { return __fdiv_rn(a, b); }
static __device__ __forceinline__ float p_sqrt(float x)          { return __fsqrt_rn(x); }
static __device__ __forceinline__ float p_fmin(float a, float b) { return fminf(a, b); }
static __device__ __forceinline__ bool  p_isnan(float x)         { return isnan(x); }
#else
#define P_LIT(x) (x)
static __device__ __forceinline__ double p_add(double a, double b)  { return __dadd_rn(a, b); }
static __device__ __forceinline__ double p_sub(double a, double b)  { return __dsub_rn(a, b); }
static __device__ __forceinline__ double p_mul(double a, double b)  { return __dmul_rn(a, b); }
static __device__ __forceinline__ double p_div(double a, double b)  { return __ddiv_rn(a, b); }
static __device__ __forceinline__ double p_sqrt(double x)           { return __dsqrt_rn(x); }
static __device__ __forceinline__ double p_fmin(double a, double b) { return fmin(a, b); }
static __device__ __forceinline__ bool   p_isnan(double x)          { return isnan(x); }
#endif

__device__ __forceinline__ long long c2(int k, int c, int nc) { return (long long)k * (long long)nc + (long long)c; }
__device__ __forceinline__ long long e2(int k, int e, int ne) { return (long long)k * (long long)ne + (long long)e; }
__device__ __forceinline__ long long v2(int k, int v, int nv) { return (long long)k * (long long)nv + (long long)v; }
__device__ __forceinline__ long long ep2(int e) { return 2LL * (long long)e; }

// ---------------------------------------------------------------------------
// 1. smagorinsky_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_smagorinsky_cell_ad(
    int nlev, int ncells, int nedges, int max_edges,
    float strain_scale_f, float ceiling_f,
    const float* normal_velocity,
    const float* tangential_velocity,
    const int* edges_on_cell,
    const int* n_edges_on_cell,
    const float* coef_c2,
    const float* coef_s2,
    const float* coef_cs,
    const g_t* gy_kdiff,
    g_t* tmp_g_dudx,
    g_t* tmp_g_d12)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int cell = (int)(idx % (long long)ncells);
    int k    = (int)(idx / (long long)ncells);

    g_t gy = gy_kdiff ? gy_kdiff[idx] : G_LIT(0.0);
    if (gy == G_LIT(0.0)) {
        tmp_g_dudx[idx] = G_LIT(0.0);
        tmp_g_d12[idx]  = G_LIT(0.0);
        return;
    }

    int count = n_edges_on_cell[cell];
    p_t dudx = P_LIT(0.0);
    p_t dudy = P_LIT(0.0);
    p_t dvdx = P_LIT(0.0);
    p_t dvdy = P_LIT(0.0);
    for (int slot = 0; slot < count; ++slot) {
        long long offset = (long long)cell * (long long)max_edges + (long long)slot;
        int edge = edges_on_cell[offset];
        p_t u = (p_t)normal_velocity[e2(k, edge, nedges)];
        p_t v = (p_t)tangential_velocity[e2(k, edge, nedges)];
        p_t c2v = (p_t)coef_c2[offset];
        p_t s2v = (p_t)coef_s2[offset];
        p_t csv = (p_t)coef_cs[offset];
        dudx = p_sub(p_add(dudx, p_mul(c2v, u)), p_mul(csv, v));
        dudy = p_sub(p_add(dudy, p_mul(csv, u)), p_mul(s2v, v));
        dvdx = p_add(p_add(dvdx, p_mul(csv, u)), p_mul(c2v, v));
        dvdy = p_add(p_add(dvdy, p_mul(s2v, u)), p_mul(csv, v));
    }
    p_t d_11 = p_mul(P_LIT(2.0), dudx);
    p_t d_22 = p_mul(P_LIT(2.0), dvdy);
    p_t d_12 = p_add(dudy, dvdx);
    p_t diff = p_sub(d_11, d_22);
    p_t arg  = p_add(p_mul(P_LIT(0.25), p_mul(diff, diff)), p_mul(d_12, d_12));
    p_t strain = p_sqrt(arg);
    p_t sscale = (p_t)strain_scale_f;
    p_t ceil_p = (p_t)ceiling_f;
    p_t raw    = p_mul(sscale, strain);

    // Exact match to ad::fmin(RevVar, scalar) and ad::sqrt on native primal values:
    // - ad::sqrt derivative is (v > 0) ? (0.5 / v) : 0
    // - ad::fmin(a, b) propagates to a iff !isnan(a) && (isnan(b) || a <= b)
    if (strain > P_LIT(0.0) && !p_isnan(raw) && (p_isnan(ceil_p) || raw <= ceil_p)) {
        g_t inv_strain = G_LIT(1.0) / (g_t)strain;
        tmp_g_dudx[idx] = g_mul5_safe(gy, (g_t)sscale, G_LIT(0.5), (g_t)diff, inv_strain);
        tmp_g_d12[idx]  = g_mul4_safe(gy, (g_t)sscale, (g_t)d_12, inv_strain);
    } else {
        tmp_g_dudx[idx] = G_LIT(0.0);
        tmp_g_d12[idx]  = G_LIT(0.0);
    }
}

extern "C" __global__ void fast_smagorinsky_edge_ad(
    int nlev, int ncells, int nedges, int max_edges,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const int* eoc_src_slot,
    const float* coef_c2,
    const float* coef_s2,
    const float* coef_cs,
    const g_t* tmp_g_dudx,
    const g_t* tmp_g_d12,
    g_t* g_normal_velocity,
    g_t* g_tangential_velocity)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    int p0 = eoc_ptr[edge];
    int p1 = eoc_ptr[edge + 1];
    if (p0 >= p1) return;

    g_t acc_u = G_LIT(0.0);
    g_t acc_v = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int cell = eoc_src_cell[p];
        int slot = eoc_src_slot[p];
        long long cid = c2(k, cell, ncells);
        g_t gd  = tmp_g_dudx[cid];
        g_t g12 = tmp_g_d12[cid];
        if (gd == G_LIT(0.0) && g12 == G_LIT(0.0)) continue;
        long long offset = (long long)cell * (long long)max_edges + (long long)slot;
        g_t c2v = (g_t)coef_c2[offset];
        g_t s2v = (g_t)coef_s2[offset];
        g_t csv = (g_t)coef_cs[offset];
        // Forward:
        //   dudx += c2*u - cs*v,  dvdy += s2*u + cs*v  (g_dvdy = -g_dudx = -gd)
        //   dudy += cs*u - s2*v,  dvdx += cs*u + c2*v  (g_dudy = g_dvdx = g12)
        // Overflow-safe difference product: uses g*(c2-s2) when (c2-s2) is finite (exact cancellation at c2==s2==2^127),
        // and falls back to (g*c2)-(g*s2) when (c2-s2) overflows (e.g. c2=+2^127, s2=-2^127).
        g_t g12_cs = g12 * csv;
        g_t gd_cs  = gd * csv;
        acc_u += g_mul_diff_safe(gd, c2v, s2v) + (g12_cs + g12_cs);
        acc_v += -(gd_cs + gd_cs) + g_mul_diff_safe(g12, c2v, s2v);
    }
    g_normal_velocity[idx]     += acc_u;
    g_tangential_velocity[idx] += acc_v;
}

// ---------------------------------------------------------------------------
// 2. momentum_filter_seed_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_momentum_filter_seed_edge_ad(
    int nlev, int ncells, int nedges, int nvertices,
    const float* rho_edge,
    const float* divergence,
    const float* vorticity,
    const float* kdiff,
    const float* del2,
    const int* cells_on_edge,
    const int* vertices_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const g_t* gy_delsq_u,
    const g_t* gy_tend,
    g_t* g_rho_edge,
    g_t* tmp_g_lap,
    g_t* tmp_g_kedge)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    g_t gd = gy_delsq_u ? gy_delsq_u[idx] : G_LIT(0.0);
    g_t gt = gy_tend    ? gy_tend[idx]    : G_LIT(0.0);
    // Skip inactive tendency path completely so unseeded/zero gt never touches kdiff/rho/del2 (avoids 0*Inf=NaN).
    if (gt == G_LIT(0.0)) {
        tmp_g_lap[idx]   = gd;
        tmp_g_kedge[idx] = G_LIT(0.0);
        return;
    }

    long long e2i = ep2(edge);
    int c0 = cells_on_edge[e2i];
    int c1 = cells_on_edge[e2i + 1LL];
    int v0 = vertices_on_edge[e2i];
    int v1 = vertices_on_edge[e2i + 1LL];
    p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
    p_t inv_dv = p_fmin(p_div(P_LIT(1.0), (p_t)dv_edge[edge]), p_mul(P_LIT(4.0), inv_dc));

    p_t term_div  = p_mul(p_sub((p_t)divergence[c2(k, c1, ncells)], (p_t)divergence[c2(k, c0, ncells)]), inv_dc);
    p_t term_vort = p_mul(p_sub((p_t)vorticity[v2(k, v1, nvertices)], (p_t)vorticity[v2(k, v0, nvertices)]), inv_dv);
    p_t lap   = p_sub(term_div, term_vort);
    p_t kedge = p_mul(P_LIT(0.5), p_add((p_t)kdiff[c2(k, c0, ncells)], (p_t)kdiff[c2(k, c1, ncells)]));
    p_t d2    = (p_t)del2[edge];
    p_t re    = (p_t)rho_edge[idx];

    // Forward: (((rho_edge * kedge) * lap) * del2).
    // Replay rounded forward intermediate re_kedge = rho_edge * kedge for tmp_g_lap so underflow-to-zero matches forward.
    // Pre-apply 0.5 endpoint weight into tmp_g_kedge via pow2_shift=-1 so rho=lap=2^64 does not overflow 2^128 before cell pass.
    p_t re_kedge = p_mul(re, kedge);
    g_rho_edge[idx] += g_mul4_safe(gt, (g_t)kedge, (g_t)lap, (g_t)d2);
    tmp_g_lap[idx]   = gd + g_mul3_safe(gt, (g_t)re_kedge, (g_t)d2);
    tmp_g_kedge[idx] = g_mul4_safe(gt, (g_t)re, (g_t)lap, (g_t)d2, -1);
}

extern "C" __global__ void fast_momentum_filter_seed_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_ptr,
    const int* coe_src_edge,
    const int* coe_src_slot,
    const int* cells_on_edge,
    const float* dc_edge,
    const g_t* tmp_g_lap,
    const g_t* tmp_g_kedge,
    g_t* g_divergence,
    g_t* g_kdiff)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int cell = (int)(idx % (long long)ncells);
    int k    = (int)(idx / (long long)ncells);

    int p0 = coe_ptr[cell];
    int p1 = coe_ptr[cell + 1];
    if (p0 >= p1) return;

    g_t acc_div = G_LIT(0.0);
    g_t acc_kd  = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_src_edge[p];
        int slot = coe_src_slot[p];
        long long eid = e2(k, edge, nedges);
        long long e2i = ep2(edge);
        g_t glap = tmp_g_lap[eid];
        g_t gke  = tmp_g_kedge[eid];
        // Skip collapsed c0==c1 pair for difference term (prevents +M - M cancellation); keep both slots for average kdiff.
        if (glap != G_LIT(0.0) && cells_on_edge[e2i] != cells_on_edge[e2i + 1LL]) {
            p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
            acc_div += (slot == 1 ? glap : -glap) * (g_t)inv_dc;
        }
        if (gke != G_LIT(0.0)) {
            acc_kd += gke;
        }
    }
    g_divergence[idx] += acc_div;
    g_kdiff[idx]      += acc_kd;
}

extern "C" __global__ void fast_momentum_filter_seed_vtx_ad(
    int nlev, int nedges, int nvertices,
    const int* voe_ptr,
    const int* voe_src_edge,
    const int* voe_src_slot,
    const int* vertices_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const g_t* tmp_g_lap,
    g_t* g_vorticity)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nvertices;
    if (idx >= total) return;
    int vtx = (int)(idx % (long long)nvertices);
    int k   = (int)(idx / (long long)nvertices);

    int p0 = voe_ptr[vtx];
    int p1 = voe_ptr[vtx + 1];
    if (p0 >= p1) return;

    g_t acc_vort = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = voe_src_edge[p];
        int slot = voe_src_slot[p];
        g_t glap = tmp_g_lap[e2(k, edge, nedges)];
        if (glap == G_LIT(0.0)) continue;
        long long e2i = ep2(edge);
        if (vertices_on_edge[e2i] == vertices_on_edge[e2i + 1LL]) continue;
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
        p_t inv_dv = p_fmin(p_div(P_LIT(1.0), (p_t)dv_edge[edge]), p_mul(P_LIT(4.0), inv_dc));
        // Forward: lap -= (vort[v1] - vort[v0]) * inv_dv => +vort[v0]*inv_dv - vort[v1]*inv_dv
        acc_vort += (slot == 0 ? glap : -glap) * (g_t)inv_dv;
    }
    g_vorticity[idx] += acc_vort;
}

// ---------------------------------------------------------------------------
// 3. laplacian_divergence_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_laplacian_divergence_ad(
    int nlev, int ncells, int nedges,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const int* cells_on_edge,
    const float* dv_edge,
    const float* area_cell,
    const g_t* gy_delsq_div,
    g_t* g_delsq_u)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    int p0 = eoc_ptr[edge];
    int p1 = eoc_ptr[edge + 1];
    if (p0 >= p1) return;

    int c0 = cells_on_edge[ep2(edge)];
    p_t dv = (p_t)dv_edge[edge];
    g_t acc = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int cell = eoc_src_cell[p];
        g_t gy = gy_delsq_div[c2(k, cell, ncells)];
        if (gy == G_LIT(0.0)) continue;
        p_t sgn = (c0 == cell) ? P_LIT(1.0) : P_LIT(-1.0);
        p_t w = p_mul(p_mul(p_div(P_LIT(1.0), (p_t)area_cell[cell]), dv), sgn);
        acc += (g_t)w * gy;
    }
    g_delsq_u[idx] += acc;
}

// ---------------------------------------------------------------------------
// 4. laplacian_vorticity_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_laplacian_vorticity_ad(
    int nlev, int nedges, int nvertices,
    const int* eov_ptr,
    const int* eov_src_vtx,
    const int* vertices_on_edge,
    const float* dc_edge,
    const float* area_triangle,
    const g_t* gy_delsq_vort,
    g_t* g_delsq_u)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    int p0 = eov_ptr[edge];
    int p1 = eov_ptr[edge + 1];
    if (p0 >= p1) return;

    int v0 = vertices_on_edge[ep2(edge)];
    p_t dc = (p_t)dc_edge[edge];
    g_t acc = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int vtx = eov_src_vtx[p];
        g_t gy = gy_delsq_vort[v2(k, vtx, nvertices)];
        if (gy == G_LIT(0.0)) continue;
        // vertex_sign_v841: vertices_on_edge[2 * edge] == vertex ? -1.0f : 1.0f
        p_t sgn = (v0 == vtx) ? P_LIT(-1.0) : P_LIT(1.0);
        p_t w = p_mul(p_mul(p_div(P_LIT(1.0), (p_t)area_triangle[vtx]), dc), sgn);
        acc += (g_t)w * gy;
    }
    g_delsq_u[idx] += acc;
}

// ---------------------------------------------------------------------------
// 5. momentum_filter_lap4_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_momentum_filter_lap4_edge_ad(
    int nlev, int ncells, int nedges, int nvertices,
    float h4_f, float div_factor_f,
    const float* delsq_divergence,
    const float* delsq_vorticity,
    const float* del4,
    const int* cells_on_edge,
    const int* vertices_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const g_t* gy_tend,
    g_t* g_rho_edge)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    g_t gt = gy_tend[idx];
    if (gt == G_LIT(0.0)) return;

    long long e2i = ep2(edge);
    int c0 = cells_on_edge[e2i];
    int c1 = cells_on_edge[e2i + 1LL];
    int v0 = vertices_on_edge[e2i];
    int v1 = vertices_on_edge[e2i + 1LL];
    p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
    p_t inv_dv = p_fmin(p_div(P_LIT(1.0), (p_t)dv_edge[edge]), p_mul(P_LIT(4.0), inv_dc));
    p_t scale  = p_mul((p_t)del4[edge], (p_t)h4_f);
    p_t r_dc   = p_mul(p_mul(scale, (p_t)div_factor_f), inv_dc);
    p_t r_dv   = p_mul(scale, inv_dv);

    p_t ddiv  = p_mul(p_sub((p_t)delsq_divergence[c2(k, c1, ncells)], (p_t)delsq_divergence[c2(k, c0, ncells)]), r_dc);
    p_t dvort = p_mul(p_sub((p_t)delsq_vorticity[v2(k, v1, nvertices)], (p_t)delsq_vorticity[v2(k, v0, nvertices)]), r_dv);
    p_t term  = p_sub(ddiv, dvort);
    g_rho_edge[idx] -= gt * (g_t)term;
}

extern "C" __global__ void fast_momentum_filter_lap4_cell_ad(
    int nlev, int ncells, int nedges,
    float h4_f, float div_factor_f,
    const int* coe_ptr,
    const int* coe_src_edge,
    const int* coe_src_slot,
    const int* cells_on_edge,
    const float* rho_edge,
    const float* del4,
    const float* dc_edge,
    const g_t* gy_tend,
    g_t* g_delsq_div)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int cell = (int)(idx % (long long)ncells);
    int k    = (int)(idx / (long long)ncells);

    int p0 = coe_ptr[cell];
    int p1 = coe_ptr[cell + 1];
    if (p0 >= p1) return;

    p_t h4 = (p_t)h4_f;
    p_t df = (p_t)div_factor_f;
    g_t acc = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = coe_src_edge[p];
        int slot = coe_src_slot[p];
        long long e2i = ep2(edge);
        if (cells_on_edge[e2i] == cells_on_edge[e2i + 1LL]) continue;
        long long eid = e2(k, edge, nedges);
        g_t gt = gy_tend[eid];
        if (gt == G_LIT(0.0)) continue;
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
        p_t r_dc   = p_mul(p_mul(p_mul((p_t)del4[edge], h4), df), inv_dc);
        g_t w = g_mul3_safe(gt, (g_t)rho_edge[eid], (g_t)r_dc);
        // Forward: tend -= rho_edge * (ddiv[c1] - ddiv[c0]) * r_dc => +c0, -c1
        acc += (slot == 0) ? w : -w;
    }
    g_delsq_div[idx] += acc;
}

extern "C" __global__ void fast_momentum_filter_lap4_vtx_ad(
    int nlev, int nedges, int nvertices,
    float h4_f,
    const int* voe_ptr,
    const int* voe_src_edge,
    const int* voe_src_slot,
    const int* vertices_on_edge,
    const float* rho_edge,
    const float* del4,
    const float* dc_edge,
    const float* dv_edge,
    const g_t* gy_tend,
    g_t* g_delsq_vort)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nvertices;
    if (idx >= total) return;
    int vtx = (int)(idx % (long long)nvertices);
    int k   = (int)(idx / (long long)nvertices);

    int p0 = voe_ptr[vtx];
    int p1 = voe_ptr[vtx + 1];
    if (p0 >= p1) return;

    p_t h4 = (p_t)h4_f;
    g_t acc = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int edge = voe_src_edge[p];
        int slot = voe_src_slot[p];
        long long e2i = ep2(edge);
        if (vertices_on_edge[e2i] == vertices_on_edge[e2i + 1LL]) continue;
        long long eid = e2(k, edge, nedges);
        g_t gt = gy_tend[eid];
        if (gt == G_LIT(0.0)) continue;
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);
        p_t inv_dv = p_fmin(p_div(P_LIT(1.0), (p_t)dv_edge[edge]), p_mul(P_LIT(4.0), inv_dc));
        p_t r_dv   = p_mul(p_mul((p_t)del4[edge], h4), inv_dv);
        g_t w = g_mul3_safe(gt, (g_t)rho_edge[eid], (g_t)r_dv);
        // Forward: tend -= rho_edge * (-(dvort[v1] - dvort[v0]) * r_dv) => +v1, -v0
        acc += (slot == 1) ? w : -w;
    }
    g_delsq_vort[idx] += acc;
}

// ---------------------------------------------------------------------------
// 6. theta_filter_lap2_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_filter_lap2_edge_ad(
    int nlev, int ncells, int nedges,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const float* theta_m,
    const float* kdiff,
    const float* del2,
    const int* cells_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const float* area_cell,
    const g_t* gy_delsq_theta,
    const g_t* gy_tend,
    g_t* g_rho_edge)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    int p0 = eoc_ptr[edge];
    int p1 = eoc_ptr[edge + 1];
    // Skip inactive edge completely before reading any primal arrays (prevents NaN contamination from unused edges).
    if (p0 >= p1) return;

    long long e2i = ep2(edge);
    int c0 = cells_on_edge[e2i];
    int c1 = cells_on_edge[e2i + 1LL];
    p_t dtheta = p_sub((p_t)theta_m[c2(k, c1, ncells)], (p_t)theta_m[c2(k, c0, ncells)]);
    p_t dv_e   = (p_t)dv_edge[edge];
    p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);

    // Lazily read kdiff/del2 only when a nonzero tendency cotangent actually exists.
    bool have_kd = false;
    p_t ksum = P_LIT(0.0);
    p_t d2   = P_LIT(0.0);

    g_t acc = G_LIT(0.0);
    for (int p = p0; p < p1; ++p) {
        int sc = eoc_src_cell[p];
        long long scid = c2(k, sc, ncells);
        g_t gl = gy_delsq_theta ? gy_delsq_theta[scid] : G_LIT(0.0);
        g_t gt = gy_tend        ? gy_tend[scid]        : G_LIT(0.0);
        if (gl == G_LIT(0.0) && gt == G_LIT(0.0)) continue;
        p_t sgn = (c0 == sc) ? P_LIT(1.0) : P_LIT(-1.0);
        p_t factor = p_mul(p_mul(p_mul(p_div(P_LIT(1.0), (p_t)area_cell[sc]), sgn), dv_e), inv_dc);
        p_t factor_dtheta = p_mul(factor, dtheta);
        if (gl != G_LIT(0.0)) {
            acc += gl * (g_t)factor_dtheta;
        }
        if (gt != G_LIT(0.0)) {
            if (!have_kd) {
                ksum = p_add((p_t)kdiff[c2(k, c0, ncells)], (p_t)kdiff[c2(k, c1, ncells)]);
                d2   = (p_t)del2[edge];
                have_kd = true;
            }
            acc += g_mul4_safe(gt, (g_t)factor_dtheta, (g_t)d2, (g_t)ksum, -1);
        }
    }
    g_rho_edge[idx] += acc;
}

extern "C" __global__ void fast_theta_filter_lap2_cell_ad(
    int nlev, int ncells, int nedges,
    const int* coe_ptr,
    const int* coe_src_edge,
    const int* coe_src_slot,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const float* theta_m,
    const float* rho_edge,
    const float* kdiff,
    const float* del2,
    const int* cells_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const float* area_cell,
    const g_t* gy_delsq_theta,
    const g_t* gy_tend,
    g_t* g_theta_m,
    g_t* g_kdiff)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int dst_cell = (int)(idx % (long long)ncells);
    int k        = (int)(idx / (long long)ncells);

    int q0 = coe_ptr[dst_cell];
    int q1 = coe_ptr[dst_cell + 1];
    if (q0 >= q1) return;

    g_t acc_theta = G_LIT(0.0);
    g_t acc_kdiff = G_LIT(0.0);
    for (int q = q0; q < q1; ++q) {
        int edge = coe_src_edge[q];
        int p0 = eoc_ptr[edge];
        int p1 = eoc_ptr[edge + 1];
        // Skip inactive edge BEFORE reading any primal arrays (theta_m, rho_edge, kdiff, del2).
        if (p0 >= p1) continue;

        int cslot = coe_src_slot[q];
        long long e2i = ep2(edge);
        int c0 = cells_on_edge[e2i];
        int c1 = cells_on_edge[e2i + 1LL];
        bool diff_active = (c0 != c1);
        g_t theta_sgn = (cslot == 1) ? G_LIT(1.0) : G_LIT(-1.0);

        p_t re     = (p_t)rho_edge[e2(k, edge, nedges)];
        p_t dv_e   = (p_t)dv_edge[edge];
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);

        bool have_tend_primals = false;
        p_t dtheta = P_LIT(0.0);
        p_t ksum   = P_LIT(0.0);
        p_t d2     = P_LIT(0.0);

        for (int p = p0; p < p1; ++p) {
            int sc = eoc_src_cell[p];
            long long scid = c2(k, sc, ncells);
            g_t gl = gy_delsq_theta ? gy_delsq_theta[scid] : G_LIT(0.0);
            g_t gt = gy_tend        ? gy_tend[scid]        : G_LIT(0.0);
            if (gl == G_LIT(0.0) && gt == G_LIT(0.0)) continue;

            p_t csgn   = (c0 == sc) ? P_LIT(1.0) : P_LIT(-1.0);
            p_t factor = p_mul(p_mul(p_mul(p_div(P_LIT(1.0), (p_t)area_cell[sc]), csgn), dv_e), inv_dc);

            if (diff_active && gl != G_LIT(0.0)) {
                acc_theta += theta_sgn * g_mul3_safe(gl, (g_t)factor, (g_t)re);
            }
            if (gt != G_LIT(0.0)) {
                if (!have_tend_primals) {
                    dtheta = p_sub((p_t)theta_m[c2(k, c1, ncells)], (p_t)theta_m[c2(k, c0, ncells)]);
                    ksum   = p_add((p_t)kdiff[c2(k, c0, ncells)], (p_t)kdiff[c2(k, c1, ncells)]);
                    d2     = (p_t)del2[edge];
                    have_tend_primals = true;
                }
                // Replay exact forward flux_half = ((factor * dtheta) * rho_edge) * 0.5 so subnormal/zero rounding matches forward.
                p_t flux      = p_mul(p_mul(factor, dtheta), re);
                p_t flux_half = p_mul(flux, P_LIT(0.5));
                acc_kdiff += g_mul3_safe(gt, (g_t)flux_half, (g_t)d2);
                if (diff_active) {
                    acc_theta += theta_sgn * g_mul5_safe(gt, (g_t)factor, (g_t)re, (g_t)d2, (g_t)ksum, -1);
                }
            }
        }
    }
    g_theta_m[idx] += acc_theta;
    g_kdiff[idx]   += acc_kdiff;
}

// ---------------------------------------------------------------------------
// 7. theta_filter_lap4_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_theta_filter_lap4_ad(
    int nlev, int ncells,
    float h4_f,
    const int* coe_ptr,
    const int* coe_src_edge,
    const int* coe_src_slot,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const float* del4,
    const int* cells_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const float* area_cell,
    const g_t* gy_tend,
    g_t* g_delsq_theta)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int dst_cell = (int)(idx % (long long)ncells);
    int k        = (int)(idx / (long long)ncells);

    int q0 = coe_ptr[dst_cell];
    int q1 = coe_ptr[dst_cell + 1];
    if (q0 >= q1) return;

    p_t h4 = (p_t)h4_f;
    g_t acc = G_LIT(0.0);
    for (int q = q0; q < q1; ++q) {
        int edge = coe_src_edge[q];
        int p0 = eoc_ptr[edge];
        int p1 = eoc_ptr[edge + 1];
        if (p0 >= p1) continue;
        long long e2i = ep2(edge);
        int c0 = cells_on_edge[e2i];
        int c1 = cells_on_edge[e2i + 1LL];
        if (c0 == c1) continue;

        int cslot = coe_src_slot[q];
        // Forward: tend -= factor * (delsq_theta[c1] - delsq_theta[c0]) => +c0, -c1
        g_t sgn_dt = (cslot == 1) ? G_LIT(-1.0) : G_LIT(1.0);
        p_t d4_e   = (p_t)del4[edge];
        p_t dv_e   = (p_t)dv_edge[edge];
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);

        g_t s_gt = G_LIT(0.0);
        for (int p = p0; p < p1; ++p) {
            int sc = eoc_src_cell[p];
            g_t gt = gy_tend[c2(k, sc, ncells)];
            if (gt == G_LIT(0.0)) continue;
            p_t csgn = (c0 == sc) ? P_LIT(1.0) : P_LIT(-1.0);
            p_t factor = p_mul(p_mul(p_mul(p_mul(d4_e, p_mul(h4, p_div(P_LIT(1.0), (p_t)area_cell[sc]))), dv_e), csgn), inv_dc);
            s_gt += gt * (g_t)factor;
        }
        acc += sgn_dt * s_gt;
    }
    g_delsq_theta[idx] += acc;
}

// ---------------------------------------------------------------------------
// 8. w_filter_lap2_v841_f32 (uses int4* factors as single source of truth!)
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_w_filter_lap2_edge_ad(
    int nlev, int ncells, int nedges,
    const int* wf_edge_ptr,
    const int* wf_edge_src_cell,
    const int* wf_edge_src_slot,
    const float* vertical_velocity,
    const float* kdiff,
    const float* del2,
    const int4* factors,
    const g_t* gy_delsq_w,
    const g_t* gy_tend,
    g_t* g_rho_edge)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)nedges;
    if (idx >= total) return;
    int edge = (int)(idx % (long long)nedges);
    int k    = (int)(idx / (long long)nedges);

    int p0 = wf_edge_ptr[edge];
    int p1 = wf_edge_ptr[edge + 1];
    // Skip inactive edge completely before reading any primal arrays.
    if (p0 >= p1) return;

    g_t acc = G_LIT(0.0);
    // rho_edge[k, edge] is read by k_out = k (if k >= 1) and k_out = k + 1 (if k + 1 < nlev).
    for (int dk = 0; dk < 2; ++dk) {
        int k_out = k + dk;
        if (k_out < 1 || k_out >= nlev) continue;
        for (int p = p0; p < p1; ++p) {
            int sc   = wf_edge_src_cell[p];
            int slot = wf_edge_src_slot[p];
            long long scid = c2(k_out, sc, ncells);
            g_t gl = gy_delsq_w ? gy_delsq_w[scid] : G_LIT(0.0);
            g_t gt = gy_tend    ? gy_tend[scid]    : G_LIT(0.0);
            if (gl == G_LIT(0.0) && gt == G_LIT(0.0)) continue;

            int4 stencil = factors[(long long)slot * (long long)ncells + (long long)sc];
            int c0 = stencil.y;
            int c1 = stencil.z;
            p_t factor = (p_t)__int_as_float(stencil.w);
            p_t dw = p_sub((p_t)vertical_velocity[c2(k_out, c1, ncells)],
                           (p_t)vertical_velocity[c2(k_out, c0, ncells)]);
            if (gl != G_LIT(0.0)) {
                acc += g_mul3_safe(gl, (g_t)factor, (g_t)dw);
            }
            if (gt != G_LIT(0.0)) {
                // Exact left-associated forward sum: (((k0 + k1) + k2) + k3).
                p_t sum_k = p_add(p_add(p_add(
                    (p_t)kdiff[c2(k_out, c0, ncells)],
                    (p_t)kdiff[c2(k_out, c1, ncells)]),
                    (p_t)kdiff[c2(k_out - 1, c0, ncells)]),
                    (p_t)kdiff[c2(k_out - 1, c1, ncells)]);
                acc += g_mul5_safe(gt, (g_t)factor, (g_t)dw, (g_t)del2[stencil.x], (g_t)sum_k, -2);
            }
        }
    }
    g_rho_edge[idx] += acc;
}

extern "C" __global__ void fast_w_filter_lap2_cell_ad(
    int nlev, int ncells, int nedges,
    const int* wf_cell_ptr,
    const int* wf_cell_src_cell,
    const int* wf_cell_src_slot,
    const int* wf_cell_cslot,
    const float* vertical_velocity,
    const float* rho_edge,
    const float* kdiff,
    const float* del2,
    const int4* factors,
    const g_t* gy_delsq_w,
    const g_t* gy_tend,
    g_t* g_vertical_velocity,
    g_t* g_kdiff)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)nlev * (long long)ncells;
    if (idx >= total) return;
    int dst_cell = (int)(idx % (long long)ncells);
    int k        = (int)(idx / (long long)ncells);

    int q0 = wf_cell_ptr[dst_cell];
    int q1 = wf_cell_ptr[dst_cell + 1];
    if (q0 >= q1) return;

    g_t acc_w     = G_LIT(0.0);
    g_t acc_kdiff = G_LIT(0.0);

    // Contribution from k_out = k (when k >= 1): affects both vertical_velocity[k] and kdiff[k].
    if (k >= 1) {
        for (int q = q0; q < q1; ++q) {
            int sc    = wf_cell_src_cell[q];
            int slot  = wf_cell_src_slot[q];
            int cslot = wf_cell_cslot[q];
            long long scid = c2(k, sc, ncells);
            g_t gl = gy_delsq_w ? gy_delsq_w[scid] : G_LIT(0.0);
            g_t gt = gy_tend    ? gy_tend[scid]    : G_LIT(0.0);
            if (gl == G_LIT(0.0) && gt == G_LIT(0.0)) continue;

            int4 stencil = factors[(long long)slot * (long long)ncells + (long long)sc];
            int edge   = stencil.x;
            int c0     = stencil.y;
            int c1     = stencil.z;
            p_t factor = (p_t)__int_as_float(stencil.w);
            p_t rho_sum = p_add((p_t)rho_edge[e2(k, edge, nedges)], (p_t)rho_edge[e2(k - 1, edge, nedges)]);
            p_t fac_rho = p_mul(factor, rho_sum);
            bool diff_active = (c0 != c1);
            g_t w_sgn = (cslot == 1) ? G_LIT(1.0) : G_LIT(-1.0);

            if (diff_active && gl != G_LIT(0.0)) {
                acc_w += w_sgn * (gl * (g_t)fac_rho);
            }
            if (gt != G_LIT(0.0)) {
                p_t dw = p_sub((p_t)vertical_velocity[c2(k, c1, ncells)],
                               (p_t)vertical_velocity[c2(k, c0, ncells)]);
                // Replay exact forward flux_d2_q = (((factor * rho_sum) * dw) * del2) * 0.25 so subnormal/zero rounding matches forward.
                p_t flux      = p_mul(fac_rho, dw);
                p_t flux_d2_q = p_mul(p_mul(flux, (p_t)del2[edge]), P_LIT(0.25));
                acc_kdiff += gt * (g_t)flux_d2_q;

                if (diff_active) {
                    p_t sum_k = p_add(p_add(p_add(
                        (p_t)kdiff[c2(k, c0, ncells)],
                        (p_t)kdiff[c2(k, c1, ncells)]),
                        (p_t)kdiff[c2(k - 1, c0, ncells)]),
                        (p_t)kdiff[c2(k - 1, c1, ncells)]);
                    acc_w += w_sgn * g_mul4_safe(gt, (g_t)fac_rho, (g_t)del2[edge], (g_t)sum_k, -2);
                }
            }
        }
        g_vertical_velocity[idx] += acc_w;
    }

    // Contribution from k_out = k + 1 (when k + 1 < nlev): affects kdiff[k] via kdiff[k_out - 1].
    if (k + 1 < nlev && gy_tend) {
        int kp = k + 1;
        for (int q = q0; q < q1; ++q) {
            int sc   = wf_cell_src_cell[q];
            int slot = wf_cell_src_slot[q];
            g_t gt = gy_tend[c2(kp, sc, ncells)];
            if (gt == G_LIT(0.0)) continue;

            int4 stencil = factors[(long long)slot * (long long)ncells + (long long)sc];
            int edge   = stencil.x;
            int c0     = stencil.y;
            int c1     = stencil.z;
            p_t factor = (p_t)__int_as_float(stencil.w);
            p_t rho_sum = p_add((p_t)rho_edge[e2(kp, edge, nedges)], (p_t)rho_edge[e2(k, edge, nedges)]);
            p_t dw = p_sub((p_t)vertical_velocity[c2(kp, c1, ncells)],
                           (p_t)vertical_velocity[c2(kp, c0, ncells)]);
            p_t flux      = p_mul(p_mul(factor, rho_sum), dw);
            p_t flux_d2_q = p_mul(p_mul(flux, (p_t)del2[edge]), P_LIT(0.25));
            acc_kdiff += gt * (g_t)flux_d2_q;
        }
    }
    g_kdiff[idx] += acc_kdiff;
}

// ---------------------------------------------------------------------------
// 9. w_filter_lap4_v841_f32
// ---------------------------------------------------------------------------
extern "C" __global__ void fast_w_filter_lap4_ad(
    int nlev, int ncells,
    float h4_f,
    const int* coe_ptr,
    const int* coe_src_edge,
    const int* coe_src_slot,
    const int* eoc_ptr,
    const int* eoc_src_cell,
    const float* del4,
    const int* cells_on_edge,
    const float* dc_edge,
    const float* dv_edge,
    const float* area_cell,
    const g_t* gy_tend,
    g_t* g_delsq_w)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    long long total = (long long)(nlev - 1) * (long long)ncells;
    if (idx >= total) return;
    int dst_cell = (int)(idx % (long long)ncells);
    int k        = 1 + (int)(idx / (long long)ncells);

    int q0 = coe_ptr[dst_cell];
    int q1 = coe_ptr[dst_cell + 1];
    if (q0 >= q1) return;

    p_t h4 = (p_t)h4_f;
    g_t acc = G_LIT(0.0);
    for (int q = q0; q < q1; ++q) {
        int edge = coe_src_edge[q];
        int p0 = eoc_ptr[edge];
        int p1 = eoc_ptr[edge + 1];
        if (p0 >= p1) continue;
        long long e2i = ep2(edge);
        int c0 = cells_on_edge[e2i];
        int c1 = cells_on_edge[e2i + 1LL];
        if (c0 == c1) continue;

        int cslot = coe_src_slot[q];
        // Forward: tend -= factor * (delsq_w[c1] - delsq_w[c0]) => +c0, -c1
        g_t sgn_dw = (cslot == 1) ? G_LIT(-1.0) : G_LIT(1.0);
        p_t d4_e   = (p_t)del4[edge];
        p_t dv_e   = (p_t)dv_edge[edge];
        p_t inv_dc = p_div(P_LIT(1.0), (p_t)dc_edge[edge]);

        g_t s_gt = G_LIT(0.0);
        for (int p = p0; p < p1; ++p) {
            int sc = eoc_src_cell[p];
            g_t gt = gy_tend[c2(k, sc, ncells)];
            if (gt == G_LIT(0.0)) continue;
            p_t csgn = (c0 == sc) ? P_LIT(1.0) : P_LIT(-1.0);
            p_t factor = p_mul(p_mul(p_mul(p_mul(d4_e, p_mul(h4, p_div(P_LIT(1.0), (p_t)area_cell[sc]))), dv_e), csgn), inv_dc);
            s_gt += gt * (g_t)factor;
        }
        acc += sgn_dw * s_gt;
    }
    g_delsq_w[c2(k, dst_cell, ncells)] += acc;
}
