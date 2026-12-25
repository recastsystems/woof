// Kernels over thompson_tables.cuh: one thread integrates one table cell.  Built twice, TT_FORK=1 for the
// HRRR (WRF 3.9) set and TT_HAIL=1 for the hail-aware set, always without fused or fast arithmetic.
#define GL_TABLE static __constant__ const
#define GL_FN static __device__ __forceinline__
#define GL_FMA(a, b, c) fma(a, b, c)
GL_FN unsigned long long gl_u(double x) { return (unsigned long long)__double_as_longlong(x); }
GL_FN double gl_d(unsigned long long u) { return __longlong_as_double((long long)u); }
GL_FN unsigned gl_uf(float x) { return (unsigned)__float_as_int(x); }
GL_FN float gl_f(unsigned u) { return __int_as_float((int)u); }
#include "glibc_libm64.cuh"
#define TT_EXP gl_exp
#define TT_LOG gl_log
#define TT_POW gl_pow
#define TT_POWF gl_powf
#define TT_EXPF gl_expf
#define TT_LOGF gl_logf
#define TT_ATAN atan      // only inside a value that is rounded to binary32
#define TT_SQRT sqrt
#define TT_FABS fabs
#define TT_FABSF fabsf
GL_FN double tt_round(double x) { return floor(x + 0.5); }
#define TT_ROUND tt_round
#include "thompson_tables.cuh"

#define THREAD ((long long)blockIdx.x * blockDim.x + threadIdx.x)

extern "C" __global__ void tt_constant_bytes(long long *n) { if (THREAD == 0) *n = (long long)sizeof(TtConst); }
extern "C" __global__ void tt_constants(TtConst *c) { if (THREAD == 0) tt_setup(c); }

// Size distributions, 100 bins each: rain (intercept fastest), graupel, snow, cloud water.
extern "C" __global__ void tt_rain_bins(const TtConst *c, double *n_r) {
    long long t = THREAD;
    if (t < 37 * 37) tt_rain(c, (int)(t % 37), (int)(t / 37), n_r + 100 * t);
}
extern "C" __global__ void tt_graupel_bins(const TtConst *c, double *n_g) {
    long long t = THREAD;
    if (t < (long long)TT_NRHG * TT_NS * TT_NS)
        tt_graupel(c, (int)(t % TT_NS), (int)(t / TT_NS % TT_NS), (int)(t / (TT_NS * TT_NS)), n_g + 100 * t);
}
extern "C" __global__ void tt_snow_bins(const TtConst *c, double *n_s) {
    long long t = THREAD;
    if (t < 9 * TT_NS) tt_snow(c, (int)(t % TT_NS), (int)(t / TT_NS), n_s + 100 * t);
}
extern "C" __global__ void tt_cloud_bins(const TtConst *c, double *n_c) {
    long long t = THREAD;
    if (t < 37 * 100) tt_cloud(c, (int)(t % 37), (int)(t / 37), n_c + 100 * t);
}

// Rain pairs first..first+count-1 (intercept fastest), as qr_acr_qg and qr_acr_qs store them.
extern "C" __global__ void tt_rain_graupel(const TtConst *c, const double *n_g, const double *n_r,
                                           long long first, long long count, double *out) {
    long long t = THREAD, cells = (long long)TT_NRHG * TT_NS * TT_NS, n = cells * count;
    if (t >= n) return;
    double value[6];
    long long pair = first + t / cells, cell = t % cells;
    tt_qg_cell(c, (int)(cell / (TT_NS * TT_NS)), n_g + 100 * cell, n_r + 100 * pair, tt_r[pair / 37], value);
    for (int q = 0; q < (TT_FORK ? 6 : 5); ++q) out[q * n + t] = value[q];
}
extern "C" __global__ void tt_rain_snow(const TtConst *c, const double *n_s, const double *n_r,
                                        long long first, long long count, double *out) {
    long long t = THREAD, cells = 9 * TT_NS, n = cells * count;
    if (t >= n) return;
    double value[12];
    long long pair = first + t / cells, cell = t % cells;
    tt_qs_cell(c, n_s + 100 * cell, n_r + 100 * pair, tt_r[pair / 37], value);
    for (int q = 0; q < 12; ++q) out[q * n + t] = value[q];
}

// Temperature steps first..first+count-1 of 45 x 55 (temperature fastest).  The rain axes are content
// fastest here, the other way round than in tt_rain_bins.
extern "C" __global__ void tt_freeze_chance(const TtConst *c, double *rain, double *cloud) {
    long long t = THREAD;
    if (t >= 45 * 55) return;
    tt_freeze_prob(c->massr, (int)(t % 45), (int)(t / 45), rain + 100 * t);
    tt_freeze_prob(c->massc, (int)(t % 45), (int)(t / 45), cloud + 100 * t);
}
extern "C" __global__ void tt_freeze_rain_cells(const TtConst *c, const double *n_r, const double *chance,
                                                long long first, long long count, double *out) {
    long long t = THREAD, cells = 37 * 37, n = cells * count;
    if (t >= n) return;
    double value[4];
    long long step = first + t / cells, i = t % 37, j = t / 37 % 37;
    tt_freeze_rain(c, n_r + 100 * (j + 37 * i), chance + 100 * step, tt_r[i], value);
    for (int q = 0; q < 4; ++q) out[q * n + t] = value[q];
}
extern "C" __global__ void tt_freeze_cloud_cells(const TtConst *c, const double *n_c, const double *chance,
                                                 long long first, long long count, double *out) {
    long long t = THREAD, cells = 37 * 100, n = cells * count;
    if (t >= n) return;
    double value[2];
    long long step = first + t / cells, cell = t % cells;
    tt_freeze_cloud(c, n_c + 100 * cell, chance + 100 * step, tt_r[cell % 37], c->tNc[cell / 37], value);
    out[t] = value[0]; out[n + t] = value[1];
}

// The small tables of thompson_aux_tables.dat, in its record order.
extern "C" __global__ void tt_ice_cells(const TtConst *c, double *out) {
    long long t = THREAD, n = 64 * 55;
    if (t < n) tt_ice(c, (int)(t % 64), (int)(t / 64), out + t, out + n + t, out + 2 * n + t);
}
extern "C" __global__ void tt_capture_cells(const TtConst *c, double *out) {
    long long t = THREAD, n = 100 * 100;
    if (t >= n) return;
    out[t] = tt_efrw(c, (int)(t % 100), (int)(t / 100));
    out[n + t] = tt_efsw(c, (int)(t % 100), (int)(t / 100));
}
extern "C" __global__ void tt_drop_cells(const TtConst *c, const double *n_c, double *out) {
    long long t = THREAD, n = 37 * 100;
    if (t >= n) return;
    double mass = 0.0, number = 0.0;
    for (int i = 0; i < 100; ++i) {
        mass = mass + c->massc[i] * n_c[100 * t + i];
        number = number + n_c[100 * t + i];
        out[100 * t + i] = mass;
        out[100 * n + 100 * t + i] = number;
    }
}
