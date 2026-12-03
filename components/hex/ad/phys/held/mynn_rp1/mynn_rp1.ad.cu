// SPDX-License-Identifier: Apache-2.0
// Derived from tree/src/hexcore/mpasphys/bl_mynn_v842.py (mynn_pre_rp1, mynn_post_rp1).
// Upstream source: MPAS-Model v8.4.2 physics_wrf/bl_mynn_pre.F & bl_mynn_post.F
// (WRF public-domain notice; hex transcription under MPAS-Model LANS/UCAR notice;
// see tree/NOTICE sections 1 and 3).
// Exact tangent-linear and adjoint of RP1 correct-mode mixing-ratio <-> specific-content
// conversions (local partials and accumulations in binary64, rounded once on store).
// Includes binary64 (__tl64 / __ad64) entries of the same formulas for slope-2 DP Taylor
// and <1e-12 DP transpose proofs.

extern "C" __global__ void mynn_pre_rp1__tl(
    int count, int f_qc, int f_qi, int f_qs,
    const float* qv, const float* qc, const float* qi, const float* qs,
    const float* sqv, const float* sqc, const float* sqi, const float* sqs,
    const float* d_qv, const float* d_qc, const float* d_qi, const float* d_qs,
    float* d_sqv, float* d_sqc, float* d_sqi, float* d_sqs, int* failure)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double q = (double)qv[n], dq = (double)d_qv[n];
    double denom = 1.0 + q;
    double inv = 1.0 / denom;
    double inv2 = inv * inv;
    d_sqv[n] = (float)(dq * inv2) + 0.0f;
    if (f_qc) {
        d_sqc[n] = (float)((double)d_qc[n] * inv - (double)qc[n] * inv2 * dq) + 0.0f;
    } else if (d_sqc) {
        d_sqc[n] = 0.0f;
    }
    if (f_qi) {
        d_sqi[n] = (float)((double)d_qi[n] * inv - (double)qi[n] * inv2 * dq) + 0.0f;
    } else if (d_sqi) {
        d_sqi[n] = 0.0f;
    }
    if (f_qs) {
        d_sqs[n] = (float)((double)d_qs[n] * inv - (double)qs[n] * inv2 * dq) + 0.0f;
    }
    (void)sqv; (void)sqc; (void)sqi; (void)sqs; (void)failure;
}

extern "C" __global__ void mynn_pre_rp1__ad(
    int count, int f_qc, int f_qi, int f_qs,
    const float* qv, const float* qc, const float* qi, const float* qs,
    const float* sqv, const float* sqc, const float* sqi, const float* sqs,
    float* b_qv, float* b_qc, float* b_qi, float* b_qs,
    float* b_sqv, float* b_sqc, float* b_sqi, float* b_sqs, int* failure)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double q = (double)qv[n];
    double denom = 1.0 + q;
    double inv = 1.0 / denom;
    double inv2 = inv * inv;
    double gqv = (double)b_sqv[n] * inv2;
    b_sqv[n] = 0.0f;
    if (f_qc) {
        double g = (double)b_sqc[n];
        b_qc[n] = (float)((double)b_qc[n] + g * inv) + 0.0f;
        gqv -= g * (double)qc[n] * inv2;
        b_sqc[n] = 0.0f;
    } else if (b_sqc) {
        b_sqc[n] = 0.0f;
    }
    if (f_qi) {
        double g = (double)b_sqi[n];
        b_qi[n] = (float)((double)b_qi[n] + g * inv) + 0.0f;
        gqv -= g * (double)qi[n] * inv2;
        b_sqi[n] = 0.0f;
    } else if (b_sqi) {
        b_sqi[n] = 0.0f;
    }
    if (f_qs) {
        double g = (double)b_sqs[n];
        b_qs[n] = (float)((double)b_qs[n] + g * inv) + 0.0f;
        gqv -= g * (double)qs[n] * inv2;
        b_sqs[n] = 0.0f;
    }
    b_qv[n] = (float)((double)b_qv[n] + gqv) + 0.0f;
    (void)sqv; (void)sqc; (void)sqi; (void)sqs; (void)failure;
}

extern "C" __global__ void mynn_pre_rp1__dp_fwd(
    int count, int f_qc, int f_qi, int f_qs,
    const double* qv, const double* qc, const double* qi, const double* qs,
    double* sqv, double* sqc, double* sqi, double* sqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double denom = 1.0 + qv[n];
    sqv[n] = qv[n] / denom;
    sqc[n] = f_qc ? (qc[n] / denom) : 0.0;
    sqi[n] = f_qi ? (qi[n] / denom) : 0.0;
    if (f_qs) sqs[n] = qs[n] / denom;
}

extern "C" __global__ void mynn_pre_rp1__tl64(
    int count, int f_qc, int f_qi, int f_qs,
    const double* qv, const double* qc, const double* qi, const double* qs,
    const double* d_qv, const double* d_qc, const double* d_qi, const double* d_qs,
    double* d_sqv, double* d_sqc, double* d_sqi, double* d_sqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double inv = 1.0 / (1.0 + qv[n]), inv2 = inv * inv, dq = d_qv[n];
    d_sqv[n] = dq * inv2;
    d_sqc[n] = f_qc ? (d_qc[n] * inv - qc[n] * inv2 * dq) : 0.0;
    d_sqi[n] = f_qi ? (d_qi[n] * inv - qi[n] * inv2 * dq) : 0.0;
    if (f_qs) d_sqs[n] = d_qs[n] * inv - qs[n] * inv2 * dq;
}

extern "C" __global__ void mynn_pre_rp1__ad64(
    int count, int f_qc, int f_qi, int f_qs,
    const double* qv, const double* qc, const double* qi, const double* qs,
    double* b_qv, double* b_qc, double* b_qi, double* b_qs,
    double* b_sqv, double* b_sqc, double* b_sqi, double* b_sqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double inv = 1.0 / (1.0 + qv[n]), inv2 = inv * inv;
    double gqv = b_sqv[n] * inv2; b_sqv[n] = 0.0;
    if (f_qc) { double g = b_sqc[n]; b_qc[n] += g * inv; gqv -= g * qc[n] * inv2; b_sqc[n] = 0.0; } else if (b_sqc) { b_sqc[n] = 0.0; }
    if (f_qi) { double g = b_sqi[n]; b_qi[n] += g * inv; gqv -= g * qi[n] * inv2; b_sqi[n] = 0.0; } else if (b_sqi) { b_sqi[n] = 0.0; }
    if (f_qs) { double g = b_sqs[n]; b_qs[n] += g * inv; gqv -= g * qs[n] * inv2; b_sqs[n] = 0.0; }
    b_qv[n] += gqv;
}

extern "C" __global__ void mynn_post_rp1__tl(
    int count, int f_qc, int f_qi, int f_qs, float delt,
    const float* qv, const float* qc, const float* qi, const float* qs,
    const float* dqv_pre, const float* dqc_pre, const float* dqi_pre, const float* dqs_pre,
    const float* d_qv, const float* d_qc, const float* d_qi, const float* d_qs,
    float* d_dqv, float* d_dqc, float* d_dqi, float* d_dqs, int* failure)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double dt = (double)delt;
    double q = (double)qv[n], dq = (double)d_qv[n];
    double inv = 1.0 / (1.0 + q), inv2 = inv * inv;
    double sqv = (double)dqv_pre[n] * dt + q * inv;
    double d_sqv = (double)d_dqv[n] * dt + dq * inv2;
    double invr = 1.0 / (1.0 - sqv), invr2 = invr * invr;
    d_dqv[n] = (float)((d_sqv * invr2 - dq) / dt) + 0.0f;
    if (f_qc) {
        double c = (double)qc[n], dc = (double)d_qc[n];
        double sqc = c * inv + (double)dqc_pre[n] * dt;
        double d_sqc = dc * inv - c * inv2 * dq + (double)d_dqc[n] * dt;
        d_dqc[n] = (float)((d_sqc * invr + sqc * invr2 * d_sqv - dc) / dt) + 0.0f;
    }
    if (f_qi) {
        double c = (double)qi[n], dc = (double)d_qi[n];
        double sqi = c * inv + (double)dqi_pre[n] * dt;
        double d_sqi = dc * inv - c * inv2 * dq + (double)d_dqi[n] * dt;
        d_dqi[n] = (float)((d_sqi * invr + sqi * invr2 * d_sqv - dc) / dt) + 0.0f;
    }
    if (f_qs) {
        double c = (double)qs[n], dc = (double)d_qs[n];
        double sqs = c * inv + (double)dqs_pre[n] * dt;
        double d_sqs = dc * inv - c * inv2 * dq + (double)d_dqs[n] * dt;
        d_dqs[n] = (float)((d_sqs * invr + sqs * invr2 * d_sqv - dc) / dt) + 0.0f;
    }
    (void)failure;
}

extern "C" __global__ void mynn_post_rp1__ad(
    int count, int f_qc, int f_qi, int f_qs, float delt,
    const float* qv, const float* qc, const float* qi, const float* qs,
    const float* dqv_pre, const float* dqc_pre, const float* dqi_pre, const float* dqs_pre,
    float* b_qv, float* b_qc, float* b_qi, float* b_qs,
    float* b_dqv, float* b_dqc, float* b_dqi, float* b_dqs, int* failure)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double dt = (double)delt;
    double q = (double)qv[n];
    double inv = 1.0 / (1.0 + q), inv2 = inv * inv;
    double sqv = (double)dqv_pre[n] * dt + q * inv;
    double invr = 1.0 / (1.0 - sqv), invr2 = invr * invr;
    double g_sqv = 0.0, g_qv = 0.0;
    if (f_qs) {
        double c = (double)qs[n], sqs = c * inv + (double)dqs_pre[n] * dt;
        double g = (double)b_dqs[n] / dt, g_sqs = g * invr;
        g_sqv += g * sqs * invr2;
        b_qs[n] = (float)((double)b_qs[n] + g_sqs * inv - g) + 0.0f;
        g_qv -= g_sqs * c * inv2;
        b_dqs[n] = (float)(g_sqs * dt) + 0.0f;
    }
    if (f_qi) {
        double c = (double)qi[n], sqi = c * inv + (double)dqi_pre[n] * dt;
        double g = (double)b_dqi[n] / dt, g_sqi = g * invr;
        g_sqv += g * sqi * invr2;
        b_qi[n] = (float)((double)b_qi[n] + g_sqi * inv - g) + 0.0f;
        g_qv -= g_sqi * c * inv2;
        b_dqi[n] = (float)(g_sqi * dt) + 0.0f;
    }
    if (f_qc) {
        double c = (double)qc[n], sqc = c * inv + (double)dqc_pre[n] * dt;
        double g = (double)b_dqc[n] / dt, g_sqc = g * invr;
        g_sqv += g * sqc * invr2;
        b_qc[n] = (float)((double)b_qc[n] + g_sqc * inv - g) + 0.0f;
        g_qv -= g_sqc * c * inv2;
        b_dqc[n] = (float)(g_sqc * dt) + 0.0f;
    }
    {
        double g = (double)b_dqv[n] / dt;
        g_sqv += g * invr2;
        g_qv += g_sqv * inv2 - g;
        b_dqv[n] = (float)(g_sqv * dt) + 0.0f;
    }
    b_qv[n] = (float)((double)b_qv[n] + g_qv) + 0.0f;
    (void)failure;
}

extern "C" __global__ void mynn_post_rp1__dp_fwd(
    int count, int f_qc, int f_qi, int f_qs, double delt,
    const double* qv, const double* qc, const double* qi, const double* qs,
    double* dqv, double* dqc, double* dqi, double* dqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double denom = qv[n] + 1.0;
    double sqv = dqv[n] * delt + qv[n] / denom;
    double rest = 1.0 - sqv;
    dqv[n] = (sqv / rest - qv[n]) / delt;
    if (f_qc) { double sqc = qc[n] / denom + dqc[n] * delt; dqc[n] = (sqc / rest - qc[n]) / delt; }
    if (f_qi) { double sqi = qi[n] / denom + dqi[n] * delt; dqi[n] = (sqi / rest - qi[n]) / delt; }
    if (f_qs) { double sqs = qs[n] / denom + dqs[n] * delt; dqs[n] = (sqs / rest - qs[n]) / delt; }
}

extern "C" __global__ void mynn_post_rp1__tl64(
    int count, int f_qc, int f_qi, int f_qs, double dt,
    const double* qv, const double* qc, const double* qi, const double* qs,
    const double* dqv_pre, const double* dqc_pre, const double* dqi_pre, const double* dqs_pre,
    const double* d_qv, const double* d_qc, const double* d_qi, const double* d_qs,
    double* d_dqv, double* d_dqc, double* d_dqi, double* d_dqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double q = qv[n], dq = d_qv[n];
    double inv = 1.0 / (1.0 + q), inv2 = inv * inv;
    double sqv = dqv_pre[n] * dt + q * inv;
    double d_sqv = d_dqv[n] * dt + dq * inv2;
    double invr = 1.0 / (1.0 - sqv), invr2 = invr * invr;
    d_dqv[n] = (d_sqv * invr2 - dq) / dt;
    if (f_qc) { double c = qc[n], dc = d_qc[n], sqc = c * inv + dqc_pre[n] * dt; d_dqc[n] = ((dc * inv - c * inv2 * dq + d_dqc[n] * dt) * invr + sqc * invr2 * d_sqv - dc) / dt; }
    if (f_qi) { double c = qi[n], dc = d_qi[n], sqi = c * inv + dqi_pre[n] * dt; d_dqi[n] = ((dc * inv - c * inv2 * dq + d_dqi[n] * dt) * invr + sqi * invr2 * d_sqv - dc) / dt; }
    if (f_qs) { double c = qs[n], dc = d_qs[n], sqs = c * inv + dqs_pre[n] * dt; d_dqs[n] = ((dc * inv - c * inv2 * dq + d_dqs[n] * dt) * invr + sqs * invr2 * d_sqv - dc) / dt; }
}

extern "C" __global__ void mynn_post_rp1__ad64(
    int count, int f_qc, int f_qi, int f_qs, double dt,
    const double* qv, const double* qc, const double* qi, const double* qs,
    const double* dqv_pre, const double* dqc_pre, const double* dqi_pre, const double* dqs_pre,
    double* b_qv, double* b_qc, double* b_qi, double* b_qs,
    double* b_dqv, double* b_dqc, double* b_dqi, double* b_dqs)
{
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= count) return;
    double q = qv[n], inv = 1.0 / (1.0 + q), inv2 = inv * inv;
    double sqv = dqv_pre[n] * dt + q * inv;
    double invr = 1.0 / (1.0 - sqv), invr2 = invr * invr;
    double g_sqv = 0.0, g_qv = 0.0;
    if (f_qs) { double c = qs[n], sqs = c * inv + dqs_pre[n] * dt, g = b_dqs[n] / dt, gs = g * invr; g_sqv += g * sqs * invr2; b_qs[n] += gs * inv - g; g_qv -= gs * c * inv2; b_dqs[n] = gs * dt; }
    if (f_qi) { double c = qi[n], sqi = c * inv + dqi_pre[n] * dt, g = b_dqi[n] / dt, gs = g * invr; g_sqv += g * sqi * invr2; b_qi[n] += gs * inv - g; g_qv -= gs * c * inv2; b_dqi[n] = gs * dt; }
    if (f_qc) { double c = qc[n], sqc = c * inv + dqc_pre[n] * dt, g = b_dqc[n] / dt, gs = g * invr; g_sqv += g * sqc * invr2; b_qc[n] += gs * inv - g; g_qv -= gs * c * inv2; b_dqc[n] = gs * dt; }
    { double g = b_dqv[n] / dt; g_sqv += g * invr2; g_qv += g_sqv * inv2 - g; b_dqv[n] = g_sqv * dt; }
    b_qv[n] += g_qv;
}
