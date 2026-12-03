namespace sm_exner_ad {
constexpr double sm_rd = gfs_physcons::con_rd;
constexpr double sm_cp = gfs_physcons::con_cp;
} // namespace sm_exner_ad

extern "C" __global__ void satmedmf_exner_tl(
    const double* __restrict__ p, const double* __restrict__ d_p,
    const double* __restrict__ pi, const double* __restrict__ d_pi,
    double* __restrict__ exner, double* __restrict__ d_exner,
    double* __restrict__ psk, double* __restrict__ d_psk,
    int nc, int km)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double kappa = __ddiv_rn(sm_exner_ad::sm_rd, sm_exner_ad::sm_cp);
    const double inv_p0 = 1.0 / 100000.0;
    if (i < nc * km) {
        double q = __ddiv_rn(p[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (exner) exner[i] = v;
        if (d_exner) {
            double dp = d_p ? d_p[i] : 0.0;
            double dq = dp * inv_p0;
            double dv = (q != 0.0) ? ((kappa * v / q) * dq) : 0.0;
            d_exner[i] = dv;
        }
    }
    if (i < nc) {
        double q = __ddiv_rn(pi[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (psk) psk[i] = v;
        if (d_psk) {
            double dpi = d_pi ? d_pi[i] : 0.0;
            double dq = dpi * inv_p0;
            double dv = (q != 0.0) ? ((kappa * v / q) * dq) : 0.0;
            d_psk[i] = dv;
        }
    }
}

extern "C" __global__ void satmedmf_exner_ad(
    const double* __restrict__ p, double* __restrict__ g_p,
    const double* __restrict__ pi, double* __restrict__ g_pi,
    double* __restrict__ exner, const double* __restrict__ gy_exner,
    double* __restrict__ psk, const double* __restrict__ gy_psk,
    int nc, int km)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const double kappa = __ddiv_rn(sm_exner_ad::sm_rd, sm_exner_ad::sm_cp);
    const double inv_p0 = 1.0 / 100000.0;
    if (i < nc * km) {
        double q = __ddiv_rn(p[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (exner) exner[i] = v;
        if (g_p) {
            double gy = gy_exner ? gy_exner[i] : 0.0;
            double gp = (gy != 0.0 && q != 0.0) ? ((kappa * v / q) * inv_p0 * gy) : 0.0;
            g_p[i] += gp;
        }
    }
    if (i < nc) {
        double q = __ddiv_rn(pi[i], 100000.0);
        double v = glibc_pow(q, kappa);
        if (psk) psk[i] = v;
        if (g_pi) {
            double gy = gy_psk ? gy_psk[i] : 0.0;
            double gpi = (gy != 0.0 && q != 0.0) ? ((kappa * v / q) * inv_p0 * gy) : 0.0;
            g_pi[i] += gpi;
        }
    }
}
