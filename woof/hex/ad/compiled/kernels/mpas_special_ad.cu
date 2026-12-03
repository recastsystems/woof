// Derived from gpuwm-hex (MPAS-A v8.4.2) Analytical TL + Deterministic AD Kernels; carries upstream MPAS BSD-3-Clause notice.
// for Hex (MPAS-A v8.4.2) pointer-table & endpoint-projection kernels:
//   1. prep_mass_v841_f32 (_tl, _ad)
//   2. couple_cells_v841_f32 (_tl, _ad)
//   3. recover_wsm6_v841_f32 (_tl, _ad)
//   4. enforce_rw_endpoints_v841_f32 (_tl, _ad)
//   5. acoustic_prepare_v841 (_tl, _ad)

__device__ __forceinline__ float _prep_pos_q(float raw) {
    const unsigned int bits = __float_as_uint(raw);
    return (bits & 0x80000000u) == 0u ? raw : 0.0f;
}
__device__ __forceinline__ float _prep_pos_q_mask(float raw) {
    const unsigned int bits = __float_as_uint(raw);
    return (bits & 0x80000000u) == 0u ? 1.0f : 0.0f;
}

// =========================================================================
// 1. prep_mass_v841_f32
// =========================================================================
extern "C" __global__ void prep_mass_v841_f32_tl(
    const int nlev, const int ncells, const int nspecies, const float rvord,
    const float *v_rho_zz, const float *d_rho_zz,
    const float *v_theta_m, const float *d_theta_m,
    const float *v_scalars, const float *d_scalars,
    const float *v_exner, const float *d_exner,
    const float *v_pressure_base, const float *d_pressure_base,
    const float *v_pressure_p, const float *d_pressure_p,
    const float *v_zgrid, const float *d_zgrid,
    const float *v_zz, const float *d_zz,
    float *const *v_qout, float *const *d_qout,
    float *v_zz_p, float *d_zz_p,
    float *v_rho_dry, float *d_rho_dry,
    float *v_rho_p, float *d_rho_p,
    float *v_th_p, float *d_th_p,
    float *v_t_p, float *d_t_p,
    float *v_pi_p, float *d_pi_p,
    float *v_pres_p, float *d_pres_p,
    float *v_zmid_p, float *d_zmid_p,
    float *v_dz_p, float *d_dz_p,
    int *invalid)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int plane = nlev * ncells;
    for (int k = 0; k < nlev; ++k) {
        const int i = k * ncells + cell;
        for (int s = 0; s < nspecies; ++s) {
            const float raw = v_scalars[s * plane + i];
            const float draw = d_scalars[s * plane + i];
            const float mask = _prep_pos_q_mask(raw);
            if (v_qout && v_qout[s]) v_qout[s][i] = _prep_pos_q(raw);
            if (d_qout && d_qout[s]) d_qout[s][i] = mask * draw;
        }
        const float raw0 = v_scalars[i];
        const float qv = _prep_pos_q(raw0);
        const float dqv = _prep_pos_q_mask(raw0) * d_scalars[i];

        const float zz = v_zz[i], dzz = d_zz[i];
        const float rzz = v_rho_zz[i], drzz = d_rho_zz[i];
        const float thm = v_theta_m[i], dthm = d_theta_m[i];
        const float ex = v_exner[i], dex = d_exner[i];

        if (v_zz_p) v_zz_p[i] = zz;
        if (d_zz_p) d_zz_p[i] = dzz;

        const float dry_rho = zz * rzz;
        const float ddry_rho = dzz * rzz + zz * drzz;
        if (v_rho_dry) v_rho_dry[i] = dry_rho;
        if (d_rho_dry) d_rho_dry[i] = ddry_rho;

        if (v_rho_p) v_rho_p[i] = dry_rho * (1.0f + qv);
        if (d_rho_p) d_rho_p[i] = ddry_rho * (1.0f + qv) + dry_rho * dqv;

        const float denom = 1.0f + rvord * qv;
        const float ddenom = rvord * dqv;
        const float th = thm / denom;
        const float dth = (dthm * denom - thm * ddenom) / (denom * denom);
        if (v_th_p) v_th_p[i] = th;
        if (d_th_p) d_th_p[i] = dth;

        if (v_t_p) v_t_p[i] = th * ex;
        if (d_t_p) d_t_p[i] = dth * ex + th * dex;

        if (v_pi_p) v_pi_p[i] = ex;
        if (d_pi_p) d_pi_p[i] = dex;

        if (v_pres_p) v_pres_p[i] = v_pressure_p[i] + v_pressure_base[i];
        if (d_pres_p) d_pres_p[i] = d_pressure_p[i] + d_pressure_base[i];

        const float bot = v_zgrid[k * ncells + cell];
        const float top = v_zgrid[(k + 1) * ncells + cell];
        const float dbot = d_zgrid[k * ncells + cell];
        const float dtop = d_zgrid[(k + 1) * ncells + cell];
        if (v_zmid_p) v_zmid_p[i] = 0.5f * (top + bot);
        if (d_zmid_p) d_zmid_p[i] = 0.5f * (dtop + dbot);
        if (v_dz_p) v_dz_p[i] = top - bot;
        if (d_dz_p) d_dz_p[i] = dtop - dbot;
    }
}

extern "C" __global__ void prep_mass_v841_f32_ad(
    const int nlev, const int ncells, const int nspecies, const float rvord,
    const float *v_rho_zz, float *g_rho_zz,
    const float *v_theta_m, float *g_theta_m,
    const float *v_scalars, float *g_scalars,
    const float *v_exner, float *g_exner,
    const float *v_pressure_base, float *g_pressure_base,
    const float *v_pressure_p, float *g_pressure_p,
    const float *v_zgrid, float *g_zgrid,
    const float *v_zz, float *g_zz,
    float *const *v_qout, const float *const *gy_qout,
    float *v_zz_p, const float *gy_zz_p,
    float *v_rho_dry, const float *gy_rho_dry,
    float *v_rho_p, const float *gy_rho_p,
    float *v_th_p, const float *gy_th_p,
    float *v_t_p, const float *gy_t_p,
    float *v_pi_p, const float *gy_pi_p,
    float *v_pres_p, const float *gy_pres_p,
    float *v_zmid_p, const float *gy_zmid_p,
    float *v_dz_p, const float *gy_dz_p,
    int *invalid)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int plane = nlev * ncells;
    for (int k = 0; k <= nlev; ++k) {
        g_zgrid[k * ncells + cell] = 0.0f;
    }
    for (int k = 0; k < nlev; ++k) {
        const int i = k * ncells + cell;
        const float raw0 = v_scalars[i];
        const float qv = _prep_pos_q(raw0);
        const float zz = v_zz[i];
        const float rzz = v_rho_zz[i];
        const float thm = v_theta_m[i];
        const float ex = v_exner[i];
        const float dry_rho = zz * rzz;
        const float denom = 1.0f + rvord * qv;
        const float th = thm / denom;

        // Optional primal writes (exact unmodified arithmetic)
        if (v_qout) {
            for (int s = 0; s < nspecies; ++s) {
                if (v_qout[s]) v_qout[s][i] = _prep_pos_q(v_scalars[s * plane + i]);
            }
        }
        if (v_zz_p) v_zz_p[i] = zz;
        if (v_rho_dry) v_rho_dry[i] = dry_rho;
        if (v_rho_p) v_rho_p[i] = dry_rho * (1.0f + qv);
        if (v_th_p) v_th_p[i] = th;
        if (v_t_p) v_t_p[i] = th * ex;
        if (v_pi_p) v_pi_p[i] = ex;
        if (v_pres_p) v_pres_p[i] = v_pressure_p[i] + v_pressure_base[i];
        const float bot = v_zgrid[k * ncells + cell];
        const float top = v_zgrid[(k + 1) * ncells + cell];
        if (v_zmid_p) v_zmid_p[i] = 0.5f * (top + bot);
        if (v_dz_p) v_dz_p[i] = top - bot;

        // Exact reverse sweep
        const float g_zmid = gy_zmid_p ? gy_zmid_p[i] : 0.0f;
        const float g_dz = gy_dz_p ? gy_dz_p[i] : 0.0f;
        g_zgrid[k * ncells + cell] += 0.5f * g_zmid - g_dz;
        g_zgrid[(k + 1) * ncells + cell] += 0.5f * g_zmid + g_dz;

        const float g_pres = gy_pres_p ? gy_pres_p[i] : 0.0f;
        g_pressure_p[i] = g_pres;
        g_pressure_base[i] = g_pres;

        const float g_pi = gy_pi_p ? gy_pi_p[i] : 0.0f;
        const float g_t = gy_t_p ? gy_t_p[i] : 0.0f;
        const float g_th_in = gy_th_p ? gy_th_p[i] : 0.0f;
        const float g_th = g_th_in + g_t * ex;
        g_exner[i] = g_pi + g_t * th;
        g_theta_m[i] = g_th / denom;
        const float g_denom = -g_th * (thm / (denom * denom));

        const float g_rp = gy_rho_p ? gy_rho_p[i] : 0.0f;
        const float g_rd = gy_rho_dry ? gy_rho_dry[i] : 0.0f;
        const float g_dry = g_rd + g_rp * (1.0f + qv);
        g_rho_zz[i] = g_dry * zz;
        g_zz[i] = (gy_zz_p ? gy_zz_p[i] : 0.0f) + g_dry * rzz;

        const float g_qv = ((gy_qout && gy_qout[0]) ? gy_qout[0][i] : 0.0f)
                         + g_rp * dry_rho + g_denom * rvord;
        g_scalars[i] = _prep_pos_q_mask(raw0) * g_qv;
        for (int s = 1; s < nspecies; ++s) {
            const float gqs = (gy_qout && gy_qout[s]) ? gy_qout[s][i] : 0.0f;
            g_scalars[s * plane + i] = _prep_pos_q_mask(v_scalars[s * plane + i]) * gqs;
        }
    }
}

// =========================================================================
// 2. couple_cells_v841_f32
// =========================================================================
extern "C" __global__ void couple_cells_v841_f32_tl(
    const int nlev, const int ncells, const int nspecies, const float rvord,
    const float *v_rho, const float *d_rho,
    const float *v_rtheta, const float *d_rtheta,
    const float *v_q, const float *d_q,
    const float *v_dtheta, const float *d_dtheta,
    const float *const *v_rates, const float *const *d_rates,
    float *v_out_rho, float *d_out_rho,
    float *v_out_rtheta, float *d_out_rtheta,
    float *v_out_q, float *d_out_q,
    int *invalid)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int plane = nlev * ncells;
    for (int k = 0; k < nlev; ++k) {
        const int i = k * ncells + cell;
        const float mass = v_rho[i], dmass = d_rho[i];
        const float rt = v_rtheta[i], drt = d_rtheta[i];
        const float qt = v_q[i], dqt = d_q[i];
        const float th_rate = v_dtheta[i], dth_rate = d_dtheta[i];
        if (v_out_rho) v_out_rho[i] = 0.0f;
        if (d_out_rho) d_out_rho[i] = 0.0f;
        float out_q0 = 0.0f, dout_q0 = 0.0f;
        for (int s = 0; s < nspecies; ++s) {
            const float rate = v_rates[s][i];
            const float drate = (d_rates && d_rates[s]) ? d_rates[s][i] : 0.0f;
            const float oq = mass * rate;
            const float doq = dmass * rate + mass * drate;
            if (v_out_q) v_out_q[s * plane + i] = oq;
            if (d_out_q) d_out_q[s * plane + i] = doq;
            if (s == 0) { out_q0 = oq; dout_q0 = doq; }
        }
        const float coeff = 1.0f + rvord * qt;
        const float dcoeff = rvord * dqt;
        const float theta_m = rt / mass;
        const float dtheta_m = (drt * mass - rt * dmass) / (mass * mass);
        const float tend_th = mass * th_rate;
        const float dtend_th = dmass * th_rate + mass * dth_rate;
        const float first = coeff * tend_th;
        const float dfirst = dcoeff * tend_th + coeff * dtend_th;
        const float num = (rvord * theta_m) * out_q0;
        const float dnum = (rvord * dtheta_m) * out_q0 + (rvord * theta_m) * dout_q0;
        const float vapor = num / coeff;
        const float dvapor = (dnum * coeff - num * dcoeff) / (coeff * coeff);
        if (v_out_rtheta) v_out_rtheta[i] = first + vapor;
        if (d_out_rtheta) d_out_rtheta[i] = dfirst + dvapor;
    }
}

extern "C" __global__ void couple_cells_v841_f32_ad(
    const int nlev, const int ncells, const int nspecies, const float rvord,
    const float *v_rho, float *g_rho,
    const float *v_rtheta, float *g_rtheta,
    const float *v_q, float *g_q,
    const float *v_dtheta, float *g_dtheta,
    const float *const *v_rates, float *const *g_rates,
    float *v_out_rho, const float *gy_out_rho,
    float *v_out_rtheta, const float *gy_out_rtheta,
    float *v_out_q, const float *gy_out_q,
    int *invalid)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    const int plane = nlev * ncells;
    for (int k = 0; k < nlev; ++k) {
        const int i = k * ncells + cell;
        const float mass = v_rho[i];
        const float rt = v_rtheta[i];
        const float qt = v_q[i];
        const float th_rate = v_dtheta[i];

        if (v_out_rho) v_out_rho[i] = 0.0f;
        for (int s = 0; s < nspecies; ++s) {
            if (v_out_q) v_out_q[s * plane + i] = mass * v_rates[s][i];
        }
        const float out_q0 = mass * v_rates[0][i];
        const float coeff = 1.0f + rvord * qt;
        const float theta_m = rt / mass;
        const float tend_th = mass * th_rate;
        const float first = coeff * tend_th;
        const float vapor = ((rvord * theta_m) * out_q0) / coeff;
        if (v_out_rtheta) v_out_rtheta[i] = first + vapor;

        const float gy_rt = gy_out_rtheta ? gy_out_rtheta[i] : 0.0f;
        const float g_first = gy_rt;
        const float g_vapor = gy_rt;

        const float g_out_q0 = (gy_out_q ? gy_out_q[i] : 0.0f) + g_vapor * ((rvord * theta_m) / coeff);
        const float g_theta_m = g_vapor * ((rvord * out_q0) / coeff);
        const float g_coeff = g_first * tend_th - g_vapor * (vapor / coeff);
        const float g_tend_th = g_first * coeff;

        float g_mass = -g_theta_m * (rt / (mass * mass)) + g_tend_th * th_rate;
        for (int s = 0; s < nspecies; ++s) {
            const float gqs = (s == 0) ? g_out_q0 : (gy_out_q ? gy_out_q[s * plane + i] : 0.0f);
            g_mass += gqs * v_rates[s][i];
            if (g_rates && g_rates[s]) g_rates[s][i] += gqs * mass;
        }
        g_rho[i] = g_mass;
        g_rtheta[i] = g_theta_m / mass;
        g_dtheta[i] = g_tend_th * mass;
        g_q[i] = g_coeff * rvord;
        for (int s = 1; s < nspecies; ++s) {
            g_q[s * plane + i] = 0.0f;
        }
    }
}

// =========================================================================
// 3. recover_wsm6_v841_f32
// =========================================================================
extern "C" __global__ void recover_wsm6_v841_f32_tl(
    const int count, const int nspecies, const int nradius, const float rvord,
    const float *v_rho, const float *d_rho,
    const float *v_theta, const float *d_theta,
    const float *const *v_water, const float *const *d_water,
    const float *const *v_radius,
    float *v_rtheta, float *d_rtheta,
    float *v_scalars, float *d_scalars,
    int *invalid)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    for (int s = 0; s < nspecies; ++s) {
        if (v_scalars) v_scalars[s * count + i] = v_water[s][i];
        if (d_scalars) d_scalars[s * count + i] = (d_water && d_water[s]) ? d_water[s][i] : 0.0f;
    }
    const float w0 = v_water[0][i];
    const float dw0 = (d_water && d_water[0]) ? d_water[0][i] : 0.0f;
    const float qv = _prep_pos_q(w0);
    const float dqv = _prep_pos_q_mask(w0) * dw0;
    const float coeff = 1.0f + rvord * qv;
    const float dcoeff = rvord * dqv;
    const float rho = v_rho[i], drho = d_rho[i];
    const float th = v_theta[i], dth = d_theta[i];
    const float tc = th * coeff;
    const float dtc = dth * coeff + th * dcoeff;
    if (v_rtheta) v_rtheta[i] = rho * tc;
    if (d_rtheta) d_rtheta[i] = drho * tc + rho * dtc;
}

extern "C" __global__ void recover_wsm6_v841_f32_ad(
    const int count, const int nspecies, const int nradius, const float rvord,
    const float *v_rho, float *g_rho,
    const float *v_theta, float *g_theta,
    const float *const *v_water, float *const *g_water,
    const float *const *v_radius,
    float *v_rtheta, const float *gy_rtheta,
    float *v_scalars, const float *gy_scalars,
    int *invalid)
{
    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= count) return;
    for (int s = 0; s < nspecies; ++s) {
        if (v_scalars) v_scalars[s * count + i] = v_water[s][i];
    }
    const float w0 = v_water[0][i];
    const float qv = _prep_pos_q(w0);
    const float coeff = 1.0f + rvord * qv;
    const float rho = v_rho[i];
    const float th = v_theta[i];
    if (v_rtheta) v_rtheta[i] = rho * (th * coeff);

    const float gy_rt = gy_rtheta ? gy_rtheta[i] : 0.0f;
    g_rho[i] = gy_rt * (th * coeff);
    g_theta[i] = gy_rt * (rho * coeff);
    const float g_coeff = gy_rt * (rho * th);
    const float g_w0_extra = _prep_pos_q_mask(w0) * g_coeff * rvord;
    for (int s = 0; s < nspecies; ++s) {
        const float gws = (gy_scalars ? gy_scalars[s * count + i] : 0.0f) + (s == 0 ? g_w0_extra : 0.0f);
        if (g_water && g_water[s]) g_water[s][i] += gws;
    }
}

// =========================================================================
// 4. enforce_rw_endpoints_v841_f32
// =========================================================================
extern "C" __global__ void enforce_rw_endpoints_v841_f32_tl(
    const int nlev, const int ncells,
    const float *vin_rw, const float *din_rw,
    float *vout_rw, float *dout_rw)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    for (int k = 0; k <= nlev; ++k) {
        const int idx = k * ncells + cell;
        const bool ep = (k == 0 || k == nlev);
        if (vout_rw) vout_rw[idx] = ep ? 0.0f : vin_rw[idx];
        if (dout_rw) dout_rw[idx] = ep ? 0.0f : din_rw[idx];
    }
}

extern "C" __global__ void enforce_rw_endpoints_v841_f32_ad(
    const int nlev, const int ncells,
    const float *vin_rw, float *vout_rw,
    const float *gy_rw, float *gx_rw)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    for (int k = 0; k <= nlev; ++k) {
        const int idx = k * ncells + cell;
        const bool ep = (k == 0 || k == nlev);
        if (vout_rw) vout_rw[idx] = ep ? 0.0f : vin_rw[idx];
        if (gx_rw) gx_rw[idx] = ep ? 0.0f : (gy_rw ? gy_rw[idx] : 0.0f);
    }
}

// =========================================================================
// 5. acoustic_prepare_v841
// =========================================================================
extern "C" __global__ void acoustic_prepare_v841_tl(
    const int nlev, const int ncells, const int small_step,
    const float *vin_rwp, const float *din_rwp, float *vout_rwp, float *dout_rwp,
    const float *vin_rth, const float *din_rth, float *vout_rth, float *dout_rth,
    const float *vin_rth_old, const float *din_rth_old, float *vout_rth_old, float *dout_rth_old,
    const float *vin_rhopp, const float *din_rhopp, float *vout_rhopp, float *dout_rhopp,
    const float *vin_wwavg, const float *din_wwavg, float *vout_wwavg, float *dout_wwavg)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    for (int k = 0; k < nlev; ++k) {
        const int idx = k * ncells + cell;
        if (small_step == 1) {
            if (vout_rth_old) vout_rth_old[idx] = 0.0f;
            if (dout_rth_old) dout_rth_old[idx] = 0.0f;
            if (vout_rth) vout_rth[idx] = 0.0f;
            if (dout_rth) dout_rth[idx] = 0.0f;
            if (vout_rhopp) vout_rhopp[idx] = 0.0f;
            if (dout_rhopp) dout_rhopp[idx] = 0.0f;
        } else {
            if (vout_rth_old) vout_rth_old[idx] = vin_rth[idx];
            if (dout_rth_old) dout_rth_old[idx] = din_rth[idx];
            if (vout_rth) vout_rth[idx] = vin_rth[idx];
            if (dout_rth) dout_rth[idx] = din_rth[idx];
            if (vout_rhopp) vout_rhopp[idx] = vin_rhopp[idx];
            if (dout_rhopp) dout_rhopp[idx] = din_rhopp[idx];
        }
    }
    for (int k = 0; k <= nlev; ++k) {
        const int idx = k * ncells + cell;
        if (small_step == 1) {
            if (vout_rwp) vout_rwp[idx] = 0.0f;
            if (dout_rwp) dout_rwp[idx] = 0.0f;
            if (vout_wwavg) vout_wwavg[idx] = 0.0f;
            if (dout_wwavg) dout_wwavg[idx] = 0.0f;
        } else {
            if (vout_rwp) vout_rwp[idx] = vin_rwp[idx];
            if (dout_rwp) dout_rwp[idx] = din_rwp[idx];
            if (vout_wwavg) vout_wwavg[idx] = vin_wwavg[idx];
            if (dout_wwavg) dout_wwavg[idx] = din_wwavg[idx];
        }
    }
}

extern "C" __global__ void acoustic_prepare_v841_ad(
    const int nlev, const int ncells, const int small_step,
    const float *vin_rwp, float *vout_rwp, const float *gy_rwp, float *gx_rwp,
    const float *vin_rth, float *vout_rth, const float *gy_rth, float *gx_rth,
    const float *vin_rth_old, float *vout_rth_old, const float *gy_rth_old, float *gx_rth_old,
    const float *vin_rhopp, float *vout_rhopp, const float *gy_rhopp, float *gx_rhopp,
    const float *vin_wwavg, float *vout_wwavg, const float *gy_wwavg, float *gx_wwavg)
{
    const int cell = blockDim.x * blockIdx.x + threadIdx.x;
    if (cell >= ncells) return;
    for (int k = 0; k < nlev; ++k) {
        const int idx = k * ncells + cell;
        if (small_step == 1) {
            if (vout_rth_old) vout_rth_old[idx] = 0.0f;
            if (vout_rth) vout_rth[idx] = 0.0f;
            if (vout_rhopp) vout_rhopp[idx] = 0.0f;
            if (gx_rth_old) gx_rth_old[idx] = 0.0f;
            if (gx_rth) gx_rth[idx] = 0.0f;
            if (gx_rhopp) gx_rhopp[idx] = 0.0f;
        } else {
            if (vout_rth_old) vout_rth_old[idx] = vin_rth[idx];
            if (vout_rth) vout_rth[idx] = vin_rth[idx];
            if (vout_rhopp) vout_rhopp[idx] = vin_rhopp[idx];
            if (gx_rth_old) gx_rth_old[idx] = 0.0f;
            if (gx_rth) gx_rth[idx] = (gy_rth ? gy_rth[idx] : 0.0f) + (gy_rth_old ? gy_rth_old[idx] : 0.0f);
            if (gx_rhopp) gx_rhopp[idx] = gy_rhopp ? gy_rhopp[idx] : 0.0f;
        }
    }
    for (int k = 0; k <= nlev; ++k) {
        const int idx = k * ncells + cell;
        if (small_step == 1) {
            if (vout_rwp) vout_rwp[idx] = 0.0f;
            if (vout_wwavg) vout_wwavg[idx] = 0.0f;
            if (gx_rwp) gx_rwp[idx] = 0.0f;
            if (gx_wwavg) gx_wwavg[idx] = 0.0f;
        } else {
            if (vout_rwp) vout_rwp[idx] = vin_rwp[idx];
            if (vout_wwavg) vout_wwavg[idx] = vin_wwavg[idx];
            if (gx_rwp) gx_rwp[idx] = gy_rwp ? gy_rwp[idx] : 0.0f;
            if (gx_wwavg) gx_wwavg[idx] = gy_wwavg ? gy_wwavg[idx] : 0.0f;
        }
    }
}
