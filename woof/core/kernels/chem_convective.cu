// WRF v4.7.1 chem/module_ctrans_grell.F: GRELLDRVCT and CUP_ct, deep arm, with
// the Grell-Devenyi column routines they call (phys/module_cu_gd.F).
//
// The scheme takes the convective rain rate of whatever cumulus scheme ran,
// rebuilds the cloud that rains it (origin level, base, top, updraft and
// downdraft mass flux profiles), scales the base mass flux to that rain and
// carries every species up the updraft, down the downdraft and down with the
// compensating subsidence, removing the scavenged part with the rain.
//
// One thread per column; levels are 1-based as in the Fortran. Per-level
// arrays live in a global work slice (NWORK volumes per column), not in the
// thread frame. The operations keep the source's order, and the unit compiles
// without contraction (gpuwm.core.kernels _NO_FMAD_MODULES).
//
// Two places where the source reads what it never set or divides by nothing:
//  - `dens` in the Henry's-law partition of a gas is assigned only under the
//    aqueous-chemistry mechanisms (:1701, :1818); here it is that same
//    expression, for every run.
//  - a cloud whose rain and downdraft evaporation leave no positive net
//    condensate (pwav + edt*pwev <= 0) has no base mass flux that rains
//    `pre`; it is skipped.

enum { WZ, WHE, WHES, WQES, WQ, WCD, WDBY, WZU, WZD, WCDD, WCLW, WEVAP,
       WUP, WDD, WPW, WPWD, WTEND, NWORK };

struct Column {
    const float *t_, *p_;
    float* work;
    int c, nc, slot, ncol, nz;
    float z1, psur, xl, rv, cp;

    __device__ float& w(int v, int k) const {
        return work[((long long)v * nz + (k - 1)) * ncol + slot];
    }
    __device__ float t(int k) const { return t_[(long long)(k - 1) * nc + c]; }
    __device__ float p(int k) const { return p_[(long long)(k - 1) * nc + c] * .01f; }
    // cup_env_clev (module_cu_gd.F:2483): values on model cloud levels.
    __device__ float mid(int v, int k) const {
        return k == 1 ? w(v, 1) : .5f * (w(v, k - 1) + w(v, k));
    }
    __device__ float hes_cup(int k) const { return mid(WHES, k); }
    __device__ float he_cup(int k) const {
        const float he = mid(WHE, k), hes = mid(WHES, k);
        return k > 1 && he > hes ? hes : he;
    }
    __device__ float qes_cup(int k) const { return mid(WQES, k); }
    __device__ float q_cup(int k) const { return mid(WQ, k); }
    __device__ float z_cup(int k) const {
        return k == 1 ? .5f * (w(WZ, 1) + z1) : .5f * (w(WZ, k - 1) + w(WZ, k));
    }
    __device__ float p_cup(int k) const {
        return k == 1 ? .5f * (p(1) + psur) : .5f * (p(k - 1) + p(k));
    }
    __device__ float gamma_cup(int k) const {
        const float tc = k == 1 ? t(1) : .5f * (t(k - 1) + t(k));
        return (xl / cp) * (xl / (rv * tc * tc)) * qes_cup(k);
    }
    // cup_minimi (:3397)
    __device__ int minimum_of_hes(int ks, int kend) const {
        int kt = ks;
        float x = hes_cup(ks);
        const int stop = kend > ks + 1 ? kend : ks + 1;
        for (int k = ks + 1; k <= stop && k <= nz; ++k) {
            const float a = hes_cup(k);
            if (a < x) { x = a; kt = k; }
        }
        return kt;
    }
};

// Rain rate of the step (mm s-1), as dyn_em/module_convtrans_prep.F makes
// RAINCV_B: the step's own rate through the first averaging window, then the
// mean of the last completed window. The total convective rain is what every
// cumulus scheme leaves behind, held rate or per-call increment alike.
extern "C" __global__ void chem_convective_rain(
    const float* rainc, float* start, float* previous, float* rate, float* seconds,
    float dt, int opening, int first, int close, int n)
{
    const int c = blockDim.x * blockIdx.x + threadIdx.x;
    if (c >= n) return;
    const float now = rainc[c];
    if (opening) {
        start[c] = previous[c] = now;
        rate[c] = 0.f;
        seconds[c] = dt;
        return;
    }
    const float fell = now - previous[c];
    previous[c] = now;
    seconds[c] += dt;
    if (first) rate[c] = fmaxf(fell, 0.f) / dt;
    if (close) {
        rate[c] = fmaxf(now - start[c], 0.f) / seconds[c];
        start[c] = now;
        seconds[c] = 0.f;
    }
}

extern "C" __global__ void chem_convective(
    const unsigned long long* fields, const float* fraction, const float* henry,
    const float* rate, const float* t, const float* qv, const float* p,
    const float* u, const float* v, const float* surface_z, float* work,
    float dt, float xl, float rv, float cp, float g,
    int nz, int nc, int nr, int first_column, int ncol)
{
    const int slot = blockDim.x * blockIdx.x + threadIdx.x;
    const int c = first_column + slot;
    if (slot >= ncol || c >= nc) return;
    const float pre = rate[c];
    if (!(pre > 0.f)) return;

    Column q;
    q.t_ = t; q.p_ = p; q.work = work;
    q.c = c; q.nc = nc; q.slot = slot; q.ncol = ncol; q.nz = nz;
    q.z1 = surface_z[c]; q.xl = xl; q.rv = rv; q.cp = cp;
    q.psur = q.p(1);            // GRELLDRVCT:213, the lowest mass level's
    const float z1 = q.z1;

    const float tcrit = 258.f;
    const float entr = .2f / 12000.f;       // mentr_rate
    const float entrd = 0.f;                // mentrd_rate
    const float edtmax = .8f, edtmin = .2f;

    // cup_env (:2345)
    {
        const float ht1 = xl / cp, ht2 = 2.834e6f / cp;
        const float be1 = __fdiv_rn(.622f * ht1, .286f), be2 = __fdiv_rn(.622f * ht2, .286f);
        const float ae1 = __fdiv_rn(be1, 273.f) + logf(610.71f), ae2 = __fdiv_rn(be2, 273.f) + logf(610.71f);
        float tv_below = 0.f, lp_below = 0.f, z = 0.f;
        for (int k = 1; k <= nz; ++k) {
            const float tk = q.t(k), pk = q.p(k);
            const float e = tk <= tcrit ? expf(ae2 - be2 / tk) : expf(ae1 - be1 / tk);
            float qes = .622f * e / (100.f * pk - e);
            if (qes <= 1.e-8f) qes = 1.e-8f;
            float qk = qv[(long long)(k - 1) * nc + c];
            if (qk < 1.e-8f) qk = 1.e-8f;
            if (qk > qes) qk = qes;
            const float tv = tk + .608f * qk * tk, lp = logf(pk);
            if (k == 1) {
                z = fmaxf(0.f, z1) - __fdiv_rn((lp - logf(q.psur)) * 287.f * tv, 9.81f);
            } else {
                const float tvbar = .5f * tv + .5f * tv_below;
                z = z - __fdiv_rn((lp - lp_below) * 287.f * tvbar, 9.81f);
            }
            tv_below = tv; lp_below = lp;
            float he = 9.81f * z + 1004.f * tk + 2.5e6f * qk;
            const float hes = 9.81f * z + 1004.f * tk + 2.5e6f * qes;
            if (he >= hes) he = hes;
            q.w(WZ, k) = z; q.w(WQES, k) = qes; q.w(WQ, k) = qk;
            q.w(WHE, k) = he; q.w(WHES, k) = hes;
            q.w(WCD, k) = .1f * entr;
            q.w(WZU, k) = 0.f; q.w(WZD, k) = 0.f; q.w(WCDD, k) = 0.f;
            q.w(WCLW, k) = 0.f; q.w(WEVAP, k) = 0.f; q.w(WDBY, k) = 0.f;
        }
    }

    // Highest origin level and the level the downdraft detrains below.
    int kbmax = 1, kdet = 1;
    for (int k = 1; k <= nz - 2; ++k)
        if (q.z_cup(k) > 4000.f + z1) { kbmax = k; break; }
    for (int k = 1; k <= nz; ++k)
        if (q.z_cup(k) > 1250.f + z1) { kdet = k; break; }

    // Updraft origin (cup_MAXIMI, :3336) and cloud base (cup_kbcon, :3084).
    int k22 = 3;
    {
        float x = q.he_cup(3);
        for (int k = 3; k <= kbmax; ++k) {
            const float a = q.he_cup(k);
            if (a >= x) { x = a; k22 = k; }
        }
    }
    if (k22 >= kbmax) return;
    int kbcon = k22;
    for (;;) {
        if (q.he_cup(k22) < q.hes_cup(kbcon)) {
            if (++kbcon > kbmax + 2 || kbcon > nz) return;
            continue;
        }
        if (kbcon - k22 == 1) break;
        if (-q.p_cup(kbcon) + q.p_cup(k22) > 175.f) {
            kbcon = ++k22;
            continue;
        }
        break;
    }

    // More detrainment in stable layers.
    {
        const int kstabm = nz - 1;
        const int kstabi = q.minimum_of_hes(kbcon, kstabm);
        if (kstabm - 1 > kstabi)
            for (int k = kstabi; k <= kstabm - 1; ++k) {
                float cd = q.w(WCD, k - 1) + 1.5f * entr;
                if (cd > 10.f * entr) cd = 10.f * entr;
                q.w(WCD, k) = cd;
            }
    }

    // In-cloud moist static energy (cup_up_he, :3810) and top (cup_ktop, :3264).
    int ktop = 1;
    {
        const float hkb = q.he_cup(k22);
        q.w(WDBY, kbcon) = hkb - q.hes_cup(kbcon);
        float hc = hkb;
        for (int k = kbcon + 1; k <= nz - 1; ++k) {
            const float dz = q.z_cup(k) - q.z_cup(k - 1), cd = q.w(WCD, k);
            hc = (hc * (1.f - .5f * cd * dz) + entr * dz * q.w(WHE, k - 1))
                 / (1.f + entr * dz - .5f * cd * dz);
            const float dby = hc - q.hes_cup(k);
            if (dby <= 0.f) { ktop = k - 1; break; }
            q.w(WDBY, k) = dby;
        }
        if (ktop == 1) return;
    }

    // Downdraft origin.
    int jmin;
    {
        float ztop = (q.z_cup(ktop) - z1) * .6f;
        ztop = fminf(ztop + z1, 3000.f + z1);
        int kzdown = 0;
        for (int k = 1; k <= nz; ++k)
            if (q.z_cup(k) > ztop) { kzdown = k; break; }
        jmin = q.minimum_of_hes(k22, kzdown);
        if (jmin <= 3) return;
        bool buoyant = true;
        while (buoyant) {
            buoyant = false;
            if (jmin - 1 < kdet) kdet = jmin - 1;
            if (jmin >= ktop - 1) jmin = ktop - 2;
            if (jmin <= 3) return;
            const float held = q.hes_cup(jmin);
            float dh = 0.f;
            for (int k = jmin - 1; k >= 1; --k) {
                const float dz = q.z_cup(k + 1) - q.z_cup(k);
                dh = dh + dz * (held - q.hes_cup(k));
                if (dh > 0.f) {
                    if (--jmin <= 3) return;
                    buoyant = true;
                    break;
                }
            }
        }
    }
    if (-q.z_cup(kbcon) + q.z_cup(ktop) < 500.f) return;

    // Normalized mass fluxes (cup_up_nms :4063, cup_dd_nms :1826).
    for (int k = k22; k <= kbcon; ++k) q.w(WZU, k) = 1.f;
    for (int k = kbcon + 1; k <= ktop; ++k) {
        const float dz = q.z_cup(k) - q.z_cup(k - 1);
        q.w(WZU, k) = q.w(WZU, k - 1) * (1.f + (entr - q.w(WCD, k)) * dz);
    }
    {
        const float perc = .03f, a = 1.f - perc;
        const float zdet = perc * (q.z_cup(kdet) - z1);
        q.w(WZD, jmin) = 1.f;
        for (int k = jmin - 1; k >= 1; --k) {
            const float dz = q.z_cup(k + 1) - q.z_cup(k);
            if (k <= kdet)
                q.w(WCDD, k) = entrd + (1.f - (a * (q.z_cup(k) - z1) + zdet)
                               / (a * (q.z_cup(k + 1) - z1) + zdet)) / dz;
            q.w(WZD, k) = q.w(WZD, k + 1) * (1.f + (entrd - q.w(WCDD, k)) * dz);
        }
    }

    // Downdraft energy and moisture (cup_dd_he :1600, cup_dd_moisture :1696).
    float pwev = 0.f;
    {
        float hcd = q.hes_cup(jmin);
        float qcd = q.q_cup(jmin);
        const float pwd0 = fminf(0.f, qcd - q.qes_cup(jmin));
        q.w(WEVAP, jmin) = pwd0;
        pwev = pwev + pwd0;
        qcd = q.qes_cup(jmin);
        float bu = (q.z_cup(jmin + 1) - q.z_cup(jmin)) * (hcd - q.hes_cup(jmin));
        for (int k = jmin - 1; k >= 1; --k) {
            const float dz = q.z_cup(k + 1) - q.z_cup(k), cdd = q.w(WCDD, k);
            const float keep = 1.f - .5f * cdd * dz, over = 1.f + entrd * dz - .5f * cdd * dz;
            hcd = (hcd * keep + entrd * dz * q.w(WHE, k)) / over;
            qcd = (qcd * keep + entrd * dz * q.w(WQ, k)) / over;
            const float dh = hcd - q.hes_cup(k), gam = q.gamma_cup(k);
            bu = bu + dz * dh;
            const float qrcd = q.qes_cup(k) + (1.f / xl) * (gam / (1.f + gam)) * dh;
            float dqeva = qcd - qrcd;
            if (dqeva > 0.f) dqeva = 0.f;
            const float pwd = q.w(WZD, k) * dqeva;
            q.w(WEVAP, k) = pwd;
            qcd = qrcd;
            pwev = pwev + pwd;
        }
        if (pwev == 0.f || bu >= 0.f) return;
    }

    // Updraft moisture (cup_up_moisture, :3911).
    const float c0 = .002f;
    float pwav = 0.f;
    {
        float qc = q.q_cup(k22);
        if (kbcon == k22) qc = q.qes_cup(kbcon - 1);
        for (int k = kbcon; k <= ktop; ++k) {
            const float dz = q.z_cup(k) - q.z_cup(k - 1), cd = q.w(WCD, k), zu = q.w(WZU, k);
            qc = (qc * (1.f - .5f * cd * dz) + entr * dz * q.w(WQ, k - 1))
                 / (1.f + entr * dz - .5f * cd * dz);
            const float gam = q.gamma_cup(k);
            const float qrch = q.qes_cup(k) + (1.f / xl) * (gam / (1.f + gam)) * q.w(WDBY, k);
            q.w(WCLW, k) = qc - qrch;
            float qrc = (qc - qrch) / (1.f + c0 * dz * zu);
            if (qrc < 0.f) qrc = 0.f;
            const float pw = c0 * dz * qrc * zu;
            qc = qrc + qrch;
            pwav = pwav + pw;
        }
    }

    // Downdraft strength from the wind shear (cup_dd_edt, :1479).
    float edt;
    {
        float vws = 0.f, sdp = 0.f;
        for (int k = kbcon; k <= ktop && k <= nz - 1; ++k) {
            const long long at = (long long)(k - 1) * nc + c, up = at + nc;
            const float dz = q.w(WZ, k + 1) - q.w(WZ, k);
            const float dp = q.p(k) - q.p(k + 1);
            vws = vws + (fabsf((u[up] - u[at]) / dz) + fabsf((v[up] - v[at]) / dz)) * dp;
            sdp = sdp + q.p(k) - q.p(k + 1);
        }
        const float sh = 1.e3f * vws / sdp;
        float pef = 1.591f - .639f * sh + .0953f * (sh * sh) - .00496f * (sh * sh * sh);
        if (pef > edtmax) pef = edtmax;
        if (pef < edtmin) pef = edtmin;
        const float zkbc = q.w(WZ, kbcon) * 3.281e-3f;
        float prezk = .02f;
        if (zkbc > 3.f)
            prezk = .96729352f + zkbc * (-.70034167f + zkbc * (.162179896f + zkbc
                    * (-1.2569798e-2f + zkbc * (4.2772e-4f - zkbc * 5.44e-6f))));
        if (zkbc > 25.f) prezk = 2.4f;
        float pefb = 1.f / (1.f + prezk);
        if (pefb > edtmax) pefb = edtmax;
        if (pefb < edtmin) pefb = edtmin;
        edt = 1.f - .5f * (pefb + pef);
        edt = -edt * pwav / pwev;
        if (edt > edtmax) edt = edtmax;
        if (edt < edtmin) edt = edtmin;
    }

    // Base mass flux that rains `pre`, and the part of the rain each level evaporates.
    const float net = pwav + edt * pwev;
    if (!(net > 0.f)) return;
    const float xmb = pre / net;
    for (int k = 1; k <= nz; ++k)
        q.w(WEVAP, k) = k <= ktop ? -edt * q.w(WEVAP, k) / pwav : 0.f;

    const float epsilc = 1.e-30f;
    for (int r = 0; r < nr; ++r) {
        float* chem = (float*)fields[r];
#define CHEM(k) chem[(long long)((k) - 1) * nc + c]
#define TRACER(k) fmaxf(epsilc, CHEM(k))
#define TRE_CUP(k) ((k) == 1 ? TRACER(1) : .5f * (TRACER((k) - 1) + TRACER(k)))
        // Updraft (cup_up_tracer, :1464) with rain scavenging.
        const float origin = TRE_CUP(k22);
        for (int k = 1; k <= nz; ++k) {
            q.w(WPW, k) = 0.f;
            q.w(WPWD, k) = 0.f;
            q.w(WTEND, k) = 0.f;
            q.w(WUP, k) = k >= k22 && k <= kbcon - 1 ? origin : TRE_CUP(k);
        }
        for (int k = kbcon; k <= ktop + 1 && k <= nz - 1; ++k) {
            const float dz = q.z_cup(k) - q.z_cup(k - 1), cd = q.w(WCD, k), zu = q.w(WZU, k);
            float up = (q.w(WUP, k - 1) * (1.f - .5f * cd * dz) + entr * dz * TRACER(k - 1))
                       / (1.f + entr * dz - .5f * cd * dz);
            up = fmaxf(1.e-16f, up);
            float taken = fraction[r];
            if (henry[2 * r] > 0.f) {       // aq_frac (:1994): Henry's law
                const float dens = __fdiv_rn(.1f * q.p(k) / q.t(k) * 28.966f, 8.314472f);
                const float water = fmaxf(q.w(WCLW, k), 0.f) * dens;
                const float kh = henry[2 * r] * expf(henry[2 * r + 1]
                                 * (1.f / q.t(k) - 1.f / 298.f)) * 101.325f;
                const float air = 1.f / (8.31446f * q.t(k));
                const float aq = kh * __fdiv_rn(water, 1000.f);
                taken = fminf(1.f, fmaxf(0.f, aq / (aq + air)));
            }
            if (taken > 0.f) {
                const float dissolved = taken * up, gas = up - dissolved;
                const float held = (up - gas) / (1.f + c0 * dz * zu);
                q.w(WPW, k) = c0 * dz * held * zu;
                up = held + gas;
            }
            q.w(WUP, k) = up;
        }
        // Rain evaporating on its way down, then the downdraft (cup_dd_tracer, :2120).
        for (int k = nz; k >= 1; --k) {
            float condensate = q.w(WPW, k);
            if (condensate == 0.f) continue;
            for (int j = k; j >= 1; --j) {
                const float evaporate = condensate * q.w(WEVAP, j);
                q.w(WPWD, j) = q.w(WPWD, j) + evaporate;
                condensate = fmaxf(0.f, condensate - evaporate);
            }
        }
        for (int k = jmin; k <= nz; ++k) q.w(WDD, k) = TRE_CUP(k);
        for (int k = jmin - 1; k >= 1; --k) {
            const float dz = q.z_cup(k + 1) - q.z_cup(k), cdd = q.w(WCDD, k);
            q.w(WDD, k) = (q.w(WDD, k + 1) * (1.f - .5f * cdd * dz) + entrd * dz * TRACER(k))
                          / (1.f + entrd * dz - .5f * cdd * dz);
        }
        for (int k = 1; k <= nz; ++k) q.w(WDD, k) = q.w(WDD, k) + q.w(WPWD, k);

        // Lowest layer (cup_dellabot_tr, :1181; its p_cup is the mass-level p).
        {
            const float dz = q.z_cup(2) - q.z_cup(1), dp = 100.f * (q.p(1) - q.p(2));
            const float detdo1 = edt * q.w(WZD, 2) * q.w(WCDD, 1) * dz;
            const float detdo2 = edt * q.w(WZD, 1);
            const float entdo = edt * q.w(WZD, 2) * entrd * dz;
            const float subin = -edt * q.w(WZD, 2);
            q.w(WTEND, 1) = (detdo1 * .5f * (q.w(WDD, 1) + q.w(WDD, 2)) + detdo2 * q.w(WDD, 1)
                             + subin * TRE_CUP(2) - entdo * TRACER(1)) * g / dp * xmb;
        }
        // Everywhere else (cup_dellas_tr, :1255).
        const float at_jmin = TRE_CUP(jmin);
        for (int k = 2; k <= ktop && k <= nz - 1; ++k) {
            const float dz = q.z_cup(k + 1) - q.z_cup(k);
            const float zdu = q.w(WZD, k + 1), zdk = q.w(WZD, k);
            const float zuu = q.w(WZU, k + 1), zuk = q.w(WZU, k);
            float detdo = edt * q.w(WCDD, k) * dz * zdu;
            const float entdo = edt * entrd * dz * zdu;
            float subin = zuu - zdu * edt;
            float entup = 0.f, detup = 0.f;
            if (k >= kbcon && k < ktop) {
                entup = entr * dz * zuk;
                detup = q.w(WCD, k + 1) * dz * zuk;
            }
            const float subdown = zuk - zdk * edt;
            const float entdoj = k == jmin ? edt * zdk : 0.f;
            const float entupk = k == k22 - 1 ? q.w(WZU, k22) : 0.f;
            if (k > kdet) detdo = 0.f;
            float detupk = 0.f;
            if (k == ktop) { detupk = q.w(WZU, ktop); subin = 0.f; }
            const float dp = 100.f * (q.p_cup(k - 1) - q.p_cup(k));
            q.w(WTEND, k) = (subin * TRACER(k + 1) - subdown * TRACER(k)
                             + detup * .5f * (q.w(WUP, k + 1) + q.w(WUP, k))
                             + detdo * .5f * (q.w(WDD, k + 1) + q.w(WDD, k))
                             - entup * TRACER(k) - entdo * TRACER(k)
                             - entupk * origin - entdoj * at_jmin
                             + detupk * q.w(WUP, ktop)) * g / dp * xmb;
        }

        // neg_check_ct (:2293): one factor per column keeps every level
        // inside the column's own range.
        float lowest = TRACER(1), highest = TRACER(1);
        for (int k = 2; k <= nz - 1; ++k) {
            lowest = fminf(lowest, TRACER(k));
            highest = fmaxf(highest, TRACER(k));
        }
        lowest = fmaxf(lowest, epsilc);
        for (int bound = 0; bound < 2; ++bound) {
            float scale = 1.f;
            for (int k = 1; k <= ktop; ++k) {
                const float tend = q.w(WTEND, k), tr = TRACER(k), after = tr + tend * dt;
                const float limit = bound ? highest : lowest;
                if (bound ? (tend > 0.f && after > limit) : (tend < 0.f && after < limit)) {
                    scale = fminf(scale, (limit - tr) / dt / tend);
                    scale = fmaxf(scale, 0.f);
                }
            }
            for (int k = 1; k <= ktop; ++k) q.w(WTEND, k) = q.w(WTEND, k) * scale;
        }
        for (int k = 1; k <= nz; ++k)
            CHEM(k) = fmaxf(epsilc, CHEM(k) + q.w(WTEND, k) * dt);
#undef TRE_CUP
#undef TRACER
#undef CHEM
    }
}
