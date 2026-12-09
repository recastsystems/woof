// HREF-style ensemble post-processing kernels (rw-href).
//
// Methods follow NCEP's HREF v3 ensemble products (href_ensprod.fd and the
// EAS scripts), reimplemented here.  Fields are float32, x fastest, j from
// the south (GRIB2 scan mode 0x40).  A NaN marks a point a member does not
// cover; every reduction skips NaN members at that point.

#define NANF __int_as_float(0x7fc00000)

extern "C" {

// ---- regrid ---------------------------------------------------------------

// Bilinear gather from a source grid at fractional indices (fi, fj).
// Points outside the source grid, or touching a NaN source value, are NaN.
__global__ void href_regrid_bilinear(const float* __restrict__ src, int snx, int sny,
                                     const float* __restrict__ fi, const float* __restrict__ fj,
                                     float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float x = fi[p], y = fj[p];
    if (!(x >= 0.f && y >= 0.f && x <= (float)(snx - 1) && y <= (float)(sny - 1))) { out[p] = NANF; return; }
    int i0 = (int)floorf(x), j0 = (int)floorf(y);
    if (i0 >= snx - 1) i0 = snx - 2;
    if (j0 >= sny - 1) j0 = sny - 2;
    float a = x - (float)i0, b = y - (float)j0;
    float v00 = src[(size_t)j0 * snx + i0], v10 = src[(size_t)j0 * snx + i0 + 1];
    float v01 = src[(size_t)(j0 + 1) * snx + i0], v11 = src[(size_t)(j0 + 1) * snx + i0 + 1];
    out[p] = (1.f - a) * (1.f - b) * v00 + a * (1.f - b) * v10 + (1.f - a) * b * v01 + a * b * v11;
}

// Nearest-neighbour gather (categorical and extreme fields, as NCEP's
// wgrib2 -new_grid_interpolation neighbor).
__global__ void href_regrid_neighbor(const float* __restrict__ src, int snx, int sny,
                                     const float* __restrict__ fi, const float* __restrict__ fj,
                                     float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float x = fi[p], y = fj[p];
    if (!(x >= -0.5f && y >= -0.5f && x <= (float)snx - 0.5f && y <= (float)sny - 0.5f)) { out[p] = NANF; return; }
    int i = (int)floorf(x + 0.5f), j = (int)floorf(y + 0.5f);
    if (i > snx - 1) i = snx - 1;
    if (j > sny - 1) j = sny - 1;
    out[p] = src[(size_t)j * snx + i];
}

// Source grid-relative (u, v) to target grid-relative, through earth-relative.
// cs/ss: cos/sin of the source rotation angle at the target point;
// ct/st: the same for the target grid.
__global__ void href_rotate_winds(float* __restrict__ u, float* __restrict__ v,
                                  const float* __restrict__ cs, const float* __restrict__ ss,
                                  const float* __restrict__ ct, const float* __restrict__ st, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float ug = u[p], vg = v[p];
    float ue = cs[p] * ug + ss[p] * vg;
    float ve = -ss[p] * ug + cs[p] * vg;
    u[p] = ct[p] * ue - st[p] * ve;
    v[p] = st[p] * ue + ct[p] * ve;
}

// ---- member diagnostics ---------------------------------------------------

__global__ void href_speed(const float* __restrict__ u, const float* __restrict__ v, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    out[p] = sqrtf(u[p] * u[p] + v[p] * v[p]);
}

// Mean of nl planes (stack[l*n + p]), or of nl wind speeds from (u,v) plane
// pairs when speed != 0.  NaN if any plane is NaN.
__global__ void href_level_mean(const float* __restrict__ stack, int nl, float* __restrict__ out, int n, int speed) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float s = 0.f;
    for (int l = 0; l < nl; ++l) {
        float x;
        if (speed) { float a = stack[(size_t)(2 * l) * n + p], b = stack[(size_t)(2 * l + 1) * n + p]; x = sqrtf(a * a + b * b); }
        else x = stack[(size_t)l * n + p];
        s += x;
    }
    out[p] = s / (float)nl;
}

// NCEP llws.f get_llws: shear between the 10 m wind and the wind 2000 ft
// (609.6 m) above the surface, from isobaric u, v and height (levels from
// the bottom up).  Units m/s per 2000 ft.
__global__ void href_llws(const float* __restrict__ up, const float* __restrict__ vp, const float* __restrict__ hp, int lv,
                          const float* __restrict__ u10, const float* __restrict__ v10, const float* __restrict__ hsfc,
                          float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float uu = u10[p], vv = v10[p], hs = hsfc[p];
    if (isnan(uu) || isnan(vv) || isnan(hs)) { out[p] = NANF; return; }
#define H(k) hp[(size_t)(k) * n + p]
#define U(k) up[(size_t)(k) * n + p]
#define V(k) vp[(size_t)(k) * n + p]
    for (int k = 0; k < lv; ++k) if (isnan(H(k)) || isnan(U(k)) || isnan(V(k))) { out[p] = NANF; return; }
    // Fortran kp (0 = below the first level).  Fortran hp(k) is H(k-1) here.
    int kp = 0;
    float z1 = 10.f + hs;
    if (z1 < H(0)) kp = 0;
    else for (int k = 1; k <= lv - 1; ++k) if (z1 >= H(k - 1) && z1 < H(k)) kp = k;
    if (kp > lv - 1) kp = lv - 1;
    float hz1 = H(kp) - z1;                                   // hp(kp+1) - z1
    float u2 = uu, v2 = vv, dh = 0.f;
    if ((hz1 + 10.f) > 609.6f) {
        u2 = uu + (U(kp) - uu) * 599.6f / hz1;
        v2 = vv + (V(kp) - vv) * 599.6f / hz1;
    } else {
        for (int k = kp + 1; k <= lv - 1; ++k) {              // Fortran k = kp+1 .. lv-1
            dh += H(k) - H(k - 1);                            // hp(k+1) - hp(k)
            if ((dh + hz1 + 10.f) > 609.6f) {
                float z2 = hs + 609.6f;
                float rt = (z2 - H(k - 1)) / (H(k) - H(k - 1));
                u2 = U(k - 1) + (U(k) - U(k - 1)) * rt;
                v2 = V(k - 1) + (V(k) - V(k - 1)) * rt;
                break;
            }
        }
    }
    out[p] = fabsf(sqrtf((u2 - uu) * (u2 - uu) + (v2 - vv) * (v2 - vv)));
#undef H
#undef U
#undef V
}

// NCEP getflight.f flight_cond from total cloud, cloud base, terrain and
// visibility: 1 LIFR, 2 IFR, 3 MVFR, 4 VFR.
__global__ void href_flight(const float* __restrict__ tcdc, const float* __restrict__ cbase, const float* __restrict__ hsfc,
                            const float* __restrict__ vis, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float tc = tcdc[p], cb = cbase[p], hs = hsfc[p], vb = vis[p];
    if (isnan(tc) || isnan(hs) || isnan(vb)) { out[p] = NANF; return; }
    if (isnan(cb)) cb = -1.f;
    float ceil;
    if (tc >= 50.f && cb >= 0.f) { ceil = cb - hs; if (ceil < 0.f) ceil = 0.f; }
    else ceil = 20000.f;
    ceil *= 3.2808f; vb /= 1609.f;
    float f = 4.f;
    if (ceil < 500.f || vb < 1.f) f = 1.f;
    else if ((ceil >= 500.f && ceil < 1000.f) || (vb >= 1.f && vb < 3.f)) f = 2.f;
    else if ((ceil >= 1000.f && ceil <= 3000.f) || (vb >= 3.f && vb <= 5.f)) f = 3.f;
    else if (ceil > 3000.f || vb > 5.f) f = 4.f;
    out[p] = f;
}

// NCEP get_wind_rh_joint_prob.f: 1 where the 10 m wind >= tw and the 2 m RH
// <= trh ('^' operator), else 0.
__global__ void href_joint_wind_rh(const float* __restrict__ u10, const float* __restrict__ v10, const float* __restrict__ rh2,
                                   float tw, float trh, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float a = u10[p], b = v10[p], r = rh2[p];
    if (isnan(a) || isnan(b) || isnan(r)) { out[p] = NANF; return; }
    float w = sqrtf(a * a + b * b);
    out[p] = (w >= tw && r <= trh) ? 1.f : 0.f;
}

// NCEP Hains_index.f (ported as written, including its use of dt in the
// second-category bounds).  t925 stands in for the "t950" argument as in
// NCEP's driver, which reads 925 hPa.
__global__ void href_haines(const float* __restrict__ t925, const float* __restrict__ t850, const float* __restrict__ td850,
                            const float* __restrict__ t700, const float* __restrict__ td700, const float* __restrict__ t500,
                            const float* __restrict__ hsfc, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float a = t925[p], b = t850[p], c = td850[p], d = t700[p], e = td700[p], f = t500[p], h = hsfc[p];
    if (isnan(a) || isnan(b) || isnan(c) || isnan(d) || isnan(e) || isnan(f) || isnan(h)) { out[p] = NANF; return; }
    int k1, k2; float dt, dd;
    if (h < 300.f) {
        dt = a - b; dd = b - c;
        k1 = dt < 3.99f ? 1 : (dt < 7.99f ? 2 : 3);
        k2 = dd < 5.99f ? 1 : ((dd >= 5.99f && dt < 9.99f) ? 2 : 3);
    } else if (h < 1000.f) {
        dt = b - d; dd = b - c;
        k1 = dt < 5.99f ? 1 : (dt < 10.99f ? 2 : 3);
        k2 = dd < 5.99f ? 1 : ((dd >= 5.99f && dt < 12.99f) ? 2 : 3);
    } else {
        dt = d - f; dd = d - e;
        k1 = dt < 17.99f ? 1 : (dt < 21.99f ? 2 : 3);
        k2 = dd < 14.99f ? 1 : ((dd >= 14.99f && dt < 20.99f) ? 2 : 3);
    }
    out[p] = (float)(k1 + k2);
}

// Omega (Pa/s) from geometric vertical velocity w (m/s) on an isobaric
// level: omega = -rho g w, rho = p / (Rd T) (dry air).
__global__ void href_omega(const float* __restrict__ w, const float* __restrict__ t, float p_pa, float* __restrict__ out, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    out[q] = -(p_pa / (287.04f * t[q])) * 9.80665f * w[q];
}

// Dewpoint (K) from T (K) and RH (%): e = RH/100 * es(T), Bolton (1980)
// es = 6.112 exp(17.67 t / (t + 243.5)) hPa, inverted for Td.  RH is
// floored at 1e-3 % so the logarithm stays finite.
__global__ void href_dewpoint(const float* __restrict__ t, const float* __restrict__ rh, float* __restrict__ out, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    float tc = t[q] - 273.15f;
    float r = fmaxf(rh[q], 1e-3f) * 0.01f;
    float g = logf(r) + 17.67f * tc / (tc + 243.5f);
    out[q] = 243.5f * g / (17.67f - g) + 273.15f;
}

__global__ void href_diff(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, int n) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= n) return;
    out[q] = a[q] - b[q];
}

// ---- ensemble reductions (stack[m*n + p]) ----------------------------------

// Mean and population spread over the members that cover the point (util.f
// getmean, equal weights).
__global__ void href_mean_spread(const float* __restrict__ stack, int m, float* __restrict__ mean, float* __restrict__ sprd, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float s = 0.f; int c = 0;
    for (int k = 0; k < m; ++k) { float x = stack[(size_t)k * n + p]; if (!isnan(x)) { s += x; ++c; } }
    if (c == 0) { mean[p] = NANF; sprd[p] = NANF; return; }
    float mu = s / (float)c, q = 0.f;
    for (int k = 0; k < m; ++k) { float x = stack[(size_t)k * n + p]; if (!isnan(x)) q += (x - mu) * (x - mu); }
    mean[p] = mu; sprd[p] = sqrtf(q / (float)c);
}

// util.f get_cond_mean: mean and spread over members below `alarge`; where
// no member is below it the mean is alarge and the spread 0.
__global__ void href_cond_mean_spread(const float* __restrict__ stack, int m, float alarge,
                                      float* __restrict__ mean, float* __restrict__ sprd, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float s = 0.f; int c = 0, any = 0;
    for (int k = 0; k < m; ++k) { float x = stack[(size_t)k * n + p]; if (!isnan(x)) { any = 1; if (x < alarge) { s += x; ++c; } } }
    if (!any) { mean[p] = NANF; sprd[p] = NANF; return; }
    if (c == 0) { mean[p] = alarge; sprd[p] = 0.f; return; }
    float mu = s / (float)c, q = 0.f;
    for (int k = 0; k < m; ++k) { float x = stack[(size_t)k * n + p]; if (!isnan(x) && x < alarge) q += (x - mu) * (x - mu); }
    mean[p] = mu; sprd[p] = sqrtf(q / (float)c);
}

// Ensemble maximum over covering members.
__global__ void href_ens_max(const float* __restrict__ stack, int m, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float b = NANF; int c = 0;
    for (int k = 0; k < m; ++k) { float x = stack[(size_t)k * n + p]; if (!isnan(x)) { b = c ? fmaxf(b, x) : x; ++c; } }
    out[p] = b;
}

// util.f getprob: percent of covering members meeting the operator.
// op: 0 '>' (x >= t1), 1 '<' (x <= t1), 2 '=' (x == t1), 3 '-' (t1 <= x < t2).
__global__ void href_prob(const float* __restrict__ stack, int m, int op, float t1, float t2, float* __restrict__ out, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    int c = 0, hit = 0;
    for (int k = 0; k < m; ++k) {
        float x = stack[(size_t)k * n + p];
        if (isnan(x)) continue;
        ++c;
        bool h = op == 0 ? (x >= t1) : op == 1 ? (x <= t1) : op == 2 ? (x == t1) : (x >= t1 && x < t2);
        if (h) ++hit;
    }
    out[p] = c ? 100.f * (float)hit / (float)c : NANF;
}

// util.f neighborhood_max on the m planes of a stack: max within a circle of
// radius r (grid points), box clipped at the edges.
__global__ void href_nbr_max(const float* __restrict__ a, int m, int nx, int ny, float r, float* __restrict__ out) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny;
    if (q >= m * n) return;
    int k = q / n, p = q % n, ip = p % nx, jp = p / nx, ir = (int)r;
    const float* b = a + (size_t)k * n;
    float best = b[p];
    if (isnan(best)) { out[q] = NANF; return; }
    int i1 = max(ip - ir, 0), i2 = min(ip + ir, nx - 1), j1 = max(jp - ir, 0), j2 = min(jp + ir, ny - 1);
    for (int j = j1; j <= j2; ++j) for (int i = i1; i <= i2; ++i) {
        float d = sqrtf((float)((ip - i) * (ip - i)) + (float)((jp - j) * (jp - j)));
        float x = b[(size_t)j * nx + i];
        if (d <= r && x > best) best = x;   // NaN compares false
    }
    out[q] = best;
}

// util.f Gsmoothing: Gaussian-weighted average over the (2nbr+1)^2 box,
// renormalised at the edges and over covered (non-NaN) points.
__global__ void href_gsmooth(const float* __restrict__ a, int nx, int ny, int nbr, float s, float* __restrict__ out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nx * ny) return;
    if (isnan(a[p])) { out[p] = NANF; return; }
    int ip = p % nx, jp = p / nx;
    float f1 = 1.f / (3.14f * s * s), f2 = -0.5f / (s * s);
    int i1 = max(ip - nbr, 0), i2 = min(ip + nbr, nx - 1), j1 = max(jp - nbr, 0), j2 = min(jp + nbr, ny - 1);
    float gs = 0.f, ag = 0.f;
    for (int j = j1; j <= j2; ++j) for (int i = i1; i <= i2; ++i) {
        float x = a[(size_t)j * nx + i];
        if (isnan(x)) continue;
        float g = f1 * expf(f2 * (float)((ip - i) * (ip - i) + (jp - j) * (jp - j)));
        gs += g; ag += g * x;
    }
    out[p] = gs > 0.f ? ag / gs : 0.f;
}

// ---- ensemble agreement scale (EAS) ----------------------------------------

// ex[k][p] = member k at p >= t (NaN counts as not exceeding).
__global__ void href_exceed(const float* __restrict__ stack, int mn, float t, float* __restrict__ ex) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= mn) return;
    float x = stack[q];
    ex[q] = (!isnan(x) && x >= t) ? 1.f : 0.f;
}

// Row prefix sums: pre[(k*ny + j)*(nx+1) + i] = sum of ex over i' < i.
__global__ void href_row_prefix(const float* __restrict__ ex, int rows, int nx, float* __restrict__ pre) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const float* row = ex + (size_t)r * nx;
    float* o = pre + (size_t)r * (nx + 1);
    float s = 0.f; o[0] = 0.f;
    for (int i = 0; i < nx; ++i) { s += row[i]; o[i + 1] = s; }
}

// Count of exceedances within a circle of radius R grid points (i^2+j^2 <=
// R^2), zero outside the grid: scipy fftconvolve(mode='same') with the EAS
// footprint.  cnt[k*n + p].
__global__ void href_circle_count(const float* __restrict__ pre, int m, int nx, int ny, int R, float* __restrict__ cnt) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny;
    if (q >= m * n) return;
    int k = q / n, p = q % n, ip = p % nx, jp = p / nx;
    float s = 0.f;
    for (int dj = -R; dj <= R; ++dj) {
        int j = jp + dj;
        if (j < 0 || j >= ny) continue;
        int w = (int)floorf(sqrtf((float)(R * R - dj * dj)) + 1e-4f);
        int i1 = max(ip - w, 0), i2 = min(ip + w, nx - 1);
        const float* o = pre + ((size_t)k * ny + j) * (nx + 1);
        s += o[i2 + 1] - o[i1];
    }
    cnt[q] = s;
}

// One EAS radius step: frac = round(count)/fsum per member; dij mean over
// member pairs; optrad = r where dij <= alpha.  On the first (largest)
// radius fracsum is stored.
__global__ void href_eas_step(const float* __restrict__ cnt, int m, float fsum, float alpha, float r, int first,
                              float* __restrict__ optrad, float* __restrict__ fracsum, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float fr[32];
    int mm = m > 32 ? 32 : m;
    float fs = 0.f;
    for (int k = 0; k < mm; ++k) { fr[k] = rintf(cnt[(size_t)k * n + p]) / fsum; fs += fr[k]; }
    if (first) fracsum[p] = fs;
    int npair = mm * (mm - 1) / 2;
    if (npair == 0) return;
    float d = 0.f;
    for (int a = 0; a < mm - 1; ++a) for (int b = a + 1; b < mm; ++b) {
        float x = fr[a], y = fr[b];
        d += (x > 0.f && y > 0.f) ? (x - y) * (x - y) / (x * x + y * y) : 1.f;
    }
    d /= (float)npair;
    if (d <= alpha) optrad[p] = r;
}

// scipy.ndimage.gaussian_filter along one axis (mode 'reflect', truncate 4).
__global__ void href_gauss_axis(const float* __restrict__ a, int nx, int ny, float sigma, int axis, float* __restrict__ out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= nx * ny) return;
    int ip = p % nx, jp = p / nx;
    int rad = (int)(4.f * sigma + 0.5f);
    float ws = 0.f, s = 0.f;
    int len = axis == 0 ? nx : ny, c = axis == 0 ? ip : jp;
    for (int d = -rad; d <= rad; ++d) {
        float w = expf(-0.5f * (float)(d * d) / (sigma * sigma));
        int t = c + d;
        while (t < 0 || t >= len) { if (t < 0) t = -t - 1; if (t >= len) t = 2 * len - t - 1; }
        float x = axis == 0 ? a[(size_t)jp * nx + t] : a[(size_t)t * nx + ip];
        ws += w; s += w * x;
    }
    out[p] = s / ws;
}

// Final EAS probability: the optimal radius selects which footprint's
// member-summed count gives the probability (make_easfracqpf_combo.py).
// cnts holds the member-summed counts for the 7 radii (10..100 km), fsums
// their footprint sizes.  Rows/columns within `edge` points of the boundary
// are 0, as in NCEP's loop bounds.
__global__ void href_eas_final(const float* __restrict__ optrad, const float* __restrict__ cnts, const float* __restrict__ fsums,
                               int m, int nx, int ny, int edge, float* __restrict__ out) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    int n = nx * ny;
    if (p >= n) return;
    int ip = p % nx, jp = p / nx;
    if (jp < edge || jp >= ny - edge || ip < edge || ip >= nx - edge) { out[p] = 0.f; return; }
    float rad = (float)(int)optrad[p];
    int b;
    if (rad >= 2.5f && rad < 17.5f) b = 0;
    else if (rad >= 17.5f && rad < 32.5f) b = 1;
    else if (rad >= 32.5f && rad < 47.5f) b = 2;
    else if (rad >= 47.5f && rad < 62.5f) b = 3;
    else if (rad >= 62.5f && rad < 77.5f) b = 4;
    else if (rad >= 77.5f && rad < 92.5f) b = 5;
    else if (rad >= 92.5f) b = 6;
    else { out[p] = 0.f; return; }
    out[p] = 100.f * cnts[(size_t)b * n + p] / (fsums[b] * (float)m);
}

// Member-summed plane of a [m][n] stack.
__global__ void href_sum_members(const float* __restrict__ cnt, int m, float* __restrict__ dst, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    float s = 0.f;
    for (int k = 0; k < m; ++k) s += cnt[(size_t)k * n + p];
    dst[p] = s;
}

// a = val where key == kv.
__global__ void href_where_eq(float* __restrict__ a, const float* __restrict__ key, float kv, float val, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    if (key[p] == kv) a[p] = val;
}

// a = 0 where key < kmin.
__global__ void href_zero_below(float* __restrict__ a, const float* __restrict__ key, float kmin, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n) return;
    if (key[p] < kmin) a[p] = 0.f;
}

}  // extern "C"
