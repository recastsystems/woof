// gfs_v17 start door: the GPU side of the GFS v17 initial state on the MPAS mesh.
//
// Three kernel families:
//   remap_gauss_masked   GFS analysis (Gaussian or regular lat-lon source grid) -> MPAS cells, surface-type aware:
//                        bilinear over the four surrounding source points of the cell's own surface type, then the
//                        nearest source point of that type when none of the four has it (the chgres_cube recipe:
//                        masked bilinear, then search).  Categorical fields take the nearest same-type point only.
//   vinterp_logp         isobaric analysis profiles (already on the cells) -> MPAS layer pressures, linear in ln p,
//                        held constant above the top analysis level and below the bottom one.
//   noahmp_cold_start    the Noah-MP cold start of ccpp-physics GFS_phys_time_vary.fv3.F90 (8b1a00854f, lines
//                        383-643, function find_eq_smc 674-693), column for column, in double (strict) or float
//                        (fast).  Apache-2.0 source; see NOTICE.
//
// Everything is one thread per MPAS cell; nothing here leaves the card except the finished fields.

#ifndef GFS_V17_START_REAL
#define GFS_V17_START_REAL double
#endif
typedef GFS_V17_START_REAL real;

extern "C" {

// ---------------------------------------------------------------------------------------------------------------
// Horizontal remap
// ---------------------------------------------------------------------------------------------------------------
// src grid: nx longitudes lon0 + i*dlon (degrees, global, periodic); ny latitudes slat[j] (degrees, monotone either way).
// stype[j*nx+i]: source surface class bit (1 open sea, 2 land, 4 sea ice) - the analysis's own slmsk as 1<<slmsk.
// want[c]: bit set of acceptable source classes for cell c (7 = any).
// src: nf fields, each ny*nx doubles (field-major).  out: nf fields, each n doubles.
// how[c]: 0 masked bilinear, 1 nearest same-type, 2 no source point of the type within maxr rings (out = NaN).

__device__ __forceinline__ int wrapi(int i, int nx) { i %= nx; return i < 0 ? i + nx : i; }

__device__ __forceinline__ double chord2(double la1, double lo1, double la2, double lo2) {
    // squared chord on the unit sphere (monotone in great-circle distance), radians in
    double x1 = cos(la1) * cos(lo1), y1 = cos(la1) * sin(lo1), z1 = sin(la1);
    double x2 = cos(la2) * cos(lo2), y2 = cos(la2) * sin(lo2), z2 = sin(la2);
    double dx = x1 - x2, dy = y1 - y2, dz = z1 - z2;
    return dx * dx + dy * dy + dz * dz;
}

__global__ void remap_gauss_masked(int n, const double* __restrict__ clat, const double* __restrict__ clon,
                                   const unsigned char* __restrict__ want,
                                   int nx, int ny, const double* __restrict__ slat, double lon0, double dlon,
                                   const unsigned char* __restrict__ stype,
                                   int nf, const double* __restrict__ src, int categorical, int maxr,
                                   double* __restrict__ out, int* __restrict__ how) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double d2r = 0.017453292519943295;
    double lat = clat[c] / d2r, lon = clon[c] / d2r;
    unsigned char w = want[c];
    // longitude cell
    double x = (lon - lon0) / dlon;
    x -= floor(x / nx) * nx;
    int i0 = (int)floor(x);
    double fx = x - i0;
    i0 = wrapi(i0, nx);
    int i1 = wrapi(i0 + 1, nx);
    // latitude cell (binary search, either order)
    bool desc = slat[0] > slat[ny - 1];
    int j0, j1; double fy;
    double top = desc ? slat[0] : slat[ny - 1], bot = desc ? slat[ny - 1] : slat[0];
    if (lat >= top) { j0 = j1 = desc ? 0 : ny - 1; fy = 0.0; }
    else if (lat <= bot) { j0 = j1 = desc ? ny - 1 : 0; fy = 0.0; }
    else {
        int lo = 0, hi = ny - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            bool above = desc ? (slat[mid] >= lat) : (slat[mid] <= lat);
            if (above) lo = mid; else hi = mid;
        }
        j0 = lo; j1 = hi;
        fy = (lat - slat[j0]) / (slat[j1] - slat[j0]);
    }
    int pi[4] = {i0, i1, i0, i1}, pj[4] = {j0, j0, j1, j1};
    double pw[4] = {(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy};
    double wsum = 0.0;
    if (!categorical) {
        for (int k = 0; k < 4; ++k) {
            if (!(stype[(size_t)pj[k] * nx + pi[k]] & w)) pw[k] = 0.0;
            wsum += pw[k];
        }
    }
    if (wsum > 0.0) {
        for (int f = 0; f < nf; ++f) {
            const double* s = src + (size_t)f * nx * ny;
            double acc = 0.0;
            for (int k = 0; k < 4; ++k) if (pw[k] > 0.0) acc += pw[k] * s[(size_t)pj[k] * nx + pi[k]];
            out[(size_t)f * n + c] = acc / wsum;
        }
        how[c] = 0;
        return;
    }
    // nearest same-type point: rings around the nearer corner; the ring after the first hit is also scanned
    int ic = fx < 0.5 ? i0 : i1, jc = fy < 0.5 ? j0 : j1;
    double la = clat[c], lo = clon[c];
    double best = 1e300; int bi = -1, bj = -1; int found_ring = -1;
    for (int r = 0; r <= maxr; ++r) {
        if (found_ring >= 0 && r > found_ring + 1) break;
        for (int dj = -r; dj <= r; ++dj) {
            int j = jc + dj;
            if (j < 0 || j >= ny) continue;
            bool edge_row = (dj == -r || dj == r);
            for (int di = -r; di <= r; ++di) {
                if (!edge_row && di != -r && di != r) continue;
                int i = wrapi(ic + di, nx);
                if (!(stype[(size_t)j * nx + i] & w)) continue;
                double d = chord2(la, lo, slat[j] * d2r, (lon0 + i * dlon) * d2r);
                if (d < best) { best = d; bi = i; bj = j; }
                if (found_ring < 0) found_ring = r;
            }
        }
    }
    if (bi < 0) {
        for (int f = 0; f < nf; ++f) out[(size_t)f * n + c] = __longlong_as_double(0x7ff8000000000000ULL);
        how[c] = 2;
        return;
    }
    for (int f = 0; f < nf; ++f) out[(size_t)f * n + c] = src[(size_t)f * nx * ny + (size_t)bj * nx + bi];
    how[c] = 1;
}

// regular lat-lon source with no surface type (atmospheric fields): plain bilinear, periodic in longitude
__global__ void remap_latlon_bilinear(int n, const double* __restrict__ clat, const double* __restrict__ clon,
                                      int nx, int ny, double lat0, double dlat, double lon0, double dlon,
                                      int nf, const float* __restrict__ src, double* __restrict__ out) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const double d2r = 0.017453292519943295;
    double lat = clat[c] / d2r, lon = clon[c] / d2r;
    double x = (lon - lon0) / dlon;
    x -= floor(x / nx) * nx;
    int i0 = (int)floor(x); double fx = x - i0; i0 = wrapi(i0, nx); int i1 = wrapi(i0 + 1, nx);
    double y = (lat - lat0) / dlat;
    if (y < 0) y = 0; if (y > ny - 1) y = ny - 1;
    int j0 = (int)floor(y); if (j0 > ny - 2) j0 = ny - 2; double fy = y - j0; int j1 = j0 + 1;
    for (int f = 0; f < nf; ++f) {
        const float* s = src + (size_t)f * nx * ny;
        double v = (1 - fx) * (1 - fy) * (double)s[(size_t)j0 * nx + i0] + fx * (1 - fy) * (double)s[(size_t)j0 * nx + i1]
                 + (1 - fx) * fy * (double)s[(size_t)j1 * nx + i0] + fx * fy * (double)s[(size_t)j1 * nx + i1];
        out[(size_t)f * n + c] = v;
    }
}

// scattered source points (a GFS fix file's cubed-sphere tiles) onto a regular lat-lon raster of bins: each bin takes
// one point that falls in it (bins hold about one C768 point at 0.1 degree; which one wins a shared bin is the
// card's order, so this path is for categorical fields).  Missing points (val <= 0) leave the bin empty (0).
__global__ void raster_points(int np, const float* __restrict__ plat, const float* __restrict__ plon,
                              const float* __restrict__ val, int nx, int ny, double dres, double* __restrict__ grid,
                              unsigned char* __restrict__ gtype) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= np) return;
    float v = val[i];
    if (!(v > 0.0f)) return;
    double lon = (double)plon[i]; lon -= floor(lon / 360.0) * 360.0;
    int x = (int)floor(lon / dres); if (x >= nx) x = nx - 1;
    int y = (int)floor(((double)plat[i] + 90.0) / dres); if (y < 0) y = 0; if (y >= ny) y = ny - 1;
    grid[(size_t)y * nx + x] = (double)v;
    gtype[(size_t)y * nx + x] = 2;   // land bit
}

// Deterministic form of raster_points: several tile points fall in one bin, and a plain store keeps whichever
// thread wrote last, so two runs of the door gave 67 land cells of the 60 km mesh a different soil colour
// (end-to-end comparison with the Fortran, 1 Dec). Pass 1 keeps the highest point index of each bin (the last point of a sequential loop
// over the tiles); pass 2 writes that point's value.
__global__ void raster_points_winner(int np, const float* __restrict__ plat, const float* __restrict__ plon,
                                     const float* __restrict__ val, int nx, int ny, double dres,
                                     int* __restrict__ winner) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= np) return;
    float v = val[i];
    if (!(v > 0.0f)) return;
    double lon = (double)plon[i]; lon -= floor(lon / 360.0) * 360.0;
    int x = (int)floor(lon / dres); if (x >= nx) x = nx - 1;
    int y = (int)floor(((double)plat[i] + 90.0) / dres); if (y < 0) y = 0; if (y >= ny) y = ny - 1;
    atomicMax(&winner[(size_t)y * nx + x], i);
}

__global__ void raster_points_fill(int nbin, const int* __restrict__ winner, const float* __restrict__ val,
                                   double* __restrict__ grid, unsigned char* __restrict__ gtype) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nbin) return;
    int w = winner[b];
    if (w < 0) return;
    grid[b] = (double)val[w];
    gtype[b] = 2;   // land bit
}

// MPAS layer pressure from the init state: p = p0 * (Rd rho theta_m / p0)^(cp/cv), theta_m = theta (1 + Rv/Rd qv)
__global__ void mpas_layer_pressure(int ncell, int nlev, const double* __restrict__ rho, const double* __restrict__ theta,
                                    const double* __restrict__ qv, double* __restrict__ p) {
    size_t k = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (size_t)ncell * nlev) return;
    const double rgas = 287.0, rv = 461.6, cp = 7.0 * 287.0 / 2.0, cv = cp - rgas, p0 = 1.0e5;
    double thm = theta[k] * (1.0 + rv / rgas * qv[k]);
    p[k] = p0 * pow(rgas * rho[k] * thm / p0, cp / cv);
}

// profiles prof[(lev)*n + c] on np isobaric levels plev (Pa, any order) -> out[c*nlev + k] at pmod[c*nlev + k]
__global__ void vinterp_logp(int n, int np, const double* __restrict__ plev, const double* __restrict__ prof,
                             int nlev, const double* __restrict__ pmod, double* __restrict__ out) {
    size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (size_t)n * nlev) return;
    int c = (int)(t / nlev);
    double p = pmod[t];
    // plev sorted descending by the host (1000 hPa first)
    if (p >= plev[0]) { out[t] = prof[c]; return; }
    if (p <= plev[np - 1]) { out[t] = prof[(size_t)(np - 1) * n + c]; return; }
    int k = 0;
    while (k < np - 2 && plev[k + 1] > p) ++k;
    double l0 = log(plev[k]), l1 = log(plev[k + 1]), lp = log(p);
    double a = (lp - l0) / (l1 - l0);
    out[t] = (1.0 - a) * prof[(size_t)k * n + c] + a * prof[(size_t)(k + 1) * n + c];
}

// ---------------------------------------------------------------------------------------------------------------
// Noah-MP cold start (ccpp-physics GFS_phys_time_vary.fv3.F90, the noahmp_init block), one column per thread.
// Layouts: column-major per field, x[is*n + c]; snow arrays have 3 layers (-2..0), zsnso 7 (-2..4), soil 4.
// Tables (noahmptable.tbl through noahmp_tables): laim[(month-1)*mvt + veg-1], sla[veg-1], soil params [soil-1].
// ---------------------------------------------------------------------------------------------------------------

__device__ real find_eq_smc(real bexp, real dwsat, real dksat, real ddz, real smcmax) {
    real expon = bexp + (real)1.0;
    real aa = dwsat / ddz;
    real bb = dksat / pow(smcmax, expon);
    real smc = (real)0.5 * smcmax;
    for (int iter = 1; iter <= 100; ++iter) {
        real func = (smc - smcmax) * aa + bb * pow(smc, expon);
        real dfunc = aa + bb * expon * pow(smc, bexp);
        real dx = func / dfunc;
        smc = smc - dx;
        if (fabs(dx) < (real)1.e-6) return smc;
    }
    return smc;
}

__global__ void noahmp_cold_start(
    int n, int imn, int mvt, real con_t0c,
    int isbarren, int isice, int isurban, int iswater,
    const real* __restrict__ laim, const real* __restrict__ sla,
    const real* __restrict__ bexp_t, const real* __restrict__ smcmax_t, const real* __restrict__ smcwlt_t,
    const real* __restrict__ dwsat_t, const real* __restrict__ dksat_t, const real* __restrict__ psisat_t,
    const real* __restrict__ zs, const real* __restrict__ dzs,
    const real* __restrict__ landfrac, const real* __restrict__ tsfcl, const real* __restrict__ snowd,
    const real* __restrict__ canopy, real* __restrict__ weasd, const int* __restrict__ vtype,
    const int* __restrict__ stype, const real* __restrict__ tg3,
    real* __restrict__ stc, real* __restrict__ smc, real* __restrict__ slc,
    real* tvxy, real* tgxy, real* tahxy, real* canicexy, real* canliqxy, real* eahxy, real* cmxy, real* chxy,
    real* fwetxy, real* sneqvoxy, real* alboldxy, real* qsnowxy, real* wslakexy, real* taussxy, real* waxy,
    real* wtxy, real* zwtxy, real* xlaixy, real* xsaixy, real* lfmassxy, real* stmassxy, real* rtmassxy,
    real* woodxy, real* stblcpxy, real* fastcpxy, real* smcwtdxy, real* deeprechxy, real* rechxy,
    real* snowxy, real* snicexy, real* snliqxy, real* tsnoxy, real* smoiseq, real* zsnsoxy, int* errflg) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= n) return;
    const real zero = 0, one = 1, missing = (real)9.99e20;
    const int lsoil = 4;
    // every output starts at missing_value, as the block's whole-array assignments do
    tvxy[ix] = tgxy[ix] = tahxy[ix] = canicexy[ix] = canliqxy[ix] = eahxy[ix] = cmxy[ix] = chxy[ix] = missing;
    fwetxy[ix] = sneqvoxy[ix] = alboldxy[ix] = qsnowxy[ix] = wslakexy[ix] = taussxy[ix] = waxy[ix] = missing;
    wtxy[ix] = zwtxy[ix] = xlaixy[ix] = xsaixy[ix] = lfmassxy[ix] = stmassxy[ix] = rtmassxy[ix] = missing;
    woodxy[ix] = stblcpxy[ix] = fastcpxy[ix] = smcwtdxy[ix] = deeprechxy[ix] = rechxy[ix] = snowxy[ix] = missing;
    for (int k = 0; k < 3; ++k) { snicexy[k * n + ix] = missing; snliqxy[k * n + ix] = missing; tsnoxy[k * n + ix] = missing; }
    for (int k = 0; k < 4; ++k) smoiseq[k * n + ix] = missing;
    for (int k = 0; k < 7; ++k) zsnsoxy[k * n + ix] = missing;
    if (!(landfrac[ix] >= (real)1.e-4)) return;

    real ts = tsfcl[ix];
    tvxy[ix] = ts; tgxy[ix] = ts; tahxy[ix] = ts;
    if (snowd[ix] > (real)0.01 && ts > con_t0c) { tvxy[ix] = con_t0c; tgxy[ix] = con_t0c; tahxy[ix] = con_t0c; }
    canicexy[ix] = (real)0.0;
    canliqxy[ix] = canopy[ix];
    eahxy[ix] = (real)2000.0;
    cmxy[ix] = zero; chxy[ix] = zero; fwetxy[ix] = zero;
    sneqvoxy[ix] = weasd[ix];
    alboldxy[ix] = (real)0.65;
    qsnowxy[ix] = zero; wslakexy[ix] = zero; taussxy[ix] = zero;
    waxy[ix] = (real)4900.0;
    wtxy[ix] = waxy[ix];
    zwtxy[ix] = ((real)25.0 + (real)2.0) - waxy[ix] / (real)1000.0 / (real)0.2;

    int vegtyp = vtype[ix];
    if (vegtyp == 0) vegtyp = 7;
    if (vegtyp == isbarren || vegtyp == isice || vegtyp == isurban || vegtyp == iswater) {
        xlaixy[ix] = zero; xsaixy[ix] = zero; lfmassxy[ix] = zero; stmassxy[ix] = zero; rtmassxy[ix] = zero;
        woodxy[ix] = zero; stblcpxy[ix] = zero; fastcpxy[ix] = zero;
    } else {
        real lai = laim[(size_t)(imn - 1) * mvt + (vegtyp - 1)];
        xlaixy[ix] = fmax(lai, (real)0.05);
        xsaixy[ix] = fmax(xlaixy[ix] * (real)0.1, (real)0.05);
        real masslai = (real)1000.0 / fmax(sla[vegtyp - 1], one);
        lfmassxy[ix] = xlaixy[ix] * masslai;
        real masssai = (real)1000.0 / (real)3.0;
        stmassxy[ix] = xsaixy[ix] * masssai;
        rtmassxy[ix] = (real)500.0;
        woodxy[ix] = (real)500.0; stblcpxy[ix] = (real)1000.0; fastcpxy[ix] = (real)1000.0;
    }
    if (vegtyp == isice) {
        real cap = fmin(tg3[ix], (real)263.15);
        for (int is = 0; is < lsoil; ++is) {
            stc[is * n + ix] = fmin(stc[is * n + ix], cap);
            smc[is * n + ix] = one;
            slc[is * n + ix] = zero;
        }
    }
    real snd = snowd[ix] / (real)1000.0;
    if (weasd[ix] != zero && snd == zero) snd = weasd[ix] / (real)1000.0;
    if (vegtyp == 15) { weasd[ix] = (real)600.0; snd = (real)2.0; }

    real dzsno[3] = {missing, missing, missing};   // index 0 = layer -2
    real sn;
    if (snd < (real)0.025) { sn = zero; dzsno[0] = dzsno[1] = dzsno[2] = zero; }
    else if (snd >= (real)0.025 && snd <= (real)0.05) { sn = (real)-1.0; dzsno[2] = snd; }
    else if (snd > (real)0.05 && snd <= (real)0.10) { sn = (real)-2.0; dzsno[1] = (real)0.5 * snd; dzsno[2] = (real)0.5 * snd; }
    else if (snd > (real)0.10 && snd <= (real)0.25) { sn = (real)-2.0; dzsno[1] = (real)0.05; dzsno[2] = snd - (real)0.05; }
    else if (snd > (real)0.25 && snd <= (real)0.45) {
        sn = (real)-3.0; dzsno[0] = (real)0.05; dzsno[1] = (real)0.5 * (snd - (real)0.05); dzsno[2] = (real)0.5 * (snd - (real)0.05);
    } else if (snd > (real)0.45) {
        sn = (real)-3.0; dzsno[0] = (real)0.05; dzsno[1] = (real)0.20; dzsno[2] = snd - (real)0.05 - (real)0.20;
    } else { sn = missing; atomicExch(errflg, 1); }
    snowxy[ix] = sn;
    for (int k = 0; k < 3; ++k) { tsnoxy[k * n + ix] = zero; snicexy[k * n + ix] = zero; snliqxy[k * n + ix] = zero; }
    for (int k = 0; k < 7; ++k) zsnsoxy[k * n + ix] = zero;
    int isnow = (int)rint(sn) + 1;                  // Fortran nint, snowxy is a whole number here
    real stc1 = stc[ix], tg = tgxy[ix], we = weasd[ix];
    for (int is = isnow; is <= 0; ++is) {
        real s = zero;
        for (int m = isnow; m <= is; ++m) s += dzsno[m + 2];
        tsnoxy[(is + 2) * n + ix] = tg + ((s - (real)0.5 * dzsno[is + 2]) / snd) * (stc1 - tg);
        snliqxy[(is + 2) * n + ix] = zero;
        snicexy[(is + 2) * n + ix] = one * dzsno[is + 2] * we / snd;
    }
    real dzsnso[7];
    for (int is = isnow; is <= 0; ++is) dzsnso[is + 2] = -dzsno[is + 2];
    for (int is = 1; is <= 4; ++is) dzsnso[is + 2] = -dzs[is - 1];
    zsnsoxy[(isnow + 2) * n + ix] = dzsnso[isnow + 2];
    for (int is = isnow + 1; is <= 4; ++is) zsnsoxy[(is + 2) * n + ix] = zsnsoxy[(is + 1) * n + ix] + dzsnso[is + 2];

    int soiltyp = stype[ix];
    real bexp = zero, smcmax = zero, smcwlt = zero, dwsat = zero, dksat = zero, psisat = zero;
    if (soiltyp != 0) {
        bexp = bexp_t[soiltyp - 1]; smcmax = smcmax_t[soiltyp - 1]; smcwlt = smcwlt_t[soiltyp - 1];
        dwsat = dwsat_t[soiltyp - 1]; dksat = dksat_t[soiltyp - 1]; psisat = -psisat_t[soiltyp - 1];
    }
    if (vegtyp == isurban) { smcmax = (real)0.45; smcwlt = (real)0.40; }
    if (bexp > zero && smcmax > zero && -psisat > zero) {
        for (int is = 1; is <= lsoil; ++is) {
            real ddz;
            if (is == 1) ddz = -zs[1] * (real)0.5;
            else if (is < lsoil) ddz = (zs[is - 2] - zs[is]) * (real)0.5;
            else ddz = zs[is - 2] - zs[is - 1];
            real e = find_eq_smc(bexp, dwsat, dksat, ddz, smcmax);
            smoiseq[(is - 1) * n + ix] = fmin(fmax(e, (real)1.e-4), smcmax * (real)0.99);
        }
    } else {
        for (int is = 0; is < 4; ++is) smoiseq[is * n + ix] = smcmax;
    }
    smcwtdxy[ix] = smcmax; deeprechxy[ix] = zero; rechxy[ix] = zero;
}

}  // extern "C"
