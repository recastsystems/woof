// GFS ozone (NRL 2015, six coefficients) and stratospheric water-vapour photochemistry, one thread per column.
//
// Ported from ccpp-physics 8b1a00854f (Apache-2.0, Copyright 2017 NOAA, UCAR/NCAR, CU/CIRES):
//   physics/photochem/module_ozphys.F90   setup_o3prog, update_o3prog, run_o3prog_2015
//   physics/photochem/module_h2ophys.F90  setup, update, run
//   physics/Interstitials/UFS_SCM_NEPTUNE/GFS_photochemistry.F90  (ten = (new - old) / dtp)
// The forcing's time and latitude interpolation (update_o3prog / update) is fused into the column so the
// interpolated (ncol, nlev_forcing, ncf) cube is never stored; every value is formed by the same expression,
// in the same order, as update_o3prog forms it, so the result is the one the Fortran gets from its stored cube.
//
// Layout: model arrays are level-major (nlev, ncol), level 0 at the surface (GFS order: surface to top).
// Forcing data are the file's own Fortran order data(nlat, nlev_f, ncf, ntime), 0-based here.
// S is the storage type of the model arrays, R the arithmetic type (double: the strict path; float: fast).

template <typename R>
__device__ __forceinline__ R gp_log(R x);
template <>
__device__ __forceinline__ double gp_log<double>(double x) { return log(x); }
template <>
__device__ __forceinline__ float gp_log<float>(float x) { return logf(x); }

// setup_o3prog / h2ophys%setup: latitude bracket (1-based indices as the Fortran keeps them) and weight.
template <typename R>
__device__ void gp_lat_index(R lat, const R* __restrict__ flat, int nlat, int* j1, int* j2, R* ddy) {
    int i2 = nlat + 1;
    for (int i = 1; i <= nlat; ++i) {
        if (lat < flat[i - 1]) { i2 = i; break; }
    }
    int i1 = i2 - 1 > 1 ? i2 - 1 : 1;
    i2 = i2 < nlat ? i2 : nlat;
    *j1 = i1; *j2 = i2;
    if (i2 != i1) {
        *ddy = (lat - flat[i1 - 1]) / (flat[i2 - 1] - flat[i1 - 1]);
    } else {
        *ddy = R(1.0);
    }
}

// update_o3prog's value for one column, forcing level l (1-based) and coefficient nc (1-based).
template <typename R>
__device__ __forceinline__ R gp_forcing(const R* __restrict__ data, int nlat, int nlevf, int ncf,
                                        int j1, int j2, R ddy, int l, int nc, int n1, int n2, R tx1, R tx2) {
    const R tem = R(1.0) - ddy;
    const long s1 = (long)nlat * ((l - 1) + (long)nlevf * ((nc - 1) + (long)ncf * (n1 - 1)));
    const long s2 = (long)nlat * ((l - 1) + (long)nlevf * ((nc - 1) + (long)ncf * (n2 - 1)));
    return tx1 * (tem * data[s1 + j1 - 1] + ddy * data[s1 + j2 - 1])
         + tx2 * (tem * data[s2 + j1 - 1] + ddy * data[s2 + j2 - 1]);
}

// The vertical interpolation shared by run_o3prog_2015 and h2ophys%run: prod(1..ncf) at log-pressure wk1.
template <typename R, int MAXCF>
__device__ void gp_vertical(R wk1, const R* __restrict__ plog, const R* __restrict__ data, int nlat, int nlevf,
                            int ncf, int j1, int j2, R ddy, int n1, int n2, R tx1, R tx2, R* prod) {
    for (int c = 0; c < MAXCF; ++c) prod[c] = R(0.0);
    for (int k = 1; k <= nlevf - 1; ++k) {
        if (wk1 < plog[k - 1] && wk1 >= plog[k]) {
            const R temp = R(1.0) / (plog[k - 1] - plog[k]);
            const R wk2 = (wk1 - plog[k]) * temp;
            const R wk3 = R(1.0) - wk2;
            for (int c = 1; c <= ncf; ++c) {
                prod[c - 1] = wk2 * gp_forcing(data, nlat, nlevf, ncf, j1, j2, ddy, k, c, n1, n2, tx1, tx2)
                            + wk3 * gp_forcing(data, nlat, nlevf, ncf, j1, j2, ddy, k + 1, c, n1, n2, tx1, tx2);
            }
            break;
        }
    }
    for (int c = 1; c <= ncf; ++c) {
        if (wk1 < plog[nlevf - 1]) {
            prod[c - 1] = gp_forcing(data, nlat, nlevf, ncf, j1, j2, ddy, nlevf, c, n1, n2, tx1, tx2);
        }
        if (wk1 >= plog[0]) {
            prod[c - 1] = gp_forcing(data, nlat, nlevf, ncf, j1, j2, ddy, 1, c, n1, n2, tx1, tx2);
        }
    }
}

template <typename S, typename R>
__device__ void gp_column(
    int ncol, int nlev, R dt, R con_1ovg, R pmaxl, R prsmax,
    const R* __restrict__ lat_deg,
    const S* __restrict__ p, const S* __restrict__ dp, const S* __restrict__ t,
    const S* __restrict__ oz_in, const S* __restrict__ q_in,
    S* __restrict__ ten_oz, S* __restrict__ ten_q,
    // ozone forcing
    int do_oz, const R* __restrict__ oz_lat, const R* __restrict__ oz_plog, const R* __restrict__ oz_data,
    int oz_nlat, int oz_nlev, int oz_ncf, int oz_n1, int oz_n2, R oz_tx1, R oz_tx2,
    // h2o forcing
    int do_h2o, const R* __restrict__ h_lat, const R* __restrict__ h_plog, const R* __restrict__ h_data,
    int h_nlat, int h_nlev, int h_ncf, int h_n1, int h_n2, R h_tx1, R h_tx2,
    // optional diagnostics (null: not written)
    S* __restrict__ d_prd, S* __restrict__ d_ozmx, S* __restrict__ d_temp, S* __restrict__ d_ohoz,
    S* __restrict__ d_qprd, S* __restrict__ d_qqv)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const R lat = lat_deg[i];
    if (do_oz) {
        int j1, j2; R ddy;
        gp_lat_index<R>(lat, oz_lat, oz_nlat, &j1, &j2, &ddy);
        R colo3 = R(0.0), coloz = R(0.0);
        R prod[6];
        for (int k = nlev - 1; k >= 0; --k) {
            const long ik = (long)k * ncol + i;
            const R wk1 = gp_log<R>(R(p[ik]));
            gp_vertical<R, 6>(wk1, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, j1, j2, ddy, oz_n1, oz_n2,
                              oz_tx1, oz_tx2, prod);
            const R ozi = R(oz_in[ik]);
            const R dpk = R(dp[ik]);
            colo3 = colo3 + ozi * dpk * con_1ovg;
            coloz = coloz + prod[5] * dpk * con_1ovg;
            prod[1] = prod[1] < R(0.0) ? prod[1] : R(0.0);           // min(prod(2), 0.0)
            const R tk = R(t[ik]);
            const R tem = prod[0] - prod[1] * prod[5] + prod[2] * (tk - prod[4]) + prod[3] * (colo3 - coloz);
            const R oznew = (ozi + tem * dt) / (R(1.0) - prod[1] * dt);
            ten_oz[ik] = S((oznew - ozi) / dt);
            if (d_prd)  d_prd[ik]  = S(prod[0] * dt);
            if (d_ozmx) d_ozmx[ik] = S(prod[1] * (oznew - prod[5]) * dt);
            if (d_temp) d_temp[ik] = S(prod[2] * (tk - prod[4]) * dt);
            if (d_ohoz) d_ohoz[ik] = S(prod[3] * (colo3 - coloz) * dt);
        }
    }
    if (do_h2o) {
        int j1, j2; R ddy;
        gp_lat_index<R>(lat, h_lat, h_nlat, &j1, &j2, &ddy);
        R pltc[3];
        for (int k = 0; k < nlev; ++k) {
            const long ik = (long)k * ncol + i;
            const R pk = R(p[ik]);
            const R wk1 = gp_log<R>(pk);
            if (wk1 < pmaxl) {
                gp_vertical<R, 3>(wk1, h_plog, h_data, h_nlat, h_nlev, h_ncf, j1, j2, ddy, h_n1, h_n2,
                                  h_tx1, h_tx2, pltc);
            } else {
                pltc[0] = pltc[1] = pltc[2] = R(0.0);
            }
            const R h2oi = R(q_in[ik]);
            R h2o = h2oi;
            if (pk < prsmax && pltc[1] != R(0.0)) {
                const R temp = R(1.0) / pltc[1];
                h2o = (h2oi + (pltc[0] + pltc[2] * temp) * dt) / (R(1.0) + temp * dt);
            }
            ten_q[ik] = S((h2o - h2oi) / dt);
            if (d_qprd) d_qprd[ik] = S(pltc[0] * dt);
            if (d_qqv)  d_qqv[ik]  = S(pltc[1] != R(0.0) ? (h2o - pltc[2]) * dt / pltc[1] : R(0.0));
        }
    }
}

#define GP_ENTRY(NAME, S, R)                                                                                   \
extern "C" __global__ void NAME(                                                                               \
    int ncol, int nlev, R dt, R con_1ovg, R pmaxl, R prsmax, const R* lat_deg,                                 \
    const S* p, const S* dp, const S* t, const S* oz_in, const S* q_in, S* ten_oz, S* ten_q,                  \
    int do_oz, const R* oz_lat, const R* oz_plog, const R* oz_data, int oz_nlat, int oz_nlev, int oz_ncf,    \
    int oz_n1, int oz_n2, R oz_tx1, R oz_tx2,                                                                  \
    int do_h2o, const R* h_lat, const R* h_plog, const R* h_data, int h_nlat, int h_nlev, int h_ncf,         \
    int h_n1, int h_n2, R h_tx1, R h_tx2,                                                                      \
    S* d_prd, S* d_ozmx, S* d_temp, S* d_ohoz, S* d_qprd, S* d_qqv)                                            \
{                                                                                                              \
    gp_column<S, R>(ncol, nlev, dt, con_1ovg, pmaxl, prsmax, lat_deg, p, dp, t, oz_in, q_in, ten_oz, ten_q,    \
                    do_oz, oz_lat, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, oz_n1, oz_n2, oz_tx1, oz_tx2,    \
                    do_h2o, h_lat, h_plog, h_data, h_nlat, h_nlev, h_ncf, h_n1, h_n2, h_tx1, h_tx2,             \
                    d_prd, d_ozmx, d_temp, d_ohoz, d_qprd, d_qqv);                                             \
}

GP_ENTRY(gfs_photochem_d64, double, double)   // reference harness: double state, double arithmetic
GP_ENTRY(gfs_photochem_f64, float, double)    // engine state (FP32 storage), binary64 arithmetic: strict
GP_ENTRY(gfs_photochem_f32, float, float)     // engine state, binary32 arithmetic: fast

// Engine coupling: the column state is MPAS's (dry mixing ratios, level-major (nlev, ncol), FP32). The scheme
// sees GFS's quantities: specific humidity q = r / (1 + r); ozone as carried. The rates come back as MPAS
// dry-mixing-ratio rates. Called once a step after the boundary layer and drag tendencies are known, on the
// state those tendencies give (GFS_suite_stateout_update), as GFS v17 orders it.
template <typename R>
__device__ void gp_engine(
    int ncol, int nlev, R dt, R con_1ovg, R pmaxl, R prsmax, const R* __restrict__ lat_deg,
    const float* __restrict__ p, const float* __restrict__ dp, const float* __restrict__ t,
    const float* __restrict__ dtdt,                 // K/s already applied by earlier schemes this step (or null)
    const float* __restrict__ oz, const float* __restrict__ doz_dt,   // ozone, and its earlier rate (or null)
    const float* __restrict__ qv, const float* __restrict__ dqv_dt,   // vapour mixing ratio, earlier rate (or null)
    float* __restrict__ rate_oz, float* __restrict__ rate_qv,          // photochemical rates (dry mixing ratio / s)
    const R* __restrict__ oz_lat, const R* __restrict__ oz_plog, const R* __restrict__ oz_data,
    int oz_nlat, int oz_nlev, int oz_ncf, int oz_n1, int oz_n2, R oz_tx1, R oz_tx2,
    int do_h2o, const R* __restrict__ h_lat, const R* __restrict__ h_plog, const R* __restrict__ h_data,
    int h_nlat, int h_nlev, int h_ncf, int h_n1, int h_n2, R h_tx1, R h_tx2)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ncol) return;
    const R lat = lat_deg[i];
    if (rate_oz) {
        int j1, j2; R ddy;
        gp_lat_index<R>(lat, oz_lat, oz_nlat, &j1, &j2, &ddy);
        R colo3 = R(0.0), coloz = R(0.0);
        R prod[6];
        for (int k = nlev - 1; k >= 0; --k) {
            const long ik = (long)k * ncol + i;
            const R wk1 = gp_log<R>(R(p[ik]));
            gp_vertical<R, 6>(wk1, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, j1, j2, ddy, oz_n1, oz_n2,
                              oz_tx1, oz_tx2, prod);
            R ozi = R(oz[ik]);
            if (doz_dt) ozi = ozi + dt * R(doz_dt[ik]);
            R tk = R(t[ik]);
            if (dtdt) tk = tk + dt * R(dtdt[ik]);
            const R dpk = R(dp[ik]);
            colo3 = colo3 + ozi * dpk * con_1ovg;
            coloz = coloz + prod[5] * dpk * con_1ovg;
            prod[1] = prod[1] < R(0.0) ? prod[1] : R(0.0);
            const R tem = prod[0] - prod[1] * prod[5] + prod[2] * (tk - prod[4]) + prod[3] * (colo3 - coloz);
            const R oznew = (ozi + tem * dt) / (R(1.0) - prod[1] * dt);
            rate_oz[ik] = float((oznew - ozi) / dt);
        }
    }
    if (do_h2o) {
        int j1, j2; R ddy;
        gp_lat_index<R>(lat, h_lat, h_nlat, &j1, &j2, &ddy);
        R pltc[3];
        for (int k = 0; k < nlev; ++k) {
            const long ik = (long)k * ncol + i;
            const R pk = R(p[ik]);
            R r = R(qv[ik]);
            if (dqv_dt) r = r + dt * R(dqv_dt[ik]);
            float out = 0.0f;
            if (pk < prsmax) {
                const R wk1 = gp_log<R>(pk);
                gp_vertical<R, 3>(wk1, h_plog, h_data, h_nlat, h_nlev, h_ncf, j1, j2, ddy, h_n1, h_n2,
                                  h_tx1, h_tx2, pltc);
                if (pltc[1] != R(0.0)) {
                    const R rr = r > R(0.0) ? r : R(0.0);
                    const R h2oi = rr / (R(1.0) + rr);                 // specific humidity, as GFS carries it
                    const R temp = R(1.0) / pltc[1];
                    const R h2o = (h2oi + (pltc[0] + pltc[2] * temp) * dt) / (R(1.0) + temp * dt);
                    const R rnew = h2o / (R(1.0) - h2o);
                    out = float((rnew - rr) / dt);
                }
            }
            rate_qv[ik] = out;
        }
    }
}

#define GP_ENGINE(NAME, R)                                                                                     \
extern "C" __global__ void NAME(                                                                               \
    int ncol, int nlev, R dt, R con_1ovg, R pmaxl, R prsmax, const R* lat_deg,                                 \
    const float* p, const float* dp, const float* t, const float* dtdt, const float* oz, const float* doz_dt,  \
    const float* qv, const float* dqv_dt, float* rate_oz, float* rate_qv,                                      \
    const R* oz_lat, const R* oz_plog, const R* oz_data, int oz_nlat, int oz_nlev, int oz_ncf,                 \
    int oz_n1, int oz_n2, R oz_tx1, R oz_tx2,                                                                  \
    int do_h2o, const R* h_lat, const R* h_plog, const R* h_data, int h_nlat, int h_nlev, int h_ncf,         \
    int h_n1, int h_n2, R h_tx1, R h_tx2)                                                                      \
{                                                                                                              \
    gp_engine<R>(ncol, nlev, dt, con_1ovg, pmaxl, prsmax, lat_deg, p, dp, t, dtdt, oz, doz_dt, qv, dqv_dt,     \
                 rate_oz, rate_qv, oz_lat, oz_plog, oz_data, oz_nlat, oz_nlev, oz_ncf, oz_n1, oz_n2, oz_tx1,   \
                 oz_tx2, do_h2o, h_lat, h_plog, h_data, h_nlat, h_nlev, h_ncf, h_n1, h_n2, h_tx1, h_tx2);      \
}

GP_ENGINE(gfs_photochem_engine_f64, double)
GP_ENGINE(gfs_photochem_engine_f32, float)
