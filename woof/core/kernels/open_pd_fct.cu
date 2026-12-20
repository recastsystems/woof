// GPUWM_OPEN_PD_FCT=1 (experimental, opt-in; gpuwm/core/open_pd_fct.py): the final RK stage's
// positive-definite scalar transport on a radiative-open domain as one flux-corrected step over
// every face, the open edge faces included.
//
// WRF's advect_scalar_pd, which the default runs (moist.add_open_pd_boundary_terms), gives an
// edge cell an advective-form inflow term its interior neighbour never sees and leaves edge cells
// out of the limiter, so a scalar is not conserved across the first interior face and an edge
// cell can still undershoot zero.  Here every face carries one flux, used by both its cells:
//
//   open_pd_fluxes   the donor-cell flux of the time-t scalar and the unlimited high-order flux
//                    (pd_advection.cu's stencils; at the first face in from an open edge, the
//                    radiative flux: the edge cell's value plus the outgoing half-velocity times
//                    the gradient; at the edge face itself, the edge cell's own value both ways).
//   open_pd_apply    three passes over the cells.  0: the share alpha of its donor outflow a cell
//                    can pay from C(mu_old)*q0.  1: the paid low-order state and the share beta of
//                    its outgoing corrections that state can pay.  2: the new scalar.
//
// Each debit is bounded with directed rounding, so a nonnegative q0 gives a nonnegative scalar
// with no floor.  ``clamp`` floors what a negative folded source left below zero, as the default
// update does.  Appended to the pd_advection unit (open_pd_fct.unit_source), never alone.

__device__ __forceinline__
real open_pd_edge_flux(real vel, real outer, real qe0, real qe, real qi, bool low_side)
{
    // qe0: the edge cell's time-t value; qe, qi: the stage values of the edge cell and its
    // interior neighbour; outer: the flux through the edge face.
    real half = 0.5f * (vel + outer);
    return low_side ? vel * qe0 + fminf(half, 0.0f) * (qi - qe)
                    : vel * qe0 - fmaxf(half, 0.0f) * (qi - qe);
}

extern "C" __global__
void open_pd_fluxes(const real* __restrict__ q, const real* __restrict__ q0,
                    const real* __restrict__ ru, const real* __restrict__ rv,
                    const real* __restrict__ rw,
                    const real* __restrict__ fnm, const real* __restrict__ fnp,
                    real* __restrict__ fxl, real* __restrict__ fxh,
                    real* __restrict__ fyl, real* __restrict__ fyh,
                    real* __restrict__ fzl, real* __restrict__ fzh,
                    int nz, int ny, int nx, int open_x, int open_y, int vorder)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i > nx || j > ny || k > nz) return;

    if (j < ny && k < nz) {
        const size_t f = I3(k, j, i, ny, nx + 1);
        const real vel = ru[f];
        real fl, fh;
        if (open_x && (i == 0 || i == nx)) {
            fl = fh = vel * q0[IDX3(k, j, i == 0 ? 0 : nx - 1)];
        } else {
            const size_t l = IDX3(k, j, pd_periodic(i - 1, nx)), r = IDX3(k, j, pd_periodic(i, nx));
            fl = vel * (vel >= 0.0f ? q0[l] : q0[r]);
            const int d = min(i, nx - i);
            if (open_x && i == 1)
                fh = open_pd_edge_flux(vel, ru[f - 1], q0[l], q[l], q[r], true);
            else if (open_x && i == nx - 1)
                fh = open_pd_edge_flux(vel, ru[f + 1], q0[r], q[r], q[l], false);
            else if (open_x && d == 2)
                fh = pd_flux3h(q[IDX3(k, j, i - 2)], q[l], q[r], q[IDX3(k, j, i + 1)], vel);
            else
                fh = pd_flux5(q[IDX3(k, j, pd_periodic(i - 3, nx))],
                              q[IDX3(k, j, pd_periodic(i - 2, nx))], q[l], q[r],
                              q[IDX3(k, j, pd_periodic(i + 1, nx))],
                              q[IDX3(k, j, pd_periodic(i + 2, nx))], vel);
        }
        fxl[f] = fl;
        fxh[f] = fh;
    }

    if (i < nx && k < nz) {
        const size_t f = I3(k, j, i, ny + 1, nx);
        const real vel = rv[f];
        real fl, fh;
        if (open_y && (j == 0 || j == ny)) {
            fl = fh = vel * q0[IDX3(k, j == 0 ? 0 : ny - 1, i)];
        } else {
            const size_t l = IDX3(k, pd_periodic(j - 1, ny), i), r = IDX3(k, pd_periodic(j, ny), i);
            fl = vel * (vel >= 0.0f ? q0[l] : q0[r]);
            const int d = min(j, ny - j);
            if (open_y && j == 1)
                fh = open_pd_edge_flux(vel, rv[f - nx], q0[l], q[l], q[r], true);
            else if (open_y && j == ny - 1)
                fh = open_pd_edge_flux(vel, rv[f + nx], q0[r], q[r], q[l], false);
            else if (open_y && d == 2)
                fh = pd_flux3h(q[IDX3(k, j - 2, i)], q[l], q[r], q[IDX3(k, j + 1, i)], vel);
            else
                fh = pd_flux5(q[IDX3(k, pd_periodic(j - 3, ny), i)],
                              q[IDX3(k, pd_periodic(j - 2, ny), i)], q[l], q[r],
                              q[IDX3(k, pd_periodic(j + 1, ny), i)],
                              q[IDX3(k, pd_periodic(j + 2, ny), i)], vel);
        }
        fyl[f] = fl;
        fyh[f] = fh;
    }

    if (i < nx && j < ny) {
        const size_t f = IDX3(k, j, i);
        real fl = 0.0f, fh = 0.0f;
        if (k > 0 && k < nz) {
            // Omega-signed: rw > 0 is downward (dnw < 0), so its donor is the level above.
            const real vel = rw[f];
            fl = vel * (vel >= 0.0f ? q0[f] : q0[IDX3(k - 1, j, i)]);
            fh = pd_zface_half(q, vel, k, j, i, nz, ny, nx, fnm, fnp, vorder);
        }
        fzl[f] = fl;
        fzh[f] = fh;
    }
}

// One cell's signed outward fluxes: what it is asked to pay (rounded up), what it pays at its
// share and what it receives (both rounded down).  With the share rounded down too, the payment
// never exceeds what the cell holds.
struct OpenPdBudget {
    double asked, paid, received;

    __device__ void add(double outward, double weight, double share)
    {
        if (outward > 0.0) {
            asked = __dadd_ru(asked, __dmul_ru(weight, outward));
            paid = __dadd_rd(paid, __dmul_rd(weight, __dmul_rd(outward, share)));
        } else {
            received = __dadd_rd(received, __dmul_rd(weight, __dmul_rd(-outward, share)));
        }
    }

    // The share of ``asked`` a cell holding ``have`` can pay, rounded down.
    __device__ float share(double have) const
    {
        if (asked <= 0.0 || asked <= have) return 1.0f;
        if (have <= 0.0) return 0.0f;
        return fminf(1.0f, __double2float_rd(__ddiv_rd(have, asked)));
    }

    __device__ double left(double have) const { return (have - paid) + received; }
};

extern "C" __global__
void open_pd_apply(const real* __restrict__ q0,
                   const real* __restrict__ mu_old, const real* __restrict__ mu_new,
                   const real* __restrict__ c1h, const real* __restrict__ c2h,
                   const real* __restrict__ rdnw, const real* __restrict__ msft,
                   const real* __restrict__ fxl, const real* __restrict__ fxh,
                   const real* __restrict__ fyl, const real* __restrict__ fyh,
                   const real* __restrict__ fzl, const real* __restrict__ fzh,
                   real* __restrict__ alpha, real* __restrict__ beta, real* __restrict__ q,
                   real dx_inv, real dy_inv, real dt,
                   int nz, int ny, int nx, int has_msf, int open_x, int open_y,
                   int clamp, int pass)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y;
    int k = blockIdx.z;
    if (i >= nx) return;

    const size_t st = (size_t)ny * nx, col = (size_t)j * nx + i, p = IDX3(k, j, i);
    const double m = has_msf ? (double)msft[col] : 1.0;
    const double wx = (double)dt * m * m * (double)dx_inv;
    const double wy = (double)dt * m * m * (double)dy_inv;
    const double wz = -(double)dt * m * (double)rdnw[k];            // rdnw < 0
    const size_t w = I3(k, j, i, ny, nx + 1), s = I3(k, j, i, ny + 1, nx);
    const size_t e = (!open_x && i == nx - 1) ? w - i : w + 1;      // the wrapped face
    const size_t n = (!open_y && j == ny - 1) ? s - (size_t)j * nx : s + nx;

    // Outward signed: west, east, south, north, lower eta face (k), upper eta face (k + 1).
    const double lo[6] = {-(double)fxl[w], fxl[e], -(double)fyl[s], fyl[n],
                          fzl[p], -(double)fzl[p + st]};
    const double hi[6] = {-(double)fxh[w], fxh[e], -(double)fyh[s], fyh[n],
                          fzh[p], -(double)fzh[p + st]};
    const double weight[6] = {wx, wx, wy, wy, wz, wz};
    const bool edge[6] = {open_x && i == 0, open_x && i == nx - 1,
                          open_y && j == 0, open_y && j == ny - 1, k == 0, k == nz - 1};
    const size_t nb[6] = {i > 0 ? p - 1 : p + (nx - 1), i < nx - 1 ? p + 1 : p - i,
                          j > 0 ? p - nx : p + (size_t)(ny - 1) * nx,
                          j < ny - 1 ? p + nx : p - (size_t)j * nx,
                          k > 0 ? p - st : p, k < nz - 1 ? p + st : p};

    const double have = (double)(c1h[k] * mu_old[col] + c2h[k]) * (double)q0[p];
    OpenPdBudget low = {}, corr = {};
    #pragma unroll
    for (int f = 0; f < 6; ++f) {
        double share = 1.0;
        if (pass > 0) share = lo[f] > 0.0 ? alpha[p] : (edge[f] ? 1.0f : alpha[nb[f]]);
        low.add(lo[f], weight[f], share);
        if (pass > 0 && !edge[f]) {
            // The donor flux as paid, then what the high-order flux adds to it.  The two cells of
            // a face form the same product, so the correction is the same number in both.
            const double g = hi[f] - lo[f] * share;
            corr.add(g, weight[f], pass == 2 ? (double)beta[g > 0.0 ? p : nb[f]] : 1.0);
        }
    }
    if (pass == 0) {
        alpha[p] = low.share(have);
        return;
    }
    const double kept = low.left(have);
    if (pass == 1) {
        beta[p] = corr.share(kept);
        return;
    }
    const double mass = (double)(c1h[k] * mu_new[col] + c2h[k]);
    const float out = __double2float_rn(corr.left(kept) / mass);
    q[p] = clamp ? fmaxf(out, 0.0f) : out;
}
