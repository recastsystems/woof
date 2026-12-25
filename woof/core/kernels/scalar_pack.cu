// ArWen+ (gpuwm/core/scalar_pack.py): the transport of several scalars in one launch.
//
// scalar_pack_frame   the lateral tendency (specified rows and relaxation rows) of each forced
//                     scalar, once a step, in a packed frame: (nz, frame_count) values a scalar;
// scalar_pack_stage   the unlimited stage update of kernels/advection.cu's flux_div_scalar_shfl
//                     (mode 1) for PACK_N scalars, with the lateral tendency joined; in the unit
//                     compiled with GPUWM_WENO_SCALAR it is the last stage of WRF's
//                     advect_scalar_weno, and the limiter's passes are advect_scalar_wenopd's;
// scalar_pack_fold    the last stage's time-t scalars with their sources folded in;
// scalar_pack_scale   the positive-definite limiter's scale of each cell;
// scalar_pack_apply   the limited fluxes' divergence and the coupled update with its clamp;
// scalar_pack_copy    the staged values back into the state.
//
// The two limiter passes form each face flux where they use it, so the six face arrays of
// kernels/pd_advection.cu are neither written nor read, and one read of the mass fluxes, the
// column masses and the map factor serves PACK_N scalars.  Every formula is that of the
// ordinary kernels it replaces; the sums and the constant divisions round in another order.
//
// Appended to the pd_advection unit compiled with its 1/60 and 1/12 divisions as reciprocal
// multiplies, and to the text of lbc_state.cu (scalar_pack.unit_source), never alone.  For a
// domain with specified or nested boundaries on every side, fifth order in the horizontal.
#ifndef PACK_N
#define PACK_N 1
#endif

struct ScalarPack {
    const real* q[PACK_N];      // stencil of the unlimited or high-order flux
    const real* q0[PACK_N];     // time-t scalar (sources folded in, in the limiter passes)
    const real* phys[PACK_N];   // physics tendency, or null
    const real* fix[PACK_N];    // held mixing tendency, or null
    const real* lbc[PACK_N];    // packed lateral tendency, or null
    real* out[PACK_N];
    real* sc[PACK_N];
    long long flags[PACK_N];    // bit 0: clamp the last stage's result at zero
};

struct FramePack {
    const real* side[PACK_N][8];  // value and tendency of west, east, south, north
    const real* scalar[PACK_N];
    const real* mup[PACK_N];
    real* out[PACK_N];
};

static __device__ __forceinline__
int pack_frame_index(int j, int i, int ny, int nx, int rings)
{
    if (j >= rings && j < ny - rings && i >= rings && i < nx - rings) return -1;
    return frame_offset(j, i, ny, nx, rings);
}

static __device__ __forceinline__
real pack_coupled(const real* scalar, const real* mub2d, const real* mup,
                  real c1, real c2, int k, int j, int i, int ny, int nx)
{
    real ch = __fadd_rn(__fmul_rn(c1, current_mu(mub2d, mup, j, i, nx)), c2);
    return __fmul_rn(ch, scalar[I3(k, j, i, ny, nx)]);
}

extern "C" __global__
void scalar_pack_frame(FramePack p,
                       const real* __restrict__ mub2d,
                       const real* __restrict__ c1h, const real* __restrict__ c2h,
                       const real* __restrict__ fcx, const real* __restrict__ gcx,
                       real dtbc, int width, int spec_zone, int relax_zone, int rings,
                       int nz, int ny, int nx, int frame_count, int relax_sides)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nz * frame_count) return;
    int k = tid / frame_count;
    int point = tid - k * frame_count;
    int j, i, mapped;
    if (!frame_point(point, ny, nx, rings, &j, &i, &mapped)) return;
    // The side whose relaxation this cell takes, by lbc_state.cu's rule: a specified row
    // first, then south, north, west, east; relax_sides clears the seams of a window.
    const bool own_s = (relax_sides & 1) != 0, own_n = (relax_sides & 2) != 0;
    const bool own_w = (relax_sides & 4) != 0, own_e = (relax_sides & 8) != 0;
    int ds = j, dn = ny - 1 - j, dw = i, de = nx - 1 - i;
    int side = -1, d = 0;
    if (own_s && ds >= spec_zone && ds < relax_zone
        && (!own_w || i >= ds) && (!own_e || i < nx - ds)) { side = 2; d = ds; }
    else if (own_n && dn >= spec_zone && dn < relax_zone
             && (!own_w || i >= dn) && (!own_e || i < nx - dn)) { side = 3; d = dn; }
    else if (own_w && dw >= spec_zone && dw < relax_zone
             && (!own_s || j >= dw + 1) && (!own_n || j < ny - dw - 1)) { side = 0; d = dw; }
    else if (own_e && de >= spec_zone && de < relax_zone
             && (!own_s || j >= de + 1) && (!own_n || j < ny - de - 1)) { side = 1; d = de; }
    size_t b0 = 0, bm = 0, bp = 0, bo = 0, bi = 0;
    int jm = j, im = i, jp = j, ip = i, jo = j, io = i, jn = j, in = i;
    if (side >= 2) {
        im = max(i - 1, 0); ip = min(i + 1, nx - 1);
        size_t row = ((size_t)k * width + d) * nx;
        b0 = row + i; bm = row + im; bp = row + ip;
        bo = row - nx + i; bi = row + nx + i;
        jo = (side == 2) ? j - 1 : j + 1; jn = (side == 2) ? j + 1 : j - 1;
    } else if (side >= 0) {
        jm = max(j - 1, 0); jp = min(j + 1, ny - 1);
        b0 = ((size_t)k * ny + j) * width + d;
        bm = ((size_t)k * ny + jm) * width + d;
        bp = ((size_t)k * ny + jp) * width + d;
        bo = b0 - 1; bi = b0 + 1;
        io = (side == 0) ? i - 1 : i + 1; in = (side == 0) ? i + 1 : i - 1;
    }
    real c1 = c1h[k], c2 = c2h[k];
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        const real* west = p.side[n][0]; const real* west_t = p.side[n][1];
        const real* east = p.side[n][2]; const real* east_t = p.side[n][3];
        const real* south = p.side[n][4]; const real* south_t = p.side[n][5];
        const real* north = p.side[n][6]; const real* north_t = p.side[n][7];
        real result = 0.0f, specified;
        if (boundary_index(k, j, i, ny, nx, spec_zone, width,
                           west, west_t, east, east_t, south, south_t, north, north_t,
                           dtbc, &specified, false)) {
            result = specified;
        } else if (side >= 0) {
            const real* value = side == 0 ? west : (side == 1 ? east : (side == 2 ? south : north));
            const real* rate = side == 0 ? west_t : (side == 1 ? east_t : (side == 2 ? south_t : north_t));
            const real* a = p.scalar[n];
            const real* mup = p.mup[n];
            real f0 = lbc_value(value, rate, b0, dtbc) - pack_coupled(a, mub2d, mup, c1, c2, k, j, i, ny, nx);
            real f1 = lbc_value(value, rate, bm, dtbc) - pack_coupled(a, mub2d, mup, c1, c2, k, jm, im, ny, nx);
            real f2 = lbc_value(value, rate, bp, dtbc) - pack_coupled(a, mub2d, mup, c1, c2, k, jp, ip, ny, nx);
            real f3 = lbc_value(value, rate, bo, dtbc) - pack_coupled(a, mub2d, mup, c1, c2, k, jo, io, ny, nx);
            real f4 = lbc_value(value, rate, bi, dtbc) - pack_coupled(a, mub2d, mup, c1, c2, k, jn, in, ny, nx);
            result = fcx[d] * f0 - gcx[d] * (f1 + f2 + f3 + f4 - 4.0f * f0);
        }
        p.out[n][tid] = result;
    }
}

// The high-order flux through the x face f of a row, and through the y face g of a column:
// second order one face in from the edge, third two faces in, fifth inside (1 <= f <= nx - 1).
static __device__ __forceinline__
real pack_high_x(const real* q, real vel, int k, int j, int f, int ny, int nx)
{
    int d = min(f, nx - f);
    if (d == 1)
        return 0.5f * vel * (q[IDX3(k, j, f)] + q[IDX3(k, j, f - 1)]);
    if (d == 2)
        return pd_flux3h(q[IDX3(k, j, f - 2)], q[IDX3(k, j, f - 1)],
                         q[IDX3(k, j, f)], q[IDX3(k, j, f + 1)], vel);
    return pd_flux5(q[IDX3(k, j, f - 3)], q[IDX3(k, j, f - 2)], q[IDX3(k, j, f - 1)],
                    q[IDX3(k, j, f)], q[IDX3(k, j, f + 1)], q[IDX3(k, j, f + 2)], vel);
}

static __device__ __forceinline__
real pack_high_y(const real* q, real vel, int k, int g, int i, int ny, int nx)
{
    int d = min(g, ny - g);
    if (d == 1)
        return 0.5f * vel * (q[IDX3(k, g, i)] + q[IDX3(k, g - 1, i)]);
    if (d == 2)
        return pd_flux3h(q[IDX3(k, g - 2, i)], q[IDX3(k, g - 1, i)],
                         q[IDX3(k, g, i)], q[IDX3(k, g + 1, i)], vel);
    return pd_flux5(q[IDX3(k, g - 3, i)], q[IDX3(k, g - 2, i)], q[IDX3(k, g - 1, i)],
                    q[IDX3(k, g, i)], q[IDX3(k, g + 1, i)], q[IDX3(k, g + 2, i)], vel);
}

extern "C" __global__
void scalar_pack_stage(ScalarPack p,
                       const real* __restrict__ ru, const real* __restrict__ rv,
                       const real* __restrict__ rw,
                       const real* __restrict__ rdnw,
                       const real* __restrict__ fnm, const real* __restrict__ fnp,
                       const real* __restrict__ c1h, const real* __restrict__ c2h,
                       const real* __restrict__ mu0, const real* __restrict__ mu,
                       const real* __restrict__ msf,
                       real* __restrict__ rate,   // advective rate of the first scalar, or null
                       real dx_inv, real dy_inv, real dt_eff,
                       int nz, int ny, int nx, int has_msf, int vorder,
                       int spec_zone, int rings, int frame_count)
{
    __shared__ real sy[PACK_N][9][32];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.x * 32 + tx, j = blockIdx.y * 8 + ty, k = blockIdx.z;
    bool in_x = i < nx;
    bool active = in_x && j < ny && k < nz;

    bool south = active && j >= 1;
    real v0 = south ? rv[I3(k, j, i, ny + 1, nx)] : 0.0f;
    bool edge = ty == 7 && in_x && k < nz && j + 1 <= ny - 1;
    real v1 = edge ? rv[I3(k, j + 1, i, ny + 1, nx)] : 0.0f;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        sy[n][ty][tx] = south ? pack_high_y(p.q[n], v0, k, j, i, ny, nx) : 0.0f;
        if (ty == 7) sy[n][8][tx] = edge ? pack_high_y(p.q[n], v1, k, j + 1, i, ny, nx) : 0.0f;
    }
    __syncthreads();

    bool west = active && i >= 1;
    real u0 = west ? ru[I3(k, j, i, ny, nx + 1)] : 0.0f;
    bool last = tx == 31 && active && i + 1 <= nx - 1;
    real u1 = last ? ru[I3(k, j, i + 1, ny, nx + 1)] : 0.0f;
    size_t col = 0, idx = 0;
    real w0 = 0.0f, w1 = 0.0f, m = 1.0f, chm0 = 1.0f, chm = 1.0f, rk = 0.0f;
    int frame = -1;
    bool ring = false;
    if (active) {
        col = (size_t)j * nx + i;
        idx = IDX3(k, j, i);
        w0 = rw[idx];
        w1 = rw[IDX3(k + 1, j, i)];
        if (has_msf) m = msf[col];
        chm0 = __fadd_rn(__fmul_rn(c1h[k], mu0[col]), c2h[k]);
        chm = __fadd_rn(__fmul_rn(c1h[k], mu[col]), c2h[k]);
        rk = rdnw[k];
        frame = pack_frame_index(j, i, ny, nx, rings);
        ring = i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone;
    }
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        const real* q = p.q[n];
        real fx_l = west ? pack_high_x(q, u0, k, j, i, ny, nx) : 0.0f;
        real fx_r = __shfl_down_sync(0xffffffffu, fx_l, 1);
        if (last) fx_r = pack_high_x(q, u1, k, j, i + 1, ny, nx);
        if (!active) continue;
        real tend = 0.0f;
        // WRF rk_update_scalar applies the advective tendency inside the specified zone only.
        if (!ring) {
            real th = -(fx_r - fx_l) * dx_inv - (sy[n][ty + 1][tx] - sy[n][ty][tx]) * dy_inv;
            real fz0 = pd_zface_half(q, w0, k, j, i, nz, ny, nx, fnm, fnp, vorder);
            real fz1 = pd_zface_half(q, w1, k + 1, j, i, nz, ny, nx, fnm, fnp, vorder);
            tend = (has_msf ? (m * th) : th) - (fz1 - fz0) * rk;
        }
        if (n == 0 && rate != nullptr) {
            // RQVFTEN is taken before that zone is left out: WRF advect_scalar leaves out only a boundary cell's
            // own x (y) divergence, as flux_div_scalar does.
            real adv = tend;
            if (ring) {
                real div_x = (i == 0 || i == nx - 1) ? 0.0f : (m * dx_inv) * (fx_r - fx_l);
                real div_y = (j == 0 || j == ny - 1) ? 0.0f : (m * dy_inv) * (sy[n][ty + 1][tx] - sy[n][ty][tx]);
                real fz0 = pd_zface_half(q, w0, k, j, i, nz, ny, nx, fnm, fnp, vorder);
                real fz1 = pd_zface_half(q, w1, k + 1, j, i, nz, ny, nx, fnm, fnp, vorder);
                adv = -div_x - div_y - (fz1 - fz0) * rk;
            }
            real r = __fdiv_rn(adv, chm0);
            rate[idx] = has_msf ? __fmul_rn(r, m) : r;
        }
        if (has_msf) tend = __fmul_rn(tend, m);
        if (frame >= 0 && p.lbc[n] != nullptr)
            tend = __fadd_rn(tend, p.lbc[n][(size_t)k * frame_count + frame]);
        if (p.phys[n] != nullptr) tend = __fadd_rn(tend, p.phys[n][idx]);
        if (p.fix[n] != nullptr) tend = __fadd_rn(tend, p.fix[n][idx]);
#if GPUWM_WENO_SCALAR
        // The WENO unit steps option 3's last stage here, which ends in the floor at zero as the limited ones do.
        real v = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, p.q0[n][idx]), __fmul_rn(dt_eff, tend)), chm);
        p.out[n][idx] = (!(p.flags[n] & 1) || isnan(v) || v > 0.0f) ? v : 0.0f;
#else
        p.out[n][idx] = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, p.q0[n][idx]), __fmul_rn(dt_eff, tend)), chm);
#endif
    }
}

extern "C" __global__
void scalar_pack_fold(ScalarPack p,
                      const real* __restrict__ c1h, const real* __restrict__ c2h,
                      const real* __restrict__ mu0, real dt_eff,
                      int nz, int ny, int nx, int rings, int frame_count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    int k = blockIdx.z;
    if (i >= nx || j >= ny || k >= nz) return;
    size_t idx = IDX3(k, j, i);
    real chm0 = __fadd_rn(__fmul_rn(c1h[k], mu0[(size_t)j * nx + i]), c2h[k]);
    int frame = pack_frame_index(j, i, ny, nx, rings);
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        real v = p.q0[n][idx];
        if (p.fix[n] != nullptr) v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.fix[n][idx]), chm0));
        if (p.phys[n] != nullptr) v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.phys[n][idx]), chm0));
        if (frame >= 0 && p.lbc[n] != nullptr)
            v = __fadd_rn(v, __fdiv_rn(__fmul_rn(dt_eff, p.lbc[n][(size_t)k * frame_count + frame]), chm0));
        p.out[n][idx] = v;
    }
}

// What a face's fluxes need besides the scalar: the mass flux, the low-order flux's scale
// (mass times spacing over the time step) and the Courant number.
struct PackFace { real vel, scale, cr; };

static __device__ __forceinline__
PackFace pack_face(real vel, real mass, real spacing, real dt, real inv_dt)
{
    PackFace f;
    real md = mass * spacing;
    f.vel = vel;
    f.cr = (vel * dt) / md;
    f.scale = md * inv_dt;
    return f;
}

static __device__ __forceinline__
PackFace pack_face_x(const real* ru, const real* mut, const real* msf, real c1, real c2,
                     real dx, real dt, real inv_dt, int has_msf, int k, int j, int f, int ny, int nx)
{
    size_t c = (size_t)j * nx + f;
    real mass = c1 * 0.5f * (mut[c] + mut[c - 1]) + c2;
    real spacing = has_msf ? (dx * 2.0f / (msf[c] + msf[c - 1])) : dx;
    return pack_face(ru[I3(k, j, f, ny, nx + 1)], mass, spacing, dt, inv_dt);
}

static __device__ __forceinline__
PackFace pack_face_y(const real* rv, const real* mut, const real* msf, real c1, real c2,
                     real dy, real dt, real inv_dt, int has_msf, int k, int g, int i, int ny, int nx)
{
    size_t c = (size_t)g * nx + i;
    real mass = c1 * 0.5f * (mut[c] + mut[c - nx]) + c2;
    real spacing = has_msf ? (dy * 2.0f / (msf[c] + msf[c - nx])) : dy;
    return pack_face(rv[I3(k, g, i, ny + 1, nx)], mass, spacing, dt, inv_dt);
}

static __device__ __forceinline__
PackFace pack_face_z(const real* rw, const real* mut, const real* c1h, const real* c2h,
                     const real* rdnw, real dt, real inv_dt, int kf, int j, int i, int ny, int nx)
{
    real spacing = 2.0f / (rdnw[kf] + rdnw[kf - 1]);
    real mass = c1h[kf] * mut[(size_t)j * nx + i] + c2h[kf];
    return pack_face(rw[I3(kf, j, i, ny, nx)], mass, spacing, dt, inv_dt);
}

// Low-order (monotone) flux and the correction to the high-order one.
static __device__ __forceinline__
void pack_flux_x(const real* q, const real* q0, const PackFace& f, int k, int j, int face,
                 int ny, int nx, real* low, real* cor)
{
    real fl = f.scale * flux_upwind(q0[IDX3(k, j, face - 1)], q0[IDX3(k, j, face)], f.cr);
    *low = fl;
    *cor = pack_high_x(q, f.vel, k, j, face, ny, nx) - fl;
}

static __device__ __forceinline__
void pack_flux_y(const real* q, const real* q0, const PackFace& f, int k, int face, int i,
                 int ny, int nx, real* low, real* cor)
{
    real fl = f.scale * flux_upwind(q0[IDX3(k, face - 1, i)], q0[IDX3(k, face, i)], f.cr);
    *low = fl;
    *cor = pack_high_y(q, f.vel, k, face, i, ny, nx) - fl;
}

// Above face Courant 1 the low-order flux is pd_vertical_sl's bounded semi-Lagrangian sum of
// the upstream cells, vel * sum / |cr|, which is the face's scale times the sum (fifth-order
// vertical only; HRRR's advect_scalar_pd).  How many cells is a property of the face: `far`,
// positive when the upstream cells lie below the face's index.
static __device__ __forceinline__
int pack_far(real cr, int kf, int nz)
{
    if (kf <= 1 || kf >= nz - 1 || !(cr > 1.0f || cr < -1.0f)) return 0;
    int shift = (int)cr;
    return min(max(shift, kf == nz - 2 ? -2 : -3), kf == 2 ? 2 : 3);
}

static __device__ __forceinline__
void pack_flux_z(const real* q, const real* q0, const PackFace& f, int far,
                 const real* fnm, const real* fnp,
                 int kf, int j, int i, int nz, int ny, int nx, int vorder, real* low, real* cor)
{
    if (kf <= 0 || kf >= nz) { *low = 0.0f; *cor = 0.0f; return; }
    real below = q0[IDX3(kf - 1, j, i)], above = q0[IDX3(kf, j, i)], share;
    if (far == 0) {
        share = flux_upwind(below, above, f.cr);
    } else if (far > 0) {
        share = below;
        if (far > 1) share = share + q0[IDX3(kf - 2, j, i)];
        if (far > 2) share = share + q0[IDX3(kf - 3, j, i)];
    } else {
        share = above;
        if (far < -1) share = share + q0[IDX3(kf + 1, j, i)];
        if (far < -2) share = share + q0[IDX3(kf + 2, j, i)];
        share = -share;
    }
    real fl = f.scale * share;
    *low = fl;
    *cor = pd_zface_half(q, f.vel, kf, j, i, nz, ny, nx, fnm, fnp, vorder) - fl;
}

#define PACK_LIMITER_ARGUMENTS \
    ScalarPack p, \
    const real* __restrict__ ru, const real* __restrict__ rv, const real* __restrict__ rw, \
    const real* __restrict__ mu_old, const real* __restrict__ mut, \
    const real* __restrict__ c1h, const real* __restrict__ c2h, \
    const real* __restrict__ rdnw, const real* __restrict__ fnm, const real* __restrict__ fnp, \
    const real* __restrict__ msf, \
    real dx, real dy, real dx_inv, real dy_inv, real dt, \
    int nz, int ny, int nx, int has_msf, int vorder, int long_steps, int spec_zone

// The face fluxes of a 32 x 8 block, once each: y faces through shared memory, x faces
// through the warp, the two eta faces of a cell where it needs them.
#define PACK_LIMITER_FACES \
    __shared__ real sy[PACK_N][2][9][32]; \
    int tx = threadIdx.x, ty = threadIdx.y; \
    int i = blockIdx.x * 32 + tx, j = blockIdx.y * 8 + ty, k = blockIdx.z; \
    bool in_x = i < nx; \
    bool active = in_x && j < ny && k < nz; \
    real inv_dt = 1.0f / dt; \
    real c1 = k < nz ? c1h[k] : 0.0f, c2 = k < nz ? c2h[k] : 0.0f; \
    const PackFace none = {0.0f, 0.0f, 0.0f}; \
    bool south = active && j >= 1; \
    PackFace y0 = south ? pack_face_y(rv, mut, msf, c1, c2, dy, dt, inv_dt, has_msf, k, j, i, ny, nx) : none; \
    bool edge = ty == 7 && in_x && k < nz && j + 1 <= ny - 1; \
    PackFace y1 = edge ? pack_face_y(rv, mut, msf, c1, c2, dy, dt, inv_dt, has_msf, k, j + 1, i, ny, nx) : none; \
    _Pragma("unroll") \
    for (int n = 0; n < PACK_N; ++n) { \
        real low = 0.0f, cor = 0.0f; \
        if (south) pack_flux_y(p.q[n], p.q0[n], y0, k, j, i, ny, nx, &low, &cor); \
        sy[n][0][ty][tx] = low; \
        sy[n][1][ty][tx] = cor; \
        if (ty == 7) { \
            low = 0.0f; cor = 0.0f; \
            if (edge) pack_flux_y(p.q[n], p.q0[n], y1, k, j + 1, i, ny, nx, &low, &cor); \
            sy[n][0][8][tx] = low; \
            sy[n][1][8][tx] = cor; \
        } \
    } \
    __syncthreads(); \
    bool west = active && i >= 1; \
    PackFace x0 = west ? pack_face_x(ru, mut, msf, c1, c2, dx, dt, inv_dt, has_msf, k, j, i, ny, nx) : none; \
    bool last = tx == 31 && active && i + 1 <= nx - 1; \
    PackFace x1 = last ? pack_face_x(ru, mut, msf, c1, c2, dx, dt, inv_dt, has_msf, k, j, i + 1, ny, nx) : none; \
    PackFace z0 = active && k > 0 \
        ? pack_face_z(rw, mut, c1h, c2h, rdnw, dt, inv_dt, k, j, i, ny, nx) : none; \
    PackFace z1 = active && k + 1 < nz \
        ? pack_face_z(rw, mut, c1h, c2h, rdnw, dt, inv_dt, k + 1, j, i, ny, nx) : none; \
    int far0 = long_steps && active ? pack_far(z0.cr, k, nz) : 0; \
    int far1 = long_steps && active ? pack_far(z1.cr, k + 1, nz) : 0; \
    size_t col = active ? (size_t)j * nx + i : 0, idx = active ? IDX3(k, j, i) : 0; \
    real m = active && has_msf ? msf[col] : 1.0f; \
    real rk = active ? rdnw[k] : 0.0f

#define PACK_LIMITER_XZ \
    const real* q = p.q[n]; \
    const real* q0 = p.q0[n]; \
    real xl0 = 0.0f, xc0 = 0.0f; \
    if (west) pack_flux_x(q, q0, x0, k, j, i, ny, nx, &xl0, &xc0); \
    real xl1 = __shfl_down_sync(0xffffffffu, xl0, 1); \
    real xc1 = __shfl_down_sync(0xffffffffu, xc0, 1); \
    if (last) pack_flux_x(q, q0, x1, k, j, i + 1, ny, nx, &xl1, &xc1); \
    if (tx == 31 && !last) { xl1 = 0.0f; xc1 = 0.0f; } \
    if (!active) continue; \
    real yl0 = sy[n][0][ty][tx], yc0 = sy[n][1][ty][tx]; \
    real yl1 = sy[n][0][ty + 1][tx], yc1 = sy[n][1][ty + 1][tx]; \
    real zl0, zc0, zl1, zc1; \
    pack_flux_z(q, q0, z0, far0, fnm, fnp, k, j, i, nz, ny, nx, vorder, &zl0, &zc0); \
    pack_flux_z(q, q0, z1, far1, fnm, fnp, k + 1, j, i, nz, ny, nx, vorder, &zl1, &zc1)

extern "C" __global__
void scalar_pack_scale(PACK_LIMITER_ARGUMENTS)
{
    PACK_LIMITER_FACES;
    bool rim = i == 0 || i == nx - 1 || j == 0 || j == ny - 1;
    real chm0 = active ? c1 * mu_old[col] + c2 : 1.0f;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        PACK_LIMITER_XZ;
        if (rim) { p.sc[n][idx] = 1.0f; continue; }
        real dh = dx_inv * (xl1 - xl0) + dy_inv * (yl1 - yl0);
        real dz = rk * (zl1 - zl0);
        real m2 = m * m;
        real ph_low = chm0 * q0[idx] - dt * (m2 * dh + m * dz);
        real fo = dt * (m2 * (dx_inv * (fmaxf(0.0f, xc1) - fminf(0.0f, xc0))
                              + dy_inv * (fmaxf(0.0f, yc1) - fminf(0.0f, yc0)))
                        + m * rk * (fminf(0.0f, zc1) - fmaxf(0.0f, zc0)));
        p.sc[n][idx] = (fo > ph_low) ? fminf(1.0f, fmaxf(0.0f, ph_low / (fo + 1e-20f))) : 1.0f;
    }
}

// The scale of the cell a correction flux drains: the lower-index cell for a positive one.
static __device__ __forceinline__
real pack_donor(real flux, real below, real above)
{
    return flux > 0.0f ? below : (flux < 0.0f ? above : 1.0f);
}

extern "C" __global__
void scalar_pack_apply(PACK_LIMITER_ARGUMENTS)
{
    PACK_LIMITER_FACES;
    bool ring = i < spec_zone || i >= nx - spec_zone || j < spec_zone || j >= ny - spec_zone;
    bool rim = i == 0 || i == nx - 1 || j == 0 || j == ny - 1;
    real chm0 = active ? __fadd_rn(__fmul_rn(c1, mu_old[col]), c2) : 1.0f;
    real chm = active ? __fadd_rn(__fmul_rn(c1, mut[col]), c2) : 1.0f;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) {
        PACK_LIMITER_XZ;
        real t = 0.0f;
        if (!ring && !rim) {
            const real* sc = p.sc[n];
            real own = sc[idx];
            real x_l = xl0 + pack_donor(xc0, sc[idx - 1], own) * xc0;
            real x_r = xl1 + pack_donor(xc1, own, sc[idx + 1]) * xc1;
            real y_l = yl0 + pack_donor(yc0, sc[idx - nx], own) * yc0;
            real y_r = yl1 + pack_donor(yc1, own, sc[idx + nx]) * yc1;
            size_t plane = (size_t)ny * nx;
            // The eta axis points down in mass: a positive flux drains the cell above the face.
            real z_b = zl0 + pack_donor(zc0, own, sc[k > 0 ? idx - plane : idx]) * zc0;
            real z_t = zl1 + pack_donor(zc1, sc[k < nz - 1 ? idx + plane : idx], own) * zc1;
            t = -m * (dx_inv * (x_r - x_l) + dy_inv * (y_r - y_l)) - rk * (z_t - z_b);
            if (has_msf) t = __fmul_rn(t, m);
        }
        real v = __fdiv_rn(__fadd_rn(__fmul_rn(chm0, q0[idx]), __fmul_rn(dt, t)), chm);
        p.out[n][idx] = (!(p.flags[n] & 1) || isnan(v) || v > 0.0f) ? v : 0.0f;
    }
}

extern "C" __global__
void scalar_pack_copy(ScalarPack p, int count)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= count) return;
#pragma unroll
    for (int n = 0; n < PACK_N; ++n) p.out[n][c] = p.q[n][c];
}
