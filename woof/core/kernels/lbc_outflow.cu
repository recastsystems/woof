// The outflow edge of a specified domain (gpuwm/ingest/lateral_outflow.py).
//
// Where the wind leaves the domain the forcing frame cannot bring its own air in: what stands at the
// edge is the model's air on its way out.  WRF's zone holds the frame's temperature, moisture, mass and
// wind there all the same, and where the frame has drifted from the model the held strip is a cold (or
// warm) column with the wrong surface pressure: a standing density current whose first free row converges
// and rains.  These kernels write the forcing tables one step is served, with the outflow part of the
// column carried by the model:
//   edge_outflow_weight   w(k, s): 1 where the wind leaves or stands still, the frame's and the model's both;
//                         two blocks, a side's own and, in the square two sides share, the other side's; there the
//                         rows take the two blended by the depth in each side's rows (edge_weight)
//   edge_outflow_columns  theta and qv = the frame plus w times the departure of the first free row from
//                         the frame there, in the lower part of the column and over level ground (a valley's
//                         cold pool is not set on the ridge beside it), and not beyond both the frame's own value
//                         and that row's by more than EDGE_BEYOND; column mass and geopotential =
//                         the frame's, moved so that the new column stands hydrostatically under the
//                         frame's geopotential at the lid
//   edge_wind_shape       r(k, s): how the model spreads its wind speed over the lowest layer on the first free
//                         row, against how the frame spreads its own there (a source on pressure levels draws
//                         that layer as a straight line from its 10 m wind up); between 1/2 and 2
//   edge_outflow_wind     u and v = the frame's times r, coupled with the new mass; where the first free row's air
//                         is stable and its normal wind sends more air out than that, the lower part of the column
//                         takes the model's (a source on pressure levels has no night jet in that layer; an edge that
//                         holds the jet's air back piles it into a ridge of surface pressure along the side, which
//                         turns and slows the night's wind inside it)
//   edge_outflow_corner   u and v in the square two sides share: each wind takes the rule of the side it
//                         crosses at that side, and passes to the other side's over the zone's width
//   edge_outflow_scalar   every other mass-coupled scalar: w times the first free row's value plus
//                         (1 - w) times the frame's (what leaves is the model's own cloud and rain)
// Where w is 0 the mass, temperature, moisture and scalars are the frame's words (value + dtbc*tendency,
// tendency).
//
// Sides: 0 west, 1 east (tables (nz, ny, width)), 2 south, 3 north (tables (nz, width, nx)); width index 0
// is the outermost row.  The donor row is width index ``donor``, the first row no relaxation touches.

#define EDGE_THREADS (blockDim.x)

static __device__ __forceinline__ size_t edge_index(int side, int k, int s, int d, int along, int width)
{
    return side < 2 ? ((size_t)k*along + s)*width + d : ((size_t)k*width + d)*along + s;
}

// Mass (or matching staggered) point of along-edge index s, distance d.
static __device__ __forceinline__ void edge_cell(int side, int s, int d, int ny, int nx, int* j, int* i)
{
    if (side < 2) { *j = s; *i = side == 0 ? d : nx - 1 - d; }
    else          { *i = s; *j = side == 2 ? d : ny - 1 - d; }
}

static __device__ __forceinline__ int edge_clamp(int s, int along, int donor, int corners)
{
    if ((corners & 1) && s < donor) return donor;
    if ((corners & 2) && s > along - 1 - donor) return along - 1 - donor;
    return s;
}

// The weight of level k, along-edge index s, distance d.  The square two sides share joins both strips: with p the
// cells left to the inner edge of this side's rows and q those left to the other side's, the weight is
// (p own + q other)/(p + q).  It is this side's own where the square ends along it (q = 0) and the other side's on the
// donor row (p = 0), so neither strip meets a step, and both sides' tables hold one column: the x side's term stands
// first whichever table is written, for the same word.
static __device__ __forceinline__ real edge_weight(
    const real* weight, int side, int k, int s, int d, int donor, int corners, int along, int nz)
{
    const real own = weight[(size_t)k*along + s];
    const int q = abs(s - edge_clamp(s, along, donor, corners));
    if (q == 0) return own;
    const real other = weight[(size_t)(nz + k)*along + s];
    const int p = d < donor ? donor - d : 0;
    const real x = side < 2 ? (real)p*own : (real)q*other, y = side < 2 ? (real)q*other : (real)p*own;
    const real sum = __fadd_rn(x, y);
    return sum/(real)(p + q);
}

static __device__ __forceinline__ real edge_ramp(real outward, real a, real b)
{
    real x = (outward - a)/(b - a);
    x = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    return x*x*(3.0f - 2.0f*x);
}

// The share of the departure a level takes: 1 below eta ``hi``, 0 above ``lo``.
static __device__ __forceinline__ real edge_share(real eta, real lo, real hi)
{
    real x = (eta - lo)/(hi - lo);
    x = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    return x*x*(3.0f - 2.0f*x);
}

// Outward wind of the frame through the donor cell's face toward side ``to``, read from the tables of ``side``:
// its own normal wind when ``to`` is ``side``, its along-edge wind for a side that meets it at a corner.
static __device__ __forceinline__ real edge_frame_outward(
    int side, int to, const real* value, const real* tendency, const real* mu_v, const real* mu_t,
    const real* mub2d, const real* msf, int has_msf, real c1, real c2, real dtbc,
    int k, int sc, int donor, int along, int width, int ny, int nx)
{
    const bool normal = to == side, high = (to & 1) != 0;
    const int s = !normal && high ? sc + 1 : sc;
    const int beside = high ? (sc + 1 < along ? sc + 1 : sc) : (sc > 0 ? sc - 1 : 0);        // a tile's own end
    const int s0 = normal ? sc : beside, d0 = normal ? donor - 1 : donor;
    const bool is_u = to < 2;
    const int nyw = is_u ? ny : ny + 1, nxw = is_u ? nx + 1 : nx;
    int j0, i0, j1, i1, jw, iw;
    edge_cell(side, s0, d0, ny, nx, &j0, &i0);
    edge_cell(side, sc, donor, ny, nx, &j1, &i1);
    edge_cell(side, s, donor, nyw, nxw, &jw, &iw);
    const size_t m0 = edge_index(side, 0, s0, d0, along, width);
    const size_t m1 = edge_index(side, 0, sc, donor, along, width);
    const size_t t = edge_index(side, k, s, donor, normal ? along : along + 1, width);
    const real mu = 0.5f*((mub2d[(size_t)j0*nx + i0] + (mu_v[m0] + dtbc*mu_t[m0]))
                          + (mub2d[(size_t)j1*nx + i1] + (mu_v[m1] + dtbc*mu_t[m1])));
    const real wind = (value[t] + dtbc*tendency[t])*(has_msf ? msf[(size_t)jw*nxw + iw] : 1.0f)/(c1*mu + c2);
    return high ? wind : -wind;
}

// Outward normal wind of the model in the donor cell, the mean of its two faces.
static __device__ __forceinline__ real edge_outward(int side, const real* u, const real* v,
                                                    int k, int j, int i, int ny, int nx)
{
    if (side < 2) {
        const real n = 0.5f*(u[I3(k, j, i, ny, nx + 1)] + u[I3(k, j, i + 1, ny, nx + 1)]);
        return side == 0 ? -n : n;
    }
    const real n = 0.5f*(v[I3(k, j, i, ny + 1, nx)] + v[I3(k, j + 1, i, ny + 1, nx)]);
    return side == 2 ? -n : n;
}

// The share left where the ground steps between a forced cell and the donor row (base column mass, Pa).
static __device__ __forceinline__ real edge_level_ground(real step, real lo, real hi)
{
    real x = (fabsf(step) - lo)/(hi - lo);
    x = x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    return 1.0f - x*x*(3.0f - 2.0f*x);
}

extern "C" __global__
void edge_outflow_weight(
    const real* __restrict__ u, const real* __restrict__ v,
    const real* __restrict__ u_v, const real* __restrict__ u_t,
    const real* __restrict__ v_v, const real* __restrict__ v_t,
    const real* __restrict__ mu_v, const real* __restrict__ mu_t,
    const real* __restrict__ mub2d, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    real* __restrict__ weight,
    real a, real b, real dtbc, int has_msf,
    int side, int donor, int corners, int along, int width, int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz*along) return;
    const int k = (int)(tid/along);
    const int s = (int)(tid - (size_t)k*along);
    const int sc = edge_clamp(s, along, donor, corners);
    const bool side_u = side < 2;
    int j, i;
    edge_cell(side, sc, donor, ny, nx, &j, &i);
    real w = edge_ramp(fminf(edge_frame_outward(
        side, side, side_u ? u_v : v_v, side_u ? u_t : v_t, mu_v, mu_t, mub2d, side_u ? msfu : msfv, has_msf,
        c1h[k], c2h[k], dtbc, k, sc, donor, along, width, ny, nx), edge_outward(side, u, v, k, j, i, ny, nx)), a, b);
    real other_side = w;
    if (s != sc) {
        const int low = s < sc;
        const int other = side < 2 ? (low ? 2 : 3) : (low ? 0 : 1);
        other_side = edge_ramp(fminf(edge_frame_outward(
            side, other, side_u ? v_v : u_v, side_u ? v_t : u_t, mu_v, mu_t, mub2d, side_u ? msfv : msfu, has_msf,
            c1h[k], c2h[k], dtbc, k, sc, donor, along, width, ny, nx), edge_outward(other, u, v, k, j, i, ny, nx)), a, b);
    }
    weight[(size_t)k*along + s] = w;
    weight[(size_t)(nz + k)*along + s] = other_side;
}

// The edge holds the frame's air moved by the departure of the first free row, and the frame's own change over the
// rows between goes with it.  Where that change is large, a dry line or a pool of cold air on the first free row alone,
// the sum left both the frame at the edge and the model: 311.8 K for 304.6 and 303.7 (12 km from GFS, 27 May 2026).
// It stays within this much of the two.  In a 3 km run from HRRR the sum lay within it in every hour.
#define EDGE_BEYOND_K 1.0f
#define EDGE_BEYOND_QV 1.5e-3f
static __device__ __forceinline__ real edge_within(real value, real frame, real own, real beyond)
{
    const real lo = (frame < own ? frame : own) - beyond, hi = (frame < own ? own : frame) + beyond;
    return value < lo ? lo : (value > hi ? hi : value);
}

extern "C" __global__
void edge_outflow_columns(
    const real* __restrict__ weight,
    const real* __restrict__ th_v, const real* __restrict__ th_t,
    const real* __restrict__ ph_v, const real* __restrict__ ph_t,
    const real* __restrict__ mu_v, const real* __restrict__ mu_t,
    const real* __restrict__ qv_v, const real* __restrict__ qv_t,
    real* __restrict__ th_ov, real* __restrict__ th_ot,
    real* __restrict__ ph_ov, real* __restrict__ ph_ot,
    real* __restrict__ mu_ov, real* __restrict__ mu_ot,
    real* __restrict__ qv_ov, real* __restrict__ qv_ot,
    const real* __restrict__ mub2d, const real* __restrict__ mup,
    const real* __restrict__ thb, const real* __restrict__ thp,
    const real* __restrict__ php, const real* __restrict__ qv,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ c1f, const real* __restrict__ c2f,
    const real* __restrict__ dnw,
    real p_top, real rd_p0, real p0_inv, real cvcp, real rvovrd, real reach_lo, real reach_hi,
    real step_lo, real step_hi,
    real dtbc, real dt, int has_qv, int thb_3d, int theta_m,
    int side, int donor, int spec_zone, int corners, int along, int width,
    int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= (size_t)along*width) return;
    const int s = (int)(tid/width);
    const int d = (int)(tid - (size_t)s*width);
    const size_t m = edge_index(side, 0, s, d, along, width);
    const real mu_f = mu_v[m] + dtbc*mu_t[m];
    const int sc = edge_clamp(s, along, donor, corners);
    int j, i, jc, ic;
    edge_cell(side, s, d, ny, nx, &j, &i);
    edge_cell(side, sc, donor, ny, nx, &jc, &ic);
    const size_t cell = (size_t)j*nx + i;
    const size_t give = (size_t)jc*nx + ic;
    const real level_ground = edge_level_ground(mub2d[cell] - mub2d[give], step_lo, step_hi);
    bool active = false;
    for (int k = 0; k < nz; ++k) active = active || level_ground*edge_weight(weight, side, k, s, d, donor, corners, along, nz) > 0.0f;
    if (!active) {
        mu_ov[m] = mu_f; mu_ot[m] = mu_t[m];
        for (int k = 0; k <= nz; ++k) {
            const size_t t = edge_index(side, k, s, d, along, width);
            ph_ov[t] = ph_v[t] + dtbc*ph_t[t]; ph_ot[t] = ph_t[t];
            if (k == nz) break;
            th_ov[t] = th_v[t] + dtbc*th_t[t]; th_ot[t] = th_t[t];
            if (has_qv) { qv_ov[t] = qv_v[t] + dtbc*qv_t[t]; qv_ot[t] = qv_t[t]; }
        }
        return;
    }
    const real mu_full = mub2d[cell] + mu_f;
    const size_t md = edge_index(side, 0, sc, donor, along, width);
    const real mu_donor = mub2d[give] + (mu_v[md] + dtbc*mu_t[md]);
    const real moist = theta_m ? 0.0f : rvovrd;

    // The mass correction: Newton steps on "the lid's geopotential does not move".
    real dmu = 0.0f, lift = 0.0f;
    for (int pass = 0; pass < 4; ++pass) {
        const bool write = pass == 3;
        // Pressure sums over the column, top fixed.
        real column = 0.0f, dcolumn = 0.0f, dmass = 0.0f;
        real level = 1.0f;
        for (int k = 0; k < nz; ++k) {
            const size_t t = edge_index(side, k, s, d, along, width);
            const size_t td = edge_index(side, k, sc, donor, along, width);
            const real w = level_ground*edge_weight(weight, side, k, s, d, donor, corners, along, nz)
                           *edge_share(level + 0.5f*dnw[k], reach_lo, reach_hi);
            level += dnw[k];
            const real mass = c1h[k]*mu_full + c2h[k];
            const real q = has_qv ? (qv_v[t] + dtbc*qv_t[t])/mass : 0.0f;
            real qn = q;
            if (has_qv) {
                const real qd = (qv_v[td] + dtbc*qv_t[td])/(c1h[k]*mu_donor + c2h[k]);
                const real qo = qv[I3(k, jc, ic, ny, nx)];
                qn = edge_within(q + w*(qo - qd), q, qo, EDGE_BEYOND_QV);
                qn = qn > 0.0f ? qn : 0.0f;
            }
            const real eta = -dnw[k];
            column += eta*mass*(1.0f + q);
            dcolumn += eta*((mass + c1h[k]*dmu)*(1.0f + qn) - mass*(1.0f + q));
            dmass += eta*c1h[k]*(1.0f + qn);
        }
        real low = p_top + column, dlow = dcolumn, slow = dmass, slope = 0.0f;
        lift = 0.0f;
        level = 1.0f;
        const real mu_new = mu_f + dmu;
        if (write) {
            mu_ov[m] = mu_new;
            mu_ot[m] = d < spec_zone ? (mu_new - mup[cell])/dt : 0.0f;
        }
        for (int k = 0; k <= nz; ++k) {
            const size_t t = edge_index(side, k, s, d, along, width);
            if (write) {
                const real mf = c1f[k]*mu_full + c2f[k];
                const real mfn = mf + c1f[k]*dmu;
                const real phn = (ph_v[t] + dtbc*ph_t[t])/mf + lift;
                ph_ov[t] = mfn*phn;
                ph_ot[t] = d < spec_zone
                    ? (mfn*phn - (c1f[k]*(mub2d[cell] + mup[cell]) + c2f[k])
                                 *php[I3(k, j, i, ny, nx)])/dt : 0.0f;
            }
            if (k == nz) break;
            const size_t td = edge_index(side, k, sc, donor, along, width);
            const real w = level_ground*edge_weight(weight, side, k, s, d, donor, corners, along, nz)
                           *edge_share(level + 0.5f*dnw[k], reach_lo, reach_hi);
            level += dnw[k];
            const real mass = c1h[k]*mu_full + c2h[k];
            const real massn = mass + c1h[k]*dmu;
            const real massd = c1h[k]*mu_donor + c2h[k];
            const size_t hd = thb_3d ? I3(k, jc, ic, ny, nx) : (size_t)k;
            const real th = (th_v[t] + dtbc*th_t[t])/mass + 300.0f;
            const real thd = (th_v[td] + dtbc*th_t[td])/massd + 300.0f;
            const real tho = thb[hd] + thp[I3(k, jc, ic, ny, nx)];
            const real thn = edge_within(th + w*(tho - thd), th, tho, EDGE_BEYOND_K);
            const real q = has_qv ? (qv_v[t] + dtbc*qv_t[t])/mass : 0.0f;
            real qn = q;
            if (has_qv) {
                const real qd = (qv_v[td] + dtbc*qv_t[td])/massd;
                const real qo = qv[I3(k, jc, ic, ny, nx)];
                qn = edge_within(q + w*(qo - qd), q, qo, EDGE_BEYOND_QV);
                qn = qn > 0.0f ? qn : 0.0f;
            }
            const real eta = -dnw[k];
            const real layer = eta*mass*(1.0f + q);
            const real dlayer = eta*(massn*(1.0f + qn) - mass*(1.0f + q));
            const real slayer = eta*c1h[k]*(1.0f + qn);
            const real p = low - 0.5f*layer;
            const real dp = dlow - 0.5f*dlayer;
            const real sp = slow - 0.5f*slayer;
            const real tv = th*(1.0f + moist*q), tvn = thn*(1.0f + moist*qn);
            const real thick = eta*mass*rd_p0*tv*powf(p*p0_inv, -cvcp);
            const real x = log1pf(c1h[k]*dmu/mass) + log1pf((tvn - tv)/tv) - cvcp*log1pf(dp/p);
            const real grow = expm1f(x);
            lift += thick*grow;
            slope += thick*(1.0f + grow)*(c1h[k]/massn - cvcp*sp/(p + dp));
            low -= layer; dlow -= dlayer; slow -= slayer;
            if (write) {
                const real thc = massn*(thn - 300.0f);
                th_ov[t] = thc;
                th_ot[t] = 0.0f;
                const real massnow = c1h[k]*(mub2d[cell] + mup[cell]) + c2h[k];
                if (d < spec_zone) {
                    const size_t h = thb_3d ? I3(k, j, i, ny, nx) : (size_t)k;
                    th_ot[t] = (thc - massnow*(thb[h] + thp[I3(k, j, i, ny, nx)] - 300.0f))/dt;
                }
                if (has_qv) {
                    qv_ov[t] = massn*qn;
                    qv_ot[t] = d < spec_zone
                        ? (massn*qn - massnow*qv[I3(k, j, i, ny, nx)])/dt : 0.0f;
                }
            }
        }
        if (!write && slope > 0.0f) dmu -= lift/slope;
    }
}

// Wind speed at a side's first free row, along-edge index s: the normal wind on the row's outer face and the
// mean of the along-edge wind's two points.
static __device__ __forceinline__ real edge_model_speed(int side, const real* u, const real* v,
                                                        int k, int s, int donor, int ny, int nx)
{
    int j, i, jf, fi;
    edge_cell(side, s, donor, ny, nx, &j, &i);
    edge_cell(side, s, donor, side < 2 ? ny : ny + 1, side < 2 ? nx + 1 : nx, &jf, &fi);
    const real n = side < 2 ? u[I3(k, jf, fi, ny, nx + 1)] : v[I3(k, jf, fi, ny + 1, nx)];
    const real t = side < 2 ? 0.5f*(v[I3(k, j, i, ny + 1, nx)] + v[I3(k, j + 1, i, ny + 1, nx)])
                            : 0.5f*(u[I3(k, j, i, ny, nx + 1)] + u[I3(k, j, i + 1, ny, nx + 1)]);
    return sqrtf(n*n + t*t);
}

extern "C" __global__
void edge_wind_shape(
    const real* __restrict__ u, const real* __restrict__ v,
    const real* __restrict__ u_v, const real* __restrict__ u_t,
    const real* __restrict__ v_v, const real* __restrict__ v_t,
    const real* __restrict__ mu_v, const real* __restrict__ mu_t,
    const real* __restrict__ mub2d, const real* __restrict__ msfu, const real* __restrict__ msfv,
    const real* __restrict__ c1h, const real* __restrict__ c2h, const real* __restrict__ dnw,
    real* __restrict__ shape,
    real shape_lo, real shape_hi, real limit, real calm, real dtbc, int has_msf,
    int side, int donor, int deep, int corners, int along, int width, int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz*along) return;
    const int k = (int)(tid/along);
    const int sc = edge_clamp((int)(tid - (size_t)k*along), along, donor, corners);
    const bool side_u = side < 2;
    const int low = side_u ? 2 : 0;
    const size_t m = edge_index(side, 0, sc, donor, along, width);
    int j, i;
    edge_cell(side, sc, donor, ny, nx, &j, &i);
    const real mu = mub2d[(size_t)j*nx + i] + (mu_v[m] + dtbc*mu_t[m]);
    // The model's speed is a mean over five points along the edge, ``deep`` cells in: one eddy is not a profile,
    // and on the first free row the profile is the edge's own wind come back.
    const int s0 = sc > 2 ? sc - 2 : 0, s1 = sc + 2 < along ? sc + 2 : along - 1;
    real part = 0.0f, mine = 0.0f, frame = 0.0f, mean = 0.0f, mean_f = 0.0f, mass = 0.0f, eta = 1.0f;
    for (int n = 0; n < nz; ++n) {
        const real share = edge_share(eta + 0.5f*dnw[n], shape_lo, shape_hi);
        eta += dnw[n];
        if (share <= 0.0f) break;
        real sm = 0.0f;
        for (int s = s0; s <= s1; ++s) sm += edge_model_speed(side, u, v, n, s, deep, ny, nx);
        sm /= (real)(s1 - s0 + 1);
        const real across = edge_frame_outward(side, side, side_u ? u_v : v_v, side_u ? u_t : v_t, mu_v, mu_t, mub2d,
            side_u ? msfu : msfv, has_msf, c1h[n], c2h[n], dtbc, n, sc, donor, along, width, ny, nx);
        const real a = edge_frame_outward(side, low, side_u ? v_v : u_v, side_u ? v_t : u_t, mu_v, mu_t, mub2d,
            side_u ? msfv : msfu, has_msf, c1h[n], c2h[n], dtbc, n, sc, donor, along, width, ny, nx);
        const real b = edge_frame_outward(side, low + 1, side_u ? v_v : u_v, side_u ? v_t : u_t, mu_v, mu_t, mub2d,
            side_u ? msfv : msfu, has_msf, c1h[n], c2h[n], dtbc, n, sc, donor, along, width, ny, nx);
        const real f = 0.5f*(b - a);
        const real sf = sqrtf(across*across + f*f);
        const real layer = -dnw[n]*(c1h[n]*mu + c2h[n])*share;
        mean += layer*sm; mean_f += layer*sf; mass += layer;
        if (n == k) { part = share; mine = sm; frame = sf; }
    }
    real r = 1.0f;
    if (part > 0.0f) {
        // ``calm`` keeps the ratio near 1 where either wind is too light to have a profile.
        r = ((mine + calm)*(mean_f/mass + calm))/((mean/mass + calm)*(frame + calm));
        r = r > limit ? limit : (r < 1.0f/limit ? 1.0f/limit : r);
        r = 1.0f + part*(r - 1.0f);
    }
    shape[tid] = r;
}

// kind 0: u, 1: v.  ``along`` is the wind table's own along-edge length, ``mass_along`` the mass points'.
extern "C" __global__
void edge_outflow_wind(
    const real* __restrict__ shape,
    const real* __restrict__ value, const real* __restrict__ tendency,
    const real* __restrict__ mu_v, const real* __restrict__ mu_t,
    const real* __restrict__ mu_new,
    real* __restrict__ out_v, real* __restrict__ out_t,
    const real* __restrict__ mub2d, const real* __restrict__ mup,
    const real* __restrict__ wind, const real* __restrict__ msf,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    const real* __restrict__ weight, const real* __restrict__ dnw,
    const real* __restrict__ thb, const real* __restrict__ thp,
    real dtbc, real dt, real reach_lo, real reach_hi, real stable_eta, real stable_lo, real stable_hi,
    int has_msf, int thb_3d, int kind,
    int side, int donor, int spec_zone, int corners, int along, int mass_along, int width,
    int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz*along*width) return;
    const int k = (int)(tid/((size_t)along*width));
    const int p = (int)(tid - (size_t)k*along*width);
    const int s = p/width, d = p - s*width;
    const size_t t = edge_index(side, k, s, d, along, width);
    const bool normal = (kind == 0) == (side < 2);
    const int nyw = kind == 1 ? ny + 1 : ny, nxw = kind == 0 ? nx + 1 : nx;
    // The two mass points a face averages: across the edge for the normal wind, along it for the other.
    int s0 = s, s1 = s, d0 = d, d1 = d;
    if (normal) { d0 = d > 0 ? d - 1 : 0; }
    else { s0 = s > 0 ? s - 1 : 0; s1 = s < mass_along ? s : mass_along - 1; }
    int j0, i0, j1, i1, jw, iw;
    edge_cell(side, s0, d0, ny, nx, &j0, &i0);
    edge_cell(side, s1, d1, ny, nx, &j1, &i1);
    edge_cell(side, s, d, nyw, nxw, &jw, &iw);
    const size_t m0 = edge_index(side, 0, s0, d0, mass_along, width);
    const size_t m1 = edge_index(side, 0, s1, d1, mass_along, width);
    const size_t q0 = (size_t)j0*nx + i0, q1 = (size_t)j1*nx + i1;
    const real face = 0.5f*((mub2d[q0] + (mu_v[m0] + dtbc*mu_t[m0])) + (mub2d[q1] + (mu_v[m1] + dtbc*mu_t[m1])));
    const real face_new = 0.5f*((mub2d[q0] + mu_new[m0]) + (mub2d[q1] + mu_new[m1]));
    const real f = has_msf ? msf[(size_t)jw*nxw + iw] : 1.0f;
    const real r = 0.5f*(shape[(size_t)k*mass_along + s0] + shape[(size_t)k*mass_along + s1]);
    real next = r*(value[t] + dtbc*tendency[t])*((c1h[k]*face_new + c2h[k])/(c1h[k]*face + c2h[k]));
    if (normal) {
        // Air on its way out is let out: where the first free row's air is stable and sends more out than the
        // frame's wind would take, the lower part of the column takes the model's normal wind (with the share
        // theta takes).  By day the mixed layer's wind is the frame's to set, as before.  In a corner square this is
        // the crossed side's own weight; edge_outflow_corner passes to the other side's wind.
        real eta = 1.0f;
        for (int n = 0; n < k; ++n) eta += dnw[n];
        real a = weight[(size_t)k*mass_along + s]
                 *edge_share(eta + 0.5f*dnw[k], reach_lo, reach_hi);
        int jd, id, jm, im;
        edge_cell(side, s, donor, nyw, nxw, &jd, &id);
        const real extra = (c1h[k]*face_new + c2h[k])*wind[I3(k, jd, id, nyw, nxw)]/f - next;
        if (a > 0.0f && (side & 1 ? extra : -extra) > 0.0f) {
            edge_cell(side, s < mass_along ? s : mass_along - 1, donor, ny, nx, &jm, &im);
            const real low = thb[thb_3d ? I3(0, jm, im, ny, nx) : 0] + thp[I3(0, jm, im, ny, nx)];
            real rise = 0.0f, top = 1.0f;
            for (int n = 0; n < nz; ++n) {
                top += dnw[n];
                if (top < stable_eta) {
                    rise = thb[thb_3d ? I3(n, jm, im, ny, nx) : n] + thp[I3(n, jm, im, ny, nx)] - low;
                    break;
                }
            }
            next += a*edge_share(rise, stable_lo, stable_hi)*extra;
        }
    }
    out_v[t] = next;
    out_t[t] = 0.0f;
    if (d < spec_zone) {
        // The state's own face mass, the edge face taking its one column.
        const real now = 0.5f*((mub2d[q0] + mup[q0]) + (mub2d[q1] + mup[q1]));
        out_t[t] = (next - (c1h[k]*now + c2h[k])*wind[I3(k, jw, iw, nyw, nxw)]/f)/dt;
    }
}

// The square where an x side and a y side meet.  Each side wrote both winds there by its own rule: the wind that
// crosses the side with the model's outflow in it, the wind along it without.  The forced zone reads one of the two
// tables at a point (the y side's on the diagonal and at the corner itself), so v left the domain through a y side
// as far as the corner while u through an x side stopped one row short of it and turned to the wind along the y
// side.  Both tables now hold one value: with ``n`` the distance from the side the wind crosses and ``a`` the
// distance from the other, the crossed side's share is 1 at n = 0 and at a = donor, and 0 at n = donor.
// ``xu`` is u in the x side's table, ``yu`` u in the y side's; ``xv`` and ``yv`` are v.
static __device__ __forceinline__ void edge_corner_meet(
    real* crossed_v, real* crossed_t, size_t c, real* along_v, real* along_t, size_t o,
    int n, int a, int donor, int spec_zone, real dt)
{
    const real out = (real)(donor - n), in = (real)n*(real)(donor - a)/(real)donor;
    const real share = out/(out + in);
    const real vc = crossed_v[c], va = along_v[o];
    const real next = share*vc + (1.0f - share)*va;
    crossed_v[c] = next;
    along_v[o] = next;
    if (n < spec_zone) crossed_t[c] += (next - vc)/dt;
    if (a < spec_zone) along_t[o] += (next - va)/dt;
}

extern "C" __global__
void edge_outflow_corner(
    real* __restrict__ xu_v, real* __restrict__ xu_t, real* __restrict__ yu_v, real* __restrict__ yu_t,
    real* __restrict__ yv_v, real* __restrict__ yv_t, real* __restrict__ xv_v, real* __restrict__ xv_t,
    real dt, int east, int north, int donor, int spec_zone, int width, int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    const size_t half = (size_t)nz*width*width;
    if (tid >= 2*half) return;
    const bool is_v = tid >= half;
    const size_t q = is_v ? tid - half : tid;
    const int k = (int)(q/((size_t)width*width));
    const int p = (int)(q - (size_t)k*width*width);
    const int n = p/width, a = p - n*width;
    // Past the donor row neither table is read.
    if (n > donor || a > donor || (n == donor && a == donor)) return;
    const int ys = is_v ? n : a, xs = is_v ? a : n;         // distance from the y side, from the x side
    const int xl = is_v ? ny + 1 : ny, yl = is_v ? nx : nx + 1;
    const size_t xt = edge_index(0, k, north ? xl - 1 - ys : ys, xs, xl, width);
    const size_t yt = edge_index(2, k, east ? yl - 1 - xs : xs, ys, yl, width);
    if (is_v) edge_corner_meet(yv_v, yv_t, yt, xv_v, xv_t, xt, n, a, donor, spec_zone, dt);
    else      edge_corner_meet(xu_v, xu_t, xt, yu_v, yu_t, yt, n, a, donor, spec_zone, dt);
}

extern "C" __global__
void edge_outflow_scalar(
    const real* __restrict__ weight,
    const real* __restrict__ value, const real* __restrict__ tendency,
    const real* __restrict__ mu_v, const real* __restrict__ mu_t,
    const real* __restrict__ mu_new,
    real* __restrict__ out_v, real* __restrict__ out_t,
    const real* __restrict__ mub2d, const real* __restrict__ mup,
    const real* __restrict__ field,
    const real* __restrict__ c1h, const real* __restrict__ c2h,
    real dtbc, real dt,
    int side, int donor, int spec_zone, int corners, int along, int width,
    int nz, int ny, int nx)
{
    size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= (size_t)nz*along*width) return;
    const int k = (int)(tid/((size_t)along*width));
    const int p = (int)(tid - (size_t)k*along*width);
    const int s = p/width, d = p - s*width;
    const size_t t = edge_index(side, k, s, d, along, width);
    const size_t m = edge_index(side, 0, s, d, along, width);
    const real plain = value[t] + dtbc*tendency[t];
    const real w = edge_weight(weight, side, k, s, d, donor, corners, along, nz);
    const real mu_f = mu_v[m] + dtbc*mu_t[m];
    if (w <= 0.0f && mu_new[m] == mu_f) {
        out_v[t] = plain; out_t[t] = tendency[t];
        return;
    }
    int j, i, jc, ic;
    edge_cell(side, s, d, ny, nx, &j, &i);
    edge_cell(side, edge_clamp(s, along, donor, corners), donor, ny, nx, &jc, &ic);
    const size_t cell = (size_t)j*nx + i;
    const real mass = c1h[k]*(mub2d[cell] + mu_f) + c2h[k];
    const real massn = c1h[k]*(mub2d[cell] + mu_new[m]) + c2h[k];
    const real next = massn*((1.0f - w)*(plain/mass) + w*field[I3(k, jc, ic, ny, nx)]);
    out_v[t] = next;
    out_t[t] = d < spec_zone
        ? (next - (c1h[k]*(mub2d[cell] + mup[cell]) + c2h[k])*field[I3(k, j, i, ny, nx)])/dt : 0.0f;
}
