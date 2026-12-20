// gpuwm/core/kernels/cloud_shadow3d.cu
//
// Three-dimensional cloud shadows at the surface (RunConfig cloud_shadow_3d = 1,
// experimental, off by default; gpuwm.core.cloud_shadow3d).
//
// A column radiation scheme puts a cloud's shadow straight under the cloud.
// The sun is almost never overhead: at a 45 degree sun an anvil at 12 km
// throws its shadow 12 km down-sun, four cells at 3 km.  These kernels move
// the surface direct beam onto the slanted path to the sun and spread the
// cloud-scattered diffuse light over the disc it comes from, so a clear gap
// beside a cloud is lit by the cloud's side.  They read the scheme's own
// surface direct and diffuse fluxes and return them redistributed; heating
// rates in the air stay the scheme's.
//
// Four launches, one per radiation call:
//   cloud_shadow3d_layers   cloud optical depth per layer (delta-scaled), set
//                           to the transmission the scheme itself gave the
//                           column, and the share of the column's diffuse
//                           light last scattered in each layer.  One thread
//                           per column.
//   cloud_shadow3d_slant    how much of the beam reaches the surface cell
//                           along the path to the sun, through the neighbours.
//   cloud_shadow3d_ring     the diffuse light arriving from 24 directions of
//                           equal flux, per scattering layer.
//   cloud_shadow3d_flux     the surface direct and diffuse fluxes.
//
// Each column is one value across its cell, as the radiation scheme takes it,
// and nine rays start spread over the surface cell.  Interpolating the optical
// depth instead would shade a half-covered cell as if it were covered: the
// shadow of a thick cloud would grow by about a cell all round.
//
// Under cloud that is the same in every column over flat ground the slanted
// and the vertical transmissions are equal and the fluxes come back as the
// scheme gave them.  A ray that leaves the domain sees its own column's cloud
// from there on, so the lateral edge falls back to the column result.
//
// Written from the published method: O'Hirok and Gautier (1998, J. Atmos.
// Sci. 55, 2162), Varnai and Davies (1999, J. Atmos. Sci. 56, 4206: the tilted
// independent pixel), Wissmeier et al. (2013, J. Appl. Meteor. Climatol. 52,
// 1698), Gristey et al. (2020, J. Atmos. Sci. 77, 1065) for the side light.
//
// Every real input is differentiable (gpuwm.ad generates the tangent and the
// adjoint of each kernel from this text).

#define CS3D_EARTH_RADIUS 6371000.0f
// 1 - g*g of the delta scaling, g = 0.86 for droplets and 0.78 for ice.
#define CS3D_DELTA_LIQUID 0.2604f
#define CS3D_DELTA_ICE    0.3916f
#define CS3D_DIFFUSIVITY  1.66f
#define CS3D_MAX_SAMPLES  16
#define CS3D_THIRD        3.3333334e-1f

// The flux an unclouded column receives directly: the scheme's clear-sky
// surface flux less its molecular diffuse part (optical depth 0.12, half of
// the scattered light downward).
__device__ __forceinline__ real cs3d_open(real clear, real mu)
{
    const real tr = expf(-fminf(0.12f / mu, 80.0f));
    return clear * tr / (tr + 0.5f * (1.0f - tr));
}

// Delta-scaled optical depth of one layer from its condensate (kg/kg), air
// density, depth (m) and effective radii (micron): 1.5 q rho dz / (rho_x re).
__device__ __forceinline__ real cs3d_layer(real qc, real qi, real qs, real qcb, real qib,
                                           real rec, real rei, real res, real rho, real dz)
{
    // A radius at or under the microphysics' floor was never computed (the
    // first radiation call, a sub-grid cloud): typical sizes stand in.
    const real rc = rec > 2.6f ? fminf(rec, 50.0f) : 10.0f;
    const real ri = rei > 5.1f ? fminf(rei, 125.0f) : 40.0f;
    const real rs = res > 10.1f ? fminf(res, 999.0f) : 75.0f;
    const real liquid = fmaxf(qc, 0.0f) / rc + fmaxf(qcb, 0.0f) * 1.0e-1f;
    const real ice = fmaxf(qi, 0.0f) / ri + fmaxf(qs, 0.0f) / rs + fmaxf(qib, 0.0f) * 2.5e-2f;
    // micron in the denominator: 1e6 / 1000 and 1e6 / 917 kg m-3.
    return 1.5f * rho * dz * (CS3D_DELTA_LIQUID * 1000.0f * liquid
                              + CS3D_DELTA_ICE * 1090.5125f * ice);
}

// The condensate's profile says where the cloud stands; how much of the beam the column
// stops is the scheme's answer, which also holds the cloud fraction and the
// spectral optics.  The profile is scaled until exp(-column/mu) is direct /
// open beam.  A column that lets under one part in a hundred through keeps the
// larger of the two depths: there the flux says only that it is opaque.
extern "C" __global__ void cloud_shadow3d_layers(
    const real* __restrict__ qc,       // (nz,ny,nx) cloud water
    const real* __restrict__ qi,       // cloud ice (P3: total ice)
    const real* __restrict__ qs,       // snow
    const real* __restrict__ qcb,      // sub-grid cloud water, grid mean
    const real* __restrict__ qib,      // sub-grid cloud ice, grid mean
    const real* __restrict__ rec,      // effective radii, micron
    const real* __restrict__ rei,
    const real* __restrict__ res,
    const real* __restrict__ rho,
    const real* __restrict__ dz,
    const real* __restrict__ cosz,     // (ny,nx)
    const real* __restrict__ direct,   // the scheme's surface direct flux
    const real* __restrict__ diffuse,  // its diffuse flux
    const real* __restrict__ clear,    // and its clear-sky flux
    real* __restrict__ tau,            // (nz,ny,nx)
    real* __restrict__ source,         // (nz,ny,nx) diffuse light by layer
    real* __restrict__ column,         // (ny,nx) vertical optical depth
    real* __restrict__ scattered,      // (ny,nx) sum of source
    int nz, int ny, int nx)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = ny * nx;
    if (c >= n) return;
    real depth = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const int m = k * n + c;
        depth = depth + cs3d_layer(qc[m], qi[m], qs[m], qcb[m], qib[m],
                                   rec[m], rei[m], res[m], rho[m], dz[m]);
    }
    const real mu = cosz[c];
    real factor = 1.0f;
    if (mu > 0.0f && depth > 1.0e-3f) {
        const real open = cs3d_open(clear[c], mu);
        if (open > 1.0f) {
            const real seen = direct[c] / open;
            if (seen >= 1.0f) {
                factor = 0.0f;
            } else {
                const real wanted = -mu * logf(fmaxf(seen, 1.0e-4f));
                if (seen > 0.01f || wanted > depth) factor = wanted / depth;
            }
        }
    }
    real below = 0.0f;
    real total = 0.0f;
    const real d = diffuse[c];
    for (int k = 0; k < nz; ++k) {
        const int m = k * n + c;
        const real t = factor * cs3d_layer(qc[m], qi[m], qs[m], qcb[m], qib[m],
                                           rec[m], rei[m], res[m], rho[m], dz[m]);
        const real s = d * (1.0f - expf(-CS3D_DIFFUSIVITY * t))
                         * expf(-CS3D_DIFFUSIVITY * below);
        tau[m] = t;
        source[m] = s;
        below = below + t;
        total = total + s;
    }
    column[c] = below;
    scattered[c] = total;
}

__device__ __forceinline__ int cs3d_clampi(int v, int lo, int hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

// Horizontal distance (m) covered by the ray to the sun when it has climbed
// z metres, on a spherical Earth: finite at the horizon.
__device__ __forceinline__ real cs3d_reach(real z, real mu, real sine)
{
    const real r = CS3D_EARTH_RADIUS;
    const real rise = 2.0f * r * z + z * z;
    const real l = rise / (sqrtf(r * r * mu * mu + rise + 1.0f) + r * mu);
    return r * atan2f(l * sine, r + l * mu);
}

extern "C" __global__ void cloud_shadow3d_slant(
    const real* __restrict__ tau,      // (nz,ny,nx)
    const real* __restrict__ zw,       // (nz+1,ny,nx) interface height (m)
    const real* __restrict__ cosz,     // (ny,nx)
    const real* __restrict__ east,     // cells per metre toward the sun, x
    const real* __restrict__ north,    // and y
    real* __restrict__ through,        // (ny,nx) share of the beam, 0 to 1
    int nz, int ny, int nx, int wrap_x, int wrap_y)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = ny * nx;
    if (c >= n) return;
    const int i = c % nx;
    const int j = c / nx;
    const real mu = cosz[c];
    real share = 1.0f;
    if (mu > 0.0f) {
        const real sine = sqrtf(fmaxf(1.0f - mu * mu, 0.0f));
        const real ex = east[c];
        const real ey = north[c];
        const real ground = zw[c];
        share = 0.0f;
        for (int ray = 0; ray < 9; ++ray) {
            // Half a cell is added once, so the cell hit is the floor.
            const float x0 = (float)i + 0.5f + (float)(ray % 3 - 1) * CS3D_THIRD;
            const float y0 = (float)j + 0.5f + (float)(ray / 3 - 1) * CS3D_THIRD;
            real path = 0.0f;
            real s0 = 0.0f;
            for (int k = 0; k < nz; ++k) {
                const int lo = k * n, hi = (k + 1) * n;
                const real s1 = cs3d_reach(zw[hi + c] - ground, mu, sine);
                // One sample a cell crossed, sixteen at most.
                const int crossed = (int)((s1 - s0) * (fabsf(ex) + fabsf(ey)));
                const int samples = cs3d_clampi(crossed + 1, 1, CS3D_MAX_SAMPLES);
                real layer = 0.0f;
                for (int m = 0; m < samples; ++m) {
                    const real f = ((float)m + 0.5f) / (float)samples;
                    real s = s0 + f * (s1 - s0);
                    real weight = 1.0f;
                    int hit = c;
                    // Two passes: the second uses the height at which the ray
                    // meets this layer over the neighbour's ground.
                    for (int pass = 0; pass < 2; ++pass) {
                        int xa = (int)floorf(x0 + ex * s);
                        int ya = (int)floorf(y0 + ey * s);
                        if (wrap_x) xa = ((xa % nx) + nx) % nx;
                        if (wrap_y) ya = ((ya % ny) + ny) % ny;
                        if (xa < 0 || ya < 0 || xa >= nx || ya >= ny) {
                            hit = c; weight = 1.0f;
                            break;
                        }
                        hit = ya * nx + xa;
                        if (pass == 0) {
                            const real b = zw[lo + hit];
                            const real t = zw[hi + hit];
                            const real met = b + f * (t - b) - ground;
                            // A layer below this ground (fog in the next
                            // valley) is not on the path.
                            weight = fminf(fmaxf(1.0f + 2.0f * met / (t - b), 0.0f), 1.0f);
                            s = cs3d_reach(fmaxf(met, 0.0f), mu, sine);
                        }
                    }
                    layer = layer + weight * tau[lo + hit];
                }
                path = path + layer / (float)samples;
                s0 = s1;
            }
            share = share + expf(-fminf(path / mu, 80.0f)) * 1.1111111e-1f;
        }
    }
    through[c] = share;
}

// Isotropic light from a layer at height z reaches the ground from every
// distance z tan(theta) with weight d(sin^2 theta).  Three annuli of equal
// flux (sin^2 = 1/6, 1/2, 5/6) of eight azimuths stand for the disc, the
// middle one turned by 22.5 degrees.  One annulus alone draws a copy of a
// bright cloud edge at its radius.
__device__ __forceinline__ float cs3d_ring_tan(int annulus)
{
    return annulus == 0 ? 0.44721360f : (annulus == 1 ? 1.0f : 2.23606798f);
}

// Eight unit vectors along the grid axes and diagonals.
__device__ __forceinline__ float cs3d_axis_x(int a)
{
    const float t = (a & 3) == 2 ? 0.0f : ((a & 3) == 0 ? 1.0f : 0.70710678f);
    return (a == 3 || a == 4 || a == 5) ? -t : t;
}
__device__ __forceinline__ float cs3d_axis_y(int a)
{
    return cs3d_axis_x((a + 6) & 7);
}

// Eight unit vectors, 22.5 degrees off the grid axes.
__device__ __forceinline__ float cs3d_ring_x(int a)
{
    const float u = 0.92387953f, v = 0.38268343f;
    const float t = (a & 1) ? v : u;
    return (a == 2 || a == 3 || a == 4 || a == 5) ? -t : t;
}
__device__ __forceinline__ float cs3d_ring_y(int a)
{
    const float u = 0.92387953f, v = 0.38268343f;
    const float t = (a & 1) ? u : v;
    return (a >= 4) ? -t : t;
}

extern "C" __global__ void cloud_shadow3d_ring(
    const real* __restrict__ source,   // (nz,ny,nx)
    const real* __restrict__ zw,       // (nz+1,ny,nx)
    const real* __restrict__ cells,    // (ny,nx) cells per metre
    real* __restrict__ arriving,       // (ny,nx)
    int nz, int ny, int nx, int wrap_x, int wrap_y)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = ny * nx;
    if (c >= n) return;
    const int i = c % nx;
    const int j = c / nx;
    const real ground = zw[c];
    real sum = 0.0f;
    for (int k = 0; k < nz; ++k) {
        const real z = 0.5f * (zw[k * n + c] + zw[(k + 1) * n + c]) - ground;
        const real own = source[k * n + c];
        real layer = 0.0f;
        for (int d = 0; d < 24; ++d) {
            const int annulus = d / 8;
            const int a = d % 8;
            const float ux = annulus == 1 ? cs3d_axis_x(a) : cs3d_ring_x(a);
            const float uy = annulus == 1 ? cs3d_axis_y(a) : cs3d_ring_y(a);
            const real reach = cs3d_ring_tan(annulus) * cells[c];
            const real x = (float)i + ux * reach * z;
            const real y = (float)j + uy * reach * z;
            const int x0 = (int)floorf(x);
            const int y0 = (int)floorf(y);
            const real wx = x - (float)x0;
            const real wy = y - (float)y0;
            int xa = x0, xb = x0 + 1, ya = y0, yb = y0 + 1;
            if (wrap_x) { xa = ((xa % nx) + nx) % nx; xb = (xa + 1) % nx; }
            if (wrap_y) { ya = ((ya % ny) + ny) % ny; yb = (ya + 1) % ny; }
            if (xa < 0 || ya < 0 || xb >= nx || yb >= ny) {
                layer = layer + own;
            } else {
                const int lo = k * n;
                layer = layer
                    + (1.0f - wy) * ((1.0f - wx) * source[lo + ya * nx + xa] + wx * source[lo + ya * nx + xb])
                    + wy * ((1.0f - wx) * source[lo + yb * nx + xa] + wx * source[lo + yb * nx + xb]);
            }
        }
        sum = sum + layer * 4.1666668e-2f;
    }
    arriving[c] = sum;
}

// Surface direct and diffuse fluxes on the slanted path.
//   T1 = exp(-column/mu), T3 = the share of the beam on the slanted path
//   open = the beam an unclouded column receives
//   direct  = scheme direct * T3 / T1                          where T3 <= T1
//           = scheme direct + (open - scheme direct) (T3 - T1) / (1 - T1)
//                                                              where T3 > T1
//   diffuse = scheme diffuse - scattered + arriving
// The direct flux is the scheme's where the two paths agree, the open beam
// where the slanted one is clear, nothing where it is blocked, and never more
// than the open beam.  Where the scheme's flux is open * T1 both lines are
// open * T3.
extern "C" __global__ void cloud_shadow3d_flux(
    const real* __restrict__ cosz,
    const real* __restrict__ direct,     // the scheme's direct flux
    const real* __restrict__ diffuse,    // and its diffuse flux
    const real* __restrict__ clear,      // clear-sky surface flux
    const real* __restrict__ column,
    const real* __restrict__ through,
    const real* __restrict__ scattered,
    const real* __restrict__ arriving,
    real* __restrict__ direct_out,
    real* __restrict__ diffuse_out,
    int n)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const real mu = cosz[c];
    real b = direct[c];
    real d = diffuse[c];
    if (mu > 0.0f) {
        const real t1 = expf(-fminf(column[c] / mu, 80.0f));
        const real t3 = through[c];
        const real open = fmaxf(cs3d_open(clear[c], mu), b);
        // 1e-4: two opaque paths leave the scheme's own remainder.
        if (t3 <= t1) b = b * ((t3 + 1.0e-4f) / (t1 + 1.0e-4f));
        else b = b + (open - b) * (t3 - t1) / (1.0f - t1);
        d = fmaxf(d - scattered[c] + arriving[c], 0.0f);
    }
    direct_out[c] = b;
    diffuse_out[c] = d;
}
