// gpuwm/core/kernels/pbl3d.cu
//
// Horizontal terms of the MYNN turbulent kinetic energy budget (RunConfig
// pbl3d_opt = 1, experimental, off by default; gpuwm.core.pbl3d).
//
// MYNN is a column scheme: its turbulent kinetic energy (QKE = 2 TKE) is made
// by vertical shear and buoyancy only.  At 1 to 4 km the horizontal shear of a
// front, a gust front or a lake breeze is resolved, and the horizontal mixing
// takes kinetic energy out of it that goes nowhere.  This kernel gives that
// energy to QKE, carries QKE with the wind where the run does not already
// advect it, and damps the QKE MYNN's floors keep alive in a strongly stable
// layer at a rate set by how anisotropic the turbulence is there.
//
//   dQKE/dt = 2 K_h S_h^2 - u dQKE/dx - v dQKE/dy - (1 - y) f(Ri, z) QKE / tau
//
//   S_h^2 = 2 u_x^2 + 2 v_y^2 + (u_y + v_x)^2, gradients at constant height
//   K_h   = (c_h dx)^2 S_h g(dx / zi) h(z / zi), no more than the mixing the
//           dycore applies to the same wind
//   y     = the anisotropy coordinate, 0.15 (pancake) to 0.88 (isotropic)
//
// The horizontal mixing of momentum, heat and moisture itself stays the
// dycore's (km_opt = 4): one operator owns each flux, and the production here
// is the kinetic energy that operator removes.
//
// Written from the published equations: Kosovic et al. (2020) and Juliano et
// al. (2022, Mon. Wea. Rev. 150, 1585) for the horizontal production in a
// mesoscale boundary layer scheme, Smagorinsky (1963) for K_h, Honnert et al.
// (2011, J. Atmos. Sci. 68, 3112) for the gray-zone taper in dx / zi, Stiperski
// and Calaf (2023, Phys. Rev. Lett. 130, 124001) for the anisotropy coordinate.
//
// One thread per cell.  Every real input is differentiable (gpuwm.ad generates
// the tangent and the adjoint from this text).

#define PBL3D_GRAVITY 9.81f

extern "C" __global__ void pbl3d_qke(
    const real* __restrict__ u,      // (nz,ny,nx) wind at mass points (m/s)
    const real* __restrict__ v,
    const real* __restrict__ th,     // potential temperature (K)
    const real* __restrict__ qv,     // vapour (kg/kg)
    const real* __restrict__ zw,     // (nz+1,ny,nx) interface height (m)
    const real* __restrict__ pblh,   // (ny,nx) boundary layer depth (m)
    const real* __restrict__ msf,    // (ny,nx) map factor
    const real* __restrict__ qke,    // (nz,ny,nx) QKE (m2/s2)
    real* __restrict__ out,          // (nz,ny,nx) QKE after the terms
    real dx, real dt, real c_h, real k_max, real strength,
    int nz, int ny, int nx, int advect, int wrap_x, int wrap_y, int level0)
{
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = ny * nx;
    const int k = level0 + (int)blockIdx.y;
    if (c >= n || k >= nz) return;
    const int i = c % nx;
    const int j = c / nx;
    const int m = k * n + c;
    const real q = qke[m];
    const int edge = (!wrap_x && (i == 0 || i == nx - 1))
                  || (!wrap_y && (j == 0 || j == ny - 1));
    if (edge) { out[m] = q; return; }

    const int xp = j * nx + (i + 1) % nx;
    const int xm = j * nx + (i + nx - 1) % nx;
    const int yp = ((j + 1) % ny) * nx + i;
    const int ym = ((j + ny - 1) % ny) * nx + i;
    const int lev = k * n;
    const int kp = k < nz - 1 ? k + 1 : k;
    const int km = k > 0 ? k - 1 : k;

    const real rdx = msf[c] / dx;
    const real zc = 0.5f * (zw[lev + c] + zw[lev + n + c]);
    const real dzv = 0.5f * (zw[kp * n + c] + zw[kp * n + n + c])
                   - 0.5f * (zw[km * n + c] + zw[km * n + n + c]);
    const real rdz = 1.0f / dzv;
    const real uz = (u[kp * n + c] - u[km * n + c]) * rdz;
    const real vz = (v[kp * n + c] - v[km * n + c]) * rdz;
    // Slope of the model surface, so the gradients are at constant height.
    const real zx = 0.25f * rdx * (zw[lev + xp] + zw[lev + n + xp] - zw[lev + xm] - zw[lev + n + xm]);
    const real zy = 0.25f * rdx * (zw[lev + yp] + zw[lev + n + yp] - zw[lev + ym] - zw[lev + n + ym]);
    const real ux = 0.5f * rdx * (u[lev + xp] - u[lev + xm]) - zx * uz;
    const real vx = 0.5f * rdx * (v[lev + xp] - v[lev + xm]) - zx * vz;
    const real uy = 0.5f * rdx * (u[lev + yp] - u[lev + ym]) - zy * uz;
    const real vy = 0.5f * rdx * (v[lev + yp] - v[lev + ym]) - zy * vz;
    const real cross = uy + vx;
    const real sh2 = 2.0f * ux * ux + 2.0f * vy * vy + cross * cross;
    const real sh = sqrtf(sh2 + 1.0e-12f);

    const real agl = fmaxf(zc - zw[c], 0.0f);
    const real zi = fmaxf(pblh[c], 150.0f);
    const real ratio = dx / zi;
    const real gray = 1.0f / (1.0f + 0.15f * ratio * ratio);
    const real aloft = expf(-fmaxf(agl - 1.5f * zi, 0.0f) * 6.6666666e-4f);
    const real length = c_h * dx;
    const real kh = fminf(length * length * sh * gray * aloft, k_max);
    const real made = 2.0f * kh * sh2;

    real carried = 0.0f;
    if (advect) {
        const real uc = u[m];
        const real vc = v[m];
        const real qx = uc >= 0.0f ? q - qke[lev + xm] : qke[lev + xp] - q;
        const real qy = vc >= 0.0f ? q - qke[lev + ym] : qke[lev + yp] - q;
        // First-order upwind, no more than a quarter of the cell a call.
        const real limit = 0.25f * fmaxf(q, 0.05f) / dt;
        carried = fminf(fmaxf(-rdx * (uc * qx + vc * qy), -limit), limit);
    }

    const real tvp = th[kp * n + c] * (1.0f + 0.608f * qv[kp * n + c]);
    const real tvm = th[km * n + c] * (1.0f + 0.608f * qv[km * n + c]);
    const real tvc = th[m] * (1.0f + 0.608f * qv[m]);
    const real sv2 = uz * uz + vz * vz;
    const real ri = PBL3D_GRAVITY / tvc * (tvp - tvm) * rdz / (sv2 + 1.0e-5f);
    const real flat = sh / (sqrtf(sv2 + 1.0e-6f) + sh + 1.0e-5f);
    const real y = fminf(fmaxf(0.18f + 0.55f * flat
                               + 0.25f / (1.0f + 4.0f * fmaxf(ri, 0.0f)), 0.15f), 0.88f);
    const real stable = fminf(fmaxf((ri - 0.15f) * 1.1764705e+0f, 0.0f), 1.0f) * expf(-agl * 1.6666667e-3f);
    // 1/tau = 0.035 in 15 s at full stability.
    const real damp = fminf(strength * stable * (1.0f - y) * 2.3333333e-3f * dt, 1.0f);
    const real next = q + dt * (made + carried) - damp * fmaxf(q - 0.002f, 0.0f);
    // MYNN's own bounds on QKE.
    out[m] = fminf(fmaxf(next, 1.0e-4f), fmaxf(q, 150.0f));
}
