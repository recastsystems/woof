// SPDX-License-Identifier: Apache-2.0
// NAM inventory diagnostics (cloud-top temperature, surface-parcel LCL pressure),
// a kernel image beside rrfs_upp.ptx, whose 35 output planes it leaves as they are.
// Reuses rrfs_upp.cu's height interpolation and the Group C LCL helper (Bolton 1980).
#include "rrfs_upp.cu"

extern "C" __global__ void nam_inventory_v1(
    int nz, int n,
    const float* __restrict__ v3, const float* __restrict__ vi,
    const float* __restrict__ s2, float* __restrict__ out)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    Ext e;
    e.v3 = v3; e.vi = vi; e.n = n; e.vol = (long long)nz * n;
    e.ivol = (long long)(nz + 1) * n; e.nz = nz; e.c = c;

    // Same cloud-top height as the existing cloud-top pressure and height.
    // Preserve missing cloud tops and do not extrapolate beyond the column.
    double z = s2[(long long)S_CTOP * n + c];
    out[c] = (float)(isfinite(z) && nz > 0 ? at_height(e, V_TK, z) : NANV);

    // Surface parcel: the existing post's shelter pressure, T2 and Q2 mixing
    // ratio. lcl_tp implements MWR 108 (1980), eq. 21 and the dry adiabat,
    // with the same constants and maths as the existing parcel diagnostics.
    double p = s2[(long long)S_P2 * n + c];
    double t = s2[(long long)S_T2 * n + c];
    double r = s2[(long long)S_Q2 * n + c];
    // NAM carries QSHLTR as specific humidity and its actual shelter pressure.
    // Convert only for this new record: legacy planes keep their original inputs.
    double qn = s2[21LL * n + c];
    double pn = s2[22LL * n + c];
    if (!isnan(qn)) r = qn >= 0.0 && qn < 1.0 ? qn / (1.0 - qn) : NANV;
    if (!isnan(pn)) p = pn;
    double tl = NANV, pl = NANV;
    if (isfinite(p) && isfinite(t) && isfinite(r) && p > 0.0 && t > 55.0 && r >= 0.0)
        lcl_tp(p, t, r, &tl, &pl);
    out[(long long)n + c] = (float)pl;
}
