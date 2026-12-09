// The resident nest FORCE's parent ring coupling, the LES-nest inflow seeding's
// one-launch increment and (composed in gpuwm/core/lbc_nest_units.py) the one-pass
// held relaxation.  Composed after kernels/lbc_state.cu, whose helpers they use;
// that unit's own text is unchanged.

// couple_nest_field_window's expression tree over the outer ring_w rings of
// the window [j0, j0+nj) x [i0, i0+ni) only.  The FORCE coupler's
// bdy_interp1 reads the parent at the SINT donors of the child's boundary
// strips, all of which lie within ring_w cells of the window's edges (the
// coupler derives ring_w from the donor maps); the window's inside is never
// read, so it is not written.  frame_point gives each corner one writer.
extern "C" __global__
void couple_nest_field_ring(
    const real* __restrict__ target,
    const real* __restrict__ mub2d,
    const real* __restrict__ mup,
    const real* __restrict__ thb,
    const real* __restrict__ c1h,
    const real* __restrict__ c2h,
    const real* __restrict__ c1f,
    const real* __restrict__ c2f,
    const real* __restrict__ msft,
    const real* __restrict__ msfu,
    const real* __restrict__ msfv,
    real* __restrict__ out,
    int has_msf, int thb_3d, int kind,
    int nz, int ny, int nx, int mny, int mnx,
    int j0, int i0, int nj, int ni, int ring_w, int points)
{
    int tid = blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= nz*points) return;
    int k = tid/points;
    int dj, di, distance;
    if (!frame_point(tid - k*points, nj, ni, ring_w, &dj, &di, &distance)) return;
    int j = j0 + dj;
    int i = i0 + di;
    tid = I3(k, j, i, ny, nx);
    if (kind == LBC_MU) {
        out[tid] = target[tid];
        return;
    }
    real ch;
    if (kind == LBC_U) {
        ch = u_face_hybrid_current(
            c1h[k], c2h[k], mub2d, mup, j, i, mny, mnx);
        if (has_msf)
            ch = __fdiv_rn(ch, msfu[(size_t)j*nx + i]);
        out[tid] = __fmul_rn(ch, target[tid]);
        return;
    }
    if (kind == LBC_V) {
        ch = v_face_hybrid_current(
            c1h[k], c2h[k], mub2d, mup, j, i, mny, mnx);
        if (has_msf)
            ch = __fdiv_rn(ch, msfv[(size_t)j*nx + i]);
        out[tid] = __fmul_rn(ch, target[tid]);
        return;
    }
    if (kind == LBC_W) {
        ch = hybrid_point_current(
            c1f[k], c2f[k], mub2d, mup, j, i, mnx);
        if (has_msf)
            ch = __fdiv_rn(ch, msft[(size_t)j*nx + i]);
        out[tid] = __fmul_rn(ch, target[tid]);
        return;
    }
    if (kind == LBC_PHI) {
        ch = hybrid_point_current(
            c1f[k], c2f[k], mub2d, mup, j, i, mnx);
        out[tid] = __fmul_rn(ch, target[tid]);
        return;
    }
    ch = hybrid_point_current(
        c1h[k], c2h[k], mub2d, mup, j, i, mnx);
    real value = target[tid];
    if (kind == LBC_THETA) {
#if !GPUWM_WRF_EXACT_C_BIGSTEP
        size_t h = thb_3d ? I3(k, j, i, mny, mnx) : (size_t)k;
        value = __fsub_rn(__fadd_rn(thb[h], value), 300.0f);
#endif
    }
    out[tid] = __fmul_rn(ch, value);
}

// The LES-nest inflow seeding's relax-zone theta increment for one face
// (gpuwm/core/inflow_perturbation.py:add_coupled_theta) in one launch, with
// that function's rounded operations: the coupled theta VALUE table gains
// (c1h*(mub + mu) + c2h) * delta on the rows [spec_zone, relax_zone), every
// level.  face: 0 west, 1 east (theta (nz, ny, width), mu (ny, width),
// delta (nz, ny)); 2 south, 3 north (theta (nz, width, nx), mu (width, nx),
// delta (nz, nx)).  Width index 0 is at the domain edge.
extern "C" __global__
void inflow_add_coupled_theta(
    real* __restrict__ theta_value,
    const real* __restrict__ mu_value,
    const real* __restrict__ mub2d,
    const real* __restrict__ c1h,
    const real* __restrict__ c2h,
    const real* __restrict__ delta,
    int nz, int ny, int nx, int width, int spec_zone, int relax_zone,
    int face)
{
    const int rows = relax_zone - spec_zone;
    const int along = face < 2 ? ny : nx;
    const size_t total = (size_t)nz * along * rows;
    const size_t tid = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int r = (int)(tid % rows);
    const int a = (int)((tid / rows) % along);
    const int k = (int)(tid / ((size_t)rows * along));
    const int d = spec_zone + r;
    real column, mu;
    size_t t;
    if (face < 2) {
        const int i = face == 0 ? d : nx - 1 - d;
        column = mub2d[(size_t)a*nx + i];
        mu = mu_value[(size_t)a*width + d];
        t = ((size_t)k*ny + a)*width + d;
    } else {
        const int j = face == 2 ? d : ny - 1 - d;
        column = mub2d[(size_t)j*nx + a];
        mu = mu_value[(size_t)d*nx + a];
        t = ((size_t)k*width + d)*nx + a;
    }
    const real mass = __fadd_rn(column, mu);
    const real ch = __fadd_rn(__fmul_rn(c1h[k], mass), c2h[k]);
    theta_value[t] = __fadd_rn(theta_value[t],
                               __fmul_rn(ch, delta[(size_t)k*along + a]));
}
