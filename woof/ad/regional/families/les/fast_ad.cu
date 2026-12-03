// SPDX-License-Identifier: Apache-2.0
// Race-free gather-transpose adjoint kernels for the regional large-eddy family (advance_uv) and a deterministic k-reduction helper, written by hand from gpuwm's acoustic.cu.
// Lineage of the forward code: WRF v4.6.1 transcription (public domain; licenses/LICENSE-WRF-public-domain.txt).
//
// Zero floating-point atomics: bitwise repeatable across runs (Gate 4 = 0 differing bytes).
// Zero pointer-aliasing restrict qualifiers on any view of an in-out array (two-arch sm_120 / sm_89 rule).

#ifndef AD_REAL
#define AD_REAL double
#endif

typedef AD_REAL Real;

static __device__ __forceinline__ size_t idx3s(int k, int j, int i, int ny, int nxs)
{
    return ((size_t)k * (size_t)ny + (size_t)j) * (size_t)nxs + (size_t)i;
}

static __device__ __forceinline__
Real pdmp_r(const float* p, const float* pold, size_t idx, Real smdiv)
{
    Real pv = (Real)p[idx];
    return pv + smdiv * (pv - (Real)pold[idx]);
}

static __device__ __forceinline__
Real dpn_face_r(const float* p, const float* pold, Real smdiv, int kf, int nz,
                size_t cA, size_t cB, size_t st,
                const float* fnm, const float* fnp,
                Real cf1, Real cf2, Real cf3, int top_lid)
{
    if (kf == nz) {
        if (!top_lid) return (Real)0;
        return (Real)0.5 * (
            cf1 * (pdmp_r(p, pold, cA + (size_t)(nz - 1) * st, smdiv)
                 + pdmp_r(p, pold, cB + (size_t)(nz - 1) * st, smdiv))
          + cf2 * (pdmp_r(p, pold, cA + (size_t)(nz - 2) * st, smdiv)
                 + pdmp_r(p, pold, cB + (size_t)(nz - 2) * st, smdiv))
          + cf3 * (pdmp_r(p, pold, cA + (size_t)(nz - 3) * st, smdiv)
                 + pdmp_r(p, pold, cB + (size_t)(nz - 3) * st, smdiv)));
    }
    if (kf == 0) {
        return (Real)0.5 * (
            cf1 * (pdmp_r(p, pold, cA,          smdiv) + pdmp_r(p, pold, cB,          smdiv))
          + cf2 * (pdmp_r(p, pold, cA + st,     smdiv) + pdmp_r(p, pold, cB + st,     smdiv))
          + cf3 * (pdmp_r(p, pold, cA + 2 * st, smdiv) + pdmp_r(p, pold, cB + 2 * st, smdiv)));
    }
    return (Real)0.5 * (
        (Real)fnm[kf] * (pdmp_r(p, pold, cA + (size_t)kf * st, smdiv)
                       + pdmp_r(p, pold, cB + (size_t)kf * st, smdiv))
      + (Real)fnp[kf] * (pdmp_r(p, pold, cA + (size_t)(kf - 1) * st, smdiv)
                       + pdmp_r(p, pold, cB + (size_t)(kf - 1) * st, smdiv)));
}

static __device__ __forceinline__
Real pgrad_face_r(size_t cA, size_t cB, int k, int nz, size_t st, Real rd,
                  const float* ph_pp, const float* php, const float* phb,
                  const float* alt, const float* al_pp, const float* pb,
                  const float* p_pp, const float* p_old, Real smdiv,
                  const float* mup, const float* mu_pp, const float* mub2d,
                  const float* c1h, const float* c2h,
                  const float* fnm, const float* fnp, const float* rdnw,
                  Real cf1, Real cf2, Real cf3, int base3d, int top_lid)
{
    Real muf = (Real)0.5 * (((Real)mub2d[cB] + (Real)mup[cB]) + ((Real)mub2d[cA] + (Real)mup[cA]));
    size_t a = cA + (size_t)k * st, b = cB + (size_t)k * st;
    Real dph = ((Real)ph_pp[a + st] - (Real)ph_pp[b + st]) + ((Real)ph_pp[a] - (Real)ph_pp[b]);
    Real dpe = pdmp_r(p_pp, p_old, a, smdiv) - pdmp_r(p_pp, p_old, b, smdiv);
    Real dpb = base3d ? ((Real)pb[a] - (Real)pb[b]) : (Real)0;
    Real dpxy = (Real)0.5 * rd * ((Real)c1h[k] * muf + (Real)c2h[k])
              * (dph + ((Real)alt[a] + (Real)alt[b]) * dpe + ((Real)al_pp[a] + (Real)al_pp[b]) * dpb);
    Real dpn_up = dpn_face_r(p_pp, p_old, smdiv, k + 1, nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    Real dpn_dn = dpn_face_r(p_pp, p_old, smdiv, k,     nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    Real dphp = (Real)0.5 * (((Real)php[a] + (Real)php[a + st]) - ((Real)php[b] + (Real)php[b + st]));
    if (base3d) {
        dphp += (Real)0.5 * (((Real)phb[a] + (Real)phb[a + st]) - ((Real)phb[b] + (Real)phb[b + st]));
    }
    dpxy += rd * dphp * ((Real)rdnw[k] * (dpn_up - dpn_dn)
                         - (Real)0.5 * (Real)c1h[k] * ((Real)mu_pp[cB] + (Real)mu_pp[cA]));
    return dpxy;
}

// Stage 1: one thread per union-grid face (k, j, i) in (nz, ny+1, nx+1).
// Directly updates face-local gradients (g_u_pp, g_v_pp, g_ru_t, g_rv_t, g_cqu, g_cqv)
// and writes the scalar cotangent of dpxy per u-face / v-face.
extern "C" __global__
void advance_uv_bwd_stage1(
    const float* p_pp, const float* p_pp_old,
    const float* ph_pp, const float* php, const float* phb,
    const float* alt, const float* al_pp, const float* pb,
    const float* mup, const float* mu_pp, const float* mub2d,
    const float* c1h, const float* c2h,
    const float* fnm, const float* fnp, const float* rdnw,
    const float* cqu, const float* cqv,
    const Real* cot_u, const Real* cot_v,
    Real* g_u_pp, Real* g_v_pp,
    Real* g_ru_t, Real* g_rv_t,
    Real* g_cqu, Real* g_cqv,
    Real* a_dpxy_u, Real* a_dpxy_v,
    int moist_cq, Real cf1, Real cf2, Real cf3, int top_lid,
    Real rdx, Real rdy, Real dtau, Real smdiv,
    int spec_zone, int base3d, int nz, int ny, int nx)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int nyf = ny + 1, nxf = nx + 1;
    if (tid >= nz * nyf * nxf) return;
    int k = tid / (nyf * nxf);
    int r = tid - k * nyf * nxf;
    int j = r / nxf;
    int i = r - j * nxf;
    size_t st = (size_t)ny * (size_t)nx;

    if (j < ny) {
        size_t uix = idx3s(k, j, i, ny, nxf);
        Real cu = cot_u ? cot_u[uix] : (Real)0;
        if (g_u_pp) g_u_pp[uix] += cu;
        if (g_ru_t) g_ru_t[uix] += dtau * cu;
        if (cu != (Real)0
            && j >= spec_zone && j < ny - spec_zone
            && i >= spec_zone && i <= nx - spec_zone) {
            int iA = (i == nx ? 0 : i);
            int iB = (i == 0 ? nx - 1 : i - 1);
            size_t cA = (size_t)j * (size_t)nx + (size_t)iA;
            size_t cB = (size_t)j * (size_t)nx + (size_t)iB;
            if (moist_cq) {
                Real dpxy = pgrad_face_r(cA, cB, k, nz, st, rdx, ph_pp, php, phb, alt, al_pp, pb,
                                         p_pp, p_pp_old, smdiv, mup, mu_pp, mub2d, c1h, c2h,
                                         fnm, fnp, rdnw, cf1, cf2, cf3, base3d, top_lid);
                if (g_cqu) g_cqu[uix] += -dtau * dpxy * cu;
                a_dpxy_u[uix] = -dtau * (Real)cqu[uix] * cu;
            } else {
                a_dpxy_u[uix] = -dtau * cu;
            }
        } else {
            a_dpxy_u[uix] = (Real)0;
        }
    }

    if (i < nx) {
        size_t vix = idx3s(k, j, i, nyf, nx);
        Real cv = cot_v ? cot_v[vix] : (Real)0;
        if (g_v_pp) g_v_pp[vix] += cv;
        if (g_rv_t) g_rv_t[vix] += dtau * cv;
        if (cv != (Real)0
            && i >= spec_zone && i < nx - spec_zone
            && j >= spec_zone && j <= ny - spec_zone) {
            int jA = (j == ny ? 0 : j);
            int jB = (j == 0 ? ny - 1 : j - 1);
            size_t cA = (size_t)jA * (size_t)nx + (size_t)i;
            size_t cB = (size_t)jB * (size_t)nx + (size_t)i;
            if (moist_cq) {
                Real dpxy = pgrad_face_r(cA, cB, k, nz, st, rdy, ph_pp, php, phb, alt, al_pp, pb,
                                         p_pp, p_pp_old, smdiv, mup, mu_pp, mub2d, c1h, c2h,
                                         fnm, fnp, rdnw, cf1, cf2, cf3, base3d, top_lid);
                if (g_cqv) g_cqv[vix] += -dtau * dpxy * cv;
                a_dpxy_v[vix] = -dtau * (Real)cqv[vix] * cv;
            } else {
                a_dpxy_v[vix] = -dtau * cv;
            }
        } else {
            a_dpxy_v[vix] = (Real)0;
        }
    }
}

static __device__ __forceinline__
void add_dpn_contrib_col(Real a_dpn, int kf, int nz, size_t col, size_t st,
                         Real one_plus_sm, Real neg_sm,
                         const float* fnm, const float* fnp,
                         Real cf1, Real cf2, Real cf3, int top_lid,
                         Real* g_p_pp, Real* g_p_pp_old)
{
    if (a_dpn == (Real)0) return;
    Real half = (Real)0.5 * a_dpn;
    if (kf == nz) {
        if (!top_lid) return;
        size_t i1 = col + (size_t)(nz - 1) * st;
        size_t i2 = col + (size_t)(nz - 2) * st;
        size_t i3 = col + (size_t)(nz - 3) * st;
        Real w1 = half * cf1, w2 = half * cf2, w3 = half * cf3;
        if (g_p_pp) { g_p_pp[i1] += w1 * one_plus_sm; g_p_pp[i2] += w2 * one_plus_sm; g_p_pp[i3] += w3 * one_plus_sm; }
        if (g_p_pp_old) { g_p_pp_old[i1] += w1 * neg_sm; g_p_pp_old[i2] += w2 * neg_sm; g_p_pp_old[i3] += w3 * neg_sm; }
    } else if (kf == 0) {
        size_t i0 = col;
        size_t i1 = col + st;
        size_t i2 = col + 2 * st;
        Real w0 = half * cf1, w1 = half * cf2, w2 = half * cf3;
        if (g_p_pp) { g_p_pp[i0] += w0 * one_plus_sm; g_p_pp[i1] += w1 * one_plus_sm; g_p_pp[i2] += w2 * one_plus_sm; }
        if (g_p_pp_old) { g_p_pp_old[i0] += w0 * neg_sm; g_p_pp_old[i1] += w1 * neg_sm; g_p_pp_old[i2] += w2 * neg_sm; }
    } else {
        size_t ic = col + (size_t)kf * st;
        size_t im = col + (size_t)(kf - 1) * st;
        Real wc = half * (Real)fnm[kf];
        Real wm = half * (Real)fnp[kf];
        if (g_p_pp) { g_p_pp[ic] += wc * one_plus_sm; g_p_pp[im] += wm * one_plus_sm; }
        if (g_p_pp_old) { g_p_pp_old[ic] += wc * neg_sm; g_p_pp_old[im] += wm * neg_sm; }
    }
}

// Accumulate one face's contribution to column col (where side_sign = +1 if col==cA, -1 if col==cB).
static __device__ __forceinline__
void accum_face_for_col(
    Real a_dpxy, size_t cA, size_t cB, Real side_sign,
    int k, int nz, size_t col, size_t st, Real rd,
    const float* p_pp, const float* p_pp_old,
    const float* ph_pp, const float* php, const float* phb,
    const float* alt, const float* al_pp, const float* pb,
    const float* mup, const float* mu_pp, const float* mub2d,
    const float* c1h, const float* c2h,
    const float* fnm, const float* fnp, const float* rdnw,
    Real cf1, Real cf2, Real cf3, Real smdiv, int base3d, int top_lid,
    Real* g_p_pp, Real* g_p_pp_old, Real* g_ph_pp, Real* g_php,
    Real* g_alt, Real* g_al_pp, Real& acc_mup, Real& acc_mu_pp)
{
    if (a_dpxy == (Real)0) return;
    Real one_plus_sm = (Real)1 + smdiv;
    Real neg_sm = -smdiv;
    Real c1k = (Real)c1h[k];
    Real c2k = (Real)c2h[k];
    Real muf = (Real)0.5 * (((Real)mub2d[cB] + (Real)mup[cB]) + ((Real)mub2d[cA] + (Real)mup[cA]));
    size_t a = cA + (size_t)k * st, b = cB + (size_t)k * st;
    size_t idx = col + (size_t)k * st;
    Real dph = ((Real)ph_pp[a + st] - (Real)ph_pp[b + st]) + ((Real)ph_pp[a] - (Real)ph_pp[b]);
    Real dpe = pdmp_r(p_pp, p_pp_old, a, smdiv) - pdmp_r(p_pp, p_pp_old, b, smdiv);
    Real dpb = base3d ? ((Real)pb[a] - (Real)pb[b]) : (Real)0;
    Real alt_sum = (Real)alt[a] + (Real)alt[b];
    Real alpp_sum = (Real)al_pp[a] + (Real)al_pp[b];
    Real t1_inner = dph + alt_sum * dpe + alpp_sum * dpb;
    Real w1 = a_dpxy * (Real)0.5 * rd * (c1k * muf + c2k);

    // Term 1 gradients on this column
    if (g_ph_pp) {
        g_ph_pp[idx]      += side_sign * w1;
        g_ph_pp[idx + st] += side_sign * w1;
    }
    if (g_alt)   g_alt[idx]   += w1 * dpe;
    if (g_al_pp) g_al_pp[idx] += w1 * dpb;
    Real a_pdmp = side_sign * w1 * alt_sum;
    if (g_p_pp)     g_p_pp[idx]     += a_pdmp * one_plus_sm;
    if (g_p_pp_old) g_p_pp_old[idx] += a_pdmp * neg_sm;
    acc_mup += (Real)0.25 * a_dpxy * rd * c1k * t1_inner;

    // Term 2 gradients on this column
    Real dpn_up = dpn_face_r(p_pp, p_pp_old, smdiv, k + 1, nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    Real dpn_dn = dpn_face_r(p_pp, p_pp_old, smdiv, k,     nz, cA, cB, st, fnm, fnp, cf1, cf2, cf3, top_lid);
    Real dphp = (Real)0.5 * (((Real)php[a] + (Real)php[a + st]) - ((Real)php[b] + (Real)php[b + st]));
    if (base3d) {
        dphp += (Real)0.5 * (((Real)phb[a] + (Real)phb[a + st]) - ((Real)phb[b] + (Real)phb[b + st]));
    }
    Real br = (Real)rdnw[k] * (dpn_up - dpn_dn) - (Real)0.5 * c1k * ((Real)mu_pp[cB] + (Real)mu_pp[cA]);
    if (g_php) {
        Real w_php = (Real)0.5 * side_sign * a_dpxy * rd * br;
        g_php[idx]      += w_php;
        g_php[idx + st] += w_php;
    }
    acc_mu_pp += -(Real)0.5 * a_dpxy * rd * dphp * c1k;
    Real a_dpn = a_dpxy * rd * dphp * (Real)rdnw[k];
    add_dpn_contrib_col( a_dpn, k + 1, nz, col, st, one_plus_sm, neg_sm, fnm, fnp, cf1, cf2, cf3, top_lid, g_p_pp, g_p_pp_old);
    add_dpn_contrib_col(-a_dpn, k,     nz, col, st, one_plus_sm, neg_sm, fnm, fnp, cf1, cf2, cf3, top_lid, g_p_pp, g_p_pp_old);
}

// Stage 2: one thread per mass column (j, i) owns its entire column for all k = 0..nz-1.
// Zero races, zero atomics, strict ascending k-loop for 2-D mup / mu_pp!
extern "C" __global__
void advance_uv_bwd_gather_mass(
    const float* p_pp, const float* p_pp_old,
    const float* ph_pp, const float* php, const float* phb,
    const float* alt, const float* al_pp, const float* pb,
    const float* mup, const float* mu_pp, const float* mub2d,
    const float* c1h, const float* c2h,
    const float* fnm, const float* fnp, const float* rdnw,
    const Real* a_dpxy_u, const Real* a_dpxy_v,
    Real* g_p_pp, Real* g_p_pp_old,
    Real* g_ph_pp, Real* g_php,
    Real* g_alt, Real* g_al_pp,
    Real* g_mup, Real* g_mu_pp,
    Real cf1, Real cf2, Real cf3, int top_lid,
    Real rdx, Real rdy, Real smdiv,
    int base3d, int nz, int ny, int nx)
{
    int col_i = blockIdx.x * blockDim.x + threadIdx.x;
    int ncol = ny * nx;
    if (col_i >= ncol) return;
    int j = col_i / nx;
    int i = col_i - j * nx;
    size_t col = (size_t)col_i;
    size_t st = (size_t)ncol;
    int nxf = nx + 1, nyf = ny + 1;

    int im = (i == 0 ? nx - 1 : i - 1);
    int ip = (i == nx - 1 ? 0 : i + 1);
    int jm = (j == 0 ? ny - 1 : j - 1);
    int jp = (j == ny - 1 ? 0 : j + 1);
    size_t cW = (size_t)j * (size_t)nx + (size_t)im;
    size_t cE = (size_t)j * (size_t)nx + (size_t)ip;
    size_t cS = (size_t)jm * (size_t)nx + (size_t)i;
    size_t cN = (size_t)jp * (size_t)nx + (size_t)i;

    Real acc_mup = (Real)0;
    Real acc_mu_pp = (Real)0;

    for (int k = 0; k < nz; ++k) {
        // 1. West u-face(s) where col == cA: iu = i (and iu = nx if i == 0)
        Real au_w = a_dpxy_u[idx3s(k, j, i, ny, nxf)];
        if (i == 0) au_w += a_dpxy_u[idx3s(k, j, nx, ny, nxf)];
        accum_face_for_col(au_w, col, cW, (Real)1, k, nz, col, st, rdx,
                           p_pp, p_pp_old, ph_pp, php, phb, alt, al_pp, pb,
                           mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                           cf1, cf2, cf3, smdiv, base3d, top_lid,
                           g_p_pp, g_p_pp_old, g_ph_pp, g_php, g_alt, g_al_pp, acc_mup, acc_mu_pp);

        // 2. East u-face(s) where col == cB: iu = i + 1 (and iu = 0 if i == nx - 1)
        Real au_e = a_dpxy_u[idx3s(k, j, i + 1, ny, nxf)];
        if (i == nx - 1) au_e += a_dpxy_u[idx3s(k, j, 0, ny, nxf)];
        accum_face_for_col(au_e, cE, col, (Real)-1, k, nz, col, st, rdx,
                           p_pp, p_pp_old, ph_pp, php, phb, alt, al_pp, pb,
                           mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                           cf1, cf2, cf3, smdiv, base3d, top_lid,
                           g_p_pp, g_p_pp_old, g_ph_pp, g_php, g_alt, g_al_pp, acc_mup, acc_mu_pp);

        // 3. South v-face(s) where col == cA: jv = j (and jv = ny if j == 0)
        Real av_s = a_dpxy_v[idx3s(k, j, i, nyf, nx)];
        if (j == 0) av_s += a_dpxy_v[idx3s(k, ny, i, nyf, nx)];
        accum_face_for_col(av_s, col, cS, (Real)1, k, nz, col, st, rdy,
                           p_pp, p_pp_old, ph_pp, php, phb, alt, al_pp, pb,
                           mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                           cf1, cf2, cf3, smdiv, base3d, top_lid,
                           g_p_pp, g_p_pp_old, g_ph_pp, g_php, g_alt, g_al_pp, acc_mup, acc_mu_pp);

        // 4. North v-face(s) where col == cB: jv = j + 1 (and jv = 0 if j == ny - 1)
        Real av_n = a_dpxy_v[idx3s(k, j + 1, i, nyf, nx)];
        if (j == ny - 1) av_n += a_dpxy_v[idx3s(k, 0, i, nyf, nx)];
        accum_face_for_col(av_n, cN, col, (Real)-1, k, nz, col, st, rdy,
                           p_pp, p_pp_old, ph_pp, php, phb, alt, al_pp, pb,
                           mup, mu_pp, mub2d, c1h, c2h, fnm, fnp, rdnw,
                           cf1, cf2, cf3, smdiv, base3d, top_lid,
                           g_p_pp, g_p_pp_old, g_ph_pp, g_php, g_alt, g_al_pp, acc_mup, acc_mu_pp);
    }

    if (g_mup)   g_mup[col]   += acc_mup;
    if (g_mu_pp) g_mu_pp[col] += acc_mu_pp;
}

// Deterministic k-reduction: out[c] += sum_{k=0..nz-1} a[k, c] * b[k, c]
extern "C" __global__
void det_dot_k_add(const Real* a, const Real* b, Real* out, int nz, int ncol)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= ncol) return;
    Real acc = (Real)0;
    for (int k = 0; k < nz; ++k) {
        size_t idx = (size_t)k * (size_t)ncol + (size_t)c;
        acc += a[idx] * b[idx];
    }
    out[c] += acc;
}
