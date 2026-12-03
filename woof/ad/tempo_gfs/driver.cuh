// SPDX-License-Identifier: Apache-2.0
// Record, GPU dead-node compaction, tangent and adjoint entries of one TEMPO call as
// tempo_profile "gfs_v17" makes it (gpuwm.ad.tempo_gfs).
// Input slots  (nin  = 12*nz): t p w dz qv qc qr qi qs qg ni nr by level.
// Output slots (nout = 9*nz + 6): t qv qc qr qi qs qg ni nr by level, then 6 surface diagnostics.
// Leaf node of input slot q (0..nin-1) is q + 1; tape operations start at node nin + 1.
#define AD_NIN_F 12
#define AD_NOUT_F 9
#define AD_NOUT_S 6
struct AdCol { AR<double> f[17][TEMPO_NZP]; };

extern "C" __global__ void __launch_bounds__(AD_BLOCK) tempo_gfs_ad_record(
    const double* blob, TempoCtx C, int nz, int ncol_total, const double* const* fields,
    const int* cols, int ntile, AdCol* states, adt::TempoWork* work, double* yout, int* oidx,
    const double* xpert) {
  if (!ad_begin(ntile)) return;
  const int t = ad_col();
  const int c = cols[t];
  AdCol& st = states[t];
  adt::TempoWork& W = work[t];
  for (int j = 0; j < AD_NIN_F; ++j) {
    const double* __restrict__ fj = fields[j];
    for (int k = 1; k <= nz; ++k) {
      double v = fj[(long long)(k - 1) * ncol_total + c];
      if (xpert) v = v + xpert[((long long)j * nz + k - 1) * ntile + t];
      st.f[j][k] = ad_mk(v, j * nz + k);
    }
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  adt::tempo_main_column(P, C, nz, W, st.f[4], st.f[5], st.f[7], st.f[6], st.f[8], st.f[9],
                         nullptr, st.f[10], st.f[11], nullptr, nullptr, nullptr, nullptr,
                         st.f[0], st.f[1], st.f[2], st.f[3]);
  const int oj[AD_NOUT_F] = {0, 4, 5, 6, 7, 8, 9, 10, 11};
  for (int m = 0; m < AD_NOUT_F; ++m) {
    const int jm = oj[m];
    for (int k = 1; k <= nz; ++k) {
      const long long o = ((long long)m * nz + k - 1) * ntile + t;
      const AR<double> v = st.f[jm][k];
      yout[o] = v.v;
      oidx[o] = v.i;
    }
  }
  const AR<double> s[AD_NOUT_S] = {W.rain_precip, W.ice_liquid_equiv_precip, W.snow_liquid_equiv_precip,
                                   W.graupel_liquid_equiv_precip, W.frz_rain_precip, W.frozen_fraction};
  for (int m = 0; m < AD_NOUT_S; ++m) {
    const long long o = ((long long)AD_NOUT_F * nz + m) * ntile + t;
    yout[o] = s[m].v;
    oidx[o] = s[m].i;
  }
  ad_end();
}

// GFS v17's TEMPO radii for radiation, on active values: the forward is tempo_runtime's kernel tempo_gfs_radii
// (its text is pinned in PINS.json, radii_kernel_sha256; a change refuses generate()), statement for statement:
// droplet number from the land mask, cloud / ice / snow check_and_update with dt = 1 (the ctx this entry is
// handed), TEMPO effective_radius, Thompson's bounds times 1e6, the top layer at the minimum.  Same input slots
// as tempo_gfs_ad_record (t p w dz qv qc qr qi qs qg ni nr; w dz qr qg nr unread); outputs 3 x nz: cloud, ice
// and snow radii in microns by level.
extern "C" __global__ void __launch_bounds__(AD_BLOCK) tempo_gfs_ad_radii_record(
    const double* blob, TempoCtx C, int nz, int ncol_total, const double* const* fields, const float* land,
    const int* cols, int ntile, AdCol* states, adt::TempoWork* work, double* yout, int* oidx,
    const double* xpert) {
  if (!ad_begin(ntile)) return;
  const int t = ad_col();
  const int c = cols[t];
  AdCol& st = states[t];
  adt::TempoWork& W = work[t];
  for (int j = 0; j < AD_NIN_F; ++j) {
    const double* __restrict__ fj = fields[j];
    for (int k = 1; k <= nz; ++k) {
      double v = fj[(long long)(k - 1) * ncol_total + c];
      if (xpert) v = v + xpert[((long long)j * nz + k - 1) * ntile + t];
      st.f[j][k] = ad_mk(v, j * nz + k);
    }
  }
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const double ncon = (land[c] == 1.0f) ? PS(nt_c_l) : PS(nt_c_o);
  AR<double>* qc = st.f[5]; AR<double>* qi = st.f[7]; AR<double>* qs = st.f[8]; AR<double>* ni = st.f[10];
  AR<double>* nc1d = st.f[16];
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = st.f[0][k];
    const AR<double> qv = st.f[4][k];
    W.rho[k] = PS(roverrv) * st.f[1][k] / (PS(rdry) * W.temp[k] * (qv + PS(roverrv)));
    nc1d[k] = ncon;
    W.qcten[k] = 0.0; W.ncten[k] = 0.0; W.qiten[k] = 0.0; W.niten[k] = 0.0; W.qsten[k] = 0.0;
  }
  adt::cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc, nc1d, nullptr, W.rc, W.nc, W.qcten,
                              W.ncten, W.ilamc, W.mvd_c);
  adt::ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi, ni, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  adt::snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs, W.rs, W.qsten);
  adt::effective_radius(P, C, nz, W.temp, W.l_qc, W.nc, W.ilamc, W.l_qi, W.ilami, W.l_qs, W.rs,
                        W.re_cloud, W.re_ice, W.re_snow);
  for (int k = 1; k <= nz; ++k) {
    AR<double> rc_ = adt::tmax(2.50e-6, adt::tmin(W.re_cloud[k], 50.0e-6)) * 1.e6;
    AR<double> ri_ = adt::tmax(2.50e-6, adt::tmin(W.re_ice[k], 125.0e-6)) * 1.e6;
    AR<double> rs_ = adt::tmax(5.00e-6, adt::tmin(W.re_snow[k], 999.0e-6)) * 1.e6;
    if (k == nz) { rc_ = 2.50e-6 * 1.e6; ri_ = 2.50e-6 * 1.e6; rs_ = 5.00e-6 * 1.e6; }
    const AR<double> r3[3] = {rc_, ri_, rs_};
    for (int m = 0; m < 3; ++m) {
      const long long o = ((long long)m * nz + k - 1) * ntile + t;
      yout[o] = r3[m].v;
      oidx[o] = r3[m].i;
    }
  }
  ad_end();
}

// Backward-reachability dead-node marking.
extern "C" __global__ void tempo_gfs_ad_prune_mark(
    int ntile, int nin, int nout,
    const unsigned* raw_tag, const unsigned* raw_b,
    const long long* raw_tag_off, const long long* raw_b_off,
    int slab_ops, int slab_b,
    const long long* raw_av_off, const int* raw_cnt, const int* oidx,
    unsigned char* live, int* new_cnt) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = raw_cnt[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  new_cnt[(long long)t * 6 + 1] = raw_cnt[(long long)t * 6 + 1];
  new_cnt[(long long)t * 6 + 2] = raw_cnt[(long long)t * 6 + 2];
  new_cnt[(long long)t * 6 + 3] = raw_cnt[(long long)t * 6 + 3];
  if (n_ops <= 0) {
    new_cnt[(long long)t * 6 + 0] = nin + 1;
    new_cnt[(long long)t * 6 + 4] = 0;
    new_cnt[(long long)t * 6 + 5] = 0;
    return;
  }
  unsigned char* __restrict__ lv = live + raw_av_off[t];
  for (int n = 0; n < N; ++n) lv[n] = 0;
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    if (idx > nin) lv[idx] = 1;
  }
  const unsigned* __restrict__ tag_c = raw_tag + (raw_tag_off ? raw_tag_off[t] : (long long)t * slab_ops);
  const unsigned* __restrict__ b_c = raw_b + (raw_b_off ? raw_b_off[t] : (long long)t * slab_b);
  int ib = raw_cnt[(long long)t * 6 + 4];
  int live_ops = 0, live_b = 0, live_p = 0;
  for (int k = n_ops - 1; k >= 0; --k) {
    const unsigned tg = tag_c[k];
    const unsigned op = tg >> 29;
    const bool has_b = (op == AD_OP_ADD || op == AD_OP_SUB || op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1 || op == AD_OP_BIN);
    const unsigned b = has_b ? b_c[--ib] : 0u;
    if (lv[nin + 1 + k]) {
      const unsigned a = tg & 0x1FFFFFFFu;
      if (a > (unsigned)nin) lv[a] = 1;
      if (has_b && b > (unsigned)nin) lv[b] = 1;
      ++live_ops;
      if (has_b) ++live_b;
      if (op == AD_OP_UNARY || op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1) live_p += 1;
      else if (op == AD_OP_BIN) live_p += 2;
    }
  }
  new_cnt[(long long)t * 6 + 0] = nin + 1 + live_ops;
  new_cnt[(long long)t * 6 + 4] = live_b;
  new_cnt[(long long)t * 6 + 5] = live_p;
}

// Forward compaction of live tape nodes into dense jagged buffers, remapping parent & output IDs.
extern "C" __global__ void tempo_gfs_ad_prune_compact(
    int ntile, int nin, int nout,
    const unsigned* raw_tag, const unsigned* raw_b, const double* raw_p,
    const long long* raw_tag_off, const long long* raw_b_off, const long long* raw_p_off,
    int slab_ops, int slab_b, int slab_p,
    const long long* raw_av_off, const int* raw_cnt,
    const unsigned char* live, int* remap,
    unsigned* c_tag, unsigned* c_b, double* c_p,
    const long long* c_tag_off, const long long* c_b_off, const long long* c_p_off,
    int* oidx) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = raw_cnt[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  if (n_ops <= 0) return;
  const unsigned char* __restrict__ lv = live + raw_av_off[t];
  int* __restrict__ rm = remap + raw_av_off[t];
  const unsigned* __restrict__ tag_in = raw_tag + (raw_tag_off ? raw_tag_off[t] : (long long)t * slab_ops);
  const unsigned* __restrict__ b_in = raw_b + (raw_b_off ? raw_b_off[t] : (long long)t * slab_b);
  const double* __restrict__ p_in = raw_p + (raw_p_off ? raw_p_off[t] : (long long)t * slab_p);
  unsigned* __restrict__ tag_out = c_tag + c_tag_off[t];
  unsigned* __restrict__ b_out = c_b + c_b_off[t];
  double* __restrict__ p_out = c_p + c_p_off[t];
  int ib_in = 0, ip_in = 0, ko = 0, ib_o = 0, ip_o = 0;
  for (int k = 0; k < n_ops; ++k) {
    const unsigned tg = tag_in[k];
    const unsigned op = tg >> 29;
    const bool has_b = (op == AD_OP_ADD || op == AD_OP_SUB || op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1 || op == AD_OP_BIN);
    const int np = (op == AD_OP_UNARY || op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1) ? 1 : (op == AD_OP_BIN ? 2 : 0);
    const unsigned b = has_b ? b_in[ib_in++] : 0u;
    if (lv[nin + 1 + k]) {
      const int new_id = nin + 1 + ko;
      rm[nin + 1 + k] = new_id;
      const unsigned a = tg & 0x1FFFFFFFu;
      const unsigned a_new = (a > (unsigned)nin) ? (unsigned)rm[a] : a;
      tag_out[ko++] = (op << 29) | a_new;
      if (has_b) {
        const unsigned b_new = (b > (unsigned)nin) ? (unsigned)rm[b] : b;
        b_out[ib_o++] = b_new;
      }
      if (np == 1) { p_out[ip_o++] = p_in[ip_in]; }
      else if (np == 2) { p_out[ip_o++] = p_in[ip_in]; p_out[ip_o++] = p_in[ip_in + 1]; }
    }
    ip_in += np;
  }
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    if (idx > nin) oidx[(long long)q * ntile + t] = rm[idx];
  }
}

extern "C" __global__ void tempo_gfs_ad_tl(
    int ntile, int nin, int nout, const double* xdot, double* tv, const int* oidx, double* ydot) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = g_ad.count[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  if (n_ops <= 0) {
    for (int q = 0; q < nout; ++q) {
      const int idx = oidx[(long long)q * ntile + t];
      ydot[(long long)q * ntile + t] = idx ? xdot[(long long)(idx - 1) * ntile + t] : 0.0;
    }
    return;
  }
  double* __restrict__ tv_c = tv + g_ad.av_off[t];
  tv_c[0] = 0.0;
  for (int q = 0; q < nin; ++q) tv_c[q + 1] = xdot[(long long)q * ntile + t];
  const unsigned* __restrict__ tag_c = g_ad.tag + g_ad.tag_off[t];
  const unsigned* __restrict__ b_c = g_ad.b_buf + g_ad.b_off[t];
  const double* __restrict__ p_c = g_ad.p_buf + g_ad.p_off[t];
  int ib = 0, ip = 0;
  for (int k = 0; k < n_ops; ++k) {
    const unsigned tg = tag_c[k];
    const unsigned op = tg >> 29;
    const unsigned a = tg & 0x1FFFFFFFu;
    double v;
    if (op == AD_OP_UNARY) { v = p_c[ip++] * tv_c[a]; }
    else if (op == AD_OP_BIN) { const unsigned b = b_c[ib++]; const double pa = p_c[ip], pb = p_c[ip + 1]; ip += 2; v = pa * tv_c[a] + pb * tv_c[b]; }
    else if (op == AD_OP_ADD) { v = tv_c[a] + tv_c[b_c[ib++]]; }
    else if (op == AD_OP_SUB) { v = tv_c[a] - tv_c[b_c[ib++]]; }
    else if (op == AD_OP_BIN_PA1) { v = tv_c[a] + p_c[ip++] * tv_c[b_c[ib++]]; }
    else if (op == AD_OP_BIN_PAM1) { v = p_c[ip++] * tv_c[b_c[ib++]] - tv_c[a]; }
    else { v = -tv_c[a]; }
    tv_c[nin + 1 + k] = v;
  }
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    ydot[(long long)q * ntile + t] = idx ? tv_c[idx] : 0.0;
  }
}

extern "C" __global__ void tempo_gfs_ad_adj(
    int ntile, int nin, int nout, const double* ybar, double* av, const int* oidx, double* xbar) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = g_ad.count[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  if (n_ops <= 0) {
    for (int q = 0; q < nin; ++q) xbar[(long long)q * ntile + t] = 0.0;
    for (int q = 0; q < nout; ++q) {
      const int idx = oidx[(long long)q * ntile + t];
      if (idx) xbar[(long long)(idx - 1) * ntile + t] += ybar[(long long)q * ntile + t];
    }
    return;
  }
  double* __restrict__ av_c = av + g_ad.av_off[t];
  for (int n = 0; n < N; ++n) av_c[n] = 0.0;
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    if (idx) av_c[idx] += ybar[(long long)q * ntile + t];
  }
  const unsigned* __restrict__ tag_c = g_ad.tag + g_ad.tag_off[t];
  const unsigned* __restrict__ b_c = g_ad.b_buf + g_ad.b_off[t];
  const double* __restrict__ p_c = g_ad.p_buf + g_ad.p_off[t];
  int ib = g_ad.count[(long long)t * 6 + 4];
  int ip = g_ad.count[(long long)t * 6 + 5];
  for (int k = n_ops - 1; k >= 0; --k) {
    const unsigned tg = tag_c[k];
    const unsigned op = tg >> 29;
    const double g = av_c[nin + 1 + k];
    if (g == 0.0) {
      if (op == AD_OP_UNARY) { ip -= 1; }
      else if (op == AD_OP_BIN) { ib -= 1; ip -= 2; }
      else if (op == AD_OP_ADD || op == AD_OP_SUB) { ib -= 1; }
      else if (op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1) { ib -= 1; ip -= 1; }
      continue;
    }
    const unsigned a = tg & 0x1FFFFFFFu;
    if (op == AD_OP_UNARY) { av_c[a] += p_c[--ip] * g; }
    else if (op == AD_OP_BIN) { const unsigned b = b_c[--ib]; const double pb = p_c[--ip], pa = p_c[--ip]; av_c[a] += pa * g; av_c[b] += pb * g; }
    else if (op == AD_OP_ADD) { av_c[a] += g; av_c[b_c[--ib]] += g; }
    else if (op == AD_OP_SUB) { av_c[a] += g; av_c[b_c[--ib]] -= g; }
    else if (op == AD_OP_BIN_PA1) { av_c[a] += g; av_c[b_c[--ib]] += p_c[--ip] * g; }
    else if (op == AD_OP_BIN_PAM1) { av_c[a] -= g; av_c[b_c[--ib]] += p_c[--ip] * g; }
    else { av_c[a] -= g; }
  }
  for (int q = 0; q < nin; ++q) xbar[(long long)q * ntile + t] = av_c[q + 1];
}

extern "C" __global__ void tempo_gfs_ad_sizes(unsigned long long* out) {
  out[0] = sizeof(adt::TempoWork); out[1] = sizeof(AdCol); out[2] = sizeof(AdTape); out[3] = TEMPO_NZ_MAX;
}

__device__ __forceinline__ void ad_two_sum(double a, double b, double& s, double& e) {
  s = __dadd_rn(a, b); const double bb = __dsub_rn(s, a);
  e = __dadd_rn(__dsub_rn(a, __dsub_rn(s, bb)), __dsub_rn(b, bb));
}
__device__ __forceinline__ void ad_dd_mul(double p, double h, double l, double& rh, double& rl) {
  const double m = __dmul_rn(p, h);
  const double e = __fma_rn(p, h, -m);
  ad_two_sum(m, __dadd_rn(e, __dmul_rn(p, l)), rh, rl);
}
__device__ __forceinline__ void ad_dd_add(double ah, double al, double bh, double bl, double& rh, double& rl) {
  double s, e; ad_two_sum(ah, bh, s, e);
  e = __dadd_rn(e, __dadd_rn(al, bl));
  ad_two_sum(s, e, rh, rl);
}
extern "C" __global__ void tempo_gfs_ad_tl_dd(
    int ntile, int nin, int nout, const double* xdot, double* th, double* tl, const int* oidx, double* ydot) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = g_ad.count[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  if (n_ops <= 0) {
    for (int q = 0; q < nout; ++q) {
      const int idx = oidx[(long long)q * ntile + t];
      ydot[(long long)q * ntile + t] = idx ? xdot[(long long)(idx - 1) * ntile + t] : 0.0;
    }
    return;
  }
  double* __restrict__ th_c = th + g_ad.av_off[t];
  double* __restrict__ tl_c = tl + g_ad.av_off[t];
  th_c[0] = 0.0; tl_c[0] = 0.0;
  for (int q = 0; q < nin; ++q) { th_c[q + 1] = xdot[(long long)q * ntile + t]; tl_c[q + 1] = 0.0; }
  const unsigned* __restrict__ tag_c = g_ad.tag + g_ad.tag_off[t];
  const unsigned* __restrict__ b_c = g_ad.b_buf + g_ad.b_off[t];
  const double* __restrict__ p_c = g_ad.p_buf + g_ad.p_off[t];
  int ib = 0, ip = 0;
  for (int k = 0; k < n_ops; ++k) {
    const unsigned tg = tag_c[k];
    const unsigned op = tg >> 29;
    const unsigned a = tg & 0x1FFFFFFFu;
    double h, l;
    if (op == AD_OP_UNARY) { ad_dd_mul(p_c[ip++], th_c[a], tl_c[a], h, l); }
    else if (op == AD_OP_BIN) { const unsigned b = b_c[ib++]; const double pa = p_c[ip], pb = p_c[ip + 1]; ip += 2; double h2, l2; ad_dd_mul(pa, th_c[a], tl_c[a], h, l); ad_dd_mul(pb, th_c[b], tl_c[b], h2, l2); ad_dd_add(h, l, h2, l2, h, l); }
    else if (op == AD_OP_ADD) { const unsigned b = b_c[ib++]; ad_dd_add(th_c[a], tl_c[a], th_c[b], tl_c[b], h, l); }
    else if (op == AD_OP_SUB) { const unsigned b = b_c[ib++]; ad_dd_add(th_c[a], tl_c[a], -th_c[b], -tl_c[b], h, l); }
    else if (op == AD_OP_BIN_PA1) { const unsigned b = b_c[ib++]; double h2, l2; ad_dd_mul(p_c[ip++], th_c[b], tl_c[b], h2, l2); ad_dd_add(th_c[a], tl_c[a], h2, l2, h, l); }
    else if (op == AD_OP_BIN_PAM1) { const unsigned b = b_c[ib++]; double h2, l2; ad_dd_mul(p_c[ip++], th_c[b], tl_c[b], h2, l2); ad_dd_add(-th_c[a], -tl_c[a], h2, l2, h, l); }
    else { h = -th_c[a]; l = -tl_c[a]; }
    th_c[nin + 1 + k] = h; tl_c[nin + 1 + k] = l;
  }
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    ydot[(long long)q * ntile + t] = idx ? __dadd_rn(th_c[idx], tl_c[idx]) : 0.0;
  }
}

extern "C" __global__ void tempo_gfs_ad_adj_dd(
    int ntile, int nin, int nout, const double* ybar, double* ah_, double* al_, const int* oidx, double* xbar) {
  const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntile) return;
  const int t = g_ad.order ? g_ad.order[tid] : (int)tid;
  const int N = g_ad.count[(long long)t * 6 + 0];
  const int n_ops = N - (nin + 1);
  if (n_ops <= 0) {
    for (int q = 0; q < nin; ++q) xbar[(long long)q * ntile + t] = 0.0;
    for (int q = 0; q < nout; ++q) {
      const int idx = oidx[(long long)q * ntile + t];
      if (idx) xbar[(long long)(idx - 1) * ntile + t] += ybar[(long long)q * ntile + t];
    }
    return;
  }
  double* __restrict__ ah_c = ah_ + g_ad.av_off[t];
  double* __restrict__ al_c = al_ + g_ad.av_off[t];
  for (int n = 0; n < N; ++n) { ah_c[n] = 0.0; al_c[n] = 0.0; }
  for (int q = 0; q < nout; ++q) {
    const int idx = oidx[(long long)q * ntile + t];
    if (idx) ad_dd_add(ah_c[idx], al_c[idx], ybar[(long long)q * ntile + t], 0.0, ah_c[idx], al_c[idx]);
  }
  const unsigned* __restrict__ tag_c = g_ad.tag + g_ad.tag_off[t];
  const unsigned* __restrict__ b_c = g_ad.b_buf + g_ad.b_off[t];
  const double* __restrict__ p_c = g_ad.p_buf + g_ad.p_off[t];
  int ib = g_ad.count[(long long)t * 6 + 4];
  int ip = g_ad.count[(long long)t * 6 + 5];
  for (int k = n_ops - 1; k >= 0; --k) {
    const unsigned tg = tag_c[k];
    const unsigned op = tg >> 29;
    const double gh = ah_c[nin + 1 + k], gl = al_c[nin + 1 + k];
    if (gh == 0.0 && gl == 0.0) {
      if (op == AD_OP_UNARY) { ip -= 1; }
      else if (op == AD_OP_BIN) { ib -= 1; ip -= 2; }
      else if (op == AD_OP_ADD || op == AD_OP_SUB) { ib -= 1; }
      else if (op == AD_OP_BIN_PA1 || op == AD_OP_BIN_PAM1) { ib -= 1; ip -= 1; }
      continue;
    }
    const unsigned a = tg & 0x1FFFFFFFu;
    double h, l;
    if (op == AD_OP_UNARY) { ad_dd_mul(p_c[--ip], gh, gl, h, l); ad_dd_add(ah_c[a], al_c[a], h, l, ah_c[a], al_c[a]); }
    else if (op == AD_OP_BIN) { const unsigned b = b_c[--ib]; const double pb = p_c[--ip], pa = p_c[--ip]; ad_dd_mul(pa, gh, gl, h, l); ad_dd_add(ah_c[a], al_c[a], h, l, ah_c[a], al_c[a]); ad_dd_mul(pb, gh, gl, h, l); ad_dd_add(ah_c[b], al_c[b], h, l, ah_c[b], al_c[b]); }
    else if (op == AD_OP_ADD) { const unsigned b = b_c[--ib]; ad_dd_add(ah_c[a], al_c[a], gh, gl, ah_c[a], al_c[a]); ad_dd_add(ah_c[b], al_c[b], gh, gl, ah_c[b], al_c[b]); }
    else if (op == AD_OP_SUB) { const unsigned b = b_c[--ib]; ad_dd_add(ah_c[a], al_c[a], gh, gl, ah_c[a], al_c[a]); ad_dd_add(ah_c[b], al_c[b], -gh, -gl, ah_c[b], al_c[b]); }
    else if (op == AD_OP_BIN_PA1) { const unsigned b = b_c[--ib]; ad_dd_add(ah_c[a], al_c[a], gh, gl, ah_c[a], al_c[a]); ad_dd_mul(p_c[--ip], gh, gl, h, l); ad_dd_add(ah_c[b], al_c[b], h, l, ah_c[b], al_c[b]); }
    else if (op == AD_OP_BIN_PAM1) { const unsigned b = b_c[--ib]; ad_dd_add(ah_c[a], al_c[a], -gh, -gl, ah_c[a], al_c[a]); ad_dd_mul(p_c[--ip], gh, gl, h, l); ad_dd_add(ah_c[b], al_c[b], h, l, ah_c[b], al_c[b]); }
    else { ad_dd_add(ah_c[a], al_c[a], -gh, -gl, ah_c[a], al_c[a]); }
  }
  for (int q = 0; q < nin; ++q) xbar[(long long)q * ntile + t] = __dadd_rn(ah_c[q + 1], al_c[q + 1]);
}
