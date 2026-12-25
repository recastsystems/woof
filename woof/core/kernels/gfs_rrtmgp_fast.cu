// Opt-in pure-FP32 high-throughput GFS v17 RRTMGP forward kernels (GPUWM_RRTMGP_FAST_FLOAT=1).
// Loaded ONLY when precision == "single" AND GPUWM_RRTMGP_FAST_FLOAT=1.
// Leaves pinned gfs_rrtmgp.cu untouched and default/strict modes 100% byte-identical.
//
// Key design choices for binary32-dominant GPUs (compute capability 12.0 class):
//   1. 0 FP64 (.f64) ops across all hot kernels (seeds, masks, LW, SW, post).
//   2. Singularity-free AND cancellation-free pure-FP32 SW two-stream solver:
//      factors (1 - k*mu) out of BOTH Rdir and Tdir analytically via phi1(x)=expm1(x)/x
//      and replaces (1 - e2) with -expm1(-2*ts*k). Zero 0/0 at k*mu=1, zero cancellation at k->0.
//   3. Coalesced g-point-fastest tables: float2 kmaj_pfrac_T[p][e][t][g], kmajor_T[p][e][t][g],
//      krayl_T[2][e][t][g], kminor_T[a][e][t][c], and 1-word packed minor metadata (minor_packed[a][jm]).
//   4. 32-bit int table indexing (halves integer register/instruction pressure vs size_t).
//   5. Block-cooperative shared-memory prepass: layer_prepass, flavor Interp (TILE_K=16),
//      Planck band sources, and cloud/precip band optics computed ONCE per column.
//   6. Single-copy SW two-stream loop & shared LW clear-sky sweep (cuts register pressure).
//   7. In-block warp-shuffle flux reduction directly to broadband & surface-band outputs.
//   8. Warp-cooperative MT19937 McICA mask generation in shared memory (0 B lmem, __ballot_sync).
//   9. Literal-division gate clean (A146): every compile-time non-power-of-2 float division uses
//      gfs_divc (__fdiv_rn) or an exact/precomputed reciprocal.

#ifndef MAXLAY
#define MAXLAY 64
#endif
#ifndef NGPT_LW
#define NGPT_LW 128
#endif
#ifndef NGPT_SW
#define NGPT_SW 112
#endif

#define TILE_K 16
#define MAX_FLAV 12
#define MT_N 624
#define MT_M 397
#define R_EPS 1.1920928955078125e-07f
#define OP_EPS (3.0f * 1.17549435e-38f)
#define R_PI 3.14159265358979323846f

__device__ __forceinline__ float gfs_divc(float x, float c) { return __fdiv_rn(x, c); }
__device__ __forceinline__ float rmax(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ float rmin(float a, float b) { return a < b ? a : b; }

// Fast pure-FP32 expm1f: exact to 24 bits for |x| < 0.05 via degree-5 Horner, expf(x)-1 elsewhere.
__device__ __forceinline__ float fast_expm1f(float x) {
  if (fabsf(x) < 0.05f) {
    return x * (1.0f + x * (0.5f + x * (0.1666666716f + x * (0.0416666679f + x * 0.00833333377f))));
  }
  return expf(x) - 1.0f;
}

// Singularity-free phi1(x) = expm1(x) / x (== 1 at x == 0): exact to 24 bits for |x| < 0.05.
__device__ __forceinline__ float fast_phi1f(float x) {
  if (fabsf(x) < 0.05f) {
    return 1.0f + x * (0.5f + x * (0.1666666716f + x * (0.0416666679f + x * 0.00833333377f)));
  }
  return (expf(x) - 1.0f) / x;
}

__device__ __forceinline__ float warp_sum(float v) {
  v += __shfl_down_sync(0xffffffffu, v, 16);
  v += __shfl_down_sync(0xffffffffu, v, 8);
  v += __shfl_down_sync(0xffffffffu, v, 4);
  v += __shfl_down_sync(0xffffffffu, v, 2);
  v += __shfl_down_sync(0xffffffffu, v, 1);
  return v;
}

// ------------------------------------------------------------------------------------------
// Fast table structs (coalesced g-point-fastest layouts + 1-word packed minor metadata).
// Packed minor word layout (uint32_t per (a, jm)):
//   bits  0..11 (12 bits): kidx0 = minor_kstart[a][im] + (g1 - s) - 1   (0..4095)
//   bits 12..15 ( 4 bits): iflv0 = gpoint_flavor[(s-1)*2 + a] - 1       (0..15)
//   bits 16..19 ( 4 bits): midx  = minor_idx[a][im]                     (0..15)
//   bits 20..23 ( 4 bits): mscal = max(0, minor_scal[a][im])            (0..15)
//   bit  24     ( 1 bit ): mdens = minor_dens[a][im] != 0
//   bit  25     ( 1 bit ): mcompl = minor_compl[a][im] != 0
// ------------------------------------------------------------------------------------------
struct GasTabFast {
  int ngpt, nbnd, ntemp, neta, npres, nflav, ngas, idx_h2o;
  int nplanck;
  const int* band_lims;          // [nbnd][2], 1-based
  const int* gpt_band;           // [ngpt], 0-based
  const int* gpoint_flavor;      // [ngpt][2], 1-based
  const int* flavor;             // [nflav][2], 0..ngas
  const float2* kmaj_pfrac_T;    // LW: [npres+1][neta][ntemp][ngpt] (.x=kmajor, .y=pfrac)
  const float* kmajor_T;         // SW: [npres+1][neta][ntemp][ngpt]
  const float* vmr_ref;          // [ntemp][ngas+1][2]
  const float* press_ref_log;    // [npres]
  const float* temp_ref;         // [ntemp]
  float inv_press_ref_log_delta, temp_ref_min, temp_ref_delta, inv_temp_ref_delta, press_ref_trop;
  const float* kminor_T[2];      // [neta][ntemp][ncontrib]
  int ncontrib[2];
  const int* minor_gstart[2];    // [ngpt+1]
  const unsigned int* minor_packed[2]; // [total_entries]
  const float* totplnk;          // [nbnd][nplanck]
  float inv_totplnk_delta;
  const float* opt_angle_fit;    // [nbnd][2]
  const float* krayl_T;          // SW: [2][neta][ntemp][ngpt]
  const float* toa;              // [ngpt]
  const float* band_wn;          // [nbnd][2]
  const float* vmr_ratio;        // [ntemp][nflav][2] precomputed vmr_ref[ig1]/vmr_ref[ig2]
};

struct CldTabFast {
  int nbnd, nliq, nice;
  float liq_off, inv_liq_step, ice_off, inv_ice_step;
  const float* extliq; const float* ssaliq; const float* asyliq;
  const float* extice; const float* ssaice; const float* asyice;
};

struct ColIn {
  int nc, nlay;
  const float* prsl; const float* tgrs; const float* prsi;
  const float* q; const float* o3; const float* qc; const float* qi; const float* qr; const float* qs;
  const float* effc; const float* effi; const float* effs; const float* cnvw;
  const float* tsfc; const float* semis; const float* lat; const float* lon;
  const float* alb_nir_dir; const float* alb_nir_dif; const float* alb_vis_dir; const float* alb_vis_dif;
};

struct ColWork {
  float* p_lay; float* t_lay; float* p_lev; float* t_lev;
  float* vmr_h2o; float* vmr_o3; float* vmr_co2; float* col_dry;
  float* cf; float* lwp; float* iwp; float* rwp; float* swp;
  float* reliq; float* reice; float* resnow; float* alpha;
  float* qs_lay; float* relhum; float* dzc;
  float* coszen; float* coszdg; float* tsfg; float* tsfa; float* cldfra2d; float* de_lgth;
  int* cloudy_lw;
};

struct PrepCfg {
  float lw_tmin, lw_tmax, lw_pmin, lw_pmax;
  float radliq_lwr, radliq_upr, radice_lwr, radice_upr;
  float con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, con_ttp, con_pi;
  float alpha0;
  int smear;
  const float* tbpvs; int nxpvs; float c1xpvs, c2xpvs;
  const float* co2map; float co2_glb_cyc; float prsco2; float resco2_tmp; float hfpi;
  float ch4, n2o, o2;
  float sdec, cdec, slag, solhr, anginc, pid12; int nstp;
};

struct GasVmr { float ch4, n2o, o2; };
struct SwPrecip {
  float a0r, a0s, a1s;
  const float* b0r; const float* b0s; const float* b1s; const float* c0r; const float* c0s;
};

// ------------------------------------------------------------------------------------------
// 1. Pure-FP32 gfs_rad_prep (same ABI as gfs_rrtmgp.cu)
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ float fpvs_d(const PrepCfg& C, float t) {
  float xj = C.c1xpvs + C.c2xpvs * t;
  xj = xj < 1.0f ? 1.0f : xj;
  xj = xj > (float)C.nxpvs ? (float)C.nxpvs : xj;
  const float lim = (float)(C.nxpvs - 1);
  const int jx = (int)(xj < lim ? xj : lim);
  return C.tbpvs[jx - 1] + (xj - (float)jx) * (C.tbpvs[jx] - C.tbpvs[jx - 1]);
}

extern "C" __global__ void gfs_rad_prep(const ColIn* inp, const ColWork* wp, const PrepCfg* Cp) {
  const ColIn in = *inp; const ColWork w = *wp; const PrepCfg C = *Cp;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int nc = in.nc, L = in.nlay;
  if (i >= nc) return;
#define A(a, k) a[(size_t)(k) * nc + i]
  const float eps_clamp = 1.0e-5f;
  for (int k = 0; k < L; ++k) {
    float t = A(in.tgrs, k), p = A(in.prsl, k);
    if (t <= C.lw_tmin) t = C.lw_tmin + eps_clamp;
    if (p <= C.lw_pmin) p = C.lw_pmin + eps_clamp;
    if (t >= C.lw_tmax) t = C.lw_tmax - eps_clamp;
    if (p >= C.lw_pmax) p = C.lw_pmax - eps_clamp;
    A(w.t_lay, k) = t; A(w.p_lay, k) = p;
  }
  for (int k = 0; k <= L; ++k) A(w.p_lev, k) = A(in.prsi, k);
  {
    A(w.t_lev, 0) = in.tsfc[i];
    float da_prev = logf(A(w.p_lay, 0));
    for (int k = 1; k <= L - 1; ++k) {
      const float da_k = da_prev;
      const float da_k1 = logf(A(w.p_lay, k));
      da_prev = da_k1;
      const float db_k1 = (k == L - 1) ? logf(rmax(C.lw_pmin, A(w.p_lev, k))) : logf(A(w.p_lev, k));
      const float tl = A(w.t_lay, k - 1), tu = A(w.t_lay, k);
      const float denom = da_k1 - da_k;
      if (denom != 0.0f) {
        A(w.t_lev, k) = tl + (tu - tl) * (db_k1 - da_k) / denom;
      } else {
        const float ua_k = logf(rmax(1e-6f, A(in.prsl, k - 1)));
        const float ua_k1 = logf(rmax(1e-6f, A(in.prsl, k)));
        const float ub_k1 = logf(rmax(1e-6f, A(in.prsi, k)));
        const float udenom = ua_k1 - ua_k;
        A(w.t_lev, k) = (udenom != 0.0f) ? (tl + (tu - tl) * (ub_k1 - ua_k) / udenom) : (0.5f * (tl + tu));
      }
    }
    A(w.t_lev, L) = A(w.t_lay, L - 1);
    for (int k = 0; k <= L; ++k) {
      float t = A(w.t_lev, k);
      if (t <= C.lw_tmin) t = C.lw_tmin + eps_clamp;
      if (t >= C.lw_tmax) t = C.lw_tmax - eps_clamp;
      A(w.t_lev, k) = t;
    }
  }
  const float amdw = 1.60775783f;
  const float amdo3 = 0.60344763f;
  const float col_dry_fac = 6.1408745e18f;
  for (int k = 0; k < L; ++k) {
    const float t = A(w.t_lay, k), p = A(w.p_lay, k);
    float q = A(in.q, k); if (q < 1.e-6f) q = 1.e-6f;
    const float es = rmin(p, fpvs_d(C, t));
    const float qs = rmax(C.con_epsqs, C.con_eps * es / (p + C.con_epsm1 * es));
    A(w.qs_lay, k) = qs;
    A(w.relhum, k) = rmax(0.0f, rmin(1.0f, rmax(C.con_epsqs, q) / qs));
    const float vh = (q != 1.0f) ? (q / (1.0f - q)) * amdw : 0.0f;
    A(w.vmr_h2o, k) = vh;
    const float o3 = rmax(C.con_epsqs, A(in.o3, k));
    A(w.vmr_o3, k) = (o3 > 0.0f) ? o3 * amdo3 : 0.0f;
    const float dp = fabsf(A(w.p_lev, k) - A(w.p_lev, k + 1));
    const float fact = 1.0f / (1.0f + vh);
    const float m_air = (0.028964f + 0.018016f * vh) * fact;
    A(w.col_dry, k) = dp * col_dry_fac * fact / m_air;
  }
  {
    const float tmp = C.resco2_tmp;
    float xlon1 = in.lon[i];
    if (xlon1 < 0.0f) xlon1 = xlon1 + C.con_pi;
    const float xlat1 = C.hfpi - in.lat[i];
    int ilon = (int)(xlon1 * tmp + 1.0f); if (ilon > 24) ilon = 24; if (ilon < 1) ilon = 1;
    int ilat = (int)(xlat1 * tmp + 1.0f); if (ilat > 12) ilat = 12; if (ilat < 1) ilat = 1;
    const float v2d = C.co2map[(ilat - 1) * 24 + (ilon - 1)];
    const float prsco2_pa = C.prsco2 * 100.0f;
    for (int k = 0; k < L; ++k)
      A(w.vmr_co2, k) = (A(w.p_lev, k + 1) >= prsco2_pa) ? v2d : C.co2_glb_cyc;
  }
  {
    const float rdog = C.con_rd / C.con_g;
    float hb = 0.0f, hc_prev = 0.0f;
    float lb = logf(A(w.p_lev, 0));
    for (int k = 0; k < L; ++k) {
      float q = A(in.q, k); if (q < 1.e-6f) q = 1.e-6f;
      const float tv = A(w.t_lay, k) * (1.0f + C.con_fvirt * q);
      const float lt = logf(A(w.p_lev, k + 1)), lc = logf(A(w.p_lay, k));
      const float dl = fabsf(lb - lt);
      const float dz = rdog * dl * tv;
      const float hb1 = hb + dz;
      const float pfac = fabsf(lb - lc) / dl;
      const float hc = hb + pfac * (hb1 - hb);
      A(w.dzc, k) = (k == 0) ? hc : (hc - hc_prev);
      hc_prev = hc; hb = hb1; lb = lt;
    }
  }
  w.tsfg[i] = A(w.t_lev, 0);
  w.tsfa[i] = A(w.t_lay, 0);
  {
    float sinl, cosl;
    __sincosf(in.lat[i], &sinl, &cosl);
    const float solang = C.pid12 * (C.solhr - 12.0f);
    float cz = 0.0f; int ist = 0;
    for (int it = 1; it <= C.nstp; ++it) {
      const float cns = solang + ((float)it - 0.5f) * C.anginc + C.slag;
      const float czn = C.sdec * sinl + C.cdec * cosl * __cosf(cns + in.lon[i]);
      cz = cz + rmax(0.0f, czn);
      if (czn > 0.0001f) ist = ist + 1;
    }
    w.coszdg[i] = cz / (float)C.nstp;
    if (ist > 0 && cz != 0.0f) cz = cz / (float)ist;
    w.coszen[i] = cz;
  }
  const float tem1 = 1.0e5f / C.con_g;
  float cf2d = 0.0f;
  float z0 = 1.0f;
  const float dl = rmax(0.6f, 2.78f - 4.6f * fabsf(in.lat[i] / C.con_pi));
  const float inv_dl = 0.001f / dl;
  w.de_lgth[i] = dl;
  A(w.alpha, 0) = 0.0f;
  for (int k = 0; k < L; ++k) {
    if (k == L - 1) {
      A(w.cf, k) = 0.0f; A(w.lwp, k) = 0.0f; A(w.iwp, k) = 0.0f; A(w.rwp, k) = 0.0f; A(w.swp, k) = 0.0f;
    } else {
      float c1 = A(in.qc, k), c2 = A(in.qi, k);
      const float c3 = A(in.qr, k), c4 = A(in.qs, k);
      if (C.smear) {
        const float t2 = rmin(1.0f, rmax(0.0f, (C.con_ttp - A(w.t_lay, k)) * 0.05f));
        c1 = c1 + A(in.cnvw, k) * (1.0f - t2);
        c2 = c2 + A(in.cnvw, k) * t2;
      }
      const float dP = fabsf(A(w.p_lev, k + 1) - A(w.p_lev, k)) * 0.01f;
      const float tdP = tem1 * dP;
      A(w.lwp, k) = rmax(0.0f, c1 * tdP);
      A(w.iwp, k) = rmax(0.0f, c2 * tdP);
      A(w.rwp, k) = rmax(0.0f, c3 * tdP);
      A(w.swp, k) = rmax(0.0f, c4 * tdP);
      const float mr = c1 + c2 + c3 + c4;
      const float pl = A(w.p_lay, k) * 0.01f;
      const float rh = A(w.relhum, k), qsl = A(w.qs_lay, k);
      const float clwt = 1.0e-6f * (pl * 0.001f);
      float f;
      if (mr > clwt) {
        if (rh > 0.99f) f = 1.0f;
        else {
          const float onemrh = rmax(1.e-10f, 1.0f - rh);
          const float t1 = C.alpha0 / rmin(rmax(sqrtf(onemrh * qsl), 0.0001f), 1.0f);
          const float t2 = rmax(rmin(t1 * (mr - clwt), 50.0f), 0.0f);
          const float t3 = sqrtf(sqrtf(rh));
          f = rmax(t3 * (1.0f - __expf(-t2)), 0.0f);
        }
      } else f = 0.0f;
      A(w.cf, k) = f;
      cf2d = rmax(cf2d, f);
      z0 = rmin(z0, 1.0f - f);
    }
    if (k >= 1) A(w.alpha, k) = __expf(-A(w.dzc, k) * inv_dl);
    float rl = A(in.effc, k), ri = A(in.effi, k);
    if (rl < C.radliq_lwr) rl = C.radliq_lwr;
    if (rl > C.radliq_upr) rl = C.radliq_upr;
    if (ri < C.radice_lwr) ri = C.radice_lwr;
    if (ri > C.radice_upr) ri = C.radice_upr;
    A(w.reliq, k) = rl; A(w.reice, k) = ri; A(w.resnow, k) = A(in.effs, k);
  }
  w.cldfra2d[i] = cf2d;
  if (z0 <= 1.0e-12f) z0 = 0.0f;
  if (z0 > 1.0f - 1.0e-6f) z0 = 1.0f;
  w.cloudy_lw[i] = ((1.0f - z0) > 1.0e-6f) ? 1 : 0;
#undef A
}

// ------------------------------------------------------------------------------------------
// 2. Exact bit-identical uint64 cooperative seeds (0 .f64 ops)
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned int mt_mix(unsigned int a, unsigned int b, unsigned int c) {
  const unsigned int y = (a & 0x80000000u) | (b & 0x7fffffffu);
  return c ^ (y >> 1) ^ ((y & 1u) ? 0x9908b0dfu : 0u);
}

extern "C" __global__ void gfs_rad_seeds_coop_fast(int nmesh, int ipseed, int ipsdlim, int* icsdsw, int* icsdlw) {
  __shared__ unsigned int mt[MT_N];
  const int t = threadIdx.x;
  {
    unsigned int p = 1u, base = 69069u;
    int e = t;
    while (e) { if (e & 1) p *= base; base *= base; e >>= 1; }
    const unsigned int s0 = (unsigned int)(ipseed == 0 ? 4357 : ipseed);
    mt[t] = s0 * p;
  }
  __syncthreads();
  const long long total = 2LL * nmesh;
  const unsigned long long lim_u64 = (unsigned long long)ipsdlim;
  for (long long produced = 0; produced < total; produced += MT_N) {
    unsigned int v = 0;
    if (t < MT_N - MT_M) v = mt_mix(mt[t], mt[t + 1], mt[t + MT_M]);
    __syncthreads();
    if (t < MT_N - MT_M) mt[t] = v;
    __syncthreads();
    if (t >= MT_N - MT_M && t < 2 * (MT_N - MT_M)) v = mt_mix(mt[t], mt[t + 1], mt[t + (MT_M - MT_N)]);
    __syncthreads();
    if (t >= MT_N - MT_M && t < 2 * (MT_N - MT_M)) mt[t] = v;
    __syncthreads();
    if (t >= 2 * (MT_N - MT_M) && t < MT_N - 1) v = mt_mix(mt[t], mt[t + 1], mt[t + (MT_M - MT_N)]);
    __syncthreads();
    if (t >= 2 * (MT_N - MT_M) && t < MT_N - 1) mt[t] = v;
    __syncthreads();
    if (t == MT_N - 1) mt[t] = mt_mix(mt[MT_N - 1], mt[0], mt[MT_M - 1]);
    __syncthreads();
    unsigned int y = mt[t];
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    y ^= (y >> 18);
    const long long ix = produced + t;
    if (ix < total) {
      int val = (int)(((unsigned long long)y * lim_u64 + 4294967294ULL) / 4294967295ULL);
      if (val < 1) val = 1;
      if ((ix & 1) == 0) icsdsw[ix >> 1] = val; else icsdlw[ix >> 1] = val;
    }
    __syncthreads();
  }
}

// ------------------------------------------------------------------------------------------
// 3. Warp-cooperative McICA cloud mask in shared memory (4 warps/block, 0 B lmem, 0 .f64 ops)
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ unsigned int mt_temper(unsigned int y) {
  y ^= (y >> 11);
  y ^= (y << 7) & 0x9d2c5680u;
  y ^= (y << 15) & 0xefc60000u;
  y ^= (y >> 18);
  return y;
}

__device__ __forceinline__ void mt_twist_warp(unsigned int* mt, int lane) {
  unsigned int tmp[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    int k = lane + s * 32;
    if (k < 227) tmp[s] = mt_mix(mt[k], mt[k + 1], mt[k + MT_M]);
  }
  __syncwarp();
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    int k = lane + s * 32;
    if (k < 227) mt[k] = tmp[s];
  }
  __syncwarp();
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    int k = 227 + lane + s * 32;
    if (k < 454) tmp[s] = mt_mix(mt[k], mt[k + 1], mt[k - 227]);
  }
  __syncwarp();
  #pragma unroll
  for (int s = 0; s < 8; ++s) {
    int k = 227 + lane + s * 32;
    if (k < 454) mt[k] = tmp[s];
  }
  __syncwarp();
  #pragma unroll
  for (int s = 0; s < 6; ++s) {
    int k = 454 + lane + s * 32;
    if (k < 623) tmp[s] = mt_mix(mt[k], mt[k + 1], mt[k - 227]);
  }
  __syncwarp();
  #pragma unroll
  for (int s = 0; s < 6; ++s) {
    int k = 454 + lane + s * 32;
    if (k < 623) mt[k] = tmp[s];
  }
  __syncwarp();
  if (lane == 0) mt[623] = mt_mix(mt[623], mt[0], mt[MT_M - 1]);
  __syncwarp();
}

extern "C" __global__ void gfs_rad_mask_fast(int nc, int nlay, int ngpt,
                                             const unsigned int* __restrict__ mt_pow,
                                             const int* __restrict__ seeds,
                                             const float* __restrict__ cf,
                                             const float* __restrict__ alpha,
                                             const int* __restrict__ active,
                                             unsigned int* __restrict__ mask) {
  __shared__ unsigned int s_mt[4 * MT_N];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 4 + warp;
  if (i >= nc) return;
  const int words = (ngpt + 31) >> 5;
  unsigned int* m = mask + (size_t)i * nlay * words;
  const int total_w = nlay * words;
  for (int w = lane; w < total_w; w += 32) m[w] = 0u;
  if (!active[i]) return;

  int fst = nlay, lst = -1;
  for (int k0 = 0; k0 < nlay; k0 += 32) {
    int k = k0 + lane;
    bool has = (k < nlay) && (cf[(size_t)k * nc + i] > 0.0f);
    unsigned int b = __ballot_sync(0xffffffffu, has);
    if (b) {
      int lo = k0 + __ffs(b) - 1;
      int hi = k0 + 31 - __clz(b);
      if (lo < fst) fst = lo;
      if (hi > lst) lst = hi;
    }
  }
  if (lst < 0) return;

  unsigned int* mt = s_mt + warp * MT_N;
  const int seed_raw = seeds[i];
  const unsigned int s0 = (unsigned int)(seed_raw == 0 ? 4357 : seed_raw);
  for (int idx = lane; idx < MT_N; idx += 32) {
    mt[idx] = s0 * mt_pow[idx];
  }
  __syncwarp();

  int mti = MT_N;
  float prev[4];
  const float inv_u32 = 2.3283064370807974e-10f;

  for (int k = 0; k <= lst; ++k) {
    float cur[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int rem_in_layer = ngpt - r * 32;
      if (rem_in_layer <= 0) break;
      const int take = rem_in_layer < 32 ? rem_in_layer : 32;
      if (mti + take <= MT_N) {
        if (lane < take) {
          cur[r] = __uint2float_rn(mt_temper(mt[mti + lane])) * inv_u32;
        }
        mti += take;
      } else {
        const int first_part = MT_N - mti;
        unsigned int y = 0u;
        if (lane < first_part) y = mt_temper(mt[mti + lane]);
        __syncwarp();
        mt_twist_warp(mt, lane);
        const int second_part = take - first_part;
        if (lane >= first_part && lane < take) {
          y = mt_temper(mt[lane - first_part]);
        }
        mti = second_part;
        if (lane < take) cur[r] = __uint2float_rn(y) * inv_u32;
      }
    }
    if (k >= fst) {
      const float thr = 1.0f - cf[(size_t)k * nc + i];
      const float rho = (k > fst) ? alpha[(size_t)(k - 1) * nc + i] : 0.0f;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r >= words) break;
        const int g = r * 32 + lane;
        bool c = false;
        if (g < ngpt) {
          if (k == fst) c = (cur[r] > thr);
          else          c = (cur[r] <= rho) ? (prev[r] > thr) : (cur[r] > thr);
        }
        unsigned int wbits = __ballot_sync(0xffffffffu, c);
        if (lane == 0) m[k * words + r] = wbits;
      }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) prev[r] = cur[r];
  }
}

// ------------------------------------------------------------------------------------------
// Shared helpers for LW & SW fast kernels
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ void lut_one_f(float path, float re, int nsteps, float inv_step, float off,
                                          const float* tt, const float* ts, const float* ta,
                                          float& t, float& tss, float& tssg) {
  if (path > 0.0f) {
    const float x = (re - off) * inv_step;
    int index = (int)floorf(x) + 1;
    if (index > nsteps - 1) index = nsteps - 1;
    if (index < 1) index = 1;
    const float fint = x - (float)(index - 1);
    t = path * (tt[index - 1] + fint * (tt[index] - tt[index - 1]));
    tss = t * (ts[index - 1] + fint * (ts[index] - ts[index - 1]));
    tssg = tss * (ta[index - 1] + fint * (ta[index] - ta[index - 1]));
  } else {
    t = 0.0f; tss = 0.0f; tssg = 0.0f;
  }
}

__device__ __forceinline__ void cloud_band_f(const CldTabFast& C, int b, float lwp, float reliq,
                                             float iwp, float reice, float& tau, float& ssa, float& g) {
  float lt, ls, lg, it, is, ig;
  lut_one_f(lwp, reliq, C.nliq, C.inv_liq_step, C.liq_off,
            C.extliq + b * C.nliq, C.ssaliq + b * C.nliq, C.asyliq + b * C.nliq,
            lt, ls, lg);
  lut_one_f(iwp, reice, C.nice, C.inv_ice_step, C.ice_off,
            C.extice + b * C.nice, C.ssaice + b * C.nice, C.asyice + b * C.nice,
            it, is, ig);
  const float t = lt + it, ts = ls + is;
  g = (lg + ig) / rmax(R_EPS, ts);
  ssa = ts / rmax(R_EPS, t);
  tau = t;
}

__device__ __forceinline__ void inc2_f(float& t1, float& s1, float& g1, float t2, float s2, float g2) {
  const float t12 = t1 + t2;
  const float ts12 = t1 * s1 + t2 * s2;
  g1 = (t1 * s1 * g1 + t2 * s2 * g2) / rmax(OP_EPS, ts12);
  s1 = ts12 / rmax(OP_EPS, t12);
  t1 = t12;
}

__device__ __forceinline__ float planck_band_f(const GasTabFast& T, int band, float temp) {
  const float max_v = (float)(T.nplanck - 1);
  float val0 = (temp - T.temp_ref_min) * T.inv_totplnk_delta;
  if (val0 < 0.0f) val0 = 0.0f;
  if (val0 > max_v) val0 = max_v;
  int idx = (int)val0 + 1;
  float frac = val0 - truncf(val0);
  if (idx > T.nplanck - 1) {
    idx = T.nplanck - 1;
    frac = 1.0f;
  }
  const float* tb = T.totplnk + band * T.nplanck;
  return tb[idx - 1] + frac * (tb[idx] - tb[idx - 1]);
}

// ------------------------------------------------------------------------------------------
// 4. Longwave fast fused kernel (single-copy clear-sky loop, 1-word minor metadata, 32-bit idx)
// ------------------------------------------------------------------------------------------
struct LwDirectOut { float* flwu; float* flwd; float* flwuc; float* flwdc; };

extern "C" __global__ __launch_bounds__(128, 5)
void gfs_rad_lw_fast(const GasTabFast* Tp, const CldTabFast* Clp,
                                           const ColWork* wp, int nc, int nlay,
                                           const int* gas_src, const GasVmr* Vp,
                                           const float* semis, const unsigned int* mask,
                                           const float* aer_tau, const LwDirectOut* op,
                                           int clear_sky) {
  const GasTabFast T = *Tp;
  const CldTabFast Cl = *Clp;
  const ColWork w = *wp;
  const GasVmr V = *Vp;
  const LwDirectOut o = *op;
  const int i = blockIdx.x;
  const int tid = threadIdx.x;
  if (i >= nc) return;
  const int L = nlay;
  const int ng = T.ngpt;
  const int band = T.gpt_band[tid];
  const int gptS = T.band_lims[band * 2 + 0];
  const int iflav_lo = T.gpoint_flavor[(gptS - 1) * 2 + 0] - 1;
  const int iflav_hi = T.gpoint_flavor[(gptS - 1) * 2 + 1] - 1;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ union {
    struct {
      float colgas[TILE_K][7];
      float ft[TILE_K], fp[TILE_K], pt_scale[TILE_K], vd_fact[TILE_K];
      unsigned char jt[TILE_K], jp[TILE_K], itr[TILE_K];
      unsigned char je0[TILE_K][MAX_FLAV], je1[TILE_K][MAX_FLAV];
      float cm0[TILE_K][MAX_FLAV], cm1[TILE_K][MAX_FLAV];
      float f00[TILE_K][MAX_FLAV], f10[TILE_K][MAX_FLAV], f01[TILE_K][MAX_FLAV], f11[TILE_K][MAX_FLAV];
      float aer[TILE_K][16];
    } p1;
    struct {
#if MAXLAY <= 80
      float plk_lay[MAXLAY][16];
      float plk_lev[MAXLAY + 1][16];
      float cld_tau[MAXLAY][16];
      float cld_ts[MAXLAY][16];
      float cld_wb[MAXLAY][16];
#endif
      float plk_sfc[16];
      float red[4][MAXLAY + 1];
    } p2;
  } sm;

  float pf_arr[MAXLAY];
  float taucl[MAXLAY];
  float tsum = 0.0f;

  const int ntemp = T.ntemp;
  const int neta = T.neta;
  const int nflav = T.nflav;
  const int stride_e = ntemp * ng;
  const int stride_p = neta * ntemp * ng;
  const int m0_lo = T.minor_gstart[0][tid], m1_lo = T.minor_gstart[0][tid + 1];
  const int m0_hi = T.minor_gstart[1][tid], m1_hi = T.minor_gstart[1][tid + 1];

#define A(a, k) a[(size_t)(k) * nc + i]

  // ---- PHASE 1: Tiled gas optics + Planck fraction (16 layers per tile)
  for (int k0 = 0; k0 < L; k0 += TILE_K) {
    const int ntk = (L - k0 < TILE_K) ? (L - k0) : TILE_K;
    if (tid < ntk) {
      const int k = k0 + tid;
      const float p = A(w.p_lay, k);
      const float t = A(w.t_lay, k);
      const float cd = A(w.col_dry, k);
      sm.p1.colgas[tid][0] = cd;
      for (int j = 1; j <= T.ngas; ++j) {
        float v;
        switch (gas_src[j - 1]) {
          case 0: v = A(w.vmr_h2o, k); break;
          case 1: v = A(w.vmr_co2, k); break;
          case 2: v = A(w.vmr_o3, k); break;
          case 3: v = V.n2o; break;
          case 4: v = V.ch4; break;
          default: v = V.o2; break;
        }
        sm.p1.colgas[tid][j] = v * cd;
      }
      const int jt_ = (int)((t - (T.temp_ref_min - T.temp_ref_delta)) * T.inv_temp_ref_delta);
      int jt = jt_ < 1 ? 1 : jt_;
      if (jt > ntemp - 1) jt = ntemp - 1;
      sm.p1.jt[tid] = (unsigned char)jt;
      sm.p1.ft[tid] = (t - T.temp_ref[jt_ - 1]) * T.inv_temp_ref_delta;
      const float locpress = 1.0f + (logf(p) - T.press_ref_log[0]) * T.inv_press_ref_log_delta;
      float ja = truncf(locpress);
      if (ja < 1.0f) ja = 1.0f;
      if (ja > (float)(T.npres - 1)) ja = (float)(T.npres - 1);
      sm.p1.jp[tid] = (unsigned char)((int)ja);
      sm.p1.fp[tid] = locpress - ja;
      sm.p1.itr[tid] = (unsigned char)((p > T.press_ref_trop) ? 1 : 2);
      sm.p1.pt_scale[tid] = (0.01f * p) / t;
      const float vf = 1.0f / cd;
      sm.p1.vd_fact[tid] = vf / (1.0f + sm.p1.colgas[tid][T.idx_h2o] * vf);
    }
    for (int idx = tid; idx < ntk * 16; idx += 128) {
      const int kl = idx >> 4;
      const int b = idx & 15;
      sm.p1.aer[kl][b] = aer_tau[((size_t)b * L + (k0 + kl)) * nc + i];
    }
    __syncthreads();

    for (int idx = tid; idx < ntk * nflav; idx += 128) {
      const int kl = idx / nflav;
      const int fl = idx - kl * nflav;
      const int itr = sm.p1.itr[kl];
      const int jt1 = sm.p1.jt[kl];
      const float ft = sm.p1.ft[kl];
      const int ig1 = T.flavor[fl * 2 + 0];
      const int ig2 = T.flavor[fl * 2 + 1];
      const float cg1 = sm.p1.colgas[kl][ig1];
      const float cg2 = sm.p1.colgas[kl][ig2];
      const int vstride = (T.ngas + 1) * 2;
      {
        const float* vr = T.vmr_ref + (jt1 - 1) * vstride;
        const float ratio = vr[ig1 * 2 + (itr - 1)] / vr[ig2 * 2 + (itr - 1)];
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm0[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = eta * (float)(neta - 1);
        int je = (int)loceta + 1; if (je > neta - 1) je = neta - 1;
        sm.p1.je0[kl][fl] = (unsigned char)je;
        const float feta = loceta - truncf(loceta);
        const float ftt = 1.0f - ft;
        sm.p1.f00[kl][fl] = (1.0f - feta) * ftt;
        sm.p1.f10[kl][fl] = feta * ftt;
      }
      {
        const float* vr = T.vmr_ref + jt1 * vstride;
        const float ratio = vr[ig1 * 2 + (itr - 1)] / vr[ig2 * 2 + (itr - 1)];
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm1[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = eta * (float)(neta - 1);
        int je = (int)loceta + 1; if (je > neta - 1) je = neta - 1;
        sm.p1.je1[kl][fl] = (unsigned char)je;
        const float feta = loceta - truncf(loceta);
        sm.p1.f01[kl][fl] = (1.0f - feta) * ft;
        sm.p1.f11[kl][fl] = feta * ft;
      }
    }
    __syncthreads();

    for (int kl = 0; kl < ntk; ++kl) {
      const int k = k0 + kl;
      const int itr = sm.p1.itr[kl];
      const int a = itr - 1;
      const int jt1 = sm.p1.jt[kl];
      const int jpi = (int)sm.p1.jp[kl] + itr;
      const float fp = sm.p1.fp[kl];
      const float omfp = 1.0f - fp;
      const int fl = (a == 0) ? iflav_lo : iflav_hi;

      const int je1 = sm.p1.je0[kl][fl];
      const int je2 = sm.p1.je1[kl][fl];
      const float cm0 = sm.p1.cm0[kl][fl];
      const float cm1 = sm.p1.cm1[kl][fl];
      const float f00 = sm.p1.f00[kl][fl];
      const float f10 = sm.p1.f10[kl][fl];
      const float f01 = sm.p1.f01[kl][fl];
      const float f11 = sm.p1.f11[kl][fl];

      const int pbase = (jpi - 2) * stride_p + tid;
      const int base0 = pbase + (je1 - 1) * stride_e + (jt1 - 1) * ng;
      const float2 v00 = __ldg(T.kmaj_pfrac_T + base0);
      const float2 v10 = __ldg(T.kmaj_pfrac_T + base0 + stride_e);
      const float2 v01 = __ldg(T.kmaj_pfrac_T + base0 + stride_p);
      const float2 v11 = __ldg(T.kmaj_pfrac_T + base0 + stride_p + stride_e);

      const int base1 = pbase + (je2 - 1) * stride_e + jt1 * ng;
      const float2 w00 = __ldg(T.kmaj_pfrac_T + base1);
      const float2 w10 = __ldg(T.kmaj_pfrac_T + base1 + stride_e);
      const float2 w01 = __ldg(T.kmaj_pfrac_T + base1 + stride_p);
      const float2 w11 = __ldg(T.kmaj_pfrac_T + base1 + stride_p + stride_e);

      const float t0_km = omfp * (f00 * v00.x + f10 * v10.x) + fp * (f00 * v01.x + f10 * v11.x);
      const float t1_km = omfp * (f01 * w00.x + f11 * w10.x) + fp * (f01 * w01.x + f11 * w11.x);
      float tau = cm0 * t0_km + cm1 * t1_km;

      const float t0_pf = omfp * (f00 * v00.y + f10 * v10.y) + fp * (f00 * v01.y + f10 * v11.y);
      const float t1_pf = omfp * (f01 * w00.y + f11 * w10.y) + fp * (f01 * w01.y + f11 * w11.y);
      pf_arr[k] = t0_pf + t1_pf;

      // 1-word packed minor loop (1 metadata load instead of 8!)
      const int m0 = (a == 0) ? m0_lo : m0_hi;
      const int m1 = (a == 0) ? m1_lo : m1_hi;
      const int nc_a = T.ncontrib[a];
      const int e_stride_m = ntemp * nc_a;
      const float* km_a = T.kminor_T[a];
      const unsigned int* mp_a = T.minor_packed[a];
      const float pt_s = sm.p1.pt_scale[kl];
      const float vd_f = sm.p1.vd_fact[kl];
      const int t0_off = (jt1 - 1) * nc_a;
      const int t1_off = jt1 * nc_a;
      for (int jm = m0; jm < m1; ++jm) {
        const unsigned int pk = __ldg(mp_a + jm);
        const int kidx0 = (int)(pk & 0xFFFu);
        const int iflv = (int)((pk >> 12) & 0xFu);
        const int midx = (int)((pk >> 16) & 0xFu);
        float scaling = sm.p1.colgas[kl][midx];
        if (pk & (1u << 24)) {
          scaling *= pt_s;
          const int sc_idx = (int)((pk >> 20) & 0xFu);
          if (sc_idx > 0) {
            const float fsc = sm.p1.colgas[kl][sc_idx] * vd_f;
            scaling *= (pk & (1u << 25)) ? (1.0f - fsc) : fsc;
          }
        }
        const int me1 = sm.p1.je0[kl][iflv];
        const int me2 = sm.p1.je1[kl][iflv];
        const int mbase0 = (me1 - 1) * e_stride_m + t0_off + kidx0;
        const int mbase1 = (me2 - 1) * e_stride_m + t1_off + kidx0;
        const float tm =
            sm.p1.f00[kl][iflv] * __ldg(km_a + mbase0) +
            sm.p1.f10[kl][iflv] * __ldg(km_a + mbase0 + e_stride_m) +
            sm.p1.f01[kl][iflv] * __ldg(km_a + mbase1) +
            sm.p1.f11[kl][iflv] * __ldg(km_a + mbase1 + e_stride_m);
        tau += scaling * tm;
      }
      const float tcl = tau + sm.p1.aer[kl][band];
      taucl[k] = tcl;
      tsum += tcl;
    }
    __syncthreads();
  }

  // ---- PHASE 2: Cooperative Planck + Cloud optics + RTE sweeps + In-block reduction
  const bool cloudy = w.cloudy_lw[i] != 0;
  if (tid < 16) {
    sm.p2.plk_sfc[tid] = planck_band_f(T, tid, w.tsfg[i]);
  }
#if MAXLAY <= 80
  for (int idx = tid; idx < L * 16; idx += 128) {
    const int k = idx >> 4;
    const int b = idx & 15;
    sm.p2.plk_lay[k][b] = planck_band_f(T, b, A(w.t_lay, k));
  }
  for (int idx = tid; idx < (L + 1) * 16; idx += 128) {
    const int k = idx >> 4;
    const int b = idx & 15;
    sm.p2.plk_lev[k][b] = planck_band_f(T, b, A(w.t_lev, k));
  }
  if (cloudy) {
    for (int idx = tid; idx < L * 16; idx += 128) {
      const int k = idx >> 4;
      const int b = idx & 15;
      float ct, cs, cg;
      cloud_band_f(Cl, b, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
      float ptau = 0.0f;
      if (A(w.cf, k) > 1.0e-6f) {
        const float tau_rain = 0.33e-3f * A(w.rwp, k);
        const float swp = A(w.swp, k), rs = A(w.resnow, k);
        const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (1.58634f * swp / rs) : 0.0f;
        ptau = tau_rain + tau_snow;
      }
      inc2_f(ct, cs, cg, ptau, 0.0f, 0.0f);
      sm.p2.cld_tau[k][b] = ct;
      const float cts = ct * cs;
      sm.p2.cld_ts[k][b] = cts;
      sm.p2.cld_wb[k][b] = cts * (1.0f - cg) * 0.5f;
    }
  }
#endif
  __syncthreads();

  float emis = semis[i];
  if (!(emis > 1.0e-6f && emis <= 1.0f)) emis = 1.0f;
  const float salb = 1.0f - emis;
  const float sfc_src = pf_arr[0] * sm.p2.plk_sfc[band];
  const float thr = 0.018581361f;

#if MAXLAY <= 80
  #define PLK_LAY(k) sm.p2.plk_lay[k][band]
  #define PLK_LEV(k) sm.p2.plk_lev[k][band]
#else
  #define PLK_LAY(k) planck_band_f(T, band, A(w.t_lay, k))
  #define PLK_LEV(k) planck_band_f(T, band, A(w.t_lev, k))
#endif

  // ---- Single-copy non-scattering sweep loop: pass 0 = clear-sky (if clear_sky), pass 1 = clear-col all-sky (if !cloudy)
  const float D_all = 1.6402184995632808f;
  if (!clear_sky) {
    if (tid <= L) {
      o.flwuc[(size_t)tid * nc + i] = 0.0f;
      o.flwdc[(size_t)tid * nc + i] = 0.0f;
    }
  }
  const int p_start = clear_sky ? 0 : 1;
  const int p_end = (!cloudy) ? 2 : 1;
  for (int pass = p_start; pass < p_end; ++pass) {
    const float D = (pass == 0)
        ? (T.opt_angle_fit[band * 2 + 0] * __expf(-tsum) + T.opt_angle_fit[band * 2 + 1])
        : D_all;
    float* out_dn = (pass == 0) ? o.flwdc : o.flwd;
    float* out_up = (pass == 0) ? o.flwuc : o.flwu;

    float rdn = 0.0f;
    if (lane == 0) sm.p2.red[warp][L] = 0.0f;
    float pf_cur = pf_arr[L - 1];
    for (int k = L - 1; k >= 0; --k) {
      const float pf_prev = (k > 0) ? pf_arr[k - 1] : pf_cur;
      const float lev_k = (k == 0) ? (pf_cur * PLK_LEV(0)) : (sqrtf(pf_prev * pf_cur) * PLK_LEV(k));
      const float lsrc_k = pf_cur * PLK_LAY(k);
      const float tl = taucl[k] * D;
      const float x = __expf(-tl);
      const float fact = (tl > thr) ? ((1.0f - x) / tl - x) : (tl * (0.5f + tl * (-0.333333343f + tl * 0.125f)));
      const float sdn = (1.0f - x) * lev_k + 2.0f * fact * (lsrc_k - lev_k);
      rdn = x * rdn + sdn;
      float v = warp_sum(rdn);
      if (lane == 0) sm.p2.red[warp][k] = v;
      pf_cur = pf_prev;
    }
    __syncthreads();
    if (tid <= L) {
      out_dn[(size_t)tid * nc + i] = R_PI * (sm.p2.red[0][tid] + sm.p2.red[1][tid] + sm.p2.red[2][tid] + sm.p2.red[3][tid]);
    }
    __syncthreads();

    float rup = rdn * salb + emis * sfc_src;
    {
      float v = warp_sum(rup);
      if (lane == 0) sm.p2.red[warp][0] = v;
    }
    for (int k = 0; k < L; ++k) {
      const float pf_k = pf_arr[k];
      const float lev_kp1 = (k + 1 == L) ? (pf_k * PLK_LEV(L)) : (sqrtf(pf_k * pf_arr[k + 1]) * PLK_LEV(k + 1));
      const float lsrc_k = pf_k * PLK_LAY(k);
      const float tl = taucl[k] * D;
      const float x = __expf(-tl);
      const float fact = (tl > thr) ? ((1.0f - x) / tl - x) : (tl * (0.5f + tl * (-0.333333343f + tl * 0.125f)));
      const float sup = (1.0f - x) * lev_kp1 + 2.0f * fact * (lsrc_k - lev_kp1);
      rup = x * rup + sup;
      float v = warp_sum(rup);
      if (lane == 0) sm.p2.red[warp][k + 1] = v;
    }
    __syncthreads();
    if (tid <= L) {
      out_up[(size_t)tid * nc + i] = R_PI * (sm.p2.red[0][tid] + sm.p2.red[1][tid] + sm.p2.red[2][tid] + sm.p2.red[3][tid]);
    }
    __syncthreads();
  }

  // ---- Cloudy All-sky LW (Tang et al. 2018 scattering, reusing taucl for tr_a and rdn_a for rup_a!)
  if (cloudy) {
    const int words = (ng + 31) >> 5;
    const unsigned int* m = mask + (size_t)i * L * words;
    const int w_idx = tid >> 5;
    const unsigned int w_bit = 1u << (tid & 31);
    float cn_a[MAXLAY], sdn_a[MAXLAY], sup_a[MAXLAY], rdn_rup[MAXLAY + 1];

    float pf_lo = pf_arr[0];
    float lev_lo = pf_lo * PLK_LEV(0);
    for (int k = 0; k < L; ++k) {
      const float pf_k = pf_lo;
      const float lsrc_k = pf_k * PLK_LAY(k);
      float lev_hi;
      if (k + 1 == L) {
        lev_hi = pf_k * PLK_LEV(L);
      } else {
        pf_lo = pf_arr[k + 1];
        lev_hi = sqrtf(pf_k * pf_lo) * PLK_LEV(k + 1);
      }
      float t12 = taucl[k];
      float scaleTau = 1.0f;
      float cn = 0.0f;
      if (m[k * words + w_idx] & w_bit) {
#if MAXLAY <= 80
        const float ct = sm.p2.cld_tau[k][band];
        const float cts = sm.p2.cld_ts[k][band];
        const float cwb = sm.p2.cld_wb[k][band];
#else
        float ct, cs, cg;
        cloud_band_f(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
        float ptau = 0.0f;
        if (A(w.cf, k) > 1.0e-6f) {
          const float tau_rain = 0.33e-3f * A(w.rwp, k);
          const float swp = A(w.swp, k), rs = A(w.resnow, k);
          const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (1.58634f * swp / rs) : 0.0f;
          ptau = tau_rain + tau_snow;
        }
        inc2_f(ct, cs, cg, ptau, 0.0f, 0.0f);
        const float cts = ct * cs;
        const float cwb = cts * (1.0f - cg) * 0.5f;
#endif
        t12 += ct;
        const float inv_t12 = 1.0f / rmax(OP_EPS, t12);
        const float ssal = cts * inv_t12;
        const float wb = cwb * inv_t12;
        scaleTau = 1.0f - ssal + wb;
        cn = 0.4f * wb / scaleTau;
      }
      const float tl = t12 * D_all * scaleTau;
      const float x = __expf(-tl);
      const float fact = (tl > thr) ? ((1.0f - x) / tl - x) : (tl * (0.5f + tl * (-0.333333343f + tl * 0.125f)));
      taucl[k] = x;   // reuse taucl[] for tr_a[]!
      cn_a[k] = cn;
      sup_a[k] = (1.0f - x) * lev_hi + 2.0f * fact * (lsrc_k - lev_hi);
      sdn_a[k] = (1.0f - x) * lev_lo + 2.0f * fact * (lsrc_k - lev_lo);
      lev_lo = lev_hi;
    }
    rdn_rup[L] = 0.0f;
    for (int k = L - 1; k >= 0; --k) rdn_rup[k] = taucl[k] * rdn_rup[k + 1] + sdn_a[k];
    float rup_cur = rdn_rup[0] * salb + emis * sfc_src;
    {
      float v = warp_sum(rup_cur);
      if (lane == 0) sm.p2.red[warp][0] = v;
    }
    for (int k = 0; k < L; ++k) {
      const float x = taucl[k];
      const float an = 1.0f - x * x;
      const float adj = cn_a[k] * (an * rdn_rup[k + 1] - x * sdn_a[k] - sup_a[k]);
      rdn_rup[k] = rup_cur; // rdn_rup[k] is dead once k advances; store rup[k] in-place!
      rup_cur = x * rup_cur + sup_a[k] + adj;
      float v = warp_sum(rup_cur);
      if (lane == 0) sm.p2.red[warp][k + 1] = v;
    }
    __syncthreads();
    if (tid <= L) {
      o.flwu[(size_t)tid * nc + i] = R_PI * (sm.p2.red[0][tid] + sm.p2.red[1][tid] + sm.p2.red[2][tid] + sm.p2.red[3][tid]);
    }
    __syncthreads();

    float rdn_f = 0.0f;
    if (lane == 0) sm.p2.red[warp][L] = 0.0f;
    for (int k = L - 1; k >= 0; --k) {
      const float x = taucl[k];
      const float an = 1.0f - x * x;
      const float adj = cn_a[k] * (an * rdn_rup[k] - x * sup_a[k] - sdn_a[k]);
      rdn_f = x * rdn_f + sdn_a[k] + adj;
      float v = warp_sum(rdn_f);
      if (lane == 0) sm.p2.red[warp][k] = v;
    }
    __syncthreads();
    if (tid <= L) {
      o.flwd[(size_t)tid * nc + i] = R_PI * (sm.p2.red[0][tid] + sm.p2.red[1][tid] + sm.p2.red[2][tid] + sm.p2.red[3][tid]);
    }
  }
#undef PLK_LAY
#undef PLK_LEV
#undef A
}

// ------------------------------------------------------------------------------------------
// 5. Singularity-Free & Cancellation-Free Pure-FP32 Shortwave Kernel (single-copy 2-stream loop!)
// ------------------------------------------------------------------------------------------
struct SwDirectOut {
  float* fswu; float* fswd; float* fswuc; float* fswdc;
  float* sw_bdn; float* sw_bdir; float* sw_bdnc;
};

extern "C" __global__ __launch_bounds__(128, 3)
void gfs_rad_sw_fast(const GasTabFast* Tp, const CldTabFast* Clp,
                                           const ColWork* wp, int nc, int nlay,
                                           const int* gas_src, const GasVmr* Vp,
                                           const unsigned int* mask,
                                           const float* aer_tau, const float* aer_ssa, const float* aer_g,
                                           const float* alb4, const SwPrecip* Pp,
                                           const SwDirectOut* op, int clear_sky) {
  const GasTabFast T = *Tp;
  const CldTabFast Cl = *Clp;
  const ColWork w = *wp;
  const GasVmr V = *Vp;
  const SwPrecip P = *Pp;
  const SwDirectOut o = *op;
  const int i = blockIdx.x;
  const int tid = threadIdx.x; // 0..127 (0..111 active g-points)
  if (i >= nc) return;
  const int L = nlay;
  const int ng = T.ngpt;
  const int nbnd = T.nbnd;
  const float mu0 = w.coszen[i];
  if (mu0 < 0.0001f) {
    if (tid <= L) {
      const size_t idx = (size_t)tid * nc + i;
      o.fswu[idx] = 0.0f; o.fswd[idx] = 0.0f; o.fswuc[idx] = 0.0f; o.fswdc[idx] = 0.0f;
    }
    if (tid < nbnd) {
      const size_t bidx = (size_t)tid * nc + i;
      o.sw_bdn[bidx] = 0.0f; o.sw_bdir[bidx] = 0.0f; o.sw_bdnc[bidx] = 0.0f;
    }
    return;
  }

  const int active_g = (tid < ng) ? 1 : 0;
  const int band = active_g ? T.gpt_band[tid] : 0;
  const int gptS = active_g ? T.band_lims[band * 2 + 0] : 1;
  const int iflav_lo = active_g ? (T.gpoint_flavor[(gptS - 1) * 2 + 0] - 1) : 0;
  const int iflav_hi = active_g ? (T.gpoint_flavor[(gptS - 1) * 2 + 1] - 1) : 0;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ union {
    struct {
      float colgas[TILE_K][7];
      float ft[TILE_K], fp[TILE_K], pt_scale[TILE_K], vd_fact[TILE_K];
      unsigned char jt[TILE_K], jp[TILE_K], itr[TILE_K];
      unsigned char je0[TILE_K][MAX_FLAV], je1[TILE_K][MAX_FLAV];
      float cm0[TILE_K][MAX_FLAV], cm1[TILE_K][MAX_FLAV];
      float f00[TILE_K][MAX_FLAV], f10[TILE_K][MAX_FLAV], f01[TILE_K][MAX_FLAV], f11[TILE_K][MAX_FLAV];
      float atau[TILE_K][14], assa[TILE_K][14], ag[TILE_K][14];
    } p1;
    struct {
#if MAXLAY <= 80
      float cld_tau[MAXLAY][14];
      float cld_ssa[MAXLAY][14];
      float cld_g[MAXLAY][14];
#endif
      float red[4][MAXLAY + 1];
      float red_dn[4][MAXLAY + 1];
      float surf_dn[128];
      float surf_dir[128];
    } p2;
  } sm;

  float ta[MAXLAY], sa[MAXLAY], ga[MAXLAY];

  const int ntemp = T.ntemp;
  const int neta = T.neta;
  const int nflav = T.nflav;
  const int stride_e = ntemp * ng;
  const int stride_p = neta * ntemp * ng;
  const int m0_lo = active_g ? T.minor_gstart[0][tid] : 0;
  const int m1_lo = active_g ? T.minor_gstart[0][tid + 1] : 0;
  const int m0_hi = active_g ? T.minor_gstart[1][tid] : 0;
  const int m1_hi = active_g ? T.minor_gstart[1][tid + 1] : 0;

#define A(a, k) a[(size_t)(k) * nc + i]

  // ---- PHASE 1: Tiled SW gas + Rayleigh + aerosol optics
  for (int k0 = 0; k0 < L; k0 += TILE_K) {
    const int ntk = (L - k0 < TILE_K) ? (L - k0) : TILE_K;
    if (tid < ntk) {
      const int k = k0 + tid;
      const float p = A(w.p_lay, k);
      const float t = A(w.t_lay, k);
      const float cd = A(w.col_dry, k);
      sm.p1.colgas[tid][0] = cd;
      for (int j = 1; j <= T.ngas; ++j) {
        float v;
        switch (gas_src[j - 1]) {
          case 0: v = A(w.vmr_h2o, k); break;
          case 1: v = A(w.vmr_co2, k); break;
          case 2: v = A(w.vmr_o3, k); break;
          case 3: v = V.n2o; break;
          case 4: v = V.ch4; break;
          default: v = V.o2; break;
        }
        sm.p1.colgas[tid][j] = v * cd;
      }
      const int jt_ = (int)((t - (T.temp_ref_min - T.temp_ref_delta)) * T.inv_temp_ref_delta);
      int jt = jt_ < 1 ? 1 : jt_;
      if (jt > ntemp - 1) jt = ntemp - 1;
      sm.p1.jt[tid] = (unsigned char)jt;
      sm.p1.ft[tid] = (t - T.temp_ref[jt_ - 1]) * T.inv_temp_ref_delta;
      const float locpress = 1.0f + (logf(p) - T.press_ref_log[0]) * T.inv_press_ref_log_delta;
      float ja = truncf(locpress);
      if (ja < 1.0f) ja = 1.0f;
      if (ja > (float)(T.npres - 1)) ja = (float)(T.npres - 1);
      sm.p1.jp[tid] = (unsigned char)((int)ja);
      sm.p1.fp[tid] = locpress - ja;
      sm.p1.itr[tid] = (unsigned char)((p > T.press_ref_trop) ? 1 : 2);
      sm.p1.pt_scale[tid] = (0.01f * p) / t;
      const float vf = 1.0f / cd;
      sm.p1.vd_fact[tid] = vf / (1.0f + sm.p1.colgas[tid][T.idx_h2o] * vf);
    }
    for (int idx = tid; idx < ntk * 14; idx += 128) {
      const int kl = idx / 14;
      const int b = idx - kl * 14;
      const size_t aidx = ((size_t)b * L + (k0 + kl)) * nc + i;
      sm.p1.atau[kl][b] = aer_tau[aidx];
      sm.p1.assa[kl][b] = aer_ssa[aidx];
      sm.p1.ag[kl][b] = aer_g[aidx];
    }
    __syncthreads();

    for (int idx = tid; idx < ntk * nflav; idx += 128) {
      const int kl = idx / nflav;
      const int fl = idx - kl * nflav;
      const int itr = sm.p1.itr[kl];
      const int jt1 = sm.p1.jt[kl];
      const float ft = sm.p1.ft[kl];
      const int ig1 = T.flavor[fl * 2 + 0];
      const int ig2 = T.flavor[fl * 2 + 1];
      const float cg1 = sm.p1.colgas[kl][ig1];
      const float cg2 = sm.p1.colgas[kl][ig2];
      const int vstride = (T.ngas + 1) * 2;
      {
        const float* vr = T.vmr_ref + (jt1 - 1) * vstride;
        const float ratio = vr[ig1 * 2 + (itr - 1)] / vr[ig2 * 2 + (itr - 1)];
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm0[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = eta * (float)(neta - 1);
        int je = (int)loceta + 1; if (je > neta - 1) je = neta - 1;
        sm.p1.je0[kl][fl] = (unsigned char)je;
        const float feta = loceta - truncf(loceta);
        const float ftt = 1.0f - ft;
        sm.p1.f00[kl][fl] = (1.0f - feta) * ftt;
        sm.p1.f10[kl][fl] = feta * ftt;
      }
      {
        const float* vr = T.vmr_ref + jt1 * vstride;
        const float ratio = vr[ig1 * 2 + (itr - 1)] / vr[ig2 * 2 + (itr - 1)];
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm1[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = eta * (float)(neta - 1);
        int je = (int)loceta + 1; if (je > neta - 1) je = neta - 1;
        sm.p1.je1[kl][fl] = (unsigned char)je;
        const float feta = loceta - truncf(loceta);
        sm.p1.f01[kl][fl] = (1.0f - feta) * ft;
        sm.p1.f11[kl][fl] = feta * ft;
      }
    }
    __syncthreads();

    if (active_g) {
      for (int kl = 0; kl < ntk; ++kl) {
        const int k = k0 + kl;
        const int itr = sm.p1.itr[kl];
        const int a = itr - 1;
        const int jt1 = sm.p1.jt[kl];
        const int jpi = (int)sm.p1.jp[kl] + itr;
        const float fp = sm.p1.fp[kl];
        const float omfp = 1.0f - fp;
        const int fl = (a == 0) ? iflav_lo : iflav_hi;

        const int je1 = sm.p1.je0[kl][fl];
        const int je2 = sm.p1.je1[kl][fl];
        const float cm0 = sm.p1.cm0[kl][fl];
        const float cm1 = sm.p1.cm1[kl][fl];
        const float f00 = sm.p1.f00[kl][fl];
        const float f10 = sm.p1.f10[kl][fl];
        const float f01 = sm.p1.f01[kl][fl];
        const float f11 = sm.p1.f11[kl][fl];

        const int pbase = (jpi - 2) * stride_p + tid;
        const int base0 = pbase + (je1 - 1) * stride_e + (jt1 - 1) * ng;
        const float t0_km = omfp * (f00 * __ldg(T.kmajor_T + base0) + f10 * __ldg(T.kmajor_T + base0 + stride_e))
                          + fp   * (f00 * __ldg(T.kmajor_T + base0 + stride_p) + f10 * __ldg(T.kmajor_T + base0 + stride_p + stride_e));
        const int base1 = pbase + (je2 - 1) * stride_e + jt1 * ng;
        const float t1_km = omfp * (f01 * __ldg(T.kmajor_T + base1) + f11 * __ldg(T.kmajor_T + base1 + stride_e))
                          + fp   * (f01 * __ldg(T.kmajor_T + base1 + stride_p) + f11 * __ldg(T.kmajor_T + base1 + stride_p + stride_e));
        float tabs = cm0 * t0_km + cm1 * t1_km;

        const int m0 = (a == 0) ? m0_lo : m0_hi;
        const int m1 = (a == 0) ? m1_lo : m1_hi;
        const int nc_a = T.ncontrib[a];
        const int e_stride_m = ntemp * nc_a;
        const float* km_a = T.kminor_T[a];
        const unsigned int* mp_a = T.minor_packed[a];
        const float pt_s = sm.p1.pt_scale[kl];
        const float vd_f = sm.p1.vd_fact[kl];
        const int t0_off = (jt1 - 1) * nc_a;
        const int t1_off = jt1 * nc_a;
        for (int jm = m0; jm < m1; ++jm) {
          const unsigned int pk = __ldg(mp_a + jm);
          const int kidx0 = (int)(pk & 0xFFFu);
          const int iflv = (int)((pk >> 12) & 0xFu);
          const int midx = (int)((pk >> 16) & 0xFu);
          float scaling = sm.p1.colgas[kl][midx];
          if (pk & (1u << 24)) {
            scaling *= pt_s;
            const int sc_idx = (int)((pk >> 20) & 0xFu);
            if (sc_idx > 0) {
              const float fsc = sm.p1.colgas[kl][sc_idx] * vd_f;
              scaling *= (pk & (1u << 25)) ? (1.0f - fsc) : fsc;
            }
          }
          const int me1 = sm.p1.je0[kl][iflv];
          const int me2 = sm.p1.je1[kl][iflv];
          const int mbase0 = (me1 - 1) * e_stride_m + t0_off + kidx0;
          const int mbase1 = (me2 - 1) * e_stride_m + t1_off + kidx0;
          const float tm =
              sm.p1.f00[kl][iflv] * __ldg(km_a + mbase0) +
              sm.p1.f10[kl][iflv] * __ldg(km_a + mbase0 + e_stride_m) +
              sm.p1.f01[kl][iflv] * __ldg(km_a + mbase1) +
              sm.p1.f11[kl][iflv] * __ldg(km_a + mbase1 + e_stride_m);
          tabs += scaling * tm;
        }

        const float* kr_a = T.krayl_T + a * stride_p;
        const int rbase0 = (je1 - 1) * stride_e + (jt1 - 1) * ng + tid;
        const int rbase1 = (je2 - 1) * stride_e + jt1 * ng + tid;
        const float kr =
            f00 * __ldg(kr_a + rbase0) +
            f10 * __ldg(kr_a + rbase0 + stride_e) +
            f01 * __ldg(kr_a + rbase1) +
            f11 * __ldg(kr_a + rbase1 + stride_e);
        const float tray = kr * (sm.p1.colgas[kl][T.idx_h2o] + sm.p1.colgas[kl][0]);
        const float tt = tabs + tray;
        const float tiny2 = 2.0f * 1.17549435e-38f;
        float s = (tt > tiny2) ? (tray / tt) : 0.0f;
        float gg = 0.0f, tv = tt;
        inc2_f(tv, s, gg, sm.p1.atau[kl][band], sm.p1.assa[kl][band], sm.p1.ag[kl][band]);
        ta[k] = tv; sa[k] = s; ga[k] = gg;
      }
    }
    __syncthreads();
  }

  float adir = 0.0f, adif = 0.0f, toa = 0.0f;
  if (active_g) {
    const float wn1 = T.band_wn[band * 2 + 0];
    const float nd = alb4[0 * (size_t)nc + i], nf = alb4[1 * (size_t)nc + i];
    const float vd = alb4[2 * (size_t)nc + i], vf = alb4[3 * (size_t)nc + i];
    if (wn1 < 12850.0f) { adir = nd; adif = nf; }
    else if (wn1 == 12850.0f) { adir = 0.5f * (nd + vd); adif = 0.5f * (nf + vf); }
    else { adir = vd; adif = vf; }
    toa = T.toa[tid];
  }

  const bool cloudy = w.cloudy_lw[i] != 0;
#if MAXLAY <= 80
  if (cloudy) {
    for (int idx = tid; idx < L * 14; idx += 128) {
      const int k = idx / 14;
      const int b = idx - k * 14;
      float ct, cs, cg;
      cloud_band_f(Cl, b, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
      float pt = 0.0f, ps = 0.0f, pg = 0.0f;
      if (A(w.cf, k) > 1.0e-12f) {
        const float rwp = A(w.rwp, k), swp = A(w.swp, k), rs = A(w.resnow, k);
        const float tau_rain = rwp * P.a0r;
        const float rs103 = 1.0315f * rs;
        const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (swp * 1.09087f * (P.a0s + P.a1s / rs103)) : 0.0f;
        const float ssa_rain = tau_rain * (1.0f - P.b0r[b]);
        const float asy_rain = ssa_rain * P.c0r[b];
        const float ssa_snow = tau_snow * (1.0f - (P.b0s[b] + P.b1s[b] * rs103));
        const float asy_snow = ssa_snow * P.c0s[b];
        const float tau_prec = rmax(1.e-12f, tau_rain + tau_snow);
        const float ssa_prec = rmax(1.e-12f, ssa_rain + ssa_snow);
        const float asy_prec = rmax(1.e-12f, asy_rain + asy_snow);
        const float asyw = asy_prec / rmax(1.e-12f, ssa_prec);
        const float ssaw = rmin(1.0f - 1.0e-6f, ssa_prec / tau_prec);
        const float za1 = asyw * asyw;
        const float za2 = ssaw * za1;
        const float omza2 = 1.0f - za2;
        pt = omza2 * tau_prec;
        ps = (ssaw - za2) / omza2;
        pg = asyw / (1.0f + asyw);
      }
      inc2_f(ct, cs, cg, pt, ps, pg);
      sm.p2.cld_tau[k][b] = ct;
      sm.p2.cld_ssa[k][b] = cs;
      sm.p2.cld_g[k][b] = cg;
    }
    __syncthreads();
  }
#endif

  // ---- SINGLE-COPY 1-or-2-pass 2-stream loop:
  //   pass 0: clear-sky (always when !cloudy, or when cloudy && clear_sky)
  //   pass 1: cloudy all-sky (only when cloudy)
  if (cloudy && !clear_sky) {
    if (tid <= L) {
      const size_t idx = (size_t)tid * nc + i;
      o.fswuc[idx] = 0.0f; o.fswdc[idx] = 0.0f;
    }
    if (tid < nbnd) o.sw_bdnc[(size_t)tid * nc + i] = 0.0f;
  }

  const int p_start = (!cloudy || clear_sky) ? 0 : 1;
  const int p_end = cloudy ? 2 : 1;
  const float min_k = 1.0e-12f;
  const float min_mu0 = 1.0e-7f;
  const float mu = rmax(min_mu0, mu0);
  const float inv_mu = 1.0f / mu;

  float Rdif[MAXLAY], Tdif[MAXLAY], sdn[MAXLAY], sup_src[MAXLAY], dir_a[MAXLAY], alb[MAXLAY];

  for (int pass = p_start; pass < p_end; ++pass) {
    if (pass == 1 && active_g) {
      // Increment (ta, sa, ga) in-place with McICA clouds
      const int words = (ng + 31) >> 5;
      const unsigned int* m = mask + (size_t)i * L * words;
      const int w_idx = tid >> 5;
      const unsigned int w_bit = 1u << (tid & 31);
      for (int k = 0; k < L; ++k) {
        if (m[k * words + w_idx] & w_bit) {
#if MAXLAY <= 80
          inc2_f(ta[k], sa[k], ga[k], sm.p2.cld_tau[k][band], sm.p2.cld_ssa[k][band], sm.p2.cld_g[k][band]);
#else
          float ct, cs, cg;
          cloud_band_f(Cl, band, A(w.lwp, k), A(w.reliq, k), A(w.iwp, k), A(w.reice, k), ct, cs, cg);
          float pt = 0.0f, ps = 0.0f, pg = 0.0f;
          if (A(w.cf, k) > 1.0e-12f) {
            const float rwp = A(w.rwp, k), swp = A(w.swp, k), rs = A(w.resnow, k);
            const float tau_rain = rwp * P.a0r;
            const float rs103 = 1.0315f * rs;
            const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (swp * 1.09087f * (P.a0s + P.a1s / rs103)) : 0.0f;
            const float ssa_rain = tau_rain * (1.0f - P.b0r[band]);
            const float asy_rain = ssa_rain * P.c0r[band];
            const float ssa_snow = tau_snow * (1.0f - (P.b0s[band] + P.b1s[band] * rs103));
            const float asy_snow = ssa_snow * P.c0s[band];
            const float tau_prec = rmax(1.e-12f, tau_rain + tau_snow);
            const float ssa_prec = rmax(1.e-12f, ssa_rain + ssa_snow);
            const float asy_prec = rmax(1.e-12f, asy_rain + asy_snow);
            const float asyw = asy_prec / rmax(1.e-12f, ssa_prec);
            const float ssaw = rmin(1.0f - 1.0e-6f, ssa_prec / tau_prec);
            const float za1 = asyw * asyw;
            const float za2 = ssaw * za1;
            const float omza2 = 1.0f - za2;
            pt = omza2 * tau_prec;
            ps = (ssaw - za2) / omza2;
            pg = asyw / (1.0f + asyw);
          }
          inc2_f(ct, cs, cg, pt, ps, pg);
          inc2_f(ta[k], sa[k], ga[k], ct, cs, cg);
#endif
        }
      }
    }

    float dir_top = 0.0f, src_top = 0.0f;
    if (active_g) {
      float inc = toa * mu0;
      dir_top = inc;
      for (int li = L - 1; li >= 0; --li) {
        const float ts = ta[li], w0 = sa[li], gs = ga[li];
        const float gamma1 = (8.0f - w0 * (5.0f + 3.0f * gs)) * 0.25f;
        const float gamma2 = 3.0f * (w0 * (1.0f - gs)) * 0.25f;
        const float g1_m_g2 = 2.0f * (1.0f - w0);
        const float g1_p_g2 = 2.0f - 0.5f * w0 * (1.0f + 3.0f * gs);
        const float k = sqrtf(rmax(g1_m_g2 * g1_p_g2, min_k));
        const float tsk = ts * k;
        const float e1 = expf(-tsk);
        const float e2 = e1 * e1;
        const float one_m_e2 = -fast_expm1f(-2.0f * tsk);
        const float RT0 = 1.0f / (k * (1.0f + e2) + gamma1 * one_m_e2);
        Rdif[li] = RT0 * gamma2 * one_m_e2;
        Tdif[li] = RT0 * 2.0f * k * e1;
        const float k_mu = k * mu;
        const float one_m_kmu = 1.0f - k_mu;
        const float one_p_kmu = 1.0f + k_mu;
        // Singularity-free: (1 - k_mu) factored out analytically from BOTH Rdir and Tdir!
        const float RT_clean = w0 * RT0 / one_p_kmu;
        const float gamma3 = (2.0f - 3.0f * mu * gs) * 0.25f;
        const float gamma4 = 1.0f - gamma3;
        const float alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
        const float alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
        const float kg3 = k * gamma3, kg4 = k * gamma4;
        const float ts_inv_mu = ts * inv_mu;
        const float Tn = expf(-ts_inv_mu);
        const float one_m_Tn = -fast_expm1f(-ts_inv_mu);
        // (e1 - Tn) / (1 - k_mu) = ts_inv_mu * (delta>=0 ? e1*phi1(-delta) : Tn*phi1(delta)), finite at k_mu==1!
        const float delta = ts_inv_mu * one_m_kmu;
        const float q_e1Tn = ts_inv_mu * ((delta >= 0.0f) ? (e1 * fast_phi1f(-delta)) : (Tn * fast_phi1f(delta)));
        float Rdir = RT_clean * ((alpha2 + kg3) * one_m_e2 + 2.0f * (kg3 - alpha2 * k_mu) * e1 * q_e1Tn);
        float Tdir = RT_clean * (2.0f * k * (gamma4 + alpha1 * mu) * q_e1Tn - (alpha1 - kg4) * one_m_e2 * Tn);
        Rdir = rmax(0.0f, rmin(Rdir, one_m_Tn));
        Tdir = rmax(0.0f, rmin(Tdir, one_m_Tn - Rdir));
        sup_src[li] = Rdir * inc;
        sdn[li] = Tdir * inc;
        inc = Tn * inc;
        dir_a[li] = inc;
      }
      const float ssrc = (mu0 > 0.0f) ? dir_a[0] * adir : 0.0f;
      float cur_alb = adif;
      float cur_src = ssrc;
      for (int k = 0; k < L; ++k) {
        const float sup_k = sup_src[k];
        alb[k] = cur_alb;
        sup_src[k] = cur_src;
        const float den_k = 1.0f / (1.0f - Rdif[k] * cur_alb);
        const float td_den = Tdif[k] * den_k;
        cur_alb = Rdif[k] + Tdif[k] * td_den * cur_alb;
        cur_src = sup_k + td_den * (cur_src + alb[k] * sdn[k]);
      }
      src_top = cur_src;
    }

    float* out_up = (pass == 0) ? o.fswuc : o.fswu;
    float* out_dn = (pass == 0) ? o.fswdc : o.fswd;
    float* out_bdn = (pass == 0) ? o.sw_bdnc : o.sw_bdn;
    const bool write_bdir = (pass == 1) || (!cloudy);

    float dn_cur = 0.0f;
    {
      float vu = warp_sum(active_g ? src_top : 0.0f);
      float vd = warp_sum(active_g ? dir_top : 0.0f);
      if (lane == 0) { sm.p2.red[warp][L] = vu; sm.p2.red_dn[warp][L] = vd; }
    }
    for (int k = L - 1; k >= 0; --k) {
      float up_k = 0.0f, dn_tot = 0.0f;
      if (active_g) {
        const float den_k = 1.0f / (1.0f - Rdif[k] * alb[k]);
        dn_cur = (Tdif[k] * dn_cur + Rdif[k] * sup_src[k] + sdn[k]) * den_k;
        up_k = dn_cur * alb[k] + sup_src[k];
        const float dk = dir_a[k];
        dn_tot = dn_cur + dk;
        if (k == 0) {
          sm.p2.surf_dn[tid] = dn_tot;
          if (write_bdir) sm.p2.surf_dir[tid] = dk;
        }
      }
      float vu = warp_sum(up_k);
      float vd = warp_sum(dn_tot);
      if (lane == 0) { sm.p2.red[warp][k] = vu; sm.p2.red_dn[warp][k] = vd; }
    }
    __syncthreads();
    if (tid <= L) {
      const float vu = sm.p2.red[0][tid] + sm.p2.red[1][tid] + sm.p2.red[2][tid] + sm.p2.red[3][tid];
      const float vd = sm.p2.red_dn[0][tid] + sm.p2.red_dn[1][tid] + sm.p2.red_dn[2][tid] + sm.p2.red_dn[3][tid];
      const size_t idx = (size_t)tid * nc + i;
      out_up[idx] = vu;
      out_dn[idx] = vd;
      if (!cloudy) { o.fswu[idx] = vu; o.fswd[idx] = vd; }
    }
    if (tid < nbnd) {
      const int s = T.band_lims[tid * 2 + 0] - 1;
      const int e = T.band_lims[tid * 2 + 1] - 1;
      float bs = 0.0f;
      for (int g0 = s; g0 <= e; ++g0) bs += sm.p2.surf_dn[g0];
      out_bdn[(size_t)tid * nc + i] = bs;
      if (!cloudy) o.sw_bdn[(size_t)tid * nc + i] = bs;
      if (write_bdir) {
        float bdir = 0.0f;
        for (int g0 = s; g0 <= e; ++g0) bdir += sm.p2.surf_dir[g0];
        o.sw_bdir[(size_t)tid * nc + i] = bdir;
      }
    }
    __syncthreads();
  }
#undef A
}

// ------------------------------------------------------------------------------------------
// 6. Pure-FP32 gfs_rad_post_fast & gfs_dcyc2t3_fast (0 .f64 ops)
// ------------------------------------------------------------------------------------------
struct PostIn {
  const float* flwu; const float* flwd; const float* fswu; const float* fswd;
  const float* fswuc; const float* fswdc;
  const float* sw_bdn; const float* sw_bdir; const float* sw_bdnc;
  const float* band_wn;
  int nbs;
};
struct PostOut {
  float* htrlw; float* htrsw;
  float* nirbm; float* nirdf; float* visbm; float* visdf; float* uvbfc; float* uvbf0;
  float* sfcdlw; float* sfculw; float* sfcdsw; float* sfcnsw; float* sfcdswc;
  float* topflw_up; float* topfsw_up; float* topfsw_dn;
};

extern "C" __global__ void gfs_rad_post_fast(const ColWork* wp, int nc, int nlay,
                                             const PostIn* Pp, const PostOut* op) {
  const ColWork w = *wp; const PostIn P = *Pp; const PostOut o = *op;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const int L = nlay;
  const float grav_over_cp = gfs_divc(9.80665f, 1004.64f);
  const bool day = w.coszen[i] >= 0.0001f;
#define A(a, k) a[(size_t)(k) * nc + i]
  for (int k = 0; k < L; ++k) {
    const float fac = grav_over_cp / (A(w.p_lev, k + 1) - A(w.p_lev, k));
    A(o.htrlw, k) = (A(P.flwu, k + 1) - A(P.flwu, k) - A(P.flwd, k + 1) + A(P.flwd, k)) * fac;
    A(o.htrsw, k) = day ? (A(P.fswu, k + 1) - A(P.fswu, k) - A(P.fswd, k + 1) + A(P.fswd, k)) * fac : 0.0f;
  }
  o.sfcdlw[i] = A(P.flwd, 0);
  o.sfculw[i] = A(P.flwu, 0);
  o.topflw_up[i] = A(P.flwu, L);
  float nb = 0.0f, nd = 0.0f, vb = 0.0f, vd = 0.0f, uvc = 0.0f, uv0 = 0.0f;
  if (day) {
    int ibd = -1, ibd_uv = -1;
    for (int b = 0; b < P.nbs; ++b) {
      if (P.band_wn[b * 2] == 12850.0f) ibd = b;
      if (P.band_wn[b * 2] == 29000.0f) ibd_uv = b;
    }
    const bool cloudy = w.cloudy_lw[i] != 0;
    for (int b = 0; b < P.nbs; ++b) {
      float fdir, fdif;
      if (cloudy) {
        fdir = P.sw_bdir[(size_t)b * nc + i];
        fdif = P.sw_bdn[(size_t)b * nc + i] - fdir;
      } else {
        fdir = P.sw_bdnc[(size_t)b * nc + i];
        fdif = 0.0f;
      }
      if (b < ibd) { nb += fdir; nd += fdif; }
      else if (b == ibd) { nb += fdir * 0.5f; nd += fdif * 0.5f; vb += fdir * 0.5f; vd += fdif * 0.5f; }
      else { vb += fdir; vd += fdif; }
    }
    uvc = cloudy ? P.sw_bdn[(size_t)ibd_uv * nc + i] : P.sw_bdnc[(size_t)ibd_uv * nc + i];
    uv0 = P.sw_bdnc[(size_t)ibd_uv * nc + i];
    o.sfcdsw[i] = A(P.fswd, 0);
    o.sfcnsw[i] = A(P.fswd, 0) - A(P.fswu, 0);
    o.sfcdswc[i] = A(P.fswdc, 0);
    o.topfsw_up[i] = A(P.fswu, L);
    o.topfsw_dn[i] = A(P.fswd, L);
  } else {
    o.sfcdsw[i] = 0.0f; o.sfcnsw[i] = 0.0f; o.sfcdswc[i] = 0.0f; o.topfsw_up[i] = 0.0f; o.topfsw_dn[i] = 0.0f;
  }
  o.nirbm[i] = nb; o.nirdf[i] = nd; o.visbm[i] = vb; o.visdf[i] = vd; o.uvbfc[i] = uvc; o.uvbf0[i] = uv0;
#undef A
}

struct DcycIn {
  const float* coszen; const float* lon; const float* lat; const float* tf; const float* tsflw; const float* sfcdlw;
  const float* tsfc_lnd; const float* tsfc_ice; const float* tsfc_wat;
  const float* emis_lnd; const float* emis_ice; const float* emis_wat;
  const int* surf;
  const float* sfcnsw; const float* sfcdsw; const float* sfcdswc;
  const float* nirbmu; const float* nirdfu; const float* visbmu; const float* visdfu;
  const float* nirbmd; const float* nirdfd; const float* visbmd; const float* visdfd;
  const float* swh; const float* hlw;
};
struct DcycOut {
  float* xcosz; float* xmu; float* adjsfcdlw; float* adjulw_lnd; float* adjulw_ice; float* adjulw_wat;
  float* adjsfcnsw; float* adjsfcdsw; float* adjsfcdswc;
  float* adjnirbmu; float* adjnirdfu; float* adjvisbmu; float* adjvisdfu;
  float* adjnirbmd; float* adjnirdfd; float* adjvisbmd; float* adjvisdfd;
  float* ten_t;
};
struct DcycCfg { float solhr, slag, sdec, cdec, deltim, fhswr, con_pi, con_sbc; int nlay; };

extern "C" __global__ void gfs_dcyc2t3_fast(int nc, const DcycIn* inp, const DcycOut* op, const DcycCfg* Cp) {
  const DcycIn in = *inp; const DcycOut o = *op; const DcycCfg C = *Cp;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;
  const float f_eps = 0.0001f, hour12 = 12.0f;
  const float f3600 = gfs_divc(1.0f, 3600.0f), f7200 = gfs_divc(1.0f, 7200.0f);
  const float tem1r = C.fhswr / C.deltim;
  int nstp = (int)roundf(tem1r); if (nstp < 6) nstp = 6;
  int nstl = (int)roundf((float)nstp / tem1r); if (nstl < 1) nstl = 1;
  const float pid12 = gfs_divc(C.con_pi, hour12);
  float sinl, cosl;
  __sincosf(in.lat[i], &sinl, &cosl);
  float xcosz;
  if (nstl == 1) {
    const float cns = pid12 * (C.solhr + C.deltim * f7200 - hour12) + C.slag;
    xcosz = C.sdec * sinl + C.cdec * cosl * __cosf(cns + in.lon[i]);
  } else if (nstl == nstp) {
    xcosz = in.coszen[i];
  } else {
    const float rstl = 1.0f / (float)nstl;
    const float solang = pid12 * (C.solhr - hour12);
    const float anginc = pid12 * C.deltim * f3600 * rstl;
    xcosz = 0.0f; int ist = 0;
    for (int it = 1; it <= nstl; ++it) {
      const float cns = solang + ((float)it - 0.5f) * anginc + C.slag;
      const float czn = C.sdec * sinl + C.cdec * cosl * __cosf(cns + in.lon[i]);
      xcosz += rmax(0.0f, czn);
      if (czn > 0.0001f) ist += 1;
    }
    if (ist > 0) xcosz /= (float)ist;
  }
  o.xcosz[i] = xcosz;
  const float tsflw_i = in.tsflw[i];
  const float t1 = (tsflw_i > 0.0f) ? (in.tf[i] / tsflw_i) : 0.0f;
  float t2 = t1 * t1;
  const float adl = in.sfcdlw[i] * t2 * t2;
  o.adjsfcdlw[i] = adl;
  const int sf = in.surf[i];
  if (sf & 1) { t2 = in.tsfc_lnd[i] * in.tsfc_lnd[i]; o.adjulw_lnd[i] = in.emis_lnd[i] * C.con_sbc * t2 * t2 + (1.0f - in.emis_lnd[i]) * adl; }
  if (sf & 2) { t2 = in.tsfc_ice[i] * in.tsfc_ice[i]; o.adjulw_ice[i] = in.emis_ice[i] * C.con_sbc * t2 * t2 + (1.0f - in.emis_ice[i]) * adl; }
  if (sf & 4) { t2 = in.tsfc_wat[i] * in.tsfc_wat[i]; o.adjulw_wat[i] = in.emis_wat[i] * C.con_sbc * t2 * t2 + (1.0f - in.emis_wat[i]) * adl; }
  const float xmu = (xcosz > f_eps && in.coszen[i] > f_eps) ? (xcosz / in.coszen[i]) : 0.0f;
  o.xmu[i] = xmu;
  o.adjsfcnsw[i] = in.sfcnsw[i] * xmu; o.adjsfcdsw[i] = in.sfcdsw[i] * xmu; o.adjsfcdswc[i] = in.sfcdswc[i] * xmu;
  o.adjnirbmu[i] = in.nirbmu[i] * xmu; o.adjnirdfu[i] = in.nirdfu[i] * xmu;
  o.adjvisbmu[i] = in.visbmu[i] * xmu; o.adjvisdfu[i] = in.visdfu[i] * xmu;
  o.adjnirbmd[i] = in.nirbmd[i] * xmu; o.adjnirdfd[i] = in.nirdfd[i] * xmu;
  o.adjvisbmd[i] = in.visbmd[i] * xmu; o.adjvisdfd[i] = in.visdfd[i] * xmu;
  for (int k = 0; k < C.nlay; ++k)
    o.ten_t[(size_t)k * nc + i] = in.swh[(size_t)k * nc + i] * xmu + in.hlw[(size_t)k * nc + i];
}


// ==========================================================================================
// binary32 RRTMGP v2: Zero-copy strided prep-once, fused MERRA-2 + direct-layout GOCART,
// CUDA-Graph-safe single-descriptor LW/SW/post pipeline, and direct-write dcyc2t3_pool_v2.
// Strictly opt-in under GPUWM_FWD_SPEED=1 / GPUWM_RRTMGP_FAST_FLOAT=1. 0 .f64 ops, A146-clean.
// ==========================================================================================

#define V2_LEVSAER 72
#define V2_NTRCAER 15
#define V2_KCM1 5
#define V2_KCM2 10
#define V2_KRHLEV 36
#define V2_NSWBND 14
#define V2_NLWBND 16
#define V2_NSWLWBD 30
#define V2_NSPC 5

struct PrepConstV2 {
  const float* tbpvs;
  float lw_tmin, lw_tmax, lw_pmin, lw_pmax;
  float radliq_lwr, radliq_upr, radice_lwr, radice_upr;
  float con_g, con_rd, con_eps, con_epsm1, con_fvirt, con_epsqs, con_ttp, con_pi;
  float alpha0, c1xpvs, c2xpvs, prsco2, resco2_tmp, hfpi;
  float ch4, n2o, o2;
  int smear, nxpvs;
};

struct PoolRadScratchV2 {
  float* p_lay; float* t_lay; float* p_lev; float* t_lev;
  float* vmr_h2o; float* vmr_o3; float* vmr_co2; float* col_dry;
  float* cf; float* lwp; float* iwp; float* rwp; float* swp;
  float* reliq; float* reice; float* resnow; float* alpha;
  float* qs_lay; float* relhum; float* dzc;
  float* coszen; float* coszdg; float* tsfg; float* tsfa; float* cldfra2d; float* de_lgth;
  int* cloudy_lw;
  short* merra_k1;
  float2* merra_w12;
  float* alw_tau;
  float* asw_tau; float* asw_ssa; float* asw_g;
  unsigned int* mlw; unsigned int* msw;
  float* flwu; float* flwd; float* fswu; float* fswd;
  float* sfcdswc;
  float* sw_bdn; float* sw_bdir; float* sw_bdnc;
};

struct PoolRadDescV2 {
  // Full-rank inputs ([L, nrank] or [L+1, nrank] or [nrank]; sfcalb is [nrank, 4])
  const float* prsl; const float* tgrs; const float* prsi;
  const float* q; const float* o3; const float* qc; const float* qi; const float* qr; const float* qs;
  const float* effc; const float* effi; const float* effs; const float* cnvw;
  const float* tsfc; const float* semis; const float* lat; const float* lon; const float* sfcalb;
  // MERRA-2 coarse grids & cached FP32 horizontal indices
  const float* aerin; const float* aer_pres;
  const int* jindx1; const int* jindx2; const int* iindx1; const int* iindx2;
  const float* ddy; const float* ddx;
  // GOCART tables (FP32)
  const float* extrhi; const float* scarhi; const float* ssarhi; const float* asyrhi;
  const float* extrhd; const float* scarhd; const float* ssarhd; const float* asyrhd;
  const float* rhlev;
  // Mesh seeds & persistent int32 cell IDs
  const int* sdlw; const int* sdsw; const int* cells_i32;
  // Monthly CO2 map [12][24]
  const float* co2map;
  // Column closed above the model top: ln p (ascending) against temperature and against ozone
  const float* lid_tlnp; const float* lid_t; const float* lid_olnp; const float* lid_o3;
  // Direct full-rank outputs (nullable when field absent in pool dict)
  float* out_htrsw; float* out_htrlw;
  float* out_sfcdlw; float* out_sfculw; float* out_sfcdsw; float* out_sfcnsw; float* out_sfcdswc;
  float* out_coszen; float* out_tsfa;
  float* out_nirbm_dn; float* out_nirdf_dn; float* out_visbm_dn; float* out_visdf_dn;
  float* out_nirbm_up; float* out_nirdf_up; float* out_visbm_up; float* out_visdf_up;
  float* out_olr;
  // Per-firing float scalars
  float tx1, tx2;
  float co2_glb_cyc, sdec, cdec, slag, solhr, anginc, pid12;
  float con_rd, rovg, con_fvirt;
  // Per-firing int scalars
  int nrank, nlay, nlat, nlon, nstp, ibd_vis, ibd_uv;
  int nmodel, lid_nt, lid_no;   // nlay - nmodel clear layers lie above the model's
};

__device__ __forceinline__ float fpvs_v2(const PrepConstV2* __restrict__ C, float t) {
  float xj = C->c1xpvs + C->c2xpvs * t;
  xj = xj < 1.0f ? 1.0f : xj;
  const float nxp = (float)C->nxpvs;
  xj = xj > nxp ? nxp : xj;
  const float lim = (float)(C->nxpvs - 1);
  const int jx = (int)(xj < lim ? xj : lim);
  const float* tb = C->tbpvs;
  const float v0 = __ldg(tb + (jx - 1));
  return v0 + (xj - (float)jx) * (__ldg(tb + jx) - v0);
}

__device__ __forceinline__ float lid_interp_v2(const float* __restrict__ x, const float* __restrict__ y, int n, float v) {
  if (v <= x[0]) return y[0];
  if (v >= x[n - 1]) return y[n - 1];
  int j = 1;
  while (v > x[j]) ++j;
  return y[j - 1] + (y[j] - y[j - 1]) * (v - x[j - 1]) / (x[j] - x[j - 1]);
}

// ------------------------------------------------------------------------------------------
// V2-1: Strided prep-once kernel (zero 21-array copy, pointer-accessed descriptors)
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_rad_prep_v2(
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    const PrepConstV2* __restrict__ C,
    int c0, int valid, int W) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= valid) return;
  const int col = c0 + i;
  const int nr = desc->nrank;
  const int L = desc->nlay;
  const int Lm = desc->nmodel;
#define S(ptr, k) (ptr)[(size_t)(k) * nr + col]
#define SH(ptr, k) S(ptr, (k) < Lm ? (k) : Lm - 1)   // the top layer's value above the model top
#define D(ptr, k) (ptr)[(size_t)(k) * W + i]

  const float eps_clamp = 1.0e-5f;
  const float lw_tmin = C->lw_tmin, lw_tmax = C->lw_tmax;
  const float lw_pmin = C->lw_pmin, lw_pmax = C->lw_pmax;
  for (int k = 0; k < Lm; ++k) {
    float t = S(desc->tgrs, k), p = S(desc->prsl, k);
    if (t <= lw_tmin) t = lw_tmin + eps_clamp;
    if (p <= lw_pmin) p = lw_pmin + eps_clamp;
    if (t >= lw_tmax) t = lw_tmax - eps_clamp;
    if (p >= lw_pmax) p = lw_pmax - eps_clamp;
    D(sc->t_lay, k) = t;
    D(sc->p_lay, k) = p;
  }
  for (int k = 0; k <= Lm; ++k) D(sc->p_lev, k) = S(desc->prsi, k);
  if (L > Lm) {
    // Clear layers, even in ln p, from the model top to the tables' lowest pressure.  Temperature and ozone take
    // the climatology's shape and meet the model's top layer.
    const float lnb = logf(S(desc->prsi, Lm));
    const float dln = (logf(lw_pmin) - lnb) / (float)(L - Lm);
    const float lnm = logf(S(desc->prsl, Lm - 1));
    const float toff = S(desc->tgrs, Lm - 1) - lid_interp_v2(desc->lid_tlnp, desc->lid_t, desc->lid_nt, lnm);
    const float ofac = S(desc->o3, Lm - 1) / rmax(1.0e-30f, lid_interp_v2(desc->lid_olnp, desc->lid_o3, desc->lid_no, lnm));
    for (int k = Lm; k < L; ++k) {
      const float ln0 = lnb + (float)(k - Lm) * dln;
      const float lnc = ln0 + 0.5f * dln;
      float t = toff + lid_interp_v2(desc->lid_tlnp, desc->lid_t, desc->lid_nt, lnc);
      if (t <= lw_tmin) t = lw_tmin + eps_clamp;
      if (t >= lw_tmax) t = lw_tmax - eps_clamp;
      D(sc->t_lay, k) = t;
      D(sc->p_lay, k) = expf(lnc);
      D(sc->p_lev, k + 1) = (k == L - 1) ? lw_pmin : expf(ln0 + dln);
      D(sc->vmr_o3, k) = ofac * lid_interp_v2(desc->lid_olnp, desc->lid_o3, desc->lid_no, lnc);
    }
  }

  // Merged t_lev + hydrostatic dzc pass (reuses logf(p_lay) & logf(p_lev)!)
  {
    const float rdog = C->con_rd / C->con_g;
    const float fvirt = C->con_fvirt;
    float t0_lev = desc->tsfc[col];
    if (t0_lev <= lw_tmin) t0_lev = lw_tmin + eps_clamp;
    if (t0_lev >= lw_tmax) t0_lev = lw_tmax - eps_clamp;
    D(sc->t_lev, 0) = t0_lev;

    float lb = logf(D(sc->p_lev, 0));
    float da_prev = logf(D(sc->p_lay, 0));
    float tl_prev = D(sc->t_lay, 0);
    float hb = 0.0f, hc_prev = 0.0f;

    // Layer 0 hydrostatic dzc
    {
      float q0 = S(desc->q, 0); if (q0 < 1.e-6f) q0 = 1.e-6f;
      const float tv0 = tl_prev * (1.0f + fvirt * q0);
      const float lt0 = logf(D(sc->p_lev, 1));
      const float dl0 = fabsf(lb - lt0);
      const float dz0 = rdog * dl0 * tv0;
      const float hb1 = hb + dz0;
      const float pfac0 = fabsf(lb - da_prev) / dl0;
      const float hc0 = hb + pfac0 * (hb1 - hb);
      D(sc->dzc, 0) = hc0;
      hc_prev = hc0; hb = hb1; lb = lt0;
    }

    for (int k = 1; k < L; ++k) {
      const float da_k = da_prev;
      const float da_k1 = logf(D(sc->p_lay, k));
      da_prev = da_k1;
      const float tu = D(sc->t_lay, k);
      const float db_k1 = (k == L - 1) ? logf(rmax(lw_pmin, D(sc->p_lev, k))) : lb;
      const float denom = da_k1 - da_k;
      float tlev_k;
      if (denom != 0.0f) {
        tlev_k = tl_prev + (tu - tl_prev) * (db_k1 - da_k) / denom;
      } else {
        const float ua_k = logf(rmax(1e-6f, SH(desc->prsl, k - 1)));
        const float ua_k1 = logf(rmax(1e-6f, SH(desc->prsl, k)));
        const float ub_k1 = logf(rmax(1e-6f, S(desc->prsi, k < Lm ? k : Lm)));
        const float udenom = ua_k1 - ua_k;
        tlev_k = (udenom != 0.0f) ? (tl_prev + (tu - tl_prev) * (ub_k1 - ua_k) / udenom) : (0.5f * (tl_prev + tu));
      }
      if (tlev_k <= lw_tmin) tlev_k = lw_tmin + eps_clamp;
      if (tlev_k >= lw_tmax) tlev_k = lw_tmax - eps_clamp;
      D(sc->t_lev, k) = tlev_k;
      tl_prev = tu;

      float qk = SH(desc->q, k); if (qk < 1.e-6f) qk = 1.e-6f;
      const float tv = tu * (1.0f + fvirt * qk);
      const float lt = logf(D(sc->p_lev, k + 1));
      const float dl = fabsf(lb - lt);
      const float dz = rdog * dl * tv;
      const float hb1 = hb + dz;
      const float pfac = fabsf(lb - da_k1) / dl;
      const float hc = hb + pfac * (hb1 - hb);
      D(sc->dzc, k) = hc - hc_prev;
      hc_prev = hc; hb = hb1; lb = lt;
    }
    float tL_lev = tl_prev;
    if (tL_lev <= lw_tmin) tL_lev = lw_tmin + eps_clamp;
    if (tL_lev >= lw_tmax) tL_lev = lw_tmax - eps_clamp;
    D(sc->t_lev, L) = tL_lev;
  }

  // Gases + humidity + CO2
  const float amdw = 1.60775783f;
  const float amdo3 = 0.60344763f;
  const float col_dry_fac = 6.1408745e18f;
  const float con_eps = C->con_eps, con_epsm1 = C->con_epsm1, con_epsqs = C->con_epsqs;
  float v2d_co2;
  const float prsco2_pa = C->prsco2 * 100.0f;
  const float co2_glb = desc->co2_glb_cyc;
  {
    const float tmp = C->resco2_tmp;
    float xlon1 = desc->lon[col];
    if (xlon1 < 0.0f) xlon1 = xlon1 + C->con_pi;
    const float xlat1 = C->hfpi - desc->lat[col];
    int ilon = (int)(xlon1 * tmp + 1.0f); if (ilon > 24) ilon = 24; if (ilon < 1) ilon = 1;
    int ilat = (int)(xlat1 * tmp + 1.0f); if (ilat > 12) ilat = 12; if (ilat < 1) ilat = 1;
    v2d_co2 = __ldg(desc->co2map + ((ilat - 1) * 24 + (ilon - 1)));
  }

  for (int k = 0; k < L; ++k) {
    const float t = D(sc->t_lay, k), p = D(sc->p_lay, k);
    float q = SH(desc->q, k); if (q < 1.e-6f) q = 1.e-6f;
    const float es = rmin(p, fpvs_v2(C, t));
    const float qs = rmax(con_epsqs, con_eps * es / (p + con_epsm1 * es));
    D(sc->qs_lay, k) = qs;
    D(sc->relhum, k) = rmax(0.0f, rmin(1.0f, rmax(con_epsqs, q) / qs));
    const float vh = (q != 1.0f) ? (q / (1.0f - q)) * amdw : 0.0f;
    D(sc->vmr_h2o, k) = vh;
    const float o3 = rmax(con_epsqs, k < Lm ? S(desc->o3, k) : D(sc->vmr_o3, k));
    D(sc->vmr_o3, k) = (o3 > 0.0f) ? o3 * amdo3 : 0.0f;
    const float dp = fabsf(D(sc->p_lev, k) - D(sc->p_lev, k + 1));
    const float fact = 1.0f / (1.0f + vh);
    const float m_air = (0.028964f + 0.018016f * vh) * fact;
    D(sc->col_dry, k) = dp * col_dry_fac * fact / m_air;
    D(sc->vmr_co2, k) = (D(sc->p_lev, k + 1) >= prsco2_pa) ? v2d_co2 : co2_glb;
  }

  sc->tsfg[i] = D(sc->t_lev, 0);
  sc->tsfa[i] = D(sc->t_lay, 0);
  {
    float sinl, cosl;
    __sincosf(desc->lat[col], &sinl, &cosl);
    const float solang = desc->pid12 * (desc->solhr - 12.0f);
    const float anginc = desc->anginc, slag = desc->slag, sdec = desc->sdec, cdec = desc->cdec;
    const float lon_c = desc->lon[col];
    const int nstp = desc->nstp;
    float cz = 0.0f; int ist = 0;
    for (int it = 1; it <= nstp; ++it) {
      const float cns = solang + ((float)it - 0.5f) * anginc + slag;
      const float czn = sdec * sinl + cdec * cosl * __cosf(cns + lon_c);
      cz = cz + rmax(0.0f, czn);
      if (czn > 0.0001f) ist = ist + 1;
    }
    sc->coszdg[i] = cz / (float)nstp;
    sc->coszen[i] = (ist > 0) ? (cz / (float)ist) : 0.0f;
  }

  const float tem1 = 1.0e5f / C->con_g;
  float cf2d = 0.0f;
  float z0 = 1.0f;
  const float dl = rmax(0.6f, 2.78f - 4.6f * fabsf(desc->lat[col] / C->con_pi));
  const float inv_dl = 0.001f / dl;
  sc->de_lgth[i] = dl;
  D(sc->alpha, 0) = 0.0f;
  const float* cnvw_ptr = desc->cnvw;
  const int smear = C->smear;
  const float con_ttp = C->con_ttp, alpha0 = C->alpha0;
  const float rl_lwr = C->radliq_lwr, rl_upr = C->radliq_upr;
  const float ri_lwr = C->radice_lwr, ri_upr = C->radice_upr;
  for (int k = 0; k < L; ++k) {
    if (k == L - 1 || k >= Lm) {
      D(sc->cf, k) = 0.0f; D(sc->lwp, k) = 0.0f; D(sc->iwp, k) = 0.0f;
      D(sc->rwp, k) = 0.0f; D(sc->swp, k) = 0.0f;
    } else {
      float c1 = S(desc->qc, k), c2 = S(desc->qi, k);
      const float c3 = S(desc->qr, k), c4 = S(desc->qs, k);
      if (smear && cnvw_ptr != nullptr) {
        const float cnvw_k = S(cnvw_ptr, k);
        const float t2 = rmin(1.0f, rmax(0.0f, (con_ttp - D(sc->t_lay, k)) * 0.05f));
        c1 = c1 + cnvw_k * (1.0f - t2);
        c2 = c2 + cnvw_k * t2;
      }
      const float dP = fabsf(D(sc->p_lev, k + 1) - D(sc->p_lev, k)) * 0.01f;
      const float tdP = tem1 * dP;
      D(sc->lwp, k) = rmax(0.0f, c1 * tdP);
      D(sc->iwp, k) = rmax(0.0f, c2 * tdP);
      D(sc->rwp, k) = rmax(0.0f, c3 * tdP);
      D(sc->swp, k) = rmax(0.0f, c4 * tdP);
      const float mr = c1 + c2 + c3 + c4;
      const float pl = D(sc->p_lay, k) * 0.01f;
      const float rh = D(sc->relhum, k), qsl = D(sc->qs_lay, k);
      const float clwt = 1.0e-6f * (pl * 0.001f);
      float f;
      if (mr > clwt) {
        if (rh > 0.99f) f = 1.0f;
        else {
          const float onemrh = rmax(1.e-10f, 1.0f - rh);
          const float t1 = alpha0 / rmin(rmax(sqrtf(onemrh * qsl), 0.0001f), 1.0f);
          const float t2 = rmax(rmin(t1 * (mr - clwt), 50.0f), 0.0f);
          const float t3 = sqrtf(sqrtf(rh));
          f = rmax(t3 * (1.0f - __expf(-t2)), 0.0f);
        }
      } else f = 0.0f;
      D(sc->cf, k) = f;
      cf2d = rmax(cf2d, f);
      z0 = rmin(z0, 1.0f - f);
    }
    if (k >= 1) D(sc->alpha, k) = __expf(-D(sc->dzc, k) * inv_dl);
    float rl = SH(desc->effc, k), ri = SH(desc->effi, k);
    if (rl < rl_lwr) rl = rl_lwr;
    if (rl > rl_upr) rl = rl_upr;
    if (ri < ri_lwr) ri = ri_lwr;
    if (ri > ri_upr) ri = ri_upr;
    D(sc->reliq, k) = rl; D(sc->reice, k) = ri; D(sc->resnow, k) = SH(desc->effs, k);
  }
  sc->cldfra2d[i] = cf2d;
  if (z0 <= 1.0e-12f) z0 = 0.0f;
  if (z0 > 1.0f - 1.0e-6f) z0 = 1.0f;
  sc->cloudy_lw[i] = ((1.0f - z0) > 1.0e-6f) ? 1 : 0;
#undef SH
#undef S
#undef D
}

// ------------------------------------------------------------------------------------------
// V2-2a: MERRA-2 coarse-pressure vertical bracketing (1 thread/col, 0 ULP exact H->time->V)
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_merra2_bracket_v2(
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    int c0, int valid, int W) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= valid) return;
  const int col = c0 + i;
  const int nlat = desc->nlat, nlon = desc->nlon;
  const size_t plane = (size_t)nlat * (size_t)nlon;
  const int nr = desc->nrank, L = desc->nmodel;
  const float tx1 = desc->tx1, tx2 = desc->tx2;
  const float DDY = desc->ddy[col], DDX = desc->ddx[col];
  const float temj = 1.0f - DDY, temi = 1.0f - DDX;
  const float w11 = temi * temj, w22 = DDX * DDY, w12 = temi * DDY, w21 = temj * DDX;
  int j1 = desc->jindx1[col] - 1, j2 = desc->jindx2[col] - 1;
  int i1 = desc->iindx1[col] - 1, i2 = desc->iindx2[col] - 1;
  j1 = j1 < 0 ? 0 : (j1 >= nlat ? nlat - 1 : j1);
  j2 = j2 < 0 ? 0 : (j2 >= nlat ? nlat - 1 : j2);
  i1 = i1 < 0 ? 0 : (i1 >= nlon ? nlon - 1 : i1);
  i2 = i2 < 0 ? 0 : (i2 >= nlon ? nlon - 1 : i2);
  const size_t o11 = (size_t)j1 * (size_t)nlon + (size_t)i1;
  const size_t o22 = (size_t)j2 * (size_t)nlon + (size_t)i2;
  const size_t o12 = (size_t)j2 * (size_t)nlon + (size_t)i1;
  const size_t o21 = (size_t)j1 * (size_t)nlon + (size_t)i2;
  const float* ap0 = desc->aer_pres;
  const float* ap1 = desc->aer_pres + (size_t)V2_LEVSAER * plane;

  float pres[V2_LEVSAER];
  bool is_mono = true;
  for (int k = 0; k < V2_LEVSAER; ++k) {
    const size_t loff = (size_t)k * plane;
    const float* p0 = ap0 + loff;
    const float* p1 = ap1 + loff;
    const float s1 = ((w11 * __ldg(p0 + o11) + w22 * __ldg(p0 + o22)) + w12 * __ldg(p0 + o12)) + w21 * __ldg(p0 + o21);
    const float s2 = ((w11 * __ldg(p1 + o11) + w22 * __ldg(p1 + o22)) + w12 * __ldg(p1 + o12)) + w21 * __ldg(p1 + o21);
    pres[k] = tx1 * s1 + tx2 * s2;
    if (k > 0 && pres[k] > pres[k - 1]) is_mono = false;
  }

  const float* prsl = desc->prsl;
  short* k1_out = sc->merra_k1;
  float2* w12_out = sc->merra_w12;
  int kcur = 0;
  for (int k = 0; k < L; ++k) {
    const float p = prsl[(size_t)k * nr + col];
    const size_t oidx = (size_t)k * (size_t)W + (size_t)i;
    if (p >= pres[0]) {
      k1_out[oidx] = (short)-1;
      w12_out[oidx] = make_float2(1.0f, 0.0f);
    } else if (p <= pres[V2_LEVSAER - 1]) {
      k1_out[oidx] = (short)-2;
      w12_out[oidx] = make_float2(1.0f, 0.0f);
    } else {
      int i1_b = 0;
      if (is_mono) {
        if (!(p <= pres[kcur] && p > pres[kcur + 1])) {
          int kk = (p > pres[kcur]) ? 0 : kcur;
          for (; kk < V2_LEVSAER - 1; ++kk) {
            if (p <= pres[kk] && p > pres[kk + 1]) { kcur = kk; break; }
          }
        }
        i1_b = kcur;
      } else {
        // Non-monotonic coarse pressure: preserve exact baseline first-match scan from k=0
        for (int kk = 0; kk < V2_LEVSAER - 1; ++kk) {
          if (p <= pres[kk] && p > pres[kk + 1]) { i1_b = kk; break; }
        }
      }
      const float tem = 1.0f / (pres[i1_b] - pres[i1_b + 1]);
      k1_out[oidx] = (short)i1_b;
      w12_out[oidx] = make_float2((p - pres[i1_b + 1]) * tem, (pres[i1_b] - p) * tem);
    }
  }
}

// ------------------------------------------------------------------------------------------
// V2-2b: Fused MERRA-2 species interp + GOCART optics (2D grid: col x lay, coalesced [b][L][W])
// Computes ONLY 14 SW (tau,ssa,g) in RRTMGP order + 16 LW (tau ONLY, 5-group sum order = 0 ULP).
// Zero T() transposes, zero B() transposes, zero discarded ext550/spcodp/aerlw_ssa/aerlw_g!
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_merra2_gocart_fused_v2(
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    int c0, int valid, int W) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int k = blockIdx.y;
  const int L = desc->nlay;
  if (i >= valid || k >= L) return;
  if (k >= desc->nmodel) {   // no aerosol above the model top
    const size_t at = (size_t)k * W + i, step = (size_t)L * W;
    for (int b = 0; b < V2_NSWBND; ++b) {
      sc->asw_tau[b * step + at] = 0.0f; sc->asw_ssa[b * step + at] = 1.0f; sc->asw_g[b * step + at] = 0.0f;
    }
    for (int b = 0; b < V2_NSWLWBD - V2_NSWBND; ++b) sc->alw_tau[b * step + at] = 0.0f;
    return;
  }

  const int col = c0 + i;
  const int nr = desc->nrank;
  const int idx_w = k * W + i;

  // 1. Layer density & thickness (exact gfs_radiation_inputs.cu formula using raw q for tv)
  const float prsi_k = sc->p_lev[idx_w] * 0.01f;
  const float prsl_k = sc->p_lay[idx_w] * 0.01f;
  const float prsln_k = logf(prsi_k);
  const float prsln_k1 = (k + 1 < L)
      ? logf(sc->p_lev[(k + 1) * W + i] * 0.01f)
      : logf(sc->p_lay[(L - 1) * W + i] * 0.01f);
  const float q_raw = desc->q[(size_t)k * nr + col];
  const float tv = sc->t_lay[idx_w] * (1.0f + desc->con_fvirt * q_raw);
  float dz = (desc->rovg * (prsln_k - prsln_k1)) * tv;
  if (k == L - 1) dz = 2.0f * dz;
  const float dz1 = 1000.0f * dz;
  const float plv = 100.0f * prsl_k;
  const float rho = plv / (desc->con_rd * tv);

  // 2. On-the-fly MERRA-2 15-species interpolation (exact H-then-time-then-V association)
  float cm_arr[V2_NTRCAER];
  {
    const int nlat = desc->nlat, nlon = desc->nlon;
    const size_t plane = (size_t)nlat * nlon;
    const size_t sp_stride = (size_t)V2_LEVSAER * plane;
    const size_t m_stride = (size_t)V2_NTRCAER * sp_stride;
    const float tx1 = desc->tx1, tx2 = desc->tx2;
    const float DDY = desc->ddy[col], DDX = desc->ddx[col];
    const float temj = 1.0f - DDY, temi = 1.0f - DDX;
    const float w11 = temi * temj, w22 = DDX * DDY, w12 = temi * DDY, w21 = temj * DDX;
    int j1 = desc->jindx1[col] - 1, j2 = desc->jindx2[col] - 1;
    int i1 = desc->iindx1[col] - 1, i2 = desc->iindx2[col] - 1;
    j1 = j1 < 0 ? 0 : (j1 >= nlat ? nlat - 1 : j1);
    j2 = j2 < 0 ? 0 : (j2 >= nlat ? nlat - 1 : j2);
    i1 = i1 < 0 ? 0 : (i1 >= nlon ? nlon - 1 : i1);
    i2 = i2 < 0 ? 0 : (i2 >= nlon ? nlon - 1 : i2);
    const size_t o11 = (size_t)j1 * nlon + i1;
    const size_t o22 = (size_t)j2 * nlon + i2;
    const size_t o12 = (size_t)j2 * nlon + i1;
    const size_t o21 = (size_t)j1 * nlon + i2;
    const short k1 = sc->merra_k1[idx_w];
    const float* aerin0 = desc->aerin;
    const float* aerin1 = desc->aerin + m_stride;

    if (k1 < 0) {
      const size_t lev_off = (k1 == -1) ? 0 : ((size_t)(V2_LEVSAER - 1) * plane);
      #pragma unroll
      for (int m = 0; m < V2_NTRCAER; ++m) {
        const size_t base = (size_t)m * sp_stride + lev_off;
        const float* a0 = aerin0 + base;
        const float* a1 = aerin1 + base;
        const float s1 = ((w11 * __ldg(a0 + o11) + w22 * __ldg(a0 + o22)) + w12 * __ldg(a0 + o12)) + w21 * __ldg(a0 + o21);
        const float s2 = ((w11 * __ldg(a1 + o11) + w22 * __ldg(a1 + o22)) + w12 * __ldg(a1 + o12)) + w21 * __ldg(a1 + o21);
        const float v = tx1 * s1 + tx2 * s2;
        cm_arr[m] = rmax(v * rho, 0.0f) * dz1;
      }
    } else {
      const float2 ww = sc->merra_w12[idx_w];
      const float tem1 = ww.x, tem2 = ww.y;
      const size_t lev_off1 = (size_t)k1 * plane;
      const size_t lev_off2 = (size_t)(k1 + 1) * plane;
      #pragma unroll
      for (int m = 0; m < V2_NTRCAER; ++m) {
        const size_t mb = (size_t)m * sp_stride;
        const float* a0_1 = aerin0 + mb + lev_off1;
        const float* a1_1 = aerin1 + mb + lev_off1;
        const float s1_1 = ((w11 * __ldg(a0_1 + o11) + w22 * __ldg(a0_1 + o22)) + w12 * __ldg(a0_1 + o12)) + w21 * __ldg(a0_1 + o21);
        const float s2_1 = ((w11 * __ldg(a1_1 + o11) + w22 * __ldg(a1_1 + o22)) + w12 * __ldg(a1_1 + o12)) + w21 * __ldg(a1_1 + o21);
        const float v1 = tx1 * s1_1 + tx2 * s2_1;

        const float* a0_2 = aerin0 + mb + lev_off2;
        const float* a1_2 = aerin1 + mb + lev_off2;
        const float s1_2 = ((w11 * __ldg(a0_2 + o11) + w22 * __ldg(a0_2 + o22)) + w12 * __ldg(a0_2 + o12)) + w21 * __ldg(a0_2 + o21);
        const float s2_2 = ((w11 * __ldg(a1_2 + o11) + w22 * __ldg(a1_2 + o22)) + w12 * __ldg(a1_2 + o12)) + w21 * __ldg(a1_2 + o21);
        const float v2 = tx1 * s1_2 + tx2 * s2_2;

        const float v = v1 * tem1 + v2 * tem2;
        cm_arr[m] = rmax(v * rho, 0.0f) * dz1;
      }
    }
  }

  // 3. RH bracket lookup (exact rhlev[] match)
  const float rh1 = sc->relhum[idx_w];
  const float* rhlev = desc->rhlev;
  int ih2 = 1;
  while (rh1 > __ldg(rhlev + (ih2 - 1))) { ih2 = ih2 + 1; if (ih2 > V2_KRHLEV) break; }
  int ih1 = (ih2 - 1 > 1) ? (ih2 - 1) : 1;
  ih2 = (ih2 < V2_KRHLEV) ? ih2 : V2_KRHLEV;
  const float rlo = __ldg(rhlev + (ih1 - 1));
  const float rhi = __ldg(rhlev + (ih2 - 1));
  const float rdrh = (ih1 == ih2) ? 0.0f : ((rh1 - rlo) / (rhi - rlo));
  ih1 -= 1; ih2 -= 1;

  const float* extrhi = desc->extrhi;
  const float* scarhi = desc->scarhi;
  const float* ssarhi = desc->ssarhi;
  const float* asyrhi = desc->asyrhi;
  const float* extrhd = desc->extrhd;
  const float* scarhd = desc->scarhd;
  const float* ssarhd = desc->ssarhd;
  const float* asyrhd = desc->asyrhd;
  const size_t stride_b = (size_t)L * (size_t)W;
  const size_t idx_w_sz = (size_t)idx_w;
  const int num_radius[5] = {5, 5, 1, 2, 2};
  const int radius_lower[5] = {1, 6, 11, 12, 14};

  // 4a. 14 SW bands (full tau, ssa, g in RRTMGP band order, coalesced [jb][L][W] store)
  float* asw_tau = sc->asw_tau;
  float* asw_ssa = sc->asw_ssa;
  float* asw_g = sc->asw_g;
  for (int ib = 0; ib < V2_NSWBND; ++ib) {
    float sum_tau = 0.0f, sum_ssa = 0.0f, sum_asy = 0.0f;
    {
      float ext1 = 0.0f, sca1 = 0.0f, ssa1 = 0.0f, asy1 = 0.0f;
      #pragma unroll
      for (int m = 0; m < V2_KCM1; ++m) {
        const float cm = cm_arr[m];
        const int tidx = m * V2_NSWLWBD + ib;
        const float e = __ldg(extrhi + tidx);
        const float s = __ldg(scarhi + tidx);
        ext1 += cm * e;
        sca1 += cm * s;
        ssa1 += (cm * e) * __ldg(ssarhi + tidx);
        asy1 += (cm * s) * __ldg(asyrhi + tidx);
      }
      const float tau = ext1;
      const float ssa = (ext1 > 0.0f) ? rmin(1.0f, ssa1 / ext1) : 0.0f;
      const float asy = (sca1 > 0.0f) ? rmin(1.0f, asy1 / sca1) : 0.0f;
      sum_tau += tau;
      const float ts = tau * ssa;
      sum_ssa += ts;
      sum_asy += ts * asy;
    }
    for (int ntrc = 1; ntrc < V2_NSPC; ++ntrc) {
      float ext1 = 0.0f, sca1 = 0.0f, ssa1 = 0.0f, asy1 = 0.0f;
      const int nr_b = num_radius[ntrc];
      const int rl_b = radius_lower[ntrc];
      for (int nbin = 1; nbin <= nr_b; ++nbin) {
        const int m1 = rl_b + nbin - 1;
        const int m = m1 - 5;
        const float cm = cm_arr[m1 - 1];
        const int b = (ib * V2_KCM2 + (m - 1)) * V2_KRHLEV;
        const float e1 = __ldg(extrhd + b + ih1), e2 = __ldg(extrhd + b + ih2);
        const float sc1 = __ldg(scarhd + b + ih1), sc2 = __ldg(scarhd + b + ih2);
        const float ss1 = __ldg(ssarhd + b + ih1), ss2 = __ldg(ssarhd + b + ih2);
        const float as1 = __ldg(asyrhd + b + ih1), as2 = __ldg(asyrhd + b + ih2);
        const float ext01 = e1 + rdrh * (e2 - e1);
        const float sca01 = sc1 + rdrh * (sc2 - sc1);
        const float ssa01 = ss1 + rdrh * (ss2 - ss1);
        const float asy01 = as1 + rdrh * (as2 - as1);
        ext1 += cm * ext01;
        sca1 += cm * sca01;
        ssa1 += (cm * ext01) * ssa01;
        asy1 += (cm * sca01) * asy01;
      }
      const float tau = ext1;
      const float ssa = (ext1 > 0.0f) ? rmin(1.0f, ssa1 / ext1) : 0.0f;
      const float asy = (sca1 > 0.0f) ? rmin(1.0f, asy1 / sca1) : 0.0f;
      sum_tau += tau;
      const float ts = tau * ssa;
      sum_ssa += ts;
      sum_asy += ts * asy;
    }
    const float ssaae = (sum_tau > 0.0f) ? (sum_ssa / sum_tau) : 1.0f;
    const float asyae = (sum_ssa > 0.0f) ? (sum_asy / sum_ssa) : 0.0f;
    const int jb = (ib == V2_NSWBND - 1) ? 0 : (ib + 1);
    const size_t oidx = (size_t)jb * stride_b + idx_w_sz;
    asw_tau[oidx] = sum_tau;
    asw_ssa[oidx] = ssaae;
    asw_g[oidx] = asyae;
  }

  // 4b. 16 LW bands (EXTINCTION TAU ONLY! Preserves exact 5-group sum order -> 0 ULP!)
  float* alw_tau = sc->alw_tau;
  for (int ib = V2_NSWBND; ib < V2_NSWLWBD; ++ib) {
    float sum_tau = 0.0f;
    {
      float ext1 = 0.0f;
      #pragma unroll
      for (int m = 0; m < V2_KCM1; ++m) {
        ext1 += cm_arr[m] * __ldg(extrhi + (m * V2_NSWLWBD + ib));
      }
      sum_tau += ext1;
    }
    for (int ntrc = 1; ntrc < V2_NSPC; ++ntrc) {
      float ext1 = 0.0f;
      const int nr_b = num_radius[ntrc];
      const int rl_b = radius_lower[ntrc];
      for (int nbin = 1; nbin <= nr_b; ++nbin) {
        const int m1 = rl_b + nbin - 1;
        const int m = m1 - 5;
        const int b = (ib * V2_KCM2 + (m - 1)) * V2_KRHLEV;
        const float e1 = __ldg(extrhd + b + ih1), e2 = __ldg(extrhd + b + ih2);
        const float ext01 = e1 + rdrh * (e2 - e1);
        ext1 += cm_arr[m1 - 1] * ext01;
      }
      sum_tau += ext1;
    }
    alw_tau[(size_t)(ib - V2_NSWBND) * stride_b + idx_w_sz] = sum_tau;
  }
}

// ------------------------------------------------------------------------------------------
// V2-3: Warp-cooperative McICA mask with in-kernel seed gather & activity check (0 allocs)
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_rad_mask_v2(
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    const unsigned int* __restrict__ mt_pow,
    int c0, int valid, int W, int ngpt, int is_sw) {
  __shared__ unsigned int s_mt[4 * MT_N];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int i = blockIdx.x * 4 + warp;
  if (i >= valid) return;

  const bool act = is_sw
      ? ((sc->cloudy_lw[i] != 0) && (sc->coszen[i] >= 0.0001f))
      : (sc->cloudy_lw[i] != 0);
  if (!act) return; // v2 LW/SW solvers never read masks on inactive columns!

  const int nlay = desc->nlay;
  const int words = (ngpt + 31) >> 5;
  unsigned int* mask_base = is_sw ? sc->msw : sc->mlw;
  unsigned int* m = mask_base + (size_t)i * nlay * words;
  const int total_w = nlay * words;
  for (int w = lane; w < total_w; w += 32) m[w] = 0u;

  const float* cf = sc->cf;
  int fst = nlay, lst = -1;
  for (int k0 = 0; k0 < nlay; k0 += 32) {
    const int k = k0 + lane;
    const bool has = (k < nlay) && (cf[(size_t)k * W + i] > 0.0f);
    const unsigned int b = __ballot_sync(0xffffffffu, has);
    if (b) {
      const int lo = k0 + __ffs(b) - 1;
      const int hi = k0 + 31 - __clz(b);
      if (lo < fst) fst = lo;
      if (hi > lst) lst = hi;
    }
  }
  if (lst < 0) return;

  unsigned int* mt = s_mt + warp * MT_N;
  const int gcell = desc->cells_i32[c0 + i];
  const int seed_raw = is_sw ? desc->sdsw[gcell] : desc->sdlw[gcell];
  const unsigned int s0 = (unsigned int)(seed_raw == 0 ? 4357 : seed_raw);
  for (int idx = lane; idx < MT_N; idx += 32) {
    mt[idx] = s0 * __ldg(mt_pow + idx);
  }
  __syncwarp();

  int mti = MT_N;
  float prev[4];
  const float inv_u32 = 2.3283064370807974e-10f;
  const float* alpha = sc->alpha;

  for (int k = 0; k <= lst; ++k) {
    float cur[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int rem_in_layer = ngpt - r * 32;
      if (rem_in_layer <= 0) break;
      const int take = rem_in_layer < 32 ? rem_in_layer : 32;
      if (mti + take <= MT_N) {
        if (lane < take) {
          cur[r] = __uint2float_rn(mt_temper(mt[mti + lane])) * inv_u32;
        }
        mti += take;
      } else {
        const int first_part = MT_N - mti;
        unsigned int y = 0u;
        if (lane < first_part) y = mt_temper(mt[mti + lane]);
        __syncwarp();
        mt_twist_warp(mt, lane);
        const int second_part = take - first_part;
        if (lane >= first_part && lane < take) {
          y = mt_temper(mt[lane - first_part]);
        }
        mti = second_part;
        if (lane < take) cur[r] = __uint2float_rn(y) * inv_u32;
      }
    }
    if (k >= fst) {
      const float thr = 1.0f - cf[(size_t)k * W + i];
      const float rho = (k > fst) ? alpha[(size_t)(k - 1) * W + i] : 0.0f;
      #pragma unroll
      for (int r = 0; r < 4; ++r) {
        if (r >= words) break;
        const int g = r * 32 + lane;
        bool c = false;
        if (g < ngpt) {
          if (k == fst) c = (cur[r] > thr);
          else          c = (cur[r] <= rho) ? (prev[r] > thr) : (cur[r] > thr);
        }
        const unsigned int wbits = __ballot_sync(0xffffffffu, c);
        if (lane == 0) m[k * words + r] = wbits;
      }
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) prev[r] = cur[r];
  }
}

// ------------------------------------------------------------------------------------------
// V2-4: Longwave fast pool kernel (all-sky only, pointer-accessed descriptors,
// precomputed vmr_ratio, pf_arr->cn_a in-place reuse, cached clear-col sweep -> 0 spills)
// ------------------------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 6)
void gfs_rad_lw_v2(
    const GasTabFast* __restrict__ Tp,
    const CldTabFast* __restrict__ Clp,
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    const int* __restrict__ gas_src,
    const GasVmr* __restrict__ Vp,
    int c0, int valid, int W) {
  const int i = blockIdx.x;
  const int tid = threadIdx.x;
  if (i >= valid) return;
  const int L = desc->nlay;
  const int ng = Tp->ngpt;
  const int band = Tp->gpt_band[tid];
  const int gptS = Tp->band_lims[band * 2 + 0];
  const int iflav_lo = Tp->gpoint_flavor[(gptS - 1) * 2 + 0] - 1;
  const int iflav_hi = Tp->gpoint_flavor[(gptS - 1) * 2 + 1] - 1;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ union {
    struct {
      float colgas[TILE_K][7];
      float ft[TILE_K], fp[TILE_K], pt_scale[TILE_K], vd_fact[TILE_K];
      unsigned char jt[TILE_K], jp[TILE_K], itr[TILE_K];
      unsigned char je0[TILE_K][MAX_FLAV], je1[TILE_K][MAX_FLAV];
      float cm0[TILE_K][MAX_FLAV], cm1[TILE_K][MAX_FLAV];
      float f00[TILE_K][MAX_FLAV], f10[TILE_K][MAX_FLAV], f01[TILE_K][MAX_FLAV], f11[TILE_K][MAX_FLAV];
      float aer[TILE_K][16];
    } p1;
    struct {
#if MAXLAY <= 80
      float plk_lay[MAXLAY][16];
      float plk_lev[MAXLAY + 1][16];
      float cld_tau[MAXLAY][16];
      float cld_ts[MAXLAY][16];
      float cld_wb[MAXLAY][16];
#endif
      float plk_sfc[16];
      float red[4][MAXLAY + 1];
    } p2;
  } sm;

  float pf_arr[MAXLAY];
  float taucl[MAXLAY];

  const int ntemp = Tp->ntemp;
  const int neta = Tp->neta;
  const int nflav = Tp->nflav;
  const int stride_e = ntemp * ng;
  const int stride_p = neta * ntemp * ng;
  const int m0_lo = Tp->minor_gstart[0][tid], m1_lo = Tp->minor_gstart[0][tid + 1];
  const int m0_hi = Tp->minor_gstart[1][tid], m1_hi = Tp->minor_gstart[1][tid + 1];

#define A(ptr, k) (ptr)[(size_t)(k) * W + i]

  // ---- PHASE 1: Tiled gas optics + Planck fraction
  for (int k0 = 0; k0 < L; k0 += TILE_K) {
    const int ntk = (L - k0 < TILE_K) ? (L - k0) : TILE_K;
    if (tid < ntk) {
      const int k = k0 + tid;
      const float p = A(sc->p_lay, k);
      const float t = A(sc->t_lay, k);
      const float cd = A(sc->col_dry, k);
      sm.p1.colgas[tid][0] = cd;
      const int ngas = Tp->ngas;
      for (int j = 1; j <= ngas; ++j) {
        float v;
        switch (gas_src[j - 1]) {
          case 0: v = A(sc->vmr_h2o, k); break;
          case 1: v = A(sc->vmr_co2, k); break;
          case 2: v = A(sc->vmr_o3, k); break;
          case 3: v = Vp->n2o; break;
          case 4: v = Vp->ch4; break;
          default: v = Vp->o2; break;
        }
        sm.p1.colgas[tid][j] = v * cd;
      }
      const float inv_dt = Tp->inv_temp_ref_delta;
      const int jt_ = (int)((t - (Tp->temp_ref_min - Tp->temp_ref_delta)) * inv_dt);
      int jt = jt_ < 1 ? 1 : jt_;
      if (jt > ntemp - 1) jt = ntemp - 1;
      sm.p1.jt[tid] = (unsigned char)jt;
      sm.p1.ft[tid] = rmin(1.0f, rmax(0.0f, (t - Tp->temp_ref[jt - 1]) * inv_dt));
      const float locpress = 1.0f + (logf(p) - Tp->press_ref_log[0]) * Tp->inv_press_ref_log_delta;
      float ja = truncf(locpress);
      if (ja < 1.0f) ja = 1.0f;
      if (ja > (float)(Tp->npres - 1)) ja = (float)(Tp->npres - 1);
      sm.p1.jp[tid] = (unsigned char)((int)ja);
      sm.p1.fp[tid] = locpress - ja;
      sm.p1.itr[tid] = (unsigned char)((p > Tp->press_ref_trop) ? 1 : 2);
      sm.p1.pt_scale[tid] = (0.01f * p) / t;
      const float vf = (cd > 0.0f) ? (1.0f / cd) : 0.0f;
      sm.p1.vd_fact[tid] = vf / (1.0f + sm.p1.colgas[tid][Tp->idx_h2o] * vf);
    }
    for (int idx = tid; idx < ntk * 16; idx += 128) {
      const int kl = idx >> 4;
      const int b = idx & 15;
      sm.p1.aer[kl][b] = sc->alw_tau[((size_t)b * L + (k0 + kl)) * W + i];
    }
    __syncthreads();

    const int* flv_tab = Tp->flavor;
    const float* vr_tab = Tp->vmr_ratio;
    for (int idx = tid; idx < ntk * nflav; idx += 128) {
      const int kl = idx / nflav;
      const int fl = idx - kl * nflav;
      const int itr = sm.p1.itr[kl];
      const int jt1 = sm.p1.jt[kl];
      const float ft = sm.p1.ft[kl];
      const int ig1 = flv_tab[fl * 2 + 0];
      const int ig2 = flv_tab[fl * 2 + 1];
      const float cg1 = sm.p1.colgas[kl][ig1];
      const float cg2 = sm.p1.colgas[kl][ig2];
      const int a = itr - 1;
      {
        const float ratio = __ldg(vr_tab + (((jt1 - 1) * nflav + fl) * 2 + a));
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm0[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = rmin((float)(neta - 1), rmax(0.0f, eta * (float)(neta - 1)));
        int je = (int)loceta + 1;
        float feta = loceta - truncf(loceta);
        if (je > neta - 1) { je = neta - 1; feta = 1.0f; }
        sm.p1.je0[kl][fl] = (unsigned char)je;
        const float ftt = 1.0f - ft;
        sm.p1.f00[kl][fl] = (1.0f - feta) * ftt;
        sm.p1.f10[kl][fl] = feta * ftt;
      }
      {
        const float ratio = __ldg(vr_tab + ((jt1 * nflav + fl) * 2 + a));
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm1[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = rmin((float)(neta - 1), rmax(0.0f, eta * (float)(neta - 1)));
        int je = (int)loceta + 1;
        float feta = loceta - truncf(loceta);
        if (je > neta - 1) { je = neta - 1; feta = 1.0f; }
        sm.p1.je1[kl][fl] = (unsigned char)je;
        sm.p1.f01[kl][fl] = (1.0f - feta) * ft;
        sm.p1.f11[kl][fl] = feta * ft;
      }
    }
    __syncthreads();

    const float2* km_pf = Tp->kmaj_pfrac_T;
    for (int kl = 0; kl < ntk; ++kl) {
      const int k = k0 + kl;
      const int itr = sm.p1.itr[kl];
      const int a = itr - 1;
      const int jt1 = sm.p1.jt[kl];
      const int jpi = (int)sm.p1.jp[kl] + itr;
      const float fp = sm.p1.fp[kl];
      const float omfp = 1.0f - fp;
      const int fl = (a == 0) ? iflav_lo : iflav_hi;

      const int je1 = sm.p1.je0[kl][fl];
      const int je2 = sm.p1.je1[kl][fl];
      const float cm0 = sm.p1.cm0[kl][fl];
      const float cm1 = sm.p1.cm1[kl][fl];
      const float f00 = sm.p1.f00[kl][fl];
      const float f10 = sm.p1.f10[kl][fl];
      const float f01 = sm.p1.f01[kl][fl];
      const float f11 = sm.p1.f11[kl][fl];

      const int pbase = (jpi - 2) * stride_p + tid;
      const int base0 = pbase + (je1 - 1) * stride_e + (jt1 - 1) * ng;
      const float2 v00 = __ldg(km_pf + base0);
      const float2 v10 = __ldg(km_pf + base0 + stride_e);
      const float2 v01 = __ldg(km_pf + base0 + stride_p);
      const float2 v11 = __ldg(km_pf + base0 + stride_p + stride_e);

      const int base1 = pbase + (je2 - 1) * stride_e + jt1 * ng;
      const float2 w00 = __ldg(km_pf + base1);
      const float2 w10 = __ldg(km_pf + base1 + stride_e);
      const float2 w01 = __ldg(km_pf + base1 + stride_p);
      const float2 w11 = __ldg(km_pf + base1 + stride_p + stride_e);

      const float t0_km = omfp * (f00 * v00.x + f10 * v10.x) + fp * (f00 * v01.x + f10 * v11.x);
      const float t1_km = omfp * (f01 * w00.x + f11 * w10.x) + fp * (f01 * w01.x + f11 * w11.x);
      float tau = cm0 * t0_km + cm1 * t1_km;

      const float t0_pf = omfp * (f00 * v00.y + f10 * v10.y) + fp * (f00 * v01.y + f10 * v11.y);
      const float t1_pf = omfp * (f01 * w00.y + f11 * w10.y) + fp * (f01 * w01.y + f11 * w11.y);
      pf_arr[k] = t0_pf + t1_pf;

      const int m0 = (a == 0) ? m0_lo : m0_hi;
      const int m1 = (a == 0) ? m1_lo : m1_hi;
      const int nc_a = Tp->ncontrib[a];
      const int e_stride_m = ntemp * nc_a;
      const float* km_a = Tp->kminor_T[a];
      const unsigned int* mp_a = Tp->minor_packed[a];
      const float pt_s = sm.p1.pt_scale[kl];
      const float vd_f = sm.p1.vd_fact[kl];
      const int t0_off = (jt1 - 1) * nc_a;
      const int t1_off = jt1 * nc_a;
      for (int jm = m0; jm < m1; ++jm) {
        const unsigned int pk = __ldg(mp_a + jm);
        const int kidx0 = (int)(pk & 0xFFFu);
        const int iflv = (int)((pk >> 12) & 0xFu);
        const int midx = (int)((pk >> 16) & 0xFu);
        float scaling = sm.p1.colgas[kl][midx];
        if (pk & (1u << 24)) {
          scaling *= pt_s;
          const int sc_idx = (int)((pk >> 20) & 0xFu);
          if (sc_idx > 0) {
            const float fsc = sm.p1.colgas[kl][sc_idx] * vd_f;
            scaling *= (pk & (1u << 25)) ? (1.0f - fsc) : fsc;
          }
        }
        const int me1 = sm.p1.je0[kl][iflv];
        const int me2 = sm.p1.je1[kl][iflv];
        const int mbase0 = (me1 - 1) * e_stride_m + t0_off + kidx0;
        const int mbase1 = (me2 - 1) * e_stride_m + t1_off + kidx0;
        const float tm =
            sm.p1.f00[kl][iflv] * __ldg(km_a + mbase0) +
            sm.p1.f10[kl][iflv] * __ldg(km_a + mbase0 + e_stride_m) +
            sm.p1.f01[kl][iflv] * __ldg(km_a + mbase1) +
            sm.p1.f11[kl][iflv] * __ldg(km_a + mbase1 + e_stride_m);
        tau += scaling * tm;
      }
      taucl[k] = tau + sm.p1.aer[kl][band];
    }
    __syncthreads();
  }

  // ---- PHASE 2: Cooperative Planck + Cloud optics + All-sky RTE
  const bool cloudy = sc->cloudy_lw[i] != 0;
  if (tid < 16) {
    sm.p2.plk_sfc[tid] = planck_band_f(*Tp, tid, sc->tsfg[i]);
  }
#if MAXLAY <= 80
  for (int idx = tid; idx < L * 16; idx += 128) {
    const int k = idx >> 4;
    const int b = idx & 15;
    sm.p2.plk_lay[k][b] = planck_band_f(*Tp, b, A(sc->t_lay, k));
  }
  for (int idx = tid; idx < (L + 1) * 16; idx += 128) {
    const int k = idx >> 4;
    const int b = idx & 15;
    sm.p2.plk_lev[k][b] = planck_band_f(*Tp, b, A(sc->t_lev, k));
  }
  if (cloudy) {
    const CldTabFast Cl = *Clp;
    for (int idx = tid; idx < L * 16; idx += 128) {
      const int k = idx >> 4;
      const int b = idx & 15;
      float ct, cs, cg;
      cloud_band_f(Cl, b, A(sc->lwp, k), A(sc->reliq, k), A(sc->iwp, k), A(sc->reice, k), ct, cs, cg);
      float ptau = 0.0f;
      if (A(sc->cf, k) > 1.0e-6f) {
        const float tau_rain = 0.33e-3f * A(sc->rwp, k);
        const float swp = A(sc->swp, k), rs = A(sc->resnow, k);
        const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (1.58634f * swp / rs) : 0.0f;
        ptau = tau_rain + tau_snow;
      }
      inc2_f(ct, cs, cg, ptau, 0.0f, 0.0f);
      sm.p2.cld_tau[k][b] = ct;
      const float cts = ct * cs;
      sm.p2.cld_ts[k][b] = cts;
      sm.p2.cld_wb[k][b] = cts * (1.0f - cg) * 0.5f;
    }
  }
#endif
  __syncthreads();

  float emis = desc->semis[c0 + i];
  if (!(emis > 1.0e-6f && emis <= 1.0f)) emis = 1.0f;
  const float salb = 1.0f - emis;
  const float sfc_src = pf_arr[0] * sm.p2.plk_sfc[band];
  const float thr = 0.018581361f;
  const float D_all = 1.6402184995632808f;

#if MAXLAY <= 80
  #define PLK_LAY(k) sm.p2.plk_lay[k][band]
  #define PLK_LEV(k) sm.p2.plk_lev[k][band]
#else
  #define PLK_LAY(k) planck_band_f(*Tp, band, A(sc->t_lay, k))
  #define PLK_LEV(k) planck_band_f(*Tp, band, A(sc->t_lev, k))
#endif

  // Shared local buffer across clear & cloudy branches:
  // Cloudy uses: pf_arr (overwritten with cn_a!), taucl (overwritten with tr!), sup_a, sdn_a, rdn_rup.
  // Clear uses: taucl (overwritten with tr!) and sup_a (cached upward source!) -> halves expf/div/sqrtf!
  float sup_a[MAXLAY];

  if (!cloudy) {
    float rdn = 0.0f;
    if (lane == 0) sm.p2.red[warp][L] = 0.0f;
    float pf_cur = pf_arr[L - 1];
    float lev_hi = pf_cur * PLK_LEV(L);
    for (int k = L - 1; k >= 0; --k) {
      const float pf_prev = (k > 0) ? pf_arr[k - 1] : pf_cur;
      const float lev_lo = (k == 0) ? (pf_cur * PLK_LEV(0)) : (sqrtf(pf_prev * pf_cur) * PLK_LEV(k));
      const float lsrc_k = pf_cur * PLK_LAY(k);
      const float tl = taucl[k] * D_all;
      const float x = __expf(-tl);
      const float fact = (tl > thr) ? ((1.0f - x) / tl - x) : (tl * (0.5f + tl * (-0.333333343f + tl * 0.125f)));
      const float sdn = (1.0f - x) * lev_lo + 2.0f * fact * (lsrc_k - lev_lo);
      taucl[k] = x;
      sup_a[k] = (1.0f - x) * lev_hi + 2.0f * fact * (lsrc_k - lev_hi);
      rdn = x * rdn + sdn;
      const float v = warp_sum(rdn);
      if (lane == 0) sm.p2.red[warp][k] = v;
      lev_hi = lev_lo;
      pf_cur = pf_prev;
    }
    __syncthreads();
    for (int lev = tid; lev <= L; lev += 128) {
      sc->flwd[(size_t)lev * W + i] = R_PI * (sm.p2.red[0][lev] + sm.p2.red[1][lev] + sm.p2.red[2][lev] + sm.p2.red[3][lev]);
    }
    __syncthreads();

    float rup = rdn * salb + emis * sfc_src;
    {
      const float v = warp_sum(rup);
      if (lane == 0) sm.p2.red[warp][0] = v;
    }
    for (int k = 0; k < L; ++k) {
      rup = taucl[k] * rup + sup_a[k];
      const float v = warp_sum(rup);
      if (lane == 0) sm.p2.red[warp][k + 1] = v;
    }
    __syncthreads();
    for (int lev = tid; lev <= L; lev += 128) {
      sc->flwu[(size_t)lev * W + i] = R_PI * (sm.p2.red[0][lev] + sm.p2.red[1][lev] + sm.p2.red[2][lev] + sm.p2.red[3][lev]);
    }
  } else {
    const int words = (ng + 31) >> 5;
    const unsigned int* m = sc->mlw + (size_t)i * L * words;
    const int w_idx = tid >> 5;
    const unsigned int w_bit = 1u << (tid & 31);
    float sdn_a[MAXLAY], rdn_rup[MAXLAY + 1];

    float pf_lo = pf_arr[0];
    float lev_lo = pf_lo * PLK_LEV(0);
    for (int k = 0; k < L; ++k) {
      const float pf_k = pf_lo;
      const float lsrc_k = pf_k * PLK_LAY(k);
      float lev_hi;
      if (k + 1 == L) {
        lev_hi = pf_k * PLK_LEV(L);
      } else {
        pf_lo = pf_arr[k + 1];
        lev_hi = sqrtf(pf_k * pf_lo) * PLK_LEV(k + 1);
      }
      float t12 = taucl[k];
      float scaleTau = 1.0f;
      float cn = 0.0f;
      if (m[k * words + w_idx] & w_bit) {
#if MAXLAY <= 80
        const float ct = sm.p2.cld_tau[k][band];
        const float cts = sm.p2.cld_ts[k][band];
        const float cwb = sm.p2.cld_wb[k][band];
#else
        float ct, cs, cg;
        cloud_band_f(*Clp, band, A(sc->lwp, k), A(sc->reliq, k), A(sc->iwp, k), A(sc->reice, k), ct, cs, cg);
        float ptau = 0.0f;
        if (A(sc->cf, k) > 1.0e-6f) {
          const float tau_rain = 0.33e-3f * A(sc->rwp, k);
          const float swp = A(sc->swp, k), rs = A(sc->resnow, k);
          const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (1.58634f * swp / rs) : 0.0f;
          ptau = tau_rain + tau_snow;
        }
        inc2_f(ct, cs, cg, ptau, 0.0f, 0.0f);
        const float cts = ct * cs;
        const float cwb = cts * (1.0f - cg) * 0.5f;
#endif
        t12 += ct;
        const float inv_t12 = 1.0f / rmax(OP_EPS, t12);
        const float ssal = cts * inv_t12;
        const float wb = cwb * inv_t12;
        scaleTau = 1.0f - ssal + wb;
        cn = 0.4f * wb / scaleTau;
      }
      const float tl = t12 * D_all * scaleTau;
      const float x = __expf(-tl);
      const float fact = (tl > thr) ? ((1.0f - x) / tl - x) : (tl * (0.5f + tl * (-0.333333343f + tl * 0.125f)));
      taucl[k] = x;
      pf_arr[k] = cn; // overwrite dead pf_arr[k] in-place with cn_a[k]! (-220 B stack)
      sup_a[k] = (1.0f - x) * lev_hi + 2.0f * fact * (lsrc_k - lev_hi);
      sdn_a[k] = (1.0f - x) * lev_lo + 2.0f * fact * (lsrc_k - lev_lo);
      lev_lo = lev_hi;
    }
    rdn_rup[L] = 0.0f;
    for (int k = L - 1; k >= 0; --k) rdn_rup[k] = taucl[k] * rdn_rup[k + 1] + sdn_a[k];
    float rup_cur = rdn_rup[0] * salb + emis * sfc_src;
    {
      const float v = warp_sum(rup_cur);
      if (lane == 0) sm.p2.red[warp][0] = v;
    }
    for (int k = 0; k < L; ++k) {
      const float x = taucl[k];
      const float an = 1.0f - x * x;
      const float adj = pf_arr[k] * (an * rdn_rup[k + 1] - x * sdn_a[k] - sup_a[k]);
      rdn_rup[k] = rup_cur;
      rup_cur = x * rup_cur + sup_a[k] + adj;
      const float v = warp_sum(rup_cur);
      if (lane == 0) sm.p2.red[warp][k + 1] = v;
    }
    __syncthreads();
    for (int lev = tid; lev <= L; lev += 128) {
      sc->flwu[(size_t)lev * W + i] = R_PI * (sm.p2.red[0][lev] + sm.p2.red[1][lev] + sm.p2.red[2][lev] + sm.p2.red[3][lev]);
    }
    __syncthreads();

    float rdn_f = 0.0f;
    if (lane == 0) sm.p2.red[warp][L] = 0.0f;
    for (int k = L - 1; k >= 0; --k) {
      const float x = taucl[k];
      const float an = 1.0f - x * x;
      const float adj = pf_arr[k] * (an * rdn_rup[k] - x * sup_a[k] - sdn_a[k]);
      rdn_f = x * rdn_f + sdn_a[k] + adj;
      const float v = warp_sum(rdn_f);
      if (lane == 0) sm.p2.red[warp][k] = v;
    }
    __syncthreads();
    for (int lev = tid; lev <= L; lev += 128) {
      sc->flwd[(size_t)lev * W + i] = R_PI * (sm.p2.red[0][lev] + sm.p2.red[1][lev] + sm.p2.red[2][lev] + sm.p2.red[3][lev]);
    }
  }
#undef PLK_LAY
#undef PLK_LEV
#undef A
}

// ------------------------------------------------------------------------------------------
// V2-5: Shortwave fast pool kernel
//   - Fixes P0 sfcdswc bug via ZERO-ARRAY top-down scalar adding-doubling clear-sky pass!
//   - Overwrites ta/sa/ga in-place with Rdif/Tdif/sdn (-904 B stack frame per thread!)
//   - Eliminates 110 redundant expf() calls/thread/pass by reusing e2 and Tn outside |x|<0.05!
//   - Pointer-accessed descriptors + precomputed vmr_ratio -> 4 blocks/SM occupancy!
// ------------------------------------------------------------------------------------------
__device__ __forceinline__ float sw_phi1_v2(float x) {
  if (fabsf(x) < 0.05f) {
    return 1.0f + x * (0.5f + x * (0.1666666716f + x * (0.0416666679f + x * 0.00833333377f)));
  }
  return (__expf(x) - 1.0f) / x;
}

__device__ __forceinline__ void sw_layer_2str_v2(
    float ts, float w0, float gs, float mu, float inv_mu,
    float& Rdif_k, float& Tdif_k, float& Rdir_k, float& Tdir_k, float& Tn_k,
    float* one_m_Rdif_out = nullptr, float* abs_k_out = nullptr) {
  const float min_k = 1.0e-12f;
  const float gamma1 = (8.0f - w0 * (5.0f + 3.0f * gs)) * 0.25f;
  const float gamma2 = 3.0f * (w0 * (1.0f - gs)) * 0.25f;
  const float g1_m_g2 = 2.0f * (1.0f - w0);
  const float g1_p_g2 = 2.0f - 0.5f * w0 * (1.0f + 3.0f * gs);
  const float k = sqrtf(rmax(g1_m_g2 * g1_p_g2, min_k));
  const float tsk = ts * k;
  const float e1 = __expf(-tsk);
  const float e2 = e1 * e1;
  const float one_m_e1 = (tsk < 0.05f) ? (-fast_expm1f(-tsk)) : (1.0f - e1);
  const float two_tsk = 2.0f * tsk;
  const float one_m_e2 = (two_tsk < 0.05f) ? (-fast_expm1f(-two_tsk)) : (1.0f - e2);
  const float RT0 = 1.0f / (k * (1.0f + e2) + gamma1 * one_m_e2);
  float rd = RT0 * gamma2 * one_m_e2;
  float td = RT0 * 2.0f * k * e1;
  // Exact cancellation-free complementary reflectance (1 - R_dif) and absorptance (1 - R_dif - T_dif)
  const float one_m_rd = RT0 * (k * (1.0f + e2) + g1_m_g2 * one_m_e2);
  const float abs_k = RT0 * (k * one_m_e1 * one_m_e1 + g1_m_g2 * one_m_e2);
  const float rt_sum = rd + td;
  if (rt_sum > 1.0f) {
    const float inv_rt = 1.0f / rt_sum;
    rd *= inv_rt;
    td *= inv_rt;
  }
  Rdif_k = rd;
  Tdif_k = td;
  if (one_m_Rdif_out != nullptr) *one_m_Rdif_out = rmax(0.0f, one_m_rd);
  if (abs_k_out != nullptr) *abs_k_out = rmax(0.0f, abs_k);
  const float k_mu = k * mu;
  const float one_m_kmu = 1.0f - k_mu;
  const float one_p_kmu = 1.0f + k_mu;
  const float RT_clean = w0 * RT0 / one_p_kmu;
  const float gamma3 = (2.0f - 3.0f * mu * gs) * 0.25f;
  const float gamma4 = 1.0f - gamma3;
  const float alpha1 = gamma1 * gamma4 + gamma2 * gamma3;
  const float alpha2 = gamma1 * gamma3 + gamma2 * gamma4;
  const float kg3 = k * gamma3, kg4 = k * gamma4;
  const float ts_inv_mu = ts * inv_mu;
  const float Tn = __expf(-ts_inv_mu);
  const float one_m_Tn = (ts_inv_mu < 0.05f) ? (-fast_expm1f(-ts_inv_mu)) : (1.0f - Tn);
  const float delta = ts_inv_mu * one_m_kmu;
  const float q_e1Tn = ts_inv_mu * ((delta >= 0.0f) ? (e1 * sw_phi1_v2(-delta)) : (Tn * sw_phi1_v2(delta)));
  float Rdir = RT_clean * ((alpha2 + kg3) * one_m_e2 + 2.0f * (kg3 - alpha2 * k_mu) * e1 * q_e1Tn);
  float Tdir = RT_clean * (2.0f * k * (gamma4 + alpha1 * mu) * q_e1Tn - (alpha1 - kg4) * one_m_e2 * Tn);
  Rdir_k = rmax(0.0f, rmin(Rdir, one_m_Tn));
  Tdir_k = rmax(0.0f, rmin(Tdir, one_m_Tn - Rdir_k));
  Tn_k = Tn;
}

extern "C" __global__ __launch_bounds__(128, 5)
void gfs_rad_sw_v2(
    const GasTabFast* __restrict__ Tp,
    const CldTabFast* __restrict__ Clp,
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    const int* __restrict__ gas_src,
    const GasVmr* __restrict__ Vp,
    const SwPrecip* __restrict__ Pp,
    int c0, int valid, int W) {
  const int i = blockIdx.x;
  const int tid = threadIdx.x;
  if (i >= valid) return;
  const int L = desc->nlay;
  const int ng = Tp->ngpt;
  const int nbnd = Tp->nbnd;
  const float mu0 = sc->coszen[i];
  if (!(mu0 >= 0.0001f)) {
    for (int lev = tid; lev <= L; lev += 128) {
      const size_t idx = (size_t)lev * W + i;
      sc->fswu[idx] = 0.0f; sc->fswd[idx] = 0.0f;
    }
    if (tid < nbnd) {
      const size_t bidx = (size_t)tid * W + i;
      sc->sw_bdn[bidx] = 0.0f; sc->sw_bdir[bidx] = 0.0f; sc->sw_bdnc[bidx] = 0.0f;
    }
    if (tid == 0) sc->sfcdswc[i] = 0.0f;
    return;
  }

  const int active_g = (tid < ng) ? 1 : 0;
  const int band = active_g ? Tp->gpt_band[tid] : 0;
  const int gptS = active_g ? Tp->band_lims[band * 2 + 0] : 1;
  const int iflav_lo = active_g ? (Tp->gpoint_flavor[(gptS - 1) * 2 + 0] - 1) : 0;
  const int iflav_hi = active_g ? (Tp->gpoint_flavor[(gptS - 1) * 2 + 1] - 1) : 0;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  __shared__ union {
    struct {
      float colgas[TILE_K][7];
      float ft[TILE_K], fp[TILE_K], pt_scale[TILE_K], vd_fact[TILE_K];
      unsigned char jt[TILE_K], jp[TILE_K], itr[TILE_K];
      unsigned char je0[TILE_K][MAX_FLAV], je1[TILE_K][MAX_FLAV];
      float cm0[TILE_K][MAX_FLAV], cm1[TILE_K][MAX_FLAV];
      float f00[TILE_K][MAX_FLAV], f10[TILE_K][MAX_FLAV], f01[TILE_K][MAX_FLAV], f11[TILE_K][MAX_FLAV];
      float atau[TILE_K][14], assa[TILE_K][14], ag[TILE_K][14];
    } p1;
    struct {
#if MAXLAY <= 80
      float cld_tau[MAXLAY][14];
      float cld_ssa[MAXLAY][14];
      float cld_g[MAXLAY][14];
#endif
      float red[4][MAXLAY + 1];
      float red_dn[4][MAXLAY + 1];
      float surf_dn[128];
      float surf_dir[128];
    } p2;
  } sm;

  // Only 6 per-layer arrays (down from 9!): ta/sa/ga are overwritten in-place by Rdif/Tdif/sdn!
  float ta[MAXLAY], sa[MAXLAY], ga[MAXLAY];

  const int ntemp = Tp->ntemp;
  const int neta = Tp->neta;
  const int nflav = Tp->nflav;
  const int stride_e = ntemp * ng;
  const int stride_p = neta * ntemp * ng;
  const int m0_lo = active_g ? Tp->minor_gstart[0][tid] : 0;
  const int m1_lo = active_g ? Tp->minor_gstart[0][tid + 1] : 0;
  const int m0_hi = active_g ? Tp->minor_gstart[1][tid] : 0;
  const int m1_hi = active_g ? Tp->minor_gstart[1][tid + 1] : 0;

#define A(ptr, k) (ptr)[(size_t)(k) * W + i]

  // ---- PHASE 1: Tiled SW gas + Rayleigh + aerosol optics
  for (int k0 = 0; k0 < L; k0 += TILE_K) {
    const int ntk = (L - k0 < TILE_K) ? (L - k0) : TILE_K;
    if (tid < ntk) {
      const int k = k0 + tid;
      const float p = A(sc->p_lay, k);
      const float t = A(sc->t_lay, k);
      const float cd = A(sc->col_dry, k);
      sm.p1.colgas[tid][0] = cd;
      const int ngas = Tp->ngas;
      for (int j = 1; j <= ngas; ++j) {
        float v;
        switch (gas_src[j - 1]) {
          case 0: v = A(sc->vmr_h2o, k); break;
          case 1: v = A(sc->vmr_co2, k); break;
          case 2: v = A(sc->vmr_o3, k); break;
          case 3: v = Vp->n2o; break;
          case 4: v = Vp->ch4; break;
          default: v = Vp->o2; break;
        }
        sm.p1.colgas[tid][j] = v * cd;
      }
      const float inv_dt = Tp->inv_temp_ref_delta;
      const int jt_ = (int)((t - (Tp->temp_ref_min - Tp->temp_ref_delta)) * inv_dt);
      int jt = jt_ < 1 ? 1 : jt_;
      if (jt > ntemp - 1) jt = ntemp - 1;
      sm.p1.jt[tid] = (unsigned char)jt;
      sm.p1.ft[tid] = rmin(1.0f, rmax(0.0f, (t - Tp->temp_ref[jt - 1]) * inv_dt));
      const float locpress = 1.0f + (logf(p) - Tp->press_ref_log[0]) * Tp->inv_press_ref_log_delta;
      float ja = truncf(locpress);
      if (ja < 1.0f) ja = 1.0f;
      if (ja > (float)(Tp->npres - 1)) ja = (float)(Tp->npres - 1);
      sm.p1.jp[tid] = (unsigned char)((int)ja);
      sm.p1.fp[tid] = locpress - ja;
      sm.p1.itr[tid] = (unsigned char)((p > Tp->press_ref_trop) ? 1 : 2);
      sm.p1.pt_scale[tid] = (0.01f * p) / t;
      const float vf = (cd > 0.0f) ? (1.0f / cd) : 0.0f;
      sm.p1.vd_fact[tid] = vf / (1.0f + sm.p1.colgas[tid][Tp->idx_h2o] * vf);
    }
    for (int idx = tid; idx < ntk * 14; idx += 128) {
      const int kl = idx / 14;
      const int b = idx - kl * 14;
      const size_t aidx = ((size_t)b * L + (k0 + kl)) * W + i;
      sm.p1.atau[kl][b] = sc->asw_tau[aidx];
      sm.p1.assa[kl][b] = sc->asw_ssa[aidx];
      sm.p1.ag[kl][b] = sc->asw_g[aidx];
    }
    __syncthreads();

    const int* flv_tab = Tp->flavor;
    const float* vr_tab = Tp->vmr_ratio;
    for (int idx = tid; idx < ntk * nflav; idx += 128) {
      const int kl = idx / nflav;
      const int fl = idx - kl * nflav;
      const int itr = sm.p1.itr[kl];
      const int jt1 = sm.p1.jt[kl];
      const float ft = sm.p1.ft[kl];
      const int ig1 = flv_tab[fl * 2 + 0];
      const int ig2 = flv_tab[fl * 2 + 1];
      const float cg1 = sm.p1.colgas[kl][ig1];
      const float cg2 = sm.p1.colgas[kl][ig2];
      const int a = itr - 1;
      {
        const float ratio = __ldg(vr_tab + (((jt1 - 1) * nflav + fl) * 2 + a));
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm0[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = rmin((float)(neta - 1), rmax(0.0f, eta * (float)(neta - 1)));
        int je = (int)loceta + 1;
        float feta = loceta - truncf(loceta);
        if (je > neta - 1) { je = neta - 1; feta = 1.0f; }
        sm.p1.je0[kl][fl] = (unsigned char)je;
        const float ftt = 1.0f - ft;
        sm.p1.f00[kl][fl] = (1.0f - feta) * ftt;
        sm.p1.f10[kl][fl] = feta * ftt;
      }
      {
        const float ratio = __ldg(vr_tab + ((jt1 * nflav + fl) * 2 + a));
        const float cm = cg1 + ratio * cg2;
        sm.p1.cm1[kl][fl] = cm;
        const float eta = (cm > 2.0f * 1.17549435e-38f) ? (cg1 / cm) : 0.5f;
        const float loceta = rmin((float)(neta - 1), rmax(0.0f, eta * (float)(neta - 1)));
        int je = (int)loceta + 1;
        float feta = loceta - truncf(loceta);
        if (je > neta - 1) { je = neta - 1; feta = 1.0f; }
        sm.p1.je1[kl][fl] = (unsigned char)je;
        sm.p1.f01[kl][fl] = (1.0f - feta) * ft;
        sm.p1.f11[kl][fl] = feta * ft;
      }
    }
    __syncthreads();

    if (active_g) {
      const float* kmaj = Tp->kmajor_T;
      const float* krayl = Tp->krayl_T;
      const int idx_h2o = Tp->idx_h2o;
      for (int kl = 0; kl < ntk; ++kl) {
        const int k = k0 + kl;
        const int itr = sm.p1.itr[kl];
        const int a = itr - 1;
        const int jt1 = sm.p1.jt[kl];
        const int jpi = (int)sm.p1.jp[kl] + itr;
        const float fp = sm.p1.fp[kl];
        const float omfp = 1.0f - fp;
        const int fl = (a == 0) ? iflav_lo : iflav_hi;

        const int je1 = sm.p1.je0[kl][fl];
        const int je2 = sm.p1.je1[kl][fl];
        const float cm0 = sm.p1.cm0[kl][fl];
        const float cm1 = sm.p1.cm1[kl][fl];
        const float f00 = sm.p1.f00[kl][fl];
        const float f10 = sm.p1.f10[kl][fl];
        const float f01 = sm.p1.f01[kl][fl];
        const float f11 = sm.p1.f11[kl][fl];

        const int pbase = (jpi - 2) * stride_p + tid;
        const int base0 = pbase + (je1 - 1) * stride_e + (jt1 - 1) * ng;
        const float t0_km = omfp * (f00 * __ldg(kmaj + base0) + f10 * __ldg(kmaj + base0 + stride_e))
                          + fp   * (f00 * __ldg(kmaj + base0 + stride_p) + f10 * __ldg(kmaj + base0 + stride_p + stride_e));
        const int base1 = pbase + (je2 - 1) * stride_e + jt1 * ng;
        const float t1_km = omfp * (f01 * __ldg(kmaj + base1) + f11 * __ldg(kmaj + base1 + stride_e))
                          + fp   * (f01 * __ldg(kmaj + base1 + stride_p) + f11 * __ldg(kmaj + base1 + stride_p + stride_e));
        float tabs = cm0 * t0_km + cm1 * t1_km;

        const int m0 = (a == 0) ? m0_lo : m0_hi;
        const int m1 = (a == 0) ? m1_lo : m1_hi;
        const int nc_a = Tp->ncontrib[a];
        const int e_stride_m = ntemp * nc_a;
        const float* km_a = Tp->kminor_T[a];
        const unsigned int* mp_a = Tp->minor_packed[a];
        const float pt_s = sm.p1.pt_scale[kl];
        const float vd_f = sm.p1.vd_fact[kl];
        const int t0_off = (jt1 - 1) * nc_a;
        const int t1_off = jt1 * nc_a;
        for (int jm = m0; jm < m1; ++jm) {
          const unsigned int pk = __ldg(mp_a + jm);
          const int kidx0 = (int)(pk & 0xFFFu);
          const int iflv = (int)((pk >> 12) & 0xFu);
          const int midx = (int)((pk >> 16) & 0xFu);
          float scaling = sm.p1.colgas[kl][midx];
          if (pk & (1u << 24)) {
            scaling *= pt_s;
            const int sc_idx = (int)((pk >> 20) & 0xFu);
            if (sc_idx > 0) {
              const float fsc = sm.p1.colgas[kl][sc_idx] * vd_f;
              scaling *= (pk & (1u << 25)) ? (1.0f - fsc) : fsc;
            }
          }
          const int me1 = sm.p1.je0[kl][iflv];
          const int me2 = sm.p1.je1[kl][iflv];
          const int mbase0 = (me1 - 1) * e_stride_m + t0_off + kidx0;
          const int mbase1 = (me2 - 1) * e_stride_m + t1_off + kidx0;
          const float tm =
              sm.p1.f00[kl][iflv] * __ldg(km_a + mbase0) +
              sm.p1.f10[kl][iflv] * __ldg(km_a + mbase0 + e_stride_m) +
              sm.p1.f01[kl][iflv] * __ldg(km_a + mbase1) +
              sm.p1.f11[kl][iflv] * __ldg(km_a + mbase1 + e_stride_m);
          tabs += scaling * tm;
        }

        const float* kr_a = krayl + a * stride_p;
        const int rbase0 = (je1 - 1) * stride_e + (jt1 - 1) * ng + tid;
        const int rbase1 = (je2 - 1) * stride_e + jt1 * ng + tid;
        const float kr =
            f00 * __ldg(kr_a + rbase0) +
            f10 * __ldg(kr_a + rbase0 + stride_e) +
            f01 * __ldg(kr_a + rbase1) +
            f11 * __ldg(kr_a + rbase1 + stride_e);
        const float tray = kr * (sm.p1.colgas[kl][idx_h2o] + sm.p1.colgas[kl][0]);
        const float tt = tabs + tray;
        const float tiny2 = 2.0f * 1.17549435e-38f;
        float s = (tt > tiny2) ? (tray / tt) : 0.0f;
        float gg = 0.0f, tv = tt;
        inc2_f(tv, s, gg, sm.p1.atau[kl][band], sm.p1.assa[kl][band], sm.p1.ag[kl][band]);
        ta[k] = tv; sa[k] = s; ga[k] = gg;
      }
    }
    __syncthreads();
  }

  // Read surface albedos directly from strided [nrank, 4] sfcalb (zero copy!)
  float adir = 0.0f, adif = 0.0f, toa = 0.0f;
  if (active_g) {
    const float wn1 = Tp->band_wn[band * 2 + 0];
    const size_t a4 = (size_t)(c0 + i) * 4;
    const float* sa4 = desc->sfcalb;
    const float nd = sa4[a4 + 0], nf = sa4[a4 + 1];
    const float vd = sa4[a4 + 2], vf = sa4[a4 + 3];
    if (wn1 < 12850.0f) { adir = nd; adif = nf; }
    else if (wn1 == 12850.0f) { adir = 0.5f * (nd + vd); adif = 0.5f * (nf + vf); }
    else { adir = vd; adif = vf; }
    toa = Tp->toa[tid];
  }

  const bool cloudy = sc->cloudy_lw[i] != 0;
  const float mu = rmax(1.0e-7f, mu0);
  const float inv_mu = 1.0f / mu;

  // ---- PHASE 2a (cloudy columns only): Zero-array top-down scalar clear-sky surface SW!
  // Cancellation-free complementary-albedo (c_above = 1 - R_above) Stokes adding-doubling recurrence.
  if (cloudy) {
    float dn_tot_0 = 0.0f;
    if (active_g) {
      float c_above = 1.0f;  // 1 - R_above (eliminates catastrophic cancellation as R_above -> 1)
      float D_above = 0.0f;
      float inc = toa * mu0;
      for (int li = L - 1; li >= 0; --li) {
        float R_k, T_k, Rdir_k, Tdir_k, Tn_k, one_m_Rk, abs_k;
        sw_layer_2str_v2(ta[li], sa[li], ga[li], mu, inv_mu,
                         R_k, T_k, Rdir_k, Tdir_k, Tn_k, &one_m_Rk, &abs_k);
        const float R_above = 1.0f - c_above;
        const float sup_k = Rdir_k * inc;
        const float sdn_k = Tdir_k * inc;
        const float denom = one_m_Rk + c_above * R_k;
        const float inv_den = 1.0f / rmax(1.0e-30f, denom);
        const float td = T_k * inv_den;
        D_above = sdn_k + td * (D_above + R_above * sup_k);
        c_above = (abs_k * (one_m_Rk + T_k) + c_above * (one_m_Rk * R_k + T_k * T_k)) * inv_den;
        c_above = rmin(1.0f, rmax(0.0f, c_above));
        inc = Tn_k * inc;
      }
      const float R_above = 1.0f - c_above;
      const float ssrc = inc * adir;
      const float dn_dif_0 = (D_above + R_above * ssrc) / rmax(1.0e-30f, (1.0f - adif) + c_above * adif);
      dn_tot_0 = dn_dif_0 + inc;
    }
    const float vw = warp_sum(dn_tot_0);
    if (lane == 0) sm.p2.red[warp][0] = vw;
    __syncthreads();
    if (tid == 0) {
      sc->sfcdswc[i] = sm.p2.red[0][0] + sm.p2.red[1][0] + sm.p2.red[2][0] + sm.p2.red[3][0];
    }
    __syncthreads();

    // Cooperative cloud + precip band optics into shared memory
#if MAXLAY <= 80
    const CldTabFast Cl = *Clp;
    const SwPrecip P = *Pp;
    for (int idx = tid; idx < L * 14; idx += 128) {
      const int k = idx / 14;
      const int b = idx - k * 14;
      float ct, cs, cg;
      cloud_band_f(Cl, b, A(sc->lwp, k), A(sc->reliq, k), A(sc->iwp, k), A(sc->reice, k), ct, cs, cg);
      float pt = 0.0f, ps = 0.0f, pg = 0.0f;
      if (A(sc->cf, k) > 1.0e-12f) {
        const float rwp = A(sc->rwp, k), swp = A(sc->swp, k), rs = A(sc->resnow, k);
        const float tau_rain = rwp * P.a0r;
        const float rs103 = 1.0315f * rs;
        const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (swp * 1.09087f * (P.a0s + P.a1s / rs103)) : 0.0f;
        const float ssa_rain = tau_rain * (1.0f - P.b0r[b]);
        const float asy_rain = ssa_rain * P.c0r[b];
        const float ssa_snow = tau_snow * (1.0f - (P.b0s[b] + P.b1s[b] * rs103));
        const float asy_snow = ssa_snow * P.c0s[b];
        const float tau_prec = rmax(1.e-12f, tau_rain + tau_snow);
        const float ssa_prec = rmax(1.e-12f, ssa_rain + ssa_snow);
        const float asy_prec = rmax(1.e-12f, asy_rain + asy_snow);
        const float asyw = asy_prec / rmax(1.e-12f, ssa_prec);
        const float ssaw = rmin(1.0f - 1.0e-6f, ssa_prec / tau_prec);
        const float za1 = asyw * asyw;
        const float za2 = ssaw * za1;
        const float omza2 = 1.0f - za2;
        pt = omza2 * tau_prec;
        ps = (ssaw - za2) / omza2;
        pg = asyw / (1.0f + asyw);
      }
      inc2_f(ct, cs, cg, pt, ps, pg);
      sm.p2.cld_tau[k][b] = ct;
      sm.p2.cld_ssa[k][b] = cs;
      sm.p2.cld_g[k][b] = cg;
    }
    __syncthreads();
#endif

    // Increment (ta, sa, ga) in-place with McICA clouds
    if (active_g) {
      const int words = (ng + 31) >> 5;
      const unsigned int* m = sc->msw + (size_t)i * L * words;
      const int w_idx = tid >> 5;
      const unsigned int w_bit = 1u << (tid & 31);
      for (int k = 0; k < L; ++k) {
        if (m[k * words + w_idx] & w_bit) {
#if MAXLAY <= 80
          inc2_f(ta[k], sa[k], ga[k], sm.p2.cld_tau[k][band], sm.p2.cld_ssa[k][band], sm.p2.cld_g[k][band]);
#else
          float ct, cs, cg;
          cloud_band_f(*Clp, band, A(sc->lwp, k), A(sc->reliq, k), A(sc->iwp, k), A(sc->reice, k), ct, cs, cg);
          float pt = 0.0f, ps = 0.0f, pg = 0.0f;
          if (A(sc->cf, k) > 1.0e-12f) {
            const float rwp = A(sc->rwp, k), swp = A(sc->swp, k), rs = A(sc->resnow, k);
            const float tau_rain = rwp * Pp->a0r;
            const float rs103 = 1.0315f * rs;
            const float tau_snow = (swp > 0.0f && rs > 10.0f) ? (swp * 1.09087f * (Pp->a0s + Pp->a1s / rs103)) : 0.0f;
            const float ssa_rain = tau_rain * (1.0f - Pp->b0r[band]);
            const float asy_rain = ssa_rain * Pp->c0r[band];
            const float ssa_snow = tau_snow * (1.0f - (Pp->b0s[band] + Pp->b1s[band] * rs103));
            const float asy_snow = ssa_snow * Pp->c0s[band];
            const float tau_prec = rmax(1.e-12f, tau_rain + tau_snow);
            const float ssa_prec = rmax(1.e-12f, ssa_rain + ssa_snow);
            const float asy_prec = rmax(1.e-12f, asy_rain + asy_snow);
            const float asyw = asy_prec / rmax(1.e-12f, ssa_prec);
            const float ssaw = rmin(1.0f - 1.0e-6f, ssa_prec / tau_prec);
            const float za1 = asyw * asyw;
            const float za2 = ssaw * za1;
            const float omza2 = 1.0f - za2;
            pt = omza2 * tau_prec;
            ps = (ssaw - za2) / omza2;
            pg = asyw / (1.0f + asyw);
          }
          inc2_f(ct, cs, cg, pt, ps, pg);
          inc2_f(ta[k], sa[k], ga[k], ct, cs, cg);
#endif
        }
      }
    }
  }

  // ---- PHASE 2b: All-sky (or clear-col) SW 2-stream adding-doubling
  // Reuses ta/sa/ga IN-PLACE for Rdif/Tdif/sdn -> only 6 arrays total!
  float sup_src[MAXLAY], dir_a[MAXLAY], alb[MAXLAY];
  float dir_top = 0.0f, src_top = 0.0f;
  if (active_g) {
    float inc = toa * mu0;
    dir_top = inc;
    for (int li = L - 1; li >= 0; --li) {
      float Rdif_k, Tdif_k, Rdir_k, Tdir_k, Tn_k;
      sw_layer_2str_v2(ta[li], sa[li], ga[li], mu, inv_mu, Rdif_k, Tdif_k, Rdir_k, Tdir_k, Tn_k);
      ta[li] = Rdif_k;
      sa[li] = Tdif_k;
      sup_src[li] = Rdir_k * inc;
      ga[li] = Tdir_k * inc; // sdn[li]
      inc = Tn_k * inc;
      dir_a[li] = inc;
    }
    const float ssrc = dir_a[0] * adir;
    float cur_alb = adif;
    float cur_src = ssrc;
    for (int k = 0; k < L; ++k) {
      const float sup_k = sup_src[k];
      alb[k] = cur_alb;
      sup_src[k] = cur_src;
      const float den_k = 1.0f / (1.0f - ta[k] * cur_alb);
      const float td_den = sa[k] * den_k;
      cur_alb = ta[k] + sa[k] * td_den * cur_alb;
      cur_src = sup_k + td_den * (cur_src + alb[k] * ga[k]);
    }
    src_top = cur_src;
  }

  float dn_cur = 0.0f;
  {
    const float vu = warp_sum(active_g ? src_top : 0.0f);
    const float vd = warp_sum(active_g ? dir_top : 0.0f);
    if (lane == 0) { sm.p2.red[warp][L] = vu; sm.p2.red_dn[warp][L] = vd; }
  }
  for (int k = L - 1; k >= 0; --k) {
    float up_k = 0.0f, dn_tot = 0.0f;
    if (active_g) {
      const float den_k = 1.0f / (1.0f - ta[k] * alb[k]);
      dn_cur = (sa[k] * dn_cur + ta[k] * sup_src[k] + ga[k]) * den_k;
      up_k = dn_cur * alb[k] + sup_src[k];
      const float dk = dir_a[k];
      dn_tot = dn_cur + dk;
      if (k == 0) {
        sm.p2.surf_dn[tid] = dn_tot;
        sm.p2.surf_dir[tid] = dk;
      }
    }
    const float vu = warp_sum(up_k);
    const float vd = warp_sum(dn_tot);
    if (lane == 0) { sm.p2.red[warp][k] = vu; sm.p2.red_dn[warp][k] = vd; }
  }
  __syncthreads();
  for (int lev = tid; lev <= L; lev += 128) {
    const float vu = sm.p2.red[0][lev] + sm.p2.red[1][lev] + sm.p2.red[2][lev] + sm.p2.red[3][lev];
    const float vd = sm.p2.red_dn[0][lev] + sm.p2.red_dn[1][lev] + sm.p2.red_dn[2][lev] + sm.p2.red_dn[3][lev];
    const size_t idx = (size_t)lev * W + i;
    sc->fswu[idx] = vu;
    sc->fswd[idx] = vd;
    if (lev == 0 && !cloudy) sc->sfcdswc[i] = vd;
  }
  if (tid < nbnd) {
    const int s = Tp->band_lims[tid * 2 + 0] - 1;
    const int e = Tp->band_lims[tid * 2 + 1] - 1;
    float bs = 0.0f, bdir = 0.0f;
    for (int g0 = s; g0 <= e; ++g0) {
      bs += sm.p2.surf_dn[g0];
      bdir += sm.p2.surf_dir[g0];
    }
    const size_t bidx = (size_t)tid * W + i;
    sc->sw_bdn[bidx] = bs;
    sc->sw_bdir[bidx] = bdir;
    if (!cloudy) sc->sw_bdnc[bidx] = bs;
  }
#undef A
}

// ------------------------------------------------------------------------------------------
// V2-6: Direct-to-pool-state post-processing (fuses heating, surface fluxes, 4 upwelling
// NIR/VIS albedo products, and OLR -> eliminates 18 slice copies + 4 mul kernels/chunk!)
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_rad_post_v2(
    const PoolRadDescV2* __restrict__ desc,
    const PoolRadScratchV2* __restrict__ sc,
    int c0, int valid, int W) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= valid) return;
  const int col = c0 + i;
  const int nr = desc->nrank;
  const int L = desc->nlay;
  const float grav_over_cp = gfs_divc(9.80665f, 1004.64f);
  const float cz = sc->coszen[i];
  const bool day = cz >= 0.0001f;

  float* o_hlw = desc->out_htrlw;
  float* o_hsw = desc->out_htrsw;
  const float* p_lev = sc->p_lev;
  const float* flwu = sc->flwu;
  const float* flwd = sc->flwd;
  const float* fswu = sc->fswu;
  const float* fswd = sc->fswd;

  for (int k = 0; k < desc->nmodel; ++k) {
    const size_t idx0 = (size_t)k * W + i;
    const size_t idx1 = (size_t)(k + 1) * W + i;
    const size_t dst = (size_t)k * nr + col;
    const float dp = p_lev[idx1] - p_lev[idx0];
    const float fac = (dp != 0.0f) ? (grav_over_cp / dp) : 0.0f;
    if (o_hlw != nullptr) {
      o_hlw[dst] = (flwu[idx1] - flwu[idx0] - flwd[idx1] + flwd[idx0]) * fac;
    }
    if (o_hsw != nullptr) {
      o_hsw[dst] = day ? ((fswu[idx1] - fswu[idx0] - fswd[idx1] + fswd[idx0]) * fac) : 0.0f;
    }
  }

  if (desc->out_sfcdlw != nullptr) desc->out_sfcdlw[col] = flwd[i];
  if (desc->out_sfculw != nullptr) desc->out_sfculw[col] = flwu[i];
  if (desc->out_olr != nullptr)    desc->out_olr[col] = flwu[(size_t)L * W + i];
  if (desc->out_coszen != nullptr) desc->out_coszen[col] = cz;
  if (desc->out_tsfa != nullptr)   desc->out_tsfa[col] = sc->tsfa[i];

  float nb = 0.0f, nd = 0.0f, vb = 0.0f, vd = 0.0f;
  float sfcdsw = 0.0f, sfcnsw = 0.0f, sfcdswc = 0.0f;
  if (day) {
    const int ibd = desc->ibd_vis;
    const bool cloudy = sc->cloudy_lw[i] != 0;
    const float* sw_bdn = sc->sw_bdn;
    const float* sw_bdir = sc->sw_bdir;
    const float* sw_bdnc = sc->sw_bdnc;
    for (int b = 0; b < V2_NSWBND; ++b) {
      const size_t bidx = (size_t)b * W + i;
      float fdir, fdif;
      if (cloudy) {
        fdir = sw_bdir[bidx];
        fdif = sw_bdn[bidx] - fdir;
      } else {
        fdir = sw_bdnc[bidx];
        fdif = 0.0f;
      }
      if (b < ibd) { nb += fdir; nd += fdif; }
      else if (b == ibd) { nb += fdir * 0.5f; nd += fdif * 0.5f; vb += fdir * 0.5f; vd += fdif * 0.5f; }
      else { vb += fdir; vd += fdif; }
    }
    sfcdsw = fswd[i];
    sfcnsw = fswd[i] - fswu[i];
    sfcdswc = sc->sfcdswc[i];
  }

  if (desc->out_sfcdsw != nullptr)  desc->out_sfcdsw[col] = sfcdsw;
  if (desc->out_sfcnsw != nullptr)  desc->out_sfcnsw[col] = sfcnsw;
  if (desc->out_sfcdswc != nullptr) desc->out_sfcdswc[col] = sfcdswc;

  if (desc->out_nirbm_dn != nullptr) desc->out_nirbm_dn[col] = nb;
  if (desc->out_nirdf_dn != nullptr) desc->out_nirdf_dn[col] = nd;
  if (desc->out_visbm_dn != nullptr) desc->out_visbm_dn[col] = vb;
  if (desc->out_visdf_dn != nullptr) desc->out_visdf_dn[col] = vd;

  const size_t a4 = (size_t)col * 4;
  const float* sa4 = desc->sfcalb;
  if (desc->out_nirbm_up != nullptr) desc->out_nirbm_up[col] = nb * sa4[a4 + 0];
  if (desc->out_nirdf_up != nullptr) desc->out_nirdf_up[col] = nd * sa4[a4 + 1];
  if (desc->out_visbm_up != nullptr) desc->out_visbm_up[col] = vb * sa4[a4 + 2];
  if (desc->out_visdf_up != nullptr) desc->out_visdf_up[col] = vd * sa4[a4 + 3];
}

// ------------------------------------------------------------------------------------------
// V2-7: Direct-write, sync-free, fused every-step gfs_dcyc2t3_pool_v2
//   - Eliminates gfs_dcyc_surf_pack_f32, 18 temp allocations/copies, gfs_add_inplace_f32,
//     3 _struct H2D uploads/step, and unconditional stream synchronize!
// ------------------------------------------------------------------------------------------
struct DcycPoolDescV2 {
  const float* coszen; const float* lon; const float* lat; const float* tf; const float* tsflw; const float* sfcdlw;
  const float* tsfc_lnd; const float* tsfc_ice; const float* tsfc_wat;
  const float* emis_lnd; const float* emis_ice; const float* emis_wat;
  const int* flg_lnd; const int* flg_ice; const int* flg_wat;
  const float* sfcnsw; const float* sfcdsw; const float* sfcdswc;
  const float* nirbmu; const float* nirdfu; const float* visbmu; const float* visdfu;
  const float* nirbmd; const float* nirdfd; const float* visbmd; const float* visdfd;
  const float* swh; const float* hlw;
  float* xcosz; float* xmu; float* adjsfcdlw; float* adjulw_lnd; float* adjulw_ice; float* adjulw_wat;
  float* adjsfcnsw; float* adjsfcdsw; float* adjsfcdswc;
  float* adjnirbmu; float* adjnirdfu; float* adjvisbmu; float* adjvisdfu;
  float* adjnirbmd; float* adjnirdfd; float* adjvisbmd; float* adjvisdfd;
  float* ten_t; float* dtdt;
};

extern "C" __global__ void gfs_dcyc2t3_pool_v2(
    int nc, int nlay,
    const DcycPoolDescV2* __restrict__ p,
    float solhr, float slag, float sdec, float cdec,
    float deltim, float fhswr, float con_pi, float con_sbc) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nc) return;

  const float f_eps = 0.0001f, hour12 = 12.0f;
  const float f3600 = gfs_divc(1.0f, 3600.0f), f7200 = gfs_divc(1.0f, 7200.0f);
  const float tem1r = fhswr / deltim;
  int nstp = (int)roundf(tem1r); if (nstp < 6) nstp = 6;
  int nstl = (int)roundf((float)nstp / tem1r); if (nstl < 1) nstl = 1;
  const float pid12 = gfs_divc(con_pi, hour12);
  float sinl, cosl;
  __sincosf(p->lat[i], &sinl, &cosl);
  const float lon_i = p->lon[i];
  const float cz_rad = p->coszen[i];
  float xcosz;
  if (nstl == 1) {
    const float cns = pid12 * (solhr + deltim * f7200 - hour12) + slag;
    xcosz = sdec * sinl + cdec * cosl * __cosf(cns + lon_i);
  } else if (nstl == nstp) {
    xcosz = cz_rad;
  } else {
    const float rstl = 1.0f / (float)nstl;
    const float solang = pid12 * (solhr - hour12);
    const float anginc = pid12 * deltim * f3600 * rstl;
    xcosz = 0.0f;
    int ist = 0;
    for (int it = 1; it <= nstl; ++it) {
      const float cns = solang + ((float)it - 0.5f) * anginc + slag;
      const float czn = sdec * sinl + cdec * cosl * __cosf(cns + lon_i);
      xcosz += rmax(0.0f, czn);
      if (czn > f_eps) ist += 1;
    }
    if (ist > 0) xcosz /= (float)ist;
  }
  p->xcosz[i] = xcosz;

  const float tsflw_i = p->tsflw[i];
  const float t1 = (tsflw_i > 0.0f) ? (p->tf[i] / tsflw_i) : 0.0f;
  float t2 = t1 * t1;
  const float adl = p->sfcdlw[i] * t2 * t2;
  p->adjsfcdlw[i] = adl;

  if (p->flg_lnd[i] != 0) {
    const float ts = p->tsfc_lnd[i]; t2 = ts * ts;
    const float em = p->emis_lnd[i];
    p->adjulw_lnd[i] = em * con_sbc * t2 * t2 + (1.0f - em) * adl;
  } else {
    p->adjulw_lnd[i] = 0.0f;
  }
  if (p->flg_ice[i] != 0) {
    const float ts = p->tsfc_ice[i]; t2 = ts * ts;
    const float em = p->emis_ice[i];
    p->adjulw_ice[i] = em * con_sbc * t2 * t2 + (1.0f - em) * adl;
  } else {
    p->adjulw_ice[i] = 0.0f;
  }
  if (p->flg_wat[i] != 0) {
    const float ts = p->tsfc_wat[i]; t2 = ts * ts;
    const float em = p->emis_wat[i];
    p->adjulw_wat[i] = em * con_sbc * t2 * t2 + (1.0f - em) * adl;
  } else {
    p->adjulw_wat[i] = 0.0f;
  }

  const float xmu = (xcosz > f_eps && cz_rad > f_eps) ? (xcosz / cz_rad) : 0.0f;
  p->xmu[i] = xmu;
  p->adjsfcnsw[i] = p->sfcnsw[i] * xmu;
  p->adjsfcdsw[i] = p->sfcdsw[i] * xmu;
  p->adjsfcdswc[i] = p->sfcdswc[i] * xmu;
  p->adjnirbmu[i] = p->nirbmu[i] * xmu;
  p->adjnirdfu[i] = p->nirdfu[i] * xmu;
  p->adjvisbmu[i] = p->visbmu[i] * xmu;
  p->adjvisdfu[i] = p->visdfu[i] * xmu;
  p->adjnirbmd[i] = p->nirbmd[i] * xmu;
  p->adjnirdfd[i] = p->nirdfd[i] * xmu;
  p->adjvisbmd[i] = p->visbmd[i] * xmu;
  p->adjvisdfd[i] = p->visdfd[i] * xmu;

  const float* swh = p->swh;
  const float* hlw = p->hlw;
  float* ten_t = p->ten_t;
  float* dtdt = p->dtdt;
  for (int k = 0; k < nlay; ++k) {
    const size_t idx = (size_t)k * nc + i;
    const float tt = swh[idx] * xmu + hlw[idx];
    ten_t[idx] = tt;
    dtdt[idx] += tt;
  }
}

// ------------------------------------------------------------------------------------------
// V2-8: Pure-FP32 gfs_coszmn_v2 (0 .f64 ops — replaces gfs_coszmn's 3 .f64 range-reduction ops)
// ------------------------------------------------------------------------------------------
extern "C" __global__ void gfs_coszmn_v2(
    int ncol,
    const float* __restrict__ xlon,
    const float* __restrict__ sinlat,
    const float* __restrict__ coslat,
    float solang, float anginc, float sollag,
    float sindec, float cosdec, int nstp, float czlimt,
    float* __restrict__ coszen, float* __restrict__ coszdg) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ncol) return;
  const float sl = sinlat[i], cl = coslat[i], lo = xlon[i];
  float cz = 0.0f;
  int ist = 0;
  for (int it = 1; it <= nstp; ++it) {
    const float cns = solang + ((float)it - 0.5f) * anginc + sollag;
    const float coszn = sindec * sl + cosdec * cl * __cosf(cns + lo);
    cz = cz + rmax(0.0f, coszn);
    if (coszn > czlimt) ist = ist + 1;
  }
  const float rstp = 1.0f / (float)nstp;
  coszdg[i] = cz * rstp;
  coszen[i] = (ist > 0) ? (cz / (float)ist) : 0.0f;
}
