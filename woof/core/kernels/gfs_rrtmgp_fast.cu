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
  const float val0 = (temp - T.temp_ref_min) * T.inv_totplnk_delta;
  const float frac = val0 - truncf(val0);
  int idx = (int)val0 + 1;
  if (idx < 1) idx = 1;
  if (idx > T.nplanck - 1) idx = T.nplanck - 1;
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
  const float t1 = in.tf[i] / in.tsflw[i];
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
