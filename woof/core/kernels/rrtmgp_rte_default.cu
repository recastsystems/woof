#ifdef GPUWM_AD_MODE
struct RteFloat4 { ad_t x, y, z, w; };
struct RteFloat2 { ad_t x, y; };
#define RTE_FLOAT4 RteFloat4
#define RTE_FLOAT2 RteFloat2
#define RTE_MAKE_FLOAT4(a, b, c, d) RteFloat4{(a), (b), (c), (d)}
#else
#define RTE_FLOAT4 float4
#define RTE_FLOAT2 float2
#define RTE_MAKE_FLOAT4 make_float4
#endif
// RTE longwave no-scattering and shortwave PIFM two-stream solvers.
// One CUDA thread integrates ONE g-point of one column, over a tile of
// `gpt_tile` g-points at a time; the companion reduce kernel folds the tile
// into the running flux in strict ascending g-point order, so the FP32
// accumulation sequence is exactly the one a single-thread-per-column loop
// produced.  The accumulate expression is written the same way in both
// kernels (`+= pi * x`) so that FMA contraction, if the compiler applies it,
// applies identically on both sides.
//
// The tile exists because these solvers are local-memory heavy (a few KiB of
// per-thread column arrays).  Beyond roughly L2/(ncol*frame) g-points in
// flight the live local working set stops fitting L2 and the kernel slows
// down again, so more parallelism is NOT monotonically better here.
// Transcribed from RTE+RRTMGP fa107a1
// rte/kernels/mo_rte_solver_kernels.F90:51-240,503-745,985-1245 and
// rte/kernels/mo_optical_props_kernels.F90:76-98.

// Layer bound for the per-thread column arrays.  The driver compiles this
// module with the run's actual layer count (gpuwm.core.kernels
// load_module_int_defines), because the frame is what bounds the g-point
// tile: a 128-layer frame on a 74-layer column wastes 40% of the L2 budget
// the tile is sized against, and so costs parallelism, not just memory.
#ifndef RRTMGP_MAX_LAYERS
#define RRTMGP_MAX_LAYERS 128
#endif
#define RRTMGP_REAL float
#define RRTMGP_REAL_EPSILON 0x1p-23f
#define RRTMGP_REAL_SQRT sqrtf

extern "C" __global__ void rrtmgp_delta_scale(
    const float* tau_in, const float* ssa_in, const float* g_in,
    float* tau, float* ssa, float* asym, int n) {
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= n) return;
  const float gg = g_in[idx];
  const float f = gg * gg;
  const float wf = ssa_in[idx] * f;
  tau[idx] = (1.0f - wf) * tau_in[idx];
  ssa[idx] = (ssa_in[idx] - wf) / fmaxf(3.0f * 1.17549435e-38f,
                                         1.0f - wf);
  asym[idx] = (gg - f) / fmaxf(3.0f * 1.17549435e-38f, 1.0f - f);
}

// Slim LW no-scattering solver: same arithmetic, three fewer column arrays.
//
// The original buffers trans, src_dn, src_up, up and dn -- five arrays of
// RRTMGP_MAX_LAYERS -- which is 1192 B of LOCAL memory per thread and about
// two thirds of this kernel's total bandwidth.  Three of them exist only
// because the passes run in different directions:
//
//   * src_dn is produced ascending and consumed by a descending recurrence,
//     so walking the source pass in the RECURRENCE's direction lets it be
//     consumed as a scalar;
//   * dn and up are buffered only to be stored in a final loop, so storing
//     each level as the recurrence produces it removes both.
//
// What is left is trans (both recurrences read it) and src_up (produced by
// the first pass, read by the second, opposite directions).  592 B.
// Buffer independent flux values, then fold each row in ascending g order.
// Padding rotates row banks while every row retains the reference FMA chain.
#define RTE_FOLD_ROWS 16
__device__ __forceinline__ void rte_fold_sync(int gpt_tile) {
  if (gpt_tile == 16) {
    const unsigned mask = 0xffffu << (threadIdx.x & 16);
    __syncwarp(mask);
  } else if (gpt_tile == 32) __syncwarp();
  else __syncthreads();
}
__device__ __forceinline__ void rte_fold_emit(
    float* flux, int col, int nlev, int lev, float v, float scale,
    int gl, int gpt_tile, int gpt0, float* s_v, int& count,
    bool last = false) {
  const int stride = gpt_tile + 1;
  unsigned long long* targets = reinterpret_cast<unsigned long long*>(
      s_v + RTE_FOLD_ROWS * stride);
  s_v[count * stride + gl] = v;
  if (gl == 0) targets[count] = reinterpret_cast<unsigned long long>(
      flux + col * nlev + lev);
  ++count;
  if (count == RTE_FOLD_ROWS || last) {
    rte_fold_sync(gpt_tile);
    if (gl < count) {
      float* target = reinterpret_cast<float*>(targets[gl]);
      float su = gpt0 == 0 ? 0.0f : *target;
      for (int g = 0; g < gpt_tile; ++g)
        su = __fmaf_rn(scale, s_v[gl * stride + g], su);
      *target = su;
    }
    rte_fold_sync(gpt_tile);
    count = 0;
  }
}

extern "C" __global__ void rrtmgp_lw_noscat(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis,
    const float* incident_flux, float* part_up, float* part_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const float* fz_cld_asy, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband,
    int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev,
    const float* pk_tsfc, const float* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction,
    const float* pk_totplnk, int pk_ngas, int pk_ntemp, int pk_npres,
    int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;
  const int nlev = nlay + 1;
  const int top = top_at_1 ? 0 : nlay;
  const int sfc = top_at_1 ? nlay : 0;
  const float d = 1.0f / 0.6096748751f;
  const float pi = 3.14159265358979323846f;
  const RRTMGP_REAL tau_thresh =
      RRTMGP_REAL_SQRT(RRTMGP_REAL_SQRT(RRTMGP_REAL_EPSILON));
  float trans[RRTMGP_MAX_LAYERS];
  float src_up[RRTMGP_MAX_LAYERS];
  const int base = gl * nlev;
  // Each packed column owns a separate buffer on the folding path.
#ifndef GPUWM_AD_MODE
  extern __shared__ float s_fold[];
  int fold_count = 0;
  float* fold_group = s_fold + (threadIdx.x / gpt_tile)
      * (RTE_FOLD_ROWS * (gpt_tile + 1) + RTE_FOLD_ROWS * 2);
#endif

  // PLANCK, DERIVED HERE (all FP ops pinned -- see the header and
  // 13.6j).  `rrtmgp_planck_sources` writes lay_source and lev_source
  // for this solver to read straight back: 455 MiB of the binding
  // workspace phase at the default chunk, and a round trip an ablation
  // priced at 38% of this kernel.  Deriving them costs one
  // `rrtmgp_pk_fraction_at` per layer, because `pfrac` DOES NOT CHAIN:
  // lev_source[lev] is sqrt(pfrac[lev-1] * pfrac[lev]), adjacent layers
  // only, so three registers and a one-layer lookahead compute each
  // exactly once, with no array.
  //
  // Rejected once (f6d776d3) on a premise the block fold expired ("the
  // solver runs at ~64 blocks BY DESIGN" -- it is one block per column
  // now), and failed once more when register pressure flipped an
  // UNPINNED contraction elsewhere in this kernel (13.6j).  Both causes
  // are now dead: the premise by 8aa0b793, the contraction by the pins.
  const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;
  const float pk_dpl = pk_on
      ? __fdiv_rn(__fsub_rn(pk_temp_ref[pk_ntemp - 1], pk_temp_ref[0]),
                  (float)(pk_nplanck - 1))
      : 1.0f;
  const float pk_t0 = pk_on ? pk_temp_ref[0] : 0.0f;
#define PK_AT(L) rrtmgp_pk_fraction_at(col, (L), gpt, nlay, pk_ngas, \
    ngpt, pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp, \
    pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, \
    pk_planck_fraction)
  const int pk_first = top_at_1 ? 0 : nlay - 1;
  float pk_prev = (pk_on && pk_first > 0) ? PK_AT(pk_first - 1) : 0.0f;
  float pk_cur = pk_on ? PK_AT(pk_first) : 0.0f;
  float pk_next = (pk_on && pk_first + 1 < nlay)
      ? PK_AT(pk_first + 1) : 0.0f;

  float dnv = __fdiv_rn(incident_flux[col * ngpt + gpt], pi);
#ifndef GPUWM_AD_MODE
  if (warp_fold) {
    rte_fold_emit(part_dn, col, nlev, top, dnv, pi, gl, gpt_tile,
                  gpt0, fold_group, fold_count);
  } else
#endif
  {
    part_dn[(base + top) * ncol + col] = dnv;
  }
  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? j : nlay - 1 - j;
    const int cell_lay = col * nlay + lay;
    const int cellg = cell_lay * ngpt + gpt;
    float tau_v = tau[cellg];
    if (fz_on) {
      // rrtmgp_finalize_cloud_lw, replicated with the same per-op
      // rounding: on this path `tau` IS gas_tau, and the value below is
      // bit-identical to what that kernel would have stored and this one
      // would have loaded back.  What stops existing is the round trip.
      const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
      float fz_tc = fz_cld_tau[fz_band];
      if (fz_have_mask) fz_tc = __fmul_rn(fz_tc, (float)fz_mask[cellg]);
      const float fz_oms = __fsub_rn(1.0f, fz_cld_ssa[fz_band]);
      tau_v = __fadd_rn(tau_v, __fmul_rn(fz_tc, fz_oms));
    }
    const float path = __fmul_rn(tau_v, d);
    const float tr = expf(-path);
    trans[lay] = tr;
    // PINNED (13.6j).  Branch A is sub/div/sub -- nothing contractable.
    // Branch B: HEAD's SASS fuses the Taylor tail into two FFMAs and
    // lowers path/8 to a multiply by 0.125f.
    const float fact = path > tau_thresh
        ? __fsub_rn(__fdiv_rn(__fsub_rn(1.0f, tr), path), tr)
        : __fmul_rn(path, __fmaf_rn(
              path, __fmaf_rn(path, 0.125f, -1.0f / 3.0f), 0.5f));
    float lays, lo, hi;
    if (pk_on) {
      // The standalone kernel's expressions, operand for operand: the
      // pf*interp products are plain FMULs and the interior lev_source
      // takes sqrtf of the adjacent-pfrac FMUL.
      lays = __fmul_rn(pk_cur, rrtmgp_pk_interp(
          pk_tlay[cell_lay], pk_band, pk_totplnk, pk_nplanck, pk_nband,
          pk_t0, pk_dpl));
      const float lo_pf = lay == 0
          ? pk_cur : sqrtf(__fmul_rn(pk_prev, pk_cur));
      const float hi_pf = lay + 1 == nlay
          ? pk_cur : sqrtf(__fmul_rn(pk_cur, pk_next));
      lo = __fmul_rn(lo_pf, rrtmgp_pk_interp(
          pk_tlev[col * nlev + lay], pk_band, pk_totplnk, pk_nplanck,
          pk_nband, pk_t0, pk_dpl));
      hi = __fmul_rn(hi_pf, rrtmgp_pk_interp(
          pk_tlev[col * nlev + lay + 1], pk_band, pk_totplnk, pk_nplanck,
          pk_nband, pk_t0, pk_dpl));
    } else {
      lays = lay_source[cellg];
      lo = lev_source[(col * nlev + lay) * ngpt + gpt];
      hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
    }
    // PINNED (13.6j).  HEAD's SASS, operand for operand: FADD for
    // (1 - tr) and for fact + fact (its lowering of 2*fact -- bitwise
    // equal) and for (lays - x); then FMUL for the doubled-fact product
    // and an FFMA folding the (1-tr) product into the add.
    const float omtr = __fsub_rn(1.0f, tr);
    const float fact2 = __fadd_rn(fact, fact);
    const float inc = __fmaf_rn(hi, omtr,
                                __fmul_rn(fact2, __fsub_rn(lays, hi)));
    const float dec = __fmaf_rn(lo, omtr,
                                __fmul_rn(fact2, __fsub_rn(lays, lo)));
    src_up[lay] = top_at_1 ? dec : inc;
    if (pk_on) {
      // Advance the pfrac window one layer in this pass's direction.
      if (top_at_1) {
        pk_prev = pk_cur; pk_cur = pk_next;
        pk_next = lay + 2 < nlay ? PK_AT(lay + 2) : 0.0f;
      } else {
        pk_next = pk_cur; pk_cur = pk_prev;
        pk_prev = lay - 2 >= 0 ? PK_AT(lay - 2) : 0.0f;
      }
    }
    // PINNED (13.6j): FFMA in HEAD.
    dnv = __fmaf_rn(tr, dnv, top_at_1 ? inc : dec);
    const int dlev = top_at_1 ? lay + 1 : lay;
#ifndef GPUWM_AD_MODE
    if (warp_fold) {
      rte_fold_emit(part_dn, col, nlev, dlev, dnv, pi, gl, gpt_tile,
                    gpt0, fold_group, fold_count, dlev == sfc);
    } else
#endif
    {
      part_dn[(base + dlev) * ncol + col] = dnv;
    }
  }

  const int sg = col * ngpt + gpt;
  // PINNED (13.6j): HEAD's SASS keeps emis*sfc_source as an FMUL and
  // fuses the (1-emis)*dnv product into the add.
  float pk_sfc;
  if (pk_on) {
    // The standalone kernel's sfc_source: pfrac at the highest-pressure
    // layer, which the window has walked away from -- one extra
    // evaluation, once per thread, not per layer.
    const int pk_sfc_lay =
        pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0;
    pk_sfc = __fmul_rn(PK_AT(pk_sfc_lay), rrtmgp_pk_interp(
        pk_tsfc[col], pk_band, pk_totplnk, pk_nplanck, pk_nband, pk_t0,
        pk_dpl));
  } else {
    pk_sfc = sfc_source[sg];
  }
  float upv = __fmaf_rn(__fsub_rn(1.0f, sfc_emis[sg]), dnv,
                        __fmul_rn(sfc_emis[sg], pk_sfc));
#ifndef GPUWM_AD_MODE
  if (warp_fold) {
    rte_fold_emit(part_up, col, nlev, sfc, upv, pi, gl, gpt_tile,
                  gpt0, fold_group, fold_count);
  } else
#endif
  {
    part_up[(base + sfc) * ncol + col] = upv;
  }
  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? nlay - 1 - j : j;
    // PINNED (13.6j): ptxas contracts this into an FMA at 34 registers
    // and does NOT at 48, which is how a branch nothing executed moved
    // 106 flux words.  The intrinsic states the reference behaviour.
    upv = __fmaf_rn(trans[lay], upv, src_up[lay]);
    const int ulev = top_at_1 ? lay : lay + 1;
#ifndef GPUWM_AD_MODE
    if (warp_fold) {
      rte_fold_emit(part_up, col, nlev, ulev, upv, pi, gl, gpt_tile,
                    gpt0, fold_group, fold_count, ulev == top);
    } else
#endif
    {
      part_up[(base + ulev) * ncol + col] = upv;
    }
  }
}
#undef PK_AT

// All-sky AND clear-sky LW in one pass (folding path, default unit).
//
// The driver used to run rrtmgp_lw_noscat twice per chunk: once on gas tau
// alone for the clear-sky top/surface rows (SWUPTC ... LWDNBC) and once on
// gas + McICA cloud for everything else.  Both solves read the same tau and
// Planck sources and evaluate the same layer terms wherever the cloud adds
// nothing, so this kernel does both in each thread:
//
//   * the per-layer terms (trans, the linear-in-tau source pair) are
//     evaluated on gas tau; where the cloud contribution leaves the total
//     tau's BITS unchanged (McICA-clear layers: tc * 0 = 0 and
//     tau + 0 = tau), the all-sky terms ARE those words, so they are reused
//     instead of recomputed -- same inputs through the same pinned
//     operations give the same words;
//   * two recurrences run side by side and fold into separate targets.  The
//     all-sky fold is rrtmgp_lw_noscat's, level for level; the clear-sky
//     fold keeps only the top and surface levels (the only clear words any
//     consumer reads).  Every fold row is its own ascending-g chain from its
//     own running value, so interleaving rows in the shared buffer changes
//     no word.
//
// Every FP operation is rrtmgp_lw_noscat's, operand for operand (the pins
// there are the reason the layer terms can be shared).  fz_on must be 1.
extern "C" __global__ void rrtmgp_lw_noscat_pair(
    const float* tau, const float* lay_source, const float* lev_source,
    const float* sfc_source, const float* sfc_emis,
    const float* incident_flux, float* part_up, float* part_dn,
    float* clr_up, float* clr_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const float* fz_cld_asy, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband,
    int fz_have_mask, int fz_on,
    const float* pk_play, const float* pk_tlay, const float* pk_tlev,
    const float* pk_tsfc, const float* pk_vmr,
    const int* pk_iatm, const int* pk_jt, const int* pk_jp,
    const float* pk_ftemp, const float* pk_fpress,
    const float* pk_temp_ref, const float* pk_vmr_ref,
    const int* pk_flavor, const int* pk_gpoint_flavor,
    const int* pk_gpoint_bands, const float* pk_planck_fraction,
    const float* pk_totplnk, int pk_ngas, int pk_ntemp, int pk_npres,
    int pk_neta, int pk_nband, int pk_nplanck, int pk_on) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;
  const int nlev = nlay + 1;
  const int top = top_at_1 ? 0 : nlay;
  const int sfc = top_at_1 ? nlay : 0;
  const float d = 1.0f / 0.6096748751f;
  const float pi = 3.14159265358979323846f;
  const RRTMGP_REAL tau_thresh =
      RRTMGP_REAL_SQRT(RRTMGP_REAL_SQRT(RRTMGP_REAL_EPSILON));
  float trans[RRTMGP_MAX_LAYERS];
  float src_up[RRTMGP_MAX_LAYERS];
  // Clear-sky layer terms are stored only where they differ from the
  // all-sky ones (cloudy[lay]); everywhere else the two are the same words.
  float trans_c[RRTMGP_MAX_LAYERS];
  float src_up_c[RRTMGP_MAX_LAYERS];
  unsigned char cloudy[RRTMGP_MAX_LAYERS];
#ifndef GPUWM_AD_MODE
  extern __shared__ float s_fold[];
  int fold_count = 0;
  float* fold_group = s_fold + (threadIdx.x / gpt_tile)
      * (RTE_FOLD_ROWS * (gpt_tile + 1) + RTE_FOLD_ROWS * 2);
#endif

  // pk_on: 0 staged sources read back, 1 in-solver through
  // rrtmgp_planck_common_default.cuh (the workspace route), 2 in-solver
  // through rrtmgp_planck_staged_default.cuh -- the default process's
  // standalone-kernel words, so the staged cubes need not exist.
  const int pk_band = pk_on ? pk_gpoint_bands[gpt] : 0;
  const float pk_dpl = pk_on
      ? __fdiv_rn(__fsub_rn(pk_temp_ref[pk_ntemp - 1], pk_temp_ref[0]),
                  (float)(pk_nplanck - 1))
      : 1.0f;
  const float pk_t0 = pk_on ? pk_temp_ref[0] : 0.0f;
#define PK_AT(L) (pk_on == 2 \
    ? rrtmgp_pks_fraction_at(col, (L), gpt, nlay, pk_ngas, \
        ngpt, pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp, \
        pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, \
        pk_planck_fraction) \
    : rrtmgp_pk_fraction_at(col, (L), gpt, nlay, pk_ngas, \
        ngpt, pk_ntemp, pk_npres, pk_neta, pk_vmr, pk_iatm, pk_jt, pk_jp, \
        pk_ftemp, pk_fpress, pk_vmr_ref, pk_flavor, pk_gpoint_flavor, \
        pk_planck_fraction))
#define PK_B(T) (pk_on == 2 \
    ? rrtmgp_pks_interp((T), pk_band, pk_totplnk, pk_nplanck, pk_nband, \
        pk_t0, pk_dpl) \
    : rrtmgp_pk_interp((T), pk_band, pk_totplnk, pk_nplanck, pk_nband, \
        pk_t0, pk_dpl))
  const int pk_first = top_at_1 ? 0 : nlay - 1;
  float pk_prev = (pk_on && pk_first > 0) ? PK_AT(pk_first - 1) : 0.0f;
  float pk_cur = pk_on ? PK_AT(pk_first) : 0.0f;
  float pk_next = (pk_on && pk_first + 1 < nlay)
      ? PK_AT(pk_first + 1) : 0.0f;

  float dnv = __fdiv_rn(incident_flux[col * ngpt + gpt], pi);
  float dnv_c = dnv;
  rte_fold_emit(part_dn, col, nlev, top, dnv, pi, gl, gpt_tile,
                gpt0, fold_group, fold_count);
  rte_fold_emit(clr_dn, col, nlev, top, dnv_c, pi, gl, gpt_tile,
                gpt0, fold_group, fold_count);
  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? j : nlay - 1 - j;
    const int cell_lay = col * nlay + lay;
    const int cellg = cell_lay * ngpt + gpt;
    const float tau_g = tau[cellg];
    float tau_v = tau_g;
    if (fz_on) {
      const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
      float fz_tc = fz_cld_tau[fz_band];
      if (fz_have_mask) fz_tc = __fmul_rn(fz_tc, (float)fz_mask[cellg]);
      const float fz_oms = __fsub_rn(1.0f, fz_cld_ssa[fz_band]);
      tau_v = __fadd_rn(tau_v, __fmul_rn(fz_tc, fz_oms));
    }
    float lays, lo, hi;
    if (pk_on) {
      lays = __fmul_rn(pk_cur, PK_B(pk_tlay[cell_lay]));
      const float lo_pf = lay == 0
          ? pk_cur : sqrtf(__fmul_rn(pk_prev, pk_cur));
      const float hi_pf = lay + 1 == nlay
          ? pk_cur : sqrtf(__fmul_rn(pk_cur, pk_next));
      lo = __fmul_rn(lo_pf, PK_B(pk_tlev[col * nlev + lay]));
      hi = __fmul_rn(hi_pf, PK_B(pk_tlev[col * nlev + lay + 1]));
    } else {
      lays = lay_source[cellg];
      lo = lev_source[(col * nlev + lay) * ngpt + gpt];
      hi = lev_source[(col * nlev + lay + 1) * ngpt + gpt];
    }
    // Clear-sky layer terms on gas tau (rrtmgp_lw_noscat's expressions).
    float tr_c, inc_c, dec_c;
    {
      const float path = __fmul_rn(tau_g, d);
      const float tr = expf(-path);
      const float fact = path > tau_thresh
          ? __fsub_rn(__fdiv_rn(__fsub_rn(1.0f, tr), path), tr)
          : __fmul_rn(path, __fmaf_rn(
                path, __fmaf_rn(path, 0.125f, -1.0f / 3.0f), 0.5f));
      const float omtr = __fsub_rn(1.0f, tr);
      const float fact2 = __fadd_rn(fact, fact);
      tr_c = tr;
      inc_c = __fmaf_rn(hi, omtr, __fmul_rn(fact2, __fsub_rn(lays, hi)));
      dec_c = __fmaf_rn(lo, omtr, __fmul_rn(fact2, __fsub_rn(lays, lo)));
    }
    float tr_a = tr_c, inc_a = inc_c, dec_a = dec_c;
    const bool cl = __float_as_uint(tau_v) != __float_as_uint(tau_g);
    cloudy[lay] = cl;
    if (cl) {
      const float path = __fmul_rn(tau_v, d);
      const float tr = expf(-path);
      const float fact = path > tau_thresh
          ? __fsub_rn(__fdiv_rn(__fsub_rn(1.0f, tr), path), tr)
          : __fmul_rn(path, __fmaf_rn(
                path, __fmaf_rn(path, 0.125f, -1.0f / 3.0f), 0.5f));
      const float omtr = __fsub_rn(1.0f, tr);
      const float fact2 = __fadd_rn(fact, fact);
      tr_a = tr;
      inc_a = __fmaf_rn(hi, omtr, __fmul_rn(fact2, __fsub_rn(lays, hi)));
      dec_a = __fmaf_rn(lo, omtr, __fmul_rn(fact2, __fsub_rn(lays, lo)));
    }
    trans[lay] = tr_a;
    src_up[lay] = top_at_1 ? dec_a : inc_a;
    if (cl) {
      trans_c[lay] = tr_c;
      src_up_c[lay] = top_at_1 ? dec_c : inc_c;
    }
    if (pk_on) {
      if (top_at_1) {
        pk_prev = pk_cur; pk_cur = pk_next;
        pk_next = lay + 2 < nlay ? PK_AT(lay + 2) : 0.0f;
      } else {
        pk_next = pk_cur; pk_cur = pk_prev;
        pk_prev = lay - 2 >= 0 ? PK_AT(lay - 2) : 0.0f;
      }
    }
    dnv = __fmaf_rn(tr_a, dnv, top_at_1 ? inc_a : dec_a);
    dnv_c = __fmaf_rn(tr_c, dnv_c, top_at_1 ? inc_c : dec_c);
    const int dlev = top_at_1 ? lay + 1 : lay;
    rte_fold_emit(part_dn, col, nlev, dlev, dnv, pi, gl, gpt_tile,
                  gpt0, fold_group, fold_count);
    if (dlev == sfc)
      rte_fold_emit(clr_dn, col, nlev, dlev, dnv_c, pi, gl, gpt_tile,
                    gpt0, fold_group, fold_count, true);
  }

  const int sg = col * ngpt + gpt;
  float pk_sfc;
  if (pk_on) {
    const int pk_sfc_lay =
        pk_play[col * nlay] < pk_play[col * nlay + nlay - 1] ? nlay - 1 : 0;
    pk_sfc = __fmul_rn(PK_AT(pk_sfc_lay), PK_B(pk_tsfc[col]));
  } else {
    pk_sfc = sfc_source[sg];
  }
  const float emis_src = __fmul_rn(sfc_emis[sg], pk_sfc);
  const float om_emis = __fsub_rn(1.0f, sfc_emis[sg]);
  float upv = __fmaf_rn(om_emis, dnv, emis_src);
  float upv_c = __fmaf_rn(om_emis, dnv_c, emis_src);
  rte_fold_emit(part_up, col, nlev, sfc, upv, pi, gl, gpt_tile,
                gpt0, fold_group, fold_count);
  rte_fold_emit(clr_up, col, nlev, sfc, upv_c, pi, gl, gpt_tile,
                gpt0, fold_group, fold_count);
  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? nlay - 1 - j : j;
    const float tr_a = trans[lay], su_a = src_up[lay];
    upv = __fmaf_rn(tr_a, upv, su_a);
    if (cloudy[lay])
      upv_c = __fmaf_rn(trans_c[lay], upv_c, src_up_c[lay]);
    else
      upv_c = __fmaf_rn(tr_a, upv_c, su_a);
    const int ulev = top_at_1 ? lay : lay + 1;
    rte_fold_emit(part_up, col, nlev, ulev, upv, pi, gl, gpt_tile,
                  gpt0, fold_group, fold_count);
    if (ulev == top)
      rte_fold_emit(clr_up, col, nlev, ulev, upv_c, pi, gl, gpt_tile,
                    gpt0, fold_group, fold_count, true);
  }
}
#undef PK_B
#undef PK_AT

// Fold one g-point tile into the running LW flux, ascending g-point order.
extern "C" __global__ void rrtmgp_lw_flux_reduce(
    const float* part_up, const float* part_dn,
    float* flux_up, float* flux_dn,
    int ncol, int nlev, int gpt0, int ntile) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid >= ncol * nlev) return;
  const int lev = tid / ncol;
  const int col = tid - lev * ncol;
  const float pi = 3.14159265358979323846f;
  const int o = col * nlev + lev;
  float su = gpt0 == 0 ? (float)0.0f : (float)flux_up[o];
  float sd = gpt0 == 0 ? (float)0.0f : (float)flux_dn[o];
  for (int g = 0; g < ntile; ++g) {
    const int q = (g * nlev + lev) * ncol + col;
    su += pi * part_up[q];
    sd += pi * part_dn[q];
  }
  flux_up[o] = su;
  flux_dn[o] = sd;
}


// The PIFM (Zdunkowski) layer coefficients of RTE's sw_dif_and_source, in the
// working precision T, written in h = 1 - ssa so that nothing cancels.
//
// THE BREAKAGE (3.0.16): the upstream binary32 form takes
// k = sqrt(max((gamma1 - gamma2) * (gamma1 + gamma2), 1e4 * epsilon)).  For
// a non-absorbing or nearly non-absorbing layer gamma1 - gamma2 is 2 * h and
// cancels to zero, and the floor holds k at 0.0345 in binary32 (1.5e-6 in
// binary64).  A thick water cloud then absorbs sunlight it cannot absorb: a
// tau 40, ssa 1 deck at mu0 0.95 took 50.1 W/m2 of 1293 W/m2 and left the
// surface 73.4 W/m2 where the float64 equations give 90.9 W/m2 (tau 120:
// 110.5 W/m2 absorbed, surface 5.1 against 31.6).  gfs_rrtmgp.cu met the same
// floor and runs its solver in binary64; here the same equations are written
// so binary32 holds them: gamma1 = a + 2h, gamma2 = a, k = 2 sqrt(h (h + a)),
// (1 - e^2) / 2k = H by expm1, and the direct-beam pair through
// P = y e^{-x} (1 - e^{-delta}) / delta, which is finite at k mu0 = 1 where the
// upstream form divides by its epsilon.  Against float64 of the upstream
// equations: within 0.005 W/m2 over ssa 0.999 to 1, tau 2 to 120, mu0 0.25 to
// 0.95 (tests/test_rrtmgp_sw_energy_closure_gpu.py).  The strict unit
// (rrtmgp_rte.cu, wrf_exact) keeps the upstream binary32 build's arithmetic.
//
// Outputs: R, Tr the diffuse reflectance and transmittance; r, t the direct
// beam's reflected and diffusely transmitted parts; b the unscattered beam.
template<class T>
__device__ __forceinline__ void rte_sw_pifm(T tau, T w, T g, T mu,
    T& R, T& Tr, T& r, T& t, T& b) {
  if (mu <= T(0)) mu = T(1);  // no beam: the diffuse pair does not use mu
  // A delta-scaled or combined ssa can round one unit above 1; it is 1.
  if (!(w < T(1))) w = T(1);
  const T h = T(1) - w, a = T(.75) * w * (T(1) - g);
  const T y = tau / mu;
  b = exp(-y);
  if (h == T(0)) {
    const T u = a * tau, den = T(1) + u, q = -expm1(-y);
    if (u <= T(1)) { R = u / den; Tr = T(1) - R; }
    else           { Tr = T(1) / den; R = T(1) - Tr; }
    r = (u + (T(.5) - T(.75) * mu) * q) / den;
    t = ((T(.5) + T(.75) * mu) * q - u * b) / den;
    return;
  }
  const T k = T(2) * sqrt(h * (h + a)), x = k * tau, e = exp(-x);
  const T H = -expm1(-T(2) * x) / (T(2) * k), c = T(.5) * (T(1) + e * e);
  const T den = c + (a + T(2) * h) * H;
  R = a * H / den; Tr = e / den;
  const T m = k * mu, delta = y * (T(1) - m), z = fabs(delta);
  const T P = y * (delta >= T(0) ? e : b) * (z == T(0) ? T(1) : -expm1(-z) / z);
  const T p = T(.5) - T(.75) * mu * g, l = T(1) - p;
  const T a1 = a + T(2) * h * l, a2 = a + T(2) * h * p, s = w / ((T(1) + m) * den);
  r = s * ((a2 + k * p) * H + (p - a2 * mu) * e * P);
  t = s * ((l + a1 * mu) * P - (a1 - k * l) * H * b);
}

// Slim SW two-stream solver: same arithmetic, three fewer column arrays.
//
// The original buffers ten arrays -- 2688 B of LOCAL memory per thread.
// Three of them are avoidable:
//
//   * dif_up is written by the back-substitution and read only by the final
//     store loop, so it stores as it is produced;
//   * dif_dn is a scalar recurrence read one level back, plus that same
//     store;
//   * denom is 1/(1 - rdif*albedo), and BOTH operands are still live in the
//     back-substitution, so recomputing it there is one FMA and one
//     reciprocal against a local round trip.  Same inputs, same operation,
//     same bits.
extern "C" __global__ void rrtmgp_sw_2stream(
    const float* tau, const float* ssa, const float* asym,
    const float* mu0, const float* sfc_alb_dir, const float* sfc_alb_dif,
    const float* inc_flux, float* part_up, float* part_dn, float* part_dir,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile, int top_at_1,
    int zero_g, int warp_fold,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const float* fz_cld_asy, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband,
    int fz_have_mask, int fz_on) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;
  const int nlev = nlay + 1;
  const int top = top_at_1 ? 0 : nlay;
  const int top_lay = top_at_1 ? 0 : nlay - 1;
  const int sfc = top_at_1 ? nlay : 0;
  const int sfc_lay = top_at_1 ? nlay - 1 : 0;
  // Both adding passes read the coefficient quartet together. Use an
  // aligned local vector for it and a pair for albedo/source, preserving
  // every expression and the serial recurrence and g-point fold order.
  RTE_FLOAT4 optics[RRTMGP_MAX_LAYERS];
  float direct[RRTMGP_MAX_LAYERS + 1];
  RTE_FLOAT2 adding[RRTMGP_MAX_LAYERS + 1];  // x: albedo, y: source

  const int spec = col * ngpt + gpt;
  const int base = gl * nlev;
  // Each packed column owns a separate buffer on the folding path.
#ifndef GPUWM_AD_MODE
  extern __shared__ float s_fold[];
  int fold_count = 0;
  float* fold_group = s_fold + (threadIdx.x / gpt_tile)
      * (RTE_FOLD_ROWS * (gpt_tile + 1) + RTE_FOLD_ROWS * 2);
#endif
  direct[top] = inc_flux[spec] * mu0[col * nlay + top_lay];
  for (int j = 0; j < nlay; ++j) {
    const int lay = top_at_1 ? j : nlay - j - 1;
    const int ilev_in = top_at_1 ? lay : lay + 1;
    const int ilev_out = top_at_1 ? lay + 1 : lay;
    const int idx = (col * nlay + lay) * ngpt + gpt;
    float ts, ws, gs;
    if (fz_on) {
      // rrtmgp_finalize_cloud_sw, replicated: `tau`/`ssa` here ARE
      // gas_tau/gas_ssa and `asym` is never read.  Each volatile line in
      // that kernel is one binary FP op, so an explicit __f*_rn intrinsic
      // reproduces its value exactly; the volatiles existed to stop ptxas
      // contracting ACROSS lines, which the intrinsics also forbid.  The
      // bare tail is copied verbatim.
      const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
      float fz_tc = fz_cld_tau[fz_band];
      if (fz_have_mask) fz_tc = fz_tc * (float)fz_mask[idx];
      const float fz_wc = fz_cld_ssa[fz_band];
      const float fz_gc = fz_cld_asy[fz_band];
      const float fz_floor = 3.0f * 1.17549435e-38f;
      const float fz_total_tau = __fadd_rn(tau[idx], fz_tc);
      const float fz_gas_scatter = __fmul_rn(tau[idx], ssa[idx]);
      const float fz_cloud_scatter = __fmul_rn(fz_tc, fz_wc);
      const float fz_scatter = __fadd_rn(fz_gas_scatter, fz_cloud_scatter);
      const float fz_total_ssa = __fdiv_rn(
          fz_scatter, fmaxf(fz_floor, fz_total_tau));
      const float fz_gas_g = __fmul_rn(fz_gas_scatter, 0.0f);
      const float fz_cloud_g = __fmul_rn(fz_cloud_scatter, fz_gc);
      const float fz_gscatter = __fadd_rn(fz_gas_g, fz_cloud_g);
      const float fz_total_g = __fdiv_rn(
          fz_gscatter, fmaxf(fz_floor, fz_scatter));
      const float fz_f = fz_total_g * fz_total_g;
      const float fz_wf = fz_total_ssa * fz_f;
      ts = (1.0f - fz_wf) * fz_total_tau;
      ws = (fz_total_ssa - fz_wf) / fmaxf(fz_floor, 1.0f - fz_wf);
      gs = (fz_total_g - fz_f) / fmaxf(fz_floor, 1.0f - fz_f);
    } else {
      ts = tau[idx];
      ws = ssa[idx];
      gs = zero_g ? 0.0f : asym[idx];
    }
    float rdif_value, tdif_value, rdir, tdir, tnoscat;
    rte_sw_pifm(ts, ws, gs, mu0[col * nlay + lay], rdif_value, tdif_value,
                rdir, tdir, tnoscat);
    float src_up_value = rdir * direct[ilev_in];
    float src_dn_value = tdir * direct[ilev_in];
    direct[ilev_out] = tnoscat * direct[ilev_in];
    if (mu0[col * nlay + lay] <= 0.0f)
      src_up_value = src_dn_value = 0.0f;
    optics[lay] = RTE_MAKE_FLOAT4(rdif_value, tdif_value,
                              src_dn_value, src_up_value);
  }
  const float source_sfc = mu0[col * nlay + sfc_lay] > 0.0f
      ? direct[sfc] * sfc_alb_dir[spec] : 0.0f;

  float dnv, upv;
  if (top_at_1) {
    adding[nlay].x = sfc_alb_dif[spec];
    adding[nlay].y = source_sfc;
    for (int lev = nlay - 1; lev >= 0; --lev) {
      const auto coeff = optics[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev + 1].x);
      adding[lev].x = coeff.x + coeff.y * coeff.y
          * adding[lev + 1].x * dn_;
      adding[lev].y = coeff.w + coeff.y * dn_
          * (adding[lev + 1].y + adding[lev + 1].x * coeff.z);
    }
    dnv = 0.0f;
    upv = dnv * adding[0].x + adding[0].y;
#ifndef GPUWM_AD_MODE
    if (warp_fold) {
      rte_fold_emit(part_up, col, nlev, 0, upv, 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
      rte_fold_emit(part_dn, col, nlev, 0, dnv + direct[0], 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
      rte_fold_emit(part_dir, col, nlev, 0, direct[0], 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
    } else
#endif
    {
      part_up[base * ncol + col] = upv;
      part_dn[base * ncol + col] = dnv + direct[0];
      part_dir[base * ncol + col] = direct[0];
    }
    for (int lev = 1; lev < nlev; ++lev) {
      const int lay = lev - 1;
      const auto coeff = optics[lay];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev].x);
      dnv = (coeff.y * dnv + coeff.x * adding[lev].y + coeff.z) * dn_;
      upv = dnv * adding[lev].x + adding[lev].y;
#ifndef GPUWM_AD_MODE
      if (warp_fold) {
        rte_fold_emit(part_up, col, nlev, lev, upv, 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count);
        rte_fold_emit(part_dn, col, nlev, lev, dnv + direct[lev], 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count);
        rte_fold_emit(part_dir, col, nlev, lev, direct[lev], 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count, lev == sfc);
      } else
#endif
      {
        part_up[(base + lev) * ncol + col] = upv;
        part_dn[(base + lev) * ncol + col] = dnv + direct[lev];
        part_dir[(base + lev) * ncol + col] = direct[lev];
      }
    }
  } else {
    adding[0].x = sfc_alb_dif[spec];
    adding[0].y = source_sfc;
    for (int lev = 0; lev < nlay; ++lev) {
      const auto coeff = optics[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev].x);
      adding[lev + 1].x = coeff.x + coeff.y * coeff.y * adding[lev].x * dn_;
      adding[lev + 1].y = coeff.w + coeff.y * dn_
          * (adding[lev].y + adding[lev].x * coeff.z);
    }
    dnv = 0.0f;
    upv = dnv * adding[nlay].x + adding[nlay].y;
#ifndef GPUWM_AD_MODE
    if (warp_fold) {
      rte_fold_emit(part_up, col, nlev, nlay, upv, 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
      rte_fold_emit(part_dn, col, nlev, nlay, dnv + direct[nlay], 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
      rte_fold_emit(part_dir, col, nlev, nlay, direct[nlay], 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
    } else
#endif
    {
      part_up[(base + nlay) * ncol + col] = upv;
      part_dn[(base + nlay) * ncol + col] = dnv + direct[nlay];
      part_dir[(base + nlay) * ncol + col] = direct[nlay];
    }
    for (int lev = nlay - 1; lev >= 0; --lev) {
      const auto coeff = optics[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev].x);
      dnv = (coeff.y * dnv + coeff.x * adding[lev].y + coeff.z) * dn_;
      upv = dnv * adding[lev].x + adding[lev].y;
#ifndef GPUWM_AD_MODE
      if (warp_fold) {
        rte_fold_emit(part_up, col, nlev, lev, upv, 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count);
        rte_fold_emit(part_dn, col, nlev, lev, dnv + direct[lev], 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count);
        rte_fold_emit(part_dir, col, nlev, lev, direct[lev], 1.0f,
                      gl, gpt_tile, gpt0, fold_group, fold_count, lev == sfc);
      } else
#endif
      {
        part_up[(base + lev) * ncol + col] = upv;
        part_dn[(base + lev) * ncol + col] = dnv + direct[lev];
        part_dir[(base + lev) * ncol + col] = direct[lev];
      }
    }
  }
}

// All-sky AND clear-sky SW in one pass (folding path, default unit,
// bottom-to-top layout only).
//
// The clear-sky solve was rrtmgp_sw_2stream on gas optics with zero band
// cloud (the fused combine with tc = wc = gc = 0) -- a second full solve per
// chunk read only at the top and the surface.  Here each thread derives the
// clear and the all-sky layer optics side by side.  Where the McICA cloud
// adds nothing (tc * 0 = 0, so the combine returns the same three words)
// the layer coefficients are reused, not recomputed; the direct beam, the
// sources it scales and both adding recurrences are carried separately.  The
// all-sky fold is rrtmgp_sw_2stream's level for level; the clear fold keeps
// the top and surface up/down words only.  Every expression below is
// rrtmgp_sw_2stream's, written the same way.
__device__ __forceinline__ void rrtmgp_sw_pair_combine(
    float tau_g, float ssa_g, float fz_tc, float fz_wc, float fz_gc,
    float& ts, float& ws, float& gs) {
  const float fz_floor = 3.0f * 1.17549435e-38f;
  const float fz_total_tau = __fadd_rn(tau_g, fz_tc);
  const float fz_gas_scatter = __fmul_rn(tau_g, ssa_g);
  const float fz_cloud_scatter = __fmul_rn(fz_tc, fz_wc);
  const float fz_scatter = __fadd_rn(fz_gas_scatter, fz_cloud_scatter);
  const float fz_total_ssa = __fdiv_rn(
      fz_scatter, fmaxf(fz_floor, fz_total_tau));
  const float fz_gas_g = __fmul_rn(fz_gas_scatter, 0.0f);
  const float fz_cloud_g = __fmul_rn(fz_cloud_scatter, fz_gc);
  const float fz_gscatter = __fadd_rn(fz_gas_g, fz_cloud_g);
  const float fz_total_g = __fdiv_rn(
      fz_gscatter, fmaxf(fz_floor, fz_scatter));
  const float fz_f = fz_total_g * fz_total_g;
  const float fz_wf = fz_total_ssa * fz_f;
  ts = (1.0f - fz_wf) * fz_total_tau;
  ws = (fz_total_ssa - fz_wf) / fmaxf(fz_floor, 1.0f - fz_wf);
  gs = (fz_total_g - fz_f) / fmaxf(fz_floor, 1.0f - fz_f);
}

__device__ __forceinline__ void rrtmgp_sw_pair_layer(
    float ts, float ws, float gs, float mu0_lay,
    float& rdif_value, float& tdif_value, float& rdir, float& tdir,
    float& tnoscat) {
  rte_sw_pifm(ts, ws, gs, mu0_lay, rdif_value, tdif_value, rdir, tdir, tnoscat);
}

extern "C" __global__ void rrtmgp_sw_2stream_pair(
    const float* tau, const float* ssa,
    const float* mu0, const float* sfc_alb_dir, const float* sfc_alb_dif,
    const float* inc_flux, float* part_up, float* part_dn, float* part_dir,
    float* clr_up, float* clr_dn,
    int ncol, int nlay, int ngpt, int gpt0, int gpt_tile,
    const float* fz_cld_tau, const float* fz_cld_ssa,
    const float* fz_cld_asy, const int* fz_gpt_bands,
    const unsigned char* fz_mask, int fz_nband,
    int fz_have_mask, float zero) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (nlay > RRTMGP_MAX_LAYERS) return;
  const int col = tid / gpt_tile;
  const int gl = tid - col * gpt_tile;
  if (col >= ncol) return;
  const int gpt = gpt0 + gl;
  if (gpt >= ngpt) return;
  const int nlev = nlay + 1;
  const int top = nlay;
  const int top_lay = nlay - 1;
  const int sfc = 0;
  const int sfc_lay = 0;
  RTE_FLOAT4 optics[RRTMGP_MAX_LAYERS];
  float direct[RRTMGP_MAX_LAYERS + 1];
  RTE_FLOAT2 adding[RRTMGP_MAX_LAYERS + 1];
  RTE_FLOAT4 optics_c[RRTMGP_MAX_LAYERS];
  RTE_FLOAT2 adding_c[RRTMGP_MAX_LAYERS + 1];

  const int spec = col * ngpt + gpt;
#ifndef GPUWM_AD_MODE
  extern __shared__ float s_fold[];
  int fold_count = 0;
  float* fold_group = s_fold + (threadIdx.x / gpt_tile)
      * (RTE_FOLD_ROWS * (gpt_tile + 1) + RTE_FOLD_ROWS * 2);
#endif
  direct[top] = inc_flux[spec] * mu0[col * nlay + top_lay];
  float direct_c = direct[top];
  for (int j = 0; j < nlay; ++j) {
    const int lay = nlay - j - 1;
    const int ilev_in = lay + 1;
    const int ilev_out = lay;
    const int idx = (col * nlay + lay) * ngpt + gpt;
    const int fz_band = (col * nlay + lay) * fz_nband + fz_gpt_bands[gpt];
    float fz_tc = fz_cld_tau[fz_band];
    if (fz_have_mask) fz_tc = fz_tc * (float)fz_mask[idx];
    float ts, ws, gs, ts_c, ws_c, gs_c;
    rrtmgp_sw_pair_combine(tau[idx], ssa[idx], fz_tc, fz_cld_ssa[fz_band],
                           fz_cld_asy[fz_band], ts, ws, gs);
    rrtmgp_sw_pair_combine(tau[idx], ssa[idx], zero, zero, zero,
                           ts_c, ws_c, gs_c);
    const float mu0_lay = mu0[col * nlay + lay];
    float rdif_c, tdif_c, rdir_c, tdir_c, tnoscat_c;
    rrtmgp_sw_pair_layer(ts_c, ws_c, gs_c, mu0_lay,
                         rdif_c, tdif_c, rdir_c, tdir_c, tnoscat_c);
    float rdif_a = rdif_c, tdif_a = tdif_c, rdir_a = rdir_c,
          tdir_a = tdir_c, tnoscat_a = tnoscat_c;
    if (__float_as_uint(ts) != __float_as_uint(ts_c)
        || __float_as_uint(ws) != __float_as_uint(ws_c)
        || __float_as_uint(gs) != __float_as_uint(gs_c)) {
      rrtmgp_sw_pair_layer(ts, ws, gs, mu0_lay,
                           rdif_a, tdif_a, rdir_a, tdir_a, tnoscat_a);
    }
    float src_up_value = rdir_a * direct[ilev_in];
    float src_dn_value = tdir_a * direct[ilev_in];
    direct[ilev_out] = tnoscat_a * direct[ilev_in];
    float src_up_c = rdir_c * direct_c;
    float src_dn_c = tdir_c * direct_c;
    direct_c = tnoscat_c * direct_c;
    if (mu0_lay <= 0.0f) {
      src_up_value = src_dn_value = 0.0f;
      src_up_c = src_dn_c = 0.0f;
    }
    optics[lay] = RTE_MAKE_FLOAT4(rdif_a, tdif_a, src_dn_value, src_up_value);
    optics_c[lay] = RTE_MAKE_FLOAT4(rdif_c, tdif_c, src_dn_c, src_up_c);
  }
  const bool lit_sfc = mu0[col * nlay + sfc_lay] > 0.0f;
  const float source_sfc = lit_sfc ? direct[sfc] * sfc_alb_dir[spec] : 0.0f;
  const float source_sfc_c = lit_sfc ? direct_c * sfc_alb_dir[spec] : 0.0f;

  adding[0].x = sfc_alb_dif[spec];
  adding[0].y = source_sfc;
  adding_c[0].x = sfc_alb_dif[spec];
  adding_c[0].y = source_sfc_c;
  for (int lev = 0; lev < nlay; ++lev) {
    {
      const auto coeff = optics[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev].x);
      adding[lev + 1].x = coeff.x + coeff.y * coeff.y * adding[lev].x * dn_;
      adding[lev + 1].y = coeff.w + coeff.y * dn_
          * (adding[lev].y + adding[lev].x * coeff.z);
    }
    {
      const auto coeff = optics_c[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding_c[lev].x);
      adding_c[lev + 1].x =
          coeff.x + coeff.y * coeff.y * adding_c[lev].x * dn_;
      adding_c[lev + 1].y = coeff.w + coeff.y * dn_
          * (adding_c[lev].y + adding_c[lev].x * coeff.z);
    }
  }
  float dnv = 0.0f;
  float upv = dnv * adding[nlay].x + adding[nlay].y;
  float dnv_c = 0.0f;
  float upv_c = dnv_c * adding_c[nlay].x + adding_c[nlay].y;
  rte_fold_emit(part_up, col, nlev, nlay, upv, 1.0f,
                gl, gpt_tile, gpt0, fold_group, fold_count);
  rte_fold_emit(part_dn, col, nlev, nlay, dnv + direct[nlay], 1.0f,
                gl, gpt_tile, gpt0, fold_group, fold_count);
  rte_fold_emit(part_dir, col, nlev, nlay, direct[nlay], 1.0f,
                gl, gpt_tile, gpt0, fold_group, fold_count);
  rte_fold_emit(clr_up, col, nlev, nlay, upv_c, 1.0f,
                gl, gpt_tile, gpt0, fold_group, fold_count);
  rte_fold_emit(clr_dn, col, nlev, nlay, dnv_c + direct[nlay], 1.0f,
                gl, gpt_tile, gpt0, fold_group, fold_count);
  for (int lev = nlay - 1; lev >= 0; --lev) {
    {
      const auto coeff = optics[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding[lev].x);
      dnv = (coeff.y * dnv + coeff.x * adding[lev].y + coeff.z) * dn_;
      upv = dnv * adding[lev].x + adding[lev].y;
    }
    {
      const auto coeff = optics_c[lev];
      const float dn_ = 1.0f / (1.0f - coeff.x * adding_c[lev].x);
      dnv_c = (coeff.y * dnv_c + coeff.x * adding_c[lev].y + coeff.z)
          * dn_;
      upv_c = dnv_c * adding_c[lev].x + adding_c[lev].y;
    }
    rte_fold_emit(part_up, col, nlev, lev, upv, 1.0f,
                  gl, gpt_tile, gpt0, fold_group, fold_count);
    rte_fold_emit(part_dn, col, nlev, lev, dnv + direct[lev], 1.0f,
                  gl, gpt_tile, gpt0, fold_group, fold_count);
    rte_fold_emit(part_dir, col, nlev, lev, direct[lev], 1.0f,
                  gl, gpt_tile, gpt0, fold_group, fold_count);
    if (lev == sfc) {
      rte_fold_emit(clr_up, col, nlev, lev, upv_c, 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count);
      rte_fold_emit(clr_dn, col, nlev, lev, dnv_c + direct_c, 1.0f,
                    gl, gpt_tile, gpt0, fold_group, fold_count, true);
    }
  }
}

// Fold one g-point tile into the running SW fluxes, ascending g-point order.
extern "C" __global__ void rrtmgp_sw_flux_reduce(
    const float* part_up, const float* part_dn, const float* part_dir,
    float* flux_up, float* flux_dn, float* flux_dir,
    int ncol, int nlev, int gpt0, int ntile) {
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid >= ncol * nlev) return;
  const int lev = tid / ncol;
  const int col = tid - lev * ncol;
  const int o = col * nlev + lev;
  float su = gpt0 == 0 ? (float)0.0f : (float)flux_up[o];
  float sd = gpt0 == 0 ? (float)0.0f : (float)flux_dn[o];
  float sr = gpt0 == 0 ? (float)0.0f : (float)flux_dir[o];
  for (int g = 0; g < ntile; ++g) {
    const int q = (g * nlev + lev) * ncol + col;
    su += part_up[q];
    sd += part_dn[q];
    sr += part_dir[q];
  }
  flux_up[o] = su;
  flux_dn[o] = sd;
  flux_dir[o] = sr;
}
