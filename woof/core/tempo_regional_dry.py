"""TEMPO dry-column skip for limited-area runs in fast numerics (experimental, opt-in).

Switch: ``WOOF_TEMPO_REGIONAL_DRY=1`` together with ``GPUWM_FWD_SPEED=1``.  Unset (the default), nothing here
runs: :func:`woof.core.tempo._runtime` builds the plain :class:`woof.core.tempo_runtime.TempoRuntime` exactly
as before.  Set in strict numerics, the first TEMPO call refuses by name.

What it does.  In fast numerics a binary32 TEMPO call with the theta interface and direct outputs (the regional
hrrrv5 route) already sorts its columns (precipitating, cloudy, clear) and runs every one of them through the
column kernel.  Here one classifier kernel looks at each column first.  A column is *admitted dry* when every
hydrometeor mass (qc, qr, qi, qs, qg) is binary +0.0 at every level, its temperature, pressure and Exner are finite
and positive, and it is not supersaturated over water or ice at any level (the column kernel's own test,
tempo_column.cuh).  For an admitted column the classifier writes what the column kernel would write (theta back
through Exner, the number concentrations and hail volume zeroed, reflectivity -35 dBZ, the radii 0, the eight
surface amounts 0, the nwfa emission added at the lowest level) and the column is not packed, run or unpacked.
Every other column goes through the published pack, column and unpack kernels of the runtime's own compiled
module, unchanged, over the active columns only.

Why it is a separate module.  ``woof/core/tempo_runtime.py`` is pinned by the gfs_v17 derivative twin
(woof/ad/gfs_v17/PINS.json) and the kernel manifest; the routing therefore lives in a subclass here, and the
published kernels are reused rather than recompiled.

Provenance.  The classifier is Track 15's ``tempo_t15_classify_clear_regional`` (with its prefix and scatter
kernels) from the outside builder's speed sprint of 2 December 2026 (patch sha256 738b0984e925...), audited
there in five rounds; its regional routing (which edited tempo_runtime.py) is rewritten here.

Not taken (falls back to the published path): the runtime's first call, a call under CUDA graph capture, the ML subgrid cloud radii
(``ml_for_bl_nc``), the fused GFS v17 kernel's calls, ``WOOF_TEMPO_COMPACT=0``, and any call whose field,
output or emission arrays overlap in device memory (the classifier reads some fields while it writes others).
"""

from __future__ import annotations

import atexit
import os
import sys

import cupy as cp
import numpy as np

from woof.core import tempo_runtime as _tr

__all__ = ["SWITCH", "RegionalDryTempoRuntime", "enabled", "kernel_source", "overlapping"]

SWITCH = "WOOF_TEMPO_REGIONAL_DRY"
_ON = ("1", "true", "yes", "on")
#: Process totals, printed once at exit on stderr when the skip ran: the run's own receipt of what it skipped.
TOTALS = {"calls": 0, "skip_calls": 0, "columns": 0, "dry_columns": 0, "published_route": {}}


def _report() -> None:
    if TOTALS["calls"]:
        print(f"woof: TEMPO regional dry-column skip ({SWITCH}=1): {TOTALS['skip_calls']} of {TOTALS['calls']} calls "
              f"took the skip, {TOTALS['dry_columns']} of {TOTALS['columns']} columns skipped; published route: "
              f"{TOTALS['published_route']}", file=sys.stderr, flush=True)


atexit.register(_report)


def _fast_numerics(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get("GPUWM_FWD_SPEED", "").strip().lower() in _ON


def enabled(environ=None) -> bool:
    """Whether the switch is set; set without ``GPUWM_FWD_SPEED=1`` it is refused by name.

    The breakage the refusal prevents: a strict-numerics run that names the switch would otherwise run the
    published path silently and be reported as having run the skip.
    """
    env = os.environ if environ is None else environ
    raw = env.get(SWITCH, "").strip().lower()
    if raw in ("", "0", "off", "false", "no"):
        return False
    if raw not in _ON:
        raise ValueError(f"{SWITCH} must be 1 or 0, got {raw!r}")
    if not _fast_numerics(env):
        raise RuntimeError(f"{SWITCH}=1 runs only in fast numerics (GPUWM_FWD_SPEED=1); unset it for a strict run")
    return True


# Track 15's regional kernels, as delivered (t15_exact_radius_um and the unpack variant are kept for the
# record; the route below uses the published unpack of the runtime's own module).
_KERNELS = r"""
__device__ __forceinline__ int t15_reg_warp_agg_add(int* counter, bool pred) {
  unsigned mask = __ballot_sync(0xffffffffu, pred);
  if (!pred) return -1;
  int lane = threadIdx.x & 31;
  int leader = __ffs(mask) - 1;
  int total = __popc(mask);
  int base = 0;
  if (lane == leader) base = atomicAdd(counter, total);
  base = __shfl_sync(mask, base, leader);
  int rank = __popc(mask & ((1u << lane) - 1u));
  return base + rank;
}

// Bucket 0: precipitating (qr/qs/qg > 1e-12f) -> active
// Bucket 1: cloudy or non-admitted dry (any mass != +0.0f, supersaturated, non-finite) -> active
// Bucket 2: admitted dry clear column, written here and never packed, run or unpacked.
extern "C" __global__ void tempo_t15_classify_clear_regional(
    const float* __restrict__ blob, TempoCtx C,
    float* __restrict__ th_g, const float* __restrict__ p_g,
    const float* __restrict__ pii_g, const float* __restrict__ qv_g,
    float* __restrict__ qc_g, float* __restrict__ qr_g,
    float* __restrict__ qi_g, float* __restrict__ qs_g,
    float* __restrict__ qg_g, float* __restrict__ ni_g,
    float* __restrict__ nr_g, float* __restrict__ nc_g,
    float* __restrict__ nwfa_g, float* __restrict__ ng_g,
    float* __restrict__ qb_g,
    const float* __restrict__ emission, double dt,
    int nz, int nt,
    double* __restrict__ sfc,
    float* __restrict__ refl_out,
    float* __restrict__ effc_out, float* __restrict__ effi_out, float* __restrict__ effs_out,
    unsigned char* __restrict__ bucket, int* __restrict__ counts) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  bool in_range = (c < nt);
  int b = 2;
  if (in_range) {
    const long long g = (long long)c;
    TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
    const float r1 = PS(r1), eps = PS(eps), t0 = PS(t0), min_qv = PS(min_qv);
    bool has_precip = false;
    bool all_zero_mass = (r1 > 0.0f) && isfinite((float)dt) && ((float)dt > 0.0f);
    for (int k = 0; k < nz; ++k) {
      long long o = (long long)k * nt + g;
      float r = qr_g[o], s = qs_g[o], gr = qg_g[o];
      if (r > 1.0e-12f || s > 1.0e-12f || gr > 1.0e-12f) {
        has_precip = true;
        all_zero_mass = false;
        break;
      }
      float cl = qc_g[o], ic = qi_g[o];
      if (all_zero_mass) {
        if ((__float_as_uint(cl) | __float_as_uint(r) | __float_as_uint(ic)
             | __float_as_uint(s) | __float_as_uint(gr)) != 0u) {
          all_zero_mass = false;
        }
      }
    }
    if (has_precip) {
      b = 0;
    } else if (!all_zero_mass) {
      b = 1;
    } else {
      bool admit_dry = true;
      for (int k = 0; k < nz; ++k) {
        long long o = (long long)k * nt + g;
        float th_v = th_g[o];
        float pii_v = __ldg(&pii_g[o]);
        float pres_k = __ldg(&p_g[o]);
        float qv_raw = qv_g[o];
        float temp_k = th_v * pii_v;
        if (!isfinite(temp_k) || !isfinite(pres_k) || !isfinite(qv_raw) || !isfinite(pii_v)
            || temp_k <= 0.0f || pres_k <= 0.0f || pii_v <= 0.0f) {
          admit_dry = false;
          break;
        }
        float qv_k = tmax(min_qv, qv_raw);
        float tempc = temp_k - t0;
        float qvsi_k = (tempc <= 0.0f) ? calc_rsif(pres_k, temp_k) : calc_rslf(pres_k, temp_k);
        float sati = qv_k / qvsi_k;
        float ssati = sati - 1.0f;
        if (fabsf(ssati) < eps) ssati = 0.0f;
        if (!(ssati <= 0.0f)) {  // > 0 and NaN
          admit_dry = false;
          break;
        }
      }
      if (!admit_dry) {
        b = 1;
      } else {
        const bool aero = C.aerosolaware_flag != 0;
        const bool hail = C.hailaware_flag != 0;
        for (int k = 0; k < nz; ++k) {
          long long o = (long long)k * nt + g;
          float pii_v = __ldg(&pii_g[o]);
          th_g[o] = (th_g[o] * pii_v) / pii_v;
          ni_g[o] = 0.0f;
          nr_g[o] = 0.0f;
          if (aero) nc_g[o] = 0.0f;
          if (hail) {
            ng_g[o] = 0.0f;
            qb_g[o] = 0.0f;
          } else {
            qb_g[o] = (qb_g[o] * 1000.0f) * 1.0e-3f;
          }
          if (refl_out) refl_out[o] = -35.0f;
          if (effc_out) effc_out[o] = 0.0f;
          if (effi_out) effi_out[o] = 0.0f;
          if (effs_out) effs_out[o] = 0.0f;
        }
        if (emission && nz > 0) nwfa_g[g] = nwfa_g[g] + emission[g] * (float)dt;
        for (int m = 0; m < 8; ++m) sfc[(long long)m * nt + g] = 0.0;
        b = 2;
      }
    }
    bucket[c] = (unsigned char)b;
  }
  t15_reg_warp_agg_add(&counts[0], in_range && b == 0);
  t15_reg_warp_agg_add(&counts[1], in_range && b == 1);
}

extern "C" __global__ void tempo_t15_prefix_active(
    const int* __restrict__ counts, int* __restrict__ cursors, int* __restrict__ total_active) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    cursors[0] = 0;
    cursors[1] = counts[0];
    *total_active = counts[0] + counts[1];
  }
}

extern "C" __global__ void tempo_t15_scatter_active(
    const unsigned char* __restrict__ bucket, int ncol,
    int* __restrict__ cursors, int* __restrict__ perm) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  bool in_range = (c < ncol);
  int b = in_range ? (int)bucket[c] : 2;
  int dst0 = t15_reg_warp_agg_add(&cursors[0], in_range && b == 0);
  int dst1 = t15_reg_warp_agg_add(&cursors[1], in_range && b == 1);
  if (in_range) {
    if (b == 0) perm[dst0] = c;
    else if (b == 1) perm[dst1] = c;
  }
}
"""

ENTRY_POINTS = ("tempo_t15_classify_clear_regional", "tempo_t15_prefix_active", "tempo_t15_scatter_active")


def kernel_source(directory) -> str:
    """The published binary32 TEMPO source (woof.core.tempo_fast.kernel_source) followed by the three kernels.

    Only the three entry points are taken from this module; the column work still runs in the runtime's own
    module, so the published column kernel is not recompiled or changed.
    """
    from woof.core.tempo_fast import kernel_source as base

    return base(directory) + "\n" + _KERNELS


def overlapping(arrays) -> bool:
    """Whether any two non-empty device arrays share bytes (Track 15's has_overlapping_device_buffers)."""
    spans = []
    for a in arrays:
        if a is None:
            continue
        nbytes = int(getattr(a, "nbytes", 0))
        if nbytes <= 0:
            continue
        ptr = int(a.data.ptr)
        spans.append((ptr, ptr + nbytes))
    spans.sort()
    return any(spans[i][0] < spans[i - 1][1] for i in range(1, len(spans)))


def _module_options(rt) -> tuple[str, ...]:
    """The options TempoRuntime.__init__ compiles a binary32 (fast_float) module with, read from the same
    inputs, so the three kernels see the same TempoCtx and TempoBlob layout as the runtime's module."""
    directory = rt._directory
    opts = ["-std=c++17", f"-I{directory}", f"-DTEMPO_NZ_MAX={int(rt._nz_max)}"]
    if rt.version != "v3.0.3":
        opts.append(f"-DTEMPO_GEN={_tr._TEMPO_GEN[rt.version]}")
    opts.append(f"-DTEMPO_SOURCE_FINGERPRINT=0x{_tr._source_fingerprint(directory)}")
    if not rt._fmad:
        opts.append("--fmad=false")
    opts.append("-DTEMPO_FAST_FLOAT=1")
    if os.environ.get("WOOF_TEMPO_DEFER_ZERO", "1").strip() != "0":
        opts.append("-DTEMPO_DEFER_ZERO=1")
    opts.append("-DGPUWM_TEMPO_REGIONAL_DRY=1")
    return tuple(opts)


class RegionalDryTempoRuntime(_tr.TempoRuntime):
    """TempoRuntime with the dry-column skip on the binary32 compact route; every other call is the parent's."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._dry_mod = None
        self._dry_ncol = -1
        #: Per call: "dry-skip" or the reason the published route ran; and the last call's column counts.
        self.last_route = None
        self.last_counts = None

    def _dry_module(self):
        if self._dry_mod is None:
            from woof.certify.kernel_manifest import record_module
            source = kernel_source(self._directory)
            options = _module_options(self)
            module = cp.RawModule(code=source, options=options)
            record_module("woof.core.tempo_regional_dry:classify", source=source, options=options, module=module)
            self._dry_mod = module
        return self._dry_mod

    def _route(self, fields, cfg, exner, surface_emission, eff_out, refl_out, skip_coldiag):
        """None when the call takes the skip, else the reason it runs the published route."""
        if not self.fast_float or self.mixed:
            return "not the binary32 column"
        if self.first_call:
            # The column kernel's first call (first_call_main) may initialise state in every column.
            return "first call"
        if exner is None:
            return "no theta interface"
        if not (eff_out is not None or refl_out is not None or skip_coldiag):
            return "no direct outputs"
        if os.environ.get("WOOF_TEMPO_COMPACT", "1").strip() == "0":
            return "WOOF_TEMPO_COMPACT=0"
        if cfg.ml_for_bl_nc:
            return "ML subgrid cloud radii"
        arrs = [fields[n] for n in _tr.STATE_FIELDS]
        if any(a.dtype != np.float32 or not a.flags.c_contiguous for a in arrs):
            return "fields not contiguous binary32"
        if exner.dtype != np.float32 or exner.shape != arrs[0].shape or not exner.flags.c_contiguous:
            return "Exner not matching"
        gfs_fast = (
            self.version == "v3.2.5"
            and not cfg.aerosolaware and not cfg.hailaware and not cfg.hailhyperaware
            and int(cfg.semi_sedi) == 1
            and not cfg.refl10cm_from_melting
            and surface_emission is None
            and arrs[0].shape[0] <= 190
            and _tr.gfs_fast_selected(self.host_constants)
        )
        if gfs_fast:
            return "fused GFS v17 kernel"
        if cp.cuda.get_current_stream().is_capturing():
            return "graph capture"
        outs = list(eff_out) if eff_out is not None else []
        if overlapping(arrs + [exner, surface_emission, refl_out] + outs):
            return "overlapping arrays"
        return None

    def step(self, fields: dict, dt: float, cfg=_tr.TempoConfig(), *,
             exner=None, surface_emission=None, qc_bl=None, fraction_bl=None,
             eff_out=None, refl_out=None, skip_coldiag: bool = False) -> dict:
        enabled()  # strict numerics with the switch set: refused here, by name
        reason = self._route(fields, cfg, exner, surface_emission, eff_out, refl_out, skip_coldiag)
        TOTALS["calls"] += 1
        if reason is not None:
            self.last_route = reason
            TOTALS["published_route"][reason] = TOTALS["published_route"].get(reason, 0) + 1
            return super().step(fields, dt, cfg, exner=exner, surface_emission=surface_emission,
                                qc_bl=qc_bl, fraction_bl=fraction_bl, eff_out=eff_out,
                                refl_out=refl_out, skip_coldiag=skip_coldiag)
        self.last_route = "dry-skip"
        arrs = [fields[n] for n in _tr.STATE_FIELDS]
        nz, ny, nx = arrs[0].shape
        if surface_emission is not None and (surface_emission.dtype != np.float32
                                             or surface_emission.shape != (ny, nx)
                                             or not surface_emission.flags.c_contiguous):
            raise ValueError("TEMPO emission requires the float32 theta interface and matching surface shape")
        if nz > self.nz_max:
            raise ValueError(f"nz={nz} exceeds TEMPO_NZ_MAX={self.nz_max}")
        effc_out = effi_out = effs_out = None
        if eff_out is not None:
            if len(eff_out) != 3:
                raise ValueError("TEMPO direct effective radii require the float32 adapter and a 3-tuple (effc, effi, effs)")
            effc_out, effi_out, effs_out = eff_out
            for arr in (effc_out, effi_out, effs_out):
                if arr is not None and (arr.dtype != np.float32 or arr.shape != arrs[0].shape
                                        or not arr.flags.c_contiguous):
                    raise ValueError("TEMPO direct effective radius outputs must be contiguous float32 matching host fields")
        if refl_out is not None and (refl_out.dtype != np.float32 or refl_out.shape != arrs[0].shape
                                     or not refl_out.flags.c_contiguous):
            raise ValueError("TEMPO direct reflectivity output must be contiguous float32 matching host fields")
        ncol = ny * nx
        which = [_tr.STATE_FIELDS.index(n) for n in _tr.UPDATED_FIELDS]
        ptrs, out_ptrs, which_d = self._pointer_tables(arrs, [fields[n] for n in _tr.UPDATED_FIELDS], which)
        sfc = cp.empty((len(_tr.SURFACE_DIAGS), ny, nx), dtype=cp.float64)

        # The TempoCtx exactly as TempoRuntime.step fills it (tests/test_tempo_regional_dry.py checks the lines).
        ctx = np.zeros(1, dtype=self.ctx_dtype)
        ctx["global_dt"] = dt
        ctx["global_inverse_dt"] = 1.0 / dt
        ctx["aerosolaware_flag"] = int(cfg.aerosolaware)
        ctx["hailaware_flag"] = int(cfg.hailaware)
        ctx["semi_sedi_flag"] = int(cfg.semi_sedi)
        ctx["semi_sedi_decfl"] = int(cfg.semi_sedi_decfl)
        ctx["refl10cm_from_melting_flag"] = int(cfg.refl10cm_from_melting)
        ctx["cloud_condensation_flag"] = int(cfg.cloud_condensation)
        ctx["refl10cm_flag"] = int(cfg.refl10cm)
        ctx["re_cloud_flag"] = int(cfg.re_cloud)
        ctx["re_ice_flag"] = int(cfg.re_ice)
        ctx["re_snow_flag"] = int(cfg.re_snow)
        ctx["max_hail_diameter_flag"] = int(cfg.max_hail_diameter)
        ctx["first_call_main"] = int(self.first_call)
        self.limiter = _tr.rain_snow_limiter(cfg.rain_snow_limiter, self.host_constants)
        ctx["rain_snow_closed_flag"] = _tr.closed_flag(self.limiter, self.host_constants)
        if self.version == "v3.2.5":
            ctx["hailhyperaware_flag"] = int(cfg.hailaware and cfg.hailhyperaware)
            ctx["diagnostic_aerosols_flag"] = 0

        null_ptr = np.uint64(0)
        if self._dry_ncol != ncol:
            self._dry_bucket = cp.empty(ncol, dtype=cp.uint8)
            self._dry_perm = cp.empty(ncol, dtype=cp.int32)
            self._dry_counts = cp.empty(2, dtype=cp.int32)
            self._dry_cursors = cp.empty(2, dtype=cp.int32)
            self._dry_total = cp.empty(1, dtype=cp.int32)
            self._dry_ncol = ncol
        self._dry_counts.fill(0)
        mod = self._dry_module()
        cgrid = ((ncol + 255) // 256,)
        # Emission: the published route adds it in pack (surface_emission_before) or unpack (after); for an
        # active column that stays so.  The classifier adds it to an admitted dry column's lowest level, the same
        # binary32 sum, once.
        before = surface_emission if cfg.surface_emission_before else None
        after = None if cfg.surface_emission_before else surface_emission
        mod.get_function("tempo_t15_classify_clear_regional")(
            cgrid, (256,), (
                self.blob, ctx,
                fields["t"], fields["p"], exner, fields["qv"],
                fields["qc"], fields["qr"], fields["qi"], fields["qs"], fields["qg"],
                fields["ni"], fields["nr"], fields["nc"], fields["nwfa"],
                fields["ng"], fields["qb"],
                surface_emission if surface_emission is not None else null_ptr,
                np.float64(dt), np.int32(nz), np.int32(ncol),
                sfc,
                refl_out if refl_out is not None else null_ptr,
                effc_out if effc_out is not None else null_ptr,
                effi_out if effi_out is not None else null_ptr,
                effs_out if effs_out is not None else null_ptr,
                self._dry_bucket, self._dry_counts,
            ))
        mod.get_function("tempo_t15_prefix_active")(
            (1,), (1,), (self._dry_counts, self._dry_cursors, self._dry_total))
        mod.get_function("tempo_t15_scatter_active")(
            cgrid, (256,), (self._dry_bucket, np.int32(ncol), self._dry_cursors, self._dry_perm))
        active = int(self._dry_total.item())
        self.last_counts = {"columns": ncol, "active": active, "dry": ncol - active}
        TOTALS["skip_calls"] += 1
        TOTALS["columns"] += ncol
        TOTALS["dry_columns"] += ncol - active
        perm = self._dry_perm
        # The published kernels of this runtime's own module, as TempoRuntime.step's compact route runs them.
        pack = self.module.get_function("tempo_pack_adapter_perm")
        kern = self.module.get_function("tempo_columns_perm")
        unpack = self.module.get_function("tempo_unpack_adapter_direct_perm")
        tpb = self.threads_per_block
        for c0 in range(0, active, self.batch):
            n = min(self.batch, active - c0)
            cols, work = self._buffers(n)
            grid = ((n + tpb - 1) // tpb,)
            dims = (np.int32(nz), np.int32(ncol), np.int32(c0), np.int32(n))
            pack(grid, (tpb,), (ptrs, exner, before if before is not None else null_ptr,
                                np.float64(dt), *dims, perm, cols))
            kern(grid, (tpb,), (self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0),
                                perm, cols, work, null_ptr, null_ptr, np.int32(ncol)))
            unpack(grid, (tpb,), (out_ptrs, which_d, np.int32(len(which)),
                                  exner, after if after is not None else null_ptr,
                                  np.float64(dt), *dims, perm, cols, work, sfc,
                                  refl_out if refl_out is not None else null_ptr,
                                  effc_out if effc_out is not None else null_ptr,
                                  effi_out if effi_out is not None else null_ptr,
                                  effs_out if effs_out is not None else null_ptr))
        self.first_call = False
        return {"surface": dict(zip(_tr.SURFACE_DIAGS, sfc)), "column": {}}
