"""WOOF-ArWen+'s TEMPO v3.2.5 in binary32 with dry columns skipped (``ARWEN_PLUS=1``, ``mp_physics = 900``).

Experimental, opt-in, off by default (woof.core.arwen_plus).  The physics is TEMPO's own headers
(woof/core/kernels/tempo325), read at load through the tiled binary32 form that ``GPUWM_FWD_SPEED`` uses
(woof.core.tempo_fast) with these changes, each found by its own text and refused if that text moved:

* the remaining binary64 math library calls (gamma function, Exner power) in binary32;
* the fallspeed, sedimentation and diagnostic rows laid over the process rates, which are dead by then, so a
  column's work block is about a sixth smaller;
* a column with cloud or ice but no rain, snow or graupel zeroes, checks and sums only the 15 rates it can have;
* columns are sorted on the card into precipitating, cloudy and dry.  A dry column keeps its state (values under
  the scheme's own threshold are cleared as the scheme clears them) and takes no work block;
* the Exner, theta and layer-depth preparation is one launch.

The first call of a run, and a call without the aerosol and hail species, take the ordinary runtime.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import cupy as cp
import numpy as np

from woof.core import arwen_plus
from woof.core import constants as c
from woof.core import tempo_fast as _tf
from woof.core import tempo_runtime as _tr

PART = "ARWEN_PLUS_TEMPO"

__all__ = ["PART", "ArwenPlusTempoRuntime", "enabled", "fused_prep", "kernel_source"]


def enabled(version: str, mixed: bool) -> bool:
    """Whether the runtime of TEMPO ``version`` is this one: the part is on, v3.2.5, not the mixed precision."""
    return version == "v3.2.5" and not mixed and arwen_plus.on(PART)


# ---------------------------------------------------------------------------
# Fused prep & post-step 2D surface kernels for tempo.apply()
# ---------------------------------------------------------------------------
_AUX_SRC = r"""
extern "C" __global__ void tempo_arwen_prep_f32(
    const float* __restrict__ thb,
    const float* __restrict__ thp,
    const float* __restrict__ p,
    const float* __restrict__ phb,
    const float* __restrict__ php,
    float* __restrict__ th_out,
    float* __restrict__ pii_out,
    float* __restrict__ dz_out,
    int nz, int ncol,
    int thb_1d, int phb_1d,
    float p0, float rcp, float inv_g) {
  long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  long long total = (long long)nz * ncol;
  if (idx >= total) return;
  int k = (int)(idx / ncol);
  float thb_v = thb_1d ? __ldg(&thb[k]) : thb[idx];
  th_out[idx] = thb_v + thp[idx];
  float pk = p[idx];
  pii_out[idx] = powf(__fdiv_rn(pk, p0), rcp);
  long long idx_up = idx + (long long)ncol;
  float phb0 = phb_1d ? __ldg(&phb[k]) : phb[idx];
  float phb1 = phb_1d ? __ldg(&phb[k + 1]) : phb[idx_up];
  dz_out[idx] = ((phb1 + php[idx_up]) - (phb0 + php[idx])) * inv_g;
}
"""

_AUX_MOD: dict[int, cp.RawModule] = {}


def _aux_module():
    dev_id = int(cp.cuda.Device().id)
    mod = _AUX_MOD.get(dev_id)
    if mod is None:
        mod = cp.RawModule(code=_AUX_SRC, options=("-std=c++17",))
        mod.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.arwen_plus_tempo:aux", source=_AUX_SRC, options=("-std=c++17",), module=mod)
        _AUX_MOD[dev_id] = mod
    return mod


def fused_prep(state, th_out, pii_out, dz_out, p0: float, rcp: float, g: float) -> None:
    """Theta, Exner and layer depth for TEMPO in one launch."""
    nz, ny, nx = state.p.shape
    ncol = ny * nx
    total = nz * ncol
    tpb = 256
    blocks = (total + tpb - 1) // tpb
    mod = _aux_module()
    phb_1d = 1 if state.phb.ndim == 1 else 0
    p0_f = np.float32(p0)
    rcp_f = np.float32(rcp)
    inv_g = np.float32(1.0 / float(g))
    mod.get_function("tempo_arwen_prep_f32")((blocks,), (tpb,), (
        state.thb, state.thp, state.p, state.phb, state.php, th_out, pii_out, dz_out,
        np.int32(nz), np.int32(ncol), np.int32(state.thb.ndim == 1), np.int32(phb_1d), p0_f, rcp_f, inv_g))


# ---------------------------------------------------------------------------
# The column kernels.
# ---------------------------------------------------------------------------
# The binary64 overloads the tiled binary32 headers still call.
_FP32_LIBM_SUBS = (
    (re.compile(r"\btgamma\s*\("), "arwen_tgammaf_f32("),
    (re.compile(r"\btrunc\s*\("), "truncf("),
    (re.compile(r"\bfabs\s*\("), "fabsf("),
    (re.compile(r"\bsqrt\s*\("), "sqrtf("),
    (re.compile(r"\bcopysign\s*\("), "copysignf("),
)

_ARWEN_TGAMMAF_HELPER = r"""
TEMPO_HD float arwen_tgammaf_f32(float z) {
  // Lanczos g=5 approximation for z > 0 (< 2e-7 rel err).
  if (z <= 0.0f) return 1.0f;
  const float p0 =  1.000000000190015f;
  const float p1 = 76.18009172947146f;
  const float p2 = -86.50532032941677f;
  const float p3 = 24.01409824083091f;
  const float p4 = -1.231739572450155f;
  const float p5 =  0.1208650973866179e-2f;
  const float p6 = -0.5395239384953e-5f;
  float x = p0 + p1 / z + p2 / (z + 1.0f) + p3 / (z + 2.0f)
          + p4 / (z + 3.0f) + p5 / (z + 4.0f) + p6 / (z + 5.0f);
  float t = z + 4.5f;
  return 2.50662827f * x * expf((z - 0.5f) * logf(t) - t);
}
"""

_T1_SUBL_HELPER = r"""
TEMPO_HD float arwen_t1_subl_k(const TempoParams& P, float rho_k, float temp_k,
    float qvsi_k, float tcond_k, float diffu_k, float ssati_k) {
  const float lsub = PS(lsub), orv = PS(orv);
  float otemp = 1.0f / temp_k;
  float rvs = rho_k * qvsi_k;
  float fac = otemp * (lsub * otemp * orv - 1.0f);
  float rvs_p = rvs * fac;
  float rvs_pp = rvs * (fac * fac + (-2.0f * lsub * otemp * otemp * otemp * orv) + otemp * otemp);
  float gamsc = lsub * diffu_k / tcond_k * rvs_p;
  float gfac = gamsc / (1.0f + gamsc);
  float alphsc = 0.5f * gfac * gfac * rvs_pp / rvs_p * rvs / rvs_p;
  alphsc = tmax(1.0e-9f, alphsc);
  float xsat = ssati_k;
  if (fabsf(xsat) < 1.0e-9f) xsat = 0.0f;
  float ax = alphsc * xsat;
  return 4.0f * PS(pi) * (1.0f - ax + 2.0f * ax * ax - 5.0f * ax * ax * ax) / (1.0f + gamsc);
}
"""

_ARWEN_TEND_SPLIT = """
// Phase-B-only tendency arrays (76 arrays, dead after line 1328).
#define TEMPO_TEND_PHASEB_FIELDS(TT) \\
  TT(prr_wau) TT(pnr_wau) TT(pnc_wau) TT(prr_rcw) TT(pnc_rcw) TT(pnr_rcr) \\
  TT(prs_scw) TT(pnc_scw) TT(png_scw) TT(pbg_scw) TT(prg_gcw) TT(pnc_gcw) TT(pbg_gcw) \\
  TT(pri_ihm) TT(pni_ihm) TT(prs_ihm) TT(prg_ihm) TT(prg_scw) \\
  TT(prr_rcs) TT(pnr_rcs) TT(prg_rcs) TT(png_rcs) TT(prs_rcs) TT(pbg_rcs) \\
  TT(prr_rcg) TT(pnr_rcg) TT(prg_rcg) TT(png_rcg) TT(pbg_rcg) \\
  TT(pri_inu) TT(pni_inu) TT(pri_iha) TT(pni_iha) \\
  TT(pri_wfz) TT(pni_wfz) \\
  TT(prg_rfz) TT(png_rfz) TT(pnr_rfz) TT(pri_rfz) TT(pni_rfz) TT(pbg_rfz) \\
  TT(prs_sde) TT(pri_ide) TT(pni_ide) TT(prs_ide) TT(prg_gde) TT(png_gde) \\
  TT(pni_iau) TT(prs_iau) \\
  TT(pbg_sml) TT(pbg_gml) TT(pnr_sml) TT(pnr_gml) \\
  TT(prr_rci) TT(pnr_rci) TT(pri_rci) TT(pni_rci) TT(prg_rci) TT(png_rci) TT(pbg_rci) \\
  TT(pni_sci) TT(prs_sci) \\
  TT(pna_rca) TT(pna_sca) TT(pna_gca) TT(pnd_rcd) TT(pnd_scd) TT(pnd_gcd) \\
  TT(prr_hml) TT(pnr_hml) TT(prh_hcw) TT(pnc_hcw) TT(prh_rch) TT(prr_rch) TT(pnr_rch) TT(prh_hde)

struct TempoTend {
  // Always-live / Phase-C tendency members (6 arrays, never aliased: prr_sml in snow_fallspeed,
  // prr_gml in rain_evaporation, prw_vcd/pnc_wcd/prv_rev/pnr_rev in cloud_condensation/rain_evap)
  TCol<float> prr_sml, prr_gml, prw_vcd, pnc_wcd, prv_rev, pnr_rev;
  union {
    struct {
#define TEMPO_TT_B(name) TCol<float> name;
      TEMPO_TEND_PHASEB_FIELDS(TEMPO_TT_B)
#undef TEMPO_TT_B
    };
    struct {
      // Phase-C/D temporaries & diagnostics (34 arrays <= 75 arrays, strictly live after Phase B)
      TCol<float> _xrx, _xnx, _xncx, _xngx, _xqbx, _ncsave;
      TCol<float> _vtrr, _vtnr, _vtrs, _vtri, _vtni, _vtrg, _vtng, _vtrc, _vtnc, _vtrh;
      TCol<float> _sl_zi, _sl_wi, _sl_za, _sl_dza, _sl_qa, _sl_qmi, _sl_qpi;
      TCol<float> _sl_net_flx, _sl_precip_flx, _sl_rr_save, _sed_r;
      TCol<float> _refl10cm, _re_cloud, _re_ice, _re_snow, _max_hail_diameter;
      TCol<float> _rain_med_vol_diam, _graupel_med_vol_diam, _cloud_number_mixing_ratio;
    };
  };
};
"""

_PHASE_CD_ALIASES = (
    "xrx", "xnx", "xncx", "xngx", "xqbx", "ncsave",
    "vtrr", "vtnr", "vtrs", "vtri", "vtni", "vtrg", "vtng", "vtrc", "vtnc", "vtrh",
    "sl_zi", "sl_wi", "sl_za", "sl_dza", "sl_qa", "sl_qmi", "sl_qpi",
    "sl_net_flx", "sl_precip_flx", "sl_rr_save", "sed_r",
    "refl10cm", "re_cloud", "re_ice", "re_snow", "max_hail_diameter",
    "rain_med_vol_diam", "graupel_med_vol_diam", "cloud_number_mixing_ratio",
)

_ARWEN_WORK_HEAD_REPL = """#define TEMPO_WORK_ARRAYS_PERM(WA) \\
  WA(tten) WA(qvten) WA(qcten) WA(qiten) WA(qrten) WA(qsten) WA(qgten) WA(qbten) \\
  WA(niten) WA(nrten) WA(ncten) WA(ngten) WA(nwfaten) WA(nifaten) \\
  WA(temp) WA(pres) WA(qv) WA(rho) WA(rhof) WA(rhof2) WA(qvs) WA(qvsi) WA(delqvs) \\
  WA(satw) WA(sati) WA(ssatw) WA(ssati) WA(diffu) WA(visco) WA(vsc2) WA(tcond) \\
  WA(lvap) WA(ocp) WA(lvt2) \\
  WA(rc) WA(ri) WA(rr) WA(rs) WA(rg) WA(rb) WA(ni) WA(nr) WA(nc) WA(ng) WA(nwfa) WA(nifa) \\
  WA(ilamc) WA(ilami) WA(ilamr) WA(ilamg) WA(mvd_r) WA(mvd_c) WA(mvd_g) WA(qhten) WA(rh) WA(nh) WA(qh1d) WA(ilamh) WA(hail_fraction) \\
  WA(smob) WA(smo2) WA(smo1) WA(smo0) WA(smoc) WA(smoe) WA(smof) WA(smog) WA(ns) WA(smoz) \\
  WA(vtboost)

struct TempoWork {
#define TEMPO_WA_MEMBER(name) TCol<float> name;
  TEMPO_WORK_ARRAYS_PERM(TEMPO_WA_MEMBER)
#undef TEMPO_WA_MEMBER
"""

_CLOUD_ONLY_HELPERS = r"""
TEMPO_HDN inline void check_over_depletion_cloud_only(const TempoParams& P, const TempoCtx& C, int nz,
    const TSP<const float> rho, const TSP<const float> qvsi, const TSP<const float> qv,
    const TSP<const bool> l_qc, const TSP<const float> rc,
    const TSP<const bool> l_qi, const TSP<const float> ri, TempoTend& T) {
  float sump, rate_max, ratio;
  const float eps = PS(eps);
  for (int k = 1; k <= nz; ++k) {
    sump = T.pri_inu[k] + T.pri_ide[k] + T.prs_ide[k] + T.pri_iha[k];
    rate_max = (qv[k] - qvsi[k]) * rho[k] * C.global_inverse_dt * 0.999f;
    if ((sump > eps && sump > rate_max) || (sump < -eps && sump < rate_max)) {
      ratio = rate_max / sump;
      T.pri_inu[k] *= ratio;
      T.pri_ide[k] *= ratio;
      T.pni_ide[k] *= ratio;
      T.prs_ide[k] *= ratio;
      T.pri_iha[k] *= ratio;
    }
    if (l_qc[k]) {
      sump = -T.prr_wau[k] - T.pri_wfz[k];
      rate_max = -rc[k] * C.global_inverse_dt;
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.prr_wau[k] *= ratio;
        T.pri_wfz[k] *= ratio;
        if (C.rain_snow_closed_flag) T.pnr_wau[k] *= ratio;
      }
    }
    if (l_qi[k]) {
      sump = T.pri_ide[k] - T.prs_iau[k];
      rate_max = -ri[k] * C.global_inverse_dt;
      if (sump < rate_max) {
        ratio = rate_max / sump;
        T.pri_ide[k] *= ratio;
        T.prs_iau[k] *= ratio;
      }
    }
  }
}

TEMPO_HDN inline void sum_tendencies_cloud_only(const TempoParams& P, int nz,
    const TSP<const float> rho, const TSP<const float> temp,
    const TSP<const float> lvap, const TSP<const float> ocp,
    const TempoTend& T,
    TSP<float> tten, TSP<float> qvten, TSP<float> qcten, TSP<float> ncten,
    TSP<float> qiten, TSP<float> niten, TSP<float> qsten, TSP<float> qrten, TSP<float> nrten,
    bool* new_qr, bool* new_qs) {
  bool nqr = false, nqs = false;
  for (int k = 1; k <= nz; ++k) {
    float orho = 1.0f / rho[k];
    float lfus2 = PS(lsub) - lvap[k];
    qvten[k] = qvten[k] + (-T.pri_inu[k] - T.pri_iha[k] - T.pri_ide[k] - T.prs_ide[k]) * orho;
    qcten[k] = qcten[k] + (-T.prr_wau[k] - T.pri_wfz[k]) * orho;
    ncten[k] = ncten[k] + (-T.pnc_wau[k] - T.pni_wfz[k]) * orho;
    qiten[k] = qiten[k] + (T.pri_inu[k] + T.pri_iha[k] + T.pri_wfz[k] + T.pri_ide[k] - T.prs_iau[k]) * orho;
    niten[k] = niten[k] + (T.pni_inu[k] + T.pni_iha[k] + T.pni_wfz[k] + T.pni_ide[k] - T.pni_iau[k]) * orho;
    float r_wau = T.prr_wau[k];
    if (r_wau > 0.0f) nqr = true;
    qrten[k] = qrten[k] + r_wau * orho;
    nrten[k] = nrten[k] + T.pnr_wau[k] * orho;
    float s_src = T.prs_iau[k] + T.prs_ide[k];
    if (s_src > 0.0f) nqs = true;
    qsten[k] = qsten[k] + s_src * orho;
    if (temp[k] < PS(t0)) {
      tten[k] = tten[k] + (PS(lsub) * ocp[k] * (T.pri_inu[k] + T.pri_ide[k] + T.prs_ide[k] + T.pri_iha[k])
                           + lfus2 * ocp[k] * T.pri_wfz[k]) * orho;
    }
  }
  *new_qr = nqr;
  *new_qs = nqs;
}

// Cloud-only Phase-1 thermo: skips 6 dead arrays (delqvs, satw, sati, visco, vsc2, lvt2) + calc_rslf(t0)
TEMPO_HDN inline void thermo_vars_cloud_phase1(const TempoParams& P, int nz,
    const TSP<const float> qv, const TSP<const float> temp, const TSP<const float> pres,
    const TSP<const float> rho,
    TSP<float> rhof, TSP<float> rhof2, TSP<float> qvs, TSP<float> qvsi,
    TSP<float> ssatw, TSP<float> ssati, TSP<float> diffu,
    TSP<float> ocp, TSP<float> lvap, TSP<float> tcond, bool* supersaturated) {
  const float t0 = PS(t0), eps = PS(eps);
  *supersaturated = false;
  for (int k = 1; k <= nz; ++k) {
    float tk = temp[k];
    float tempc = tk - t0;
    float rf = sqrtf(PS(rho_not) / rho[k]);
    rhof[k] = rf;
    rhof2[k] = sqrtf(rf);
    float qvs_k = calc_rslf(pres[k], tk);
    qvs[k] = qvs_k;
    float qvsi_k = (tempc <= 0.0f) ? calc_rsif(pres[k], tk) : qvs_k;
    qvsi[k] = qvsi_k;
    float sw = qv[k] / qvs_k - 1.0f;
    float si = qv[k] / qvsi_k - 1.0f;
    if (fabsf(sw) < eps) sw = 0.0f;
    if (fabsf(si) < eps) si = 0.0f;
    ssatw[k] = sw;
    ssati[k] = si;
    if (si > 0.0f) *supersaturated = true;
    diffu[k] = 2.11e-5f * tempo_pow((tk / t0), 1.94f) * (101325.0f / pres[k]);
    ocp[k] = 1.0f / (PS(cp) * (1.0f + 0.887f * qv[k]));
    lvap[k] = PS(lvap0) + (2106.0f - 4218.0f) * tempc;
    tcond[k] = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;
  }
}

// Post-Phase-B thermo: skips 5 dead ice/sat arrays (delqvs, qvsi, satw, sati, ssati) + calc_rsif/calc_rslf(t0).
TEMPO_HDN inline void thermo_vars_post_phaseb(const TempoParams& P, int nz,
    const TSP<const float> qv, const TSP<const float> temp, const TSP<const float> pres,
    const TSP<const float> rho,
    TSP<float> rhof, TSP<float> rhof2, TSP<float> qvs, TSP<float> ssatw,
    TSP<float> diffu, TSP<float> visco, TSP<float> vsc2,
    TSP<float> ocp, TSP<float> lvap, TSP<float> tcond, TSP<float> lvt2) {
  const float t0 = PS(t0), eps = PS(eps);
  for (int k = 1; k <= nz; ++k) {
    float tk = temp[k];
    float otemp = 1.0f / tk;
    float tempc = tk - t0;
    float rf = sqrtf(PS(rho_not) / rho[k]);
    rhof[k] = rf;
    rhof2[k] = sqrtf(rf);
    float qvs_k = calc_rslf(pres[k], tk);
    qvs[k] = qvs_k;
    float sw = qv[k] / qvs_k - 1.0f;
    if (fabsf(sw) < eps) sw = 0.0f;
    ssatw[k] = sw;
    diffu[k] = 2.11e-5f * tempo_pow((tk / t0), 1.94f) * (101325.0f / pres[k]);
    float vis = (tempc >= 0.0f)
        ? (1.718f + 0.0049f * tempc) * 1.0e-5f
        : (1.718f + 0.0049f * tempc - 1.2e-5f * tempc * tempc) * 1.0e-5f;
    visco[k] = vis;
    float ocp_k = 1.0f / (PS(cp) * (1.0f + 0.887f * qv[k]));
    ocp[k] = ocp_k;
    vsc2[k] = sqrtf(rho[k] / vis);
    float lv = PS(lvap0) + (2106.0f - 4218.0f) * tempc;
    lvap[k] = lv;
    tcond[k] = (5.69f + 0.0168f * tempc) * 1.0e-5f * 418.936f;
    lvt2[k] = lv * lv * ocp_k * PS(orv) * otemp * otemp;
  }
}

// Post-condensation/evaporation thermo: only rhof, visco, ocp, lvap are ever read by sedimentation/freeze_melt
TEMPO_HDN inline void thermo_vars_sedi_only(const TempoParams& P, int nz,
    const TSP<const float> qv, const TSP<const float> temp, const TSP<const float> rho,
    TSP<float> rhof, TSP<float> visco, TSP<float> ocp, TSP<float> lvap) {
  const float t0 = PS(t0);
  for (int k = 1; k <= nz; ++k) {
    float tempc = temp[k] - t0;
    rhof[k] = sqrtf(PS(rho_not) / rho[k]);
    visco[k] = (tempc >= 0.0f)
        ? (1.718f + 0.0049f * tempc) * 1.0e-5f
        : (1.718f + 0.0049f * tempc - 1.2e-5f * tempc * tempc) * 1.0e-5f;
    ocp[k] = 1.0f / (PS(cp) * (1.0f + 0.887f * qv[k]));
    lvap[k] = PS(lvap0) + (2106.0f - 4218.0f) * tempc;
  }
}
"""

_DIAG_ZERO_PRE = """  for (int k = 1; k <= nz; ++k) {
    W.refl10cm[k] = -35.0f; W.re_cloud[k] = 0.0f; W.re_ice[k] = 0.0f; W.re_snow[k] = 0.0f;
    W.max_hail_diameter[k] = 0.0f; W.rain_med_vol_diam[k] = 0.0f; W.graupel_med_vol_diam[k] = 0.0f;
    W.cloud_number_mixing_ratio[k] = 0.0f;
  }"""

_DIAG_ZERO_POST = """  // deferred: refl10cm/max_hail_diameter initialized right before Phase-D diags (aliased onto T)"""

_PHASEB_ORIG = """  do_micro = tempo_any(W.l_qc, nz) || tempo_any(W.l_qr, nz) || tempo_any(W.l_qi, nz) ||
             tempo_any(W.l_qs, nz) || tempo_any(W.l_qg, nz) || tempo_any(W.l_qh, nz);
  if (!do_micro && !supersaturated) return;
  W.did_micro = 1;

  if (!C.turn_off_micro_flag) {
    warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T);
    rain_snow_rain_graupel(P, C, nz, W.temp, W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.l_qg,
                           W.rg, W.ng, W.ilamg, W.idx_bg, W.l_qh, W.rh, W.ilamh, T);
    ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nwfa1d, nifa1d,
                   W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T);
    ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu,
                  W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof,
                  W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                  W.l_qh, W.rh, W.nh, W.ilamh, T);
    riming(P, C, nz, W.temp, W.rhof, W.visco, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qs, W.rs,
           W.smo0, W.smob, W.smoc, W.smoe, W.vtboost, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
           W.l_qh, W.rh, W.nh, W.ilamh, T);
    melting(P, C, nz, W.rhof2, W.rho, W.temp, W.qvsi, W.tcond, W.diffu, W.vsc2, W.ssati, W.delqvs,
            W.l_qs, W.rs, W.smof, W.smo0, W.smo1, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
            W.l_qh, W.rh, W.nh, W.ilamh, W.hail_fraction, C.hailhyperaware_flag != 0, T);
    if (nwfa1d != nullptr || nifa1d != nullptr) {
      aerosol_scavenging(P, C, nz, W.temp, W.rho, W.rhof, W.visco, W.nwfa, W.nifa, W.l_qr, W.nr,
                         W.ilamr, W.mvd_r, W.l_qs, W.rs, W.smob, W.smoc, W.smoe, W.l_qg, W.rg, W.ng,
                         W.ilamg, W.idx_bg, T);
    }
  }

  check_over_depletion(P, C, nz, W.rho, W.temp, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, W.l_qr,
                       W.rr, W.l_qs, W.rs, W.l_qg, W.rg, W.l_qh, W.rh, T);
  sum_tendencies(P, C, nz, W.rho, W.temp, W.idx_bg, W.lvap, W.ocp, T, W.tten, W.qvten, W.qcten,
                 W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten, W.qgten, W.ngten, W.qbten,
                 W.qhten);
  if (C.rain_snow_closed_flag) collected_cloud_fusion_heat(P, nz, W.rho, W.temp, W.ocp, T, W.tten);

  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
    tempc = W.temp[k] - t0;
    W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    W.nwfaten[k] = W.nwfaten[k] - (T.pna_rca[k] + T.pna_sca[k] + T.pna_gca[k] + T.pni_iha[k]) / W.rho[k];
    // v3.2.4 #53: the nucleated ice leaves the ice-friendly aerosol
    W.nifaten[k] = W.nifaten[k] - (T.pnd_rcd[k] + T.pnd_scd[k] + T.pnd_gcd[k] + T.pni_inu[k]) / W.rho[k];
  }"""

_PHASEB_ARWEN = """  const bool any_qc0 = tempo_any(W.l_qc, nz);
  const bool any_qi0 = tempo_any(W.l_qi, nz);
  const bool any_qr0 = tempo_any(W.l_qr, nz);
  const bool any_qs0 = tempo_any(W.l_qs, nz);
  const bool any_qg0 = tempo_any(W.l_qg, nz);
  const bool any_qh0 = tempo_any(W.l_qh, nz);
  do_micro = any_qc0 || any_qr0 || any_qi0 || any_qs0 || any_qg0 || any_qh0;
  if (!do_micro && !supersaturated) {
    if (C.refl10cm_flag) { for (int k = 1; k <= nz; ++k) W.T._refl10cm[k] = -35.0f; }
    for (int k = 1; k <= nz; ++k) {
      W.T._re_cloud[k] = 0.0f; W.T._re_ice[k] = 0.0f; W.T._re_snow[k] = 0.0f;
      W.T._max_hail_diameter[k] = 0.0f;
    }
    return;
  }
  W.did_micro = 1;
  const bool cloud_only_phaseb = !(any_qr0 || any_qs0 || any_qg0 || any_qh0);
  bool cloud_new_qr = !cloud_only_phaseb;
  bool cloud_new_qs = !cloud_only_phaseb;
  if (cloud_only_phaseb) {
    for (int k = 1; k <= nz; ++k) {
      T.prr_wau[k] = 0.0f; T.pnr_wau[k] = 0.0f; T.pnc_wau[k] = 0.0f;
      T.pri_inu[k] = 0.0f; T.pni_inu[k] = 0.0f; T.pri_iha[k] = 0.0f; T.pni_iha[k] = 0.0f;
      T.pri_wfz[k] = 0.0f; T.pni_wfz[k] = 0.0f; T.pni_rfz[k] = 0.0f;
      T.pri_ide[k] = 0.0f; T.pni_ide[k] = 0.0f; T.prs_ide[k] = 0.0f;
      T.pni_iau[k] = 0.0f; T.prs_iau[k] = 0.0f;
      T.prr_sml[k] = 0.0f; T.prr_gml[k] = 0.0f;
      T.prw_vcd[k] = 0.0f; T.pnc_wcd[k] = 0.0f; T.prv_rev[k] = 0.0f; T.pnr_rev[k] = 0.0f;
    }
    if (!C.turn_off_micro_flag) {
      if (any_qc0) {
        warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T);
      }
      ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nwfa1d, nifa1d,
                     W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T);
      if (any_qi0) {
        ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu,
                      W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof,
                      W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                      W.l_qh, W.rh, W.nh, W.ilamh, T);
      }
    }
    check_over_depletion_cloud_only(P, C, nz, W.rho, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, T);
    sum_tendencies_cloud_only(P, nz, W.rho, W.temp, W.lvap, W.ocp, T,
                              W.tten, W.qvten, W.qcten, W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten,
                              &cloud_new_qr, &cloud_new_qs);
    for (int k = 1; k <= nz; ++k) {
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      tempc = W.temp[k] - t0;
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      W.nwfaten[k] = W.nwfaten[k] - T.pni_iha[k] / W.rho[k];
      W.nifaten[k] = W.nifaten[k] - T.pni_inu[k] / W.rho[k];
    }
  } else {
#define TEMPO_TT_ZALL(name) for (int k = 1; k <= nz; ++k) T.name[k] = 0.0f;
    TEMPO_TEND_PHASEB_FIELDS(TEMPO_TT_ZALL)
    for (int k = 1; k <= nz; ++k) { T.prr_sml[k] = 0.0f; T.prr_gml[k] = 0.0f; T.prw_vcd[k] = 0.0f; T.pnc_wcd[k] = 0.0f; T.prv_rev[k] = 0.0f; T.pnr_rev[k] = 0.0f; }
#undef TEMPO_TT_ZALL
    if (!C.turn_off_micro_flag) {
      if (any_qc0 || any_qr0) {
        warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T);
      }
      if (any_qr0 && (any_qs0 || any_qg0 || any_qh0)) {
        rain_snow_rain_graupel(P, C, nz, W.temp, W.l_qr, W.rr, W.nr, W.ilamr, W.l_qs, W.rs, W.l_qg,
                               W.rg, W.ng, W.ilamg, W.idx_bg, W.l_qh, W.rh, W.ilamh, T);
      }
      ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nwfa1d, nifa1d,
                     W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T);
      ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu,
                    W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof,
                    W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                    W.l_qh, W.rh, W.nh, W.ilamh, T);
      if (any_qc0 && (any_qs0 || any_qg0 || any_qh0)) {
        riming(P, C, nz, W.temp, W.rhof, W.visco, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qs, W.rs,
               W.smo0, W.smob, W.smoc, W.smoe, W.vtboost, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
               W.l_qh, W.rh, W.nh, W.ilamh, T);
      }
      if (any_qs0 || any_qg0 || any_qh0) {
        melting(P, C, nz, W.rhof2, W.rho, W.temp, W.qvsi, W.tcond, W.diffu, W.vsc2, W.ssati, W.delqvs,
                W.l_qs, W.rs, W.smof, W.smo0, W.smo1, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                W.l_qh, W.rh, W.nh, W.ilamh, W.hail_fraction, C.hailhyperaware_flag != 0, T);
      }
      if ((nwfa1d != nullptr || nifa1d != nullptr) && (any_qr0 || any_qs0 || any_qg0)) {
        aerosol_scavenging(P, C, nz, W.temp, W.rho, W.rhof, W.visco, W.nwfa, W.nifa, W.l_qr, W.nr,
                           W.ilamr, W.mvd_r, W.l_qs, W.rs, W.smob, W.smoc, W.smoe, W.l_qg, W.rg, W.ng,
                           W.ilamg, W.idx_bg, T);
      }
    }
    check_over_depletion(P, C, nz, W.rho, W.temp, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, W.l_qr,
                         W.rr, W.l_qs, W.rs, W.l_qg, W.rg, W.l_qh, W.rh, T);
    sum_tendencies(P, C, nz, W.rho, W.temp, W.idx_bg, W.lvap, W.ocp, T, W.tten, W.qvten, W.qcten,
                   W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten, W.qgten, W.ngten, W.qbten,
                   W.qhten);
    if (C.rain_snow_closed_flag) collected_cloud_fusion_heat(P, nz, W.rho, W.temp, W.ocp, T, W.tten);
    for (int k = 1; k <= nz; ++k) {
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      tempc = W.temp[k] - t0;
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      W.nwfaten[k] = W.nwfaten[k] - (T.pna_rca[k] + T.pna_sca[k] + T.pna_gca[k] + T.pni_iha[k]) / W.rho[k];
      W.nifaten[k] = W.nifaten[k] - (T.pnd_rcd[k] + T.pnd_scd[k] + T.pnd_gcd[k] + T.pni_inu[k]) / W.rho[k];
    }
  }
  // Phase-B T.* is now dead (except prr_sml/prw_vcd/pnc_wcd/prv_rev/pnr_rev); zero fallspeeds on demand
  if (cloud_only_phaseb) {
    for (int k = 1; k <= nz1; ++k) {
      W.T._vtri[k] = 0.0f; W.T._vtni[k] = 0.0f; W.T._vtrc[k] = 0.0f; W.T._vtnc[k] = 0.0f;
    }
    if (cloud_new_qr || cloud_new_qs) {
      for (int k = 1; k <= nz1; ++k) { W.T._vtrr[k] = 0.0f; W.T._vtnr[k] = 0.0f; W.T._vtrs[k] = 0.0f; }
    }
  } else {
    for (int k = 1; k <= nz1; ++k) {
      W.T._vtrr[k] = 0.0f; W.T._vtnr[k] = 0.0f; W.T._vtrs[k] = 0.0f; W.T._vtri[k] = 0.0f; W.T._vtni[k] = 0.0f;
      W.T._vtrc[k] = 0.0f; W.T._vtnc[k] = 0.0f; W.T._vtrg[k] = 0.0f; W.T._vtng[k] = 0.0f; W.T._vtrh[k] = 0.0f;
    }
  }"""

# Additional exact guards for pre-Phase-B smo/hail and post-Phase-B rain/snow checks when absent!
_SMO_INIT_ORIG = """    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
    W.vtboost[k] = 1.0f;"""

_SMO_INIT_ARWEN = """    W.ns[k] = 0.0f; W.vtboost[k] = 1.0f; // W.ns zeroed unconditionally (ice_nucleation:811); smo* on demand"""

_SNOW_INIT_ORIG = """  for (int k = 1; k <= nz; ++k) {
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], &W.ns[k], &W.smo0[k], &W.smo1[k],
                   &W.smo2[k], &W.smoe[k], &W.smof[k], &W.smog[k], nullptr);
    }
  }"""

_SNOW_INIT_ARWEN = """  if (tempo_any(W.l_qs, nz)) {
    for (int k = 1; k <= nz; ++k) {
      W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
      W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
      if (W.l_qs[k]) {
        tc0 = tmin(-0.1f, W.temp[k] - t0);
        snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], &W.ns[k], &W.smo0[k], &W.smo1[k],
                     &W.smo2[k], &W.smoe[k], &W.smof[k], &W.smog[k], nullptr);
      }
    }
  }"""

_HAIL_SPLIT_ORIG = """  // hail split from graupel (v3.2.0 #48), main.F90:418-445
  for (int k = 1; k <= nz; ++k) {
    W.qh1d[k] = 0.0f;
    W.hail_fraction[k] = 0.0f;
    W.l_qh[k] = false;
  }
  if (C.hailhyperaware_flag) {
    compute_hail_fraction(P, nz, W.l_qg, qg1d, W.mvd_g, W.idx_bg, qr1d, qc1d, W.temp, W.tcond,
                          W.diffu, W.delqvs, W.qh1d, W.hail_fraction);
  }
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);
  bool any_qh = false;
  for (int k = 1; k <= nz; ++k) {
    if (W.l_qh[k]) {
      any_qh = true;
      qg1d[k] = qg1d[k] - W.qh1d[k];
      // hyperaware is forced off without hail-aware (tempo_init), so ng1d
      // and qb1d are present whenever l_qh is set
      ng1d[k] = ng1d[k] - W.nh[k] / W.rho[k];
      qb1d[k] = qb1d[k] - W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
      W.qgten[k] = 0.0f;
      W.ngten[k] = 0.0f;
      W.qbten[k] = 0.0f;
    }
  }
  if (any_qh) {
    graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                             W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  }"""

_HAIL_SPLIT_ARWEN = """  // hail split from graupel (exact skip when l_qg is false everywhere)
  for (int k = 1; k <= nz; ++k) {
    W.qh1d[k] = 0.0f;
    W.l_qh[k] = false;
  }
  if (tempo_any(W.l_qg, nz)) {
    for (int k = 1; k <= nz; ++k) W.hail_fraction[k] = 0.0f;
    if (C.hailhyperaware_flag) {
      compute_hail_fraction(P, nz, W.l_qg, qg1d, W.mvd_g, W.idx_bg, qr1d, qc1d, W.temp, W.tcond,
                            W.diffu, W.delqvs, W.qh1d, W.hail_fraction);
    }
    hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);
    bool any_qh = false;
    for (int k = 1; k <= nz; ++k) {
      if (W.l_qh[k]) {
        any_qh = true;
        qg1d[k] = qg1d[k] - W.qh1d[k];
        ng1d[k] = ng1d[k] - W.nh[k] / W.rho[k];
        qb1d[k] = qb1d[k] - W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
        W.qgten[k] = 0.0f;
        W.ngten[k] = 0.0f;
        W.qbten[k] = 0.0f;
      }
    }
    if (any_qh) {
      graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                               W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
    }
  }"""

_POST_RAIN_SNOW_ORIG = """  tempo_copy(W.T._xrx, qr1d, nz);
  tempo_copy(W.T._xnx, nr1d, nz);
  rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);

  tempo_copy(W.T._xrx, qi1d, nz);
  tempo_copy(W.T._xnx, ni1d, nz);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.T._xrx, W.T._xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami);

  tempo_copy(W.T._xrx, qs1d, nz);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.T._xrx, W.rs, W.qsten);
  for (int k = 1; k <= nz; ++k) {
    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.ns[k] = 0.0f;
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                   &W.smo2[k], nullptr, nullptr, nullptr, nullptr);
    }
  }"""

_POST_RAIN_SNOW_ARWEN = """  if (cloud_new_qr) {
    tempo_copy(W.T._xrx, qr1d, nz);
    tempo_copy(W.T._xnx, nr1d, nz);
    rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  }

  tempo_copy(W.T._xrx, qi1d, nz);
  tempo_copy(W.T._xnx, ni1d, nz);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.T._xrx, W.T._xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami);

  if (cloud_new_qs) {
    tempo_copy(W.T._xrx, qs1d, nz);
    snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.T._xrx, W.rs, W.qsten);
    if (tempo_any(W.l_qs, nz)) {
      for (int k = 1; k <= nz; ++k) {
        W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
        W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.ns[k] = 0.0f;
        if (W.l_qs[k]) {
          tc0 = tmin(-0.1f, W.temp[k] - t0);
          snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                       &W.smo2[k], nullptr, nullptr, nullptr, nullptr);
        }
      }
    }
  }"""

_FINAL_RS_ORIG = """  rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten);
  for (int k = 1; k <= nz; ++k) {
    W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
    W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
    if (W.l_qs[k]) {
      tc0 = tmin(-0.1f, W.temp[k] - t0);
      snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                   &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
    }
  }"""

_FINAL_RS_ARWEN = """  if (cloud_new_qr) {
    rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  }
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  if (cloud_new_qs) {
    snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten);
    if (tempo_any(W.l_qs, nz)) {
      for (int k = 1; k <= nz; ++k) {
        W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
        W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
        if (W.l_qs[k]) {
          tc0 = tmin(-0.1f, W.temp[k] - t0);
          snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                       &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
        }
      }
    }
  }"""

_PHASED_ANCHOR = """  for (int k = 1; k <= nz; ++k) {
    W.T._cloud_number_mixing_ratio[k] = W.nc[k] * W.rho[k];
    W.T._rain_med_vol_diam[k] = W.mvd_r[k];
    W.T._graupel_med_vol_diam[k] = W.mvd_g[k];
  }"""

_PHASED_REPL = """  if (C.refl10cm_flag) {
    for (int k = 1; k <= nz; ++k) W.T._refl10cm[k] = -35.0f;
  }"""

_HAIL_DIAG_ANCHOR = """  if (C.max_hail_diameter_flag) {
    max_hail_diam(P, C, nz, W.rho, W.rg, W.ng, W.ilamg, W.idx_bg, W.T._max_hail_diameter);
  }"""

_HAIL_DIAG_REPL = """  for (int k = 1; k <= nz; ++k) W.T._max_hail_diameter[k] = 0.0f;
  if (C.max_hail_diameter_flag && !cloud_only_phaseb && tempo_any(W.l_qg, nz)) {
    max_hail_diam(P, C, nz, W.rho, W.rg, W.ng, W.ilamg, W.idx_bg, W.T._max_hail_diameter);
  }
  if (!(C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag)) {
    for (int k = 1; k <= nz; ++k) { W.T._re_cloud[k] = 0.0f; W.T._re_ice[k] = 0.0f; W.T._re_snow[k] = 0.0f; }
  }"""

_GRAUPEL_HAIL_POST_ORIG = """  tempo_copy(W.T._xrx, qg1d, nz);
  if (ng1d != nullptr && qb1d != nullptr) {
    tempo_copy(W.T._xngx, ng1d, nz);
    tempo_copy(W.T._xqbx, qb1d, nz);
    xngx = W.T._xngx;
    xqbx = W.T._xqbx;
  }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.T._xrx, xngx, xqbx, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);

  tempo_copy(W.T._xrx, W.qh1d, nz);
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.T._xrx, W.rh, W.nh, W.qhten, W.ilamh);"""

_GRAUPEL_HAIL_POST_ARWEN = """  if (!cloud_only_phaseb) {
    tempo_copy(W.T._xrx, qg1d, nz);
    if (ng1d != nullptr && qb1d != nullptr) {
      tempo_copy(W.T._xngx, ng1d, nz);
      tempo_copy(W.T._xqbx, qb1d, nz);
      xngx = W.T._xngx;
      xqbx = W.T._xqbx;
    }
    graupel_check_and_update(P, C, nz, W.rho, W.l_qg, W.T._xrx, xngx, xqbx, W.rg, W.ng, W.rb, W.idx_bg,
                             W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);

    tempo_copy(W.T._xrx, W.qh1d, nz);
    hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.T._xrx, W.rh, W.nh, W.qhten, W.ilamh);
  }"""

_FINAL_GH_ORIG = """  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);"""

_FINAL_GH_ARWEN = """  if (!cloud_only_phaseb) {
    graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                             W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
    hail_check_and_update(P, C, nz, W.rho, W.l_qh, W.qh1d, W.rh, W.nh, W.qhten, W.ilamh);
  }"""

_RECOMB_GH_ORIG = """  for (int k = 1; k <= nz; ++k) {
    if (W.l_qh[k]) {
      qg1d[k] = qg1d[k] + W.qh1d[k];
      // gpuwm closed (rain_snow_closed_flag): the hail's particles always come back with its mass.
      // Upstream returns them only when the graupel number did not fall in this call, so a rounding-size
      // loss drops them and leaves the hail's mass on the few graupel particles that remain.
      if (C.rain_snow_closed_flag || W.ngten[k] >= 0.0f) ng1d[k] = ng1d[k] + W.nh[k] / W.rho[k];
      qb1d[k] = qb1d[k] + W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
    }
  }
  for (int k = 1; k <= nz; ++k) { W.qgten[k] = 0.0f; W.ngten[k] = 0.0f; W.qbten[k] = 0.0f; }
  graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                           W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);"""

_RECOMB_GH_ARWEN = """  if (!cloud_only_phaseb) {
    for (int k = 1; k <= nz; ++k) {
      if (W.l_qh[k]) {
        qg1d[k] = qg1d[k] + W.qh1d[k];
        if (C.rain_snow_closed_flag || W.ngten[k] >= 0.0f) ng1d[k] = ng1d[k] + W.nh[k] / W.rho[k];
        qb1d[k] = qb1d[k] + W.qh1d[k] * PS(meters3_to_liters) / PA1(rho_g, nrhg);
      }
    }
    for (int k = 1; k <= nz; ++k) { W.qgten[k] = 0.0f; W.ngten[k] = 0.0f; W.qbten[k] = 0.0f; }
    graupel_check_and_update(P, C, nz, W.rho, W.l_qg, qg1d, ng1d, qb1d, W.rg, W.ng, W.rb, W.idx_bg,
                             W.qgten, W.ngten, W.qbten, W.ilamg, W.mvd_g);
  }"""

_COND_EVAP_ORIG = """  TEMPO_THERMO();

  // cloud condensation
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) {
    cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2,
                       nwfa1d, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T);
    for (int k = 1; k <= nz; ++k) {
      W.qvten[k] = W.qvten[k] - T.prw_vcd[k];
      W.qcten[k] = W.qcten[k] + T.prw_vcd[k];
      W.ncten[k] = W.ncten[k] + T.pnc_wcd[k];
      W.nwfaten[k] = W.nwfaten[k] - T.pnc_wcd[k];
      W.tten[k] = W.tten[k] + W.lvap[k] * W.ocp[k] * T.prw_vcd[k];
    }
    tempo_copy(W.T._xrx, qc1d, nz);
    if (nc1d != nullptr) {
      tempo_copy(W.T._xncx, nc1d, nz);
      xncx = W.T._xncx;
    }
    cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.T._xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                           W.ncten, W.ilamc, W.mvd_c);
    for (int k = 1; k <= nz; ++k) {
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    }
    TEMPO_THERMO();
  }

  // rain evaporation
  if (!C.turn_off_micro_flag) {
    rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2,
                     W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T);
    for (int k = 1; k <= nz; ++k) {
      W.qrten[k] = W.qrten[k] - T.prv_rev[k];
      W.qvten[k] = W.qvten[k] + T.prv_rev[k];
      W.nrten[k] = W.nrten[k] - T.pnr_rev[k];
      W.nwfaten[k] = W.nwfaten[k] + T.pnr_rev[k];
      W.tten[k] = W.tten[k] - W.lvap[k] * W.ocp[k] * T.prv_rev[k];
    }
    tempo_copy(W.T._xrx, qr1d, nz);
    tempo_copy(W.T._xnx, nr1d, nz);
    rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
    for (int k = 1; k <= nz; ++k) {
      W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
      W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
      W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    }
    TEMPO_THERMO();
  }"""

_COND_EVAP_ARWEN = """  thermo_vars_post_phaseb(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.ssatw,
                          W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, W.tcond, W.lvt2);

  // cloud condensation (exact skip of re-check & thermo when prw_vcd == 0 everywhere; sedi-only thermo when !l_qr)
  const bool has_qr_evap = tempo_any(W.l_qr, nz);
  bool any_vcd = false;
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) {
    cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2,
                       nwfa1d, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T);
    for (int k = 1; k <= nz; ++k) {
      float pv = T.prw_vcd[k];
      float pn = T.pnc_wcd[k];
      if (pv != 0.0f || pn != 0.0f) any_vcd = true;
      W.qvten[k] = W.qvten[k] - pv;
      W.qcten[k] = W.qcten[k] + pv;
      W.ncten[k] = W.ncten[k] + pn;
      W.nwfaten[k] = W.nwfaten[k] - pn;
      W.tten[k] = W.tten[k] + W.lvap[k] * W.ocp[k] * pv;
    }
    if (any_vcd) {
      tempo_copy(W.T._xrx, qc1d, nz);
      if (nc1d != nullptr) {
        tempo_copy(W.T._xncx, nc1d, nz);
        xncx = W.T._xncx;
      }
      cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.T._xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                             W.ncten, W.ilamc, W.mvd_c);
      for (int k = 1; k <= nz; ++k) {
        W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
        W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
        W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      }
      if (has_qr_evap) {
        thermo_vars_post_phaseb(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.ssatw,
                                W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, W.tcond, W.lvt2);
      } else {
        thermo_vars_sedi_only(P, nz, W.qv, W.temp, W.rho, W.rhof, W.visco, W.ocp, W.lvap);
      }
    }
  }

  // rain evaporation (exact skip when l_qr is false everywhere, and sedi-only thermo after).  The rain is weighed
  // again after condensation too: the heating thinned the air, and rain kept at the density of before it falls too fast.
  if (!C.turn_off_micro_flag && has_qr_evap) {
    rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2,
                     W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T);
    bool any_rev = false;
    for (int k = 1; k <= nz; ++k) {
      float pr = T.prv_rev[k];
      float pn = T.pnr_rev[k];
      if (pr != 0.0f || pn != 0.0f) any_rev = true;
      W.qrten[k] = W.qrten[k] - pr;
      W.qvten[k] = W.qvten[k] + pr;
      W.nrten[k] = W.nrten[k] - pn;
      W.nwfaten[k] = W.nwfaten[k] + pn;
      W.tten[k] = W.tten[k] - W.lvap[k] * W.ocp[k] * pr;
    }
    if (any_rev || any_vcd) {
      tempo_copy(W.T._xrx, qr1d, nz);
      tempo_copy(W.T._xnx, nr1d, nz);
      rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
      for (int k = 1; k <= nz; ++k) {
        W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
        W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
        W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      }
      thermo_vars_sedi_only(P, nz, W.qv, W.temp, W.rho, W.rhof, W.visco, W.ocp, W.lvap);
    }
  }"""

_ARWEN_KERNEL_MAIN = r"""
#include "tempo_column.cuh"
#include "tempo_cloud_ml.cuh"
#define NFLD 17
struct ColTile { TCol<float> f[NFLD]; };
#define TEMPO_COL(s, j, l) (s).f[j]

__device__ __forceinline__ int arwen_warp_agg_add(int* counter, bool pred) {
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

extern "C" __global__ void tempo_arwen_sizes(long long* out) {
  out[0] = (sizeof(TempoWork) + TEMPO_TILE - 1) / TEMPO_TILE;
  out[1] = (sizeof(ColTile) + TEMPO_TILE - 1) / TEMPO_TILE;
  out[2] = sizeof(TempoCtx);
  out[3] = TEMPO_NZ_MAX;
}

// Single-pass 2-bucket + dry-skip classifier (zero .f64, zero .item() sync, bounded regs).
extern "C" __global__ __launch_bounds__(128, 4) void tempo_arwen_classify_dry2(
    const float* __restrict__ blob, TempoCtx C,
    float* __restrict__ th_g, const float* __restrict__ p_g,
    const float* __restrict__ pii_g, const float* __restrict__ qv_g,
    float* __restrict__ qc_g, float* __restrict__ qr_g,
    float* __restrict__ qi_g, float* __restrict__ qs_g,
    float* __restrict__ qg_g, float* __restrict__ ni_g,
    float* __restrict__ nr_g, float* __restrict__ nc_g,
    float* __restrict__ nwfa_g, float* __restrict__ ng_g,
    float* __restrict__ qb_g,
    const float* __restrict__ emission, float dt,
    int nz, int nt,
    float* __restrict__ sfc_f32,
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
    bool has_cloud = false;
    bool all_finite_hyd = (r1 > 0.0f) && isfinite(dt) && (dt > 0.0f);
    for (int k = 0; k < nz; ++k) {
      long long o = (long long)k * nt + g;
      float r = qr_g[o], s = qs_g[o], gr = qg_g[o];
      if (r > r1 || s > r1 || gr > r1) {
        has_precip = true;
        break;
      }
      float cl = qc_g[o], ic = qi_g[o];
      if (cl > r1 || ic > r1) {
        has_cloud = true;
      }
      if (!(isfinite(cl) && isfinite(r) && isfinite(ic) && isfinite(s) && isfinite(gr))) {
        all_finite_hyd = false;
      }
    }
    if (has_precip || !all_finite_hyd) {
      b = 0;
    } else if (has_cloud) {
      b = 1;
    } else {
      bool admit_dry = true;
      bool bad_nonfinite = false;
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
          bad_nonfinite = true;
          break;
        }
        float qv_k = tmax(min_qv, qv_raw);
        float tempc = temp_k - t0;
        float qvsi_k = (tempc <= 0.0f) ? calc_rsif(pres_k, temp_k) : calc_rslf(pres_k, temp_k);
        float sati = qv_k / qvsi_k;
        float ssati = sati - 1.0f;
        if (fabsf(ssati) < eps) ssati = 0.0f;
        if (!(ssati <= 0.0f)) {
          admit_dry = false;
          break;
        }
      }
      if (!admit_dry) {
        b = bad_nonfinite ? 0 : 1;
      } else {
        const bool aero = C.aerosolaware_flag != 0;
        const bool hail = C.hailaware_flag != 0;
        for (int k = 0; k < nz; ++k) {
          long long o = (long long)k * nt + g;
          qc_g[o] = 0.0f;
          qr_g[o] = 0.0f;
          qi_g[o] = 0.0f;
          qs_g[o] = 0.0f;
          qg_g[o] = 0.0f;
          ni_g[o] = 0.0f;
          nr_g[o] = 0.0f;
          if (aero) nc_g[o] = 0.0f;
          if (hail) {
            ng_g[o] = 0.0f;
            qb_g[o] = 0.0f;
          }
          if (refl_out) refl_out[o] = -35.0f;
          if (effc_out) effc_out[o] = 0.0f;
          if (effi_out) effi_out[o] = 0.0f;
          if (effs_out) effs_out[o] = 0.0f;
        }
        if (emission && nz > 0) nwfa_g[g] = nwfa_g[g] + emission[g] * dt;
        for (int m = 0; m < 8; ++m) sfc_f32[(long long)m * nt + g] = 0.0f;
        b = 2;
      }
    }
    bucket[c] = (unsigned char)b;
  }
  arwen_warp_agg_add(&counts[0], in_range && b == 0);
  arwen_warp_agg_add(&counts[1], in_range && b == 1);
}

// Tile-aligned prefix: meta[0] = n_precip, meta[1] = off_cloud (32-aligned), meta[2] = end_cloud
extern "C" __global__ void tempo_arwen_prefix2(
    const int* __restrict__ counts, int* __restrict__ cursors, int* __restrict__ meta) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    int n_p = counts[0];
    int n_c = counts[1];
    int off_c = (n_p + 31) & ~31;
    cursors[0] = 0;
    cursors[1] = off_c;
    meta[0] = n_p;
    meta[1] = off_c;
    meta[2] = off_c + n_c;
  }
}

extern "C" __global__ void tempo_arwen_scatter2(
    const unsigned char* __restrict__ bucket, int ncol,
    int* __restrict__ cursors, int* __restrict__ perm) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  bool in_range = (c < ncol);
  int b = in_range ? (int)bucket[c] : 2;
  int dst0 = arwen_warp_agg_add(&cursors[0], in_range && b == 0);
  int dst1 = arwen_warp_agg_add(&cursors[1], in_range && b == 1);
  if (in_range) {
    if (b == 0) perm[dst0] = c;
    else if (b == 1) perm[dst1] = c;
  }
}

// Single-pass fused pack with tile-aligned bucket mask
extern "C" __global__ void tempo_arwen_pack_perm_dev(
    const float* __restrict__ th_g, const float* __restrict__ p_g,
    const float* __restrict__ w_g, const float* __restrict__ dz_g,
    const float* __restrict__ qv_g, const float* __restrict__ qc_g,
    const float* __restrict__ qr_g, const float* __restrict__ qi_g,
    const float* __restrict__ qs_g, const float* __restrict__ qg_g,
    const float* __restrict__ ni_g, const float* __restrict__ nr_g,
    const float* __restrict__ nc_g, const float* __restrict__ nwfa_g,
    const float* __restrict__ nifa_g, const float* __restrict__ ng_g,
    const float* __restrict__ qb_g,
    const float* __restrict__ pii,
    const float* __restrict__ emission, float dt,
    int nz, int nt, int c0, int batch_n,
    const int* __restrict__ meta,
    const int* __restrict__ perm, ColTile* S) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int gi = c0 + c;
  int n_p = meta[0], off_c = meta[1], end_c = meta[2];
  if (c >= batch_n || gi >= end_c || (gi >= n_p && gi < off_c)) return;
  long long g = (long long)perm[gi];
  ColTile& s = TEMPO_VIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  for (int j = 0; j < NFLD; ++j) {
    s.f[j][0] = 0.0f;
    for (int k = nz + 1; k < TEMPO_NZP; ++k) s.f[j][k] = 0.0f;
  }
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + g;
    s.f[0][k]  = th_g[o] * pii[o];
    s.f[1][k]  = p_g[o];
    s.f[2][k]  = w_g[o];
    s.f[3][k]  = dz_g[o];
    s.f[4][k]  = qv_g[o];
    s.f[5][k]  = qc_g[o];
    s.f[6][k]  = qr_g[o];
    s.f[7][k]  = qi_g[o];
    s.f[8][k]  = qs_g[o];
    s.f[9][k]  = qg_g[o];
    s.f[10][k] = ni_g[o];
    s.f[11][k] = nr_g[o];
    s.f[12][k] = nc_g[o];
    s.f[13][k] = nwfa_g[o];
    s.f[14][k] = nifa_g[o];
    s.f[15][k] = ng_g[o];
    s.f[16][k] = qb_g[o] * 1000.0f;
  }
  if (emission) s.f[13][1] += emission[g] * dt;
}

// Cloud-only column driver (the cloudy columns: qr, qs, qg <= r1 and finite).
// Template flags FAST_EXPLICIT (semi_sedi==0, refl==0) strip semi-Lagrangian sedi & reflectivity_10cm
// at compile time
template <bool FAST_EXPLICIT>
TEMPO_HDN inline void tempo_main_column_cloud(const TempoParams& P, const TempoCtx& C, int nz,
    TempoWork& W,
    TSP<float> qv1d, TSP<float> qc1d, TSP<float> qi1d, TSP<float> qr1d,
    TSP<float> qs1d, TSP<float> qg1d, TSP<float> qb1d,
    TSP<float> ni1d, TSP<float> nr1d, TSP<float> nc1d, TSP<float> ng1d,
    TSP<float> nwfa1d, TSP<float> nifa1d,
    TSP<float> t1d, TSP<float> p1d, TSP<float> w1d, TSP<float> dz1d) {
  const int nz1 = nz + 1;
  const float t0 = PS(t0), r1 = PS(r1), r2 = PS(r2), d0r = PS(d0r);
  bool supersaturated = false;
  TempoTend& T = W.T;
  W.did_micro = 0;

  for (int k = 1; k <= nz; ++k) {
    W.tten[k] = 0.0f; W.qvten[k] = 0.0f; W.qcten[k] = 0.0f; W.qiten[k] = 0.0f;
    W.qrten[k] = 0.0f; W.qsten[k] = 0.0f; W.niten[k] = 0.0f; W.nrten[k] = 0.0f;
    W.ncten[k] = 0.0f; W.nwfaten[k] = 0.0f; W.nifaten[k] = 0.0f;
    W.ns[k] = 0.0f; W.vtboost[k] = 1.0f;
    W.temp[k] = t1d[k];
    W.qv[k] = tmax(PS(min_qv), qv1d[k]);
    W.pres[k] = p1d[k];
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    // Fused zero-precip init (exact match to rain/snow/graupel/hail check_and_update for q <= r1)
    W.l_qr[k] = false; W.rr[k] = r1; W.nr[k] = r2; W.mvd_r[k] = d0r; W.ilamr[k] = 0.0f;
    qr1d[k] = 0.0f; nr1d[k] = 0.0f;
    W.l_qs[k] = false; W.rs[k] = r1; qs1d[k] = 0.0f;
    W.l_qg[k] = false; W.l_qh[k] = false;
    qg1d[k] = 0.0f;
    if (ng1d != nullptr) ng1d[k] = 0.0f;
    if (qb1d != nullptr) qb1d[k] = 0.0f;
  }
  W.rain_precip = 0.0f; W.cloud_precip = 0.0f; W.ice_liquid_equiv_precip = 0.0f;
  W.snow_liquid_equiv_precip = 0.0f; W.graupel_liquid_equiv_precip = 0.0f;
  W.hail_liquid_equiv_precip = 0.0f; W.frz_rain_precip = 0.0f; W.frozen_fraction = 0.0f;

  aerosol_check_and_update(P, C, nz, W.rho, nwfa1d, nifa1d, W.nwfa, W.nifa, W.nwfaten, W.nifaten);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  TSP<const float> ncsave(nullptr);
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nc1d, ncsave, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);
  thermo_vars_cloud_phase1(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.qvsi,
                           W.ssatw, W.ssati, W.diffu, W.ocp, W.lvap, W.tcond, &supersaturated);
  for (int k = 1; k <= nz; ++k) {
    W.qcten[k] = 0.0f; W.qiten[k] = 0.0f; W.niten[k] = 0.0f; W.ncten[k] = 0.0f;
  }

  const bool any_qc0 = tempo_any(W.l_qc, nz);
  const bool any_qi0 = tempo_any(W.l_qi, nz);
  if (!(any_qc0 || any_qi0) && !supersaturated) {
    if (C.refl10cm_flag) { for (int k = 1; k <= nz; ++k) W.T._refl10cm[k] = -35.0f; }
    for (int k = 1; k <= nz; ++k) {
      W.T._re_cloud[k] = 0.0f; W.T._re_ice[k] = 0.0f; W.T._re_snow[k] = 0.0f;
      W.T._max_hail_diameter[k] = 0.0f;
    }
    return;
  }
  W.did_micro = 1;

  for (int k = 1; k <= nz; ++k) {
    T.prr_wau[k] = 0.0f; T.pnr_wau[k] = 0.0f; T.pnc_wau[k] = 0.0f;
    T.pri_inu[k] = 0.0f; T.pni_inu[k] = 0.0f; T.pri_iha[k] = 0.0f; T.pni_iha[k] = 0.0f;
    T.pri_wfz[k] = 0.0f; T.pni_wfz[k] = 0.0f; T.pni_rfz[k] = 0.0f;
    T.pri_ide[k] = 0.0f; T.pni_ide[k] = 0.0f; T.prs_ide[k] = 0.0f;
    T.pni_iau[k] = 0.0f; T.prs_iau[k] = 0.0f;
    T.prr_sml[k] = 0.0f; T.prr_gml[k] = 0.0f;
    T.prw_vcd[k] = 0.0f; T.pnc_wcd[k] = 0.0f; T.prv_rev[k] = 0.0f; T.pnr_rev[k] = 0.0f;
  }
  if (!C.turn_off_micro_flag) {
    if (any_qc0) {
      warm_rain(P, C, nz, W.rhof, W.l_qc, W.rc, W.nc, W.ilamc, W.mvd_c, W.l_qr, W.rr, W.nr, W.mvd_r, T);
    }
    ice_nucleation(P, C, nz, W.temp, W.rho, w1d, W.qv, W.qvsi, W.ssati, W.ssatw, nwfa1d, nifa1d,
                   W.nwfa, W.nifa, W.ni, W.ns, W.rc, W.nc, W.rr, W.nr, W.ilamr, T);
    if (any_qi0) {
      ice_processes(P, C, nz, W.rhof, W.rhof2, W.rho, w1d, W.temp, W.qv, W.qvsi, W.tcond, W.diffu,
                    W.vsc2, W.ssati, W.l_qi, W.ri, W.ni, W.ilami, W.l_qs, W.rs, W.smoe, W.smof,
                    W.smo1, W.rr, W.nr, W.ilamr, W.mvd_r, W.l_qg, W.rg, W.ng, W.ilamg, W.idx_bg,
                    W.l_qh, W.rh, W.nh, W.ilamh, T);
    }
  }
  check_over_depletion_cloud_only(P, C, nz, W.rho, W.qvsi, W.qv, W.l_qc, W.rc, W.l_qi, W.ri, T);
  bool new_qr = false, new_qs = false;
  sum_tendencies_cloud_only(P, nz, W.rho, W.temp, W.lvap, W.ocp, T,
                            W.tten, W.qvten, W.qcten, W.ncten, W.qiten, W.niten, W.qsten, W.qrten, W.nrten,
                            &new_qr, &new_qs);
  for (int k = 1; k <= nz; ++k) {
    W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
    W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    W.nwfaten[k] = W.nwfaten[k] - T.pni_iha[k] / W.rho[k];
    W.nifaten[k] = W.nifaten[k] - T.pni_inu[k] / W.rho[k];
  }
  for (int k = 1; k <= nz1; ++k) {
    W.T._vtri[k] = 0.0f; W.T._vtni[k] = 0.0f; W.T._vtrc[k] = 0.0f; W.T._vtnc[k] = 0.0f;
  }
  if (new_qr || new_qs) {
    for (int k = 1; k <= nz1; ++k) { W.T._vtrr[k] = 0.0f; W.T._vtnr[k] = 0.0f; W.T._vtrs[k] = 0.0f; }
  }

  aerosol_check_and_update(P, C, nz, W.rho, nwfa1d, nifa1d, W.nwfa, W.nifa, W.nwfaten, W.nifaten);
  TSP<float> xncx(nullptr);
  tempo_copy(W.T._xrx, qc1d, nz);
  if (nc1d != nullptr) { tempo_copy(W.T._xncx, nc1d, nz); xncx = W.T._xncx; }
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.T._xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                         W.ncten, W.ilamc, W.mvd_c);
  if (new_qr) {
    tempo_copy(W.T._xrx, qr1d, nz);
    tempo_copy(W.T._xnx, nr1d, nz);
    rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  }
  tempo_copy(W.T._xrx, qi1d, nz);
  tempo_copy(W.T._xnx, ni1d, nz);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.T._xrx, W.T._xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  if (new_qs) {
    tempo_copy(W.T._xrx, qs1d, nz);
    snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.T._xrx, W.rs, W.qsten);
    if (tempo_any(W.l_qs, nz)) {
      for (int k = 1; k <= nz; ++k) {
        W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
        W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.ns[k] = 0.0f;
        if (W.l_qs[k]) {
          float tc0 = tmin(-0.1f, W.temp[k] - t0);
          snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                       &W.smo2[k], nullptr, nullptr, nullptr, nullptr);
        }
      }
    }
  }

  thermo_vars_post_phaseb(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.ssatw,
                          W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, W.tcond, W.lvt2);
  const bool has_qr_evap = new_qr && tempo_any(W.l_qr, nz);
  bool any_vcd = false;
  if (!C.turn_off_micro_flag && C.cloud_condensation_flag) {
    cloud_condensation(P, C, nz, W.rho, W.temp, w1d, W.ssatw, W.lvap, W.tcond, W.diffu, W.lvt2,
                       nwfa1d, W.nwfa, ncsave, W.qv, W.qvs, W.l_qc, W.rc, W.nc, T);
    for (int k = 1; k <= nz; ++k) {
      float pv = T.prw_vcd[k], pn = T.pnc_wcd[k];
      if (pv != 0.0f || pn != 0.0f) any_vcd = true;
      W.qvten[k] -= pv; W.qcten[k] += pv; W.ncten[k] += pn; W.nwfaten[k] -= pn;
      W.tten[k] += W.lvap[k] * W.ocp[k] * pv;
    }
    if (any_vcd) {
      tempo_copy(W.T._xrx, qc1d, nz);
      if (nc1d != nullptr) { tempo_copy(W.T._xncx, nc1d, nz); xncx = W.T._xncx; }
      cloud_check_and_update(P, C, nz, W.rho, W.l_qc, W.T._xrx, xncx, ncsave, W.rc, W.nc, W.qcten,
                             W.ncten, W.ilamc, W.mvd_c);
      for (int k = 1; k <= nz; ++k) {
        W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
        W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
        W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      }
      if (has_qr_evap) {
        thermo_vars_post_phaseb(P, nz, W.qv, W.temp, W.pres, W.rho, W.rhof, W.rhof2, W.qvs, W.ssatw,
                                W.diffu, W.visco, W.vsc2, W.ocp, W.lvap, W.tcond, W.lvt2);
      } else {
        thermo_vars_sedi_only(P, nz, W.qv, W.temp, W.rho, W.rhof, W.visco, W.ocp, W.lvap);
      }
    }
  }
  if (!C.turn_off_micro_flag && has_qr_evap) {
    rain_evaporation(P, C, nz, W.rho, W.temp, W.ssatw, W.lvap, W.tcond, W.diffu, W.vsc2, W.rhof2,
                     W.qv, W.qvs, W.l_qr, W.rr, W.nr, W.ilamr, T);
    bool any_rev = false;
    for (int k = 1; k <= nz; ++k) {
      float pr = T.prv_rev[k], pn = T.pnr_rev[k];
      if (pr != 0.0f || pn != 0.0f) any_rev = true;
      W.qrten[k] -= pr; W.qvten[k] += pr; W.nrten[k] -= pn; W.nwfaten[k] += pn;
      W.tten[k] -= W.lvap[k] * W.ocp[k] * pr;
    }
    if (any_rev || any_vcd) {
      tempo_copy(W.T._xrx, qr1d, nz);
      tempo_copy(W.T._xnx, nr1d, nz);
      rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
      for (int k = 1; k <= nz; ++k) {
        W.qv[k] = tmax(PS(min_qv), qv1d[k] + W.qvten[k] * C.global_dt);
        W.temp[k] = t1d[k] + W.tten[k] * C.global_dt;
        W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
      }
      thermo_vars_sedi_only(P, nz, W.qv, W.temp, W.rho, W.rhof, W.visco, W.ocp, W.lvap);
    }
  }

  fall_on_host_mass(P, C, nz, W, t1d, qv1d, qc1d, qi1d, qs1d, qg1d);

  // Sedimentation: rain/snow only if newly autoconverted, plus ice and cloud
  int ktop_sedi = 1, substeps_sedi = 1;
  float semi_sedi_factor = C.semi_sedi_decfl > 0 ? (float)C.semi_sedi_decfl : 10.0f;
  if (new_qr && tempo_any(W.l_qr, nz)) {
    rain_fallspeed(P, C, nz, W.rhof, W.l_qr, W.rr, W.ilamr, dz1d, W.T._vtrr, W.T._vtnr, &substeps_sedi, &ktop_sedi);
    if (!FAST_EXPLICIT && C.semi_sedi_flag) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      for (int n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rr, W.qrten, W.T._vtrr, substeps_sedi, r1, &W.rain_precip);
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.nr, W.nrten, W.T._vtnr, substeps_sedi, r2, nullptr);
        tempo_fill(W.T._vtrr, 0.0f, nz1); tempo_fill(W.T._vtnr, 0.0f, nz1);
        tempo_copy(W.T._xrx, qr1d, nz); tempo_copy(W.T._xnx, nr1d, nz);
        rain_check_and_update(P, C, nz, W.rho, W.l_qr, W.T._xrx, W.T._xnx, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
        rain_fallspeed(P, C, nz, W.rhof, W.l_qr, W.rr, W.ilamr, dz1d, W.T._vtrr, W.T._vtnr, nullptr, nullptr);
      }
    } else {
      for (int n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.rr, W.T._vtrr, dz1d, W.rho, W.qrten, r1, substeps_sedi, ktop_sedi, &W.rain_precip, W.T._sed_r);
        sedimentation(P, C, nz, W.nr, W.T._vtnr, dz1d, W.rho, W.nrten, r2, substeps_sedi, ktop_sedi, nullptr, W.T._sed_r);
      }
    }
  }
  if (new_qs && tempo_any(W.l_qs, nz)) {
    ktop_sedi = 1; substeps_sedi = 1;
    snow_fallspeed(P, C, nz, W.rhof, W.l_qs, W.rs, T.prr_sml, W.smob, W.smoc, W.rr, W.T._vtrr, dz1d,
                   W.T._vtrs, W.vtboost, &substeps_sedi, &ktop_sedi);
    if (!FAST_EXPLICIT && C.semi_sedi_flag >= 2) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      for (int n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.rs, W.qsten, W.T._vtrs, substeps_sedi, r1, &W.snow_liquid_equiv_precip);
        tempo_fill(W.T._vtrs, 0.0f, nz1);
        tempo_copy(W.T._xrx, qs1d, nz);
        snow_check_and_update(P, C, nz, W.rho, W.l_qs, W.T._xrx, W.rs, W.qsten);
        for (int k = 1; k <= nz; ++k) {
          if (W.l_qs[k]) {
            float tc0 = tmin(-0.1f, W.temp[k] - t0);
            snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                         &W.smo2[k], nullptr, nullptr, nullptr, nullptr);
          }
        }
        snow_fallspeed(P, C, nz, W.rhof, W.l_qs, W.rs, T.prr_sml, W.smob, W.smoc, W.rr, W.T._vtrr, dz1d,
                       W.T._vtrs, W.vtboost, nullptr, nullptr);
      }
    } else {
      for (int n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.rs, W.T._vtrs, dz1d, W.rho, W.qsten, r1, substeps_sedi, ktop_sedi,
                      &W.snow_liquid_equiv_precip, W.T._sed_r);
      }
    }
  }
  if (tempo_any(W.l_qi, nz)) {
    ktop_sedi = 1; substeps_sedi = 1;
    ice_fallspeed(P, C, nz, W.rhof, W.l_qi, W.ri, W.ilami, dz1d, W.T._vtri, W.T._vtni, &substeps_sedi, &ktop_sedi);
    if (!FAST_EXPLICIT && C.semi_sedi_flag >= 2) {
      substeps_sedi = imax((int)(substeps_sedi / semi_sedi_factor) + 1, 1);
      int sl_s = 1, sl_k = 1;
      for (int n = 1; n <= substeps_sedi; ++n) {
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.ri, W.qiten, W.T._vtri, substeps_sedi, r1, &W.ice_liquid_equiv_precip);
        semilagrangian_sedimentation(P, C, nz, W, dz1d, W.rho, W.ni, W.niten, W.T._vtni, substeps_sedi, r2, nullptr);
        tempo_fill(W.T._vtri, 0.0f, nz1); tempo_fill(W.T._vtni, 0.0f, nz1);
        tempo_copy(W.T._xrx, qi1d, nz); tempo_copy(W.T._xnx, ni1d, nz);
        ice_check_and_update(P, C, nz, W.rho, W.l_qi, W.T._xrx, W.T._xnx, W.ri, W.ni, W.qiten, W.niten, W.ilami);
        ice_fallspeed(P, C, nz, W.rhof, W.l_qi, W.ri, W.ilami, dz1d, W.T._vtri, W.T._vtni, &sl_s, &sl_k);
      }
    } else {
      for (int n = 1; n <= substeps_sedi; ++n) {
        sedimentation(P, C, nz, W.ri, W.T._vtri, dz1d, W.rho, W.qiten, r1, substeps_sedi, ktop_sedi,
                      &W.ice_liquid_equiv_precip, W.T._sed_r);
        sedimentation(P, C, nz, W.ni, W.T._vtni, dz1d, W.rho, W.niten, r2, substeps_sedi, ktop_sedi,
                      nullptr, W.T._sed_r);
      }
    }
  }
  if (tempo_any(W.l_qc, nz)) {
    ktop_sedi = 1; substeps_sedi = 1;
    cloud_fallspeed(P, C, nz, W.rhof, w1d, W.l_qc, W.rc, W.nc, W.ilamc, dz1d, W.T._vtrc, W.T._vtnc, &ktop_sedi);
    sedimentation(P, C, nz, W.rc, W.T._vtrc, dz1d, W.rho, W.qcten, r1, substeps_sedi, ktop_sedi,
                  &W.cloud_precip, W.T._sed_r);
    sedimentation(P, C, nz, W.nc, W.T._vtnc, dz1d, W.rho, W.ncten, r2, substeps_sedi, ktop_sedi,
                  nullptr, W.T._sed_r);
  }

  if (!C.turn_off_micro_flag) {
    freeze_cloud_melt_ice(P, C, nz, W.temp, W.rho, W.ocp, W.lvap, qi1d, ni1d, W.qiten, W.niten,
                          qc1d, nc1d, W.qcten, W.ncten, W.tten, ncsave);
  }
  for (int k = 1; k <= nz; ++k) {
    t1d[k] = t1d[k] + W.tten[k] * C.global_dt;
    qv1d[k] = tmax(PS(min_qv), (qv1d[k] + W.qvten[k] * C.global_dt));
    W.rho[k] = PS(roverrv) * W.pres[k] / (PS(rdry) * W.temp[k] * (W.qv[k] + PS(roverrv)));
    if (nwfa1d != nullptr) nwfa1d[k] = tmax(PS(nwfa_default), tmin(PS(aero_max), (nwfa1d[k] + W.nwfaten[k] * C.global_dt)));
    if (nifa1d != nullptr) nifa1d[k] = tmax(PS(nifa_default), tmin(PS(aero_max), (nifa1d[k] + W.nifaten[k] * C.global_dt)));
  }
  cloud_check_and_update(P, C, nz, W.rho, W.l_qc, qc1d, nc1d, ncsave, W.rc, W.nc, W.qcten, W.ncten, W.ilamc, W.mvd_c);
  if (new_qr) rain_check_and_update(P, C, nz, W.rho, W.l_qr, qr1d, nr1d, W.rr, W.nr, W.qrten, W.nrten, W.ilamr, W.mvd_r);
  ice_check_and_update(P, C, nz, W.rho, W.l_qi, qi1d, ni1d, W.ri, W.ni, W.qiten, W.niten, W.ilami);
  if (new_qs) {
    snow_check_and_update(P, C, nz, W.rho, W.l_qs, qs1d, W.rs, W.qsten);
    if (tempo_any(W.l_qs, nz)) {
      for (int k = 1; k <= nz; ++k) {
        W.smo0[k] = 0.0f; W.smo1[k] = 0.0f; W.smo2[k] = 0.0f; W.smob[k] = 0.0f; W.smoc[k] = 0.0f;
        W.smoe[k] = 0.0f; W.smof[k] = 0.0f; W.smog[k] = 0.0f; W.smoz[k] = 0.0f; W.ns[k] = 0.0f;
        if (W.l_qs[k]) {
          float tc0 = tmin(-0.1f, W.temp[k] - t0);
          snow_moments(P, W.rs[k], tc0, &W.smob[k], &W.smoc[k], nullptr, nullptr, nullptr,
                       &W.smo2[k], nullptr, nullptr, nullptr, &W.smoz[k]);
        }
      }
    }
  }
  W.frozen_fraction = (W.ice_liquid_equiv_precip + W.snow_liquid_equiv_precip) /
                      (W.ice_liquid_equiv_precip + W.snow_liquid_equiv_precip + W.rain_precip + r1);
  freezing_rain(P, W.temp[1], W.rain_precip, W.cloud_precip, &W.frz_rain_precip);
  if (C.rain_snow_closed_flag) W.rain_precip = W.rain_precip + W.cloud_precip;
  if (!FAST_EXPLICIT && C.refl10cm_flag) {
    for (int k = 1; k <= nz; ++k) W.T._refl10cm[k] = -35.0f;
    if ((new_qr && tempo_any(W.l_qr, nz)) || (new_qs && tempo_any(W.l_qs, nz))) {
      reflectivity_10cm(P, C, nz, C.refl10cm_from_melting_flag, W.temp, W.l_qr, W.rr, W.nr, W.ilamr,
                        W.l_qs, W.rs, W.smoc, W.smob, W.smoz, W.l_qg, W.rg, W.ng, W.idx_bg, W.ilamg,
                        W.l_qh, W.nh, W.ilamh, W.T._refl10cm);
    }
  }
  for (int k = 1; k <= nz; ++k) W.T._max_hail_diameter[k] = 0.0f;
  if (C.re_cloud_flag && C.re_ice_flag && C.re_snow_flag) {
    effective_radius(P, C, nz, W.temp, W.l_qc, W.nc, W.ilamc, W.l_qi, W.ilami, W.l_qs, W.rs,
                     W.T._re_cloud, W.T._re_ice, W.T._re_snow);
  } else {
    for (int k = 1; k <= nz; ++k) { W.T._re_cloud[k] = 0.0f; W.T._re_ice[k] = 0.0f; W.T._re_snow[k] = 0.0f; }
  }
}

// Bucket 0 (precipitating): full mixed-phase kernel on gi in [0 .. meta[0])
extern "C" __global__ void tempo_arwen_columns_perm_dev(
    const float* __restrict__ blob, TempoCtx C, int batch_n, int nz, int c0,
    const int* __restrict__ meta,
    const int* __restrict__ perm, ColTile* S, TempoWork* WT,
    const float* __restrict__ qc_bl, const float* __restrict__ fraction_bl, int nt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int n_p = meta[0];
  int gi = c0 + i;
  if (i >= batch_n || gi >= n_p) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoCtx c = C;
  ColTile& s = TEMPO_VIEW(ColTile, &S[i / TEMPO_TILE], i % TEMPO_TILE);
  TempoWork& W = TEMPO_VIEW(TempoWork, &WT[i / TEMPO_TILE], i % TEMPO_TILE);
  tempo_main_column(P, c, nz, W, TEMPO_COL(s, 4, l), TEMPO_COL(s, 5, l), TEMPO_COL(s, 7, l),
                    TEMPO_COL(s, 6, l), TEMPO_COL(s, 8, l), TEMPO_COL(s, 9, l),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 16, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 10, l), TEMPO_COL(s, 11, l),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 12, l)) : TSP<float>(nullptr),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 15, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 13, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 14, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 0, l), TEMPO_COL(s, 1, l), TEMPO_COL(s, 2, l), TEMPO_COL(s, 3, l));
  if (qc_bl && fraction_bl)
    tempo_subgrid_cloud_radii(P, c, nz, W, TEMPO_COL(s, 5, l), TEMPO_COL(s, 6, l), TEMPO_COL(s, 7, l),
                             TEMPO_COL(s, 8, l), TEMPO_COL(s, 12, l), TEMPO_COL(s, 2, l),
                             qc_bl, fraction_bl, nt, perm[gi]);
}

// the cloudy columns (cloud-only / supersaturated clear, general): gi in [meta[1] .. meta[2])
extern "C" __global__ __launch_bounds__(128, 4) void tempo_arwen_columns_cloud_dev(
    const float* __restrict__ blob, TempoCtx C, int batch_n, int nz, int c0,
    const int* __restrict__ meta,
    const int* __restrict__ perm, ColTile* S, TempoWork* WT,
    const float* __restrict__ qc_bl, const float* __restrict__ fraction_bl, int nt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int off_c = meta[1], end_c = meta[2];
  int gi = c0 + i;
  if (i >= batch_n || gi < off_c || gi >= end_c) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoCtx c = C;
  ColTile& s = TEMPO_VIEW(ColTile, &S[i / TEMPO_TILE], i % TEMPO_TILE);
  TempoWork& W = TEMPO_VIEW(TempoWork, &WT[i / TEMPO_TILE], i % TEMPO_TILE);
  tempo_main_column_cloud<false>(P, c, nz, W, TEMPO_COL(s, 4, l), TEMPO_COL(s, 5, l), TEMPO_COL(s, 7, l),
                    TEMPO_COL(s, 6, l), TEMPO_COL(s, 8, l), TEMPO_COL(s, 9, l),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 16, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 10, l), TEMPO_COL(s, 11, l),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 12, l)) : TSP<float>(nullptr),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 15, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 13, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 14, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 0, l), TEMPO_COL(s, 1, l), TEMPO_COL(s, 2, l), TEMPO_COL(s, 3, l));
  if (qc_bl && fraction_bl)
    tempo_subgrid_cloud_radii(P, c, nz, W, TEMPO_COL(s, 5, l), TEMPO_COL(s, 6, l), TEMPO_COL(s, 7, l),
                             TEMPO_COL(s, 8, l), TEMPO_COL(s, 12, l), TEMPO_COL(s, 2, l),
                             qc_bl, fraction_bl, nt, perm[gi]);
}

// The cloudy columns' fast specialization (semi_sedi==0, refl==0, ml==0)
// Zero semi-Lagrangian sedi, zero reflectivity_10cm, zero ML table
extern "C" __global__ __launch_bounds__(128, 4) void tempo_arwen_columns_cloud_fast_dev(
    const float* __restrict__ blob, TempoCtx C, int batch_n, int nz, int c0,
    const int* __restrict__ meta,
    const int* __restrict__ perm, ColTile* S, TempoWork* WT) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int off_c = meta[1], end_c = meta[2];
  int gi = c0 + i;
  if (i >= batch_n || gi < off_c || gi >= end_c) return;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  TempoCtx c = C;
  ColTile& s = TEMPO_VIEW(ColTile, &S[i / TEMPO_TILE], i % TEMPO_TILE);
  TempoWork& W = TEMPO_VIEW(TempoWork, &WT[i / TEMPO_TILE], i % TEMPO_TILE);
  tempo_main_column_cloud<true>(P, c, nz, W, TEMPO_COL(s, 4, l), TEMPO_COL(s, 5, l), TEMPO_COL(s, 7, l),
                    TEMPO_COL(s, 6, l), TEMPO_COL(s, 8, l), TEMPO_COL(s, 9, l),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 16, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 10, l), TEMPO_COL(s, 11, l),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 12, l)) : TSP<float>(nullptr),
                    c.hailaware_flag ? TSP<float>(TEMPO_COL(s, 15, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 13, l)) : TSP<float>(nullptr),
                    c.aerosolaware_flag ? TSP<float>(TEMPO_COL(s, 14, l)) : TSP<float>(nullptr),
                    TEMPO_COL(s, 0, l), TEMPO_COL(s, 1, l), TEMPO_COL(s, 2, l), TEMPO_COL(s, 3, l));
}

// Single-pass fused unpack with tile-aligned bucket mask
extern "C" __global__ void tempo_arwen_unpack_perm_dev(
    float* __restrict__ th_g,
    float* __restrict__ qv_g, float* __restrict__ qc_g,
    float* __restrict__ qr_g, float* __restrict__ qi_g,
    float* __restrict__ qs_g, float* __restrict__ qg_g,
    float* __restrict__ ni_g, float* __restrict__ nr_g,
    float* __restrict__ nc_g, float* __restrict__ nwfa_g,
    float* __restrict__ nifa_g, float* __restrict__ ng_g,
    float* __restrict__ qb_g,
    const float* __restrict__ pii,
    const float* __restrict__ emission, float dt,
    int aero_flag, int hail_flag,
    int nz, int nt, int c0, int batch_n,
    const int* __restrict__ meta,
    const int* __restrict__ perm,
    const ColTile* S, const TempoWork* WT,
    float* __restrict__ sfc_f32,
    float* __restrict__ refl_out,
    float* __restrict__ effc_out, float* __restrict__ effi_out, float* __restrict__ effs_out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int gi = c0 + c;
  int n_p = meta[0], off_c = meta[1], end_c = meta[2];
  if (c >= batch_n || gi >= end_c || (gi >= n_p && gi < off_c)) return;
  long long g = (long long)perm[gi];
  const ColTile& s = TEMPO_CVIEW(ColTile, &S[c / TEMPO_TILE], c % TEMPO_TILE);
  const TempoWork& w = TEMPO_CVIEW(TempoWork, &WT[c / TEMPO_TILE], c % TEMPO_TILE);
  for (int k = 1; k <= nz; ++k) {
    long long o = (long long)(k - 1) * nt + g;
    th_g[o] = s.f[0][k] / pii[o];
    qv_g[o] = s.f[4][k];
    qc_g[o] = s.f[5][k];
    qr_g[o] = s.f[6][k];
    qi_g[o] = s.f[7][k];
    qs_g[o] = s.f[8][k];
    qg_g[o] = s.f[9][k];
    ni_g[o] = s.f[10][k];
    nr_g[o] = s.f[11][k];
    if (aero_flag) {
      nc_g[o] = s.f[12][k];
      float nw = s.f[13][k];
      if (k == 1 && emission) nw += emission[g] * dt;
      nwfa_g[o] = nw;
      nifa_g[o] = s.f[14][k];
    }
    if (hail_flag) {
      ng_g[o] = s.f[15][k];
      qb_g[o] = s.f[16][k] * 1.0e-3f;
    }
    if (refl_out) refl_out[o] = w.T._refl10cm[k];
    if (effc_out) effc_out[o] = __fmul_rn(w.T._re_cloud[k], 1.0e6f);
    if (effi_out) effi_out[o] = __fmul_rn(w.T._re_ice[k], 1.0e6f);
    if (effs_out) effs_out[o] = __fmul_rn(w.T._re_snow[k], 1.0e6f);
  }
  float mh = w.T._max_hail_diameter[1];
  for (int k = 2; k <= nz; ++k) {
    float v = w.T._max_hail_diameter[k];
    mh = v > mh ? v : mh;
  }
  sfc_f32[0 * (long long)nt + g] = w.rain_precip;
  sfc_f32[1 * (long long)nt + g] = w.ice_liquid_equiv_precip;
  sfc_f32[2 * (long long)nt + g] = w.snow_liquid_equiv_precip;
  sfc_f32[3 * (long long)nt + g] = w.graupel_liquid_equiv_precip;
  sfc_f32[4 * (long long)nt + g] = w.frz_rain_precip;
  sfc_f32[5 * (long long)nt + g] = w.frozen_fraction;
  sfc_f32[6 * (long long)nt + g] = w.T._max_hail_diameter[1];
  sfc_f32[7 * (long long)nt + g] = mh;
}

extern "C" __global__ void tempo_arwen_exner_f32(
    const float* __restrict__ p, float* __restrict__ pii, int n, float p0, float rcp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) pii[i] = powf(__fdiv_rn(p[i], p0), rcp);
}
"""

_ARWEN_ALIAS_RE = re.compile(r"\bW\.(" + "|".join(_PHASE_CD_ALIASES) + r")\b")


def kernel_source(directory: Path, snow_moments: str = "upstream") -> str:
    """The expanded source of this module's kernels from TEMPO's headers in ``directory``."""
    directory = Path(directory)
    directory = directory.resolve()
    seen: set[Path] = set()

    def expand(source: str, base: Path) -> str:
        def one(match: re.Match) -> str:
            path = (base / match.group(1)).resolve()
            if path in seen:
                return ""
            seen.add(path)
            text = path.read_text(encoding="utf-8")
            if path.parent == directory:
                text = _tf._float_header(text, path.name, snow_moments)
                for pat, rep in _FP32_LIBM_SUBS:
                    text = pat.sub(rep, text)
                if path.name == "tempo_common.cuh":
                    old_tt = (
                        "struct TempoTend {\n"
                        "#define TEMPO_TT_MEMBER(name) TCol<float> name;\n"
                        "  TEMPO_TEND_FIELDS(TEMPO_TT_MEMBER)\n"
                        "#undef TEMPO_TT_MEMBER\n"
                        "};\n"
                    )
                    if text.count(old_tt) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: tiled TempoTend anchor drifted")
                    text = text.replace(old_tt, _ARWEN_TEND_SPLIT + "\n" + _ARWEN_TGAMMAF_HELPER, 1)
                elif path.name == "tempo_processes.cuh":
                    # get_t1_subl a level at a time, where it is read, in place of a column array.
                    gt_anchor = "TEMPO_HDN inline void get_t1_subl("
                    if text.count(gt_anchor) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: get_t1_subl anchor drifted")
                    text = text.replace(gt_anchor, _T1_SUBL_HELPER + "\n" + gt_anchor, 1)
                    old_subl_decl = "  float t1_subl[TEMPO_NZP];\n"
                    old_subl_call = "  for (int k = 0; k < TEMPO_NZP; ++k) t1_subl[k] = 0.0f;\n  get_t1_subl(P, C, nz, rho, temp, qvsi, tcond, diffu, ssati, t1_subl);\n"
                    if text.count(old_subl_decl) != 2 or text.count(old_subl_call) != 2:
                        raise ValueError(f"WOOF-ArWen+ TEMPO: kernels/tempo325 moved: t1_subl stack anchors drifted ({text.count(old_subl_decl)}, {text.count(old_subl_call)})")
                    text = text.replace(old_subl_decl, "")
                    text = text.replace(old_subl_call, "")
                    text = text.replace("* t1_subl[k] *", "* arwen_t1_subl_k(P, rho[k], temp[k], qvsi[k], tcond[k], diffu[k], ssati[k]) *")
                elif path.name == "tempo_column.cuh":
                    # The first call is the ordinary runtime's.
                    lfs_old = "  const bool local_first_step = C.first_call_main != 0;"
                    if text.count(lfs_old) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: local_first_step anchor drifted")
                    text = text.replace(lfs_old, "  const bool local_first_step = false;", 1)
                    old_wa_block = (
                        "struct TempoWork {\n"
                        "#define TEMPO_WA_MEMBER(name) TCol<float> name;\n"
                        "  TEMPO_WORK_ARRAYS(TEMPO_WA_MEMBER)\n"
                        "#undef TEMPO_WA_MEMBER\n"
                    )
                    if text.count(old_wa_block) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: tiled TempoWork anchor drifted")
                    text = text.replace(old_wa_block, _ARWEN_WORK_HEAD_REPL, 1)
                    st_anchor = "TEMPO_HDN inline void sum_tendencies("
                    if text.count(st_anchor) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: sum_tendencies anchor drifted")
                    text = text.replace(st_anchor, _CLOUD_ONLY_HELPERS + "\n" + st_anchor, 1)
                    if text.count(_DIAG_ZERO_PRE) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: diag-zero anchor drifted")
                    text = text.replace(_DIAG_ZERO_PRE, _DIAG_ZERO_POST, 1)
                    def_gate = _tf._FLOAT_LITERAL.sub(
                        lambda m: m.group(1) + "f",
                        _tf._DOUBLE.sub("float", _tf._DO_MICRO_GATE_DEFERRED),
                    )
                    orig_gate = _tf._FLOAT_LITERAL.sub(
                        lambda m: m.group(1) + "f",
                        _tf._DOUBLE.sub("float", _tf._DO_MICRO_GATE),
                    )
                    if def_gate in text:
                        text = text.replace(def_gate, orig_gate, 1)
                    if text.count(_PHASEB_ORIG) != 1:
                        raise ValueError("WOOF-ArWen+ TEMPO: kernels/tempo325 moved: Phase-B anchor drifted")
                    text = text.replace(_PHASEB_ORIG, _PHASEB_ARWEN, 1)
                    text = _ARWEN_ALIAS_RE.sub(r"W.T._\1", text)
                    for name_a, old_s, new_s in (
                        ("smo_init", _SMO_INIT_ORIG, _SMO_INIT_ARWEN),
                        ("snow_init", _SNOW_INIT_ORIG, _SNOW_INIT_ARWEN),
                        ("hail_split", _HAIL_SPLIT_ORIG, _HAIL_SPLIT_ARWEN),
                        ("post_rain_snow", _POST_RAIN_SNOW_ORIG, _POST_RAIN_SNOW_ARWEN),
                        ("final_rs", _FINAL_RS_ORIG, _FINAL_RS_ARWEN),
                        ("phase_d", _PHASED_ANCHOR, _PHASED_REPL),
                        ("hail_diag", _HAIL_DIAG_ANCHOR, _HAIL_DIAG_REPL),
                        ("graupel_hail_post", _GRAUPEL_HAIL_POST_ORIG, _GRAUPEL_HAIL_POST_ARWEN),
                        ("final_gh", _FINAL_GH_ORIG, _FINAL_GH_ARWEN),
                        ("recomb_gh", _RECOMB_GH_ORIG, _RECOMB_GH_ARWEN),
                        ("cond_evap", _COND_EVAP_ORIG, _COND_EVAP_ARWEN),
                    ):
                        if text.count(old_s) != 1:
                            raise ValueError(f"WOOF-ArWen+ TEMPO: kernels/tempo325 moved: {name_a} anchor drifted (count={text.count(old_s)})")
                        text = text.replace(old_s, new_s, 1)
                elif path.name == "tempo_cloud_ml.cuh":
                    text = _ARWEN_ALIAS_RE.sub(r"W.T._\1", text)
            return expand(text, path.parent)
        return _tr._QUOTED_INCLUDE.sub(one, source)

    from woof.core.pass_bound import bounded
    return bounded(expand(_ARWEN_KERNEL_MAIN, directory))


_ARWEN_MOD_CACHE: dict[tuple, cp.RawModule] = {}


def _compile(directory: Path, nz_max: int, snow_moments: str = "upstream") -> cp.RawModule:
    key = (int(cp.cuda.Device().id), str(directory.resolve()), int(nz_max), snow_moments)
    mod = _ARWEN_MOD_CACHE.get(key)
    if mod is None:
        source = kernel_source(directory, snow_moments)
        options = ("-std=c++17", f"-I{directory.resolve()}", f"-DTEMPO_NZ_MAX={int(nz_max)}", "-DTEMPO_GEN=325",
                   "-DTEMPO_FAST_FLOAT=1", "-DTEMPO_DEFER_ZERO=1")
        mod = cp.RawModule(code=source, options=options)
        mod.compile()
        from woof.certify.kernel_manifest import record_module
        record_module("woof.core.arwen_plus_tempo:main", source=source, options=options, module=mod)
        _ARWEN_MOD_CACHE[key] = mod
    return mod


def _default_work_bytes() -> int:
    """The column work block: ``WOOF_TEMPO_WORK_BYTES``, else up to 5.5 GiB of a 24 GiB card, 2 GiB of a 16 GiB
    one and 1 GiB of a smaller one.  A domain takes only what its active columns need."""
    raw = os.environ.get("WOOF_TEMPO_WORK_BYTES", "").strip()
    if raw:
        return int(raw)
    _, total = cp.cuda.runtime.memGetInfo()
    return (11 << 29) if total >= (23 << 30) else (2 << 30) if total >= (14 << 30) else (1 << 30)


class ArwenPlusTempoRuntime(_tr.TempoRuntime):
    """:class:`woof.core.tempo_runtime.TempoRuntime` with this module's step for a warm aerosol-aware call."""

    def __init__(self, *args, **kwargs):
        kwargs["max_work_bytes"] = _default_work_bytes()
        super().__init__(*args, **kwargs)
        if self.version != "v3.2.5" or not self.fast_float or self.mixed:
            self._arwen_ready = False
            return
        self._arwen_mod = _compile(self._directory, self.nz_max, self.snow_moments)
        self._ak_sizes = self._arwen_mod.get_function("tempo_arwen_sizes")
        self._ak_classify = self._arwen_mod.get_function("tempo_arwen_classify_dry2")
        self._ak_prefix = self._arwen_mod.get_function("tempo_arwen_prefix2")
        self._ak_scatter = self._arwen_mod.get_function("tempo_arwen_scatter2")
        self._ak_pack = self._arwen_mod.get_function("tempo_arwen_pack_perm_dev")
        self._ak_columns = self._arwen_mod.get_function("tempo_arwen_columns_perm_dev")
        self._ak_columns_cloud = self._arwen_mod.get_function("tempo_arwen_columns_cloud_dev")
        self._ak_columns_cloud_fast = self._arwen_mod.get_function("tempo_arwen_columns_cloud_fast_dev")
        self._ak_unpack = self._arwen_mod.get_function("tempo_arwen_unpack_perm_dev")
        self._ak_exner = self._arwen_mod.get_function("tempo_arwen_exner_f32")

        sz = cp.empty(4, dtype=cp.int64)
        self._ak_sizes((1,), (1,), (sz,))
        self.arwen_work_bytes = int(sz[0].item())
        self.arwen_col_bytes = int(sz[1].item())
        arwen_ctx_bytes = int(sz[2].item())
        if arwen_ctx_bytes != self.ctx_dtype.itemsize:
            raise RuntimeError(f"the WOOF-ArWen+ TEMPO context is {arwen_ctx_bytes} bytes on the card and {self.ctx_dtype.itemsize} on the host")
        per_col = self.arwen_work_bytes + self.arwen_col_bytes
        raw_batch = max(32, int(self._max_work_bytes // per_col))
        self.arwen_batch = (raw_batch // 32) * 32
        self.arwen_tpb = 128

        # The column order and the surface rows, kept from step to step.
        self._ag_ncol = 0
        self._ag_bucket = None
        self._ag_counts = cp.empty(2, dtype=cp.int32)
        self._ag_cursors = cp.empty(2, dtype=cp.int32)
        self._ag_meta = cp.empty(3, dtype=cp.int32)  # [n_precip, off_cloud (32-aligned), end_cloud]
        self._ag_perm = None
        self._ag_sfc_f32 = None
        self._cloud_stream = cp.cuda.Stream(non_blocking=True)
        self._ev_pack_done = cp.cuda.Event(disable_timing=True)
        self._ev_cloud_done = cp.cuda.Event(disable_timing=True)
        self._arwen_ready = True
        #: woof.core.tempo.apply's preparation through this module.
        self.fused_io = sys.modules[__name__]

    def _arwen_buffers(self, n: int, transient_block=None):
        """(column, work) blocks for ``n`` columns, borrowed from the domain's transient block when it is free.

        MYNN, the legacy radiation and TEMPO never hold their workspaces at once.
        """
        n_tiles = -(-n // 32) * 32
        ncols = n_tiles * self.arwen_col_bytes // 8
        nwork = n_tiles * self.arwen_work_bytes // 8
        start = -(-ncols // 64) * 64
        need_bytes = (start + nwork) * 8
        if transient_block is not None and transient_block.active is None:
            lease = transient_block.lease("tempo_arwen_plus", need=need_bytes)
            buf = lease.take(need_bytes).view(cp.float64)
            return buf[:ncols], buf[start:start + nwork], lease

        from woof.core import column_scratch
        buf = column_scratch.borrow(need_bytes).view(cp.float64)
        return buf[:ncols], buf[start:start + nwork], None

    def _ensure_grid_bufs(self, ny: int, nx: int) -> None:
        ncol = ny * nx
        if ncol == self._ag_ncol and self._ag_sfc_f32 is not None and self._ag_sfc_f32.shape == (8, ny, nx):
            return
        self._ag_ncol = ncol
        self._ag_bucket = cp.empty(ncol, dtype=cp.uint8)
        self._ag_perm = cp.empty(ncol + 32, dtype=cp.int32)
        self._ag_sfc_f32 = cp.empty((8, ny, nx), dtype=cp.float32)

    def exner(self, pressure, output):
        if not getattr(self, "_arwen_ready", False):
            return super().exner(pressure, output)
        if (pressure.dtype != np.float32 or output.dtype != np.float32
                or pressure.shape != output.shape or not pressure.flags.c_contiguous
                or not output.flags.c_contiguous):
            raise ValueError("TEMPO Exner requires matching contiguous float32 arrays")
        n = int(pressure.size)
        tpb = 256
        blocks = (n + tpb - 1) // tpb
        self._ak_exner((blocks,), (tpb,), (
            pressure, output, np.int32(n), np.float32(c.P0), np.float32(c.RCP),
        ))

    def _can_use_arwen_fast(self, fields, cfg, exner, eff_out, skip_coldiag) -> bool:
        why = None
        if not self._arwen_ready:
            why = "its kernels were not built on this card"
        elif self.first_call:
            why = "the first call only, which seeds the number concentrations"
        elif exner is None or not skip_coldiag or eff_out is None:
            why = "this caller asks for column diagnostics or gives no Exner function or effective radii"
        elif not (cfg.aerosolaware and cfg.hailaware):
            why = f"aerosolaware = {cfg.aerosolaware}, hailaware = {cfg.hailaware} (it holds both on)"
        else:
            bad = [k for k in _tr.STATE_FIELDS if fields.get(k) is None or fields[k].dtype != np.float32
                   or not fields[k].flags.c_contiguous]
            if bad:
                why = "these fields are not contiguous binary32 arrays: " + ", ".join(bad)
        if why is None:
            return True
        from woof.core.regional_speed import note_slow_path
        note_slow_path("ARWEN_PLUS_TEMPO", why)
        return False

    def step(self, fields, dt, cfg=_tr.TempoConfig(), *, exner=None, surface_emission=None,
             qc_bl=None, fraction_bl=None, eff_out=None, refl_out=None, skip_coldiag=False,
             transient_block=None):
        if not self._can_use_arwen_fast(fields, cfg, exner, eff_out, skip_coldiag):
            # The run's first call seeds the scheme's number concentrations and is the ordinary runtime's, in
            # batches of at most 1 GiB; its work block is given back before the domain's own is borrowed.
            first, batch = bool(self.first_call), self.batch
            if first and transient_block is not None:
                self.batch = min(batch, max(32, (1 << 30) // max(1, self.work_bytes + self.col_bytes)))
            try:
                return super().step(
                    fields, dt, cfg, exner=exner, surface_emission=surface_emission, qc_bl=qc_bl,
                    fraction_bl=fraction_bl, eff_out=eff_out, refl_out=refl_out, skip_coldiag=skip_coldiag)
            finally:
                self.batch = batch
                if first and transient_block is not None:
                    from woof.core import column_scratch
                    column_scratch.release(cp.cuda.runtime.getDevice())
                    cp.get_default_memory_pool().free_all_blocks()

        nz, ny, nx = fields["p"].shape
        if nz > self.nz_max:
            raise ValueError(f"nz={nz} exceeds TEMPO_NZ_MAX={self.nz_max}")
        ncol = ny * nx
        self._ensure_grid_bufs(ny, nx)
        effc, effi, effs = eff_out
        null_ptr = np.uint64(0)
        refl_arg = refl_out if refl_out is not None else null_ptr
        emis_arg = surface_emission if surface_emission is not None else null_ptr
        # The surface emission is added once: in pack, before the column physics (surface_emission_before, the HRRR
        # start's order), or in unpack, after it.  The classifier adds it to a dry column, which reaches neither.
        before_arg, after_arg = (emis_arg, null_ptr) if cfg.surface_emission_before else (null_ptr, emis_arg)
        qc_bl_arg = qc_bl if (cfg.ml_for_bl_nc and qc_bl is not None) else null_ptr
        fr_bl_arg = fraction_bl if (cfg.ml_for_bl_nc and fraction_bl is not None) else null_ptr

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
        ctx["hailhyperaware_flag"] = int(cfg.hailaware and cfg.hailhyperaware)
        ctx["diagnostic_aerosols_flag"] = 0

        dt_f32 = np.float32(dt)
        aero_i = np.int32(1 if cfg.aerosolaware else 0)
        hail_i = np.int32(1 if cfg.hailaware else 0)

        f_t, f_p, f_w, f_dz = fields["t"], fields["p"], fields["w"], fields["dz"]
        f_qv, f_qc, f_qr, f_qi = fields["qv"], fields["qc"], fields["qr"], fields["qi"]
        f_qs, f_qg, f_ni, f_nr = fields["qs"], fields["qg"], fields["ni"], fields["nr"]
        f_nc, f_nwfa, f_nifa, f_ng, f_qb = (
            fields["nc"], fields["nwfa"], fields["nifa"], fields["ng"], fields["qb"]
        )

        # Dry columns are finished here; the rest are ordered precipitating, then cloudy.
        self._ag_counts.fill(0)
        tpb_c = 128
        blk_c = (ncol + tpb_c - 1) // tpb_c
        self._ak_classify((blk_c,), (tpb_c,), (
            self.blob, ctx,
            f_t, f_p, exner, f_qv, f_qc, f_qr, f_qi, f_qs, f_qg,
            f_ni, f_nr, f_nc, f_nwfa, f_ng, f_qb,
            emis_arg, dt_f32,
            np.int32(nz), np.int32(ncol),
            self._ag_sfc_f32, refl_arg, effc, effi, effs,
            self._ag_bucket, self._ag_counts,
        ))
        self._ak_prefix((1,), (1,), (self._ag_counts, self._ag_cursors, self._ag_meta))
        self._ak_scatter((blk_c,), (tpb_c,), (self._ag_bucket, np.int32(ncol), self._ag_cursors, self._ag_perm))

        # Pack, the two column kernels, unpack, a batch at a time.
        tpb = self.arwen_tpb
        batch = self.arwen_batch
        n_slots = ncol + 32
        n_alloc = min(batch, n_slots)
        cols_buf, work_buf, lease = self._arwen_buffers(
            n_alloc, transient_block=transient_block,
        )
        cur_stream = cp.cuda.get_current_stream()
        try:
            for c0 in range(0, n_slots, batch):
                n = min(batch, n_slots - c0)
                blk = (n + tpb - 1) // tpb
                cloud_blk = (n + 127) // 128
                self._ak_pack((blk,), (tpb,), (
                    f_t, f_p, f_w, f_dz, f_qv, f_qc, f_qr, f_qi, f_qs, f_qg,
                    f_ni, f_nr, f_nc, f_nwfa, f_nifa, f_ng, f_qb,
                    exner, before_arg, dt_f32,
                    np.int32(nz), np.int32(ncol), np.int32(c0), np.int32(n),
                    self._ag_meta, self._ag_perm, cols_buf,
                ))
                col_args = (
                    self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0),
                    self._ag_meta, self._ag_perm, cols_buf, work_buf,
                    qc_bl_arg, fr_bl_arg, np.int32(ncol),
                )
                precip_k = self._ak_columns
                use_cloud_fast = (
                    int(cfg.semi_sedi) == 0 and not cfg.refl10cm
                    and qc_bl_arg is null_ptr and fr_bl_arg is null_ptr
                )
                cloud_k = self._ak_columns_cloud_fast if use_cloud_fast else self._ak_columns_cloud
                cloud_args = (
                    (self.blob, ctx, np.int32(n), np.int32(nz), np.int32(c0),
                     self._ag_meta, self._ag_perm, cols_buf, work_buf)
                    if use_cloud_fast else col_args
                )
                # The two kinds sit in separate tiles, so the cloudy kernel runs beside the other on its own stream.
                self._ev_pack_done.record(cur_stream)
                self._cloud_stream.wait_event(self._ev_pack_done)
                precip_k((blk,), (tpb,), col_args)
                with self._cloud_stream:
                    cloud_k((cloud_blk,), (128,), cloud_args)
                self._ev_cloud_done.record(self._cloud_stream)
                cur_stream.wait_event(self._ev_cloud_done)
                self._ak_unpack((blk,), (tpb,), (
                    f_t, f_qv, f_qc, f_qr, f_qi, f_qs, f_qg,
                    f_ni, f_nr, f_nc, f_nwfa, f_nifa, f_ng, f_qb,
                    exner, after_arg, dt_f32,
                    aero_i, hail_i,
                    np.int32(nz), np.int32(ncol), np.int32(c0), np.int32(n),
                    self._ag_meta, self._ag_perm, cols_buf, work_buf,
                    self._ag_sfc_f32, refl_arg, effc, effi, effs,
                ))
        finally:
            if lease is not None:
                lease.close()

        self.first_call = False
        return {
            "surface": dict(zip(_tr.SURFACE_DIAGS, self._ag_sfc_f32)),
            "column": {},
        }
