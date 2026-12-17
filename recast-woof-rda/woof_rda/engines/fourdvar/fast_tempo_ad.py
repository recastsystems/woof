#!/usr/bin/env python3
"""Zero-tape FP32 TEMPO v3.2.5 Phase-2 adjoint of the 4dvar engine.

Drop-in replacement for TempoPhase2 + Tempo325AnalyticalF32Twin (standalone FP32 CUDA):
  1. Replaces the MiniTape (tag_buf/p_buf/av_buf HBM tape) in rev_sl_sedi_step with a zero-tape
     FP32 analytical reverse adjoint of semilagrangian_sedimentation (Juang and Hong 2010).
     Rain and graupel sedimentation AD drops from about 139 ms/step to about 5-8 ms/step, and the
     10.1 GB sedimentation scratch is no longer allocated.
  2. No duplicate tw.record() inside _phase2_ad_step (the forward runs once with keep=True).
  3. All TempoPhase2 wrapper arithmetic stays in FP32 on sm_120 (no cp.float64 conversions).
  4. No per-step cp.get_default_memory_pool().free_all_blocks() (release() does nothing during
     trajectory stepping; memory is freed only on an explicit close()).
  5. No .f64 PTX instructions (checked on sm_120).
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Dict, Optional

import cupy as cp
import numpy as np

from woof.ad.tempo_gfs import runtime as R
from woof.ad.tempo_gfs.phase2 import SPECIES, SURFACE, TempoPhase2
from woof.ad.gfs_v17.analytical.tempo325_ad_fast import (
    SL_SUB_BASE,
    Tempo325AnalyticalF32Twin,
    _ctx_to_f32,
    generate_fast_f32_source,
    load_twin_module,
    twin_compile_target,
)

# Exact zero-tape pure-FP32 analytical reverse adjoint of semilagrangian_sedimentation
_ZERO_TAPE_REV_SL_SEDI_CUH = r"""
__device__ __forceinline__ void rev_sl_sedi_step(
    const TempoParams& P, const TempoCtx& C, int nz, ads_ad::TempoWork& W,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, bool has_precip,
    float* xr_bar, const float* dq_bar, float precip_bar,
    float* vt_bar, float* dz_bar, float* rho_bar) {
  const float inv_steps = 1.0f / (float)steps;
  const float dt_sub = C.global_dt * inv_steps;
  const float inv_dt_sub = C.global_inverse_dt * (float)steps;
  const float con1 = 0.05f;
  const float fa1 = 9.0f / 16.0f;
  const float fa2 = 1.0f / 16.0f;

  float zi[TEMPO_NZP + 2], wi[TEMPO_NZP + 2], za[TEMPO_NZP + 2], dza[TEMPO_NZP + 2];
  float qa[TEMPO_NZP + 2], qmi[TEMPO_NZP + 2], qpi[TEMPO_NZP + 2];
  unsigned char decfl_clamped[TEMPO_NZP];
  unsigned char slope_active[TEMPO_NZP];

  for (int k = 1; k <= nz + 2; ++k) {
    zi[k] = 0.0f; wi[k] = 0.0f; za[k] = 0.0f; dza[k] = 0.0f;
    qa[k] = 0.0f; qmi[k] = 0.0f; qpi[k] = 0.0f;
  }
  zi[1] = 0.0f;
  for (int k = 1; k <= nz; ++k) zi[k + 1] = zi[k] + dz_in[k];

  wi[1] = vt_in[1];
  wi[2] = 0.5f * (vt_in[2] + vt_in[1]);
  for (int k = 3; k <= nz - 1; ++k) {
    wi[k] = fa1 * (vt_in[k] + vt_in[k - 1]) - fa2 * (vt_in[k + 1] + vt_in[k - 2]);
  }
  wi[nz] = 0.5f * (vt_in[nz] + vt_in[nz - 1]);
  wi[nz + 1] = 0.0f;  // vt[nz+1] = 0
  for (int k = 2; k <= nz; ++k) {
    if (vt_in[k] == 0.0f) wi[k] = vt_in[k - 1];
  }
  for (int k = nz; k >= 1; --k) {
    float decfl = (wi[k + 1] - wi[k]) * dt_sub / dz_in[k];
    if (decfl > con1) {
      wi[k] = wi[k + 1] - con1 * dz_in[k] * inv_dt_sub;
      decfl_clamped[k] = 1;
    } else {
      decfl_clamped[k] = 0;
    }
  }
  for (int k = 1; k <= nz + 1; ++k) za[k] = zi[k] - wi[k] * dt_sub;
  za[nz + 2] = zi[nz + 1];
  for (int k = 1; k <= nz + 1; ++k) dza[k] = za[k + 1] - za[k];
  for (int k = 1; k <= nz; ++k) qa[k] = xr_in[k] * dz_in[k] / dza[k];
  qa[nz + 1] = 0.0f;

  for (int k = 2; k <= nz; ++k) {
    float dip = (qa[k + 1] - qa[k]) / (dza[k + 1] + dza[k]);
    float dim = (qa[k] - qa[k - 1]) / (dza[k - 1] + dza[k]);
    if (dip * dim <= 0.0f) {
      qmi[k] = qa[k];
      qpi[k] = qa[k];
      slope_active[k] = 0;
    } else {
      float qpi_t = qa[k] + 0.5f * (dip + dim) * dza[k];
      float qmi_t = 2.0f * qa[k] - qpi_t;
      bool bad = (C.rain_snow_closed_flag ? (qpi_t < 0.0f) : (qpi_t > 0.0f)) || (qmi_t < 0.0f);
      if (bad) {
        qpi[k] = qa[k];
        qmi[k] = qa[k];
        slope_active[k] = 0;
      } else {
        qpi[k] = qpi_t;
        qmi[k] = qmi_t;
        slope_active[k] = 1;
      }
    }
  }
  qpi[1] = qa[1];
  qmi[1] = qa[1];
  qmi[nz + 1] = qa[nz + 1];
  qpi[nz + 1] = qa[nz + 1];

  float zi_bar[TEMPO_NZP + 2], za_bar[TEMPO_NZP + 2], dza_bar[TEMPO_NZP + 2];
  float qa_bar[TEMPO_NZP + 2], qmi_bar[TEMPO_NZP + 2], qpi_bar[TEMPO_NZP + 2];
  float xr_in_bar[TEMPO_NZP];
  for (int k = 1; k <= nz + 2; ++k) {
    zi_bar[k] = 0.0f; za_bar[k] = 0.0f; dza_bar[k] = 0.0f;
    qa_bar[k] = 0.0f; qmi_bar[k] = 0.0f; qpi_bar[k] = 0.0f;
  }
  for (int k = 1; k <= nz; ++k) xr_in_bar[k] = 0.0f;

  // Reverse of surface precip loop (Step 9)
  if (has_precip && precip_bar != 0.0f) {
    for (int k = 1; k <= nz; ++k) {
      if (za[k] < 0.0f && za[k + 1] <= 0.0f) {
        qa_bar[k] += precip_bar * dza[k];
        dza_bar[k] += precip_bar * qa[k];
      } else if (za[k] < 0.0f && za[k + 1] > 0.0f) {
        float inv_dza = 1.0f / dza[k];
        float th = -za[k] * inv_dza;
        float th2 = th * th;
        float qqd = 0.5f * (qpi[k] - qmi[k]);
        float qqh = qqd * th2 + qmi[k] * th;
        float g_qqh = precip_bar * dza[k];
        dza_bar[k] += precip_bar * qqh;
        float g_qqd = g_qqh * th2;
        qpi_bar[k] += 0.5f * g_qqd;
        qmi_bar[k] += g_qqh * th - 0.5f * g_qqd;
        float g_th = g_qqh * (2.0f * qqd * th + qmi[k]);
        za_bar[k] += -g_th * inv_dza;
        dza_bar[k] += -g_th * th * inv_dza;
        break;
      }
    }
  }

  // Forward index search + immediate reverse of vertical remap loop (Step 8)
  int kb = 1;
  int kt = 1;
  int k_break = nz + 1;
  for (int k = 1; k <= nz; ++k) {
    kb = ads_f::imax(kb - 1, 1);
    kt = ads_f::imax(kt - 1, 1);
    if (zi[k] >= za[nz + 1]) {
      k_break = k;
      break;
    }
    for (int kk = kb; kk <= nz; ++kk) {
      if (zi[k] <= za[kk + 1]) { kb = kk; break; }
    }
    for (int kk = kt; kk <= nz + 2; ++kk) {
      if (zi[k + 1] <= za[kk]) { kt = kk; break; }
    }
    kt = kt - 1;

    float xr_raw = xr_in[k];
    float zsum = 0.0f, qsum = 0.0f;
    float tl = 0.0f, th = 0.0f, tl2 = 0.0f, th2 = 0.0f, qqd_b = 0.0f, qqd_t = 0.0f, dql = 0.0f, dqh = 0.0f;
    if (kt == kb) {
      float inv_d = 1.0f / dza[kb];
      tl = (zi[k] - za[kb]) * inv_d;
      th = (zi[k + 1] - za[kb]) * inv_d;
      tl2 = tl * tl;
      th2 = th * th;
      qqd_b = 0.5f * (qpi[kb] - qmi[kb]);
      float qqh = qqd_b * th2 + qmi[kb] * th;
      float qql = qqd_b * tl2 + qmi[kb] * tl;
      xr_raw = (qqh - qql) / (th - tl);
    } else if (kt > kb) {
      float inv_db = 1.0f / dza[kb];
      tl = (zi[k] - za[kb]) * inv_db;
      tl2 = tl * tl;
      qqd_b = 0.5f * (qpi[kb] - qmi[kb]);
      float qql = qqd_b * tl2 + qmi[kb] * tl;
      dql = qa[kb] - qql;
      zsum = (1.0f - tl) * dza[kb];
      qsum = dql * dza[kb];
      for (int m = kb + 1; m <= kt - 1; ++m) {
        zsum += dza[m];
        qsum += qa[m] * dza[m];
      }
      float inv_dt = 1.0f / dza[kt];
      th = (zi[k + 1] - za[kt]) * inv_dt;
      th2 = th * th;
      qqd_t = 0.5f * (qpi[kt] - qmi[kt]);
      dqh = qqd_t * th2 + qmi[kt] * th;
      zsum += th * dza[kt];
      qsum += dqh * dza[kt];
      xr_raw = qsum / zsum;
    }

    float orho = 1.0f / rho_in[k];
    bool keep_raw = (xr_raw > limit);
    float xr_out = keep_raw ? xr_raw : limit;

    float g_xten = dq_bar[k] * C.global_inverse_dt;
    float g_xout = xr_bar[k] + g_xten * orho;
    xr_in_bar[k] += -g_xten * orho;
    rho_bar[k] += -g_xten * (xr_out - xr_in[k]) * (orho * orho);

    float g_xraw = keep_raw ? g_xout : 0.0f;
    if (g_xraw == 0.0f) continue;

    if (kt == kb) {
      float inv_dtl = 1.0f / (th - tl);
      float g_qqh = g_xraw * inv_dtl;
      float g_qql = -g_qqh;
      float g_th = g_qqh * (2.0f * qqd_b * th + qmi[kb]) - g_xraw * xr_raw * inv_dtl;
      float g_tl = g_qql * (2.0f * qqd_b * tl + qmi[kb]) + g_xraw * xr_raw * inv_dtl;
      float g_qqd = g_qqh * th2 + g_qql * tl2;
      qpi_bar[kb] += 0.5f * g_qqd;
      qmi_bar[kb] += g_qqh * th + g_qql * tl - 0.5f * g_qqd;
      float inv_d = 1.0f / dza[kb];
      zi_bar[k] += g_tl * inv_d;
      zi_bar[k + 1] += g_th * inv_d;
      za_bar[kb] += -(g_tl + g_th) * inv_d;
      dza_bar[kb] += -(g_tl * tl + g_th * th) * inv_d;
    } else if (kt > kb) {
      float inv_zs = 1.0f / zsum;
      float g_qsum = g_xraw * inv_zs;
      float g_zsum = -g_xraw * xr_raw * inv_zs;

      float dza_b = dza[kb];
      float inv_db = 1.0f / dza_b;
      dza_bar[kb] += g_zsum * (1.0f - tl) + g_qsum * dql;
      float g_tl = -g_zsum * dza_b - g_qsum * dza_b * (2.0f * qqd_b * tl + qmi[kb]);
      qa_bar[kb] += g_qsum * dza_b;
      float g_qql = -g_qsum * dza_b;
      qpi_bar[kb] += 0.5f * g_qql * tl2;
      qmi_bar[kb] += g_qql * (tl - 0.5f * tl2);
      zi_bar[k] += g_tl * inv_db;
      za_bar[kb] += -g_tl * inv_db;
      dza_bar[kb] += -g_tl * tl * inv_db;

      for (int m = kb + 1; m <= kt - 1; ++m) {
        dza_bar[m] += g_zsum + g_qsum * qa[m];
        qa_bar[m] += g_qsum * dza[m];
      }

      float dza_t = dza[kt];
      float inv_dt = 1.0f / dza_t;
      dza_bar[kt] += g_zsum * th + g_qsum * dqh;
      float g_th = g_zsum * dza_t + g_qsum * dza_t * (2.0f * qqd_t * th + qmi[kt]);
      float g_dqh = g_qsum * dza_t;
      qpi_bar[kt] += 0.5f * g_dqh * th2;
      qmi_bar[kt] += g_dqh * (th - 0.5f * th2);
      zi_bar[k + 1] += g_th * inv_dt;
      za_bar[kt] += -g_th * inv_dt;
      dza_bar[kt] += -g_th * th * inv_dt;
    } else {
      xr_in_bar[k] += g_xraw;
    }
  }
  for (int k = k_break; k <= nz; ++k) {
    xr_in_bar[k] += xr_bar[k];
  }

  // Reverse of Step 7: qpi, qmi -> qa, dza
  qa_bar[1] += qpi_bar[1] + qmi_bar[1];
  for (int k = 2; k <= nz; ++k) {
    if (!slope_active[k]) {
      qa_bar[k] += qpi_bar[k] + qmi_bar[k];
    } else {
      float inv_sp = 1.0f / (dza[k + 1] + dza[k]);
      float inv_sm = 1.0f / (dza[k - 1] + dza[k]);
      float dip = (qa[k + 1] - qa[k]) * inv_sp;
      float dim = (qa[k] - qa[k - 1]) * inv_sm;
      qa_bar[k] += 2.0f * qmi_bar[k];
      float gp = qpi_bar[k] - qmi_bar[k];
      qa_bar[k] += gp;
      dza_bar[k] += gp * 0.5f * (dip + dim);
      float g_d = gp * 0.5f * dza[k];
      float g_dip_s = g_d * inv_sp;
      qa_bar[k + 1] += g_dip_s;
      qa_bar[k] -= g_dip_s;
      float g_dzap = -g_dip_s * dip;
      dza_bar[k + 1] += g_dzap;
      dza_bar[k] += g_dzap;
      float g_dim_s = g_d * inv_sm;
      qa_bar[k] += g_dim_s;
      qa_bar[k - 1] -= g_dim_s;
      float g_dzam = -g_dim_s * dim;
      dza_bar[k - 1] += g_dzam;
      dza_bar[k] += g_dzam;
    }
  }

  // Reverse of Step 6: qa[k] = xr_in[k] * dz_in[k] / dza[k]
  for (int k = 1; k <= nz; ++k) {
    float inv_d = 1.0f / dza[k];
    float gq = qa_bar[k];
    xr_in_bar[k] += gq * dz_in[k] * inv_d;
    dz_bar[k] += gq * xr_in[k] * inv_d;
    dza_bar[k] += -gq * qa[k] * inv_d;
  }

  // Reverse of Step 5: dza[k] = za[k+1] - za[k]
  for (int k = 1; k <= nz + 1; ++k) {
    za_bar[k + 1] += dza_bar[k];
    za_bar[k] -= dza_bar[k];
  }

  // Reverse of Step 4: za[nz+2] = zi[nz+1]; za[k] = zi[k] - wi[k] * dt_sub
  zi_bar[nz + 1] += za_bar[nz + 2];
  float wi_bar[TEMPO_NZP + 2];
  for (int k = 1; k <= nz + 1; ++k) {
    zi_bar[k] += za_bar[k];
    wi_bar[k] = -za_bar[k] * dt_sub;
  }

  // Reverse of Step 3: decfl clamp (reverse order k = 1..nz)
  for (int k = 1; k <= nz; ++k) {
    if (decfl_clamped[k]) {
      wi_bar[k + 1] += wi_bar[k];
      dz_bar[k] += -wi_bar[k] * (con1 * inv_dt_sub);
      wi_bar[k] = 0.0f;
    }
  }

  // Reverse of Step 2: wi -> vt
  for (int k = 2; k <= nz; ++k) {
    if (vt_in[k] == 0.0f) {
      vt_bar[k - 1] += wi_bar[k];
      wi_bar[k] = 0.0f;
    }
  }
  vt_bar[1] += wi_bar[1];
  vt_bar[2] += 0.5f * wi_bar[2];
  vt_bar[1] += 0.5f * wi_bar[2];
  for (int k = 3; k <= nz - 1; ++k) {
    float g = wi_bar[k];
    vt_bar[k] += fa1 * g;
    vt_bar[k - 1] += fa1 * g;
    vt_bar[k + 1] -= fa2 * g;
    vt_bar[k - 2] -= fa2 * g;
  }
  vt_bar[nz] += 0.5f * wi_bar[nz];
  vt_bar[nz - 1] += 0.5f * wi_bar[nz];

  // Reverse of Step 1: zi[k+1] = zi[k] + dz_in[k]
  float acc_zi = 0.0f;
  for (int k = nz; k >= 1; --k) {
    acc_zi += zi_bar[k + 1];
    dz_bar[k] += acc_zi;
  }

  for (int k = 1; k <= nz; ++k) xr_bar[k] = xr_in_bar[k];
}
"""


# The Eulerian sedimentation reverse (cloud, ice, snow, graupel, rain) keeps the six dual-number level arrays of a
# reversed substep and its checkpoint rows here, one record per column of a launch, instead of on the thread's stack.
# THE BREAKAGE THIS PREVENTS: the driver reserves a kernel's stack for every thread the card can run at once. At 35,872
# bytes a thread that was 8.7 GiB on an RTX 5090, outside CuPy's pool and whatever the mesh, and a 125,667-cell
# analysis ran out of a 32 GB card. The arithmetic is the same; only where the arrays live changes.
_SEDI_SCRATCH_CUH = """
struct SediScratch {
  adp_rt::DF32<7> d7[6][TEMPO_NZP];
  float rows[2][EUL_MAX_CKPT + EUL_CKPT_STRIDE][TEMPO_NZP];
};
extern "C" __global__ void tempo_f32_sedi_scratch_bytes(int* out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) out[0] = (int)sizeof(SediScratch);
}
"""


def _env_int(name: str, default: int) -> int:
    """An integer switch; empty means the default, and false, no or off mean 0, as the other WOOF_RDA switches."""
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return int(default)
    if v in ("false", "no", "off"):
        return 0
    return int(v)


def _sedi_min_blocks(src: str) -> str:
    """The Eulerian sedimentation reverses are built for WOOF_RDA_TEMPO_SEDI_MIN_BLOCKS (default 4) blocks of 128 on a
    multiprocessor, by __launch_bounds__. That sets the register budget only: the arithmetic is the same source and the
    output the same bits (129,042 cells x 59 levels: the reverse's hashes equal; ice 25.7 to 21.3 ms, the whole TEMPO
    reverse 119.1 to 114.7 ms, 32 GB RTX 50-series card). 0 builds them as before."""
    k = _env_int("WOOF_RDA_TEMPO_SEDI_MIN_BLOCKS", 4)
    if k <= 0:
        return src
    old = "__launch_bounds__(128) tempo_f32_sedi_"
    if src.count(old) != 5:
        raise RuntimeError(f"TEMPO sedimentation source changed: {src.count(old)} kernels at 128 threads, expected 5")
    return src.replace(old, f"__launch_bounds__(128, {k}) tempo_f32_sedi_")


def _sedi_scratch_in_card_memory(src: str) -> str:
    """Move the Eulerian sedimentation reverse's level arrays and checkpoint rows off the per-thread stack."""
    def sub(text, old, new, count=1):
        if text.count(old) != count:
            raise RuntimeError(f"TEMPO sedimentation source changed: {text.count(old)} x {old[:80]!r}, expected {count}")
        return text.replace(old, new)

    src = sub(src, "    float* vt_bar, float* dz_bar, float* rho_bar) {\n  using D7 = adp_rt::DF32<7>;\n"
                   "  D7 xr[TEMPO_NZP], vt[TEMPO_NZP], dz[TEMPO_NZP], rho[TEMPO_NZP], xten[TEMPO_NZP], sed_r[TEMPO_NZP];\n",
              "    float* vt_bar, float* dz_bar, float* rho_bar, adp_rt::DF32<7> (*S7)[TEMPO_NZP]) {\n"
              "  using D7 = adp_rt::DF32<7>;\n"
              "  D7 *xr = S7[0], *vt = S7[1], *dz = S7[2], *rho = S7[3], *xten = S7[4], *sed_r = S7[5];\n")
    src = sub(src, "#define EUL_MAX_CKPT 8\n", "#define EUL_MAX_CKPT 8\n" + _SEDI_SCRATCH_CUH)
    # every call hands over this column's record
    lines, calls = src.split("\n"), 0
    for i, ln in enumerate(lines):
        if "rev_euler_sedi_df7(P, C, nz," in ln and ln.rstrip().endswith("rho_bar);"):
            lines[i] = ln.rstrip()[:-len("rho_bar);")] + "rho_bar, W->d7);"
            calls += 1
    if calls != 8:
        raise RuntimeError(f"TEMPO sedimentation source changed: {calls} reversed substeps, expected 8")
    src = "\n".join(lines)
    rows = lambda k, seg: f"W->rows[{k}]" + (" + EUL_MAX_CKPT" if seg else "")
    for name, old_new in {
        "tempo_f32_sedi_cloud_ad": (),
        "tempo_f32_sedi_ice_ad": (
            ("  float ri_ck[EUL_MAX_CKPT][TEMPO_NZP], ni_ck[EUL_MAX_CKPT][TEMPO_NZP];\n",
             f"  float (*ri_ck)[TEMPO_NZP] = {rows(0, 0)}; float (*ni_ck)[TEMPO_NZP] = {rows(1, 0)};\n"),
            ("  float ri_seg[EUL_CKPT_STRIDE][TEMPO_NZP], ni_seg[EUL_CKPT_STRIDE][TEMPO_NZP];\n",
             f"  float (*ri_seg)[TEMPO_NZP] = {rows(0, 1)}; float (*ni_seg)[TEMPO_NZP] = {rows(1, 1)};\n")),
        "tempo_f32_sedi_snow_ad": (
            ("  float rs_ck[EUL_MAX_CKPT][TEMPO_NZP], rs_w[TEMPO_NZP]",
             f"  float (*rs_ck)[TEMPO_NZP] = {rows(0, 0)}; float rs_w[TEMPO_NZP]"),
            ("  float rs_seg[EUL_CKPT_STRIDE][TEMPO_NZP];\n",
             f"  float (*rs_seg)[TEMPO_NZP] = {rows(0, 1)};\n")),
        "tempo_f32_sedi_graupel_eul_ad": (
            ("  float rg_ck[EUL_MAX_CKPT][TEMPO_NZP], rg_w[TEMPO_NZP]",
             f"  float (*rg_ck)[TEMPO_NZP] = {rows(0, 0)}; float rg_w[TEMPO_NZP]"),
            ("  float rg_seg[EUL_CKPT_STRIDE][TEMPO_NZP];\n",
             f"  float (*rg_seg)[TEMPO_NZP] = {rows(0, 1)};\n")),
        "tempo_f32_sedi_rain_eul_ad": (
            ("  float rr_ck[EUL_MAX_CKPT][TEMPO_NZP], nr_ck[EUL_MAX_CKPT][TEMPO_NZP], rr_w[TEMPO_NZP]",
             f"  float (*rr_ck)[TEMPO_NZP] = {rows(0, 0)}; float (*nr_ck)[TEMPO_NZP] = {rows(1, 0)}; float rr_w[TEMPO_NZP]"),
            ("  float rr_seg[EUL_CKPT_STRIDE][TEMPO_NZP], nr_seg[EUL_CKPT_STRIDE][TEMPO_NZP];\n",
             f"  float (*rr_seg)[TEMPO_NZP] = {rows(0, 1)}; float (*nr_seg)[TEMPO_NZP] = {rows(1, 1)};\n")),
    }.items():
        a = src.index(f"void __launch_bounds__(128) {name}(")
        b = src.find('extern "C" __global__', a)
        kern, rest = src[a:b], src[b:]
        chunked = name == "tempo_f32_sedi_graupel_eul_ad"
        kern = sub(kern, "float* __restrict__ xbar_out) {\n",
                   "float* __restrict__ xbar_out" + (", int c0, int n_c" if chunked else "")
                   + ", char* __restrict__ sedi_scr) {\n")
        record = "  SediScratch* W = reinterpret_cast<SediScratch*>(sedi_scr) + tid;\n"
        if chunked:
            kern = sub(kern, "  const int c = (int)blockIdx.x * blockDim.x + threadIdx.x;\n"
                             "  if (c >= ncol || !did_micro[c]) return;\n",
                       "  const int tid = (int)blockIdx.x * blockDim.x + threadIdx.x;\n  const int c = c0 + tid;\n"
                       "  if (tid >= n_c || c >= ncol || !did_micro[c]) return;\n" + record)
        else:
            kern = sub(kern, "  if (tid >= n_act) return;\n", "  if (tid >= n_act) return;\n" + record)
        for old, new in old_new:
            kern = sub(kern, old, new)
        src = src[:a] + kern + rest
    return src


def _patch_tempo_source_zero_tape(src: str) -> str:
    """Replace MiniTape rev_sl_sedi_step with exact zero-tape pure-FP32 analytical adjoint."""
    anchor = "__device__ __forceinline__ void rev_sl_sedi_step("
    i0 = src.find(anchor)
    if i0 < 0:
        raise RuntimeError("Could not locate rev_sl_sedi_step in generated TEMPO source")
    depth = 0
    started = False
    i1 = i0
    for pos in range(i0, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
            started = True
        elif ch == "}":
            depth -= 1
            if started and depth == 0:
                i1 = pos + 1
                break
    patched = src[:i0] + _ZERO_TAPE_REV_SL_SEDI_CUH.strip() + src[i1:]
    patched = re.sub(r"g_mt\[threadIdx\.x\]\.bind\([^;]*\);", "// zero-tape: no g_mt bind", patched)
    patched = re.sub(r"if\s*\(\s*g_mt\[threadIdx\.x\]\.ovf\s*\)\s*\{[^}]*\}", "// zero-tape: no ovf", patched)

    anchor = "template<int K>\nstruct DF32 {"
    if patched.count(anchor) != 1 or patched.count("float d[K];") != 1:
        raise RuntimeError("Expected one TEMPO dual definition and one derivative array")
    patched = patched.replace(anchor, _DERIVATIVE_PAIR + anchor)
    return _pointwise_reverse(patched.replace("float d[K];", "DerivativePair d[K];"))


def _pointwise_reverse(source: str) -> str:
    """Use the same scalar dual arithmetic for each column of the local Jacobian.

    Different widths of dual numbers can lead to different rounding of the
    replayed values in a cell. Keep the three work lists and their sets of
    active fields. The tangent contains the complete cell input mapping.
    """
    entry = source.index("void tempo_f32_stage_a_tl(")
    start = source.index("  using D1 = ", entry)
    end = source.index("  for (int m = 0; m < YA_NVAR;", start)
    cell = source[start:end]
    pattern = r"xdot_in\[(\d+) \* ntot \+ idx\]"
    fields = [int(q) for q in re.findall(pattern, cell)]
    if fields != [0, 1, 4, 5, 6, 7, 8, 9, 10, 11]:
        raise RuntimeError("Unexpected TEMPO pointwise tangent inputs")
    cell = re.sub(pattern, r"(field == \1 ? 1.0f : 0.0f)", cell)
    for suffix in ("p0_df3", "p0_df5", "p1_df5"):
        entry = source.index("tempo_f32_stage_a_ad_" + suffix + "(")
        start = source.index("  using D", entry)
        end = source.index("\n}", start)
        old = source[start:end]
        seeds = re.findall(r"xbar_out\[(\d+) \* ntot \+ idx\] +\+=", old)
        if len(seeds) != int(suffix[-1]) or any(int(q) not in fields for q in seeds):
            raise RuntimeError("Unexpected TEMPO pointwise reverse outputs")
        loop = f"""
  const int fields[] = {{{", ".join(seeds)}}};
  #pragma unroll 1
  for (int j = 0; j < {len(seeds)}; ++j) {{
    const int field = fields[j];
{cell}
    float bar = 0.0f;
    for (int m = 0; m < YA_NVAR; ++m) bar += yb[m] * ya[m].d[0];
    xbar_out[field * ntot + idx] += bar;
  }}"""
        source = source[:start] + loop + source[end:]
    return source


_DERIVATIVE_PAIR = r"""
// Carry a residual in the derivative only. The primal remains a float.
// With explicit rounding, a subsequent FMA cannot absorb a product whose
// low part is needed to recover a nearly cancelled ice number tendency.
struct DerivativePair {
    float hi, lo;
    DerivativePair() = default;
    __device__ __forceinline__ DerivativePair(float value) : hi(value), lo(0.0f) {}
    __device__ __forceinline__ DerivativePair(float h, float l) : hi(h), lo(l) {}
    __device__ __forceinline__ operator float() const { return __fadd_rn(hi, lo); }
};
__device__ __forceinline__ DerivativePair normalise_pair(float h, float l) {
    float s = __fadd_rn(h, l);
    return DerivativePair(s, __fadd_rn(__fsub_rn(h, s), l));
}
__device__ __forceinline__ DerivativePair operator+(DerivativePair a, DerivativePair b) {
    float h = __fadd_rn(a.hi, b.hi);
    float v = __fsub_rn(h, a.hi);
    float l = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(h, v)), __fsub_rn(b.hi, v));
    return normalise_pair(h, __fadd_rn(l, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ DerivativePair operator-(DerivativePair a) {
    return DerivativePair(-a.hi, -a.lo);
}
__device__ __forceinline__ DerivativePair operator-(DerivativePair a, DerivativePair b) {
    return a + (-b);
}
__device__ __forceinline__ DerivativePair operator*(DerivativePair a, float b) {
    float h = __fmul_rn(a.hi, b);
    return normalise_pair(h, __fmaf_rn(a.lo, b, __fmaf_rn(a.hi, b, -h)));
}
__device__ __forceinline__ DerivativePair operator*(float b, DerivativePair a) {
    return a * b;
}
"""


class ZeroTapeTempoTwin(Tempo325AnalyticalF32Twin):
    """Zero-tape SL pure-FP32 TEMPO v3.2.5 twin (0 HBM mini-tape, 0 .f64 PTX, 0 free_all_blocks)."""

    def __init__(self, rt, nz_max: int, *, sedi_chunk: int = 163842, check_pins_flag: bool = True):
        from woof.core.tempo_fast import float_blob
        self.rt = rt
        self.nz_max = int(nz_max)
        self.regularized = False
        self.held_precip = False
        self.sedi_chunk = int(sedi_chunk)
        self.slab_ops = 16

        if rt.blob.dtype == cp.float32:
            self.blob_f32 = rt.blob
        else:
            b_host = cp.asnumpy(rt.blob)
            self.blob_f32 = cp.asarray(float_blob(b_host, rt.layout))

        raw_src, self.manifest = generate_fast_f32_source(check=check_pins_flag)
        self.source = _sedi_min_blocks(_sedi_scratch_in_card_memory(_patch_tempo_source_zero_tape(raw_src)))
        opts = (
            "-std=c++17",
            f"-DTEMPO_NZ_MAX={self.nz_max}",
            "-DTEMPO_GEN=325",
            "-DSEDI_BLOCK=128",
        )
        # The engine's rule for this source: NVRTC 12 and 13 build the reverse wrong for a compute capability 12.x card
        # (RTX 5070 to 5090), so there it is built as PTX of an older architecture, which the driver compiles.
        # THE BREAKAGE: the reverse was up to 4.0e-3 from its own tangent on an RTX 5090 (8 Dec 2026, NVRTC 12.9).
        self.compile_target = twin_compile_target(cp.cuda.nvrtc.getVersion(), cp.cuda.Device().compute_capability)
        self.module = load_twin_module(self.source, opts, self.compile_target)
        self._k_check     = self.module.get_function("tempo_f32_check_micro")
        self._k_a_fwd     = self.module.get_function("tempo_f32_stage_a_fwd")
        self._k_a_tl      = self.module.get_function("tempo_f32_stage_a_tl")
        self._k_a_ad_p0d3 = self.module.get_function("tempo_f32_stage_a_ad_p0_df3")
        self._k_a_ad_p0d5 = self.module.get_function("tempo_f32_stage_a_ad_p0_df5")
        self._k_a_ad_p1d5 = self.module.get_function("tempo_f32_stage_a_ad_p1_df5")
        self._k_b_fwd     = self.module.get_function("tempo_f32_stage_b_fwd")
        self._k_b_tl      = self.module.get_function("tempo_f32_stage_b_tl")
        self._k_c_fwd     = self.module.get_function("tempo_f32_stage_c_fwd")
        self._k_c_tl      = self.module.get_function("tempo_f32_stage_c_tl")
        self._k_c_ad      = self.module.get_function("tempo_f32_stage_c_ad")
        self._k_sfc_fwd   = self.module.get_function("tempo_f32_sfc_fwd")
        self._k_sfc_tl    = self.module.get_function("tempo_f32_sfc_tl")
        self._k_sfc_ad    = self.module.get_function("tempo_f32_sfc_ad")
        self._k_cpass_ad  = self.module.get_function("tempo_f32_sedi_cloud_pass_ad")
        self._k_cloud_ad  = self.module.get_function("tempo_f32_sedi_cloud_ad")
        self._k_ice_ad    = self.module.get_function("tempo_f32_sedi_ice_ad")
        self._k_snow_ad   = self.module.get_function("tempo_f32_sedi_snow_ad")
        self._k_gsl_ad    = self.module.get_function("tempo_f32_sedi_graupel_sl_ad")
        self._k_geul_ad   = self.module.get_function("tempo_f32_sedi_graupel_eul_ad")
        self._k_rdry_ad   = self.module.get_function("tempo_f32_sedi_rain_dry_ad")
        self._k_rsl_ad    = self.module.get_function("tempo_f32_sedi_rain_sl_ad")
        self._k_reul_ad   = self.module.get_function("tempo_f32_sedi_rain_eul_ad")
        b = cp.zeros(1, dtype=cp.int32)
        self.module.get_function("tempo_f32_sedi_scratch_bytes")((1,), (1,), (b,))
        self._sedi_record_bytes = int(b.item())

        self._dummy_u32 = cp.zeros(1, dtype=cp.uint32)
        self._dummy_f32 = cp.zeros(1, dtype=cp.float32)
        self._sl_ck = None
        self._sl_ck_cap = (0, 0, 0)
        self._mt_tag = self._mt_p = self._mt_av = None
        self._mt_cap = (0, 0, 0, SL_SUB_BASE)

    #: Columns per launch of the Eulerian sedimentation reverse, one scratch record each (about 1 GiB at 59 levels).
    SEDI_CHUNK = 32768

    def _sedi_launch(self, kern, columns, head, tail, scratch) -> None:
        """kern over the listed columns, SEDI_CHUNK at a time; the launches share the scratch, in order."""
        for s in range(0, int(columns.size), self.SEDI_CHUNK):
            part = columns[s:s + self.SEDI_CHUNK]
            m = int(part.size)
            kern(((m + 127) // 128,), (128,), (*head, part, np.int32(m), *tail, scratch))

    def release(self) -> None:
        return  # No free_all_blocks() thrashing.

    def close(self) -> None:
        self._sl_ck = None
        self._sl_ck_cap = (0, 0, 0)

    def _ensure_sl_ck(self, nchunk: int, nz: int, sub_depth: int):
        nwarps = (nchunk + 31) // 32
        nz1 = nz + 1
        depth = max(2, int(sub_depth))
        if self._sl_ck_cap[0] < nwarps or self._sl_ck_cap[1] < nz1 or self._sl_ck_cap[2] < depth:
            nw = max(nwarps, self._sl_ck_cap[0])
            n1 = max(nz1, self._sl_ck_cap[1])
            dp = max(depth, self._sl_ck_cap[2])
            self._sl_ck = cp.empty(nw * 10 * dp * n1 * 32, dtype=cp.float32)
            self._sl_ck_cap = (nw, n1, dp)
        return self._sl_ck

    def _sl_launch_fast(self, rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar,
                        cols_g, n_g, cols_r, n_r, retry_g, retry_r, ovf_dev):
        # Graupel
        if n_g > 0:
            sub_g_all = rec["col_sub_g"]
            max_g = int(sub_g_all.max().item())
            if max_g <= 1:
                self._k_gsl_ad(((n_g + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), cols_g, np.int32(0), np.int32(n_g),
                    rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                    ybbar, sfcbar_raw, yabar, xbar, self._dummy_f32,
                    self._dummy_u32, self._dummy_f32, self._dummy_f32,
                    np.int32(1), np.int32(1), np.int32(1), np.int32(1),
                    retry_g, ovf_dev))
            else:
                g1 = cols_g[sub_g_all[cols_g] <= 1]
                g2 = cols_g[sub_g_all[cols_g] > 1]
                ng1, ng2 = int(g1.size), int(g2.size)
                if ng1 > 0:
                    self._k_gsl_ad(((ng1 + 127) // 128,), (128,), (
                        self.blob_f32, c32, np.int32(nz), np.int32(n), g1, np.int32(0), np.int32(ng1),
                        rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                        ybbar, sfcbar_raw, yabar, xbar, self._dummy_f32,
                        self._dummy_u32, self._dummy_f32, self._dummy_f32,
                        np.int32(1), np.int32(1), np.int32(1), np.int32(1),
                        retry_g, ovf_dev))
                if ng2 > 0:
                    ck_g = self._ensure_sl_ck(ng2, nz, max_g)
                    self._k_gsl_ad(((ng2 + 127) // 128,), (128,), (
                        self.blob_f32, c32, np.int32(nz), np.int32(n), g2, np.int32(0), np.int32(ng2),
                        rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                        ybbar, sfcbar_raw, yabar, xbar, ck_g,
                        self._dummy_u32, self._dummy_f32, self._dummy_f32,
                        np.int32(1), np.int32(1), np.int32(1), np.int32(max_g),
                        retry_g, ovf_dev))

        # Rain
        if n_r > 0:
            sub_r_act = rec["col_sub_r"][cols_r]
            max_r = int(sub_r_act.max().item())
            if max_r <= 1:
                self._k_rsl_ad(((n_r + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n), cols_r, np.int32(0), np.int32(n_r),
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"],
                    ybbar, sfcbar_raw, yabar, xbar, self._dummy_f32,
                    self._dummy_u32, self._dummy_f32, self._dummy_f32,
                    np.int32(1), np.int32(1), np.int32(1), np.int32(1),
                    retry_r, ovf_dev))
            else:
                r1 = cols_r[sub_r_act <= 1]
                r2 = cols_r[sub_r_act > 1]
                nr1, nr2 = int(r1.size), int(r2.size)
                if nr1 > 0:
                    self._k_rsl_ad(((nr1 + 127) // 128,), (128,), (
                        self.blob_f32, c32, np.int32(nz), np.int32(n), r1, np.int32(0), np.int32(nr1),
                        rec["x_in"], rec["ya_buf"], rec["flags_buf"],
                        ybbar, sfcbar_raw, yabar, xbar, self._dummy_f32,
                        self._dummy_u32, self._dummy_f32, self._dummy_f32,
                        np.int32(1), np.int32(1), np.int32(1), np.int32(1),
                        retry_r, ovf_dev))
                if nr2 > 0:
                    ck_r = self._ensure_sl_ck(nr2, nz, max_r)
                    self._k_rsl_ad(((nr2 + 127) // 128,), (128,), (
                        self.blob_f32, c32, np.int32(nz), np.int32(n), r2, np.int32(0), np.int32(nr2),
                        rec["x_in"], rec["ya_buf"], rec["flags_buf"],
                        ybbar, sfcbar_raw, yabar, xbar, ck_r,
                        self._dummy_u32, self._dummy_f32, self._dummy_f32,
                        np.int32(1), np.int32(1), np.int32(1), np.int32(max_r),
                        retry_r, ovf_dev))

    def record_f32(self, x_in: cp.ndarray, ctx: np.ndarray, *, keep: bool = True) -> dict:
        """Pure-FP32 forward pass directly on packed (12, nz, n) float32 array (zero FP64)."""
        nz = int(x_in.shape[1])
        n = int(x_in.shape[2])
        c32 = _ctx_to_f32(ctx)
        ntot = nz * n

        did_micro = cp.empty(n, dtype=cp.uint8)
        col_any_qr = cp.empty(n, dtype=cp.uint8)
        col_any_qc = cp.empty(n, dtype=cp.uint8)
        col_sub_r = cp.empty(n, dtype=cp.uint8)
        col_sub_g = cp.empty(n, dtype=cp.uint8)
        col_sub_s = cp.empty(n, dtype=cp.uint8)
        col_sub_i = cp.empty(n, dtype=cp.uint8)
        ya_buf = cp.empty((28, nz, n), dtype=cp.float32)
        flags_buf = cp.empty((nz, n), dtype=cp.uint16)
        yb_buf = cp.empty((10, nz, n), dtype=cp.float32)
        sfc_raw = cp.empty((5, n), dtype=cp.float32)
        y_3d = cp.empty((9, nz, n), dtype=cp.float32)
        sfc_out = cp.empty((6, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)
        self._k_check(g_col, (128,), (self.blob_f32, np.int32(nz), np.int32(n), x_in, did_micro))
        self._k_a_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, flags_buf))
        self._k_b_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro,
                                      ya_buf, flags_buf, yb_buf, sfc_raw, col_any_qr, col_any_qc,
                                      col_sub_r, col_sub_g, col_sub_s, col_sub_i))
        self._k_c_fwd(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n), x_in, did_micro, ya_buf, yb_buf, y_3d))
        self._k_sfc_fwd(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n), did_micro, ya_buf, sfc_raw, sfc_out))

        rec = {"y_3d": y_3d, "sfc_out": sfc_out, "n": n, "nz": nz, "c32": c32}
        if keep:
            rec.update({
                "x_in": x_in, "did_micro": did_micro,
                "col_any_qr": col_any_qr, "col_any_qc": col_any_qc,
                "col_sub_r": col_sub_r, "col_sub_g": col_sub_g,
                "col_sub_s": col_sub_s, "col_sub_i": col_sub_i,
                "ya_buf": ya_buf, "flags_buf": flags_buf,
                "yb_buf": yb_buf, "sfc_raw": sfc_raw,
            })
        return rec

    def adj_f32(self, rec: dict, ybar_3d: cp.ndarray, sfcbar_in: cp.ndarray) -> cp.ndarray:
        """Pure-FP32 zero-tape adjoint returning (12, nz, n) float32 xbar."""
        nz, n = rec["nz"], rec["n"]
        ntot = nz * n
        c32 = rec["c32"]
        semi_sedi = int(c32["semi_sedi_flag"][0])

        xbar = cp.zeros((12, nz, n), dtype=cp.float32)
        yabar = cp.zeros((28, nz, n), dtype=cp.float32)
        ybbar = cp.zeros((10, nz, n), dtype=cp.float32)
        sfcbar_raw = cp.zeros((5, n), dtype=cp.float32)

        g_col = ((n + 127) // 128,)
        g_cell = ((ntot + 255) // 256,)

        self._k_sfc_ad(g_col, (128,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                       rec["did_micro"], rec["ya_buf"], rec["sfc_raw"], sfcbar_in, sfcbar_raw))
        self._k_c_ad(g_cell, (256,), (self.blob_f32, c32, np.int32(nz), np.int32(n),
                                      rec["did_micro"], rec["ya_buf"], rec["yb_buf"],
                                      ybar_3d, xbar, yabar, ybbar))

        self._k_cpass_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], ybbar, yabar))
        active_qc = cp.flatnonzero(rec["col_any_qc"]).astype(cp.int32)
        n_qc = int(active_qc.size)
        head = (self.blob_f32, c32, np.int32(nz), np.int32(n))
        scratch = cp.empty(self._sedi_record_bytes * min(self.SEDI_CHUNK, ((n + 127) // 128) * 128), dtype=cp.uint8)
        if n_qc > 0:
            self._sedi_launch(self._k_cloud_ad, active_qc, head, (
                rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch)
        self._sedi_launch(self._k_ice_ad, cp.argsort(rec["col_sub_i"]).astype(cp.int32), head, (
            rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch)
        self._sedi_launch(self._k_snow_ad, cp.argsort(rec["col_sub_s"]).astype(cp.int32), head, (
            rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["yb_buf"], rec["flags_buf"],
            ybbar, sfcbar_raw, yabar, xbar), scratch)

        self._k_rdry_ad(g_cell, (256,), (np.int32(nz), np.int32(n), rec["did_micro"], rec["col_any_qr"], ybbar, yabar))
        active_qr = cp.flatnonzero(rec["col_any_qr"]).astype(cp.int32)
        n_qr = int(active_qr.size)

        if semi_sedi:
            ovf_dev = cp.zeros(1, dtype=cp.int32)
            retry_g = cp.zeros(n, dtype=cp.int32)
            retry_r = cp.zeros(n, dtype=cp.int32)
            order_g = cp.arange(n, dtype=cp.int32)
            self._sl_launch_fast(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar,
                                 order_g, n, active_qr, n_qr, retry_g, retry_r, ovf_dev)
            if int(ovf_dev.item()) != 0:
                raise RuntimeError(f"Unexpected SL overflow in zero-tape adjoint: code={int(ovf_dev.item())}")
        else:
            for c0 in range(0, n, self.SEDI_CHUNK):
                m = min(self.SEDI_CHUNK, n - c0)
                self._k_geul_ad(((m + 127) // 128,), (128,), (
                    *head, rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                    ybbar, sfcbar_raw, yabar, xbar, np.int32(c0), np.int32(m), scratch))
            if n_qr > 0:
                self._sedi_launch(self._k_reul_ad, active_qr, head, (
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch)
        del scratch

        fl_flat = rec["flags_buf"].ravel()
        did_all = bool(cp.all(rec["did_micro"] != 0))
        if did_all:
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(~m_r).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero((fl_flat & np.uint16(0x3BD)) != 0).astype(cp.int32)
        else:
            did_flat = cp.broadcast_to(rec["did_micro"][None, :] != 0, (nz, n)).ravel()
            m_r = (fl_flat & np.uint16((1 << 1) | (1 << 6))) != 0
            idx_p0d3 = cp.flatnonzero(did_flat & (~m_r)).astype(cp.int32)
            idx_p0d5 = cp.flatnonzero(did_flat & m_r).astype(cp.int32)
            idx_p1d5 = cp.flatnonzero(did_flat & ((fl_flat & np.uint16(0x3BD)) != 0)).astype(cp.int32)
        if _env_int("WOOF_RDA_TEMPO_STAGE_A_SORT", 1):
            # The five-field lists in the order of their cells' branch flags (stable), so a warp's cells take the same
            # branches. A cell's reverse writes only its own entries, so the order cannot change a bit (hashes equal;
            # the two lists 32.2 to 29.6 ms, 32 GB RTX 50-series card). The three-field list was slower sorted.
            idx_p0d5 = idx_p0d5[cp.argsort(fl_flat[idx_p0d5], kind="stable")]
            idx_p1d5 = idx_p1d5[cp.argsort(fl_flat[idx_p1d5], kind="stable")]

        for kern, idxs in (
            (self._k_a_ad_p0d3, idx_p0d3),
            (self._k_a_ad_p0d5, idx_p0d5),
            (self._k_a_ad_p1d5, idx_p1d5),
        ):
            n_act = int(idxs.size)
            if n_act > 0:
                kern(((n_act + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n),
                    idxs, np.int32(n_act), rec["x_in"], yabar, xbar))
        return xbar


class ZeroTapeTempoPhase2(TempoPhase2):
    """Drop-in TempoPhase2 using ZeroTapeTempoTwin: FP32, single-record AD, no free_all_blocks."""

    def __init__(self, nz: int, dt: float, *, inner_seconds: float = 0.0, mp_tend_lim: float = 10.0,
                 tile: int = 163842, runtime=None, stabilize_policy=None):
        super().__init__(nz, dt, inner_seconds=inner_seconds, mp_tend_lim=mp_tend_lim,
                         tile=tile, runtime=runtime, stabilize_policy=stabilize_policy)
        self.tw = ZeroTapeTempoTwin(self.rt, self.nz, sedi_chunk=max(163842, int(tile)))
        self.rcp32 = np.float32(self.rcp)

    def release(self) -> None:
        return  # No free_all_blocks() thrashing.

    def close(self) -> None:
        self.tw.close()

    def forward(self, theta, pressure, z_interface, w_interface, species: dict, *,
                keep_for_ad: bool = False, held=None, log_branches: bool = False) -> dict:
        if held is not None or log_branches:
            return super().forward(theta, pressure, z_interface, w_interface, species,
                                   held=held, log_branches=log_branches)
        nz, ncol = theta.shape
        th0 = cp.ascontiguousarray(theta, dtype=cp.float32)
        p32 = cp.ascontiguousarray(pressure, dtype=cp.float32)
        pii = self._exner(p32)
        dz32 = self._dz(cp.ascontiguousarray(z_interface, dtype=cp.float32))
        w32 = cp.ascontiguousarray(w_interface[:-1], dtype=cp.float32)

        th = th0
        q_cur = [cp.ascontiguousarray(species[k], dtype=cp.float32) for k in SPECIES]
        calls = []
        for i in range(self.n_sub):
            x_in = cp.empty((12, nz, ncol), dtype=cp.float32)
            x_in[0] = th * pii
            x_in[1] = p32
            x_in[2] = w32
            x_in[3] = dz32
            for j in range(8):
                x_in[4 + j] = q_cur[j]
            rec_i = self.tw.record_f32(x_in, self.ctx, keep=keep_for_ad)
            y3d = rec_i["y_3d"]
            th_prev = th
            th = y3d[0] / pii
            q_cur = [y3d[1 + j] for j in range(8)]
            if keep_for_ad:
                calls.append((rec_i, th_prev))

        lim = np.float32(np.float32(self.mp_tend_lim) * np.float32(self.dt))
        dth = th - th0
        mpten = cp.maximum(-lim, cp.minimum(lim, dth))
        theta_out = th0 + mpten
        q_out = {SPECIES[j]: q_cur[j] for j in range(8)}
        out = {
            "theta": theta_out,
            "species": q_out,
        }
        if keep_for_ad:
            out.update({
                "theta0": th0,
                "p": p32,
                "pii": pii,
                "inside": cp.abs(dth) <= lim,
                "calls": calls,
            })
        return out

    def ad(self, rec: dict, atheta, aspecies: dict, asurface: dict | None = None) -> dict:
        pii = rec["pii"]
        p = rec["p"]
        nz, ncol = pii.shape
        at = cp.asarray(atheta, dtype=cp.float32)
        inside = rec["inside"]
        ath = cp.where(inside, at, np.float32(0.0))
        ath0 = cp.where(inside, np.float32(0.0), at)
        aq = [cp.asarray(aspecies[k], dtype=cp.float32) for k in SPECIES]

        apii = cp.zeros((nz, ncol), dtype=cp.float32)
        adz = cp.zeros((nz, ncol), dtype=cp.float32)
        aw = cp.zeros((nz, ncol), dtype=cp.float32)
        ap = cp.zeros((nz, ncol), dtype=cp.float32)

        sfcbar_zero = cp.zeros((len(R.OUT_SURFACE), ncol), dtype=cp.float32)
        ybar_3d = cp.empty((9, nz, ncol), dtype=cp.float32)

        calls = rec["calls"]
        inv_pii = np.float32(1.0) / pii
        for i in range(len(calls) - 1, -1, -1):
            rec_i, th_prev = calls[i]
            y_t = rec_i["y_3d"][0]
            ybar_3d[0] = ath * inv_pii
            apii += -ath * y_t * (inv_pii * inv_pii)
            for j in range(8):
                ybar_3d[1 + j] = aq[j]
            xb = self.tw.adj_f32(rec_i, ybar_3d, sfcbar_zero)
            ath = xb[0] * pii
            apii += xb[0] * th_prev
            ap += xb[1]
            aw += xb[2]
            adz += xb[3]
            aq = [xb[4 + j] for j in range(8)]

        ath0 = ath0 + ath
        ap += apii * self.rcp32 * pii / p
        az = cp.zeros((nz + 1, ncol), dtype=cp.float32)
        az[1:] += adz
        az[:-1] -= adz
        awi = cp.zeros((nz + 1, ncol), dtype=cp.float32)
        awi[:-1] = aw
        return {
            "theta": ath0,
            "pressure": ap,
            "z_interface": az,
            "w_interface": awi,
            "species": {SPECIES[j]: aq[j] for j in range(8)},
        }


