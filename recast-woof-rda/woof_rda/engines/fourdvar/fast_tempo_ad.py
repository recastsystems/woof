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


def _slope_at_saturation(src: str) -> str:
    """The backward run's own copies of the cell processes (adp1, adp3, adp5) in air exactly at saturation, over ice or water.

    THE BREAKAGE THIS PREVENTS: with no excess of vapour over ice, growth from vapour and its limits are all 0. The scheme's
    choices then gave the slope of the limit, for cloud ice and for snow, each 0.999 of the new vapour, so more vapour in
    meant less out (-1.00 where the scheme itself gives +0.58), 37,000 times in 25 steps; and the line that sets a vanishing
    excess to 0 took its slope away. Now such a cell is looked at 8 parts in a million above saturation: there growth, its
    limit and the limit on the sum of all growth are told apart by their values, and the slope is that of the one that holds.
    The forecast's copy (adp_f) is not touched: its numbers are the same bits. Only with WOOF_RDA_TEMPO_SLOPE_AT_SATURATION=1; unset: as before."""
    if not _env_int("WOOF_RDA_TEMPO_SLOPE_AT_SATURATION", 0):
        return src
    swaps = [(f"    if (fabs({e}[k]) < PS(eps)) {e}[k] = 0.0f;\n", f"    const bool at_{e} = fabs({e}[k]) < PS(eps);\n") for e in ("ssatw", "ssati")]
    last = "    if (ssati[k] > 0.0f) *supersaturated = true;\n"
    swaps.append((last, last.replace("ssati[k] > 0.0f", "!at_ssati && ssati[k] > 0.0f")
                  + "    if (at_ssatw) { qvs[k].v = qv[k].v * (1.0f - 7.63e-6f); ssatw[k].v = 7.63e-6f; }\n"
                  + "    if (at_ssati) { qvsi[k].v = qv[k].v * (1.0f - 7.63e-6f); ssati[k].v = 7.63e-6f; }\n"))
    for name in ("adp1", "adp3", "adp5"):
        a, end = src.index(f"namespace {name} {{\n"), f"}} // namespace {name}\n"
        b = src.index(end, a)
        part = src[a:b]
        for old, to in swaps:
            if part.count(old) != 1:
                raise RuntimeError(f"TEMPO source changed: {part.count(old)} x {old.strip()!r} in {name}, expected 1")
            part = part.replace(old, to)
        src = src[:a] + part + src[b:]
    return src


# A rate read from one of the scheme's step tables, with a slope along one water mass (the value added is 0).
# The next entry of the table (nine a decade) gives the power of the mass the entry goes with, held within 3.
_TABLE_SLOPE_FN = r"""
__device__ __noinline__ float tab_slope(float v0, float v1, float x) {
  if (!(x > 0.0f) || !((v0 > 0.0f && v1 > 0.0f) || (v0 < 0.0f && v1 < 0.0f)) || v0 == v1) return 0.0f;
  const float ten = powf(10.0f, floorf(log10f(x)));
  const float m = fminf(9.0f, fmaxf(1.0f, floorf(x / ten)));
  const float e = logf(v1 / v0) / logf((m + 1.0f) / m);
  return v0 * fminf(3.0f, fmaxf(-3.0f, e)) / x;
}
__device__ __forceinline__ @T@ tab_ax(float v0, float v1, const @T@& x) { @T@ g = x * tab_slope(v0, v1, x.v); g.v = 0.0f; return g; }
#undef TAB_RFZ
#undef TAB_CFZ
#undef TAB_ICE
#define TAB_RFZ(tab) (@T@(PA4(tab, idx_r, idx_r1, idx_tc, idx_in)) \
    + tab_ax(PA4(tab, idx_r, idx_r1, idx_tc, idx_in), PA4(tab, imin(idx_r + 1, PI(ntb_r)), idx_r1, idx_tc, idx_in), rr[k]))
#define TAB_CFZ(tab) (@T@(PA4(tab, idx_c, idx_n, idx_tc, idx_in)) \
    + tab_ax(PA4(tab, idx_c, idx_n, idx_tc, idx_in), PA4(tab, imin(idx_c + 1, PI(ntb_c)), idx_n, idx_tc, idx_in), rc[k]))
#define TAB_ICE(tab) (@T@(PA2(tab, idx_i, idx_i1)) \
    + tab_ax(PA2(tab, idx_i, idx_i1), PA2(tab, imin(idx_i + 1, PI(ntb_i)), idx_i1), ri[k]))
"""
_TQS = "#define TQS(tab) PA4(tab, idx_s, idx_t, idx_r1, idx_r)"
_TQG = "#define TQG(tab) PA5(tab, idx_g1, idx_g, idx[k], idx_r1, idx_r)"
_TABLE_SWAPS = [("using namespace adp_rt;\n", "using namespace adp_rt;\n" + _TABLE_SLOPE_FN, 1),
    (_TQS, r"""#define TQS(tab) (@T@(PA4(tab, idx_s, idx_t, idx_r1, idx_r)) \
    + tab_ax(PA4(tab, idx_s, idx_t, idx_r1, idx_r), PA4(tab, imin(idx_s + 1, PI(ntb_s)), idx_t, idx_r1, idx_r), rs[k]) \
    + tab_ax(PA4(tab, idx_s, idx_t, idx_r1, idx_r), PA4(tab, idx_s, idx_t, idx_r1, imin(idx_r + 1, PI(ntb_r))), rr[k]))""", 1),
    (_TQG, r"""#define TQG(tab) (@T@(PA5(tab, idx_g1, idx_g, idx[k], idx_r1, idx_r)) \
    + tab_ax(PA5(tab, idx_g1, idx_g, idx[k], idx_r1, idx_r), PA5(tab, idx_g1, imin(idx_g + 1, PI(ntb_g)), idx[k], idx_r1, idx_r), rg[k]) \
    + tab_ax(PA5(tab, idx_g1, idx_g, idx[k], idx_r1, idx_r), PA5(tab, idx_g1, idx_g, idx[k], idx_r1, imin(idx_r + 1, PI(ntb_r))), rr[k]))""", 1),
    *[(f"PA4({t}, idx_r, idx_r1, idx_tc, idx_in)", f"TAB_RFZ({t})", 1) for t in ("tpg_qrfz", "tpi_qrfz", "tni_qrfz", "tnr_qrfz")],
    *[(f"PA4({t}, idx_c, idx_n, idx_tc, idx_in)", f"TAB_CFZ({t})", 1) for t in ("tpi_qcfz", "tni_qcfz")],
    *[(f"PA2({t}, idx_i, idx_i1)", f"TAB_ICE({t})", n) for t, n in (("tpi_ide", 2), ("tps_iaus", 1), ("tni_iaus", 1))]]


def _slope_of_step_tables(src: str) -> str:
    """The backward run's own copies of the cell processes: rates read from step tables get their slope along the water mass.

    THE BREAKAGE THIS PREVENTS: rain caught by snow and graupel, freezing of drops and ice to snow are read from tables with
    nine steps a decade, so their slope was 0: rain that freezes to 98 % in one step was said to keep 86 % of any rain added.
    What was left of it, 2e-8 of 3e-6 kg/kg, carried a drop number whose slope is one over what is left; one backward step
    grew 163 times (3 km, 26 August 2026, 10.4 km up at -36 C). In the forecast itself all the added rain freezes.
    Only the slope along the mass is given: those along drop number and temperature grow without bound over ten minutes.
    The forecast's copy (adp_f) is not touched: its numbers are the same bits. Only with WOOF_RDA_TEMPO_TABLE_SLOPE=1; unset: as before."""
    if not _env_int("WOOF_RDA_TEMPO_TABLE_SLOPE", 0):
        return src
    for name, scalar in (("adp1", "adp_rt::DF32<1>"), ("adp3", "adp_rt::DF32<3>"), ("adp5", "adp_rt::DF32<5>")):
        a, end = src.index(f"namespace {name} {{\n"), f"}} // namespace {name}\n"
        b = src.index(end, a)
        part = src[a:b]
        for old, to, times in _TABLE_SWAPS:
            if part.count(old) != times:
                raise RuntimeError(f"TEMPO source changed: {part.count(old)} x {old.strip()!r} in {name}, expected {times}")
            part = part.replace(old, to.replace("@T@", scalar))
        src = src[:a] + part + src[b:]
    return src


_LEFTOVER_FN = r"""
__device__ __forceinline__ void leftover(const @T@& q, @T@& ten, float dt) {
  if (q.v > 0.0f && q.v + ten.v * dt < 1.0e-4f * q.v) { const float v = ten.v; ten = q * (-1.0f / dt); ten.v = v; }
}
"""


def _slope_of_leftovers(src: str) -> str:
    """The backward run's own copies of the cell processes: what is left of a water that is used up whole has no slope.

    THE BREAKAGE THIS PREVENTS: graupel of 5e-6 kg/kg whose melting in one step comes to all of it but some millionths leaves
    1e-11 kg/kg. The size of the particles in that rest goes with its fourth root, so its slope is one over the rest: one
    backward step grew 345 times (3 km, 26 August 2026, 3.1 km up at +8 C, -191 to -308 per 0.1 g/kg), where a real change of
    the graupel by 0.1, 1 and 10 percent gives -5.5, -0.6 and -0.05. Such a slope holds only for changes as small as the rest.
    So a loss that comes within a ten-thousandth of all of a water is taken as a loss of all of it: what is added is lost as
    well, rain and heat get it, and the rest has no slope (one side of the kink, the same for every quantity).
    The forecast's copy (adp_f) is not touched: its numbers are the same bits. Only with WOOF_RDA_TEMPO_LEFTOVER_SLOPE=1; unset: as before."""
    if not _env_int("WOOF_RDA_TEMPO_LEFTOVER_SLOPE", 0):
        return src
    checks = [(f"    if ({q}1d[k] + {q}ten[k] * {dt} > PS(r1)) {{\n", f"    leftover({q}1d[k], {q}ten[k], C.global_dt);\n")
              for q, dt in (("qc", "dt_"), ("qr", "C.global_dt"), ("qi", "dt_"), ("qs", "dt_"), ("qg", "C.global_dt"))]
    for name, scalar in (("adp1", "adp_rt::DF32<1>"), ("adp3", "adp_rt::DF32<3>"), ("adp5", "adp_rt::DF32<5>")):
        a, end = src.index(f"namespace {name} {{\n"), f"}} // namespace {name}\n"
        b = src.index(end, a)
        part = src[a:b].replace("using namespace adp_rt;\n", "using namespace adp_rt;\n" + _LEFTOVER_FN.replace("@T@", scalar), 1)
        for old, call in checks:
            if part.count(old) != 1:
                raise RuntimeError(f"TEMPO source changed: {part.count(old)} x {old.strip()!r} in {name}, expected 1")
            part = part.replace(old, call + old)
        limit = "if (sump < rate_max) {\n"
        if part.count(limit) != 6:
            raise RuntimeError(f"TEMPO source changed: {part.count(limit)} x {limit.strip()!r} in {name}, expected 6")
        src = src[:a] + part.replace(limit, limit.replace("rate_max", "rate_max * 0.9999f")) + src[b:]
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


# ---------------------------------------------------------------------------------------------------------------------
# Experimental, opt-in, off by default: the stage-a pointwise reverse as ONE reverse-mode pass per cell.
#   WOOF_RDA_TEMPO_STAGE_A_REVERSE=adjoint
# Today's stage-a reverse runs the cell's tangent once per active input field (3 or 5 passes over three lists). This
# one records the cell once with a reverse-mode scalar and sweeps the record back: xbar += J^T yabar for all ten
# inputs in one pass, written to the same fields of the same cells as the three lists (fields 0, 1, 4 of every cell
# that ran the microphysics; 6 and 11 where it had rain; 5 and 7-10 where it had cloud, ice, snow or graupel).
# With the switch unset the twin's source, its kernels and every output are exactly today's: the reverse is a
# separate module, built only when the switch is on.
# ---------------------------------------------------------------------------------------------------------------------
STAGE_A_REVERSE_ENV = "WOOF_RDA_TEMPO_STAGE_A_REVERSE"


def stage_a_reverse_mode() -> str:
    """'adjoint' (one reverse-mode pass per cell, experimental) or 'tangent' (today's per-field passes, the default)."""
    v = os.environ.get(STAGE_A_REVERSE_ENV, "").strip().lower()
    if v in ("", "tangent", "0", "off", "per-field"):
        return "tangent"
    if v == "adjoint":
        return "adjoint"
    raise ValueError(f"{STAGE_A_REVERSE_ENV}={v!r}: expected 'adjoint' or unset")


# A value is its primal v, one node i of the cell's graph (0: it does not depend on the inputs) and s = dv/d(node i),
# in binary32 (ADR_PAIR=1 keeps s, the partials and the adjoints as hi/lo pairs, adp_rt::DerivativePair; on the
# 129,042-cell analysis binary32 matched the per-field passes as closely, in about half the time). A unary function, a
# product or quotient with a constant, or two values of the same node combined only change s, so the record holds one
# entry per binary operation on two different nodes: both parents and both partials (each times its parent's s). The
# ten inputs are nodes 1-10; entry k makes node 11 + k. A thread's record is a row of 16-byte entries in card memory
# (one vector store each, with an L2 evict-last hint), swept back once from the 28 seeded outputs with the adjoints in local memory.
# The primal arithmetic and every local partial are those of adp_rt::DF32 (the tangent's dual number), in binary32.
_STAGE_A_ADJOINT_RT = r"""
// =========================================================================
// Stage-a reverse in one pass per cell (experimental, opt-in)
// =========================================================================
#ifndef ADR_CAP
#define ADR_CAP 512
#endif
#ifndef ADR_BLOCK
#define ADR_BLOCK 128
#endif
#ifndef ADR_MINB
#define ADR_MINB 1
#endif
#ifndef ADR_PAIR
#define ADR_PAIR 0
#endif
#define ADR_NIN 10
#if ADR_PAIR
#define ADR_ESZ 8                       // entry: parents | ga.hi ga.lo gb.hi | gb.lo - - -
#else
#define ADR_ESZ 4                       // entry: parents | ga | gb | -
#endif
#define ADR_REGION (ADR_ESZ * ADR_CAP)  // a thread's share of its block's record (the adjoints are in local memory)
#define ADR_AT(t, k) ((size_t)(t) * ADR_CAP + (k))   // a thread's entries in a row (faster than interleaving threads)
#ifndef ADR_EVL
#define ADR_EVL 1                       // the record's stores ask L2 to keep them ahead of the streaming inputs
#endif
#ifndef ADR_DISCARD
#define ADR_DISCARD 1                   // a swept record is dropped from L2 without a write-back to card memory
#endif
#define ADR_NODES (ADR_NIN + 1 + ADR_CAP)

namespace adr_rt {
#if ADR_PAIR
typedef adp_rt::DerivativePair D;
__device__ __forceinline__ float d_hi(const D& d) { return d.hi; }
#else
typedef float D;
__device__ __forceinline__ float d_hi(float d) { return d; }
#endif

// A value, its derivative s with respect to one node i of the cell's record (i == 0: a constant).
struct RV {
  float v;
  D s;
  int i;
  RV() = default;
  __device__ __forceinline__ RV(float x) : v(x), s(0.0f), i(0) {}
  __device__ __forceinline__ RV(int x) : v((float)x), s(0.0f), i(0) {}
  __device__ __forceinline__ explicit operator int() const { return (int)v; }
  __device__ __forceinline__ explicit operator bool() const { return v != 0.0f; }
};

__shared__ int adr_n[ADR_BLOCK];        // entries recorded by each thread of the block for its cell
__shared__ float* adr_q0;               // the block's records

// Selections in inline PTX: the compiler would turn selections of the derivative into branches, and a branch between
// a product and the sum that uses it keeps the two from fusing into one FMA as they do in the float and tangent cells
// (the saturation polynomials cancel to 1 part in 3e4, so a different contraction moves the ice supersaturation
// across its nucleation threshold). With no branch here, the values flow through the same blocks as there.
#ifndef ADR_ASM_SEL
#define ADR_ASM_SEL 1
#endif
__device__ __forceinline__ float sel_f(int c, float x, float y) {
#if ADR_ASM_SEL
  float r;
  asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %3, 0;\n\tselp.f32 %0, %1, %2, p;\n\t}" : "=f"(r) : "f"(x), "f"(y), "r"(c));
  return r;
#else
  return c ? x : y;
#endif
}
__device__ __forceinline__ int sel_i(int c, int x, int y) {
#if ADR_ASM_SEL
  int r;
  asm("{\n\t.reg .pred p;\n\tsetp.ne.s32 p, %3, 0;\n\tselp.b32 %0, %1, %2, p;\n\t}" : "=r"(r) : "r"(x), "r"(y), "r"(c));
  return r;
#else
  return c ? x : y;
#endif
}
#if ADR_PAIR
__device__ __forceinline__ D sel_d(int c, const D& x, const D& y) { return D(sel_f(c, x.hi, y.hi), sel_f(c, x.lo, y.lo)); }
#else
__device__ __forceinline__ D sel_d(int c, D x, D y) { return sel_f(c, x, y); }
#endif

__device__ __forceinline__ RV rv_mk(float v, D s, int i) { RV r; r.v = v; r.s = s; r.i = i; return r; }
// A constant (i == 0) has s == 0, so its partial products are 0 (or NaN from an infinite partial, which then only
// reaches node 0, whose adjoint is not read).
__device__ __forceinline__ RV rv_un(float v, const RV& a, float p) {
  RV r; r.v = v; r.i = a.i; r.s = a.s * p; return r;
}

// An operand contributes when its partial product is not zero. Two contributing operands on different nodes make an
// entry (a predicated store; the cursor moves only then); otherwise the result keeps the one node, and ga + gb is its
// derivative (the other product is zero, or both are on the same node).
__device__ __forceinline__ RV rv_bin(float v, const RV& a, float pa, const RV& b, float pb) {
  const D ga = a.s * pa, gb = b.s * pb;
  const int ua = d_hi(ga) != 0.0f;
  const int push = ua & (d_hi(gb) != 0.0f) & (a.i != b.i);
  const int t = threadIdx.x;
  const int k = adr_n[t];
  adr_n[t] = k + push;
  const unsigned keep = (unsigned)(push & (k < ADR_CAP));
  const size_t ga_ = __cvta_generic_to_global(adr_q0 + ADR_ESZ * ADR_AT(t, min(k, ADR_CAP - 1)));
  const float tag = __uint_as_float((unsigned)a.i | ((unsigned)b.i << 16));
#if ADR_PAIR
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t"
               "@p st.global.v4.f32 [%1], {%2, %3, %4, %5};\n\t"
               "@p st.global.v4.f32 [%1+16], {%6, %7, %7, %7};\n\t}"
               :: "r"(keep), "l"(ga_), "f"(tag), "f"(ga.hi), "f"(ga.lo), "f"(gb.hi), "f"(gb.lo), "f"(0.0f));
#elif ADR_EVL
  asm volatile("{\n\t.reg .pred p;\n\t.reg .b64 pol;\n\tsetp.ne.u32 p, %0, 0;\n\t"
               "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n\t"
               "@p st.global.L2::cache_hint.v4.f32 [%1], {%2, %3, %4, %5}, pol;\n\t}"
               :: "r"(keep), "l"(ga_), "f"(tag), "f"(ga), "f"(gb), "f"(0.0f));
#else
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %0, 0;\n\t"
               "@p st.global.v4.f32 [%1], {%2, %3, %4, %5};\n\t}"
               :: "r"(keep), "l"(ga_), "f"(tag), "f"(ga), "f"(gb), "f"(0.0f));
#endif
  RV r; r.v = v;
  r.i = sel_i(push, ADR_NIN + 1 + k, sel_i(ua, a.i, b.i));
  r.s = sel_d(push, D(1.0f), ga + gb);
  return r;
}

__device__ __forceinline__ RV operator+(const RV& a, const RV& b) { return rv_bin(a.v + b.v, a, 1.0f, b, 1.0f); }
__device__ __forceinline__ RV operator+(const RV& a, float b) { RV r = a; r.v += b; return r; }
__device__ __forceinline__ RV operator+(float a, const RV& b) { RV r = b; r.v += a; return r; }
__device__ __forceinline__ RV operator+(const RV& a, int b) { return a + (float)b; }
__device__ __forceinline__ RV operator+(int a, const RV& b) { return (float)a + b; }

__device__ __forceinline__ RV operator-(const RV& a, const RV& b) { return rv_bin(a.v - b.v, a, 1.0f, b, -1.0f); }
__device__ __forceinline__ RV operator-(const RV& a, float b) { RV r = a; r.v -= b; return r; }
__device__ __forceinline__ RV operator-(float a, const RV& b) { RV r; r.v = a - b.v; r.s = -b.s; r.i = b.i; return r; }
__device__ __forceinline__ RV operator-(const RV& a, int b) { return a - (float)b; }
__device__ __forceinline__ RV operator-(int a, const RV& b) { return (float)a - b; }
__device__ __forceinline__ RV operator-(const RV& a) { RV r; r.v = -a.v; r.s = -a.s; r.i = a.i; return r; }
__device__ __forceinline__ RV operator+(const RV& a) { return a; }

__device__ __forceinline__ RV operator*(const RV& a, const RV& b) { return rv_bin(a.v * b.v, a, b.v, b, a.v); }
__device__ __forceinline__ RV operator*(const RV& a, float b) { return rv_un(a.v * b, a, b); }
__device__ __forceinline__ RV operator*(float a, const RV& b) { return b * a; }
__device__ __forceinline__ RV operator*(const RV& a, int b) { return a * (float)b; }
__device__ __forceinline__ RV operator*(int a, const RV& b) { return (float)a * b; }

__device__ __forceinline__ RV operator/(const RV& a, const RV& b) {
  const float inv = __frcp_rn(b.v);
  const float q = a.v / b.v;
  return rv_bin(q, a, inv, b, -q * inv);
}
__device__ __forceinline__ RV operator/(const RV& a, float b) {
  const float inv = __frcp_rn(b);
  return rv_un(a.v / b, a, inv);
}
__device__ __forceinline__ RV operator/(float a, const RV& b) {
  const float inv = __frcp_rn(b.v);
  const float q = (a == 1.0f) ? inv : (a / b.v);
  return rv_un(q, b, -q * inv);
}
__device__ __forceinline__ RV operator/(const RV& a, int b) { return a / (float)b; }
__device__ __forceinline__ RV operator/(int a, const RV& b) { return (float)a / b; }

__device__ __forceinline__ RV& operator+=(RV& a, const RV& b) { a = a + b; return a; }
__device__ __forceinline__ RV& operator-=(RV& a, const RV& b) { a = a - b; return a; }
__device__ __forceinline__ RV& operator*=(RV& a, const RV& b) { a = a * b; return a; }
__device__ __forceinline__ RV& operator/=(RV& a, const RV& b) { a = a / b; return a; }
__device__ __forceinline__ RV& operator+=(RV& a, float b) { a.v += b; return a; }
__device__ __forceinline__ RV& operator-=(RV& a, float b) { a.v -= b; return a; }
__device__ __forceinline__ RV& operator*=(RV& a, float b) { a = a * b; return a; }
__device__ __forceinline__ RV& operator/=(RV& a, float b) { a = a / b; return a; }

#define ADR_CMP(OP) \
__device__ __forceinline__ bool operator OP(const RV& a, const RV& b) { return a.v OP b.v; } \
__device__ __forceinline__ bool operator OP(const RV& a, float b) { return a.v OP b; } \
__device__ __forceinline__ bool operator OP(float a, const RV& b) { return a OP b.v; } \
__device__ __forceinline__ bool operator OP(const RV& a, int b) { return a.v OP (float)b; } \
__device__ __forceinline__ bool operator OP(int a, const RV& b) { return (float)a OP b.v; }
ADR_CMP(<) ADR_CMP(>) ADR_CMP(<=) ADR_CMP(>=) ADR_CMP(==) ADR_CMP(!=)
#undef ADR_CMP

__device__ __forceinline__ RV tempo_exp(const RV& x) {
  const float z = __expf(x.v);
  return rv_un(z, x, z);
}
__device__ __forceinline__ RV tempo_log(const RV& x) {
  const float z = __logf(x.v);
  return rv_un(z, x, __frcp_rn(x.v));
}
__device__ __forceinline__ RV tempo_log10(const RV& x) {
  const float z = __log10f(x.v);
  return rv_un(z, x, 0.43429448190325182765f * __frcp_rn(x.v));
}
__device__ __forceinline__ RV tempo_pow(const RV& x, const RV& y) {
  const float z = ::tempo_pow(x.v, y.v);
  const float px = (y.v == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y.v * (z / x.v) : y.v * ::tempo_pow(x.v, y.v - 1.0f)) : (y.v == 1.0f ? 1.0f : 0.0f));
  const float py = (x.v > 0.0f) ? z * __logf(x.v) : 0.0f;
  return rv_bin(z, x, px, y, py);
}
__device__ __forceinline__ RV tempo_pow(const RV& x, float y) {
  const float z = ::tempo_pow(x.v, y);
  const float px = (y == 0.0f) ? 0.0f : (x.v != 0.0f ? (z != 0.0f ? y * (z / x.v) : y * ::tempo_pow(x.v, y - 1.0f)) : (y == 1.0f ? 1.0f : 0.0f));
  return rv_un(z, x, px);
}
__device__ __forceinline__ RV tempo_pow(float x, const RV& y) {
  const float z = ::tempo_pow(x, y.v);
  const float py = (x > 0.0f) ? z * __logf(x) : 0.0f;
  return rv_un(z, y, py);
}
__device__ __forceinline__ RV sqrt(const RV& x) {
  const float z = ::sqrtf(x.v);
  return rv_un(z, x, (x.v > 0.0f) ? (0.5f * __frcp_rn(z)) : 0.0f);
}
__device__ __forceinline__ RV fabs(const RV& x) {
  RV r; r.v = ::fabsf(x.v); r.i = x.i; r.s = sel_d(::signbit(x.v) ? 1 : 0, -x.s, x.s); return r;
}
__device__ __forceinline__ RV trunc(const RV& x) { return RV(::truncf(x.v)); }
__device__ __forceinline__ RV copysign(const RV& a, const RV& b) {
  RV r; r.v = ::copysignf(a.v, b.v); r.i = a.i; r.s = sel_d((::signbit(a.v) != ::signbit(b.v)) ? 1 : 0, -a.s, a.s); return r;
}
__device__ __forceinline__ RV cos(const RV& x) { return rv_un(::cosf(x.v), x, -::sinf(x.v)); }
__device__ __forceinline__ RV sin(const RV& x) { return rv_un(::sinf(x.v), x, ::cosf(x.v)); }
__device__ __forceinline__ RV tgamma(const RV& x) {
  float xv = x.v, r = 0.0f;
  while (xv < 6.0f && xv > 0.0f) { r -= 1.0f / xv; xv += 1.0f; }
  const float f = 1.0f / (xv * xv);
  const float dg = r + __logf(xv) - 0.5f / xv - f * (1.0f / 12.0f - f * (1.0f / 120.0f - __fdiv_rn(f, 252.0f)));
  const float z = ::tgammaf(x.v);
  return rv_un(z, x, z * dg);
}
__device__ __forceinline__ RV hypot(const RV& x, const RV& y) {
  const float h = ::hypotf(x.v, y.v);
  const float inv = h > 0.0f ? __frcp_rn(h) : 0.0f;
  return rv_bin(h, x, x.v * inv, y, y.v * inv);
}
__device__ __forceinline__ RV atan2(const RV& y, const RV& x) {
  const float den = x.v * x.v + y.v * y.v;
  const float inv = den > 0.0f ? __frcp_rn(den) : 0.0f;
  return rv_bin(::atan2f(y.v, x.v), y, x.v * inv, x, -y.v * inv);
}

} // namespace adr_rt
"""

# One thread walks the cells of a list with a stride (a persistent grid, so the record is held for the resident
# threads only). A cell is recorded, its 28 outputs are seeded with yabar, the record is swept back, and the inputs'
# adjoints are added to xbar for the fields the three per-field lists give that cell. A cell longer than the record
# (ADR_CAP entries) writes nothing and is listed in past[1..]; the twin runs the per-field passes on those cells and
# says so.
_STAGE_A_ADJOINT_KERNEL = r"""
DEFINE_STAGE_A_CELL(tempo_stage_a_adj, adr, adr_rt::RV, _VAL_DF)

#if ADR_PAIR
__device__ __forceinline__ adr_rt::D adr_mul(adr_rt::D a, adr_rt::D b) {
  const float h = __fmul_rn(a.hi, b.hi);
  const float l = __fadd_rn(__fmaf_rn(a.hi, b.hi, -h), __fadd_rn(__fmul_rn(a.hi, b.lo), __fmul_rn(a.lo, b.hi)));
  return adp_rt::normalise_pair(h, l);
}
#endif

extern "C" __global__ void __launch_bounds__(ADR_BLOCK, ADR_MINB) tempo_f32_stage_a_adjoint(
    const float* __restrict__ blob, TempoCtx C, int nz, int ncol,
    const int* __restrict__ cells, int n_cells,
    const float* __restrict__ x_in,
    const float* __restrict__ yabar_buf,
    const unsigned short* __restrict__ flags_buf,
    float* __restrict__ xbar_out,
    float* __restrict__ tape,
    int* __restrict__ past,
    int* __restrict__ nodes_out) {
  using adr_rt::RV;
  using adr_rt::rv_mk;
  const long long ntot = (long long)nz * ncol;
  if (threadIdx.x == 0) adr_rt::adr_q0 = tape + (size_t)blockIdx.x * ADR_BLOCK * ADR_REGION;
  __syncthreads();
  const float* q0 = adr_rt::adr_q0;
  TempoParams P{reinterpret_cast<const TempoBlob*>(blob)};
  const adr_rt::D one(1.0f);
#if ADR_PAIR
  float4 av4[(2 * ADR_NODES + 3) / 4];
  float2* av = reinterpret_cast<float2*>(av4);
#define ADR_GET(m) adr_rt::D(av[(m)].x, av[(m)].y)
#define ADR_ACC(m, c) do { const int m_ = (m); const adr_rt::D s_ = ADR_GET(m_) + (c); av[m_] = make_float2(s_.hi, s_.lo); } while (0)
#define ADR_OUT(m) __fadd_rn(av[(m)].x, av[(m)].y)
#else
  float4 av4[(ADR_NODES + 3) / 4];
  float* av = reinterpret_cast<float*>(av4);
#define ADR_ACC(m, c) (av[(m)] += (c))
#define ADR_OUT(m) av[(m)]
#endif
  for (int t = (int)(blockIdx.x * blockDim.x + threadIdx.x); t < n_cells; t += (int)(gridDim.x * blockDim.x)) {
    const long long idx = cells[t];
    float yb[YA_NVAR];
    bool any_yb = false;
    for (int m = 0; m < YA_NVAR; ++m) {
      const float g = __ldcs(yabar_buf + (long long)m * ntot + idx);
      yb[m] = g;
      if (g != 0.0f) any_yb = true;
    }
    if (!any_yb) continue;
    adr_rt::adr_n[threadIdx.x] = 0;
    RV ya[YA_NVAR];
    unsigned short fl_rv = 0;
    tempo_stage_a_adj(P, C,
        rv_mk(__ldcs(x_in + 0 * ntot + idx), one, 1), rv_mk(__ldcs(x_in + 1 * ntot + idx), one, 2),
        rv_mk(__ldcs(x_in + 4 * ntot + idx), one, 3), rv_mk(__ldcs(x_in + 5 * ntot + idx), one, 4),
        rv_mk(__ldcs(x_in + 6 * ntot + idx), one, 5), rv_mk(__ldcs(x_in + 7 * ntot + idx), one, 6),
        rv_mk(__ldcs(x_in + 8 * ntot + idx), one, 7), rv_mk(__ldcs(x_in + 9 * ntot + idx), one, 8),
        rv_mk(__ldcs(x_in + 10 * ntot + idx), one, 9), rv_mk(__ldcs(x_in + 11 * ntot + idx), one, 10),
        ya, &fl_rv);
    asm volatile("" ::: "memory");
    const int n = adr_rt::adr_n[threadIdx.x];
    if (nodes_out) nodes_out[idx] = n;
    const unsigned short fl = flags_buf[idx];
    // A record longer than the cap, or a cell whose recorded branches differ from the forward's (its primal is the
    // binary32 cell's to round-off, which can cross a threshold): the per-field passes take the cell.
    if (n > ADR_CAP || fl_rv != fl) {
      const int slot = atomicAdd(past, 1);
      if (n > ADR_CAP) atomicAdd(past + 1, 1);
      past[2 + slot] = (int)idx;
      continue;
    }
    // the adjoints, one per node, in this thread's local memory (written back in L1, not through to L2)
    for (int m = 0; m < ((1 + ADR_PAIR) * (ADR_NIN + 1 + n) + 3) / 4; ++m) av4[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int m = 0; m < YA_NVAR; ++m) {
      if (ya[m].i && yb[m] != 0.0f) ADR_ACC(ya[m].i, ya[m].s * yb[m]);
    }
    for (int k = n - 1; k >= 0; --k) {
      const float* e = q0 + ADR_ESZ * ADR_AT(threadIdx.x, k);
#if ADR_PAIR
      const adr_rt::D g = ADR_GET(ADR_NIN + 1 + k);
      if (g.hi == 0.0f) continue;
      const float4 A = *reinterpret_cast<const float4*>(e);
      const float b_lo = e[4];
      const unsigned tg = __float_as_uint(A.x);
      ADR_ACC((int)(tg & 0xFFFFu), adr_mul(g, adr_rt::D(A.y, A.z)));
      ADR_ACC((int)(tg >> 16), adr_mul(g, adr_rt::D(A.w, b_lo)));
#else
      const float g = av[ADR_NIN + 1 + k];
      if (g == 0.0f) continue;
      const float4 A = *reinterpret_cast<const float4*>(e);
      const unsigned tg = __float_as_uint(A.x);
      av[tg & 0xFFFFu] += g * A.y;
      av[tg >> 16] += g * A.z;
#endif
    }
#if ADR_DISCARD
    {
      const size_t e0 = __cvta_generic_to_global(q0 + ADR_ESZ * ADR_AT(threadIdx.x, 0));
      for (int L = 0; L < (ADR_ESZ * 4 * n + 127) / 128; ++L)
        asm volatile("discard.global.L2 [%0], 128;" :: "l"(e0 + 128 * (size_t)L) : "memory");
    }
#endif
    xbar_out[0 * ntot + idx] += ADR_OUT(1);
    xbar_out[1 * ntot + idx] += ADR_OUT(2);
    xbar_out[4 * ntot + idx] += ADR_OUT(3);
    if (fl & (FL_LQR0 | FL_LQRA)) {
      xbar_out[6 * ntot + idx] += ADR_OUT(5);
      xbar_out[11 * ntot + idx] += ADR_OUT(10);
    }
    if (fl & 0x3BDu) {
      xbar_out[5 * ntot + idx] += ADR_OUT(4);
      xbar_out[7 * ntot + idx] += ADR_OUT(6);
      xbar_out[8 * ntot + idx] += ADR_OUT(7);
      xbar_out[9 * ntot + idx] += ADR_OUT(8);
      xbar_out[10 * ntot + idx] += ADR_OUT(9);
    }
  }
}
"""


def stage_a_adjoint_source(source: str) -> str:
    """The one-pass stage-a reverse as its own module, cut from the twin's (patched) source: the prefix with the
    dual-number runtime, the stage-a namespace with the reverse-mode scalar in place of DF32<1>, the stage-a
    definitions, and the kernel. Every anchor is checked; a drifted source stops here."""
    def at(mark: str) -> int:
        if source.count(mark) != 1:
            raise RuntimeError(f"TEMPO source changed: {source.count(mark)} x {mark!r}, expected 1 (stage-a adjoint)")
        return source.index(mark)

    prefix = source[:at("// PACKED 1-WORD uint32 MiniTapeCtx")]
    a, end = at("namespace adp1 {\n"), "} // namespace adp1\n"
    ns = source[a:at(end) + len(end)]
    if ns.count("using namespace adp_rt;") != 1 or "DF32<" in ns.replace("adp_rt::DF32<1>", ""):
        raise RuntimeError("TEMPO source changed: the stage-a tangent namespace is not one DF32<1> namespace")
    ns = (ns.replace("adp_rt::DF32<1>", "adr_rt::RV").replace("namespace adp1 {", "namespace adr {")
            .replace("} // namespace adp1", "} // namespace adr").replace("using namespace adp_rt;", "using namespace adr_rt;"))
    enums = source[at("enum : int {\n  YA_TEMP = 0"):at('extern "C" __global__ void tempo_f32_check_micro(')]
    cell = source[at("#define _TEMPO_Z1_ITEM(name)"):at("DEFINE_STAGE_A_CELL(tempo_stage_a_f32, ")]
    return "\n".join([prefix, _STAGE_A_ADJOINT_RT, ns, enums, cell, _STAGE_A_ADJOINT_KERNEL])


def load_stage_a_adjoint(source: str, options: tuple, target: Optional[str]):
    """The stage-a adjoint module, built by the twin's rule (load_twin_module): CuPy's build when ``target`` is None,
    else NVRTC PTX for ``target`` loaded through the driver, or linked for the card by nvJitLink when the driver is
    older than the NVRTC. Kept beside CuPy's kernel cache, named by the digest of the source, options and NVRTC."""
    if target is None:
        return cp.RawModule(code=source, options=options)
    import hashlib
    from pathlib import Path
    from cupy.cuda import nvrtc
    from woof.nvrtc_cache_key import compile_program
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import _nvjitlink_cubin
    ver = nvrtc.getVersion()
    key = hashlib.sha256(repr((target, tuple(options), tuple(ver))).encode() + source.encode()).hexdigest()[:24]
    cache = Path(os.environ.get("CUPY_CACHE_DIR") or os.path.expanduser("~/.cupy/kernel_cache"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"gpuwm-tempo-stage-a-adjoint-{key}.ptx"
    if not path.is_file():
        ptx = compile_program(source, list(options) + [f"-arch={target}"], name="tempo325_stage_a_adjoint.cu",
                              target="ptx", nvrtc=nvrtc)
        ptx = (ptx.decode() if isinstance(ptx, bytes) else ptx).rstrip(chr(0))
        tmp = path.with_name(path.name + f".{os.getpid()}.part")
        tmp.write_text(ptx)
        tmp.replace(path)
    module = cp.RawModule(path=str(path))
    try:
        module.get_function("tempo_f32_stage_a_adjoint")
    except cp.cuda.driver.CUDADriverError as error:
        if "UNSUPPORTED_PTX_VERSION" not in str(error):
            raise
        cc = cp.cuda.Device().compute_capability
        cubin_path = path.with_name(path.stem + f"-sm{cc}.cubin")
        if not cubin_path.is_file():
            cubin = _nvjitlink_cubin(path.read_text(), cc, ver)
            if cubin is None:
                raise RuntimeError(
                    f"{STAGE_A_REVERSE_ENV}=adjoint: this driver cannot read PTX of NVRTC {ver[0]}.{ver[1]} and no "
                    f"nvJitLink {ver[0]}.{ver[1]} or newer is installed to link it (the woof [gpu-cu13] extra has "
                    f"it); unset {STAGE_A_REVERSE_ENV} for the per-field passes") from error
            tmp = cubin_path.with_name(cubin_path.name + f".{os.getpid()}.part")
            tmp.write_bytes(cubin)
            tmp.replace(cubin_path)
        module = cp.RawModule(path=str(cubin_path))
        module.get_function("tempo_f32_stage_a_adjoint")
    return module


class ZeroTapeTempoTwin(Tempo325AnalyticalF32Twin):
    """Zero-tape SL pure-FP32 TEMPO v3.2.5 twin (0 HBM mini-tape, 0 .f64 PTX, 0 free_all_blocks)."""

    def __init__(self, rt, nz_max: int, *, sedi_chunk: int = 163842, check_pins_flag: bool = True):
        from woof.core.tempo_fast import float_blob
        # Experimental, opt-in (WOOF_RDA_TEMPO_STAGE_A_REVERSE=adjoint): the one-pass stage-a reverse, its own module.
        self.stage_a_reverse = stage_a_reverse_mode()
        self.stage_a_adjoint_past_cells = 0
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
        self.source = _slope_of_leftovers(_slope_of_step_tables(_slope_at_saturation(
            _sedi_min_blocks(_sedi_scratch_in_card_memory(_patch_tempo_source_zero_tape(raw_src))))))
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
        if self.stage_a_reverse == "adjoint":
            self._init_stage_a_adjoint(opts)

    #: Entries of the one-pass stage-a reverse's record per thread: binary operations on two different nodes of a
    #: cell (411 at most on the 129,042-cell analysis). A cell with more, or whose branch flags differ from the
    #: forward's, is left to the per-field passes and counted in stage_a_adjoint_past_cells; cells over the cap are
    #: reported.
    STAGE_A_ADJOINT_CAP = 512
    #: 0: binary32 derivatives; 1: hi/lo pairs (adp_rt::DerivativePair), as the per-field tangent keeps them.
    STAGE_A_ADJOINT_PAIR = 0
    #: Blocks of 128 threads per SM. One: 23 ms for the 5.7 million cells of the 129,042-cell analysis on a 32 GB
    #: RTX 50-series card, against 34 ms with two (the most that fit).
    STAGE_A_ADJOINT_BLOCKS_PER_SM = 1

    def _init_stage_a_adjoint(self, opts) -> None:
        from cupy.cuda import driver as cu_driver
        cap, pair = int(self.STAGE_A_ADJOINT_CAP), int(self.STAGE_A_ADJOINT_PAIR)
        if not 0 < cap <= 65000:
            raise ValueError(f"STAGE_A_ADJOINT_CAP {cap}: node numbers are 16 bits")
        options = tuple(opts) + (f"-DADR_CAP={cap}", "-DADR_MINB=1", f"-DADR_PAIR={pair}", "-DADR_BLOCK=128")
        self.stage_a_adjoint_source = stage_a_adjoint_source(self.source)
        self._stage_a_module = load_stage_a_adjoint(self.stage_a_adjoint_source, options, self.compile_target)
        self._k_a_adj = self._stage_a_module.get_function("tempo_f32_stage_a_adjoint")
        per_sm = int(cu_driver.occupancyMaxActiveBlocksPerMultiprocessor(self._k_a_adj.kernel.ptr, 128, 0))
        sms = int(cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["multiProcessorCount"])
        # a persistent grid: the record is held for the threads the card runs at once, not for every cell
        if per_sm < 1:
            raise RuntimeError(f"{STAGE_A_REVERSE_ENV}=adjoint: the kernel does not fit on this card; unset it")
        self._a_adj_blocks = min(per_sm, int(self.STAGE_A_ADJOINT_BLOCKS_PER_SM)) * sms
        self._a_adj_region = (8 if pair else 4) * cap
        self._a_adj_over_reported = False

    def _stage_a_adjoint(self, rec, c32, nz, n, yabar, xbar) -> None:
        """xbar += J^T yabar of stage a, one reverse-mode pass per cell, on the fields of the three per-field lists."""
        ntot = nz * n
        fl_flat = rec["flags_buf"].ravel()
        # Cells in order of their branch flags, so that a warp's cells take the same path through the cell (23 ms
        # against 32 ms in cell order on the 129,042-cell analysis).
        if bool(cp.all(rec["did_micro"] != 0)):
            cells = cp.argsort(fl_flat[:ntot], kind="stable").astype(cp.int32)
        else:
            cells = cp.flatnonzero(cp.broadcast_to(rec["did_micro"][None, :] != 0, (nz, n)).ravel()).astype(cp.int32)
            cells = cells[cp.argsort(fl_flat[cells], kind="stable")]
        n_cells = int(cells.size)
        if n_cells == 0:
            return
        # The record and the list of cells left over live for this pass only: held between passes they kept 157 MiB
        # of the pool (128 SMs) from the rest of the step, for nothing.
        tape = cp.empty(self._a_adj_blocks * 128 * self._a_adj_region, dtype=cp.float32)
        left = cp.zeros(ntot + 2, dtype=cp.int32)
        self._k_a_adj((self._a_adj_blocks,), (128,), (
            self.blob_f32, c32, np.int32(nz), np.int32(n), cells, np.int32(n_cells), rec["x_in"], yabar,
            rec["flags_buf"], xbar, tape, left, np.uint64(0)))
        del tape
        past, over = (int(v) for v in left[:2].get())
        if not past:
            return
        # The cells the one pass left (longer than the record, or on other branches than the forward's): the
        # per-field passes, on exactly those cells (no cell is dropped).
        cells = cp.sort(left[2:2 + past])
        del left
        fl = fl_flat[cells]
        m_r = (fl & np.uint16((1 << 1) | (1 << 6))) != 0
        for kern, idxs in ((self._k_a_ad_p0d3, cells[~m_r]), (self._k_a_ad_p0d5, cells[m_r]),
                           (self._k_a_ad_p1d5, cells[(fl & np.uint16(0x3BD)) != 0])):
            n_act = int(idxs.size)
            if n_act > 0:
                kern(((n_act + 127) // 128,), (128,), (
                    self.blob_f32, c32, np.int32(nz), np.int32(n),
                    cp.ascontiguousarray(idxs), np.int32(n_act), rec["x_in"], yabar, xbar))
        if over and not self._a_adj_over_reported:
            print(f"[tempo stage-a adjoint] {over} of {ntot} cells need more than {self.STAGE_A_ADJOINT_CAP} record "
                  f"entries; they ran the per-field passes (counted in stage_a_adjoint_past_cells)", flush=True)
            self._a_adj_over_reported = True
        self.stage_a_adjoint_past_cells += past

    #: Columns per launch of the Eulerian sedimentation reverse, one scratch record each (about 1 GiB at 59 levels).
    SEDI_CHUNK = 32768
    #: The fewest columns per launch when the pool, at the limit the card budget sets, has no larger free block.
    SEDI_CHUNK_LEAST = 2048

    def _sedi_scratch(self, columns: int) -> tuple[Any, int]:
        """(scratch, columns per launch) for up to SEDI_CHUNK of the columns. At the pool's limit the launches get
        smaller until their records fit a free block: a column's result does not depend on the others of its launch.

        THE BREAKAGE THIS PREVENTS: beside 3 GiB of free space in pieces the 945 MiB for all columns fitted none, and
        taking new memory for them held the card 1.4 GiB past --max-vram-gib (22 Dec 2026)."""
        m = min(self.SEDI_CHUNK, (int(columns) + 127) // 128 * 128)
        pool = cp.get_default_memory_pool()
        while pool.get_limit() > 0 and m > self.SEDI_CHUNK_LEAST:
            size = self._sedi_record_bytes * m
            try:
                return cp.ndarray((size,), dtype=cp.uint8, memptr=pool.malloc(size)), m
            except cp.cuda.memory.OutOfMemoryError:
                m = max(self.SEDI_CHUNK_LEAST, (m // 2 + 127) // 128 * 128)
        return cp.empty(self._sedi_record_bytes * m, dtype=cp.uint8), m

    def _sedi_launch(self, kern, columns, head, tail, scratch, chunk: int | None = None) -> None:
        """kern over the listed columns, chunk at a time; the launches share the scratch, in order."""
        chunk = int(chunk or self.SEDI_CHUNK)
        for s in range(0, int(columns.size), chunk):
            part = columns[s:s + chunk]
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
        scratch, chunk = self._sedi_scratch(n)
        if n_qc > 0:
            self._sedi_launch(self._k_cloud_ad, active_qc, head, (
                rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch, chunk)
        self._sedi_launch(self._k_ice_ad, cp.argsort(rec["col_sub_i"]).astype(cp.int32), head, (
            rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch, chunk)
        self._sedi_launch(self._k_snow_ad, cp.argsort(rec["col_sub_s"]).astype(cp.int32), head, (
            rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["yb_buf"], rec["flags_buf"],
            ybbar, sfcbar_raw, yabar, xbar), scratch, chunk)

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
            for c0 in range(0, n, chunk):
                m = min(chunk, n - c0)
                self._k_geul_ad(((m + 127) // 128,), (128,), (
                    *head, rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"],
                    ybbar, sfcbar_raw, yabar, xbar, np.int32(c0), np.int32(m), scratch))
            if n_qr > 0:
                self._sedi_launch(self._k_reul_ad, active_qr, head, (
                    rec["x_in"], rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar), scratch, chunk)
        del scratch

        if self.stage_a_reverse == "adjoint":
            self._stage_a_adjoint(rec, c32, nz, n, yabar, xbar)
            return xbar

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


