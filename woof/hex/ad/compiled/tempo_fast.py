# SPDX-License-Identifier: Apache-2.0
"""EXPERIMENTAL, opt-in, off by default: two options for the TEMPO v3.2.5 microphysics that the compiled reverse's
regional moist model runs after each dynamics step (``--compiled-model regional-moist``).

``--compiled-tempo zero-tape`` (a faster reverse of the same forward)
    The TEMPO twin is woof's generated FP32 twin of TEMPO v3.2.5 under the GFS v17 settings
    (``woof.ad.gfs_v17.analytical.tempo325_ad_fast``). Three changes, none of them to the forward's values:

    * the reverse of the semi-Lagrangian sedimentation (rain, rain number, graupel) is written out by hand
      (:data:`ZERO_TAPE_REV_SL_SEDI`) instead of taping the step on a per-thread mini-tape; the generated
      ``rev_sl_sedi_step`` is replaced in the generated source, which is pinned (:data:`PINS`): on any other
      generated text the option is refused by name, because the hand reverse was checked against that text only;
    * one record a step: the record of the forward is the one the reverse reads (the generated route records the
      step again inside its reverse);
    * the wrapper arithmetic (Exner, theta, the clamp) runs in binary32 and the twin's scratch is kept between steps
      instead of being handed back to the memory pool after every step.

    The forward is the generated twin's, word for word (binary64 products and quotients of binary32 operands round
    to the binary32 result). The reverse moves by rounding only (binary32 accumulation): see the docs for the
    measured size.

``--compiled-tempo-smooth Q`` (the derivative of a SMOOTHED forward, not of TEMPO)
    Before TEMPO each of qc, qr, qi, qs and qg is split into a part TEMPO sees, ``q_eff = q r^3 / (1 + r^3)`` with
    ``r = q / Q`` (``Q`` = 5e-6 kg/kg by default; qi uses ``max(Q, 1e-5)``), and a part that passes TEMPO untouched,
    ``q - q_eff``, added back after it (mass is kept). The ice number ni is split in the same shares as qi, so the
    crystals TEMPO sees keep their mean mass, and the rain number TEMPO sees is at least ``qr /``
    :data:`RAIN_FLOOR_DROP_MASS` (``sqrt(nr^2 + (qr / m)^2)``). After TEMPO the hard clamp of the theta change at
    ``+/- mp_tend_lim * dt`` becomes ``lim * tanh(d / lim)``. This removes TEMPO's derivative cliffs at trace
    amounts and the clamp's kink, and it CHANGES THE FORWARD of the inner model: the gradient is the gradient of
    this smoothed model, not of TEMPO. It is for an inner loop that wants a smooth model; it is not TEMPO's adjoint.

Notice: the zero-tape reverse is derived from ``semilagrangian_sedimentation`` of NCAR TEMPO v3.2.5 (Juang and Hong
2010), as woof composes it from TEMPO 9adf9ef. TEMPO is Apache-2.0 (NOTICE section 9, THIRD-PARTY-NOTICES.txt).
Nothing in the forecast imports this module.
"""
from __future__ import annotations

import argparse
import hashlib
import math
from dataclasses import dataclass
from typing import Any

#: --compiled-tempo: generated (the default, the generated twin's reverse as before) or zero-tape
TEMPO_CHOICES = ("generated", "zero-tape")
TEMPO_DEFAULT = "generated"
#: --compiled-tempo-smooth with no value
SMOOTH_DEFAULT_Q = 5.0e-6
#: qi's scale is never below this (ice is gated from 1e-5 kg/kg)
SMOOTH_QI_FLOOR = 1.0e-5
#: the species the smooth gate splits (vapour qv passes straight to TEMPO; ni is split in qi's shares, and nr is floored
#: under qr: see SmoothedTempoPhase2)
SMOOTH_SPECIES = ("qc", "qr", "qi", "qs", "qg")
#: Mean drop mass (kg) of the smoothed TEMPO's rain number floor: ten times that of the largest rain spectrum TEMPO
#: keeps (median volume diameter 2.5 mm), so the floor lies below every number the scheme itself would leave. The same
#: floor as WOOF-RDA 1.2.5's smoothed TEMPO.
RAIN_FLOOR_DROP_MASS = 10.0 * 3.141592653589793 * 1000.0 / (3.672 / 2.5e-3) ** 3
#: the one compiled model that runs TEMPO (the regional moist model)
MOIST_MODEL = "regional-moist"

#: THE BREAKAGE THESE PINS PREVENT: the hand reverse mirrors the forward semi-Lagrangian sedimentation the generator
#: composes and replaces the generated reverse it was checked against. A generator or TEMPO change would leave the
#: hand reverse differentiating another forward with no error. So the forward it mirrors, the reverse it replaces
#: and the number of tape statements it removes are pinned (gpuwm 3.0.13, TEMPO 9adf9ef);
#: anything else is refused by name before a card is taken for the reverse.
PINS = {
    "forward_sl_sha256": "b72136a47b6ec6c485f60f41e710afef77a49bf25a9d423fd46da8eb52d5a64e",
    "replaced_rev_sha256": "9d067dc5a95f9ac2248cc637fa1ee44bb517c304013660912bc3820e6549c4ee",
    "tape_binds": 2,
    "tape_overflow_checks": 6,
}
_REV_ANCHOR = "__device__ __forceinline__ void rev_sl_sedi_step("
_FWD_NAMESPACE = "namespace ads_f {"
_FWD_ANCHOR = "__device__ __noinline__ void semilagrangian_sedimentation("
_BIND = "g_mt[threadIdx.x].bind("
_OVF = "if (g_mt[threadIdx.x].ovf) {"


class TempoOptionRefusal(Exception):
    """A --compiled-tempo option that cannot run here, refused by name."""


# ---------------------------------------------------------------------------------------------------------------
# the zero-tape reverse of the semi-Lagrangian sedimentation (one sub-step), binary32
# ---------------------------------------------------------------------------------------------------------------
#: Same signature as the generated rev_sl_sedi_step. The forward step itself runs first (the binary32
#: semilagrangian_sedimentation, into its own work arrays), so every departure point, profile value, remapped amount
#: and branch the reverse reads is the forward's word for word; then the step is reversed statement by statement.
#: Arrays are 1-based as in TEMPO; vt[nz+1] is 0 as the callers set it. (A first version recomputed the forward with
#: the same expressions; in one column of the 3 km start its rain reverse parted from the generated one by 2.5 %,
#: a branch the recomputation took differently.)
ZERO_TAPE_REV_SL_SEDI = r"""
__device__ __forceinline__ void rev_sl_sedi_step(
    const TempoParams& P, const TempoCtx& C, int nz, ads_ad::TempoWork& W,
    const float* xr_in, const float* vt_in, const float* dz_in, const float* rho_in,
    float limit, int steps, bool has_precip,
    float* xr_bar, const float* dq_bar, float precip_bar,
    float* vt_bar, float* dz_bar, float* rho_bar) {
  const float con1 = 0.05f;
  const float fa1 = 9.0f / 16.0f;
  const float fa2 = 1.0f / 16.0f;
  unsigned char clamped[TEMPO_NZP + 2];
  unsigned char sloped[TEMPO_NZP + 2];
  unsigned char kept[TEMPO_NZP + 2];

  // ---- the forward itself: its departure points, profile and remapped amounts, word for word ----
  ads_f::TempoWork Wf;
  float xr_f[TEMPO_NZP + 2], xten_f[TEMPO_NZP + 2], vt_f[TEMPO_NZP + 2], wi_s[TEMPO_NZP + 2];
  for (int k = 1; k <= nz; ++k) { xr_f[k] = xr_in[k]; xten_f[k] = 0.0f; vt_f[k] = vt_in[k]; }
  vt_f[nz + 1] = 0.0f;
  float p_f = 0.0f;
  ads_f::semilagrangian_sedimentation(P, C, nz, Wf, dz_in, rho_in, xr_f, xten_f, vt_f, steps, limit,
                                      has_precip ? &p_f : nullptr);
  const float* zi = Wf.sl_zi;
  const float* wi = Wf.sl_wi;
  const float* za = Wf.sl_za;
  const float* dza = Wf.sl_dza;
  const float* qa = Wf.sl_qa;
  const float* qmi = Wf.sl_qmi;
  const float* qpi = Wf.sl_qpi;
  // which levels the departure-CFL limiter moved: the smoothed speed before it, against the forward's final one
  for (int k = 1; k <= nz + 2; ++k) { wi_s[k] = 0.0f; clamped[k] = 0; sloped[k] = 0; kept[k] = 0; }
  wi_s[1] = vt_in[1];
  wi_s[2] = 0.5f * (vt_in[2] + vt_in[1]);
  for (int k = 3; k <= nz - 1; ++k) wi_s[k] = fa1 * (vt_in[k] + vt_in[k - 1]) - fa2 * (vt_in[k + 1] + vt_in[k - 2]);
  wi_s[nz] = 0.5f * (vt_in[nz] + vt_in[nz - 1]);
  for (int k = 2; k <= nz; ++k)
    if (vt_in[k] == 0.0f) wi_s[k] = vt_in[k - 1];
  for (int k = 1; k <= nz; ++k) clamped[k] = (wi[k] != wi_s[k]);
  // which levels kept a sloped profile (a sloped level's edges differ from its mean: dip and dim share a sign)
  for (int k = 2; k <= nz; ++k) sloped[k] = (qpi[k] != qa[k] || qmi[k] != qa[k]);
  // which levels kept their remapped amount above the floor (xr = max(raw, limit))
  for (int k = 1; k <= nz; ++k) kept[k] = (xr_f[k] > limit);

  float zi_b[TEMPO_NZP + 2], za_b[TEMPO_NZP + 2], dza_b[TEMPO_NZP + 2], wi_b[TEMPO_NZP + 2];
  float qa_b[TEMPO_NZP + 2], qmi_b[TEMPO_NZP + 2], qpi_b[TEMPO_NZP + 2], xr_b[TEMPO_NZP + 2];
  for (int k = 1; k <= nz + 2; ++k) {
    zi_b[k] = 0.0f; za_b[k] = 0.0f; dza_b[k] = 0.0f; wi_b[k] = 0.0f;
    qa_b[k] = 0.0f; qmi_b[k] = 0.0f; qpi_b[k] = 0.0f; xr_b[k] = 0.0f;
  }

  // ---- reverse of the surface amount (the forward's last loop; it reads no remapped value) ----
  if (has_precip && precip_bar != 0.0f) {
    for (int k = 1; k <= nz; ++k) {
      if (za[k] < 0.0f && za[k + 1] <= 0.0f) {
        qa_b[k] += precip_bar * dza[k];
        dza_b[k] += precip_bar * qa[k];
      } else if (za[k] < 0.0f && za[k + 1] > 0.0f) {
        const float th = (0.0f - za[k]) / dza[k];
        const float th2 = th * th;
        const float qqd = 0.5f * (qpi[k] - qmi[k]);
        const float qqh = qqd * th2 + qmi[k] * th;
        const float g_qqh = precip_bar * dza[k];
        dza_b[k] += precip_bar * qqh;
        const float g_qqd = g_qqh * th2;
        qpi_b[k] += 0.5f * g_qqd;
        qmi_b[k] += g_qqh * th - 0.5f * g_qqd;
        const float g_th = g_qqh * (2.0f * qqd * th + qmi[k]);
        za_b[k] += -g_th / dza[k];
        dza_b[k] += -g_th * th / dza[k];
        break;
      }
    }
  }

  // ---- the remap, level by level: its index search forward, each level's value reversed at once ----
  int kb = 1, kt = 1, k_break = nz + 1;
  for (int k = 1; k <= nz; ++k) {
    kb = ads_f::imax(kb - 1, 1);
    kt = ads_f::imax(kt - 1, 1);
    if (zi[k] >= za[nz + 1]) { k_break = k; break; }
    for (int kk = kb; kk <= nz; ++kk) { if (zi[k] <= za[kk + 1]) { kb = kk; break; } }
    for (int kk = kt; kk <= nz + 2; ++kk) { if (zi[k + 1] <= za[kk]) { kt = kk; break; } }
    kt = kt - 1;
    float xr_raw = xr_in[k];
    float tl = 0.0f, th = 0.0f, tl2 = 0.0f, th2 = 0.0f, qqd_b = 0.0f, qqd_t = 0.0f, dql = 0.0f, dqh = 0.0f;
    float zsum = 0.0f, qsum = 0.0f;
    if (kt == kb) {
      tl = (zi[k] - za[kb]) / dza[kb];
      th = (zi[k + 1] - za[kb]) / dza[kb];
      tl2 = tl * tl;
      th2 = th * th;
      qqd_b = 0.5f * (qpi[kb] - qmi[kb]);
      const float qqh = qqd_b * th2 + qmi[kb] * th;
      const float qql = qqd_b * tl2 + qmi[kb] * tl;
      xr_raw = (qqh - qql) / (th - tl);
    } else if (kt > kb) {
      tl = (zi[k] - za[kb]) / dza[kb];
      tl2 = tl * tl;
      qqd_b = 0.5f * (qpi[kb] - qmi[kb]);
      const float qql = qqd_b * tl2 + qmi[kb] * tl;
      dql = qa[kb] - qql;
      zsum = (1.0f - tl) * dza[kb];
      qsum = dql * dza[kb];
      if (kt - kb > 1) {
        for (int m = kb + 1; m <= kt - 1; ++m) {
          zsum = zsum + dza[m];
          qsum = qsum + qa[m] * dza[m];
        }
      }
      th = (zi[k + 1] - za[kt]) / dza[kt];
      th2 = th * th;
      qqd_t = 0.5f * (qpi[kt] - qmi[kt]);
      dqh = qqd_t * th2 + qmi[kt] * th;
      zsum = zsum + th * dza[kt];
      qsum = qsum + dqh * dza[kt];
      xr_raw = qsum / zsum;
    }
    const float orho = 1.0f / rho_in[k];
    const bool raw_kept = kept[k];                   // xr = max(xr_raw, limit), as the forward decided it
    const float xr_out = xr_f[k];
    if (raw_kept) xr_raw = xr_out;                   // the forward's own remapped amount
    // xten += (xr_out - xr_in) * orho * inverse_dt
    const float g_xten = dq_bar[k] * C.global_inverse_dt;
    const float g_out = xr_bar[k] + g_xten * orho;
    xr_b[k] += -g_xten * orho;
    rho_bar[k] += -g_xten * (xr_out - xr_in[k]) * (orho * orho);
    const float g = raw_kept ? g_out : 0.0f;
    if (g == 0.0f) continue;
    if (kt == kb) {
      const float inv_w = 1.0f / (th - tl);
      const float g_qqh = g * inv_w;
      const float g_qql = -g_qqh;
      const float g_th = g_qqh * (2.0f * qqd_b * th + qmi[kb]) - g * xr_raw * inv_w;
      const float g_tl = g_qql * (2.0f * qqd_b * tl + qmi[kb]) + g * xr_raw * inv_w;
      const float g_qqd = g_qqh * th2 + g_qql * tl2;
      qpi_b[kb] += 0.5f * g_qqd;
      qmi_b[kb] += g_qqh * th + g_qql * tl - 0.5f * g_qqd;
      const float inv_d = 1.0f / dza[kb];
      zi_b[k] += g_tl * inv_d;
      zi_b[k + 1] += g_th * inv_d;
      za_b[kb] += -(g_tl + g_th) * inv_d;
      dza_b[kb] += -(g_tl * tl + g_th * th) * inv_d;
    } else if (kt > kb) {
      const float g_qsum = g / zsum;
      const float g_zsum = -g * xr_raw / zsum;
      const float db = dza[kb];
      dza_b[kb] += g_zsum * (1.0f - tl) + g_qsum * dql;
      const float g_tl = -g_zsum * db - g_qsum * db * (2.0f * qqd_b * tl + qmi[kb]);
      qa_b[kb] += g_qsum * db;
      const float g_qql = -g_qsum * db;
      qpi_b[kb] += 0.5f * g_qql * tl2;
      qmi_b[kb] += g_qql * (tl - 0.5f * tl2);
      zi_b[k] += g_tl / db;
      za_b[kb] += -g_tl / db;
      dza_b[kb] += -g_tl * tl / db;
      for (int m = kb + 1; m <= kt - 1; ++m) {
        dza_b[m] += g_zsum + g_qsum * qa[m];
        qa_b[m] += g_qsum * dza[m];
      }
      const float dt_ = dza[kt];
      dza_b[kt] += g_zsum * th + g_qsum * dqh;
      const float g_th = g_zsum * dt_ + g_qsum * dt_ * (2.0f * qqd_t * th + qmi[kt]);
      const float g_dqh = g_qsum * dt_;
      qpi_b[kt] += 0.5f * g_dqh * th2;
      qmi_b[kt] += g_dqh * (th - 0.5f * th2);
      zi_b[k + 1] += g_th / dt_;
      za_b[kt] += -g_th / dt_;
      dza_b[kt] += -g_th * th / dt_;
    } else {
      xr_b[k] += g;                                  // kt < kb: the level keeps its own amount
    }
  }
  for (int k = k_break; k <= nz; ++k) xr_b[k] += xr_bar[k];   // above the departure top: untouched, no tendency

  // ---- reverse of the piecewise-linear profile (qpi, qmi from qa, dza) ----
  qa_b[1] += qpi_b[1] + qmi_b[1];
  for (int k = 2; k <= nz; ++k) {
    if (!sloped[k]) {
      qa_b[k] += qpi_b[k] + qmi_b[k];
      continue;
    }
    const float sp = dza[k + 1] + dza[k];
    const float sm = dza[k - 1] + dza[k];
    const float dip = (qa[k + 1] - qa[k]) / sp;
    const float dim = (qa[k] - qa[k - 1]) / sm;
    qa_b[k] += 2.0f * qmi_b[k];
    const float gp = qpi_b[k] - qmi_b[k];               // qmi = 2 qa - qpi
    qa_b[k] += gp;
    dza_b[k] += gp * 0.5f * (dip + dim);
    const float g_d = gp * 0.5f * dza[k];
    qa_b[k + 1] += g_d / sp;
    qa_b[k] -= g_d / sp;
    dza_b[k + 1] += -g_d * dip / sp;
    dza_b[k] += -g_d * dip / sp;
    qa_b[k] += g_d / sm;
    qa_b[k - 1] -= g_d / sm;
    dza_b[k - 1] += -g_d * dim / sm;
    dza_b[k] += -g_d * dim / sm;
  }
  // qa = xr dz / dza
  for (int k = 1; k <= nz; ++k) {
    xr_b[k] += qa_b[k] * dz_in[k] / dza[k];
    dz_bar[k] += qa_b[k] * xr_in[k] / dza[k];
    dza_b[k] += -qa_b[k] * qa[k] / dza[k];
  }
  // dza = za[k+1] - za[k]
  for (int k = 1; k <= nz + 1; ++k) {
    za_b[k + 1] += dza_b[k];
    za_b[k] -= dza_b[k];
  }
  // za[nz+2] = zi[nz+1]; za = zi - wi dt / steps
  zi_b[nz + 1] += za_b[nz + 2];
  for (int k = 1; k <= nz + 1; ++k) {
    zi_b[k] += za_b[k];
    wi_b[k] += -za_b[k] * C.global_dt * (1.0f / (float)steps);
  }
  // the departure-CFL limiter (forward from nz down to 1, so its reverse runs up)
  for (int k = 1; k <= nz; ++k) {
    if (clamped[k]) {
      wi_b[k + 1] += wi_b[k];
      dz_bar[k] += -wi_b[k] * con1 * C.global_inverse_dt * (float)steps;
      wi_b[k] = 0.0f;
    }
  }
  // wi from vt (wi[nz+1] = vt[nz+1] = 0 carries no derivative)
  for (int k = 2; k <= nz; ++k) {
    if (vt_in[k] == 0.0f) {
      vt_bar[k - 1] += wi_b[k];
      wi_b[k] = 0.0f;
    }
  }
  vt_bar[1] += wi_b[1];
  vt_bar[2] += 0.5f * wi_b[2];
  vt_bar[1] += 0.5f * wi_b[2];
  for (int k = 3; k <= nz - 1; ++k) {
    vt_bar[k] += fa1 * wi_b[k];
    vt_bar[k - 1] += fa1 * wi_b[k];
    vt_bar[k + 1] -= fa2 * wi_b[k];
    vt_bar[k - 2] -= fa2 * wi_b[k];
  }
  vt_bar[nz] += 0.5f * wi_b[nz];
  vt_bar[nz - 1] += 0.5f * wi_b[nz];
  // zi[k+1] = zi[k] + dz[k]
  float acc = 0.0f;
  for (int k = nz; k >= 1; --k) {
    acc += zi_b[k + 1];
    dz_bar[k] += acc;
  }
  for (int k = 1; k <= nz; ++k) xr_bar[k] = xr_b[k];
}
"""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _function_at(src: str, start: int) -> tuple[int, int]:
    """(start, end) of the function whose header begins at ``start``: through its matching closing brace."""
    depth, opened = 0, False
    for pos in range(start, len(src)):
        ch = src[pos]
        if ch == "{":
            depth += 1
            opened = True
        elif ch == "}":
            depth -= 1
            if opened and depth == 0:
                return start, pos + 1
    raise TempoOptionRefusal("--compiled-tempo zero-tape: the generated TEMPO source ends inside a function")


def generated_texts(src: str) -> dict:
    """The pinned parts of a generated source: the forward semi-Lagrangian sedimentation of the binary32 namespace,
    the generated reverse it replaces, and the counts of tape statements."""
    ns = src.find(_FWD_NAMESPACE)
    fwd = src.find(_FWD_ANCHOR, ns) if ns >= 0 else -1
    rev = src.find(_REV_ANCHOR)
    if ns < 0 or fwd < 0 or rev < 0 or src.count(_REV_ANCHOR) != 1:
        raise TempoOptionRefusal(
            "--compiled-tempo zero-tape: the generated TEMPO adjoint source has no single rev_sl_sedi_step and "
            "binary32 semilagrangian_sedimentation to pin; this engine's generator is not the one the zero-tape "
            "reverse was checked against. Nothing ran")
    f0, f1 = _function_at(src, fwd)
    r0, r1 = _function_at(src, rev)
    return {"forward_sl_sha256": _sha(src[f0:f1]), "replaced_rev_sha256": _sha(src[r0:r1]),
            "tape_binds": src.count(_BIND), "tape_overflow_checks": src.count(_OVF), "_rev_span": (r0, r1)}


def splice_zero_tape(src: str, pins: dict | None = None) -> str:
    """The generated source with rev_sl_sedi_step replaced by :data:`ZERO_TAPE_REV_SL_SEDI` and the mini-tape's bind
    and overflow statements removed. Refused by name unless every pinned part is the checked one."""
    pins = PINS if pins is None else pins
    found = generated_texts(src)
    wrong = [k for k in ("forward_sl_sha256", "replaced_rev_sha256", "tape_binds", "tape_overflow_checks")
             if found[k] != pins[k]]
    if wrong:
        said = "; ".join(f"{k} {found[k]} (checked: {pins[k]})" for k in wrong)
        raise TempoOptionRefusal(
            "--compiled-tempo zero-tape is refused: the engine's generated TEMPO adjoint is not the text its hand "
            f"reverse of the semi-Lagrangian sedimentation was checked against ({said}). Run the default "
            "--compiled-tempo generated, or an engine whose generator gives the pinned text. Nothing ran")
    r0, r1 = found["_rev_span"]
    out = src[:r0] + ZERO_TAPE_REV_SL_SEDI.strip() + src[r1:]
    lines = []
    for line in out.split("\n"):
        i = line.find(_BIND)
        if i >= 0:   # the statement binding the mini-tape's buffers: the zero-tape reverse has none
            line = line[:i] + "/* zero-tape: no mini-tape */" + line[line.find(";", i) + 1:]
        i = line.find(_OVF)
        if i >= 0:   # its overflow check, one block on one line: nothing can overflow
            line = line[:i] + "/* zero-tape: no mini-tape overflow */" + line[line.find("}", i) + 1:]
        lines.append(line)
    out = "\n".join(lines)
    if _BIND in out or _OVF in out or "MiniTapeCtx& M = g_mt" in out:
        raise TempoOptionRefusal("--compiled-tempo zero-tape: a mini-tape statement is left after the splice. "
                                 "Nothing ran")
    return out


# ---------------------------------------------------------------------------------------------------------------
# options
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CompiledTempoOptions:
    """What the door asked of the regional moist model's TEMPO. The default changes nothing."""
    reverse: str = TEMPO_DEFAULT
    smooth_q: float | None = None

    @property
    def changes_nothing(self) -> bool:
        return self.reverse == TEMPO_DEFAULT and self.smooth_q is None

    def receipt(self) -> dict:
        return {"compiled_tempo": self.reverse, "compiled_tempo_smooth_q": self.smooth_q,
                "compiled_tempo_smooth_clamp": self.smooth_q is not None,
                "compiled_tempo_experimental": not self.changes_nothing,
                "compiled_tempo_gradient_of": ("a smoothed TEMPO (trace-amount gate and tanh clamp), not TEMPO"
                                               if self.smooth_q is not None else "TEMPO v3.2.5 (GFS v17 settings)")}


def add_args(group) -> None:
    group.add_argument("--compiled-tempo", choices=TEMPO_CHOICES, default=None,
                       help="EXPERIMENTAL, with --compiled-model regional-moist: the reverse of the model's TEMPO "
                            "v3.2.5 twin. generated (the default): the generated twin's reverse, as before. "
                            "zero-tape: the same forward, bit for bit; a hand-written reverse of the "
                            "semi-Lagrangian sedimentation instead of its mini-tape (pinned to the generated text it "
                            "was checked against; refused on any other), one record a step and binary32 wrapper "
                            "arithmetic: faster, its gradient moves by rounding")
    group.add_argument("--compiled-tempo-smooth", type=float, nargs="?", const=SMOOTH_DEFAULT_Q, default=None,
                       metavar="Q",
                       help="EXPERIMENTAL, with --compiled-model regional-moist: run a SMOOTHED TEMPO and take its "
                            "derivative (not TEMPO's): qc, qr, qi, qs, qg enter TEMPO as q r^3/(1+r^3), r = q/Q, the "
                            "rest passes it untouched (mass kept; Q default 5e-6 kg/kg, qi at least 1e-5), and the "
                            "theta-change clamp becomes lim*tanh(d/lim). It changes the inner model's forward")


def options_of(args: argparse.Namespace) -> CompiledTempoOptions:
    return CompiledTempoOptions(reverse=getattr(args, "compiled_tempo", None) or TEMPO_DEFAULT,
                                smooth_q=getattr(args, "compiled_tempo_smooth", None))


def asked(args: argparse.Namespace) -> bool:
    """True when either word is set (even to its default value: a word given is a word read)."""
    return getattr(args, "compiled_tempo", None) is not None or getattr(args, "compiled_tempo_smooth", None) is not None


def refuse(args: argparse.Namespace, door: str) -> None:
    """The two words run only on the compiled reverse's regional moist model; a smooth scale must be a positive
    number. Nothing is built or taken when this raises."""
    if not asked(args):
        return
    if (getattr(args, "reverse", None) or "window") != "compiled":
        raise TempoOptionRefusal(f"{door}: --compiled-tempo and --compiled-tempo-smooth run only with --reverse "
                                 "compiled --compiled-model regional-moist (the window route replays a recorded "
                                 "forecast with its own TEMPO derivative images). Nothing ran")
    if getattr(args, "compiled_model", None) != MOIST_MODEL:
        raise TempoOptionRefusal(f"{door} --reverse compiled: --compiled-tempo and --compiled-tempo-smooth change "
                                 "the TEMPO of the regional moist compiled model (--compiled-model regional-moist); "
                                 "the dry dynamical core step (--dycore-only) runs no TEMPO. Nothing ran")
    q = getattr(args, "compiled_tempo_smooth", None)
    if q is not None and not (math.isfinite(q) and q > 0.0):
        # THE BREAKAGE: r = q / Q divides by Q; Q <= 0 or not finite gives NaN or a sign-flipped gate
        raise TempoOptionRefusal(f"{door}: --compiled-tempo-smooth {q}: the gate scale Q is a positive amount in "
                                 "kg/kg (default 5e-6). Nothing ran")


# ---------------------------------------------------------------------------------------------------------------
# the zero-tape twin and phase two (card only)
# ---------------------------------------------------------------------------------------------------------------
def _module(source: str, nz_max: int):
    """The twin's module, NVRTC through CuPy (CuPy's own disk cache makes a second build cheap). It belongs to the
    twin that loads it: nothing of it outlives the phase two."""
    import cupy as cp
    opts = ("-std=c++17", f"-DTEMPO_NZ_MAX={int(nz_max)}", "-DTEMPO_GEN=325", "-DSEDI_BLOCK=64")
    # The engine's rule for this source (gpuwm 3.0.14, tempo325_ad_fast.twin_compile_target): NVRTC 12 and NVRTC 13
    # build the twin's reverse wrong for a compute capability 12.x card, so there it is built as compute_89 PTX (the
    # driver builds it for the card, or nvJitLink when the driver is older than the NVRTC).  NVRTC 13.2 and 13.5
    # (8 Dec 2026, RTX 5070 Ti and RTX 5090): one column of the 3 km start off by 0.2 to 0.7 %, the z_interface dot
    # test 1.13e-4 against its 1e-4 bar; every field 6.3e-6 or less with the PTX build.
    # THE BREAKAGE (8 Dec 2026, RTX 5090, cupy-cuda12x NVRTC 12.9.86): tests/test_ad_compiled_tempo_fast_gpu.py failed
    # 9 of 24, the reverse up to 4.0e-3 from its own tangent; 24 of 24 with the PTX build.  An engine before 3.0.14
    # has no rule, and the module is built as before.
    try:
        from woof.ad.gfs_v17.analytical.tempo325_ad_fast import load_twin_module, twin_compile_target
    except ImportError:
        return cp.RawModule(code=source, options=opts, backend="nvrtc")
    target = twin_compile_target(cp.cuda.nvrtc.getVersion(), cp.cuda.Device().compute_capability)
    if target is None:
        return cp.RawModule(code=source, options=opts, backend="nvrtc")
    return load_twin_module(source, opts, target)


def _zero_tape_twin_class():
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import Tempo325AnalyticalF32Twin

    class ZeroTapeTempoTwin(Tempo325AnalyticalF32Twin):
        """The generated binary32 TEMPO twin with the zero-tape sedimentation reverse, f32 in and out."""

        def __init__(self, rt, nz_max: int, *, sedi_chunk: int = 163842, check_pins_flag: bool = True):
            import cupy as cp
            from woof.ad.gfs_v17.analytical.tempo325_ad_fast import generate_fast_f32_source
            from woof.core.tempo_fast import float_blob
            self.rt = rt
            self.nz_max = int(nz_max)
            self.regularized = False
            self.held_precip = False
            self.sedi_chunk = int(sedi_chunk)
            self.slab_ops = 1
            self.blob_f32 = rt.blob if rt.blob.dtype == cp.float32 else cp.asarray(float_blob(cp.asnumpy(rt.blob),
                                                                                             rt.layout))
            raw, self.manifest = generate_fast_f32_source(check=check_pins_flag)
            self.source = splice_zero_tape(raw)
            self.module = _module(self.source, self.nz_max)
            g = self.module.get_function
            self._k_check, self._k_a_fwd, self._k_a_tl = (g("tempo_f32_check_micro"), g("tempo_f32_stage_a_fwd"),
                                                          g("tempo_f32_stage_a_tl"))
            self._k_a_ad_p0d3 = g("tempo_f32_stage_a_ad_p0_df3")
            self._k_a_ad_p0d5 = g("tempo_f32_stage_a_ad_p0_df5")
            self._k_a_ad_p1d5 = g("tempo_f32_stage_a_ad_p1_df5")
            self._k_b_fwd, self._k_b_tl = g("tempo_f32_stage_b_fwd"), g("tempo_f32_stage_b_tl")
            self._k_c_fwd, self._k_c_tl, self._k_c_ad = (g("tempo_f32_stage_c_fwd"), g("tempo_f32_stage_c_tl"),
                                                         g("tempo_f32_stage_c_ad"))
            self._k_sfc_fwd, self._k_sfc_tl, self._k_sfc_ad = (g("tempo_f32_sfc_fwd"), g("tempo_f32_sfc_tl"),
                                                               g("tempo_f32_sfc_ad"))
            self._k_cpass_ad = g("tempo_f32_sedi_cloud_pass_ad")
            self._k_cloud_ad = g("tempo_f32_sedi_cloud_ad")
            self._k_ice_ad = g("tempo_f32_sedi_ice_ad")
            self._k_snow_ad = g("tempo_f32_sedi_snow_ad")
            self._k_gsl_ad = g("tempo_f32_sedi_graupel_sl_ad")
            self._k_geul_ad = g("tempo_f32_sedi_graupel_eul_ad")
            self._k_rdry_ad = g("tempo_f32_sedi_rain_dry_ad")
            self._k_rsl_ad = g("tempo_f32_sedi_rain_sl_ad")
            self._k_reul_ad = g("tempo_f32_sedi_rain_eul_ad")
            self._mt_tag = self._mt_p = self._mt_av = self._sl_ck = None
            self._mt_cap = (0, 0, 0, 0)
            self._dummy_u32 = cp.zeros(1, dtype=cp.uint32)
            self._dummy_f32 = cp.zeros(1, dtype=cp.float32)

        # the sedimentation scratch: only the sub-step checkpoints; the mini-tape is gone
        def _ensure_sl_scratch(self, nchunk: int, slab_ops: int, nz: int, sub_depth: int = 10):
            import cupy as cp
            nw, n1, depth = (int(nchunk) + 31) // 32, int(nz) + 1, int(sub_depth)
            cap = self._mt_cap
            if cap[0] < nw or cap[2] < n1 or cap[3] != depth:
                nw = max(nw, cap[0]) if cap[3] == depth else nw
                n1 = max(n1, cap[2])
                self._sl_ck = None
                self._sl_ck = cp.empty(nw * 10 * depth * n1 * 32, dtype=cp.float32)
                self._mt_cap = (nw, 1, n1, depth)
            return self._dummy_u32, self._dummy_f32, self._dummy_f32, self._sl_ck, 1, 1, 1

        def release(self) -> None:
            """Kept between steps (THE COST IT REMOVES: a pool free and a fresh allocation every step)."""
            return None

        def close(self) -> None:
            self._sl_ck = None
            self._mt_cap = (0, 0, 0, 0)

        def record_f32(self, x_in, ctx):
            """The forward of one TEMPO call on packed binary32 inputs (12, nz, n); everything the reverse reads."""
            import numpy as np
            import cupy as cp
            from woof.ad.gfs_v17.analytical.tempo325_ad_fast import _ctx_to_f32
            nz, n = int(x_in.shape[1]), int(x_in.shape[2])
            c32 = _ctx_to_f32(ctx)
            ntot = nz * n
            u8 = lambda: cp.empty(n, dtype=cp.uint8)   # noqa: E731
            did, any_qr, any_qc, sub_r, sub_g, sub_s, sub_i = (u8() for _ in range(7))
            ya = cp.empty((28, nz, n), dtype=cp.float32)
            flags = cp.empty((nz, n), dtype=cp.uint16)
            yb = cp.empty((10, nz, n), dtype=cp.float32)
            sfc_raw = cp.empty((5, n), dtype=cp.float32)
            y3 = cp.empty((9, nz, n), dtype=cp.float32)
            sfc = cp.empty((6, n), dtype=cp.float32)
            gc_, gl = ((n + 127) // 128,), ((ntot + 255) // 256,)
            i32 = np.int32
            self._k_check(gc_, (128,), (self.blob_f32, i32(nz), i32(n), x_in, did))
            self._k_a_fwd(gl, (256,), (self.blob_f32, c32, i32(nz), i32(n), x_in, did, ya, flags))
            self._k_b_fwd(gc_, (128,), (self.blob_f32, c32, i32(nz), i32(n), x_in, did, ya, flags, yb, sfc_raw,
                                        any_qr, any_qc, sub_r, sub_g, sub_s, sub_i))
            self._k_c_fwd(gl, (256,), (self.blob_f32, c32, i32(nz), i32(n), x_in, did, ya, yb, y3))
            self._k_sfc_fwd(gc_, (128,), (self.blob_f32, c32, i32(nz), i32(n), did, ya, sfc_raw, sfc))
            return {"y_3d": y3, "sfc_out": sfc, "n": n, "nz": nz, "c32": c32, "x_in": x_in, "did_micro": did,
                    "col_any_qr": any_qr, "col_any_qc": any_qc, "col_sub_r": sub_r, "col_sub_g": sub_g,
                    "col_sub_s": sub_s, "col_sub_i": sub_i, "ya_buf": ya, "flags_buf": flags, "yb_buf": yb,
                    "sfc_raw": sfc_raw, "nout": 9 * nz + 6, "nin": 12 * nz}

        def adj_f32(self, rec: dict, ybar_3d, sfcbar):
            """The reverse of one call, binary32 in and out: the generated twin's adj with its outputs kept in
            binary32 and the zero-tape sedimentation in its stage B."""
            import cupy as cp
            yb = cp.empty((rec["nout"], rec["n"]), dtype=cp.float32)
            yb[:9 * rec["nz"]] = ybar_3d.reshape(9 * rec["nz"], rec["n"])
            yb[9 * rec["nz"]:] = sfcbar
            return self._adj32(rec, yb)

        def _adj32(self, rec: dict, ybar):
            return _generated_adj_f32(self, rec, ybar)

    return ZeroTapeTempoTwin


def _generated_adj_f32(tw, rec: dict, ybar):
    """Tempo325AnalyticalF32Twin.adj (engine 925a052cac) with its binary64 copy-out dropped: (12, nz, n) float32."""
    import numpy as np
    import cupy as cp
    from woof.ad.gfs_v17.analytical.tempo325_ad_fast import sl_scratch_plan
    nz, n = rec["nz"], rec["n"]
    ntot = nz * n
    c32 = rec["c32"]
    i32 = np.int32
    semi_sedi = int(c32["semi_sedi_flag"][0])
    ybar_3d = cp.ascontiguousarray(ybar[:9 * nz]).reshape(9, nz, n)
    sfcbar_in = cp.ascontiguousarray(ybar[9 * nz:])
    xbar = cp.zeros((12, nz, n), dtype=cp.float32)
    yabar = cp.zeros((28, nz, n), dtype=cp.float32)
    ybbar = cp.zeros((10, nz, n), dtype=cp.float32)
    sfcbar_raw = cp.zeros((5, n), dtype=cp.float32)
    g_col, g_cell = ((n + 127) // 128,), ((ntot + 255) // 256,)
    tw._k_sfc_ad(g_col, (128,), (tw.blob_f32, c32, i32(nz), i32(n), rec["did_micro"], rec["ya_buf"], rec["sfc_raw"],
                                 sfcbar_in, sfcbar_raw))
    tw._k_c_ad(g_cell, (256,), (tw.blob_f32, c32, i32(nz), i32(n), rec["did_micro"], rec["ya_buf"], rec["yb_buf"],
                                ybar_3d, xbar, yabar, ybbar))
    tw._k_cpass_ad(g_cell, (256,), (i32(nz), i32(n), rec["did_micro"], ybbar, yabar))
    active_qc = cp.flatnonzero(rec["col_any_qc"]).astype(cp.int32)
    if int(active_qc.size):
        tw._k_cloud_ad(((int(active_qc.size) + 127) // 128,), (128,), (
            tw.blob_f32, c32, i32(nz), i32(n), active_qc, i32(active_qc.size), rec["x_in"], rec["ya_buf"],
            rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
    tw._k_ice_ad(g_col, (128,), (tw.blob_f32, c32, i32(nz), i32(n), cp.argsort(rec["col_sub_i"]).astype(cp.int32),
                                 i32(n), rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["flags_buf"], ybbar,
                                 sfcbar_raw, yabar, xbar))
    tw._k_snow_ad(g_col, (128,), (tw.blob_f32, c32, i32(nz), i32(n), cp.argsort(rec["col_sub_s"]).astype(cp.int32),
                                  i32(n), rec["x_in"], rec["did_micro"], rec["ya_buf"], rec["yb_buf"],
                                  rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
    tw._k_rdry_ad(g_cell, (256,), (i32(nz), i32(n), rec["did_micro"], rec["col_any_qr"], ybbar, yabar))
    active_qr = cp.flatnonzero(rec["col_any_qr"]).astype(cp.int32)
    n_qr = int(active_qr.size)
    if n_qr > 1:
        active_qr = active_qr[cp.argsort(rec["col_sub_r"][active_qr])]
    if semi_sedi:
        rec_sub = int(rec["col_sub_g"].max().item()) if n > 0 else 0
        if n_qr > 0:
            rec_sub = max(rec_sub, int(rec["col_sub_r"][active_qr].max().item()))
        sub_depth, chunk = sl_scratch_plan(tw.sedi_chunk, n, rec_sub)
        order_g = cp.argsort(rec["col_sub_g"]).astype(cp.int32)
        tw._sl_stage_b(rec, c32, nz, n, ybbar, sfcbar_raw, yabar, xbar, order_g, n, active_qr, n_qr, chunk,
                       sub_depth, rec_sub)
    else:
        tw._k_geul_ad(g_col, (128,), (tw.blob_f32, c32, i32(nz), i32(n), rec["x_in"], rec["did_micro"],
                                      rec["ya_buf"], rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
        if n_qr > 0:
            tw._k_reul_ad(((n_qr + 127) // 128,), (128,), (
                tw.blob_f32, c32, i32(nz), i32(n), active_qr, i32(n_qr), rec["x_in"], rec["ya_buf"],
                rec["flags_buf"], ybbar, sfcbar_raw, yabar, xbar))
    fl = rec["flags_buf"].ravel()
    m_r = (fl & np.uint16((1 << 1) | (1 << 6))) != 0
    m_1 = (fl & np.uint16(0x3BD)) != 0
    if bool(cp.all(rec["did_micro"] != 0)):
        sets = (cp.flatnonzero(~m_r), cp.flatnonzero(m_r), cp.flatnonzero(m_1))
    else:
        did = cp.broadcast_to(rec["did_micro"][None, :] != 0, (nz, n)).ravel()
        sets = (cp.flatnonzero(did & (~m_r)), cp.flatnonzero(did & m_r), cp.flatnonzero(did & m_1))
    for kern, idxs in zip((tw._k_a_ad_p0d3, tw._k_a_ad_p0d5, tw._k_a_ad_p1d5), sets):
        idxs = idxs.astype(cp.int32)
        if int(idxs.size):
            kern(((int(idxs.size) + 127) // 128,), (128,), (tw.blob_f32, c32, i32(nz), i32(n), idxs,
                                                             i32(idxs.size), rec["x_in"], yabar, xbar))
    return xbar


def _base_attrs(phase2) -> dict:
    return {k: getattr(phase2, k) for k in ("nz", "dt", "n_sub", "sub_dt", "mp_tend_lim", "tile", "stabilize_policy",
                                            "rt", "cfg", "ctx", "g", "rcp", "p0")}


def _refuse_stabilization(phase2, word: str) -> None:
    pol = getattr(phase2, "stabilize_policy", None)
    if pol is not None and getattr(pol, "enabled", False):
        # THE BREAKAGE: the stabilization damping weights the generated phase two's increments; this phase two does
        # not carry them, so its forward would not be the model's
        raise TempoOptionRefusal(f"{word} does not carry woof's AD stabilization damping, which is on in this "
                                 "process (its environment policy); run without it. Nothing ran")


def clear_air_groups(least: float) -> tuple:
    """The condensates read together where a cell holds less than ``least`` kg/kg, a reverse each: (input of the twin, the
    amount it is read at), from woof's own table (woof.ad.tempo_gfs.clear_air). Rain is read beside no ice, snow or
    graupel that is not there: with all five in place, rain below 0 C froze onto them and the gradient had the wrong sign."""
    from woof.ad.tempo_gfs import clear_air as CA
    at, place = CA.amounts(least), {k: 5 + j for j, k in enumerate(CA.CONDENSATE)}    # (t p w dz qv qc qr qi qs qg ni nr)
    return tuple(tuple((place[k], at[k]) for k in group) for group in CA.SWEEPS)


class ZeroTapeTempoPhase2:
    """Phase two (TEMPO after the dynamics, as gfs_v17 runs it) on binary32 columns with the zero-tape twin: the
    forward record is the one the reverse reads. Same calls as woof.ad.tempo_gfs.phase2.TempoPhase2."""

    def __init__(self, base) -> None:
        _refuse_stabilization(base, "--compiled-tempo zero-tape")
        self.__dict__.update(_base_attrs(base))
        self.clear_air_amount = float(getattr(base, "clear_air_amount", 0.0))    # 0 with a woof before 3.1.0
        self.tw = _zero_tape_twin_class()(self.rt, self.nz, sedi_chunk=max(163842, int(self.tile)))

    def release(self) -> None:
        return None

    def close(self) -> None:
        self.tw.close()

    def _exner(self, p32):
        import cupy as cp
        pii = cp.empty_like(p32)
        self.rt.exner(cp.ascontiguousarray(p32), pii)
        return pii

    def _dz(self, z32):
        import cupy as cp
        php = cp.multiply(z32, self.g)
        z8w = cp.divide(cp.add(cp.float32(0.0), php), self.g)
        return cp.ascontiguousarray(z8w[1:] - z8w[:-1])

    def forward(self, theta, pressure, z_interface, w_interface, species: dict, *, held=None,
                log_branches: bool = False) -> dict:
        import numpy as np
        import cupy as cp
        from woof.ad.tempo_gfs.phase2 import SPECIES
        if held is not None or log_branches:
            raise TempoOptionRefusal("--compiled-tempo zero-tape keeps no branch logs (held / log_branches are "
                                     "gates of the generated twin)")
        nz, ncol = theta.shape
        th0 = cp.ascontiguousarray(theta, dtype=cp.float32).copy()
        p32 = cp.ascontiguousarray(pressure, dtype=cp.float32).copy()
        pii = self._exner(p32)
        dz32 = self._dz(cp.ascontiguousarray(z_interface, dtype=cp.float32))
        w32 = cp.ascontiguousarray(w_interface[:-1], dtype=cp.float32)
        th = th0
        q = [cp.ascontiguousarray(species[k], dtype=cp.float32) for k in SPECIES]
        calls = []
        for _ in range(self.n_sub):
            x_in = cp.empty((12, nz, ncol), dtype=cp.float32)
            x_in[0] = th * pii            # = float32(float64(th) * float64(pii)): one rounding either way
            x_in[1] = p32
            x_in[2] = w32
            x_in[3] = dz32
            for j in range(8):
                x_in[4 + j] = q[j]
            rec = self.tw.record_f32(x_in, self.ctx)
            calls.append((rec, th))
            th = rec["y_3d"][0] / pii     # = float32(float64(t) / float64(pii)): division double-rounds exactly
            q = [rec["y_3d"][1 + j] for j in range(8)]
        lim = np.float32(np.float32(self.mp_tend_lim) * np.float32(self.dt))
        theta_out = th0 + cp.maximum(-lim, cp.minimum(lim, th - th0))
        return {"theta0": th0, "p": p32, "pii": pii, "calls": calls, "theta_phy": th,
                "inside": cp.abs(th - th0) <= lim, "theta": theta_out,
                "species": {SPECIES[j]: q[j] for j in range(8)}, "surface": None}

    def _from_above(self, rec: dict, xb, yb3, sfc0):
        """``xb`` with the sensitivity to each condensate that is absent or a trace taken from above, as the generated phase
        two takes it (woof.ad.tempo_gfs.clear_air: TEMPO's own derivative at no cloud, rain, ice, snow or graupel is
        zero, so a gradient could never ask for any): a further reverse at the same columns for each group of condensates
        read together, with their amounts in the cells that hold less."""
        import numpy as np
        import cupy as cp
        if self.clear_air_amount <= 0.0:
            return xb
        x_in = rec["x_in"]
        for group in clear_air_groups(self.clear_air_amount):
            some, small = x_in.copy(), {}
            for j, amount in group:
                small[j] = x_in[j] < np.float32(self.clear_air_amount)
                some[j] = cp.where(small[j], np.float32(amount), x_in[j])
            above = self.tw.adj_f32(self.tw.record_f32(some, self.ctx), yb3, sfc0)
            for j, _ in group:
                xb[j] = cp.where(small[j], above[j], xb[j])
        return xb

    def ad(self, rec: dict, atheta, aspecies: dict, asurface: dict | None = None) -> dict:
        import numpy as np
        import cupy as cp
        from woof.ad.tempo_gfs import runtime as R
        from woof.ad.tempo_gfs.phase2 import SPECIES
        if asurface:
            raise TempoOptionRefusal("--compiled-tempo zero-tape: the regional moist model seeds no surface amount")
        pii, p = rec["pii"], rec["p"]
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
        sfc0 = cp.zeros((len(R.OUT_SURFACE), ncol), dtype=cp.float32)
        yb3 = cp.empty((9, nz, ncol), dtype=cp.float32)
        inv_pii = np.float32(1.0) / pii
        for rec_i, th_prev in reversed(rec["calls"]):
            yb3[0] = ath * inv_pii
            apii += -ath * rec_i["y_3d"][0] * (inv_pii * inv_pii)
            for j in range(8):
                yb3[1 + j] = aq[j]
            xb = self._from_above(rec_i, self.tw.adj_f32(rec_i, yb3, sfc0), yb3, sfc0)
            ath = xb[0] * pii
            apii += xb[0] * th_prev
            ap += xb[1]
            aw += xb[2]
            adz += xb[3]
            aq = [xb[4 + j] for j in range(8)]
        ath0 = ath0 + ath
        ap += apii * np.float32(self.rcp) * pii / p
        az = cp.zeros((nz + 1, ncol), dtype=cp.float32)
        az[1:] += adz
        az[:-1] -= adz
        awi = cp.zeros((nz + 1, ncol), dtype=cp.float32)
        awi[:-1] = aw
        return {"theta": ath0, "pressure": ap, "z_interface": az, "w_interface": awi,
                "species": {SPECIES[j]: aq[j] for j in range(8)}}


# ---------------------------------------------------------------------------------------------------------------
# the smoothed TEMPO (a different forward)
# ---------------------------------------------------------------------------------------------------------------
SMOOTH_SOURCE = r"""
extern "C" __global__ void smooth_tempo_gate_fwd_f32(const int n, const float qs, const float* q_in, float* q_eff,
                                                     float* q_pass) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float q = q_in[i];
  if (q <= 0.0f) { q_eff[i] = 0.0f; q_pass[i] = q; return; }
  const float r = q / qs;
  // Above 2^21 the gate rounds to one. Avoid overflowing the cube.
  if (r > 2097152.0f) {
      q_eff[i] = q;
      q_pass[i] = 0.0f;
      return;
  }
  const float r3 = r * r * r;
  const float qe = q * (r3 / (r3 + 1.0f));
  q_eff[i] = qe;
  q_pass[i] = q - qe;
}

extern "C" __global__ void smooth_tempo_gate_ad_f32(const int n, const float qs, const float* q_in,
                                                    const float* a_q_eff, const float* a_q_pass, float* a_q_in) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float q = q_in[i];
  if (q <= 0.0f) { a_q_in[i] = a_q_pass[i]; return; }
  const float r = q / qs;
  // Squaring r^3 can overflow even when the forward is finite.
  // Use t = (qs/q)^3 for d(q_pass)/dq = t(t-2)/(1+t)^2.
  if (r > 2097152.0f) {
      const float inv = qs / q;
      const float t = inv * inv * inv;
      const float dp = t * (t - 2.0f) / ((1.0f + t) * (1.0f + t));
      a_q_in[i] = (1.0f - dp) * a_q_eff[i] + dp * a_q_pass[i];
      return;
  }
  const float r3 = r * r * r;
  const float den = r3 + 1.0f;
  const float dphi = (r3 * (r3 + 4.0f)) / (den * den);   // d(q r^3/(1+r^3))/dq
  a_q_in[i] = dphi * a_q_eff[i] + (1.0f - dphi) * a_q_pass[i];
}

extern "C" __global__ void smooth_tanh_clamp_fwd_f32(const int n, const float lim, const float* th0,
                                                     const float* th_phy, float* th_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  th_out[i] = th0[i] + lim * tanhf((th_phy[i] - th0[i]) / lim);
}

extern "C" __global__ void smooth_tanh_clamp_ad_f32(const int n, const float lim, const float* th0,
                                                    const float* th_phy, const float* a_out, float* a_th0,
                                                    float* a_th_phy) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float t = tanhf((th_phy[i] - th0[i]) / lim);
  const float s = 1.0f - t * t;
  a_th_phy[i] = a_out[i] * s;
  a_th0[i] = a_out[i] * (1.0f - s);
}

// The gated share of an amount takes the same share of its number along, so the mean particle mass is kept.
extern "C" __global__ void number_share_fwd_f32(const int n, const float qs, const float* q, const float* num,
                                                float* num_eff, float* num_pass) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float r = q[i] / qs;
  if (!(q[i] > 0.0f) || r > 2097152.0f) {
    num_eff[i] = num[i];
    num_pass[i] = 0.0f;
    return;
  }
  const float r3 = r * r * r;
  num_eff[i] = num[i] * (r3 / (r3 + 1.0f));
  num_pass[i] = num[i] * (1.0f / (r3 + 1.0f));
}

extern "C" __global__ void number_share_ad_f32(const int n, const float qs, const float* q, const float* num,
                                               const float* a_eff, const float* a_pass, float* a_num, float* a_q) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float r = q[i] / qs;
  if (!(q[i] > 0.0f) || r > 2097152.0f) {
    a_num[i] = a_eff[i];
    return;
  }
  const float r3 = r * r * r;
  const float den = r3 + 1.0f;
  a_num[i] = a_eff[i] * (r3 / den) + a_pass[i] * (1.0f / den);
  a_q[i] += (a_eff[i] - a_pass[i]) * num[i] * (3.0f * r * r / (den * den) / qs);
}

// Rain of q kg/kg holds at least q / drop_mass drops per kg: n_out = sqrt(n^2 + (q / drop_mass)^2).
extern "C" __global__ void rain_number_floor_fwd_f32(const int n, const float drop_mass, const float* q,
                                                     const float* nr, float* nr_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  nr_out[i] = (q[i] > 0.0f) ? hypotf(fmaxf(nr[i], 0.0f), q[i] / drop_mass) : nr[i];
}

extern "C" __global__ void rain_number_floor_ad_f32(const int n, const float drop_mass, const float* q,
                                                    const float* nr, const float* nr_out, const float* a_nr_out,
                                                    float* a_nr, float* a_q) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (!(q[i] > 0.0f) || !(nr_out[i] > 0.0f)) {
    a_nr[i] = a_nr_out[i];
    return;
  }
  a_nr[i] = a_nr_out[i] * (fmaxf(nr[i], 0.0f) / nr_out[i]);
  a_q[i] += a_nr_out[i] * ((q[i] / drop_mass) / nr_out[i]) / drop_mass;
}
"""

#: the kernels of SMOOTH_SOURCE
SMOOTH_KERNELS = ("smooth_tempo_gate_fwd_f32", "smooth_tempo_gate_ad_f32", "smooth_tanh_clamp_fwd_f32",
                  "smooth_tanh_clamp_ad_f32", "number_share_fwd_f32", "number_share_ad_f32",
                  "rain_number_floor_fwd_f32", "rain_number_floor_ad_f32")


def _smooth_kernels():
    import cupy as cp
    mod = cp.RawModule(code=SMOOTH_SOURCE, options=("--std=c++17",), backend="nvrtc")
    return {name: mod.get_function(name) for name in SMOOTH_KERNELS}


def smooth_scales(q: float) -> dict:
    return {k: (max(float(q), SMOOTH_QI_FLOOR) if k == "qi" else float(q)) for k in SMOOTH_SPECIES}


class SmoothedTempoPhase2:
    """A smoothed TEMPO phase two over a base phase two (the generated one or the zero-tape one): the trace-amount
    gate before TEMPO and the tanh clamp after it, with their exact reverses. Its derivative is the derivative of
    this smoothed forward, not of TEMPO.

    Two parts of the gate carry the numbers, as WOOF-RDA 1.2.5's smoothed TEMPO does:

    * rain number floor: TEMPO sees at least ``qr / RAIN_FLOOR_DROP_MASS`` drops per kg (``sqrt(nr^2 + (qr/m)^2)``).
      THE BREAKAGE THIS PREVENTS: fall speed depends on rain per drop, so the reverse grows as 1 / nr. In WOOF-RDA, at
      trace rain with 2.3e-6 drops per kg (a real analysis) one reverse step grew by 1.4e9; with the floor by 970;
    * the gated share of cloud ice takes its share of the crystals along. THE BREAKAGE THIS PREVENTS: 2 % of trace ice
      with all of its crystals looked like crystals 50 times too light; TEMPO's smallest-crystal limit then gave the
      crystal number a slope of -4 to -5 from step to step, and chained reverse steps grew by 1e10 near 14 km."""

    def __init__(self, base, q: float) -> None:
        _refuse_stabilization(base, "--compiled-tempo-smooth")
        self.base = base
        self.q = float(q)
        self.scales = smooth_scales(q)
        for k in ("nz", "dt", "mp_tend_lim", "rt", "tw"):
            setattr(self, k, getattr(base, k, None))
        self._k = _smooth_kernels()

    def release(self) -> None:
        self.base.release()

    def close(self) -> None:
        if hasattr(self.base, "close"):
            self.base.close()

    def forward(self, theta, pressure, z_interface, w_interface, species: dict, **kw) -> dict:
        import numpy as np
        import cupy as cp
        n = int(theta.size)
        grid = ((n + 255) // 256,)
        species, nr_floor = dict(species), None
        if "qr" in species and "nr" in species:
            q = cp.ascontiguousarray(species["qr"], dtype=cp.float32)
            nr = cp.ascontiguousarray(species["nr"], dtype=cp.float32)
            nr_out = cp.empty_like(nr)
            self._k["rain_number_floor_fwd_f32"](grid, (256,), (np.int32(n), np.float32(RAIN_FLOOR_DROP_MASS), q, nr,
                                                                nr_out))
            species["nr"], nr_floor = nr_out, (q, nr, nr_out)
        q_in, q_eff, q_pass = {}, {}, {}
        for k, arr in species.items():
            if k in self.scales:
                a = cp.ascontiguousarray(arr, dtype=cp.float32)
                e, p = cp.empty_like(a), cp.empty_like(a)
                self._k["smooth_tempo_gate_fwd_f32"](grid, (256,), (np.int32(n), np.float32(self.scales[k]), a, e, p))
                q_in[k], q_eff[k], q_pass[k] = a, e, p
            else:
                q_eff[k] = arr
        ice_number = None
        if "qi" in q_in and "ni" in species:
            ni = cp.ascontiguousarray(species["ni"], dtype=cp.float32)
            e, p = cp.empty_like(ni), cp.empty_like(ni)
            self._k["number_share_fwd_f32"](grid, (256,), (np.int32(n), np.float32(self.scales["qi"]), q_in["qi"], ni,
                                                           e, p))
            q_eff["ni"], q_pass["ni"], ice_number = e, p, ni
        rec = self.base.forward(theta, pressure, z_interface, w_interface, q_eff, **kw)
        out = dict(rec["species"])
        for k, p in q_pass.items():
            out[k] = cp.asarray(out[k], dtype=cp.float32) + p
        th0 = cp.ascontiguousarray(rec["theta0"], dtype=cp.float32)
        th_phy = cp.ascontiguousarray(rec["theta_phy"], dtype=cp.float32)
        lim = float(np.float32(np.float32(self.base.mp_tend_lim) * np.float32(self.base.dt)))
        th_out = cp.empty_like(th0)
        self._k["smooth_tanh_clamp_fwd_f32"](grid, (256,), (np.int32(n), np.float32(lim), th0, th_phy, th_out))
        return {"base_rec": rec, "q_in": q_in, "nr_floor": nr_floor, "ice_number": ice_number, "lim": lim,
                "theta0": th0, "theta_phy": th_phy, "theta": th_out, "species": out, "surface": rec.get("surface")}

    def ad(self, srec: dict, atheta, aspecies: dict, asurface: dict | None = None) -> dict:
        import numpy as np
        import cupy as cp
        rec = srec["base_rec"]
        a_out = cp.ascontiguousarray(atheta, dtype=cp.float32)
        n = int(a_out.size)
        grid = ((n + 255) // 256,)
        a_th0 = cp.empty_like(a_out)
        a_phy = cp.empty_like(a_out)
        self._k["smooth_tanh_clamp_ad_f32"](grid, (256,), (np.int32(n), np.float32(srec["lim"]), srec["theta0"],
                                                          srec["theta_phy"], a_out, a_th0, a_phy))
        inside = rec["inside"]
        rec["inside"] = cp.ones_like(inside)   # the smooth clamp has no outside: all of a_phy enters the last call
        try:
            back = self.base.ad(rec, a_phy, dict(aspecies), asurface)
        finally:
            rec["inside"] = inside
        back["theta"] = back["theta"] + a_th0.astype(back["theta"].dtype)
        sp = dict(back["species"])
        f32 = {}   # the cotangents of the inputs the gate, the share and the floor read, in binary32
        for k, q in srec["q_in"].items():
            a_e = cp.ascontiguousarray(sp[k], dtype=cp.float32)
            a_p = cp.ascontiguousarray(aspecies[k], dtype=cp.float32)
            f32[k] = cp.empty_like(a_e)
            self._k["smooth_tempo_gate_ad_f32"](grid, (256,), (np.int32(n), np.float32(self.scales[k]), q, a_e, a_p,
                                                               f32[k]))
        if srec.get("ice_number") is not None:   # after the gate's reverse: it adds into qi's
            ni = srec["ice_number"]
            f32["ni"] = cp.empty_like(ni)
            self._k["number_share_ad_f32"](grid, (256,), (
                np.int32(n), np.float32(self.scales["qi"]), srec["q_in"]["qi"], ni,
                cp.ascontiguousarray(sp["ni"], dtype=cp.float32), cp.ascontiguousarray(aspecies["ni"], dtype=cp.float32),
                f32["ni"], f32["qi"]))
        if srec.get("nr_floor") is not None:     # last: the floor read the inputs before the gate
            q, nr, nr_out = srec["nr_floor"]
            if "qr" not in f32:
                f32["qr"] = cp.array(sp["qr"], dtype=cp.float32, order="C")
            a_nr_out = cp.ascontiguousarray(f32["nr"] if "nr" in f32 else sp["nr"], dtype=cp.float32)
            f32["nr"] = cp.empty_like(nr)
            self._k["rain_number_floor_ad_f32"](grid, (256,), (np.int32(n), np.float32(RAIN_FLOOR_DROP_MASS), q, nr,
                                                               nr_out, a_nr_out, f32["nr"], f32["qr"]))
        for k, a in f32.items():
            sp[k] = a.astype(back["species"][k].dtype)
        back["species"] = sp
        return back


# ---------------------------------------------------------------------------------------------------------------
# the one call the regional moist model's door makes
# ---------------------------------------------------------------------------------------------------------------
def apply(model: Any, opts: CompiledTempoOptions) -> dict:
    """Swap ``model.phase2`` (the generated TEMPO phase two the regional moist model built) for what ``opts`` asks;
    returns the receipt fields. The default options leave the model untouched (the same object)."""
    if opts.changes_nothing:
        return opts.receipt()
    base = getattr(model, "phase2", None)
    if base is None:
        raise TempoOptionRefusal("--compiled-tempo / --compiled-tempo-smooth: this compiled model runs no TEMPO "
                                 "phase two. Nothing ran")
    phase2 = ZeroTapeTempoPhase2(base) if opts.reverse == "zero-tape" else base
    if opts.smooth_q is not None:
        phase2 = SmoothedTempoPhase2(phase2, opts.smooth_q)
    if phase2 is not base and opts.reverse == "zero-tape" and hasattr(base, "release"):
        base.release()
    model.phase2 = phase2
    out = opts.receipt()
    out["compiled_tempo_phase2"] = type(phase2).__name__
    return out
