"""Geostrophic start currents for the coupled ocean (``--coupled-ocean-start-currents geostrophic``).

Experimental, off by default. gpuwm-global 0.5.2's ``ocean build-init`` writes ``u = v = 0`` (its RTOFS start says
"at rest (RTOFS's currents are not yet rotated onto the bipolar cap)"; its GODAS start carries none either), while the
start's sea level spans metres. A coupled run then spends its first day spinning the currents up. With this option the
coupler balances the start instead: where the start's ``u`` and ``v`` are all zero and its sea level is not flat, it
sets the surface geostrophic current of that sea level,

    u_g = -(g / f) d(eta)/dy,    v_g = (g / f) d(eta)/dx      (on the grid's own axes),

on the ocean's C-grid faces (``u`` on the east face of T(j, i), ``v`` on its north face), carried down the column with
an e-folding depth of :data:`DEPTH_SCALE_M` (the barotropic transport follows, since the ocean's ``new_state`` sums
``u`` and ``v`` over the column). No new data: it needs the start's own sea level and the grid only.

Near the equator f goes to zero: the current is zero within :data:`EQUATOR_DEG` of it and ramps in over the next
:data:`RAMP_DEG`. Speeds are capped at :data:`CAP_M_S`. Land faces stay zero.
"""
from __future__ import annotations

import numpy as np

CHOICES = ("none", "geostrophic")
OMEGA = 7.292115e-5
GRAVITY = 9.80616
EQUATOR_DEG = 5.0
RAMP_DEG = 5.0
CAP_M_S = 2.5
DEPTH_SCALE_M = 500.0


def _nj_wall(a):
    out = np.zeros_like(a)
    out[..., :-1, :] = a[..., 1:, :]
    return out


def _sj(a):
    out = np.zeros_like(a)
    out[..., 1:, :] = a[..., :-1, :]
    return out


def geostrophic_currents(eta, wet, lat_t2, dxu, dyv, z_t, umask, vmask, *, nj=None,
                         depth_scale_m: float = DEPTH_SCALE_M, cap_m_s: float = CAP_M_S):
    """``(u, v)`` (nz, ny, nx) float32 on the C-grid faces from the sea level ``eta`` (ny, nx, m).

    ``nj`` is the grid's north shift of a T-point field (the tripolar fold); a closed wall by default."""
    nj = _nj_wall if nj is None else nj
    wet = np.asarray(wet, dtype=bool)
    eta = np.where(wet, np.asarray(eta, dtype=np.float64), 0.0)
    shape = eta.shape
    dxu = np.broadcast_to(np.asarray(dxu, dtype=np.float64), shape)
    dyv = np.broadcast_to(np.asarray(dyv, dtype=np.float64), shape)
    lat = np.broadcast_to(np.asarray(lat_t2, dtype=np.float64), shape)
    wetf = wet.astype(np.float64)
    # the sea-level slope across each wet-wet face
    both_e = wet & np.roll(wet, -1, axis=1)
    ge = np.where(both_e, (np.roll(eta, -1, axis=1) - eta) / dxu, 0.0)
    both_n = wet & (np.asarray(nj(wetf)) > 0.5)
    gn = np.where(both_n, (np.asarray(nj(eta)) - eta) / dyv, 0.0)
    # to T points: the mean of the cell's wet faces
    ce = both_e.astype(np.float64)
    cn = both_n.astype(np.float64)
    gx = (ge + np.roll(ge, 1, axis=1)) / np.maximum(ce + np.roll(ce, 1, axis=1), 1.0)
    gy = (gn + _sj(gn)) / np.maximum(cn + _sj(cn), 1.0)
    f = 2.0 * OMEGA * np.sin(np.deg2rad(lat))
    ramp = np.clip((np.abs(lat) - EQUATOR_DEG) / RAMP_DEG, 0.0, 1.0)
    g_over_f = np.where(ramp > 0.0, GRAVITY * ramp / np.where(f != 0.0, f, 1.0), 0.0)
    ut = np.where(wet, -g_over_f * gy, 0.0)
    vt = np.where(wet, g_over_f * gx, 0.0)
    speed = np.hypot(ut, vt)
    scale = np.where(speed > cap_m_s, cap_m_s / np.maximum(speed, 1e-30), 1.0)
    ut, vt = ut * scale, vt * scale
    # to the faces
    us = 0.5 * (ut + np.roll(ut, -1, axis=1))
    vs = 0.5 * (vt + np.asarray(nj(vt)))
    prof = np.exp(-np.asarray(z_t, dtype=np.float64) / float(depth_scale_m))[:, None, None]
    u = np.where(np.asarray(umask, dtype=bool), prof * us[None], 0.0).astype(np.float32)
    v = np.where(np.asarray(vmask, dtype=bool), prof * vs[None], 0.0).astype(np.float32)
    return u, v


def apply_to_start(stepper, choice, *, nj=None) -> dict | None:
    """Set the coupled ocean's start currents before ``stepper.start()``; returns what was done (for the log and
    receipt), or None when the option is off. The init file's own currents are kept where it has any."""
    if choice in (None, "none"):
        return None
    if choice not in CHOICES:
        raise ValueError(f"--coupled-ocean-start-currents must be one of {', '.join(CHOICES)}; got {choice!r}")
    a = stepper.init.arrays
    if np.any(np.asarray(a["u"])) or np.any(np.asarray(a["v"])):
        return {"start_currents": "the start file's own (it carries currents)"}
    eta = np.asarray(a["eta"], dtype=np.float64)
    g = stepper.grid
    if not np.any(np.where(np.asarray(g.wet, dtype=bool), eta, 0.0)):
        return {"start_currents": "at rest (the start's sea level is flat)"}
    u, v = geostrophic_currents(eta, g.wet, g.lat_t2, g.dxu, g.dyv, g.z_t_nom, g.umask, g.vmask, nj=nj)
    a["u"], a["v"] = u, v
    top = np.hypot(u[0], v[0])
    wet = np.asarray(g.wet, dtype=bool)
    return {"start_currents": "geostrophic", "surface_max_m_s": float(top.max()),
            "surface_mean_m_s": float(top[wet].mean()) if wet.any() else 0.0,
            "depth_scale_m": DEPTH_SCALE_M, "equator_deg": EQUATOR_DEG, "cap_m_s": CAP_M_S}


__all__ = ["CHOICES", "apply_to_start", "geostrophic_currents"]
