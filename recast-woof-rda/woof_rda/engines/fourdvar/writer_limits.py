"""Limits on the change a 4D-Var writes into the forecast it corrects, so that two storms laid on each other cannot start an impossible state.

THE BREAKAGE THIS PREVENTS: up to 1.2.11 each field was cut alone. A warm storm core cut at 5 K and 2 % of density kept a false pressure of 3 hPa (largest
10), a wind cut at some heights only pushed 100 to 200 hPa an hour of air into its column, and fixed ceilings on ice crystals (2e6 per kg, where TEMPO allows
4.999e6 per m3) and on graupel cut the forecast's own anvils and hail even where the analysis changed nothing.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

RV_RD = 461.6 / 287.0
U_MS, W_MS, THETA_K, QV_KGKG = 12.0, 20.0, 5.0, 0.005
CRYSTALS_PER_M3 = 4.999e6                                                    # TEMPO's own max_ni
WATER = (("qr", 0.008, (("nr", "qnrain"),)), ("qs", 0.006, ()), ("qg", 0.008, (("ng", "qngraupel"), ("volg", "qvolg"))))


def limit_change(forecast: Any, analysis: Any, *, cell0, cell1, share0, share1, edge_free, dzw, zz) -> Dict[str, int]:
    """Limit the open analysis file (r+) against the open forecast file. Returns how many points each limit changed.

    Temperature, vapour, wind: at most so far from the forecast. Dry density follows temperature and vapour, so the analysed pressure stays. The wind that
    is taken from an edge is given back to the same edge evenly over its height, as mass flow, so no column gains or loses air. Rain, snow, graupel, crystals
    and drops: never below what the forecast itself holds; where a mass is cut its number and volume go down with it.
    ``cell0/1, share0/1``: the two cells of an edge and their weights; ``edge_free``: edges outside the boundary zone; ``dzw``: layer thickness in the model's own
    height coordinate; ``zz`` (cells, levels): its metric, dry density = zz * rho_zz."""
    f8 = lambda d, n: np.asarray(d[n][0], dtype=np.float64)
    has = lambda n: n in analysis.variables and n in forecast.variables
    done: Dict[str, int] = {}

    def near(name, cap, low=None, high=None):
        have, want = f8(forecast, name), f8(analysis, name)
        out = np.where(np.abs(want - have) > cap, have + np.clip(want - have, -cap, cap), want)
        out = out if low is None else np.clip(out, low, high)
        done[name] = int((out != want).sum())
        return want, out

    rho0 = rho1 = f8(analysis, "rho") if "rho" in analysis.variables else None
    if all(has(n) for n in ("theta", "qv", "rho")):
        (t0, t1), (q0, q1) = near("theta", THETA_K), near("qv", QV_KGKG, 1.0e-7, 0.035)
        ratio = np.where((t0 != t1) | (q0 != q1), t0 * (1.0 + RV_RD * q0) / (t1 * (1.0 + RV_RD * q1)), 1.0)
        analysis["theta"][0], analysis["qv"][0] = t1.astype(np.float32), q1.astype(np.float32)
        rho1 = np.maximum(0.02, rho0 * ratio)
        analysis["rho"][0] = rho1.astype(np.float32)
        if "rho_zz" in analysis.variables:
            analysis["rho_zz"][0] = (rho1 / zz).astype(np.float32)
    if has("w"):
        analysis["w"][0] = near("w", W_MS)[1].astype(np.float32)
    if has("u"):
        want, out = near("u", U_MS)
        if rho0 is not None:
            layer = lambda r: (share0[:, None] * (r / zz)[cell0] + share1[:, None] * (r / zz)[cell1]) * dzw[None, :]    # kg/m2 at the edge
            after = layer(rho1)
            lost = np.where(edge_free, (layer(rho0) * want - after * out).sum(1), 0.0)
            out = out + (lost / np.maximum(after.sum(1), 1.0e-6))[:, None]
        analysis["u"][0] = out.astype(np.float32)

    def ceiling(name, high):
        want = f8(analysis, name)
        own = f8(forecast, name) if name in forecast.variables else np.zeros_like(want)
        out = np.clip(want, 0.0, np.maximum(own, high))
        done[name] = int((out < want).sum())
        if done[name] or (want < 0.0).any():
            analysis[name][0] = out.astype(np.float32)
        return want, out

    dry = np.maximum(0.02, rho1) if rho1 is not None else 1.0
    for names, high in ((("ni", "qnice"), CRYSTALS_PER_M3 / dry), (("nr", "qnrain"), 2.0e5)):
        for name in names:
            if name in analysis.variables:
                ceiling(name, high)
    for name, high, moments in WATER:
        if name in analysis.variables:
            want, out = ceiling(name, high)
            if done[name]:
                share = np.where(out < want, out / np.maximum(want, 1.0e-12), 1.0)
                for m in (m for pair in moments for m in pair if m in analysis.variables):
                    analysis[m][0] = (f8(analysis, m) * share).astype(np.float32)
    return done
