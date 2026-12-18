"""The global 4D-Var leaves out an upper-air wind that is a gross error against the background (WOOF-RDA 1.2.8).

THE BREAKAGE THIS PREVENTS: airline AIREP winds south of the equator with their direction mirrored (180 - d) reached
the cost marked "good" by NCEP's prepBUFR (2025-01-06 09-13Z, 0-9S 143-148W: QFA7, UAL99, ANZ2, THT8, 50-110 m/s from
the neighbouring ACARS and the GFS); Huber VarQC bounded their pull but did not remove it. Both components of such a
wind now leave the cost; a good wind stays, and the check can be turned off (0).
"""
from __future__ import annotations

import numpy as np
import pytest

from woof_rda.engines.global_4dvar.balanced_hybrid_b import fibonacci_sphere_nodes
from woof_rda.engines.global_4dvar.global_obs_ops import (
    UPPER_WIND_GROSS_MS,
    GlobalObsOperator,
    GlobalObsSlot,
    UpperAirObsSet,
    _CompiledUpperOp,
)

N_CELLS, NZ = 400, 6


def _background():
    xyz, lat_r, lon_r = fibonacci_sphere_nodes(N_CELLS)
    p = np.repeat(np.linspace(100000.0, 15000.0, NZ)[:, None], N_CELLS, axis=1)
    phys = {"u": np.full((NZ, N_CELLS), 20.0), "v": np.full((NZ, N_CELLS), 30.0), "T": np.full((NZ, N_CELLS), 230.0),
            "qv": np.full((NZ, N_CELLS), 1e-4), "p": p, "p_sfc": np.full(N_CELLS, 100000.0),
            "z_mid": np.repeat(np.linspace(100.0, 13000.0, NZ)[:, None], N_CELLS, axis=1), "z_sfc": np.zeros(N_CELLS)}
    return xyz, phys


def _winds(rows):
    """rows: (lat, lon, p, u, v) -> the u entries, then the v entries, as the driver lays them out."""
    lat = np.array([r[0] for r in rows] * 2, float)
    lon = np.array([r[1] for r in rows] * 2, float)
    p = np.array([r[2] for r in rows] * 2, float)
    vn = np.array(["u"] * len(rows) + ["v"] * len(rows))
    val = np.array([r[3] for r in rows] + [r[4] for r in rows], float)
    return lat, lon, p, vn, val


def test_a_mirrored_wind_leaves_the_cost_and_a_good_one_stays():
    xyz, phys = _background()
    rows = [(-2.0, -146.3, 21660.0, 21.0, 29.0),     # near the background (20, 30)
            (-1.9, -145.5, 21660.0, 18.5, -37.9),    # mirrored: v -37.9 against 30
            (10.0, 40.0, 30000.0, 20.5, 52.0)]       # 22 m/s off: inside 25, kept
    lat, lon, p, vn, val = _winds(rows)
    op = _CompiledUpperOp("global_aircraft", xyz, phys["p"], lat, lon, p, vn, val, np.full(val.size, 2.5), 1.0,
                          phys_bg=phys, gross_wind_ms=UPPER_WIND_GROSS_MS)
    assert op.qc_mask.tolist() == [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    off = _CompiledUpperOp("global_aircraft", xyz, phys["p"], lat, lon, p, vn, val, np.full(val.size, 2.5), 1.0,
                           phys_bg=phys, gross_wind_ms=0.0)
    assert off.qc_mask.tolist() == [1.0] * 6


def test_the_left_out_wind_adds_nothing_to_the_cost_or_its_gradient():
    xyz, phys = _background()
    good = [(-2.0, -146.3, 21660.0, 21.0, 29.0)]
    bad = [(-1.9, -145.5, 21660.0, 18.5, -37.9)]

    def cost(rows, gross):
        lat, lon, p, vn, val = _winds(rows)
        slot = GlobalObsSlot(step=0, aircraft=UpperAirObsSet("global_aircraft", lat, lon, p, vn, val,
                                                             np.full(val.size, 2.5), weight=1.0))
        op = GlobalObsOperator(xyz, phys, slot, huber_delta=3.0, gross_wind_ms=gross)
        jo, metrics, cot = op.eval_cost_and_cotangent(phys)
        return jo, metrics["global_aircraft"]["n_accepted"], cot

    jo_g, n_g, cot_g = cost(good, UPPER_WIND_GROSS_MS)
    jo_b, n_b, cot_b = cost(good + bad, UPPER_WIND_GROSS_MS)
    assert (n_g, n_b) == (2, 2)
    assert jo_b == pytest.approx(jo_g)
    for k in ("u", "v"):
        np.testing.assert_allclose(cot_b[k], cot_g[k])
    jo_off, n_off, _ = cost(good + bad, 0.0)
    assert n_off == 4 and jo_off > jo_g
