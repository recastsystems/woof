"""The global engine's static background at the driver's own settings (59 levels, 2562 points / 500 km, 6400 points /
150 km): its temperature spread at every height, wind across a pole, and no steps between neighbouring cells."""
import math

import numpy as np
import pytest

import woof_rda.engines.global_4dvar.balanced_hybrid_b as B
from woof_rda.engines.global_4dvar.physics_calibration import calibrated_multiscale_b_sigmas

# mean pressure of the 59 model levels, hPa
P_HPA = [983.9, 981.7, 979.2, 976.4, 973.2, 969.6, 965.6, 961.1, 956, 950.3, 944, 936.8, 928.9, 920, 910.2, 899.3,
    887.3, 874, 859.4, 843.5, 826.1, 807.3, 786.9, 765.1, 741.8, 717, 690.9, 663.5, 634.9, 605.3, 575, 544, 512.7,
    481.2, 449.8, 418.8, 388.3, 358.6, 329.8, 302.2, 275.9, 250.9, 227.4, 205.3, 184.4, 164.7, 146.3, 129.3, 113.6,
    99.28, 86.33, 74.76, 64.47, 55.36, 47.29, 40.13, 33.77, 28.12, 23.13]
SCALES = {"syn": (2562, 500.0, 4.0, 0.65, 0.75, 0.65), "meso": (6400, 150.0, 3.0, 0.35, 0.55, 0.45)}


@pytest.fixture(scope="module")
def parts():
    lat = np.deg2rad(np.r_[np.linspace(85.0, 89.9, 40), np.full(400, 45.0)])
    lon = np.deg2rad(np.r_[np.linspace(0.0, 340.0, 40), np.arange(400) * 0.09])          # 400 cells in a row, 7 km apart
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    out = {}
    for name, (nodes, km, levels, weight, tie, tie_ps) in SCALES.items():
        cfg = B.StaticBConfig(n_nodes=nodes, length_km=km, L_v=levels, geo_balance_strength=tie, ps_balance_alpha=tie_ps,
                              **calibrated_multiscale_b_sigmas()[name])
        out[name] = (weight, B.BalancedSphericalB(xyz, len(P_HPA), cfg=cfg, p_ref_pa=np.asarray(P_HPA) * 100.0))
    return xyz, out


def test_temperature_spread_stays_below_what_radiosondes_show(parts):
    # radiosonde less 6 h forecast, the report's own error included, is 0.8 to 1.8 K below 300 hPa
    _, out = parts
    var = 0.0
    for weight, b in out.values():
        size = np.sqrt(np.asarray((b.P_interp[40:] @ b.W_smooth).power(2).sum(axis=1)).mean())
        f45 = np.interp(45.0, np.rad2deg(b.node_lat[::-1]), b.f_eff[::-1])
        tied = b.cfg.sigma_psi * f45 * np.linalg.norm(b.D_thermo @ b.L_v, axis=1)
        var = var + weight * size**2 * (tied**2 + b.cfg.sigma_T_u**2)
    assert np.sqrt(var).max() < 1.2


@pytest.mark.parametrize("name", list(SCALES))
def test_even_wind_across_the_pole_keeps_its_direction(parts, name):
    xyz, out = parts
    _, b = out[name]
    axis = np.array([0.0, 1.0, 0.0])
    v = np.zeros(b.control_size)
    v[b.slices["psi"]] = np.tile(b.node_xyz @ axis, (b.n_levels, 1)).ravel()              # turning about an axis in the equator
    dx = b.forward(v)
    u, w = dx["u"][20, :40], dx["v"][20, :40]
    lon = np.arctan2(xyz[:40, 1], xyz[:40, 0])
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    north = np.stack([-xyz[:40, 2] * np.cos(lon), -xyz[:40, 2] * np.sin(lon), np.hypot(xyz[:40, 0], xyz[:40, 1])], -1)
    arrows = u[:, None] * east + w[:, None] * north
    want = np.cross(axis, xyz[:40])
    want *= (arrows * want).sum() / (want * want).sum()
    assert np.linalg.norm(arrows - want, axis=1).max() < 0.03 * np.linalg.norm(want, axis=1).mean()


@pytest.mark.parametrize("name", list(SCALES))
def test_no_step_between_neighbouring_cells(parts, name):
    _, out = parts
    _, b = out[name]
    v = np.random.default_rng(1).normal(size=b.control_size)
    q = b.forward(v)["qv"][:, 40:]
    step = np.abs(np.diff(q, axis=1)).max()
    # a smooth field of this reach changes by 7 km / (1.41 * length) of its size from cell to cell; 5 of those at most
    assert step < 5.0 * 7.1 / (math.sqrt(2.0) * b.cfg.length_km) * q.std()
