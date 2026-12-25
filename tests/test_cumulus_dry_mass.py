"""The water a cumulus scheme rains is the water its tendencies take out of the model's column (finding WB4).

THE BREAKAGE THIS PREVENTS (2026-12-21): Kain-Fritsch, the default on grids of 4 km and coarser, weighs its layers with
the moist air's mass, rho*dz with rho = rho_dry*(1+qv), and the engine adds its water tendencies to mixing ratios on dry
mass.  The column lost 1.1 % less water than it rained (real columns at 4, 12 and 30 km): 0.2 mm of water made from
nothing in 20 mm of convective rain.  New Tiedtke had the same gap and lost it in 2.9.0.
"""
from __future__ import annotations

import numpy as np
import pytest

from conftest import requires_gpu
from woof import correct_mode

# One tropical sea column of the GFS analysis of 22 December 2022, the lowest 45 levels of a 55-level hex mesh.
FACE = """0 46.9 106.2 178.4 263.8 363.0 476.4 604.5 747.8 906.6 1081.6 1273.1 1481.6 1707.6 1951.6 2213.9 2495.2 2795.7
3116.1 3456.7 3818.1 4200.7 4604.9 5031.2 5480.2 5952.2 6447.7 6967.2 7511.2 8080.0 8674.3 9294.4 9940.8 10614.0 11314.4
12042.6 12798.9 13583.8 14397.8 15241.4 16115.0 17019.1 17945.5 18872.7 19800.0 20727.3"""
TEMPERATURE = """299.59 299.24 298.64 297.9 297.03 296.07 294.99 294.22 293.44 292.69 291.82 290.87 289.97 289.18 288.14
286.51 284.75 282.84 280.83 278.74 276.25 273.51 271.45 269.26 266.96 264.57 262.02 259.25 256.0 252.14 247.67 242.76
237.51 231.92 226.3 220.26 213.47 206.17 201.05 196.43 191.81 194.76 197.9 201.76 205.89"""
VAPOUR = """17.5387 17.2804 17.2386 17.2023 17.1313 17.0295 16.8313 15.8395 14.9217 14.1616 13.5147 12.8426 11.9302
10.7204 9.6936 9.2268 8.676 7.9799 7.4404 7.0564 6.7584 6.4119 5.7943 5.1561 4.4918 3.7624 3.0936 2.6728 2.1727 1.6243
1.1081 0.7074 0.4083 0.2196 0.1182 0.0591 0.0319 0.0156 0.0084 0.0045 0.003 0.0028 0.0022 0.0025 0.0023"""
SURFACE_PRESSURE = 100980.1
NZ, NY, NX = 45, 2, 4


def _sounding():
    face, t, qv = (np.array(text.split(), dtype=np.float64) for text in (FACE, TEMPERATURE, VAPOUR))
    qv = qv * 1.0e-3
    p_face = np.empty(NZ + 1)
    p_face[0] = SURFACE_PRESSURE
    for k in range(NZ):
        p_face[k + 1] = p_face[k] * np.exp(-9.81 * (face[k + 1] - face[k]) / (287.0 * t[k] * (1 + 0.608 * qv[k])))
    p = np.sqrt(p_face[1:] * p_face[:-1])
    rho_dry = p / (287.0 * t * (1 + 1.608 * qv))
    return dict(face=face, t=t, p=p, p_face=p_face, qv=qv, rho_dry=rho_dry, exner=(p / 1e5) ** (287.0 / 1004.5))


def _call(cu_physics: int, dry_mass: bool):
    import cupy as cp
    from woof.config import RunConfig, validate_run_config
    from woof.core.physics import initialize_physics
    from woof.core.state import DomainState
    s = _sounding()
    cfg = validate_run_config(RunConfig(
        nx=NX, ny=NY, nz=NZ, dx=12000.0, dy=12000.0, ztop=20000.0, run_seconds=0.0, moist=True, dt=60.0,
        cu_physics=cu_physics, cudt_minutes=5.0, mp_physics=8, cumulus_dry_mass_coupling=dry_mass))
    state = DomainState(cfg)
    driver = initialize_physics(state, cfg, xland=np.full((NY, NX), 2.0, np.float32), glw=0.0)

    def field(column):
        return cp.ascontiguousarray(cp.broadcast_to(
            cp.asarray(column, dtype=cp.float32)[:, None, None], (len(column), NY, NX)))

    zero = np.zeros(NZ)
    atmosphere = dict(u=field(zero + 5.0), v=field(zero), temperature=field(s["t"]), theta=field(s["t"] / s["exner"]),
                      qv=field(s["qv"]), qc=field(zero), qi=field(zero), rho=field(s["rho_dry"] * (1 + s["qv"])),
                      pressure=field(s["p"]), exner=field(s["exner"]), p_interface=field(s["p_face"]),
                      dz=field(np.diff(s["face"])), z_interface=field(s["face"]))
    # The trigger's running-mean ascent, 0.17 m/s at its peak, as an hour of steady ascent leaves it.
    scheme = driver.cumulus_callable
    scheme.ensure_trigger_history(state)
    scheme._history_time = float(state.elapsed_seconds)
    scheme.w0avg[...] = field(0.17 * np.sin(np.pi * np.clip(0.5 * (s["face"][1:] + s["face"][:-1]) / 9000.0, 0, 1)))
    driver._run_cumulus(atmosphere, state, cfg)
    dry = (s["rho_dry"] * np.diff(s["face"]))[:, None, None]
    lost = -sum((cp.asnumpy(driver.cu_rates[name]).astype(np.float64) * dry).sum(axis=0)
                for name in ("rqvcuten", "rqccuten", "rqicuten", "rqrcuten", "rqscuten"))
    rain = cp.asnumpy(driver.cu_pratec).astype(np.float64)
    assert np.all(rain > 1.0 / 3600.0), f"the sounding must rain: {rain * 3600} mm/h"
    return lost / rain, rain, cp.asnumpy(driver.cu_rates["rthcuten"])


@requires_gpu
@pytest.mark.gpu
def test_kain_fritsch_rains_what_it_takes_out_of_the_column():
    if not correct_mode.CORRECT_KEYS_DEFAULT:
        pytest.skip("a strict process keeps WRF's arithmetic")
    corrected, rain, heat = _call(1, True)
    np.testing.assert_allclose(corrected, 1.0, atol=2.0e-4)
    matched, rain_matched, heat_matched = _call(1, False)
    assert np.all(matched < 0.995), "WRF's arithmetic makes water; if it no longer does, retire the key"
    np.testing.assert_array_equal(rain, rain_matched)
    np.testing.assert_array_equal(heat, heat_matched)


def test_every_scheme_the_driver_scales_is_a_carrier():
    finding = next(row for row in correct_mode.CORRECTIONS if row.finding == "WB4")
    scaled = correct_mode.CUMULUS_DRY_MASS_POWER
    assert finding.keys == ("ntiedtke_dry_mass_coupling", "cumulus_dry_mass_coupling", "cumulus_rain_ends_with_hold",
                            "shallow_dry_mass_coupling")
    assert dict(finding.carriers) == {"cu_physics": (16, *scaled, 7, 6, 14, 94, 95, 96, 99), "shcu_physics": (2, 3, 4)}
    assert correct_mode.KEY_SCOPE["cumulus_dry_mass_coupling"] == ("cu_physics", (*scaled, 7, 6, 14, 94, 95, 96))
    assert correct_mode.KEY_SCOPE["shallow_dry_mass_coupling"] == ("shcu_physics", (2, 3, 4))
    assert scaled[1] == 1 and 16 not in scaled and 6 not in scaled      # both Tiedtkes' adapters scale their own
