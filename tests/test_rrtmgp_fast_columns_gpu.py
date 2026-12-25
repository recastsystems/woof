"""RRTMGP's fused fast kernels give the ordinary solver's fluxes and heating on whole columns.

THE BREAKAGE THIS PREVENTS
--------------------------
``rrtmgp_fused_lw_pair`` (GPUWM_RRTMG_FAST, on in a plain run) took each layer's own Planck
fraction at the layer's edges where RTE+RRTMGP and the ordinary ``rrtmgp_lw_noscat_pair`` take the
geometric mean of the two layers that meet there; it kept the clear-sky terms of cloudy layers in
16-bit floats, and it marked cloudy layers in one 64-bit word, so a cloud above layer 64 was lost
from the clear-sky answer.  Every longwave heating rate moved the same way in every column (0.005 K
a day on average in the lowest layer) and clear-sky outgoing longwave moved by up to 0.7 W m-2.
No test ran the two forms on the same columns.

The columns cover eight climates, clear and cloudy, day and night, and a grid of more than 64
layers with cloud above layer 64.  Beside the size of a difference its mean is held: rounding has
no preferred sign over 2,048 columns, a dropped term does.  Heating is held as the power a layer
absorbs, because a thin top layer turns the last bit of a 1,271 W m-2 flux into a visible K a day.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

NY, NX = 32, 64
#: Surface temperature (K), lapse rate (K/km), tropopause temperature (K), surface humidity.
CLIMATES = ((302.0, 6.3, 196.0, 0.80), (295.0, 6.5, 212.0, 0.70), (274.0, 6.2, 215.0, 0.70),
            (246.0, 4.5, 218.0, 0.70), (308.0, 8.0, 210.0, 0.15), (288.0, 6.0, 214.0, 0.85),
            (283.0, 7.0, 206.0, 0.40), (260.0, 5.5, 214.0, 0.60))


def columns(nz, p_top, seed=3):
    """Smooth columns in eight climates; every second row is cloudy, in liquid, ice and both."""
    rng = np.random.default_rng(seed)
    climate = np.array(CLIMATES)[np.arange(NX) // (NX // 8)]
    t_sfc, lapse, t_trop, humid = (np.broadcast_to(climate[:, j], (NY, NX)) for j in range(4))
    p_sfc = 1.0e5 - 1.5e4 * np.isin(t_sfc, (283.0, 260.0)) - 2000.0 * rng.random((NY, NX))
    sigma = np.linspace(1.0, 0.0, nz + 1)[:, None, None] ** 1.3
    plev = p_top + sigma * (p_sfc - p_top)
    play = np.sqrt(plev[:-1] * plev[1:])
    exner = (play / 1.0e5) ** (287.0 / 1004.0)
    z = -7.6 * np.log(play / p_sfc)
    t = np.maximum(t_sfc - lapse * z, t_trop) + 1.5 * np.maximum(z - 17.0, 0.0)
    t = t + np.sin(z / 2.0 + 6.28 * rng.random((NY, NX)))
    es = 611.2 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    qv = np.clip(humid * np.exp(-z / 8.0) * 0.622 * es / np.maximum(play - es, 1.0), 3.0e-6, None)
    cloudy = np.broadcast_to(np.arange(NY)[:, None] % 2 == 1, (NY, NX))
    top = rng.uniform(3.0 * p_top, 8.5e4, (NY, NX))
    inside = cloudy & (play > top) & (play < top + rng.uniform(5.0e3, 4.0e4, (NY, NX)))
    peak = 10.0 ** rng.uniform(-6.0, -3.2, (NY, NX))
    qc = np.where(inside & (t > 253.0), peak, 0.0)
    qi = np.where(inside & (t <= 263.0), 0.3 * peak, 0.0)
    device = lambda **kw: {n: cp.asarray(np.ascontiguousarray(v), cp.float32) for n, v in kw.items()}
    atmosphere = device(pressure=play, p_interface=plev, temperature=t, theta=t / exner, exner=exner,
                        qv=qv, qc=qc, qi=qi)
    surface = device(tsk=t[0] + rng.uniform(-3.0, 12.0, (NY, NX)),
                     albedo=rng.uniform(0.08, 0.7, (NY, NX)), emiss=rng.uniform(0.9, 0.99, (NY, NX)))
    return atmosphere, surface, (qc + qi) > 0.0


def fluxes(nz, p_top, hour):
    """Every array one radiation call returns, by name, in float64."""
    from woof.core.rrtmgp import RRTMGPRadiation
    atmosphere, surface, _cloud = columns(nz, p_top)
    radiation = RRTMGPRadiation(datetime(2014, 6, 15, hour), cp.full((NY, NX), 40.0, cp.float32),
                                cp.full((NY, NX), -90.0, cp.float32), column_chunk=NX * NY)
    state = SimpleNamespace(elapsed_seconds=0.0, p_top=p_top, qc=atmosphere["qc"],
                            qr=cp.zeros_like(atmosphere["qc"]))
    cfg = SimpleNamespace(mp_physics=1, dt=15.0, radt=3.0, radt_minutes=3.0)
    result, found = radiation(atmosphere=atmosphere, fields=surface, state=state, cfg=cfg), {}

    def walk(value):
        for name, item in (value.items() if isinstance(value, dict) else vars(value).items()):
            if isinstance(item, dict):
                walk(item)
            elif isinstance(item, cp.ndarray) and item.shape[-2:] == (NY, NX):
                found[name] = cp.asnumpy(item).astype(np.float64)
    walk(result)
    return found


@pytest.mark.parametrize("nz,p_top,hour", [(50, 5000.0, 18), (50, 5000.0, 6), (80, 2000.0, 18)],
                         ids=["day", "night", "80-layers"])
def test_the_fused_kernels_give_the_ordinary_fluxes(monkeypatch, nz, p_top, hour):
    from woof import numerics
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL"):
        monkeypatch.delenv(name, raising=False)
    atmosphere, _surface, cloud = columns(nz, p_top)
    p = cp.asnumpy(atmosphere["p_interface"]).astype(np.float64)
    absorbs = (p[:-1] - p[1:]) * cp.asnumpy(atmosphere["exner"]) * 1004.0 / 9.81
    assert cloud.any(0).any() and not cloud.any(0).all()
    assert nz <= 64 or cloud[64:].any(), "no cloud above layer 64"
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    ordinary = fluxes(nz, p_top, hour)
    from woof.core import rrtmgp
    rrtmgp.reset_fused_path_counters()
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    fast = fluxes(nz, p_top, hour)
    counts = rrtmgp.fused_path_counters()
    assert counts["fused_lw_launches"] and bool(counts["fused_sw_launches"]) is (hour == 18)
    assert {"rthratenlw", "rthratensw", "glw", "olr", "lwuptc", "swuptc"} <= set(ordinary)
    assert any((fast[name] != ordinary[name]).any() for name in ordinary), "both runs were one form"
    wrong = []
    for name, value in ordinary.items():
        d = fast[name] - value
        if name.startswith("rthraten"):          # what each layer absorbs, W m-2
            d *= absorbs
            shift, rms = np.abs(d.mean((1, 2))).max(), np.sqrt((d ** 2).mean((1, 2))).max()
            if shift > 1.0e-3 or rms > 5.0e-3:
                wrong.append(f"{name}: mean shift {shift:.2g}, rms {rms:.2g} W m-2 in one layer")
        elif abs(d.mean()) > 1.0e-3 or np.abs(d).max() > 1.0e-2:
            wrong.append(f"{name}: mean {d.mean():+.2g}, largest {np.abs(d).max():.2g}")
    assert not wrong, "; ".join(wrong)
