"""Fast CAM shortwave agrees with native arithmetic at every sun angle (3.0.18).

``raddedmx`` divides a layer's direct-beam terms by 1 - (lm mu)**2; tests/test_cam_resonant_layer.py
says why REAL32 could not carry that through zero.  One overcast column is run under 32,768 sun angles,
so that some of its layers meet the zero divisor whatever the card rounds.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from conftest import requires_gpu

TREE = Path(__file__).resolve().parents[1]
_SWEEP = r"""
import os, sys; sys.path.insert(0, 'tests')
from woof import numerics; numerics._mode = os.environ['GPUWM_NUMERICS']
from test_cam_resonant_layer_gpu import _sweep
_sweep(sys.argv[1])
"""
NY, NX, NZ = 64, 512, 36


def _sweep(out):
    """One overcast column under 32,768 sun angles, through the production radiation object."""
    from datetime import datetime
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.cam3 import Cam3Radiation
    from woof.core.cam3_memory import CAM_FIELDS_3D
    edge = np.linspace(1., 0., NZ + 1) ** 1.2
    pw = (5000. + edge * 92500.).astype(np.float32)
    p = (.5 * (pw[1:] + pw[:-1])).astype(np.float32)
    t = np.maximum(300. * (p / 97500.) ** .19, 205.).astype(np.float32)
    qv = (.016 * (p / 97500.) ** 3.5).astype(np.float32)
    rho = p / (287. * t * (1. + .608 * qv))
    dz = (pw[:-1] - pw[1:]) / (rho * 9.81)
    qc = np.where((p > 70000.) & (p < 92000.), 2e-4, 0.)
    qi = np.where((p > 25000.) & (p < 45000.), 3e-5, 0.)
    column = lambda v: cp.asarray(np.broadcast_to(np.asarray(v, np.float32)[:, None, None], (len(v), NY, NX)).copy())
    plane = lambda v: cp.full((NY, NX), v, cp.float32)

    class Fields(dict):
        def __missing__(self, name):
            self[name] = cp.zeros((NZ, NY, NX) if name in CAM_FIELDS_3D else (NY, NX), cp.float32)
            return self[name]
    fields = Fields(tsk=plane(301.), emiss=plane(.95), albedo=plane(.12), xland=plane(1.), snow=plane(0.),
                    xice=plane(0.))
    latitude = np.linspace(-32., -20., NY, dtype=np.float32)[:, None].repeat(NX, 1)
    longitude = np.linspace(-110., -50., NX, dtype=np.float32)[None].repeat(NY, 0)
    radiation = Cam3Radiation(datetime(2026, 12, 12, 12), latitude, longitude, longwave=False,
                              table_root=os.environ["WOOF_CAM_TABLE_ROOT"])
    state = SimpleNamespace(elapsed_seconds=10800., znu=column(edge[:-1])[:, 0, 0], p_top=5000.,
                            qc=column(qc), qi=column(qi), qr=column(0. * p), qs=column(0. * p), qg=column(0. * p))
    cfg = SimpleNamespace(radt=9., radt_minutes=9., mp_physics=5, dt=36., bl_pbl_physics=1, icloud_bl=0,
                          shcu_physics=0, sf_surface_physics=2, cam_abs_freq_s=21600.,
                          use_adaptive_time_step=False, ra_call_offset=0)
    atmosphere = dict(temperature=column(t), pressure=column(p), p_interface=column(pw), qv=column(qv),
                      exner=column((p / 1e5) ** (2. / 7.)), rho=column(rho), dz=column(dz),
                      z_interface=column(np.concatenate([[0.], np.cumsum(dz)])))
    result = radiation(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)
    np.savez(out, heating=cp.asnumpy(result.rthratensw),
             **{n: cp.asnumpy(result.boundary_fluxes[n]) for n in ("swdnb", "swdnbc", "swupt", "swdnt")})


@requires_gpu
def test_no_sun_angle_hands_a_column_more_light_than_native_arithmetic_does(tmp_path):
    """Fails on 3.0.17 twice over: some of these sun angles put a layer on the zero divisor, and the
    cloud took near-infrared optics that native WRF does not give it (``_native_cloud_bands``)."""
    root = Path(os.environ.get("WOOF_CAM_TABLE_ROOT", Path.home() / ".woof/tables/cam3"))
    if not (root / "CAM_ABS_DATA").is_file():
        pytest.skip("the staged CAM tables are required")
    got = {}
    for mode in ("fast", "strict"):
        # The staged Rust libraries are named by GPUWM_ variables too; only the numerics switches go.
        env = {k: v for k, v in os.environ.items() if k not in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT")}
        env.update(GPUWM_NUMERICS=mode, WOOF_CAM_TABLE_ROOT=str(root))
        run = subprocess.run([sys.executable, "-c", _SWEEP, str(tmp_path / f"{mode}.npz")], cwd=TREE, env=env,
                             capture_output=True, text=True)
        assert run.returncode == 0, run.stderr[-3000:]
        got[mode] = np.load(tmp_path / f"{mode}.npz")
    assert got["strict"]["swdnb"].max() > 100. and (got["strict"]["swdnt"] > 50.).mean() > .5
    for name in ("swdnb", "swdnbc", "swupt"):
        worst = np.abs(got["fast"][name].astype(np.float64) - got["strict"][name]).max()
        print(name, "max |fast - strict|, W m-2:", worst)
        assert worst < 1., (name, worst)
    heating = np.abs(got["fast"]["heating"].astype(np.float64) - got["strict"]["heating"]).max() * 86400.
    print("heating, K per day:", heating)
    assert heating < 1., heating
