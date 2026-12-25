"""Legacy RRTMG with its fast kernels gives the ordinary solver fluxes on whole columns, with no preferred sign.

THE BREAKAGE THIS PREVENTS: the fast shortwave (GPUWM_RRTMG_FAST, on in a plain run) took exp(-x) for every
transmission where WRF and the ordinary kernel take 1 - x + x*x/2 up to an optical depth of 0.06.  The sun at the
ground came out 0.004 W m-2 low on average, low in 87 columns of 100, and the closeness test beside it (half a
W m-2) could not see it.  The columns are those of the RTE+RRTMGP test: eight climates, clear and cloudy.
"""
from datetime import datetime
from types import SimpleNamespace

import dataclasses
import os

import numpy as np
import pytest

from conftest import requires_gpu
from test_rrtmgp_fast_columns_gpu import NX, NY, columns

cp = pytest.importorskip("cupy")
#: A plain run is fast from its first import.  In a process that began strict the two forms meet other clouds, and one
#: column in 2,048 lands beside the two-stream pole: 4.4 W/m2, where a process that began fast stays under 0.4.
pytestmark = [pytest.mark.gpu, requires_gpu,
              pytest.mark.skipif(os.environ.get("GPUWM_NUMERICS", "") != "fast",
                                 reason="runs in the battery's fast leg (tools/battery/fast_files.txt)")]


def fluxes(nz, p_top, hour):
    """Every array one legacy radiation call returns, by name, in float64."""
    from woof.config import RunConfig
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    a, surface, _cloud = columns(nz, p_top)
    p, t = a["p_interface"], a["temperature"]
    dz = 287.0 / 9.81 * t * (1.0 + 0.608 * a["qv"]) * cp.log(p[:-1] / p[1:])
    z = cp.zeros_like(p)
    z[1:] = cp.cumsum(dz, 0)
    none = cp.zeros_like(a["qc"])
    a = dict(a, qr=none, qs=none, qg=none, dz=dz.astype(cp.float32), z_interface=z)
    flat = lambda value: cp.full((NY, NX), value, cp.float32)
    surface = dict(surface, xland=flat(1.0), snow=flat(0.0), snowh=flat(0.0), xice=flat(0.0), lakemask=flat(0.0),
                   znt=flat(0.1))
    half = cp.full(nz, 0.5, cp.float32)
    state = SimpleNamespace(elapsed_seconds=0.0, p_top=p_top, fnm=half, fnp=half, nifa=None, nwfa=None,
                            alt=287.0 * t / a["pressure"], p=a["pressure"],
                            **{name: a[name] for name in ("qv", "qc", "qi", "qr", "qs", "qg")})
    default = {f.name: f.default if f.default is not dataclasses.MISSING else
               f.default_factory() if f.default_factory is not dataclasses.MISSING else None
               for f in dataclasses.fields(RunConfig)}
    cfg = SimpleNamespace(**{**default, "mp_physics": 1, "dt": 15.0, "radt": 3.0, "radt_minutes": 3.0, "nz": nz,
                             "ny": NY, "nx": NX, "p_top": p_top, "ra_physics": 4, "ra_rrtmg_variant": "legacy"})
    longitude = cp.asarray(np.broadcast_to(np.linspace(-170.0, -10.0, NX), (NY, NX)), cp.float32)
    radiation = RRTMGLegacyRadiation(datetime(2014, 6, 15, hour), flat(40.0), longitude, p_top=p_top)
    result, found = radiation(atmosphere=a, fields=surface, state=state, cfg=cfg), {}

    def walk(value):
        for name, item in (value.items() if isinstance(value, dict) else vars(value).items()):
            if isinstance(item, dict):
                walk(item)
            elif isinstance(item, cp.ndarray) and item.shape[-2:] == (NY, NX):
                found[name] = cp.asnumpy(item).astype(np.float64)
    walk(result)
    return found


@pytest.mark.parametrize("plus", [False, True], ids=["", "WOOF-ArWen+"])
@pytest.mark.parametrize("hour", [18, 13])
def test_the_fast_kernels_give_the_ordinary_fluxes(monkeypatch, hour, plus):
    """``plus``: a plain run's longwave, whose math library WOOF-ArWen+ takes in binary32."""
    from woof import numerics
    from woof.core import arwen_plus, rrtmg_lw
    now = [False]
    monkeypatch.setattr(arwen_plus, "on", lambda part, cfg=None: now[0] and part == "ARWEN_PLUS_RADIATION")

    def forget():
        rrtmg_lw._GPU_MODULE_FAST.clear()
        rrtmg_lw._GPU_KERNELS_FAST.clear()
        rrtmg_lw._gpu_kernel_fast_at.cache_clear()
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    for name in ("GPUWM_WRF_EXACT", "GPUWM_FWD_SPEED", "WOOF_FWD_SPEED_ALL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "0")
    ordinary = fluxes(50, 5000.0, hour)
    monkeypatch.setenv("GPUWM_RRTMG_FAST", "1")
    forget()
    now[0] = plus
    fast = fluxes(50, 5000.0, hour)
    now[0] = False
    forget()
    assert {"swdown", "swdnbc", "swuptc", "glw", "olr"} <= set(ordinary)
    lit = ordinary["swdown"] > 20.0
    assert 0.3 < lit.mean() and ordinary["swdown"].max() > 700.0
    assert (fast["swdown"] != ordinary["swdown"]).any(), "both runs were one form"
    wrong = []
    for name, value in ordinary.items():
        if value.ndim != 2 or value.std() == 0.0:
            continue
        d = fast[name] - value
        if name.startswith(("lw", "glw", "olr")):
            fine = np.abs(d).max() < 1.0e-2 and abs(d.mean()) < 1.0e-4
        else:
            # The two-stream solution has a pole where the sun angle meets a layer own angle: a column beside it
            # turns the last bit of its input into tenths of a W m-2, either way.  The middle nine tenths hold the shift.
            d = np.sort(d[lit])
            middle = d[len(d) // 20:-(len(d) // 20)]
            # One column in thousands differs by 2.2 W/m2 at 18 UTC: there the ordinary form is the wrong one.  Near a
            # layer's resonance it jumps by up to 1.65 W/m2 as the sun moves by a minute; the fast form by 0.02.
            fine = np.abs(d).max() < 2.5 and abs(middle.mean()) < 8.0e-4
        if not fine:
            wrong.append(f"{name}: mean {d.mean():+.2g}, largest {np.abs(d).max():.2g}")
    assert not wrong, "; ".join(wrong)
