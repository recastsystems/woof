"""icloud = 0 on the RRTMG 4/4 pair: WRF's "no cloud effect on radiation", on both arms.

THE BREAKAGE (3.0.19): a WRF namelist with icloud = 0 was refused with a paragraph about oracle cases. The legacy
preparation already carries WRF's icloud = 0 arms (no cloud fraction, no hydrometeor to the optics); the
RTE+RRTMGP arm now does the same after its cloud merges. Each arm radiates a cloudy column under icloud = 0
exactly as it radiates the same column with every hydrometeor removed, and not as the cloudy column.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
from test_rrtmg_legacy_wiring import START, env, profile  # noqa: F401,E402  (fixtures)

NAMES = ("rthratenlw", "rthratensw", "swdown", "glw", "olr")
CONDENSATE = ("qc", "qr", "qi", "qs", "qg")


#: One plausible radius per species (microns) in every variant, so both arms take the same radii in all three runs
#: and RTE+RRTMGP's plausibility gate sees no cloud-free zero.
RADII_UM = {"effc": 10.0, "effi": 30.0, "effs": 100.0}


def _variant(env, *, icloud, dry):
    state = SimpleNamespace(**vars(env.state))
    for name, value in RADII_UM.items():
        if getattr(env.state, name, None) is not None:
            setattr(state, name, cp.full_like(getattr(env.state, name), value))
    atmosphere = dict(env.atmosphere)
    if dry:
        for name in CONDENSATE:
            setattr(state, name, cp.zeros_like(getattr(env.state, name)))
        atmosphere["qc"], atmosphere["qi"] = state.qc, state.qi
    cfg = SimpleNamespace(**{**vars(env.cfg), "icloud": icloud, "cu_physics": 0, "aercu_opt": 0,
                             "dt": 60.0, "bl_pbl_physics": 1, "icloud_bl": 0, "cu_rad_feedback": False})
    return SimpleNamespace(state=state, atmosphere=atmosphere, fields=env.fields, cfg=cfg)


def _host(radiation, case):
    result = radiation(atmosphere=case.atmosphere, fields=case.fields, state=case.state, cfg=case.cfg)
    return {name: cp.asnumpy(getattr(result, name)) for name in NAMES}


def _arms(env):
    from woof.core.rrtmg_legacy import RRTMGLegacyRadiation
    from woof.core.rrtmgp import RRTMGPRadiation
    lat, lon = env.lat.reshape(env.ny, env.nx), env.lon.reshape(env.ny, env.nx)
    return {"rrtmg_legacy": lambda: RRTMGLegacyRadiation(START, lat, lon, p_top=env.p_top),
            "rte-rrtmgp": lambda: RRTMGPRadiation(START, cp.asarray(lat), cp.asarray(lon))}


@pytest.mark.gpu
@pytest.mark.parametrize("arm", ["rrtmg_legacy", "rte-rrtmgp"])
def test_no_cloud_effect_radiates_the_column_as_if_it_had_no_cloud(env, arm):  # noqa: F811
    make = _arms(env)[arm]
    clear = _host(make(), _variant(env, icloud=0, dry=False))
    dry = _host(make(), _variant(env, icloud=1, dry=True))
    cloudy = _host(make(), _variant(env, icloud=1, dry=False))
    for name in NAMES:
        assert np.isfinite(clear[name]).all(), name
        np.testing.assert_allclose(clear[name], dry[name], rtol=1e-6, atol=1e-6, err_msg=f"{arm} {name}")
    # The column is cloudy: with the cloud effect on, the ground gets less sunshine.
    assert not np.allclose(cloudy["swdown"], clear["swdown"]), arm
