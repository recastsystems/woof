"""One radiation answer, with the shared chunk workspace and without it.

A whole domain under ``woof run`` and every nested tree hand the RTE-RRTMGP
adapter a shared workspace; a tile does not.  The two branches made different
solver calls, and the longwave fluxes came out a last bit apart: on a 294 x 296
winter case 70,835 of 87,024 columns had another ``RTHRATLW`` after one step,
so a tiled forecast was not the whole-domain forecast.
"""
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import requires_gpu

cp = pytest.importorskip("cupy")
pytestmark = [pytest.mark.gpu, requires_gpu]

NZ, NY, NX = 49, 24, 40


def columns(seed=3):
    """Cloudy and clear columns that are all different, surface to 50 hPa."""
    rng = np.random.default_rng(seed)
    shape = (NZ, NY, NX)
    surface = 100000.0 - 9000.0 * rng.random((NY, NX))
    sigma = np.linspace(1.0, 0.0, NZ + 1)[:, None, None] ** 1.3
    plev = 5000.0 + sigma * (surface - 5000.0)
    play = np.sqrt(plev[:-1] * plev[1:])
    exner = (play / 100000.0) ** (287.0 / 1004.0)
    temperature = np.maximum(292.0 * exner ** 0.75, 208.0) + 6.0 * rng.standard_normal(shape)
    qv = 9.0e-3 * (play / 100000.0) ** 3 * rng.uniform(0.2, 1.0, shape)
    cloudy = rng.random((NY, NX)) < 0.5
    cloud = lambda low, high, peak: np.where(
        cloudy & (play > low) & (play < high), peak * rng.random(shape), 0.0)
    fields = dict(pressure=play, p_interface=plev, temperature=temperature,
                  theta=temperature / exner, exner=exner, qv=qv,
                  qc=cloud(6.0e4, 9.0e4, 4.0e-4), qi=cloud(2.0e4, 4.5e4, 1.0e-4))
    surface_fields = dict(tsk=temperature[0] + 3.0 * rng.standard_normal((NY, NX)),
                          albedo=rng.uniform(0.08, 0.7, (NY, NX)),
                          emiss=rng.uniform(0.9, 0.99, (NY, NX)))
    device = lambda group: {name: cp.asarray(value, cp.float32) for name, value in group.items()}
    return device(fields), device(surface_fields)


def words(value, prefix=""):
    """Every array the call returns, by name, as bytes."""
    found = {}
    for name, item in (value.items() if isinstance(value, dict) else vars(value).items()):
        if isinstance(item, dict):
            found.update(words(item, f"{prefix}{name}/"))
        elif isinstance(item, cp.ndarray):
            found[prefix + name] = cp.asnumpy(item)
    return found


def call(hour, chunk, *, workspace):
    from woof.core.model import SharedRRTMGPChunkWorkspace
    from woof.core.rrtmgp import RRTMGPRadiation
    atmosphere, fields = columns()
    radiation = RRTMGPRadiation(
        datetime(2014, 2, 15, hour), cp.full((NY, NX), 44.0, cp.float32),
        cp.asarray(np.broadcast_to(np.linspace(-92.0, -76.0, NX), (NY, NX)), cp.float32),
        column_chunk=chunk)
    if workspace:
        radiation.chunk_workspace = SharedRRTMGPChunkWorkspace(nz=NZ, column_chunk=chunk, p_top=5000.0)
    state = SimpleNamespace(elapsed_seconds=0.0, p_top=5000.0, qc=atmosphere["qc"],
                            qr=cp.zeros_like(atmosphere["qc"]))
    cfg = SimpleNamespace(mp_physics=1, dt=15.0, radt=3.0, radt_minutes=3.0)
    return words(radiation(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg))


@pytest.mark.parametrize("hour", [0, 13, 18], ids=["night", "sunrise", "day"])
@pytest.mark.parametrize("chunk", [NX * NY, 311], ids=["one-chunk", "ragged-chunks"])
def test_the_workspace_does_not_change_one_word(hour, chunk):
    whole = call(hour, NX * NY, workspace=False)
    tile = call(hour, chunk, workspace=True)
    assert set(whole) == set(tile) and {"rthratenlw", "rthratensw"} <= set(whole)
    assert np.ptp(whole["rthratenlw"]) > 0
    assert bool(whole["rthratensw"].any()) is (hour != 0)
    differ = {name: int((whole[name] != tile[name]).sum()) for name in whole
              if whole[name].tobytes() != tile[name].tobytes()}
    assert not differ
