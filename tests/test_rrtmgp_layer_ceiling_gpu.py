"""RRTMGP columns deeper than 128 layers, on a card (gpuwm 3.0.7).

Up to 3.0.6 every RRTMGP door refused more than 128 layers including the
above-model column, so 127 model levels under a 30 km top (127 + WRF's
4-hPa layers above it) could not run.  The only kernel with fixed
per-layer storage is the stand-alone Planck-source kernel
(``pfrac[128]``); the default route derives the sources in the solver
from a rolling window and compiles its column arrays to the run's layer
count.  What bounds the default route now is the kernels' 32-bit
(column, level, g-point) indices.
"""
import numpy as np
import pytest

from conftest import requires_gpu
from woof.core import rrtmgp


def _profile(nlay, ncol=4):
    """Bottom-first column; layer 0 the same at every depth."""
    import cupy as cp
    tables = rrtmgp.load_gas_tables("lw")
    pmax = float(np.max(tables.press_ref)) * 0.9
    pmin = float(np.min(tables.press_ref)) * 4.0
    plev = np.geomspace(100_000.0, pmin, nlay + 1)
    plev[1] = 95_000.0                       # fixes layer 0 at every depth
    plev = np.tile(plev, (ncol, 1)).astype(np.float32)
    play = np.sqrt(plev[:, :-1] * plev[:, 1:]).astype(np.float32)
    assert play.max() < pmax
    tlev = np.clip(288.0 - 6.5e-3 * 7000.0 * np.log(100_000.0 / plev), 200.0, 320.0)
    tlev = tlev.astype(np.float32)
    tlay = (0.5 * (tlev[:, :-1] + tlev[:, 1:])).astype(np.float32)
    vmr = np.zeros((ncol, nlay, tables.ngas + 1), dtype=np.float32)
    h2o = tables.gas_index["h2o"]
    vmr[:, :, h2o] = 1.0e-3
    tsfc = np.full((ncol,), 290.0, dtype=np.float32)
    dev = {name: cp.asarray(value) for name, value in dict(
        play=play, plev=plev, tlay=tlay, tlev=tlev, vmr=vmr, tsfc=tsfc).items()}
    metadata = rrtmgp._interpolation_metadata(tables, dev["play"], dev["tlay"], validate=False)
    planck = rrtmgp.PlanckInputs(tables=tables, play=dev["play"], plev=dev["plev"],
                                 tlay=dev["tlay"], tlev=dev["tlev"], tsfc=dev["tsfc"],
                                 vmr=dev["vmr"], metadata=metadata)
    return tables, planck


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("nlay", (129, 160, 400))
def test_default_lw_route_runs_deeper_than_128_layers(nlay):
    """A transparent column carries the surface emission to the top unchanged.

    With zero optical depth every level's upward flux is the surface's, and
    the surface source depends only on the lowest layer, which is the same
    at every depth here: so the deep column's fluxes must be word for word
    the 64-layer column's.  Up to 3.0.6 the 129- and 400-layer calls
    refused.
    """
    cp = pytest.importorskip("cupy")
    tables, shallow_inputs = _profile(64)
    emis = cp.ones((4, tables.ngpt), dtype=cp.float32)
    shallow = rrtmgp._lw_rte(cp.zeros((4, 64, tables.ngpt), dtype=cp.float32),
                             None, None, None, emis, top_at_1=False, out=None,
                             incident_out=None, planck=shallow_inputs)
    _, deep_inputs = _profile(nlay)
    deep = rrtmgp._lw_rte(cp.zeros((4, nlay, tables.ngpt), dtype=cp.float32),
                          None, None, None, emis, top_at_1=False, out=None,
                          incident_out=None, planck=deep_inputs)
    up_shallow = cp.asnumpy(shallow.flux_up)
    up_deep = cp.asnumpy(deep.flux_up)
    assert up_deep.shape == (4, nlay + 1)
    assert np.isfinite(up_deep).all() and (up_deep > 100.0).all()
    assert np.array_equal(up_deep[:, :1], up_shallow[:, :1])
    assert np.array_equal(up_deep[:, -1], up_shallow[:, -1])
    assert float(np.abs(cp.asnumpy(deep.flux_dn)).max()) == 0.0


@pytest.mark.gpu
@requires_gpu
def test_standalone_planck_route_still_refuses_past_its_array():
    cp = pytest.importorskip("cupy")
    tables, planck = _profile(129, ncol=1)
    with pytest.raises(ValueError, match=r"128 layers.*pfrac"):
        rrtmgp.planck_sources(tables, planck.play, planck.plev, planck.tlay,
                              planck.tlev, planck.tsfc, planck.vmr)


@pytest.mark.gpu
@requires_gpu
def test_the_radiation_door_runs_a_145_layer_default_route_column(monkeypatch):
    """The whole default-route adapter call at the depth woof hex runs.

    120 model levels under a 100 hPa top carry 25 of WRF's 4-hPa longwave
    layers above the model, 145 in all: the column the hex tempo_edmf fold
    built.  This goes through ``RRTMGPRadiation.__call__`` (its door
    checks, gas optics, MCICA, both solvers and the flux mapping) on the
    shared chunk workspace production uses, where the tests above call the
    longwave solver alone.  Up to 3.0.7 the resolved vertical preflight
    refused this column before it reached here.
    """
    from datetime import datetime
    from types import SimpleNamespace
    import cupy as cp
    from woof.core.model import SharedRRTMGPChunkWorkspace

    nz, ny, nx, p_top = 120, 2, 2, 10000.0
    lw_upper, sw_upper = rrtmgp.rrtmgp_above_model_layer_counts(p_top)
    assert (nz + lw_upper, nz + sw_upper) == (145, 121)
    plev_col = np.geomspace(100000.0, p_top, nz + 1)
    play_col = np.sqrt(plev_col[:-1] * plev_col[1:])
    shape = (nz, ny, nx)

    def expand(value):
        return cp.asarray(np.broadcast_to(
            value[:, None, None], (value.size, ny, nx)).copy(), cp.float32)

    cloud = np.zeros(nz)
    cloud[30:40] = 2.0e-4                    # one liquid deck mid-column
    atmosphere = {
        "pressure": expand(play_col),
        "p_interface": expand(plev_col),
        "temperature": expand(np.linspace(292.0, 215.0, nz)),
        "exner": expand((play_col / 100000.0) ** (287.0 / 1004.0)),
        "qv": expand(np.geomspace(8.0e-3, 2.0e-6, nz)),
        "qc": expand(cloud),
        "qi": cp.zeros(shape, cp.float32),
    }
    fields = {
        "tsk": cp.full((ny, nx), 288.0, cp.float32),
        "albedo": cp.full((ny, nx), 0.18, cp.float32),
        "emiss": cp.full((ny, nx), 0.96, cp.float32),
    }
    state = SimpleNamespace(
        elapsed_seconds=0.0, p_top=p_top,
        qc=atmosphere["qc"], qr=cp.zeros(shape, cp.float32))
    cfg = SimpleNamespace(mp_physics=1, dt=60.0, radt=12.0, radt_minutes=12.0)
    radiation = rrtmgp.RRTMGPRadiation(
        datetime(2024, 5, 6, 18), cp.full((ny, nx), 35.0),
        cp.full((ny, nx), -97.5), column_chunk=ny * nx,
        trace_gas_overrides={"co2": 420.0e-6})
    radiation.chunk_workspace = SharedRRTMGPChunkWorkspace(
        nz=nz, column_chunk=ny * nx, p_top=p_top)
    assert not radiation.staged_solvers

    observed = []
    original_gas = rrtmgp._gas_optics

    def gas_spy(tables, play, *args, **kwargs):
        observed.append((tables.kind, tuple(play.shape)))
        return original_gas(tables, play, *args, **kwargs)

    monkeypatch.setattr(rrtmgp, "_gas_optics", gas_spy)
    result = radiation(atmosphere=atmosphere, fields=fields, state=state, cfg=cfg)

    assert observed == [("lw", (ny * nx, 145)), ("sw", (ny * nx, 121))]
    assert result.rthratenlw.shape == result.rthratensw.shape == shape
    lw = cp.asnumpy(result.rthratenlw)
    sw = cp.asnumpy(result.rthratensw)
    assert np.isfinite(lw).all() and np.isfinite(sw).all()
    # Longwave cools the troposphere and the afternoon sun heats it: the
    # deep column carries real radiation, not zeros or stale words.
    assert float(np.mean(lw[:30])) < 0.0
    assert float(np.mean(sw[:30])) > 0.0
