"""An outgoing wave leaves the surge model through its open edge instead of coming back upside down."""
import numpy as np
import pytest
from conftest import requires_gpu

STATE = np.dtype([("h", "<f8"), ("x", "<f4"), ("y", "<f4")])
DEPTH, HEIGHT, G = 50., .1, 9.80665


def solver(nx, ny, dx):
    import cupy as cp
    from woof.ocean.interface import AtmosphereForcing, Bathymetry, OceanGrid
    from woof.ocean.surge import create_solver
    plane = lambda v: cp.full((ny, nx), v, dtype=cp.float32)
    zero, one = plane(0), plane(1)
    model = create_solver(OceanGrid(nx, ny, dx, dx, zero, zero, one, zero),
                          Bathymetry(plane(-DEPTH), plane(DEPTH), one, zero, "test datum", "flat sea"),
                          config=dict(boundary_mask=3, manning=0., max_velocity=1., max_surface_rise=1.))
    model.set_forcing(AtmosphereForcing(zero, zero, plane(101325), zero, zero, zero, one, 0.))
    return model


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("side", (1, -1))
def test_a_wave_that_reaches_the_open_edge_does_not_come_back(side):
    import cupy as cp
    nx, ny, dx = 400, 3, 2000.
    model = solver(nx, ny, dx)
    speed = np.sqrt(G*DEPTH)
    wave = HEIGHT*np.exp(-((np.arange(nx)-nx/2)/12.)**2)
    start = np.zeros((ny, nx), STATE)
    start["h"], start["x"] = DEPTH+wave, side*speed*wave
    model._state[0][...] = cp.asarray(start.reshape(-1).view(np.uint8))
    for _ in range(60):                                  # one and a half times the way to the edge
        model.step(1.5*(nx/2)*dx/speed/60)
    left = model.outputs.eta.get()
    assert model.diagnostics.get().tolist() == [0, 0, 0, 0]
    # before the repair a quarter of the crest came back as a trough: -0.027 m for 0.1 m
    assert np.abs(left).max() < .01*HEIGHT


@requires_gpu
@pytest.mark.gpu
def test_the_standalone_solver_passes_an_outgoing_wave_whole():
    import cupy as cp
    from woof.ocean.surge import _gpu
    nx, ny, high = 8, 4, .1
    speed = np.sqrt(G*DEPTH)
    p = _gpu.record(_gpu.PARAMETERS, nx=nx, ny=ny, fx=2, fy=2, nt=2, boundary_mask=15, west=-80., south=20.,
                    dlon=.02, dlat=.02, fwest=-81., fsouth=19., fdlon=5., fdlat=5., dry=.001, manning=0., cfl=.4,
                    reference_pressure=101325., initial_level=0.)
    state = np.zeros((ny, nx), STATE)
    state["h"], state["x"] = DEPTH+high, speed*high       # moving east: it leaves on the right
    forcing = np.zeros((2, 3, 2, 2), np.float32); forcing[:, 2] = 101325.
    clock = np.zeros(1, _gpu.CLOCK); clock["dt"], clock["stop"] = 1., 3600.
    flux = cp.zeros((nx+1)*ny*5, cp.float64)
    _gpu.kernels("surge.cu")("faces", (nx+1)*ny, (
        p, cp.asarray(state.reshape(-1).view(np.uint8)), cp.full(nx*ny, -DEPTH, cp.float32), cp.asarray(forcing),
        cp.asarray(np.array([0., 3600.])), cp.zeros(2, cp.float64), cp.asarray(clock.view(np.uint8)), flux,
        np.int32(0), np.int32(0), None))
    out = flux.get().reshape(ny, nx+1, 5)[:, -1, 0]
    np.testing.assert_allclose(out, speed*high, rtol=5e-3)      # 1.5 times this before the repair
