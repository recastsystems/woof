"""The coupled surge measures its cells on the ground: on a latitude-longitude sea they narrow toward the pole."""
import numpy as np
import pytest
from conftest import requires_gpu

STATE = np.dtype([("h", "<f8"), ("x", "<f4"), ("y", "<f4")])
RHO, G, EARTH = 1025., 9.80665, 6371000.


@requires_gpu
@pytest.mark.gpu
def test_a_sea_at_rest_under_a_curl_free_wind_stays_at_rest_at_every_latitude():
    """A stress growing as 1/cos(latitude) is the gradient of a potential, so the water stands still with
    h^2 = h0^2 + 2 T0 R cos(30N) lon / (rho g) in every row of a closed basin."""
    import cupy as cp
    from woof.ocean.interface import AtmosphereForcing, Bathymetry, OceanGrid
    from woof.ocean.surge import create_solver
    nx, ny, step, depth, stress = 40, 61, .5, 60., 2.
    plane = lambda v: cp.array(np.broadcast_to(np.asarray(v, np.float32), (ny, nx)), order="C")
    lat, lon = (15+step*np.arange(ny))[:, None], -100+step*np.arange(nx)
    zero, one = plane(0), plane(1)
    # the spacing the preparation writes for such a grid: that of its mean latitude
    grid = OceanGrid(nx, ny, step*111195.08*np.cos(np.radians(30)), step*111195.08, plane(lat), plane(lon), one, zero)
    model = create_solver(grid, Bathymetry(plane(-depth), plane(depth), one, zero, "test datum", "flat sea"),
                          config=dict(boundary_mask=0, max_velocity=2., max_surface_rise=4., max_dt=600.))
    tau = stress*np.cos(np.radians(30))/np.cos(np.radians(lat))
    model.set_forcing(AtmosphereForcing(zero, zero, plane(101325), zero, plane(tau), zero, one, 0.))
    slope = 2*stress*EARTH*np.cos(np.radians(30))*np.radians(step)/(RHO*G)
    still = np.sqrt(depth**2+slope*(np.arange(nx)-(nx-1)/2))
    start = np.zeros((ny, nx), STATE); start["h"] = still
    model._state[0][...] = cp.asarray(start.reshape(-1).view(np.uint8))
    for _ in range(48):
        model.step(3600.)
    end = model._state[0].get().view(STATE).reshape(ny, nx)
    assert model.diagnostics.get().tolist() == [0, 0, 0, 0]
    # one spacing for all rows: the east wall 9 to 12 % off after two days; half a degree leaves 1.5 to 3 %, a quarter
    # of a degree a third of that
    east = end["h"][:, -1]-depth
    assert np.abs(east/(still[-1]-depth)-1).max() < .04
    assert (np.hypot(end["x"], end["y"])/end["h"]).max() < .1
    # and the water of the sphere, not of a box, is what is kept
    area = np.cos(np.radians(lat))
    assert abs(float((end["h"]*area).sum()/(start["h"]*area).sum())-1) < 1e-8
