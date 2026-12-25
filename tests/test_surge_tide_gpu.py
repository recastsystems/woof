"""A tide given at the open edge of the standalone surge model is the tide the shelf inside it gets."""
import numpy as np
import pytest
from conftest import requires_gpu

G, EARTH = 9.80665, 6371000.


@requires_gpu
@pytest.mark.gpu
def test_a_tide_grows_over_a_closed_shelf_as_it_should(tmp_path):
    from woof.ocean.surge.driver import solve
    nx, ny, width, depth, height, period, days = 50, 3, 1e5, 30., .5, 44714., 3
    step = np.degrees(width/nx/EARTH)
    times = np.arange(0., days*86400+1200, 600.)
    omega = 2*np.pi/period
    tide = height*np.minimum(1., times/86400)*np.sin(omega*times)
    calm = np.zeros((times.size, 3, 2, 2), np.float32); calm[:, 2] = 101325.
    parameters = dict(nx=nx, ny=ny, fx=2, fy=2, nt=times.size, ng=0, boundary_mask=1, west=0., south=-step, dlon=step,
                      dlat=step, fwest=-5., fsouth=-5., fdlon=10., fdlat=10., duration=days*86400., max_dt=60.,
                      output_interval=1800., dry=.001, manning=0., cfl=.4, reference_pressure=101325., initial_level=0.)
    solve(parameters, dict(bed=np.full(nx*ny, -depth, np.float32), forcing=calm, times=times, tides=tide,
                           gauge_cells=np.zeros(0, np.int32)), tmp_path)
    level = np.stack([np.fromfile(path, np.float32).reshape(ny, nx)[1]
                      for path in sorted(tmp_path.glob("water-level-*.f32"))])
    seconds = 1800.*np.arange(len(level))
    late = seconds > days*86400-2*period
    waves = np.stack([np.sin(omega*seconds[late]), np.cos(omega*seconds[late]), np.ones(late.sum())], 1)
    fit = np.linalg.lstsq(waves, level[late], rcond=None)[0]
    amplitude = np.hypot(fit[0], fit[1])/height
    k = omega/np.sqrt(G*depth)
    exact = np.cos(k*(width-(np.arange(nx)+.5)*width/nx))/np.cos(k*width)
    # 1.29 instead of 1.46 at the coast before the repair
    np.testing.assert_allclose(amplitude, exact, rtol=.02)
