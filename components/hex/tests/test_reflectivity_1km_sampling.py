"""The running maximum of the 1 km reflectivity is sampled on every step at a small part of the column's cost.

THE BREAKAGE THESE TESTS PREVENT: sampling ``refl10cm_1km_max`` through the scheme's whole reflectivity column on every
step made a 3 km Thompson run 27 percent slower and more than doubled a WSM6 one.  The scheme now forms the two levels around 1 km alone on the steps
between files; these hold the schedule, the slot's dispatch and the values to the whole column's.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import (runtime_v842, thompson_low_reflectivity, thompson_v842, wsm6_low_reflectivity,
                              wsm6_refl_start_v842)
from woof.hex.mpasphys.driver_v842 import PhysicsManager
from test_gfs_hydrometeors_f000 import WSM6_CONSTANTS
from test_stream_alarm_fields import RADAR, Writer, config


def schedule(scheme, mode, fields, *, dt=20, hours=1, radar=None):
    """Per step: (whole column formed, 1 km levels formed alone)."""
    streams = {'diagnostics': ('00:15:00', fields), **({'radar': ('00:05:00', radar)} if radar else {})}
    resolved = config(scheme, mode)
    manager = PhysicsManager(resolved, dt, streams={name: every for name, (every, _) in streams.items()})
    output = Writer(resolved, streams, hours=hours)
    steps = int(hours * 3600 / dt)
    rows = []
    for name in streams:   # the files of the start
        output.alarms.reset(name, output.current_time(step=0, dt=dt))
    for step in range(1, steps + 1):
        manager.stream_diagnostics = runtime_v842.scheme_diagnostics_due(output, step=step, steps=steps, dt=dt,
                                                                          moving=None)
        manager.stream_reflectivity_1km = runtime_v842.reflectivity_1km_due(output)
        flags = manager.advance((step - 1) * dt)
        rows.append((flags.diagnostics, flags.reflectivity_1km))
        for name in streams:
            if output.alarms.due(name, output.current_time(step=step, dt=dt)):
                output.alarms.reset(name, output.current_time(step=step, dt=dt))
    return rows


@pytest.mark.parametrize('scheme', ['mp_thompson', 'mp_thompson_aerosols', 'mp_wsm6'])
def test_every_step_samples_and_only_the_files_steps_form_the_column(scheme):
    rows = schedule(scheme, 'correct', ('refl10cm_1km_max', 'refl10cm_max'), radar=RADAR)
    assert sum(column for column, _ in rows) == 12
    assert all(column != low for column, low in rows)


@pytest.mark.parametrize('scheme', ['mp_thompson', 'mp_wsm6'])
def test_the_forks_low_wind_maxima_need_the_1km_levels_only(scheme):
    """wind02_max and wind02_integral_max read the reflectivity at 1 km (convective_rrfs)."""
    rows = schedule(scheme, 'correct', ('wind02_max', 'wind02_integral_max'))
    assert sum(column for column, _ in rows) == 4 and all(column != low for column, low in rows)


def test_no_stream_with_the_maximum_and_exact_mode_sample_nothing_more():
    assert not any(low for _, low in schedule('mp_thompson', 'correct', ('refl10cm_max',)))
    exact = schedule('mp_thompson', 'exact', ('refl10cm_1km_max',))
    assert not any(low for _, low in exact) and sum(column for column, _ in exact) == 4


def test_the_kernel_text_holds_no_per_level_array():
    """The kernel's thread frame must not grow with the levels (a per-thread column would hold gigabytes)."""
    for numerics in ('fast', 'strict'):
        text = thompson_low_reflectivity.cuda_source('// maths', numerics=numerics)
        own = text[text.index('struct ThompsonLevels'):]
        assert 'THOMPSON_COLUMN_KMAX' not in own and text.count('__global__') == 1
        text = wsm6_low_reflectivity.cuda_source('// maths', numerics=numerics)
        assert text.count('__global__') == 2 and 'workspace->' not in text[text.index('struct Wsm6Levels'):]


def columns(count=4096, levels=55, seed=7):
    """Columns with rain, melting snow and graupel, ice aloft, and dry ones; level centres bracket 1 km."""
    rng = np.random.default_rng(seed)
    z = np.concatenate([[0.0], np.cumsum(np.linspace(40.0, 700.0, levels))])[:, None] * rng.uniform(0.9, 1.1, count)
    z += rng.uniform(0.0, 3000.0, count)
    centre = 0.5 * (z[1:] + z[:-1]) - z[0]
    surface = rng.uniform(262.0, 306.0, count)
    t = np.maximum(surface - 0.0065 * centre, 205.0)
    p = 1.0e5 * np.exp(-centre / 8000.0)
    pii = (p / 1.0e5) ** 0.2857
    wet = rng.random((5, count)) < 0.6
    amount = lambda k, top: wet[k] * 10.0 ** rng.uniform(-7.0, top, (levels, count))
    state = dict(qv=0.012 * np.exp(-centre / 2500.0), qc=amount(0, -3.0), th=t / pii, pii=pii, p=p, z=z[:-1],
                 dz=z[1:] - z[:-1], qr=amount(1, -2.2) * (t > 255.0), qs=amount(2, -2.5) * (t < 279.0),
                 qg=amount(3, -2.2) * (t < 285.0))
    state['nr'] = np.where(state['qr'] > 0.0, 10.0 ** rng.uniform(2.0, 5.0, (levels, count)), 0.0)
    return {name: np.ascontiguousarray(value, dtype=np.float32) for name, value in state.items()}


@pytest.mark.gpu
@pytest.mark.parametrize('numerics', ['strict', 'fast'])
def test_the_two_levels_are_the_columns(numerics, monkeypatch):
    cp = pytest.importorskip('cupy')
    from woof.hex import numerics as mode
    from woof.hex.mpasphys.thompson_refl_start_v842 import device_math_source
    monkeypatch.setattr(mode, 'mode', lambda: numerics)
    thompson_v842._module.cache_clear()
    thompson_low_reflectivity._module.cache_clear()
    host = columns()
    fields = {name: cp.asarray(value) for name, value in host.items()}
    nz, count = host['qv'].shape
    start = cp.asarray(np.random.default_rng(3).uniform(-35.0, 30.0, count), dtype=cp.float32)
    whole = {'refl10cm': cp.empty((nz, count), cp.float32), **{n: cp.empty(count, cp.float32) for n in
             ('refl10cm_max', 'refl10cm_1km')}, 'refl10cm_1km_max': start.copy()}
    low = {'refl10cm_1km': cp.empty(count, cp.float32), 'refl10cm_1km_max': start.copy()}
    levels = cp.full((nz, count), 99.0, cp.float32)
    maths = device_math_source()
    try:
        thompson_v842.launch_radar(fields, whole, device_math_source=maths)
        thompson_low_reflectivity.launch(fields, {**low, 'refl10cm': levels}, device_math_source=maths)
        for name in low:
            a, b = cp.asnumpy(low[name]), cp.asnumpy(whole[name])
            assert np.isfinite(b).all()
            if numerics == 'strict':
                np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32), err_msg=name)
            else:
                np.testing.assert_allclose(a, b, atol=2.0e-3, rtol=0.0, err_msg=name)
        written = cp.asnumpy(levels)
        assert ((written != 99.0).sum(axis=0) == 2).all()
        np.testing.assert_allclose(written[written != 99.0], cp.asnumpy(whole['refl10cm'])[written != 99.0],
                                   atol=0.0 if numerics == 'strict' else 2.0e-3, rtol=0.0)
        formed = cp.asnumpy(whole['refl10cm_1km'])
        assert (formed > 20.0).sum() > 200 and (formed == -35.0).sum() > 50   # storms and dry columns both
    finally:
        thompson_v842._module.cache_clear()
        thompson_low_reflectivity._module.cache_clear()


@pytest.mark.gpu
@pytest.mark.parametrize('numerics', ['strict', 'fast'])
def test_wsm6s_two_levels_are_the_columns(numerics, monkeypatch):
    """Against the start frame's radar entry, which runs the scheme's own refl10cm_wsm6 over the whole column."""
    cp = pytest.importorskip('cupy')
    from woof.hex import numerics as mode
    from woof.hex.mpasphys import wsm6_v842
    monkeypatch.setattr(mode, 'mode', lambda: numerics)
    wsm6_low_reflectivity._kernels.cache_clear()
    host = columns()
    nz, count = host['qv'].shape
    constants = wsm6_refl_start_v842.host_constants(WSM6_CONSTANTS)
    zgrid = np.concatenate([host['z'], host['z'][-1:] + host['dz'][-1:]])
    zgrid[1:] = zgrid[:-1] + host['dz']      # both routes read the layer edges
    pii = ((cp.asarray(host['p']).astype(cp.float64) / wsm6_refl_start_v842.P0)
           ** (wsm6_refl_start_v842.RGAS / wsm6_refl_start_v842.CP_DRY)).astype(cp.float32)
    whole = wsm6_refl_start_v842.radar({**{n: host[n] for n in ('qv', 'qr', 'qs', 'qg', 'p')}, 'theta': host['th']},
                                       zgrid, constants=constants, cp=cp)
    v = cp.zeros((len(wsm6_v842.VOLUME_NAMES), nz, count), cp.float32)
    for index, name in ((0, 'th'), (1, 'qv'), (4, 'qr'), (5, 'qs'), (6, 'qg'), (8, 'p')):
        v[index] = cp.asarray(host[name])
    fields = {'zgrid': cp.asarray(zgrid), 'refl10cm': cp.full((nz, count), 99.0, cp.float32),
              'refl10cm_1km': cp.full(count, 99.0, cp.float32)}
    solve = count - 5                         # the halo beyond the solve cells keeps its words
    wsm6_low_reflectivity.launch(v, pii, fields, cp.asarray(constants), solve_cells=solve, hail_opt=0,
                                 device_math_header=wsm6_refl_start_v842.device_math_header())
    low, formed = cp.asnumpy(fields['refl10cm_1km']), cp.asnumpy(whole['refl10cm_1km'])
    assert (low[solve:] == 99.0).all() and np.isfinite(formed).all()
    if numerics == 'strict':
        np.testing.assert_array_equal(low[:solve].view(np.uint32), formed[:solve].view(np.uint32))
    else:
        np.testing.assert_allclose(low[:solve], formed[:solve], atol=2.0e-3, rtol=0.0)
    written = cp.asnumpy(fields['refl10cm'])[:, :solve]
    assert ((written != 99.0).sum(axis=0) == 2).all()
    np.testing.assert_allclose(written[written != 99.0], cp.asnumpy(whole['refl10cm'])[:, :solve][written != 99.0],
                               atol=0.0 if numerics == 'strict' else 2.0e-3, rtol=0.0)
    assert (formed > 20.0).sum() > 200 and (formed == -35.0).sum() > 50
