"""RRFS convective fields are the quantity their Registry entry names, outside exact mode.

THE BREAKAGES THESE PREVENT: wind02_integral_max used the zonal wind twice and never the meridional wind;
wind02_max ("between 0 and 2km") was the strongest wind of the whole column; a mean over any window but the
diagnostics interval was off by the ratio of the two. NOAA's source has all three, so exact mode keeps them.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasdiag import convective_rrfs as m

NL = 30


def gpu():
    cp = pytest.importorskip('cupy')
    try:
        if not cp.cuda.runtime.getDeviceCount():
            raise RuntimeError
    except Exception:
        pytest.skip('no CUDA device')
    return cp


def column(cp, cells=3):
    """Interfaces every 400 m over 500 m terrain; an easterly 40 m/s jet above 2 km, southerly 10 m/s below it."""
    z = 500.0 + 400.0 * np.arange(NL + 1)
    middle = 0.5 * (z[1:] + z[:-1]) - z[0]
    u = np.where(middle > 2000.0, -40.0, 0.0)
    v = np.where(middle > 2000.0, 0.0, 10.0)
    f = lambda a: cp.asarray(np.repeat(np.asarray(a, dtype=np.float32)[:, None], cells, axis=1))
    s = lambda value: cp.full(cells, value, dtype=cp.float32)
    pressure = 100000.0 * np.exp(-middle / 8000.0)
    return dict(zgrid=f(z), w=f(np.full(NL + 1, 2.0)), uReconstructZonal=f(u), uReconstructMeridional=f(v),
                pressure_base=f(pressure), pressure_p=f(np.zeros(NL)), refl10cm=f(np.full(NL, 45.0)),
                u10=s(3.0), v10=s(-4.0), t2m=s(290.0), rainncv=s(0.0), snowncv=s(0.0))


def driver(cp, names, native, cells=3):
    rows = [cp.zeros(cells, dtype=cp.float32) for _ in m.FIELDS]
    made = m.ConvectiveDiagnostics(rows, cells, NL, names, native=native)
    return made, {name: rows[m.FIELDS.index(name)] for name in names}


def test_the_layer_integral_declares_both_wind_components():
    needed = m._update_array_names(m._mask(('wind02_integral_max',)), False)
    assert {'uReconstructZonal', 'uReconstructMeridional'} <= needed


def test_the_wind_of_the_lowest_two_kilometres():
    cp = gpu()
    names = ('wind02_max', 'wind02_integral_max')
    made, out = driver(cp, names, native=False)
    made.update(column(cp), nsteps=1, convection=False)
    # Southerly 10 m/s through 2,000 m of air: 10 m/s and 20,000 m2/s.
    assert out['wind02_max'].get() == pytest.approx(10.0)
    assert out['wind02_integral_max'].get() == pytest.approx(20000.0, rel=1e-5)


def test_exact_mode_keeps_noaas_words():
    cp = gpu()
    names = ('wind02_max', 'wind02_integral_max')
    made, out = driver(cp, names, native=True)
    made.update(column(cp), nsteps=1, convection=False)
    assert out['wind02_max'].get() == pytest.approx(40.0)       # the jet above 2 km
    assert out['wind02_integral_max'].get() == pytest.approx(0.0)   # the zonal wind below 2 km, twice


@pytest.mark.parametrize('window', (1, 5, 45))
def test_a_mean_is_the_mean_of_its_own_window(window):
    cp = gpu()
    made, out = driver(cp, m.MEANS, native=False)
    arrays = column(cp)
    for _ in range(2):
        for sample in range(window):
            arrays['u10'] = cp.full(3, float(sample), dtype=cp.float32)
            made.update(arrays, nsteps=15, convection=False)
        assert out['u10m_mean'].get() == pytest.approx((window - 1) / 2, abs=1e-5)
        assert out['v10m_mean'].get() == pytest.approx(-4.0)
        assert out['w_velocity_mean'].get() == pytest.approx(2.0)
        made.reset(m.MEANS)


def test_means_of_two_streams_keep_their_own_counts():
    made = m.ConvectiveDiagnostics.__new__(m.ConvectiveDiagnostics)
    made.native, made.samples = False, dict.fromkeys(m.MEANS, 0)
    made.update_mask = m._mask(('u10m_mean', 'v10m_mean', 'w_velocity_max'))
    assert made._sample_groups(15) == [(made.update_mask | m.NAMED_QUANTITY, 1)]
    made.samples['v10m_mean'] = 7
    first, second = made._sample_groups(15)
    assert first == (m._mask(('u10m_mean', 'w_velocity_max')) | m.NAMED_QUANTITY, 2)
    assert second == (m._mask(('v10m_mean',)) | m.NAMED_QUANTITY, 8)
    made.native = True
    assert made._sample_groups(15) == [(made.update_mask, 15)]


def test_a_checkpoint_carries_the_counts():
    from woof.hex.mpasphys.rrfs.output_diagnostics_rrfs import ForkOutputDiagnostics

    def bound(native):
        held = object.__new__(ForkOutputDiagnostics)
        held.cp = SimpleNamespace(asnumpy=np.asarray)
        held.buffers = {('diag', 'u10m_mean'): np.full(4, 2.5, dtype=np.float32)}
        held.convective = SimpleNamespace(native=native, driver=SimpleNamespace(samples=dict.fromkeys(m.MEANS, 0)))
        held._resume = None
        return held
    run = bound(False)
    run.convective.driver.samples['u10m_mean'] = 12
    state = run.accumulator_state()
    assert state['samples:u10m_mean'].shape == (4,)
    onward = bound(False)
    onward.resume_accumulators(state)
    assert onward.convective.driver.samples['u10m_mean'] == 12 and set(onward._resume) == {'u10m_mean'}
    assert set(bound(True).accumulator_state()) == {'u10m_mean'}
