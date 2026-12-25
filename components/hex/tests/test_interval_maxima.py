"""A field a stream writes holds values: window maxima no switch or scheme formed, and fields nothing computes.

THE BREAKAGE THESE PREVENT: every RRFS diagnostics file held a precipitation-rate maximum of zero (calc_prate_max is
off by default and the default stream lists prate_max), and the default files carried a lifted condensation level, an
ocean mixed layer and a visibility of zero from parts of the model that were off or never existed.
"""
import contextlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import device_pools_v842, interval_maxima, unformed_fields
from woof.hex.mpasphys.driver_v842 import Backend

POOL = ('rainncv', 'prate_max', 'ave_prate_1min', 'ave_prate_5min', 'ave_prate_10min', 'refl10cm_max',
        'refl10cm_compref_max', 'refl10cm_1km', 'refl10cm_1km_max')


class Provider:
    def __init__(self, xp, cells=5, *, asked=(), names=POOL):
        self.cp, self.words = xp, {name: xp.zeros(cells, dtype=np.float32) for name in names}
        self.session = SimpleNamespace(output_field_names=frozenset(asked), layout=SimpleNamespace(
            fields=[dict(pool='diag_physics', name=name, pool_name=name) for name in names]))
        self.events = []

    def field(self, pool, name):
        assert pool == 'diag_physics'
        return self.words[name]

    def begin(self, call, descriptor):
        self.events.append('begin')
        return self

    def commit(self):
        self.events.append('commit')


def config(mode='correct', **options):
    return SimpleNamespace(mode=mode, options=options)


def test_the_streams_are_the_switch():
    asked = ('prate_max', 'refl10cm_1km_max', 't2m')
    assert interval_maxima.IntervalMaxima(config(), Provider(np, asked=asked)).fields() == (
        'prate_max', 'refl10cm_1km_max')
    assert interval_maxima.IntervalMaxima(config(), Provider(np)).fields() == ()
    # A Registry without the field (MPAS-A has no prate_max) or without its source has nothing to form.
    short = Provider(np, asked=asked, names=('rainncv', 'refl10cm_1km_max'))
    assert interval_maxima.IntervalMaxima(config(), short).fields() == ()
    # The namelist's own switch still forms the rates when no stream writes them.
    assert interval_maxima.IntervalMaxima(config(calc_prate_max=True), Provider(np)).fields() == (
        'prate_max', 'ave_prate_1min', 'ave_prate_5min', 'ave_prate_10min')


@pytest.mark.parametrize('mode', ['correct', 'exact'])
def test_the_microphysics_slot_forms_them_before_its_words_are_committed(monkeypatch, mode):
    seen = []
    provider = Provider(np, asked=('prate_max',))
    monkeypatch.setattr(interval_maxima.IntervalMaxima, 'update',
                        lambda self, dt: (seen.append((dt, self.fields())), provider.events.append('maxima')))
    scheme = SimpleNamespace(run_slot=lambda call: provider.events.append(('scheme', call.options['calc_prate_max'])))
    monkeypatch.setitem(sys.modules, 'woof.hex.mpasphys.a_scheme', scheme)
    monkeypatch.setattr(device_pools_v842, 'phase_release', lambda name: contextlib.nullcontext())
    monkeypatch.setattr('woof.hex.mpasphys.driver_v842.slot_cuda_entry',
                        lambda *a, **k: dict(module='a_scheme', call='run_slot'))
    registered = {}
    registry = SimpleNamespace(register=lambda slot, scheme, backend, invoke, **k: registered.update({slot: invoke}))
    resolved = SimpleNamespace(mode=mode, options={'calc_prate_max': True}, selectors={'microphysics': 'mp_tempo'},
                               backends={'microphysics': Backend.HEX_CUDA}, active=lambda slot: True,
                               corrections=frozenset(), table_key='mpasphys_rrfs_44c0849')
    device_pools_v842.register_cuda_slots(registry, resolved, provider)
    from woof.hex.mpasphys.driver_v842 import SlotCall
    registered['microphysics'](SlotCall('microphysics', 'mp_tempo', Backend.HEX_CUDA, 1, 0.0, 20.0, None, None,
                                        resolved.options))
    if mode == 'exact':
        assert provider.events == ['begin', ('scheme', True), 'commit'] and not seen
    else:
        assert provider.events == ['begin', ('scheme', False), 'maxima', 'commit']
        assert seen == [(20.0, ('prate_max', 'ave_prate_1min', 'ave_prate_5min', 'ave_prate_10min'))]


def test_window_lengths():
    assert interval_maxima.window_steps(20.0) == {
        'ave_prate_1min': (3, 60.0), 'ave_prate_5min': (15, 300.0), 'ave_prate_10min': (30, 600.0)}
    assert interval_maxima.window_steps(7.0)['ave_prate_1min'] == (9, 63.0)
    assert interval_maxima.window_steps(720.0)['ave_prate_1min'] == (1, 720.0)  # one step is the shortest mean


@pytest.mark.gpu
@pytest.mark.parametrize('dt', [20.0, 7.0, 720.0])
def test_maxima_against_the_whole_history(dt):
    cp = pytest.importorskip('cupy')
    rng = np.random.default_rng(3)
    cells, steps = 300, 70
    rain = rng.gamma(0.3, 0.4, (steps, cells)).astype(np.float32)
    composite, low = (rng.uniform(-35, 70, (steps, cells)).astype(np.float32) for _ in range(2))
    provider = Provider(cp, cells, asked=POOL)
    provider.words['refl10cm_compref_max'].fill(-35)
    maxima = interval_maxima.IntervalMaxima(config(), provider)
    for step in range(steps):
        for name, value in (('rainncv', rain), ('refl10cm_max', composite), ('refl10cm_1km', low)):
            provider.words[name][...] = cp.asarray(value[step])
        maxima.update(dt)
    got = {name: value.get() for name, value in provider.words.items()}
    np.testing.assert_allclose(got['prate_max'], rain.max(0) / np.float32(dt), rtol=3e-7)
    np.testing.assert_array_equal(got['refl10cm_compref_max'], composite.max(0))
    np.testing.assert_array_equal(got['refl10cm_1km_max'], np.maximum(low.max(0), 0))
    total = np.concatenate([np.zeros((1, cells)), rain.astype(np.float64).cumsum(0)])
    for name, (length, seconds) in interval_maxima.window_steps(dt).items():
        want = np.zeros(cells)
        for n in range(1, steps + 1):
            want = np.maximum(want, (total[n] - total[max(0, n - length)]) / seconds)
        np.testing.assert_allclose(got[name], want, rtol=2e-5, atol=1e-8, err_msg=name)


def test_unformed_fields_follow_the_switches():
    off = unformed_fields.unformed(config(config_oml1d=False, config_mynn_edmf_dd=0, config_smoke_scheme='off'))
    assert {'lcl', 'lfc', 't_oml', 'maxmf_dd', 'vis', 'PM2_5'} <= set(off)
    on = unformed_fields.unformed(config(config_oml1d=True, config_mynn_edmf_dd=1, config_smoke_scheme='on'))
    assert set(on) == {'lcl', 'lfc'}
    assert unformed_fields.unformed(config('exact')) == {}


def test_the_table_names_registry_fields_and_options():
    from woof.hex.mpasphys.forecast_v842 import native_route
    from woof.hex.mpasphys.route_table import stream_contract
    resolved, _ = native_route(SimpleNamespace(physics_suite='hrrrv5', physics_pin_set='rrfs-44c0849'))
    known = stream_contract(resolved).registry.data['fields']
    assert set(unformed_fields.unformed(resolved)) <= set(known)
    assert {'config_oml1d', 'config_mynn_edmf_dd', 'config_smoke_scheme'} <= set(resolved.options)


def test_a_named_streams_file_is_told_and_keeps_its_fields():
    stream = lambda name, fields, *directions: SimpleNamespace(name=name, directions=directions, fields=fields)
    line = unformed_fields.notice(config(), [stream('diagnostics', ('t2m', 'lcl', 't_oml'), 'output'),
                                             stream('restart', ('hu_oml',), 'input', 'output')])
    assert 'lcl (' in line and 't_oml (the ocean mixed layer is off' in line and 'hu_oml' not in line
    assert unformed_fields.notice(config(), [stream('diagnostics', ('t2m',), 'output')]) is None
    assert unformed_fields.notice(config('exact'), [stream('diagnostics', ('lcl',), 'output')]) is None


def test_the_default_forecast_streams_leave_them_out(tmp_path):
    import xml.etree.ElementTree as ET

    from woof.hex.mpasphys.forecast_v842 import write_default_streams
    var = '<var name="theta"/><var name="t_oml"/><var name="lcl"/>'
    root = ET.fromstring(
        '<registry><streams>'
        f'<stream name="output" type="output" filename_template="h.nc" output_interval="6:00:00" '
        f'runtime_format="separate_file">{var}</stream>'
        '<stream name="restart" type="input;output" filename_template="r.nc" input_interval="initial_only" '
        f'output_interval="1_00:00:00">{var}</stream></streams></registry>')
    layout = SimpleNamespace(root=root, fields=[])
    for folder, unformed in (('exact', unformed_fields.unformed(config('exact'))),
                             ('correct', unformed_fields.unformed(config()))):
        write_default_streams(layout, tmp_path / folder / 'streams.atmosphere', unformed=unformed)
    read = lambda folder: (tmp_path / folder / 'stream_list.atmosphere.output').read_text().split()
    assert read('exact') == ['theta', 't_oml', 'lcl'] and read('correct') == ['theta']
    restart = [(tmp_path / folder / 'streams.atmosphere').read_text().split('restart')[1] for folder in ('exact', 'correct')]
    assert restart[0] == restart[1]
