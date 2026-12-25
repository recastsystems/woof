"""Static once: a history stream writes its fields without a Time axis in its first file only
(mpasphys.history_static). The ozone climatology is written so by default. Strict numerics, which this battery runs,
and exact mode carry every field in every file, as 0.6.2 writes; tests/test_history_defaults.py has the default.

THE COST THIS REMOVES (North America 3 km hrrrv5, 30 Nov 2026): 57.3 GB of every 166.4 GB hourly frame were fields
that never change (the ozone climatology ozmixm alone 38.1 GB), copied, gathered and compressed again every hour.
These tests hold the rule: the first file of the stream is whole; a later file leaves out only the table's fields
without a Time axis, and every word, attribute and axis of every field it does write is the whole file's.
"""
from datetime import datetime, timedelta
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.mpasphys import history_static
from woof.hex.output import HistoryField

START = datetime(2023, 3, 31, 12)


@pytest.fixture
def bridge():
    if not os.environ.get('WOOF_HEX_RW_MPAS_STREAM'):
        pytest.skip('requires rw_mpas_stream (WOOF_HEX_RW_MPAS_STREAM)')


def _rrfs_output(names):
    from woof.hex.streams_rrfs import Stream
    return Stream('output', dict(type='output', output_interval='1:00:00', filename_interval='output_interval',
                                 filename_template='history.$Y-$M-$D_$h.$m.$s.nc', io_type='pnetcdf,cdf5'),
                  tuple(('var', n, '') for n in names))


NAMES = ('xtime', 'initial_time', 'theta', 'u10', 'latCell', 'lonCell', 'zgrid', 'cellsOnCell', 'ozmixm', 'pin',
         'ivgtyp', 'mminlu')


def _definition(name):
    from woof.hex.streams_rrfs import _REGISTRY
    return _REGISTRY['fields'][name]


def test_the_table_names_only_fields_without_a_time_axis(monkeypatch):
    stream = _rrfs_output(NAMES)
    monkeypatch.delenv(history_static.ENVIRONMENT, raising=False)
    assert history_static.mode() == 'off'
    assert history_static.omitted(stream, NAMES, _definition) == frozenset()
    for value in ('1', 'on', 'ozone'):
        monkeypatch.setenv(history_static.ENVIRONMENT, value)
        assert history_static.omitted(stream, NAMES, _definition) == {'ozmixm', 'pin'}
    monkeypatch.setenv(history_static.ENVIRONMENT, 'all')
    every = history_static.omitted(stream, NAMES, _definition)
    assert every == {'zgrid', 'cellsOnCell', 'ozmixm', 'pin', 'ivgtyp'}
    assert not every & {'theta', 'u10', 'latCell', 'lonCell', 'mminlu', 'xtime', 'initial_time'}
    for value in ('0', 'off', ''):
        monkeypatch.setenv(history_static.ENVIRONMENT, value)
        assert history_static.omitted(stream, NAMES, _definition) == frozenset()
    for value in ('default', 'ozmixm', 'once'):
        monkeypatch.setenv(history_static.ENVIRONMENT, value)
        with pytest.raises(ValueError, match=history_static.ENVIRONMENT):
            history_static.omitted(stream, NAMES, _definition)
    monkeypatch.setenv(history_static.ENVIRONMENT, '1')
    from dataclasses import replace
    assert history_static.omitted(replace(stream, name='diagnostics'), NAMES, _definition) == frozenset()


@pytest.mark.parametrize('writer', ['restart_rrfs', 'restart_v842'])
def test_a_field_with_a_time_axis_is_never_left_out(tmp_path, writer):
    import importlib
    module = importlib.import_module(f'woof.hex.{writer}')
    stream = module.registry_stream('output')
    with pytest.raises(ValueError, match='Time axis'):
        module.write_stream(tmp_path/'h.nc', stream, SimpleNamespace(arrays={}, dimensions={}, attrs={}), {},
                            START, initial_time=START, omit_fields=frozenset({'theta'}))


def _fields(names, hour):
    sizes = {'nCells': 5, 'nVertLevels': 3, 'nVertLevelsP1': 4, 'maxEdges': 6, 'nOznLevels': 4, 'nMonths': 12,
             'StrLen': 64, 'Time': 1}
    fields = {}
    for name in names:
        if name in ('xtime', 'initial_time', 'Time'):
            continue
        definition = _definition(name)
        axes = tuple(d for d in definition['dimensions'] if d != 'Time')
        if definition['type'] == 'text':
            fields[name] = 'USGS'
            continue
        shape = tuple(sizes[d] for d in axes)
        dtype = np.int32 if definition['type'] in ('integer', 'logical') else np.float32
        # Static words are the same every hour; time-varying words move with the hour.
        offset = 0 if 'Time' not in definition['dimensions'] else 1000 * hour
        value = (np.arange(int(np.prod(shape)), dtype=np.int64) + offset).astype(dtype).reshape(shape)
        if dtype == np.float32:
            value.view(np.uint32).flat[:3] = [0x80000000, 0x7fc00123, 0x00000001]
        fields[name] = HistoryField(value, axes, {})
    mesh = SimpleNamespace(dimensions=sizes, arrays={}, variable_dimensions={}, attrs={'source': 'fixture'})
    return mesh, fields


@pytest.mark.parametrize('choice', ['1', 'all'])
def test_a_later_file_holds_every_time_varying_word_of_the_whole_file(tmp_path, bridge, monkeypatch, choice):
    """The same frame written whole and static-once: the static-once file's fields are the whole file's, word for
    word, with the same axes and attributes; it lacks only the omitted fields and names the first file."""
    from woof.hex.restart_rrfs import write_stream, read_stream
    from woof.hex.streams_rrfs import _all_packages
    monkeypatch.setenv(history_static.ENVIRONMENT, choice)
    stream = _rrfs_output(NAMES)
    mesh, fields = _fields(NAMES, hour=1)
    omit = history_static.omitted(stream, NAMES, _definition)
    whole, later = tmp_path/'whole'/'history.nc', tmp_path/'later'/'history.nc'
    for path, options in ((whole, {}), (later, dict(omit_fields=omit))):
        write_stream(path, stream, mesh, fields, START + timedelta(hours=1), initial_time=START,
                     active_packages=_all_packages(), global_attrs={'file_id': 'x'}, **options)
    with read_stream(whole, scratch=tmp_path/'r1') as a, read_stream(later, scratch=tmp_path/'r2') as b:
        assert set(a.variables) - set(b.variables) == omit
        assert set(b.variables) <= set(a.variables)
        for name, variable in b.variables.items():
            reference = a.variables[name]
            assert variable.dimensions == reference.dimensions, name
            assert variable.attrs == reference.attrs, name
            assert variable.text == reference.text, name
            assert variable.values.dtype == reference.values.dtype, name
            assert variable.values.tobytes() == reference.values.tobytes(), name


def _session(start):
    """A one-card frame source with one time-varying field (qv, qc) and the ozone climatology (no Time axis)."""
    scalars = np.resize(np.array([0x80000000, 0x7fc12345, 1, 0x3f800000], np.uint32), (2, 2, 3)).view(np.float32)
    ozone = (np.arange(12 * 4 * 3, dtype=np.float32) * 0.25).reshape(12, 4, 3)
    pin = np.array([1000., 500., 100., 10.], np.float32)
    values = {('state', 'scalars'): scalars, ('state', 'Time'): np.array(0, np.float32),
              ('sfc_input', 'ozmixm'): ozone, ('sfc_input', 'pin'): pin}
    rows = [dict(name='scalars', pool='state', pool_name='scalars', components=['qv', 'qc'],
                 dimensions=['num_scalars', 'nVertLevels', 'nCells'], kind='real'),
            dict(name='Time', pool='state', pool_name='Time', components=[], dimensions=[], kind='real'),
            dict(name='ozmixm', pool='sfc_input', pool_name='ozmixm', components=[],
                 dimensions=['nMonths', 'nOznLevels', 'nCells'], kind='real'),
            dict(name='pin', pool='sfc_input', pool_name='pin', components=[], dimensions=['nOznLevels'], kind='real'),
            dict(name='initial_time', pool='state', pool_name='initial_time', components=[], dimensions=[],
                 kind='character'),
            dict(name='xtime', pool='state', pool_name='xtime', components=[], dimensions=[], kind='character')]
    layout = SimpleNamespace(fields=rows, packages=frozenset({'mp_wsm6_in'}),
        dimensions=dict(nCells=3, nVertLevels=2, num_scalars=2, nOznLevels=4, nMonths=12),
        configs=dict(config_start_time=start.strftime('%Y-%m-%d_%H:%M:%S'),
                     config_do_restart=False, config_do_DAcycling=False))
    reads = []

    def get(pool, name, *, level=1):
        reads.append((pool, name))
        return values[pool, name].copy()

    clock = [start]
    native = SimpleNamespace(get_field=get, get_text_field=lambda *a, **kw: clock[0].strftime('%Y-%m-%d_%H:%M:%S'))
    native.clock_state = SimpleNamespace(current_time=SimpleNamespace(
        stamp=lambda: clock[0].strftime('%Y-%m-%d_%H:%M:%S')))
    return SimpleNamespace(native=native, layout=layout), values, reads, clock


@pytest.mark.parametrize('arm', ['strict', 'default', 'on', 'off', 'exact'])
def test_the_first_history_file_is_whole_and_later_ones_leave_the_climatology_out(tmp_path, bridge, monkeypatch,
                                                                                    arm):
    """A plain run and '1' leave the climatology out of later files. With '0', in strict numerics and in exact mode
    every file holds the first file's variable list."""
    from woof.hex import numerics
    from woof.hex.mpasphys.forecast_v842 import Stream
    from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
    from woof.hex.restart_v842 import read_stream
    monkeypatch.delenv(history_static.ENVIRONMENT, raising=False)
    if arm in ('default', 'exact'):
        monkeypatch.setattr(numerics, '_mode', 'fast')
    if arm == 'off':
        monkeypatch.setenv(history_static.ENVIRONMENT, '0')
    if arm == 'on':
        monkeypatch.setenv(history_static.ENVIRONMENT, '1')
    state, values, reads, clock = _session(START)
    if arm == 'exact':
        state.config = SimpleNamespace(mode='exact')
    history = Stream('output', ('output',), 'history.$Y-$M-$D_$h.$m.$s.nc', 'none', '01:00:00',
                     ('scalars', 'Time', 'xtime', 'initial_time', 'ozmixm', 'pin'), filename_interval='01:00:00')
    receipt = {}
    with PhysicsStreams(state, (history,), tmp_path, final_time=START + timedelta(hours=2)) as writer:
        for hour in range(3):
            clock[0] = START + timedelta(hours=hour)
            values['state', 'Time'][...] = 3600 * hour
            values['state', 'scalars'][...] = values['state', 'scalars'] + 1 if hour else values['state', 'scalars']
            writer.write(step=hour * 60, dt=60, receipt=receipt)
    files = sorted(tmp_path.glob('history.*.nc'))
    assert len(files) == 3
    leaves_out = arm in ('on', 'default')
    first_list = None
    for index, path in enumerate(files):
        with read_stream(path, scratch=tmp_path/f'read{index}') as output:
            present = {'ozmixm', 'pin'} <= set(output.variables)
            first_list = sorted(output.variables) if first_list is None else first_list
            if not leaves_out:
                assert sorted(output.variables) == first_list, (arm, index)
            assert present == (index == 0 or not leaves_out), (arm, index)
            assert {'qv', 'qc', 'Time', 'xtime'} <= set(output.variables)
            assert output.variables['Time'].values[0] == 3600 * index
            if index and leaves_out:
                assert output.global_attrs['static_fields_file'] == files[0].name
            else:
                assert 'static_fields_file' not in output.global_attrs
            if present:
                np.testing.assert_array_equal(output.variables['ozmixm'].values.reshape(-1),
                                              values['sfc_input', 'ozmixm'].T.reshape(-1))
    # The climatology is read from its storage once when later files leave it out, every frame otherwise.
    assert reads.count(('sfc_input', 'ozmixm')) == (1 if leaves_out else 3)


def test_a_misspelt_switch_is_refused_before_any_history_file_is_written(tmp_path, monkeypatch):
    from woof.hex.mpasphys.forecast_v842 import Stream
    from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams
    monkeypatch.setenv(history_static.ENVIRONMENT, 'default')
    state, values, reads, clock = _session(START)
    history = Stream('output', ('output',), 'history.$Y-$M-$D_$h.$m.$s.nc', 'none', '01:00:00',
                     ('scalars', 'Time', 'xtime', 'initial_time', 'ozmixm', 'pin'), filename_interval='01:00:00')
    with pytest.raises(ValueError, match=history_static.ENVIRONMENT):
        PhysicsStreams(state, (history,), tmp_path, final_time=START + timedelta(hours=2))
    assert not list(tmp_path.glob('history.*.nc'))


LAYOUT = Path(__file__).parent / 'data' / 'history_layout_every_hour.json'


@pytest.mark.parametrize('case', ['global-60km', 'hrrrv5-3km'])
def test_the_frozen_defaults_write_the_first_files_variable_list_at_every_output_time(monkeypatch, case):
    """The two frozen defaults' history variable lists at F000, F001 and the last hour, recorded from fresh-install
    runs of the 0.7.0 candidate before static once (4f3e87af8; the layout of 0.6.2, whose writer omits nothing):
    every output time carries F000's list (132 names on the 60 km global default, 149 on the 3 km hrrrv5 regional).
    In strict numerics the writer leaves nothing out of any later file, so each output time's list is the recorded
    one; the default leaves out exactly the ozone climatology."""
    import json
    record = json.loads(LAYOUT.read_text())[case]
    files = record['files']
    first = files['F000']
    assert len(first) == record['count']
    for hour, names in files.items():
        assert names == first, (case, hour)
    stream = _rrfs_output(tuple(first))
    monkeypatch.delenv(history_static.ENVIRONMENT, raising=False)
    omit = history_static.omitted(stream, first, _definition)
    for hour, names in files.items():
        written = first if hour == 'F000' else sorted(set(first) - omit)
        assert written == names, (case, hour, sorted(set(names) - set(written)))
    from woof.hex import numerics
    monkeypatch.setattr(numerics, '_mode', 'fast')
    assert history_static.omitted(stream, first, _definition) == {'ozmixm', 'pin'}
