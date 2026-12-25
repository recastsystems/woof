"""One stream closes the window of a running maximum, mean or accumulation (CPU schedule tests).

THE BREAKAGE THESE PREVENT: every stream that wrote such a field emptied it, so with 5-minute radar and 15-minute
diagnostics both carrying updraft helicity, each 15-minute file held the last five minutes only and disagreed with the
file of a run that wrote no 5-minute stream.
"""
from types import SimpleNamespace

import pytest

from woof.hex.mpasdiag.utils import Direction, StreamView
from woof.hex.mpasphys import resident_output_diagnostics_v842 as held
from woof.hex.mpasphys import runtime_v842
from test_stream_alarm_fields import Writer, config

PHYSICS = ('refl10cm_1km_max', 'refl10cm_compref_max', 'prate_max')


class Diagnostics(held.ResidentOutputDiagnostics):
    def __init__(self, session, writer):
        self.session, self.writer = session, writer
        self.halo, self.pools, self.pool_names = None, {}, ()
        self.session.layout = SimpleNamespace(configs={})

    def _new_convective(self):
        return SimpleNamespace(setup=lambda *a: None)

    def views(self):
        return tuple(StreamView(name, Direction.OUTPUT, True, self.writer.alarms.due(name, self.when),
                                dict.fromkeys(self.writer.fields[name], True), 'none', stream.interval('output'))
                     for name, stream in self.writer.streams.items())


def windows(monkeypatch, streams, *, mode='correct', dt=60, hours=1, physics=False):
    """{stream: {field: [(first minute, last minute) each file's window covers]}}"""
    monkeypatch.setattr(held, 'IsobaricDiagnostics', lambda **k: SimpleNamespace(setup=lambda *a: None))
    resolved = config('mp_tempo', mode)
    writer = Writer(resolved, streams, hours=hours)
    diagnostics = Diagnostics(writer.session, writer)
    diagnostics.bind(writer)
    writer.session.output_streams = writer
    fields = sorted({name for _, names in streams.values() for name in names})
    opened, files = dict.fromkeys(fields, 0), {name: {} for name in streams}
    closes = getattr(diagnostics.utils, 'window_closes', diagnostics.utils.field_will_be_written)
    for step in range(int(hours * 3600 / dt) + 1):
        when = diagnostics.when = writer.current_time(step=step, dt=dt)
        due = [name for name in streams if writer.alarms.due(name, when)]
        for name in due:
            for field in streams[name][1]:
                files[name].setdefault(field, []).append((opened[field], step))
        closed = [field for field in fields if field not in PHYSICS and closes(field)]
        writer.last_written = frozenset(due)
        resets = getattr(runtime_v842, 'closed_windows', None)
        if step and due and ('diagnostics' in due or resets is not None and mode != 'exact'):
            closed += [field for field in (resets(writer.session, PHYSICS) if resets else PHYSICS) if field in fields]
        for field in closed:
            opened[field] = step
        for name in due:
            writer.alarms.reset(name, when)
    return files


MAXIMA = ('updraft_helicity_max', 'wind02_max', 'prec_acc_nc', 'u10m_mean')


def test_the_diagnostics_files_of_two_runs_agree(monkeypatch):
    both = windows(monkeypatch, {'diagnostics': ('00:15:00', MAXIMA + PHYSICS), 'radar5': ('00:05:00', MAXIMA + PHYSICS)})
    alone = windows(monkeypatch, {'diagnostics': ('00:15:00', MAXIMA + PHYSICS)})
    assert both['diagnostics'] == alone['diagnostics']
    assert both['diagnostics']['updraft_helicity_max'] == [(0, 0), (0, 15), (15, 30), (30, 45), (45, 60)]
    # The 5-minute file writes the window so far, and the same window at the shared times.
    for field in MAXIMA + PHYSICS:
        assert both['radar5'][field][4:7] == [(15, 20), (15, 25), (15, 30)], field


def test_a_field_diagnostics_does_not_write_belongs_to_the_longest_period(monkeypatch):
    files = windows(monkeypatch, {
        'diagnostics': ('00:15:00', ('t2m',)), 'output': ('00:30:00', MAXIMA), 'radar5': ('00:05:00', MAXIMA + PHYSICS),
        'last': ({'output_interval': 'final_only'}, MAXIMA)})
    assert files['output']['prec_acc_nc'] == [(0, 0), (0, 30), (30, 60)]
    assert files['radar5']['prec_acc_nc'][-2:] == [(30, 55), (30, 60)]
    # Nothing but the 5-minute stream writes the reflectivity maximum: its window is five minutes.
    assert files['radar5']['refl10cm_1km_max'][1:4] == [(0, 5), (5, 10), (10, 15)]


def test_restart_files_and_radar_columns_close_nothing(monkeypatch):
    files = windows(monkeypatch, {
        'diagnostics': ('00:15:00', MAXIMA), 'restart': ('00:10:00', MAXIMA), 'radar': ('00:05:00', ('theta', *MAXIMA))})
    assert files['diagnostics']['wind02_max'] == [(0, 0), (0, 15), (15, 30), (30, 45), (45, 60)]


def test_exact_mode_keeps_natives_rule(monkeypatch):
    files = windows(monkeypatch, {'diagnostics': ('00:15:00', MAXIMA), 'radar5': ('00:05:00', MAXIMA + PHYSICS)},
                    mode='exact')
    assert files['diagnostics']['updraft_helicity_max'][1:] == [(10, 15), (25, 30), (40, 45), (55, 60)]
    assert files['radar5']['refl10cm_1km_max'][1:4] == [(0, 5), (0, 10), (0, 15)]


@pytest.mark.parametrize('names', [('diagnostics',), ('radar5',), ('diagnostics', 'radar5')])
def test_the_step_resets_the_physics_maxima_of_the_streams_written(names):
    writer = Writer(config('mp_tempo', 'correct'), {
        'diagnostics': ('00:15:00', ('refl10cm_1km_max',)), 'radar5': ('00:05:00', PHYSICS)})
    writer.last_written = frozenset(names)
    session = SimpleNamespace(config=writer.session.config, output_streams=writer)
    expected = {name for name in PHYSICS if ('diagnostics' if name == 'refl10cm_1km_max' else 'radar5') in names}
    assert set(runtime_v842.closed_windows(session, PHYSICS)) == expected
    seen = []
    session.driver = SimpleNamespace(calls=[], after_output=lambda **k: seen.append(k['itimestep']))
    output = SimpleNamespace(write=lambda **k: 'diagnostics' in names, last_written=writer.last_written)
    runtime_v842.write_native_output(None, (), step=3, receipt={}, session=session, output=output, dt=20)
    assert seen == [3]
