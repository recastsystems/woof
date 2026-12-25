"""Every stream that writes reflectivity or relative humidity gets the words of its own time (CPU schedule tests).

The microphysics forms refl10cm, refl10cm_max, refl10cm_1km, refl10cm_1km_max and relhum only on steps the physics
manager flags.  Native's flag follows the output and diagnostics streams alone, at their shortest interval.  THE
BREAKAGE THESE TESTS PREVENT: a 5-minute radar stream beside 15-minute diagnostics wrote each reflectivity three
times.  Each test drives the manager and the writer's alarms as the step loop does and records, for every file, the
step its reflectivity was formed on.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from woof.hex.mpasphys import runtime_v842
from woof.hex.mpasphys.driver_v842 import PhysicsManager, resolve_namelist
from woof.hex.mpasphys.route_table import stream_contract
from woof.hex.mpasphys.rrfs import driver_rrfs
from woof.hex.mpasphys.streams_output_v842 import PhysicsStreams, _HistoryClock

START = datetime(2024, 5, 7, 18)
RADAR = ('xtime', 'refl10cm', 'refl10cm_max', 'refl10cm_1km')


def config(scheme, mode):
    if scheme in ('mp_tempo', 'mp_nssl2m'):
        return driver_rrfs.resolve_namelist(
            f"&physics\nconfig_physics_suite='hrrrv5'\nconfig_microp_scheme='{scheme}'\n/", physics_mode=mode)
    return resolve_namelist(f"&physics\nconfig_physics_suite='convection_permitting'\nconfig_microp_scheme='{scheme}'\n/",
                            physics_mode=mode)


class Writer(PhysicsStreams):
    """The writer's schedule without files: the real alarms, fixed field lists."""

    def __init__(self, resolved, streams, *, hours=3, history_from_minutes=0.0):
        contract = stream_contract(resolved)
        self.session = SimpleNamespace(config=resolved, native=None)
        self.native = SimpleNamespace(clock_state=None)
        self.fields = {name: tuple(fields) for name, (_, fields) in streams.items()}
        self.start = self.initial = START
        self.final = START + timedelta(hours=hours)
        self.streams = {}
        for name, (options, _) in streams.items():
            options = {'output_interval': options} if isinstance(options, str) else options
            kind = 'input;output' if name in ('restart', 'da_state') else 'output'
            self.streams[name] = contract.registry.Stream(name, {'type': kind, 'filename_template': name, **options}, ())
        control = SimpleNamespace(config_do_restart=False, config_do_DAcycling=False)
        self.alarms = contract.alarms(self.streams, START, START, self.final, control, ())
        if history_from_minutes:
            self.alarms = _HistoryClock(self.alarms, self.streams, contract, START, START, self.final, control, (),
                                        history_from_minutes)

    def stream_fields(self, stream):
        return self.fields[stream.name]


def run(resolved, streams, *, dt=20, hours=3, history_from_minutes=0.0):
    """{stream: [(file minute, minute its alarm fields were formed at)]}, and the flagged steps."""
    manager = (driver_rrfs.PhysicsManager if resolved.selectors['microphysics'] in ('mp_tempo', 'mp_nssl2m')
               else PhysicsManager)(resolved, dt, streams={
                   name: options for name, (options, _) in streams.items() if isinstance(options, str)})
    output = Writer(resolved, streams, hours=hours, history_from_minutes=history_from_minutes)
    due = getattr(runtime_v842, 'scheme_diagnostics_due', lambda *a, **k: False)
    formed, files, flagged = 0.0, {name: [] for name in streams}, []
    steps = int(hours * 3600 / dt)
    for step in range(steps + 1):
        if step:
            manager.stream_diagnostics = due(output, step=step, steps=steps, dt=dt, moving=None)
            if manager.advance((step - 1) * dt).diagnostics:
                formed = step * dt / 60
                flagged.append(step)
        when = output.current_time(step=step, dt=dt)
        for name in streams:
            if output.alarms.due(name, when):
                files[name].append((step * dt / 60, formed))
                output.alarms.reset(name, when)
    return files, flagged


SCHEMES = ('mp_thompson', 'mp_thompson_aerosols', 'mp_wsm6', 'mp_tempo', 'mp_nssl2m')


@pytest.mark.parametrize('scheme', SCHEMES)
def test_five_minute_radar_with_fifteen_minute_diagnostics(scheme):
    files, flagged = run(config(scheme, 'correct'), {
        'diagnostics': ('00:15:00', ('refl10cm_max',)), 'radar': ('00:05:00', RADAR)})
    assert [minute for minute, _ in files['radar']] == [5.0 * i for i in range(37)]
    assert all(minute == formed for minute, formed in files['radar'])
    assert len(flagged) == 36  # the radar's own times and no other step


@pytest.mark.parametrize('scheme', SCHEMES)
def test_exact_mode_keeps_natives_alarm(scheme):
    files, flagged = run(config(scheme, 'exact'), {
        'diagnostics': ('00:15:00', ('refl10cm_max',)), 'radar': ('00:05:00', RADAR)})
    assert [step * 20 / 60 for step in flagged] == [15.0 * i for i in range(1, 13)]
    assert files['radar'][1] == (5.0, 0.0)


@pytest.mark.parametrize('field', ['refl10cm', 'refl10cm_max', 'refl10cm_1km', 'relhum', 'relhum_500hPa'])
def test_every_alarm_field_and_periods_that_share_no_multiple(field):
    files, _ = run(config('mp_tempo', 'correct'), {
        'output': ('01:00:00', ('theta',)), 'diagnostics': ('00:15:00', ('t2m',)),
        'my_radar': ('00:07:00', (field,)), 'other': ('00:11:00', (field,))})
    for name in ('my_radar', 'other'):
        assert len(files[name]) == 180 // (7 if name == 'my_radar' else 11) + 1
        assert all(minute == formed for minute, formed in files[name]), name


def test_a_stream_without_the_fields_costs_no_extra_step():
    streams = {'diagnostics': ('00:15:00', ('refl10cm_max',)), 'wind': ('00:05:00', ('u10', 'v10'))}
    _, flagged = run(config('mp_thompson', 'correct'), streams)
    assert len(flagged) == 12


def test_history_that_starts_off_the_alarms_phase():
    files, _ = run(config('mp_tempo', 'correct'), {
        'output': ('01:00:00', ('refl10cm_max',)), 'diagnostics': ('01:00:00', ('relhum',))}, history_from_minutes=90.0,
        hours=4)
    assert [minute for minute, _ in files['output']] == [90.0, 150.0, 210.0]
    assert all(minute == formed for minute, formed in files['output'] + files['diagnostics'])


def test_a_step_that_does_not_divide_the_interval():
    files, _ = run(config('mp_tempo', 'correct'), {
        'diagnostics': ('00:15:00', ('t2m',)), 'radar': ('00:05:00', RADAR)}, dt=18)
    assert len(files['radar']) == 37
    assert all(minute == formed for minute, formed in files['radar'])


def test_output_timelevels_and_final_only_streams():
    files, _ = run(config('mp_tempo', 'correct'), {
        'diagnostics': ('01:00:00', ('t2m',)),
        'levels': ({'output_timelevels': '0 0.25 0.4 1.1 2.5'}, RADAR),
        'last': ('final_only', RADAR)}, dt=60, hours=3)
    assert [minute for minute, _ in files['levels']] == [0.0, 15.0, 24.0, 66.0, 150.0]
    assert files['last'] == [(180.0, 180.0)]
    assert all(minute == formed for minute, formed in files['levels'])


@pytest.mark.parametrize('scheme,field,every_step', [
    ('mp_thompson', 'refl10cm_1km_max', False), ('mp_wsm6', 'refl10cm_1km_max', False),
    ('mp_tempo', 'refl10cm_1km_max', True), ('mp_tempo', 'wind02_max', False),
    ('mp_nssl2m', 'refl10cm_1km_max', False), ('mp_nssl2m', 'wind02_integral_max', True)])
def test_a_running_maximum_samples_every_step(scheme, field, every_step):
    """A maximum fed only at output times is the instantaneous value; TEMPO and NSSL form some sources every step, and
    Thompson and WSM6 sample 1 km without the flag (test_reflectivity_1km_sampling)."""
    _, flagged = run(config(scheme, 'correct'), {'diagnostics': ('00:15:00', (field,))})
    assert len(flagged) == (540 if every_step else 12)


def test_a_restart_stream_gets_its_own_times_words_and_starts_no_running_maximum():
    files, flagged = run(config('mp_thompson', 'correct'), {
        'diagnostics': ('01:00:00', ('t2m',)), 'restart': ('00:10:00', RADAR + ('refl10cm_1km_max',))})
    assert len(flagged) == 18 and all(minute == formed for minute, formed in files['restart'])


def test_a_tracker_frame_reads_its_own_reflectivity():
    moving = SimpleNamespace(control=object(), frame_seconds=600.0, offset_seconds=0.0)
    output = Writer(config('mp_tempo', 'correct'), {'output': ('06:00:00', RADAR)})
    output.alarms.reset('output', START)
    due = [step for step in range(1, 181) if runtime_v842.scheme_diagnostics_due(
        output, step=step, steps=1000, dt=60, moving=moving)]
    assert due == list(range(10, 181, 10))


def test_the_history_step_of_the_fast_path_is_the_step_that_ends_on_it():
    output = Writer(config('mp_tempo', 'correct'), {'output': ('01:00:00', RADAR)})
    output.native = SimpleNamespace(clock_state=SimpleNamespace(current_time=SimpleNamespace(
        stamp=lambda: '2024-05-07_18:59:00')))
    output.alarms.reset('output', START)
    assert runtime_v842.step_end_time(output, step=60, dt=60) == datetime(2024, 5, 7, 19)
    assert output.required(runtime_v842.step_end_time(output, step=60, dt=60))
