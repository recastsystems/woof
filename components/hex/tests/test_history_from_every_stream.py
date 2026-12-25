"""``--history-from-minutes`` starts every forecast output stream at its lead, never a restart or analysis stream.

THE BREAKAGE THESE TESTS PREVENT: only history and diagnostics were delayed; radar files were written from hour 0.
"""
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from woof.hex import forecast_start
from woof.hex.mpasphys.route_table import stream_contract
from woof.hex.mpasphys.rrfs import driver_rrfs
from woof.hex.mpasphys.driver_v842 import resolve_namelist
from woof.hex.mpasphys.streams_output_v842 import _HistoryClock

START = datetime(2024, 5, 7, 18)


def written(rows, first_minutes, *, suite='hrrrv5', hours=4, step_minutes=1):
    config = (driver_rrfs.resolve_namelist if suite == 'hrrrv5' else resolve_namelist)(
        f"&physics\nconfig_physics_suite='{suite}'\n/")
    contract = stream_contract(config)
    streams = {name: contract.registry.Stream(name, {'type': kind, 'filename_template': name, 'output_interval': every}, ())
               for name, (kind, every) in rows.items()}
    control = SimpleNamespace(config_do_restart=False, config_do_DAcycling=False)
    final = START + timedelta(hours=hours)
    base = contract.alarms(streams, START, START, final, control, ())
    alarms = _HistoryClock(base, streams, contract, START, START, final, control, (), first_minutes)
    files = {name: [] for name in rows}
    for minute in range(0, hours * 60 + 1, step_minutes):
        when = START + timedelta(minutes=minute)
        for name in rows:
            if alarms.due(name, when):
                files[name].append(minute)
                alarms.reset(name, when)
    return files


@pytest.mark.parametrize('suite', ['hrrrv5', 'convection_permitting'])
def test_every_output_stream_starts_at_the_lead_and_state_streams_do_not_move(suite):
    files = written({'output': ('output', '01:00:00'), 'diagnostics': ('output', '00:15:00'),
                     'my_radar': ('output', '00:05:00'), 'diag_ugwp': ('output', '01:00:00'),
                     'radar': ('output', '0_00:05:00'), 'last': ('output', 'final_only'),
                     'restart': ('input;output', '01:00:00'), 'da_state': ('input;output', '01:00:00')}, 120, suite=suite)
    assert files['output'] == [120, 180, 240] == files['diag_ugwp']
    assert files['diagnostics'] == list(range(120, 241, 15))
    assert files['my_radar'] == list(range(120, 241, 5)) == files['radar']
    assert files['last'] == [240]
    assert files['restart'] == [60, 120, 180, 240]
    assert files['da_state'] == [0, 60, 120, 180, 240]


def test_radar_columns_keep_their_marks_when_the_lead_is_off_them():
    files = written({'output': ('output', '01:00:00'), 'radar': ('output', '0_00:10:00')}, 63)
    assert files['output'] == [63, 123, 183]
    assert files['radar'] == list(range(70, 241, 10))
    assert all(forecast_start.radar_marks(minute, 60, 10) for minute in files['radar'])


def test_the_column_radar_of_the_other_physics_route_starts_there_too(tmp_path, monkeypatch):
    monkeypatch.setenv(forecast_start.RADAR_MINUTES_ENV, '5')
    schedule = {'start_time': '2024-05-07_18:00:00', 'history_from_minutes': 60.0}
    radar = forecast_start.RadarSnapshots(tmp_path, schedule, 20.0)
    due = [step for step in range(0, 271) if radar.due(step)]
    assert due == [180, 195, 210, 225, 240, 255, 270]
    plain = forecast_start.RadarSnapshots(tmp_path, {'start_time': '2024-05-07_18:00:00'}, 20.0)
    assert [step for step in range(0, 46) if plain.due(step)] == [0, 15, 30, 45]
