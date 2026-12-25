"""The quick-look stream's window: WRF's auxhistN_begin / auxhistN_end.

Named breakage: a namelist with ``auxhist7_begin = 120, auxhist7_end = 360``
on a 15-minute stream was imported with one warning ("auxhist7_begin and
end is not applied: auxhist7 is written for the whole run") and the run
wrote the stream's frames from the first minute to the last, where WRF
writes them from hour two to hour six only.
"""
import tomllib
from datetime import datetime
from fractions import Fraction
from types import SimpleNamespace

import pytest

from woof.experiment import _quicklook, build_experiment
from woof.io import history_selection as hs
from woof.io.wrfout import quicklook_selection, quicklook_window_skips
from woof.namelist_contract import _base_pair
from woof.namelist_import import import_parsed_namelists


def imported(tmp_path, field_file, **time_control):
    wps, inp = _base_pair()
    inp["time_control"].update(
        {key: value if isinstance(value, list) else [value]
         for key, value in time_control.items()})
    (tmp_path / "fields.txt").write_text(field_file, encoding="utf-8")
    inp["time_control"]["iofields_filename"] = ["fields.txt"] * inp["domains"]["max_dom"][0]
    text, report = import_parsed_namelists(
        wps, inp, wps_path=str(tmp_path / "namelist.wps"),
        input_path=str(tmp_path / "namelist.input"))
    return build_experiment(tomllib.loads(text), source="streams"), report, text


def test_auxhist_begin_and_end_become_the_quicklook_window(tmp_path):
    experiment, report, text = imported(
        tmp_path, "+:h:7:T2,U10,V10\n", history_interval=[60],
        auxhist7_interval=[15], io_form_auxhist7=2,
        auxhist7_begin=[120], auxhist7_end=[360])
    selection = experiment.root.quicklook_output
    assert (selection.begin_s, selection.end_s) == (7200.0, 21600.0)
    assert "begin_s = 7200.0, end_s = 21600.0" in text
    assert not [w for w in report.warnings if "not applied" in w]


def test_a_begin_off_the_stream_interval_is_said(tmp_path):
    experiment, report, _ = imported(
        tmp_path, "+:h:7:T2\n", history_interval=[60],
        auxhist7_interval=[15], io_form_auxhist7=2, auxhist7_begin_m=[10])
    assert experiment.root.quicklook_output.begin_s == 600.0
    said = [w for w in report.warnings if "auxhist7_begin" in w]
    assert len(said) == 1 and "first one at or after the begin" in said[0]


def test_a_stream_without_a_window_keeps_its_document_bytes():
    plain = hs.QuickLookSelection(history_vars=("T2",))
    from woof.experiment import _public_config_value
    document = _public_config_value(plain)
    assert "begin_s" not in document and "end_s" not in document
    windowed = _public_config_value(
        hs.QuickLookSelection(history_vars=("T2",), begin_s=60.0))
    assert windowed["begin_s"] == 60.0 and "end_s" not in windowed


@pytest.mark.parametrize("table,match", [
    ({"every_s": 300.0, "begin_s": -1.0}, "begin_s must be a non-negative"),
    ({"every_s": 300.0, "end_s": "6h"}, "end_s must be a non-negative"),
    ({"every_s": 300.0, "begin_s": 900.0, "end_s": 600.0}, "ends .* before it begins"),
    ({"every_s": 300.0, "start_s": 0.0}, r"known keys: \['begin_s', 'end_s'"),
])
def test_a_bad_window_is_refused_by_name(table, match):
    with pytest.raises(ValueError, match=match):
        _quicklook({"quicklook": table}, grid_id=1, source="t",
                   history_interval_s=3600.0)


def _node(selection, *, ticks_per_s=1, every=300.0, full=3600.0, dfi=0,
          history_begin=0):
    spec = SimpleNamespace(start_ticks=0, history_begin_ticks=history_begin,
                           history_round_ticks=1)
    clock = SimpleNamespace(spec=spec, tick_den=ticks_per_s, dfi_start_ticks=dfi)
    cfg = SimpleNamespace(history_interval_s=every, full_history_interval_s=full,
                          quicklook_output=selection)
    return SimpleNamespace(cfg=cfg, clock=clock)


def test_the_writer_skips_quicklook_frames_outside_the_window_only():
    _, _, selection = _quicklook(
        {"quicklook": {"every_s": 300.0, "begin_s": 1800.0, "end_s": 5400.0}},
        grid_id=1, source="t", history_interval_s=3600.0)
    node = _node(selection)
    written = [t for t in range(0, 7201, 300) if not quicklook_window_skips(node, t)]
    # Full frames at 0, 3600 and 7200 always; quick-look 1800 to 5400.
    assert written == [0, 1800, 2100, 2400, 2700, 3000, 3300, 3600, 3900, 4200,
                       4500, 4800, 5100, 5400, 7200]
    assert quicklook_selection(node, 300) is not None


def test_a_frame_rounded_onto_a_later_step_is_judged_at_its_own_time():
    # 300 s stream on a 7 s step: the 1800 s alarm lands on 1806 s, and the
    # 5400 s one on 5404 s.  Both are inside a 1800-5400 window.
    _, _, selection = _quicklook(
        {"quicklook": {"every_s": 300.0, "begin_s": 1800.0, "end_s": 5400.0}},
        grid_id=1, source="t", history_interval_s=3600.0)
    node = _node(selection)
    node.clock.spec.history_round_ticks = 7
    assert not quicklook_window_skips(node, 1806)
    assert not quicklook_window_skips(node, 5404)
    assert quicklook_window_skips(node, 5705)
    assert quicklook_window_skips(node, 1505)


def test_no_window_skips_nothing():
    selection = hs.QuickLookSelection(history_vars=("T2",))
    node = _node(selection)
    assert not any(quicklook_window_skips(node, t) for t in range(0, 7201, 300))


def test_the_single_domain_schedule_leaves_out_the_same_frames():
    from woof.prepared_single_domain_forecast import _history_output_schedule
    _, _, selection = _quicklook(
        {"quicklook": {"every_s": 300.0, "begin_s": 1800.0, "end_s": 5400.0}},
        grid_id=1, source="t", history_interval_s=3600.0)
    schedule = _history_output_schedule(
        start_time=datetime(2026, 12, 21), run_seconds=7200.0,
        cadence_seconds=300.0, quicklook=(3600.0, selection))
    node = _node(selection)
    assert [row[0] for row in schedule] == [
        t for t in range(0, 7201, 300) if not quicklook_window_skips(node, t)]


def test_the_disk_budget_prices_only_the_frames_in_the_window():
    from woof.disk_budget import quicklook_frames
    _, _, selection = _quicklook(
        {"quicklook": {"every_s": 300.0, "begin_s": 1800.0, "end_s": 5400.0}},
        grid_id=1, source="t", history_interval_s=3600.0)
    run = SimpleNamespace(history_interval2_s=0, dt=10.0)
    domain = SimpleNamespace(grid_id=1, full_history_interval_s=3600.0,
                             quicklook_output=selection, history_interval_s=300.0,
                             run=run, history_begin_s=0.0, history_end_s=None)
    exp = SimpleNamespace(run_seconds=7200.0, dt_exact=lambda gid: Fraction(10))
    # 1800 .. 5400 every 300 s is 13 alarms, one of them (3600) full.
    assert quicklook_frames(exp, domain) == 12
