"""The output files a WRF namelist asks for are written, or missed aloud.

Named breakage: extra history streams, field lists and frames per file were
each one "ignored" line in the middle of the import report, and the forecast
finished without the files its author had asked for.
"""
import tomllib
from copy import deepcopy

import pytest

from woof.experiment import build_experiment
from woof.namelist_contract import _base_pair
from woof.namelist_import import (announce_import_warnings,
                                   import_parsed_namelists)


def imported(tmp_path, field_file=None, **time_control):
    wps, inp = _base_pair()
    inp["time_control"].update(
        {key: value if isinstance(value, list) else [value]
         for key, value in time_control.items()})
    if field_file is not None:
        (tmp_path / "fields.txt").write_text(field_file, encoding="utf-8")
        inp["time_control"]["iofields_filename"] = ["fields.txt"] * inp["domains"]["max_dom"][0]
    text, report = import_parsed_namelists(
        wps, inp, wps_path=str(tmp_path / "namelist.wps"),
        input_path=str(tmp_path / "namelist.input"))
    return build_experiment(tomllib.loads(text), source="streams"), report, text


def test_a_field_list_and_a_fast_stream_become_output_and_quicklook(tmp_path):
    experiment, report, _ = imported(
        tmp_path, "-:h:0:QSNOW,qgraup,NOT_OURS\n+:h:7:T2,U10,V10\n+:i:7:T2\n",
        history_interval=[60], auxhist7_interval=[15], io_form_auxhist7=2)
    root = experiment.root
    assert set(root.output.history_drop) == {"QSNOW", "QGRAUP"}
    assert (root.history_interval_s, root.full_history_interval_s) == (900.0, 3600.0)
    assert set(root.quicklook_output.history_vars) == {"T2", "U10", "V10"}
    assert not [w for w in report.warnings if "auxhist7" in w]
    fixed = {row.key: row.fixed_value for row in report.fixed}
    assert "quicklook/" in fixed["auxhist7_interval"]
    assert "iofields_filename" in fixed


def test_two_streams_share_one_cadence(tmp_path):
    experiment, _, _ = imported(
        tmp_path, "+:h:7:T2\n+:h:8:PSFC\n", history_interval=[60],
        auxhist7_interval=[15], io_form_auxhist7=2,
        auxhist8_interval_s=[600], io_form_auxhist8=2)
    assert experiment.root.history_interval_s == 300.0
    assert set(experiment.root.quicklook_output.history_vars) == {"T2", "PSFC"}


@pytest.mark.parametrize("minutes,step", [(40, 1200.0), (90, 1800.0), (25, 300.0)])
def test_a_stream_that_does_not_divide_the_history_is_written_at_every_time(
        tmp_path, minutes, step):
    """40 minutes on hourly history: WRF writes at 40, 80, 120 ...; WOOF-ArWen's
    quick-look stream every 20 minutes holds each of them."""
    experiment, report, _ = imported(
        tmp_path, "+:h:7:T2,U10\n", history_interval=[60],
        auxhist7_interval=[minutes], io_form_auxhist7=2)
    root = experiment.root
    assert (root.history_interval_s, root.full_history_interval_s) == (step, 3600.0)
    assert set(root.quicklook_output.history_vars) == {"T2", "U10"}
    assert all((k * minutes * 60) % step == 0 for k in range(1, 10))
    said = [w for w in report.warnings if "auxhist7" in w]
    assert len(said) == 1 and f"every {int(step)} s" in said[0]
    assert "quicklook/" in {r.key: r.fixed_value for r in report.fixed}["auxhist7_interval"]


def test_a_stream_inside_the_history_needs_no_file_of_its_own(tmp_path):
    experiment, report, _ = imported(
        tmp_path, "+:h:7:T2\n", history_interval=[60],
        auxhist7_interval=[180], io_form_auxhist7=2)
    assert experiment.root.quicklook_output is None
    assert not [w for w in report.warnings if "auxhist7" in w]
    assert "same times" in {r.key: r.fixed_value for r in report.fixed}["auxhist7_interval"]


@pytest.mark.parametrize("field_file,extra,said", [
    ("+:h:7:T2\n", dict(auxhist7_interval=[7]), "auxhist7 is not written on d01"),
    (None, dict(auxhist7_interval=[15]), "auxhist7 is not written on d01"),
    ("+:h:7:T2,MY_OWN\n", dict(auxhist7_interval=[15]), "MY_OWN"),
    ("-:h:0:PHB\n", {}, "PHB"),
    (None, dict(iofields_filename="gone.txt"), "'gone.txt' is not beside the namelist"),
    (None, dict(frames_per_outfile=[1000]), "ncrcat"),
])
def test_what_will_not_be_written_is_the_last_thing_said(
        tmp_path, capsys, field_file, extra, said):
    _, report, _ = imported(tmp_path, field_file, history_interval=[60],
                            io_form_auxhist7=2, **extra)
    assert any(said in warning for warning in report.warnings)
    assert report.format().splitlines()[-1].startswith("WARNING: ")
    announce_import_warnings(report, "woof run --met-em")
    assert said in capsys.readouterr().out


def test_a_namelist_that_asks_for_nothing_extra_is_unchanged(tmp_path):
    _, report, plain = imported(tmp_path)
    assert not report.warnings
    _, report, off = imported(tmp_path, auxhist7_interval=[15], io_form_auxhist7=0)
    assert off == plain and not report.warnings


@pytest.mark.parametrize("field_file,extra", [
    ("+:h:0:EXCH_H\n-:h:0:QSNOW\n", {}),
    ("+:h:7:T2,EXCH_H\n-:h:0:QSNOW\n", dict(auxhist7_interval=[180], io_form_auxhist7=2)),
])
def test_a_scheme_field_asked_for_by_name_is_written(tmp_path, field_file, extra):
    """The default history leaves the schemes' own fields out; a field file that names one gets that one."""
    from woof.io.history_selection import SCHEME_INTERNAL_FIELDS

    experiment, _, _ = imported(tmp_path, field_file, history_interval=[60], **extra)
    output = experiment.root.output
    assert output.preset == "full"
    assert set(output.history_drop) == (SCHEME_INTERNAL_FIELDS - {"EXCH_H"}) | {"QSNOW"}
