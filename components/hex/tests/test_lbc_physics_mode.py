"""The boundary door's --physics-mode (IN4 to IN7) and whether its files carry cloud and rain (IN7).

exact is named to an engine that speaks --physics-mode (rw_mpas_lbc reads a missing flag as correct) and
adds nothing for one that does not; correct is the default.  An engine that would
silently ignore the flag is not handed it: the series is native case 9 and the door receipt names IN4 to IN7
as gaps, printed loudly (woof.hex.correct_mode: a named gap, never a refusal).
"""
from __future__ import annotations

import argparse
import json
import stat
import sys

import pytest

from woof.hex.hrrr_intermediate import IntermediateRefusal, add_lbc_parser
from woof.hex import correct_mode
from woof.hex.lbc_producer import boundary_hydrometeors, lbc_physics_mode, lbc_physics_mode_args


def _engine(tmp_path, abi: str):
    """A stand-in rw_mpas_lbc that answers --abi with the given contract line."""
    body = tmp_path / "fake_rw_mpas_lbc.py"
    body.write_text("import sys\nif '--abi' in sys.argv:\n    print(%r)\n" % abi)
    if sys.platform == "win32":
        script = tmp_path / "rw_mpas_lbc.bat"
        script.write_text('@"%s" "%s" %%*\n' % (sys.executable, body))
        return script
    script = tmp_path / "rw_mpas_lbc"
    script.write_text("#!/bin/sh\nexec '%s' '%s' \"$@\"\n" % (sys.executable, body))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


OLD_ABI = ("rw_mpas_lbc --grid INIT.nc --out-dir DIR --start-time YYYY-MM-DD_HH:MM:SS "
           "--oned-underflow preserve|reproduce-ifx-ftz [--config-attrs JSON] [--receipt JSON]")
NEW_ABI = OLD_ABI.replace("[--config-attrs", "[--physics-mode exact|correct] [--config-attrs")
CLOUD_ABI = NEW_ABI.replace("[--config-attrs", "[--first-guess-hydrometeors yes|no] [--column-cloud yes|no] [--config-attrs")


def test_exact_adds_nothing_to_the_engine_arguments(tmp_path):
    assert lbc_physics_mode_args(_engine(tmp_path, OLD_ABI), "exact") == []


def test_exact_is_named_to_an_engine_that_reads_a_missing_flag_as_correct(tmp_path):
    """rw_mpas_lbc's --physics-mode defaults to correct: an exact door that passed nothing got IN4, IN5 and IN6."""
    assert lbc_physics_mode(_engine(tmp_path, NEW_ABI), "exact") == (["--physics-mode", "exact"], None)
    assert lbc_physics_mode(tmp_path / "no-such-engine", "exact") == ([], None)


def test_correct_asks_an_engine_that_speaks_it(tmp_path):
    assert lbc_physics_mode_args(_engine(tmp_path, NEW_ABI), "correct") == ["--physics-mode", "correct"]


def test_correct_on_an_engine_that_would_ignore_it_is_a_named_gap(tmp_path, capsys):
    with pytest.warns(correct_mode.CorrectModeGapWarning, match="IN4, IN5"):
        argv, record = lbc_physics_mode(_engine(tmp_path, OLD_ABI), "correct")
    assert argv == []
    assert record["mode"] == "correct" and record["applied"] == []
    assert [row["finding"] for row in record["gaps"]] == ["IN4", "IN5", "IN6", "IN7"]
    err = capsys.readouterr().err
    assert "CORRECT MODE: named gap IN4 NOT APPLIED" in err and "CORRECT MODE: named gap IN5 NOT APPLIED" in err
    assert [row["slot"] for row in record["gaps"]] == ["lateral_boundary"] * 4


def test_correct_on_an_engine_that_speaks_it_records_the_findings(tmp_path):
    argv, record = lbc_physics_mode(_engine(tmp_path, NEW_ABI), "correct")
    assert argv == ["--physics-mode", "correct"]
    assert record["applied"] == ["IN4", "IN5", "IN6", "IN7"] and record["gaps"] == []
    assert lbc_physics_mode(_engine(tmp_path, OLD_ABI), "exact") == ([], None)


def test_an_unknown_mode_is_refused():
    with pytest.raises(IntermediateRefusal, match="not one of"):
        lbc_physics_mode_args("unused", "corect")


def test_the_door_defaults_to_correct_and_accepts_exact():
    parser = argparse.ArgumentParser()
    add_lbc_parser(parser.add_subparsers(dest="command"))
    base = ["lbc", "--grid", "g", "--met-dir", "m", "--out-dir", "o", "--start-time", "s",
            "--stop-time", "t", "--nfglevels", "34", "--extrap-airtemp", "lapse-rate", "--use-spechumd", "no"]
    assert parser.parse_args(base).physics_mode == "correct"
    assert parser.parse_args(base + ["--physics-mode", "exact"]).physics_mode == "exact"
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--physics-mode", "corect"])


def test_the_record_keeps_only_what_the_engines_receipt_lists(tmp_path, capsys):
    """An rw_mpas_lbc built before IN6 speaks --physics-mode, so the probe asks it for correct mode; its
    receipt lists IN4 and IN5, and the door record must not say IN6 was applied (hex 0.7.0)."""
    from woof.hex.lbc_producer import engine_receipts_of, settle_lbc_record
    _, record = lbc_physics_mode(_engine(tmp_path, NEW_ABI), "correct")
    every = ["IN4", "IN5", "IN6", "IN7"]
    assert settle_lbc_record(record, [{"corrections": every}]) == record
    with pytest.warns(correct_mode.CorrectModeGapWarning, match="IN6"):
        older = settle_lbc_record(record, [{"corrections": every}, {"corrections": ["IN4", "IN5"]}])
    assert older["applied"] == ["IN4", "IN5"]
    assert [row["finding"] for row in older["gaps"]] == ["IN6", "IN7"] and older["gaps"][0]["applied"] is False
    assert "CORRECT MODE: named gap IN6 NOT APPLIED" in capsys.readouterr().err
    # Nothing to settle: no receipt, a receipt without corrections, an exact run.
    assert settle_lbc_record(record, []) == record
    assert settle_lbc_record(record, [{"physics_mode": "correct"}]) == record
    assert settle_lbc_record(None, [{"corrections": []}]) is None
    # The door reads the engine's own receipt, or each part's.
    one, parts = tmp_path / "one.json", tmp_path / "parts.json"
    one.write_text('{"corrections": ["IN4", "IN5", "IN6"]}')
    parts.write_text('{"schema": "gpuwm-hex.lbc-engine-parts/v1", "parts": [{"corrections": ["IN4"]}, null]}')
    assert engine_receipts_of(one) == [{"corrections": ["IN4", "IN5", "IN6"]}]
    assert engine_receipts_of(parts) == [{"corrections": ["IN4"]}, None]
    assert engine_receipts_of(tmp_path / "absent.json") == []


def _asked(tmp_path, monkeypatch, *, flag=None, receipt=None, numerics="fast", cloud=None):
    """boundary_hydrometeors for a run whose init lies in tmp_path."""
    from woof.hex import column_cloud, numerics as hex_numerics
    from woof.hex.lbc_producer import boundary_hydrometeors
    grid = tmp_path / "init.nc"
    if receipt is not None:
        (tmp_path / "init.nc.provenance.json").write_text(json.dumps(receipt))
    monkeypatch.setenv("WOOF_HEX_NUMERICS", numerics)
    monkeypatch.delenv(column_cloud.ENV, raising=False)
    if cloud:
        monkeypatch.setenv(column_cloud.ENV, cloud)
    hex_numerics._reset_for_tests()
    try:
        return boundary_hydrometeors(argparse.Namespace(first_guess_hydrometeors=flag), grid)
    finally:
        hex_numerics._reset_for_tests()


def test_the_edges_carry_cloud_and_rain_by_default_and_follow_the_start(tmp_path, monkeypatch):
    """Before IN7 every boundary file held zero cloud and rain, so a front's rain stopped at the edge of the region."""
    assert _asked(tmp_path, monkeypatch)["requested"] == "yes"
    taken = {"first_guess_hydrometeors": {"requested": "no"}}
    assert _asked(tmp_path, monkeypatch, receipt=taken) == {"requested": "no", "chosen_by": "the start's receipt"}
    assert _asked(tmp_path, monkeypatch, receipt=taken, flag="yes")["requested"] == "yes"
    producer = {"column_cloud": {"applied": False, "reason": "the start takes no cloud from its source (a switch)"}}
    assert _asked(tmp_path, monkeypatch, receipt=producer)["requested"] == "no"
    assert _asked(tmp_path, monkeypatch, receipt={"first_guess_hydrometeors": {"requested": "yes"}}, numerics="strict")[
        "requested"] == "no"
    assert _asked(tmp_path, monkeypatch, receipt={}, cloud="off") == {
        "requested": "yes", "chosen_by": "default", "column_cloud": "no", "condensate_load": True}


def test_the_engine_is_told_only_what_differs_from_its_own_default(tmp_path):
    engine = _engine(tmp_path, CLOUD_ABI)
    assert lbc_physics_mode(engine, "correct", {"requested": "yes"})[0] == ["--physics-mode", "correct"]
    argv, record = lbc_physics_mode(engine, "correct", {"requested": "no"})
    assert argv == ["--physics-mode", "correct", "--first-guess-hydrometeors", "no"]
    assert record["applied"] == ["IN4", "IN5", "IN6"] and record["gaps"] == []
    assert lbc_physics_mode(engine, "correct", {"requested": "yes", "column_cloud": "no"})[0][2:] == ["--column-cloud", "no"]
    assert lbc_physics_mode(engine, "exact", {"requested": "no"}) == (["--physics-mode", "exact"], None)


def test_the_edges_carry_the_condensate_s_weight_when_the_start_does(tmp_path, capsys):
    """The pressure above a storm on the edge was up to 2.2 hPa too high (HRRR 2024-05-21 13Z): the start beside it
    weighs its cloud and rain, the edges did not."""
    from woof.hex.init_balance import start_was_balanced
    loads = _engine(tmp_path, CLOUD_ABI.replace("[--config-attrs", "[--condensate-load yes|no] [--config-attrs"))
    assert lbc_physics_mode(loads, "correct", {"requested": "yes", "condensate_load": True})[0] == [
        "--physics-mode", "correct", "--condensate-load", "yes"]
    assert lbc_physics_mode(loads, "correct", {"requested": "yes"})[0] == ["--physics-mode", "correct"]
    assert "--condensate-load" not in lbc_physics_mode(loads, "correct", {"requested": "no", "condensate_load": True})[0]
    assert lbc_physics_mode(loads, "exact", {"requested": "no", "condensate_load": True})[0] == ["--physics-mode", "exact"]
    capsys.readouterr()
    before = _engine(tmp_path, CLOUD_ABI)
    assert lbc_physics_mode(before, "correct", {"requested": "yes", "condensate_load": True})[0] == ["--physics-mode", "correct"]
    assert "does not take --condensate-load" in capsys.readouterr().err
    init = tmp_path / "init.nc"
    for enabled in (True, False):
        (tmp_path / "init.nc.provenance.json").write_text(json.dumps({"condensate_balance": {"enabled": enabled}}))
        assert start_was_balanced(init) is enabled
        chosen = boundary_hydrometeors(argparse.Namespace(first_guess_hydrometeors="yes"), init)
        assert (chosen.get("condensate_load") is True) is enabled
