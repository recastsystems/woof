"""The boundary door's --physics-mode (IN4, IN5, IN6).

exact is named to an engine that speaks --physics-mode (rw_mpas_lbc reads a missing flag as correct) and
adds nothing for one that does not; correct is the default.  An engine that would
silently ignore the flag is not handed it: the series is native case 9 and the door receipt names IN4,
IN5 and IN6 as gaps, printed loudly (woof.hex.correct_mode: a named gap, never a refusal).
"""
from __future__ import annotations

import argparse
import stat
import sys

import pytest

from woof.hex.hrrr_intermediate import IntermediateRefusal, add_lbc_parser
from woof.hex import correct_mode
from woof.hex.lbc_producer import lbc_physics_mode, lbc_physics_mode_args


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
    assert [row["finding"] for row in record["gaps"]] == ["IN4", "IN5", "IN6"]
    err = capsys.readouterr().err
    assert "CORRECT MODE: named gap IN4 NOT APPLIED" in err and "CORRECT MODE: named gap IN5 NOT APPLIED" in err
    assert [row["slot"] for row in record["gaps"]] == ["lateral_boundary"] * 3


def test_correct_on_an_engine_that_speaks_it_records_the_findings(tmp_path):
    argv, record = lbc_physics_mode(_engine(tmp_path, NEW_ABI), "correct")
    assert argv == ["--physics-mode", "correct"]
    assert record["applied"] == ["IN4", "IN5", "IN6"] and record["gaps"] == []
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
    assert settle_lbc_record(record, [{"corrections": ["IN4", "IN5", "IN6"]}]) == record
    with pytest.warns(correct_mode.CorrectModeGapWarning, match="IN6"):
        older = settle_lbc_record(record, [{"corrections": ["IN4", "IN5", "IN6"]}, {"corrections": ["IN4", "IN5"]}])
    assert older["applied"] == ["IN4", "IN5"]
    assert [row["finding"] for row in older["gaps"]] == ["IN6"] and older["gaps"][0]["applied"] is False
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
