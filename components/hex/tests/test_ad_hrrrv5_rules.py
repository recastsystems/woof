# SPDX-License-Identifier: Apache-2.0
"""The opt-in hrrrv5 window rules reach a user through one switch, off by default.

`--hrrrv5-rules experimental` on the four adjoint doors (and `words=["--hrrrv5-rules", "experimental"]` through
woof.hex.ad_session.SensitivitySession) gives the recorder's coverage and the window runner the rules of the hrrrv5
drop: the forecast route's paired tendency add (add_pair_inplace_f32) and the six HAILCAST diagnostic kinds. Without
it, coverage, the window's environment and the recording's environment are what they were before the rules existed.
THE BREAKAGE THIS PREVENTS: rules the release's check has not yet run on its rows changing what a default window does,
and a plan sealed with the rules failing in a window run without them at the first such launch.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import ad_doors as d
from woof.hex.ad.record import coverage

DOORS = ("tangent", "adjoint-test", "sensitivity", "param-grad")
TREE = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    d.add_ad_parsers(parser.add_subparsers(dest="command"))
    return parser


@pytest.mark.parametrize("door", DOORS)
def test_every_adjoint_door_takes_the_switch_and_it_is_off_by_default(door):
    parser = _parser()
    off = parser.parse_args([door, "--out", "o"])
    on = parser.parse_args([door, "--out", "o", "--hrrrv5-rules", "experimental"])
    assert off.hrrrv5_rules == "shipped" and not d.hrrrv5_rules_on(off)
    assert on.hrrrv5_rules == "experimental" and d.hrrrv5_rules_on(on)
    with pytest.raises(SystemExit):
        parser.parse_args([door, "--out", "o", "--hrrrv5-rules", "on"])


def test_one_word_names_the_switch_for_the_door_the_coverage_and_the_runner():
    assert d.HRRRV5_RULES_ENV == coverage.HRRRV5_RULES_ENV == "AD_HRRRV5_RULES"
    # (WOOF) the runner's Rust source is hex's (rust/hexad); WOOF folds the built runner only (the helper archive), as
    # tests/test_ad_external_tendency.py says for the same file
    runner = TREE / "rust/hexad/src/runner/wrules.rs"
    if not runner.is_file():
        pytest.skip("rust/hexad is not folded into WOOF; the runner ships built in the helper archive")
    wrules = runner.read_text()
    assert 'pub const HRRRV5_RULES_ENV: &str = "AD_HRRRV5_RULES";' in wrules
    listed = wrules.split("pub const HRRRV5_INACTIVE: &[&str] = &[", 1)[1].split("];", 1)[0]
    assert {w.strip().strip('"') for w in listed.replace("\n", " ").split(",") if w.strip()} \
        == coverage.HRRRV5_RULES - {"add_pair_inplace_f32", "ozone_time_pair", "mynn_pre_rp1", "mynn_post_rp1"}
    assert '"add_pair_inplace_f32" if !self.kernels.contains_key(f) && hrrrv5_rules_on() =>' in wrules


@pytest.mark.parametrize("kind", sorted(coverage.HRRRV5_RULES))
def test_coverage_counts_the_rules_only_with_the_switch(kind, monkeypatch):
    monkeypatch.delenv(coverage.HRRRV5_RULES_ENV, raising=False)
    assert kind not in coverage.WINDOW_RULES
    if kind not in coverage.checked_kinds() and kind not in coverage.held_by_name() and not coverage._no_float_word(kind):
        assert coverage.why_covered(kind) is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "0")
    if kind not in coverage.checked_kinds() and kind not in coverage.held_by_name() and not coverage._no_float_word(kind):
        assert coverage.why_covered(kind) is None
    monkeypatch.setenv(coverage.HRRRV5_RULES_ENV, "1")
    assert coverage.why_covered(kind) is not None


def test_a_runner_without_the_rules_is_named(tmp_path):
    old = tmp_path / "ad-binder-old"
    old.write_bytes(b"\x7fELF ... rule:axpy ...")
    new = tmp_path / "ad-binder-new"
    new.write_bytes(b"\x7fELF ... AD_HRRRV5_RULES ...")
    assert coverage.runner_lacks(["add_pair_inplace_f32", "hail_psd"], old) == ["add_pair_inplace_f32", "hail_psd"]
    assert coverage.runner_lacks(["add_pair_inplace_f32", "hail_psd"], new) == []


def test_the_word_sets_the_window_and_the_recording_environment_only_when_asked(capsys):
    row = {"record_env": {"X": "1"}, "window_env": {"Y": "2"}}
    ctx = SimpleNamespace(route_env={"AD_IM_MODEL": "full"}, row=dict(row))
    d.hrrrv5_rules_word(ctx, SimpleNamespace(hrrrv5_rules="shipped"), "adjoint-test")
    assert ctx.route_env == {"AD_IM_MODEL": "full"} and ctx.row == row
    assert capsys.readouterr().out == ""
    d.hrrrv5_rules_word(ctx, SimpleNamespace(hrrrv5_rules="experimental"), "adjoint-test")
    assert ctx.route_env == {"AD_IM_MODEL": "full", "AD_HRRRV5_RULES": "1"}
    assert ctx.row["record_env"] == {"X": "1", "AD_HRRRV5_RULES": "1"}
    assert ctx.row["window_env"] == {"Y": "2"}
    assert "experimental" in capsys.readouterr().out


def test_a_plan_sealed_with_the_rules_is_refused_by_name_without_the_switch(tmp_path):
    (tmp_path / "derivative-coverage.json").write_text(json.dumps({"rule_kinds": ["upper_cam_f32", "hail_psd"]}))
    with pytest.raises(d.AdDoorError, match="--hrrrv5-rules experimental"):
        d.refuse_plan_needs_hrrrv5_rules(tmp_path, SimpleNamespace(hrrrv5_rules="shipped"))
    d.refuse_plan_needs_hrrrv5_rules(tmp_path, SimpleNamespace(hrrrv5_rules="experimental"))
    (tmp_path / "derivative-coverage.json").write_text(json.dumps({"rule_kinds": ["upper_cam_f32"]}))
    d.refuse_plan_needs_hrrrv5_rules(tmp_path, SimpleNamespace(hrrrv5_rules="shipped"))
    d.refuse_plan_needs_hrrrv5_rules(tmp_path / "missing", SimpleNamespace(hrrrv5_rules="shipped"))


def test_the_python_session_reaches_the_switch_through_its_words():
    from woof.hex import ad_session
    import inspect
    assert "words" in inspect.signature(ad_session.SensitivitySession.__init__).parameters
    args = _parser().parse_args(["sensitivity", "--out", "o", "--session", "on", "--hrrrv5-rules", "experimental"])
    assert d.hrrrv5_rules_on(args)


def test_grell_freitas_cumulus_runs_on_its_kernel_set_and_nothing_is_refused_at_the_door():
    """--cumulus cu_grell_freitas has a derivative kernel set (CUMULUS_KSETS; tests/test_ad_cumulus_gf.py), so the
    door no longer refuses it by name; New Tiedtke and no --cumulus pass as before. THE BREAKAGE THE OLD REFUSAL
    PREVENTED (a 12-minute whole-card recording ending in a seal defect that did not name the scheme, 3 km hrrrv5
    storm box, 2026-11-26) is now prevented by the kernel set's rows and, on a row without them, a refusal by name."""
    d.refuse_cumulus(argparse.Namespace(cumulus="cu_grell_freitas"), "adjoint-test")
    assert "cu_grell_freitas" in d.CUMULUS_KSETS
    d.refuse_cumulus(argparse.Namespace(cumulus=None), "adjoint-test")
    d.refuse_cumulus(argparse.Namespace(cumulus="cu_ntiedtke"), "adjoint-test")
    d.refuse_cumulus(argparse.Namespace(), "tangent")
    assert set(d.CUMULUS_REFUSED) <= set(d.CUMULUS_SCHEMES)
