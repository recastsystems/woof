"""CPU controls for the profile and layout census."""
import json

import pytest

pytest.importorskip("netCDF4")
from split_suites import suite_plan, prepared_case


def test_every_profile_needs_each_layout():
    cases = [("a", "single", "one"), ("a", "tree", "two"), ("b", "single", "three")]
    with pytest.raises(ValueError, match="missing.*b/tree"):
        suite_plan(["a", "b"], cases)
    assert suite_plan(["a", "b"], cases + [("b", "tree", "four")]) == [
        ("a", "single", "one"), ("a", "tree", "two"),
        ("b", "single", "three"), ("b", "tree", "four")]


@pytest.mark.parametrize("cases", [
    [("a", "single", "one")] * 2,
    [("b", "single", "one")],
    [("a", "single", "one"), ("a", "tree", "one")],
])
def test_reject_duplicate_or_unexpected_case(cases):
    with pytest.raises(ValueError):
        suite_plan(["a"], cases, ["single"])


@pytest.mark.parametrize("profiles", [[], ["a", "a"], "abc", [None]])
def test_invalid_profile_list(profiles):
    with pytest.raises(ValueError):
        suite_plan(profiles, [])


def test_no_interior_restart(tmp_path):
    config = tmp_path / "experiment.toml"
    config.write_text("[experiment]\nrun_seconds=3600\nrestart_interval_s=3600\n")
    receipt = tmp_path / "prepare-only.json"
    receipt.write_text(json.dumps({"schema": "gpuwm-go-prepare-only-v1",
                                   "experiment_config": str(config),
                                   "prepared_root": str(tmp_path)}))
    with pytest.raises(ValueError, match="restart_interval_s"):
        prepared_case(receipt)
