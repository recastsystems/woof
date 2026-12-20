"""Experimental fixed-clock acoustic counts survive import and resolution."""
import pytest

from woof import cli
from woof.namelist_import import import_namelists
from test_namelist_import import (
    INPUT_TEXT, WPS_TEXT, _fixed_through_adaptive_input, _generic_hierarchy_pair,
    _load, _pair,
)


def _with_sound(text, values):
    return text.replace("&dynamics\n", f"&dynamics\n time_step_sound = {values},\n")


def _counts(tmp_path, text):
    return [dc.run.time_step_sound for dc in _load(tmp_path, text).domains]


@pytest.mark.parametrize("values, expected", [
    ("4, 6", [4, 6]),
    ("6", [6, 4]),
    ("6, 0", [6, 4]),
    ("0, 8", [4, 8]),
])
def test_child_count_and_unassigned_tail(tmp_path, values, expected):
    pair = _pair(tmp_path, inp=_with_sound(INPUT_TEXT, values))
    text, report = import_namelists(*pair, domain_sound_steps=True)
    assert _counts(tmp_path, text) == expected
    assert any("experimental" in s and "time_step_sound" in s
               for s in report.notices)
    # Without the option, the unmodified shared count still reaches both grids.
    original, _ = import_namelists(*pair)
    assert _counts(tmp_path, original) == [expected[0]] * 2


@pytest.mark.parametrize("values, said", [("4, 6", True), ("4, 4", False), ("4", False)])
def test_without_the_option_a_nest_count_not_taken_is_named(tmp_path, values, said):
    _, report = import_namelists(*_pair(tmp_path, inp=_with_sound(INPUT_TEXT, values)))
    lines = [line for line in report.notices if "every domain takes d01's count" in line]
    assert len(lines) == int(said)
    assert not said or ("[4, 6]" in lines[0] and "--domain-sound-steps" in lines[0])


def test_auto_uses_each_grids_time_and_space_ratios(tmp_path):
    wps, inp = _generic_hierarchy_pair(tmp_path, 3)
    inp.write_text(inp.read_text().replace("parent_time_step_ratio = 1, 3, 3",
                                           "parent_time_step_ratio = 1, 2, 3"))
    text, _ = import_namelists(wps, inp, domain_sound_steps=True)
    # 60 s at 12 km, then 30 and 20 s at 4 km.
    assert _counts(tmp_path, text) == [4, 6, 4]


def test_auto_uses_the_nested_footprint(tmp_path):
    # Same dt/dx. The largest mass factors are 1.385 on the parent and
    # 1.284 on the child, on opposite sides of the 4/6 threshold.
    pair = _pair(tmp_path, wps=WPS_TEXT.replace("39.7", "79.0"))
    text, _ = import_namelists(*pair, domain_sound_steps=True)
    assert _counts(tmp_path, text) == [6, 4]


def test_automatic_grandchild_of_explicit_child(tmp_path):
    wps, inp = _generic_hierarchy_pair(tmp_path, 3)
    for path, root in ((wps, 1), (inp, 0)):
        source = path.read_text().replace(
            f"parent_id = {root}, 1, 1", f"parent_id = {root}, 1, 2")
        source = source.replace("1, 40, 40", "1, 40, 17").replace(
            "1, 30, 30", "1, 30, 17")
        if path == inp:
            source = source.replace("4000.0, 4000.0", "4000.0, 1333.3333333333333")
            source = source.replace("parent_time_step_ratio = 1, 3, 3",
                                    "parent_time_step_ratio = 1, 3, 2")
            source = _with_sound(source, "4, 8, 0")
        path.write_text(source)
    text, _ = import_namelists(wps, inp, domain_sound_steps=True)
    # 10 s at 4/3 km on the third grid.
    assert _counts(tmp_path, text) == [4, 8, 6]


@pytest.mark.parametrize("invalid", ["-2", "3", "4.5", ".true."])
def test_invalid_child_never_disappears_into_root(tmp_path, invalid):
    pair = _pair(tmp_path, inp=_with_sound(INPUT_TEXT, f"4, {invalid}"))
    with pytest.raises(ValueError, match="time_step_sound.*d02"):
        import_namelists(*pair, domain_sound_steps=True)


def test_adaptive_clock_still_chooses_from_the_live_step(tmp_path):
    source = _fixed_through_adaptive_input(90).replace(" cudt = 5, 0,", " cudt = 0, 0,")
    pair = _pair(tmp_path, inp=_with_sound(source, "4, 6"))
    original, _ = import_namelists(*pair)
    text, report = import_namelists(*pair, domain_sound_steps=True)
    assert text == original
    assert _load(tmp_path, text).root.run.use_adaptive_time_step
    assert any("adaptive" in s and "time_step_sound" in s for s in report.notices)


def test_import_command_propagates_domain_sound_steps(tmp_path):
    wps, inp = _pair(tmp_path, inp=_with_sound(INPUT_TEXT, "4, 6"))
    output = tmp_path / "imported.toml"
    assert cli.main(["import-namelist", str(wps), str(inp), "--domain-sound-steps",
                     "--output", str(output)]) == 0
    assert _counts(tmp_path, output.read_text()) == [4, 6]


def test_import_requires_pair_for_domain_sound_steps(tmp_path, capsys):
    wps, _ = _pair(tmp_path)
    assert cli.main(["import-namelist", str(wps), "--domain-sound-steps"]) == 2
    assert "--domain-sound-steps requires" in capsys.readouterr().err
