"""`woof domain --lake-model`: the front door to WRF's CLM lake.

Breakage it prevents: inland lakes holding their start water temperature
for a whole forecast with no way for a user to turn the ported lake model
on short of editing the emitted file by hand, and a plain run changing
when the flag is not given.
"""
import argparse

import pytest

TEXT = ('[experiment]\nname = "x"\n\n[shared]\nnz = 49\nsf_surface_physics = 2\n'
        '\n[[domain]]\ngrid_id = 1\n')


def _shared(text):
    return text.split("[shared]")[1].split("[[domain]]")[0]


def test_flag_absent_leaves_the_file_byte_for_byte():
    from woof.domain_wizard import with_lake_model
    assert with_lake_model(TEXT, None) == TEXT


def test_clm_writes_one_selector_into_shared():
    from woof.domain_wizard import with_lake_model
    out = with_lake_model(TEXT, "clm")
    lines = [l for l in _shared(out).splitlines() if l.startswith("sf_lake_physics")]
    assert lines == ["sf_lake_physics = 1"]
    assert "# Lake model: sf_lake_physics = 1" in _shared(out)
    # The [[domain]] table and everything outside [shared] are untouched.
    assert out.split("[[domain]]")[1] == TEXT.split("[[domain]]")[1]


def test_off_overrides_a_suite_that_turns_the_lake_on():
    from woof.domain_wizard import with_lake_model
    on = TEXT.replace("nz = 49\n", "nz = 49\nsf_lake_physics = 1\n")
    out = with_lake_model(on, "off")
    assert [l for l in _shared(out).splitlines()
            if l.startswith("sf_lake_physics")] == ["sf_lake_physics = 0"]


def test_quoted_shared_table_and_unknown_choice():
    from woof.domain_wizard import with_lake_model
    assert "sf_lake_physics = 1" in with_lake_model(TEXT.replace("[shared]", '["shared"]'), "clm")
    with pytest.raises(ValueError):
        with_lake_model(TEXT, "flake")
    with pytest.raises(ValueError):
        with_lake_model("[experiment]\n", "clm")


def test_the_domain_door_takes_the_flag():
    from woof.domain_wizard import LAKE_MODEL_CHOICES, register_cli
    parser = argparse.ArgumentParser()
    register_cli(parser.add_subparsers(dest="command"))
    sub = next(a for a in parser._subparsers._group_actions)
    domain = sub.choices["domain"]
    action = domain._option_string_actions["--lake-model"]
    assert tuple(action.choices) == tuple(LAKE_MODEL_CHOICES) == ("off", "clm")
    assert action.default is None
