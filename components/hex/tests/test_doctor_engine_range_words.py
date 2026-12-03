# SPDX-License-Identifier: Apache-2.0
"""doctor says where the installed engine stands against the declared range by reading its version."""
from woof.hex import doctor, engine_pin


def test_an_engine_under_the_floor_is_not_called_inside_the_range():
    floor = engine_pin.gpuwm_floor()
    major, minor, patch = (int(part) for part in floor.split("."))
    assert doctor._range_words(floor) == "inside this release's range"
    assert doctor._range_words(f"{major}.{minor}.{patch + 3}") == "inside this release's range"
    assert doctor._range_words(f"{floor}+local.1") == "inside this release's range"
    if patch:
        assert doctor._range_words(f"{major}.{minor}.{patch - 1}").startswith("OUTSIDE")
    assert doctor._range_words(f"{major}.{minor + 1}.0").startswith("OUTSIDE")
    assert doctor._range_words(None) == "against this release's range"
    assert doctor._range_words("not-a-version") == "against this release's range"
