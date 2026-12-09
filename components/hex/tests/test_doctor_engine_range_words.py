# SPDX-License-Identifier: Apache-2.0
"""doctor says where the installed engine stands against the declared range by reading its version."""
from woof.hex import doctor, engine_pin


def test_an_engine_under_the_floor_is_not_called_inside_the_range(monkeypatch):
    monkeypatch.setattr(doctor, "_engine_folded_into", lambda: None)
    floor = engine_pin.gpuwm_floor()
    major, minor, patch = (int(part) for part in floor.split("."))
    assert doctor._range_words(floor) == "inside this release's range"
    assert doctor._range_words(f"{major}.{minor}.{patch + 3}") == "inside this release's range"
    assert doctor._range_words(f"{floor}+local.1") == "inside this release's range"
    if patch:
        assert doctor._range_words(f"{major}.{minor}.{patch - 1}").startswith("OUTSIDE")
    assert doctor._range_words(f"{major}.{minor + 1}.0") == "inside this release's range"   # 0.7.3: to the next major
    assert doctor._range_words(f"{major + 1}.0.0").startswith("OUTSIDE")
    assert doctor._range_words(None) == "against this release's range"
    assert doctor._range_words("not-a-version") == "against this release's range"
    assert doctor._engine_where(floor) == f"inside this release's range ({engine_pin.gpuwm_requirement()})"


def test_an_engine_folded_into_this_distribution_is_not_called_outside_the_range(monkeypatch):
    """THE BREAKAGE: a build that folds the engine into this package's own distribution printed, on a plain install,
    "<build> 1.2.2 is installed, OUTSIDE this release's range, which pip would not have installed", read cold as a
    broken install: the folded engine carries the build's version, which the separate engine range does not order."""
    monkeypatch.setattr(doctor, "_engine_folded_into", lambda: "folded-build")
    words = doctor._engine_where("1.2.2")
    assert "OUTSIDE" not in words and "pip would not" not in words
    assert words == "in the same distribution as this package (folded-build), so the separate engine range does not apply to it"


def test_folding_is_read_from_the_installed_distributions(monkeypatch):
    import importlib.metadata as metadata

    # (Recast WOOF) the engine and the hex model are both the import name woof, provided by one distribution
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {"woof": ["recast-woof"]})
    assert doctor._engine_folded_into() == "recast-woof"
    monkeypatch.setattr(metadata, "packages_distributions", lambda: {})
    assert doctor._engine_folded_into() is None
