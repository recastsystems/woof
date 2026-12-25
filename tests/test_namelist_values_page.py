"""What the manual says imports is what the importer takes.

CONFIGURATION, PHYSICS, DATA, DOWNSCALE and storm-nests told WRF users that the
adaptive time step, moist theta, Jensen-ISHMAEL, a fifth domain and deep columns
are refused; the engine runs all of them.  The table of accepted values is now
written from the importer's own tables.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from woof import namelist_contract as contract
from woof.namelist_import import namelist_refusals

DOCS = Path(__file__).parents[1] / "docs"


def test_the_page_is_written_from_the_importer():
    page = DOCS / "public" / "WRF-NAMELIST-VALUES.md"
    assert page.read_text(encoding="utf-8") == contract.values_page(), (
        "run: python -m woof.namelist_contract --page docs/public/WRF-NAMELIST-VALUES.md")


@pytest.mark.parametrize("group, key, value", [
    ("dynamics", "use_theta_m", 1), ("dynamics", "use_theta_m", 0),
    ("domains", "use_adaptive_time_step", True), ("physics", "mp_physics", 55)])
def test_a_setting_the_manual_called_refused_imports(group, key, value):
    wps, namelist = contract._base_pair()
    namelist = deepcopy(namelist)
    column = namelist[group].get(key, [None])
    namelist[group][key] = [value] * max(1, len(column))
    problems = [str(problem) for problem in namelist_refusals(wps, namelist)]
    assert not [text for text in problems if key in text], problems


def test_no_page_repeats_the_old_refusals():
    text = {name: (DOCS / name).read_text(encoding="utf-8") for name in (
        "public/CONFIGURATION.md", "public/PHYSICS.md", "public/DATA.md",
        "public/DOWNSCALE.md", "storm-nests.md", "cli-reference.md")}
    for old in ("adaptive time step, `use_theta_m = 1`, non-SINT",
                "refused by name (it ran Morrison", "max_dom = 4", "max_dom=4",
                "<= 128, so `nz = 120`"):
        assert not [name for name, body in text.items() if old in body], old
