"""Item 68: the nest pages and the two-way advice say what the program does.

The support table said moving nests and two-way feedback were unsupported
and failed closed; the printed two-way advice still named mixed
parent/child microphysics as refused after the coupler retired that refusal.
"""
from __future__ import annotations

import re
from pathlib import Path

from woof.core.preflight import FEEDBACK_TWO_WAY_ADVISORY
from woof.namelist_import import NEST_GUARDS
from woof.wrf_moving_nests import SPECIFIED_KEYS

REPO = Path(__file__).resolve().parents[1]


def _rows():
    text = (REPO / "docs/community-support-matrix.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^\| ([^|]+?) \| (.+) \|$", text, re.M))


def test_the_advice_names_only_what_the_coupler_refuses():
    source = (REPO / "woof/core/nest.py").read_text(encoding="utf-8")
    assert "identical parent/child vertical level counts" in source
    assert "unequal vertical level counts" in FEEDBACK_TWO_WAY_ADVISORY
    # Retired in the coupler: it resolves a reverse transition instead.
    assert "resolve_reverse_microphysics_transition" in source
    assert "mixed parent/child microphysics feeds back" in FEEDBACK_TWO_WAY_ADVISORY.lower()
    assert "inventories" not in FEEDBACK_TWO_WAY_ADVISORY


def test_the_support_table_agrees_with_the_loader():
    rows = _rows()
    assert rows["Moving nests"].startswith("Implemented")
    for key in SPECIFIED_KEYS:
        assert f"`{key}`" in rows["Moving nests"]
    assert rows["Two-way feedback"].startswith("Implemented, experimental")
    assert rows["Vertical nest refinement"].startswith("Refused by name")
    assert NEST_GUARDS["vert_refine_method"][0] == 0
    assert not any("Unsupported" in value and ("Moving" in key or "feedback" in key)
                   for key, value in rows.items())
