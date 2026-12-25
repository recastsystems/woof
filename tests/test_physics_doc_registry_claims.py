"""The public physics pages say what the physics registry records about WRF comparisons.

The breakage it prevents (item 197 of 20 Dec 2026): docs/public/PHYSICS.md said P3 with droplet
number (mp=51) "matches all 87,614 computed words" of native WRF while the registry records that a
retained recapture differs in 545 of them and calls the exact claim unqualified; it said Milbrandt-Yau
(mp=9) had "no oracle" while the registry records a bit-identical column oracle; and it said mp=28 was
"still no template's default", though it is the default suite's microphysics from 1 to 4 km.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHYSICS = REPO / "docs" / "public" / "PHYSICS.md"
MANUAL = REPO / "docs" / "manual" / "03-physics.md"


def _warnings(option: str) -> str:
    registry = json.loads((REPO / "woof" / "physics_registry_v2.json").read_text(encoding="utf-8"))
    return " ".join(registry["components"]["microphysics"]["options"][option]["warnings"])


def _row(text: str, prefix: str) -> str:
    rows = [line for line in text.splitlines() if line.startswith(prefix)]
    assert len(rows) == 1, (prefix, rows)
    return rows[0]


def test_mp51_states_the_recapture_difference_the_registry_records():
    assert "545/87614" in _warnings("p3-mp51").replace(" ", "").replace("in545", "545")
    row = _row(PHYSICS.read_text(encoding="utf-8"), "| P3 prognostic droplet number | 51 |")
    assert "545 of the 87,614" in row
    assert "matches all 87,614 computed words" not in row


def test_milbrandt_states_the_bitwise_column_oracle_and_no_trajectory():
    assert "COLUMN ORACLE: BITWISE" in _warnings("milbrandt2mom-mp9")
    text = PHYSICS.read_text(encoding="utf-8")
    row = _row(text, "| Milbrandt-Yau 2-moment | 9 |")
    assert "no oracle has been run" not in row.lower()
    assert "bit-identical" in row and "no forecast-trajectory comparison" in row
    assert "**No oracle has been run.**" not in text
    manual_row = _row(MANUAL.read_text(encoding="utf-8"), "| Milbrandt-Yau 2-moment | 9 |")
    assert "no oracle has been run" not in manual_row


def test_mp28_is_described_as_the_default_suite_microphysics():
    from woof.physics_menu import default_profile_for

    suite = default_profile_for("gfs", 3000.0, 1)
    assert "mp28" in suite
    text = PHYSICS.read_text(encoding="utf-8")
    assert "It is still no template's default" not in text
    assert "never picks it on its own" not in text
    assert suite in _row(MANUAL.read_text(encoding="utf-8"), "| Thompson aerosol-aware | 28 |")
