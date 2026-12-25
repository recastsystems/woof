"""The restored default path is stated in one form: every history variable word-identical.

3.0.13's CHANGELOG says ``WOOF_FAST_DEFAULTS=0`` restores the 3.0.12 default path with "every history
variable is word-identical to 3.0.12's (the files differ in the `GPUWM_VERSION` attribute)".  The README
and docs/regional-fast.md said "byte-identical" for the same state, which the files are not: their global
attributes differ.  This holds the user pages to the CHANGELOG's form.
"""

from __future__ import annotations

import re
from pathlib import Path

from _woof_snapshot import rules

REPO = Path(__file__).resolve().parents[1]


def _flat(path: str) -> str:
    return re.sub(r"\s+", " ", (REPO / path).read_text(encoding="utf-8"))


def test_readme_leaves_the_restored_path_to_the_page_that_states_it():
    """Where the README names the switch it says what 3.0.20's defaults leave true: it turns the fast parts off."""
    text = _flat("README.md")
    if rules():
        # Recast WOOF's front page says what the switch does and leaves the 3.0.12 comparison to regional-fast.md.
        assert "`WOOF_FAST_DEFAULTS=0` turns them off" in text and "byte-identical" not in text
        return
    assert ("`WOOF_FAST_DEFAULTS=0` restores the 3.0.12 default path: every history variable "
            "word-identical, the files differing in the `GPUWM_VERSION` attribute") in text


def test_regional_fast_page_states_the_restored_path_word_identical():
    text = _flat("docs/regional-fast.md")
    assert "byte-identical" not in text
    assert ("With all of them off (`WOOF_FAST_DEFAULTS=0` and none set) every history variable of a "
            "forecast is word-identical to one without them.") in text
    # 3.0.13 carried no default-on defect fix; a later release's stay on with the fast arithmetic off.
    assert ("On 3.0.13 every history variable of that run is word-identical to 3.0.12's default run "
            "(the files differ in the `GPUWM_VERSION` attribute). Defect fixes made since stay on.") in text


def test_changelog_3013_carries_the_form_the_pages_follow():
    from _woof_snapshot import engine_note
    note = engine_note("3.0.13")
    if note is None:
        import pytest
        pytest.skip("Recast WOOF's CHANGELOG links to the engine's notes")
    text = re.sub(r"\s+", " ", note)
    assert ("`WOOF_FAST_DEFAULTS=0` restores the 3.0.12 default path: every history variable is "
            "word-identical to 3.0.12's (the files differ in the `GPUWM_VERSION` attribute)") in text
