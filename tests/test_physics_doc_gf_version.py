"""PHYSICS.md describes the Grell-Freitas scheme a run gets by default.

The breakage it prevents (item 199 of 20 Dec 2026): the Grell-Freitas row described "whole GFDRV at the
WRF v4.6.1 boundary" while `cu_physics = 3` runs WRF v4.8.0's GFL (`cu_gf_version = "gfl_873b414"`) by
default, and the August "nearly silent" GFDRV figures read as the scheme's current behaviour.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

from _release_export import SNAPSHOT_BUILDER

REPO = Path(__file__).resolve().parents[1]


def _default_version() -> str:
    from woof.config import CU_GF_VERSIONS, RunConfig

    [field] = [f for f in dataclasses.fields(RunConfig) if f.name == "cu_gf_version"]
    assert field.default in CU_GF_VERSIONS
    return field.default


def test_the_row_names_the_running_default_first():
    text = (REPO / "docs/public/PHYSICS.md").read_text(encoding="utf-8")
    [row] = [line for line in text.splitlines() if line.startswith("| Grell-Freitas (scale-aware) | 3 |")]
    default = _default_version()
    assert f"The default, `{default}`" in row
    assert not row.split("|")[4].strip().startswith("whole GFDRV")
    if (REPO / SNAPSHOT_BUILDER).is_file():      # the public tree leaves the generator's page out
        assert (REPO / "tools/gfl_873b414/README.md").is_file()


def test_the_august_figures_name_the_scheme_they_measured():
    text = (REPO / "docs/public/PHYSICS.md").read_text(encoding="utf-8")
    start = text.index("Historical measurement of the previous scheme, GFDRV")
    paragraph = text[start:text.index("\n\n", start)]
    assert "2026-08-17" in paragraph and '"wrf_461"' in paragraph
    assert "nearly silent" in paragraph
