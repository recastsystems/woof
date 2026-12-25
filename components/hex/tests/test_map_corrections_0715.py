"""The recipes of the map programs are whole, and the known issues name no fault that was repaired."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("script", ["build_s2s_diagnostics.sh", "build_s2s_renderer.sh", "build_chemistry_converter.sh"])
def test_the_build_scripts_are_whole(script):
    """Two patches added side by side once shared one ``fi``, and the script ended inside its own ``if``."""
    checked = subprocess.run(["bash", "-n", str(ROOT / "tools" / script)], capture_output=True, text=True)
    assert checked.returncode == 0, checked.stderr


def test_the_false_arctic_line_is_no_longer_a_known_issue():
    assert "near 80 N" not in (ROOT / "docs" / "known-issues.md").read_text(encoding="utf-8")
