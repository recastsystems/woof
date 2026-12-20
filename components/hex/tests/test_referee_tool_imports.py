"""The native referee tools load the way the command loads them: by path, with no parent package.

THE BREAKAGE THIS PREVENTS (hex 0.7.6 and 0.7.7, found by the HX11 referee kit, 12 Dec 2026):
``woof hex physics-resources build --build-native-library`` from a checkout always stopped in
tools/native_dry_reference/thompson_tables.py with "attempted relative import with no known parent package":
woof.hex.mpasphys.native_library_build.referee_builder loads that file with spec_from_file_location, so its
``from .thompson_aero_v842 import AUXILIARY_SHA256`` had no package to be relative to.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REFEREE = ROOT / "tools/native_dry_reference"


def test_no_referee_tool_imports_relatively():
    offenders = []
    for path in sorted(REFEREE.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert offenders == [], offenders


def test_the_aerosol_auxiliary_builder_gets_past_its_import_when_loaded_by_the_command(tmp_path, monkeypatch):
    from woof.hex.mpasphys import native_library_build, resources_build
    if not (Path(native_library_build.__file__).resolve().parents[3] / "tools/native_dry_reference").is_dir():
        pytest.skip("installed without a source checkout: the referee tools are not shipped in the wheel")
    tables = native_library_build.referee_builder("thompson_tables")
    monkeypatch.setattr(tables.shutil, "which", lambda name: None)   # stop at the compiler check, after the import
    with pytest.raises(resources_build.PhysicsResourceError, match="GNU Fortran"):
        tables.build_thompson_aero_auxiliary(tmp_path / "cache", tmp_path / "tables", tmp_path / "CCN_ACTIVATE.BIN",
                                             offline=True)
