"""The built wheel carries every file the package opens next to its own modules.

THE BREAKAGE THIS PREVENTS: recast-woof-rda 1.2.3 shipped without uf_zero_atomic_gather_ad.cu, which
tuned_dycore_ad.py reads by a path built from its own __file__; every 4dvar run from the wheel stopped at
start-up. The source tests passed because they read the source tree, not the wheel.

This test reads the WHEEL. It takes the wheel named by WOOF_RDA_WHEEL, or builds one from this folder with
`pip wheel --no-deps --no-build-isolation` (needs setuptools), and fails when a file is missing from it:
  1. every file under woof_rda/ in the source tree that is not Python (recipes, locks, kernel sources, VERSION);
  2. every name joined onto a __file__-based folder in the package's code (`Path(__file__)...parent / "x.cu"`,
     and `NAME / "x.yaml"` where NAME was set from such a folder, in its own module or imported), with a
     suffix in SUFFIXES or the name VERSION, whether or not the source tree has the file.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG = REPO_ROOT / "woof_rda"
SUFFIXES = (".cu", ".cuh", ".json", ".yaml", ".yml", ".dat", ".txt", ".nc", ".npz", ".npy")

_DIR = r"\w*Path\(__file__\)(?:\.resolve\(\))?((?:\.parent)+)"
INLINE = re.compile(_DIR + r"\s*/\s*[\"']([^\"']+)[\"']")
ALIAS = re.compile(r"^\s*(\w+)\s*=\s*" + _DIR + r"\s*$", re.M)


def _wanted(name: str) -> bool:
    return name == "VERSION" or name.endswith(SUFFIXES)


def _module_files():
    return sorted(p for p in PKG.rglob("*.py") if "__pycache__" not in p.parts)


def referenced_files() -> set[str]:
    """Package-relative paths (woof_rda/...) that the code joins onto a __file__-based folder."""
    out: set[str] = set()
    aliases: dict[str, Path] = {}
    texts = {p: p.read_text(encoding="utf-8") for p in _module_files()}
    for p, text in texts.items():
        for m in ALIAS.finditer(text):
            aliases.setdefault(m.group(1), p.parents[m.group(2).count(".parent") - 1])
        for m in INLINE.finditer(text):
            folder = p.parents[m.group(1).count(".parent") - 1]
            if _wanted(m.group(2)):
                out.add((folder / m.group(2)).relative_to(REPO_ROOT).as_posix())
    for p, text in texts.items():
        local = {m.group(1): p.parents[m.group(2).count(".parent") - 1] for m in ALIAS.finditer(text)}
        for name in set(aliases) | set(local):
            folder = local.get(name, aliases.get(name))
            for m in re.finditer(r"\b" + re.escape(name) + r"\s*/\s*[\"']([^\"']+)[\"']", text):
                if _wanted(m.group(1)):
                    out.add((folder / m.group(1)).relative_to(REPO_ROOT).as_posix())
    return out


def source_data_files() -> set[str]:
    return {p.relative_to(REPO_ROOT).as_posix() for p in PKG.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".py", ".pyc", ".pyo")}


@pytest.fixture(scope="module")
def wheel_members(tmp_path_factory) -> set[str]:
    given = os.environ.get("WOOF_RDA_WHEEL")
    if given:
        whl = Path(given)
    else:
        try:
            import setuptools  # noqa: F401
        except ImportError:
            pytest.skip("no WOOF_RDA_WHEEL and no setuptools to build one")
        out = tmp_path_factory.mktemp("wheel")
        subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q",
                        "-w", str(out), str(REPO_ROOT)], check=True)
        whl = next(out.glob("recast_woof_rda-*.whl"))
    with zipfile.ZipFile(whl) as z:
        return {n for n in z.namelist() if not n.endswith("/")}


def test_the_reader_finds_the_known_reads():
    refs = referenced_files()
    assert "woof_rda/engines/fourdvar/uf_zero_atomic_gather_ad.cu" in refs
    assert "woof_rda/VERSION" in refs
    assert "woof_rda/configs/CONFIG_SHA256SUMS.json" in refs
    assert "woof_rda/configs/fast_2026-12-07.yaml" in refs


def test_every_file_the_code_opens_by_path_is_in_the_wheel(wheel_members):
    missing = sorted(referenced_files() - wheel_members)
    assert missing == [], "files the package opens next to its modules, absent from the wheel: " + ", ".join(missing)


def test_every_non_python_package_file_is_in_the_wheel(wheel_members):
    missing = sorted(source_data_files() - wheel_members)
    assert missing == [], "package files absent from the wheel: " + ", ".join(missing)
