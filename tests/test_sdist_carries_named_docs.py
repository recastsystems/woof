"""Every page the newest release note names ships in the source distribution.

Measured on the 3.0.8 candidate's sdist (built from 35cacda87c): its docs folder held 40 files and not
docs/adjoint.md or docs/ad-torch.md, while the release note, the README and the user guide sent readers to
both. A reader of the unpacked source found no page behind the link. This reads the `docs/...` pages the newest
CHANGELOG section names, and the pages the README names by relative path, and asks the file list setuptools builds
with MANIFEST.in applied (the same measurement as tests/test_sdist_carries_no_tests.py) for each.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.test_sdist_carries_no_tests import _sdist_files

REPO_ROOT = Path(__file__).resolve().parents[1]
DOC_PATH = re.compile(r"(?<![\w/.-])(docs/[A-Za-z0-9_./-]+\.md)\b")
RELATIVE_LINK = re.compile(r"\]\((?!https?://|#)([^)#\s]+\.md)")


def _newest_section() -> str:
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    parts = re.split(r"(?m)^## ", text)
    return parts[1]


def _named_pages() -> set[str]:
    named = set(DOC_PATH.findall(_newest_section()))
    named |= {m for m in RELATIVE_LINK.findall((REPO_ROOT / "README.md").read_text(encoding="utf-8"))
              if m.startswith("docs/")}
    return named


def test_the_named_pages_exist() -> None:
    missing = sorted(p for p in _named_pages() if not (REPO_ROOT / p).is_file())
    assert not missing, f"the newest release note or the README names pages the tree lacks: {missing}"


def test_the_sdist_carries_every_named_page(monkeypatch: pytest.MonkeyPatch) -> None:
    listed = _sdist_files(monkeypatch)
    named = _named_pages()
    # Recast WOOF: its newest release note and README are its own; the README's Documentation list links these
    # pages by relative path (the engine's release note named docs/adjoint.md, docs/ad-torch.md and docs/gfs-v17.md).
    assert {"docs/public/VERIFICATION.md", "docs/public/PIPELINE-STAGES.md"} <= named
    absent = sorted(p for p in named if p not in listed)
    assert not absent, f"pages the newest release note names but the sdist lacks (add them to MANIFEST.in): {absent}"
