"""hexcore imports nothing from the WOOF package: code ported from WOOF's hex lane names woof's modules.

THE BREAKAGE IT PREVENTS (hex 0.7.12 fold, 18 Dec 2026): the wind cell kernel ported from WOOF's speed lane kept
`__import__("woof.hip_backend")`. The CPU tests never reach that launch, and every default forecast on a card stopped
at its first physics step on the missing module (the 3 h hrrrv5 3 km gate run, rc 1 after 90 s).
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"
WOOF_IMPORT = re.compile(
    r"^\s*(?:from\s+woof(?:\.|\s)|import\s+woof(?:\.|\s|$))"
    r"|__import__\(\s*[\"']woof(?:\.|[\"'])"
    r"|import_module\(\s*[\"']woof(?:\.|[\"'])",
    re.MULTILINE)


def test_no_module_in_hexcore_imports_woof() -> None:
    found = []
    for path in sorted(SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        for match in WOOF_IMPORT.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            found.append(f"{path.relative_to(SRC)}:{line}: {match.group(0).strip()}")
    assert not found, "hexcore modules import the WOOF package:\n" + "\n".join(found)


def test_the_pattern_catches_each_import_form() -> None:
    for text in ("from woof.hip_backend import active", "import woof.netcdf_bridge", "import woof",
                 "x = __import__(\"woof.hip_backend\", fromlist=[\"active\"])",
                 "importlib.import_module('woof.hex')"):
        assert WOOF_IMPORT.search(text), text
    for text in ("from woof.hip_backend import active", "# woof_rda runner", "WOOF_HEX_X = 1",
                 "import woofer", "x = __import__(\"woof.hip_backend\", fromlist=[\"active\"])"):
        assert not WOOF_IMPORT.search(text), text
