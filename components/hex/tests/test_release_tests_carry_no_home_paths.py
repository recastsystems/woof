"""No shipped test file spells a home folder literally.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 audit, 2 Dec 2026): two test files in the source distribution carried synthetic
home-folder paths as literals, so every scan of the published package for machine paths reported them. A test that
needs such a path assembles it from parts at run time.
"""
from __future__ import annotations

import re
from pathlib import Path

TESTS = Path(__file__).resolve().parent
# Assembled from parts so this file does not match itself.
HOME = re.compile(("/(?:ho" + "me|Us" + "ers)/[A-Za-z0-9._-]+/").encode())


def test_no_test_file_spells_a_home_folder():
    found = []
    for path in sorted(TESTS.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            for number, line in enumerate(path.read_bytes().splitlines(), start=1):
                if HOME.search(line):
                    found.append(f"{path.relative_to(TESTS)}:{number}")
    assert not found, found
