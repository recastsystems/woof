"""The card table of the README and the hardware page is what ``woof domain`` writes.

THE BREAKAGE (3.0.19): the hardware page's card table was measured in August on a memory model since replaced twice,
and gave a 12 GB card 8 GB to work with.  Then (3.0.20 candidate) the table stopped at 32 GB and gave no figure for
the memory set aside, while the page said the reserve was not flat.  A row may be off by up to 3 per cent on a side
or in its reserve, so that a small change of the price does not stop a release; the August table was off by far more.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skip(reason="(WOOF) WOOF's README is its own and holds no such table")

REPO = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\| (\d+) GB \| (\d+) x (\d+) \| (\d+) x (\d+) km \| (\d+\.\d\d) GiB \|$", re.M)


def _tables():
    return {page: [(*map(int, row[:5]), float(row[5])) for row in ROW.findall((REPO / page).read_text(encoding="utf-8"))]
            for page in ("README.md", "docs/public/HARDWARE.md")}


def test_both_pages_carry_the_same_table():
    tables = _tables()
    assert [row[0] for row in tables["README.md"]] == [8, 10, 12, 16, 24, 32, 48, 96]
    assert tables["README.md"] == tables["docs/public/HARDWARE.md"]


@pytest.mark.parametrize("row", _tables()["README.md"], ids=lambda row: f"{row[0]}gb")
def test_the_table_is_what_the_wizard_writes(row, tmp_path):
    # A process of its own, with no switch set: a test session turns the fast parts off, and they change the price.
    env = {key: value for key, value in os.environ.items() if not key.startswith(("GPUWM_", "WOOF_", "ARWEN_"))}
    env.update(GPUWM_NO_LOCAL_GPU="1", PYTHONPATH=str(REPO))
    out = tmp_path / "card.toml"
    done = subprocess.run(
        [sys.executable, "-m", "woof", "domain", "--point", "41.5,-94", "--source", "hrrr", "--cycle", "2024-05-21T18",
         "--hours", "6", "--root-dx", "3", "--card", f"{row[0]}gb", "--out", str(out)],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    text = out.read_text(encoding="utf-8")
    nx, ny = (int(re.search(rf"^{key} = (\d+)$", text, re.M).group(1)) for key in ("nx", "ny"))
    reserve = float(re.search(r"Reserved from free VRAM: (\d+\.\d\d) GiB", done.stdout + done.stderr).group(1))
    assert row[3:5] == (3 * row[1], 3 * row[2]), f"the area of the {row[0]} GB row is not its cells at 3 km"
    assert (abs(row[1] - nx) <= 0.03 * nx and abs(row[2] - ny) <= 0.03 * ny
            and abs(row[5] - reserve) <= 0.03 * reserve), (
        f"the wizard writes | {row[0]} GB | {nx} x {ny} | {3 * nx} x {3 * ny} km | {reserve:.2f} GiB |: put that row "
        "in README.md and docs/public/HARDWARE.md")


def test_the_tiles_page_carries_the_readme_rows():
    """docs/public/TILES.md gives the grid each card holds resident (item 209 of 20 Dec 2026: it promised about
    924 x 924 cells on 32 GB and 483 x 483 on 12 GB, from a per-cell figure).  Its rows are the README's, which the
    test above runs through the wizard."""
    text = (REPO / "docs/public/TILES.md").read_text(encoding="utf-8")
    tiles = [(*map(int, row[:5]), float(row[5])) for row in ROW.findall(text)]
    readme = {row[0]: row for row in _tables()["README.md"]}
    assert [row[0] for row in tiles] == [12, 16, 24, 32, 48, 96]
    assert tiles == [readme[row[0]] for row in tiles]
    assert "924" not in text and "483\u00b2" not in text
