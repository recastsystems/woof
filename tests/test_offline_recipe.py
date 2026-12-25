"""The offline install recipe names its version.

pip answers a requirement it cannot meet with an older release: on free-threaded Python 3.14t, for which wrf-rust
publishes no wheel, ``pip download 'recast-woof[all-cu13]'`` quietly collected gpuwm 1.0.0.
"""
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md")])
#: A wheel folder is collected for a machine that cannot fetch what is missing.
OFFLINE = re.compile(r"^.*pip (?:download|install .*--no-index).*woof.*$", re.M)


@pytest.mark.parametrize("page", [page for page in PAGES if OFFLINE.search(page.read_text(encoding="utf-8"))],
                         ids=lambda page: page.name)
def test_every_offline_line_pins_gpuwm(page):
    for line in OFFLINE.findall(page.read_text(encoding="utf-8")):
        assert re.search(r"woof(\[[\w,-]+\])?==\d+\.\d+\.\d+", line), line


def test_the_recipe_installs_on_every_supported_python():
    """The extras it names bring no package that lacks a free-threaded wheel."""
    lines = OFFLINE.findall((ROOT / "docs/public/SETUP.md").read_text(encoding="utf-8"))
    assert len(lines) == 2
    assert {re.search(r"recast-woof\[([\w,-]+)\]", line)[1] for line in lines} <= {"gpu-cu12", "gpu-cu13"}
