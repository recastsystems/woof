"""The card table of the front page is what the doors ask of each card.

THE BREAKAGE (0.7.13): the front page said its first example needs a 32 GB card, from a price of an earlier release; the
120 km ``gfs_v17`` globe asks for 13,112 MiB and runs on a 16 GB card.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from woof.hex import card_fit, mesh_point

ROOT = Path(__file__).resolve().parents[1]
CARDS = ("10gb", "12gb", "16gb", "24gb", "32gb")
#: What a driver and a CUDA context keep of a card's nameplate, at most, on the classes read up to 32 GB (964 MiB).
KEPT_MIB = 1000
#: words of the row, columns, time step, suite, one region or the globe
ROWS = (
    ("Globe, 240 km, `gfs_v17` (default)", 10_242, 1200.0, "gfs_v17", False),
    ("Globe, 120 km, `convection_permitting`", 40_962, 720.0, "convection_permitting", False),
    ("Globe, 120 km, `gfs_v17` (default)", 40_962, 720.0, "gfs_v17", False),
    ("Globe, 60 km, `convection_permitting`", 163_842, 360.0, "convection_permitting", False),
    ("Globe, 60 km, `gfs_v17` (default)", 163_842, 360.0, "gfs_v17", False),
    ("Region, 3 km, radius 200 km, `convection_permitting` (default)", 25_456, 18.0, "convection_permitting", True),
    ("Region, 937.5 m, radius 100 km, `convection_permitting` (default)", 57_940, 5.0, "convection_permitting", True),
)


def price(name, cells, dt, suite, regional):
    card = mesh_point.resolve_card(name)
    fit = card_fit.by_card_count(cells, card=card, levels=55, dt_seconds=dt, hours=1.0, suite=suite, regional=regional)
    return card, round(next(e for e in fit["by_cards"] if int(e["cards"]) == 1)["required_free_mib"])


def row(words, cells, dt, suite, regional):
    asked = {}
    for name in CARDS:
        card, need = price(name, cells, dt, suite, regional)
        if need + KEPT_MIB <= card["nameplate_mib"]:
            asked[name] = need
    low, high = min(asked.values()), max(asked.values())
    span = f"{low:,} MiB" if low == high else f"{low:,} to {high:,} MiB, by card"
    return f"| {words} | {span} | {next(iter(asked))[:-2]} GB |"


@pytest.fixture
def plain_run(monkeypatch):
    # The test session computes strictly; a plain run does not, and the two are priced apart.
    for name in [name for name in os.environ if name.endswith("NUMERICS") or "FAST" in name or "FWD_SPEED" in name]:
        monkeypatch.delenv(name)


@pytest.mark.parametrize("spec", ROWS, ids=lambda spec: spec[0])
def test_a_row_is_what_the_door_asks(spec, plain_run):
    line = row(*spec)
    for page in (ROOT / "README.md", ROOT.parent / "README.md"):
        if page.is_file():
            assert line in page.read_text(encoding="utf-8").splitlines(), f"put this row in {page.name}:\n{line}"


@pytest.mark.parametrize("name", CARDS)
def test_the_manual_asks_what_the_door_asks(name, plain_run):
    """THE BREAKAGE (0.7.15 before its release): chapter 6 listed the binary64 prices, 5,876 MiB for a run that asks 8,539."""

    cells = []
    for spec in (ROWS[2], ROWS[1], ROWS[4], ROWS[3]):
        card, need = price(name, *spec[1:])
        cells.append(f"{need:,}" + ("" if need + KEPT_MIB <= card["nameplate_mib"] else ", refused"))
    line = f"| {name[:-2]} GB | " + " | ".join(cells) + " |"
    page = ROOT / "docs/manual/06-forecast.md"
    assert line in page.read_text(encoding="utf-8").splitlines(), f"put this row in {page.name}:\n{line}"
