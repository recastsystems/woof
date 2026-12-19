"""The global driver's default card budget (WOOF-RDA 1.2.8): each rank's share of its card less 1 GiB, at most 60.

1.2.7 held the default at 60 GiB, below the tape arena's threshold of 64: at 92 and 84 the 15 km globe on 8 x 96 GB
cards ran out of card memory at the first adjoint. 1.2.8 sizes the arena beside the step scratch and the reverse's
kernel stack, and keeps that stack wherever an arena is made, but on its release box the 15 km globe with one rank on
each 96 GB card still ran out of card memory in the TEMPO reverse at the card share (94 GiB, a 52 GiB arena). The
default is the card share, at most 60, so no default run takes the arena; smaller cards and shared cards get their
share as before. 1.2.9 makes the arena after the first reverse step (tests/test_arena_physics_reverse.py); the default
stays below it until the 15 km globe has run with that arena.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from woof_rda.vram_need import (CARD_MARGIN_GIB, GLOBAL_DEFAULT_BUDGET_CAP_GIB, card_share_budget_gib,
                                global_default_budget_gib)

PKG = Path(__file__).resolve().parents[1] / "woof_rda"
DRIVER = PKG / "engines/global_4dvar/native_15km_8gpu_4dvar.py"
ENGINE = PKG / "engines/fourdvar/hbm_adjoint_engine.py"
CARD_96_GIB = 97_887 / 1024.0          # a 96 GB card
CARD_32_GIB = 32_607 / 1024.0          # a 32 GB card


def _default(src: str, flag: str):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args \
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == flag:
            for kw in node.keywords:
                if kw.arg == "default":
                    return ast.literal_eval(kw.value)
    raise AssertionError(f"{flag} has no default in {DRIVER.name}")


def test_the_default_budget_is_the_capped_card_share():
    src = DRIVER.read_text()
    assert _default(src, "--max-vram-gib") is None
    assert "global_default_budget_gib(card_total_gib, card_ranks)" in src
    assert '"card_ranks": [gpu_ids.count(g) for g in gpu_ids]' in src


def test_the_card_share():
    assert card_share_budget_gib(CARD_96_GIB, 1) == pytest.approx(CARD_96_GIB - CARD_MARGIN_GIB)
    assert card_share_budget_gib(CARD_96_GIB, 2) == pytest.approx(CARD_96_GIB / 2 - CARD_MARGIN_GIB)
    assert card_share_budget_gib(0.5, 1) == 0.0
    assert global_default_budget_gib(CARD_96_GIB, 1) == GLOBAL_DEFAULT_BUDGET_CAP_GIB == 60.0
    assert global_default_budget_gib(CARD_96_GIB, 2) == pytest.approx(CARD_96_GIB / 2 - CARD_MARGIN_GIB)
    assert global_default_budget_gib(CARD_32_GIB, 1) == pytest.approx(CARD_32_GIB - CARD_MARGIN_GIB)


def test_no_default_run_is_on_the_arena():
    threshold = re.search(r"max_vram_gib >= ([0-9.]+)", ENGINE.read_text())
    assert threshold, "the arena's threshold moved: read hbm_adjoint_engine.py again"
    for card, ranks in ((CARD_96_GIB, 1), (CARD_96_GIB, 2), (CARD_32_GIB, 1), (192.0, 1)):
        assert global_default_budget_gib(card, ranks) < float(threshold.group(1))
