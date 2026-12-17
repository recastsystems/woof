"""The global driver's default card budget stays below the tape arena's threshold.

THE BREAKAGE THIS PREVENTS: at a budget of 64 GiB or more the adjoint engine preallocates a tape arena, and a run whose
ranks exchange halos tapes each step whole, so the arena leaves no room for the step scratch and the TEMPO reverse's
kernel stack. A plain run of the 15 km globe on 8 x 96 GB cards (WOOF-RDA 1.2.7 release box) ran out of card memory at
the first adjoint at the old default of 92 GiB, and at 84; at 60 it ran.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "woof_rda"
DRIVER = PKG / "engines/global_4dvar/native_15km_8gpu_4dvar.py"
ENGINE = PKG / "engines/fourdvar/hbm_adjoint_engine.py"


def _default(src: str, flag: str) -> float:
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args \
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == flag:
            for kw in node.keywords:
                if kw.arg == "default":
                    return float(ast.literal_eval(kw.value))
    raise AssertionError(f"{flag} has no default in {DRIVER.name}")


def test_default_budget_is_below_the_arena_threshold():
    threshold = re.search(r"max_vram_gib >= ([0-9.]+)", ENGINE.read_text())
    assert threshold, "the arena's threshold moved: read hbm_adjoint_engine.py again"
    default = _default(DRIVER.read_text(), "--max-vram-gib")
    assert default == 60.0
    assert default < float(threshold.group(1))
