# SPDX-License-Identifier: Apache-2.0
"""The compiled reverse on hex 0.7.0's default dry step: the re-tiled kernels take their ruled kernel's rules, and
the fused kernels are switched back to their separate kernels only while the compiled route observes a step.

THE BREAKAGE: merged onto the 0.7.0 candidate, the observed step launched transport_vertical_flux_hoist,
acoustic_ru_chunk_v841, acoustic_damp_and_ru_chunk_v841 and acoustic_column_solve_fused_v841, none with a compiled
rule, so their tangents were never set and the door read FAIL. No card: source text, the rule manifest and the
environment only."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import pytest

from woof.hex.ad.compiled import forward_forms as ff

SRC = Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex"
FORWARD = [SRC / "cuda_transport.py", SRC / "cuda_acoustic_v841.py"]
MANIFEST = SRC / "ad" / "compiled" / "kernels" / "generated" / "manifest.json"
ENGINE = SRC / "ad" / "compiled" / "engine.py"


def _params(name: str) -> list[str]:
    for path in FORWARD:
        m = re.search(r"__global__ void " + name + r"\((.*?)\)\s*\{", path.read_text(), re.S)
        if m:
            return [" ".join(p.split()) for p in m.group(1).split(",")]
    raise AssertionError(f"{name}: no kernel of that name in the forward sources")


@pytest.mark.parametrize("alias", sorted(ff.KERNEL_ALIASES))
def test_a_retiled_kernel_takes_its_ruled_kernels_arguments_first(alias):
    canonical, n = ff.KERNEL_ALIASES[alias]
    rules = json.loads(MANIFEST.read_text())
    assert canonical in rules, f"{canonical} has no compiled rule"
    assert alias not in rules
    mine, theirs = _params(alias), _params(canonical)
    assert len(theirs) == n and mine[:n] == theirs, (alias, mine, theirs)
    assert all(p.startswith("const int ") for p in mine[n:]), mine[n:]   # trailing launch words only
    assert ff.canonical_kernel(alias) == canonical and ff.canonical_kernel(canonical) == canonical


def test_both_launch_hooks_and_the_observed_block_use_the_tables():
    text = ENGINE.read_text()
    assert text.count("kname = canonical_kernel(kname)") == 2
    assert "with unfused_forward():" in text


def test_the_fused_kernels_are_switched_off_only_inside_the_block(monkeypatch):
    from woof.hex import cuda_acoustic_v841 as acoustic
    monkeypatch.delenv("WOOF_HEX_FUSED_DAMP_RU", raising=False)
    monkeypatch.setenv("WOOF_HEX_FUSED_COL_SOLVE", "1")
    assert acoustic.fused_column_solve_enabled(55)
    with ff.unfused_forward():
        assert not acoustic.fused_column_solve_enabled(55)
        assert os.environ["WOOF_HEX_FUSED_DAMP_RU"] == "0"
        with ff.unfused_forward():   # a second rank observed at once
            pass
        assert os.environ["WOOF_HEX_FUSED_COL_SOLVE"] == "0"
    assert "WOOF_HEX_FUSED_DAMP_RU" not in os.environ and os.environ["WOOF_HEX_FUSED_COL_SOLVE"] == "1"


def test_ranks_in_threads_leave_the_environment_as_it_was(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_FUSED_DAMP_RU", raising=False)
    monkeypatch.delenv("WOOF_HEX_FUSED_COL_SOLVE", raising=False)
    inside, start = [], threading.Barrier(4)

    def rank():
        start.wait()
        with ff.unfused_forward():
            inside.append(os.environ.get("WOOF_HEX_FUSED_COL_SOLVE"))

    threads = [threading.Thread(target=rank) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert inside == ["0"] * 4
    assert "WOOF_HEX_FUSED_DAMP_RU" not in os.environ and "WOOF_HEX_FUSED_COL_SOLVE" not in os.environ


def test_the_forecast_never_imports_the_switch():
    for path in SRC.glob("cuda_*.py"):
        assert "forward_forms" not in path.read_text(), path
