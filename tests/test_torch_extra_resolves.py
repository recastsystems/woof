# SPDX-License-Identifier: Apache-2.0
"""`pip install "recast-woof[torch]"` resolves: the extra holds PyTorch below the release whose cuBLAS pin it cannot meet.

THE BREAKAGE (21 Dec 2026, Python 3.14): torch 2.16.0 pins nvidia-cublas 13.4.3.11 beside cuda-toolkit 13.2.2,
whose cuBLAS part, which gpu-cu13 asks for, is 13.4.1.3.  pip could not hold both, backtracked into source builds
of old cftime releases and stopped with "metadata-generation-failed"; with PyTorch held at 2.15.0 the same
requirements resolved (cuda-toolkit 13.2.2, cupy-cuda13x 14.3.0).  Read from PyPI's metadata of torch 2.16.0 and
cuda-toolkit 13.2.2; the resolution itself is woof hex's tools/check_extra_pairs.py, run at release.
"""
from __future__ import annotations

from pathlib import Path
import tomllib

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]


def test_the_torch_extra_takes_2_15_and_not_2_16():
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    torch = next(Requirement(r) for r in extras["torch"] if Requirement(r).name == "torch")
    assert torch.specifier.contains("2.15.0") and torch.specifier.contains("2.11.0")
    assert not torch.specifier.contains("2.16.0")
