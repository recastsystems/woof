# SPDX-License-Identifier: Apache-2.0
"""The compiled derivative rules of the dry v841 dynamical core step: tangent and adjoint CUDA kernels (NVRTC only)."""
from __future__ import annotations

from pathlib import Path

KERNEL_DIR = Path(__file__).resolve().parent
GENERATED_DIR = KERNEL_DIR / "generated"
INCLUDE_DIR = KERNEL_DIR / "include"


def include_dir() -> str:
    """The folder of the shared device headers the compiled rules include (shipped in the package)."""
    return str(INCLUDE_DIR)
