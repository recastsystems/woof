# SPDX-License-Identifier: Apache-2.0
"""The resident physics' scalar sinf/cosf come from the platform's C library, Windows included.

THE BREAKAGE THIS PREVENTS (0.7.15 Windows wheel, 21 Dec 2026): ``CDLL(find_library('m') or None)`` has no libm to
find on Windows and ``CDLL(None)`` raises there, so every global forecast on Windows stopped as it began
("TypeError: argument of type 'NoneType' is not iterable" in initialize_directions)."""
from __future__ import annotations

import numpy as np

from woof.hex.mpasphys import framework_init_v842 as framework


def test_windows_takes_the_universal_c_runtime(monkeypatch):
    opened = []
    monkeypatch.setattr(framework.sys, "platform", "win32")
    monkeypatch.setattr(framework.ct, "CDLL", lambda name: opened.append(name) or name)
    assert framework.c_math() == "ucrtbase" and opened == ["ucrtbase"]


def test_linux_keeps_its_libm_and_the_directions_are_unit_vectors():
    library = framework.c_math()
    assert hasattr(library, "sinf") and hasattr(library, "cosf")
    east, north = framework.initialize_directions(np.array([0.5, 1.0], dtype=np.float32),
                                                  np.array([0.25, 2.0], dtype=np.float32))
    assert east.dtype == np.float32 and east.shape == (3, 2)
    np.testing.assert_allclose(np.sqrt((east * east).sum(axis=0)), 1.0, rtol=1e-6)
    np.testing.assert_allclose(np.sqrt((north * north).sum(axis=0)), 1.0, rtol=1e-6)
