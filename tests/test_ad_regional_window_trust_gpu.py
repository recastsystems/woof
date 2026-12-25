# SPDX-License-Identifier: Apache-2.0
"""``woof sensitivity`` says how far its gradient holds, and a window past 5 minutes stays exact unless asked.

The command printed a gradient without a word on a window where it predicted 271 times the forecast's change
(docs/adjoint-linear-window.md).  Now it runs the window again from the start moved along the gradient, both
ways, and prints the ratio; the header keeps it.  The forecast is the engine's own in every run.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from conftest import requires_gpu


def _sens(tmp_path, steps, *extra):
    out = tmp_path / f"s{steps}.npz"
    proc = subprocess.run([sys.executable, "-m", "woof", "sensitivity", "storm32", "--steps", str(steps),
                           "--measure", "thp:0-9,8-23,8-23", "--out", str(out), *extra],
                          capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    with np.load(out) as z:
        meta = json.loads(str(z["__meta__"]))
    return proc, meta


@requires_gpu
def test_the_command_says_how_far_its_gradient_holds_and_a_long_window_stays_exact(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    proc, meta = _sens(tmp_path, 6)
    assert "how far it holds: " in proc.stdout
    trust = meta["trust"]
    assert trust["verdict"] in ("good", "rough", "bad") and len(trust["rows"]) == 2
    assert all(np.isfinite(r["ratio"]) and r["predicted"] > 0 for r in trust["rows"])
    assert "approximate" not in meta
    proc, meta = _sens(tmp_path, 24, "--check", "off")            # 6 minutes: exact unless switches are named
    assert "pbl_top" not in meta.get("approximate", "") and "limiters" not in meta.get("approximate", "")
    assert "trust" not in meta and "how far it holds" not in proc.stdout
