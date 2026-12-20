# SPDX-License-Identifier: Apache-2.0
"""--compiled-model regional-moist (EXPERIMENTAL) on a card. Without a case: the step tape's reset and its card
snapshot accounting. With a real regional case named by WOOF_HEX_REGIONAL_GRID, WOOF_HEX_REGIONAL_INIT and
WOOF_HEX_REGIONAL_CASE (a folder of the driving forecast's history files; WOOF_HEX_REGIONAL_START optional): the
model's forward is the same bytes before and after a reverse in one process, the reverse repeats byte for byte with
its gradients accumulated in binary64, the boundary zone's gradient is zero in every block, and the door's finite-difference check passes over a short window."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
try:
    _CARDS = cp.cuda.runtime.getDeviceCount()
except Exception:   # no driver or no visible card
    _CARDS = 0
if not _CARDS:
    pytest.skip("needs a CUDA card", allow_module_level=True)

from woof.hex.ad.compiled import engine as E   # noqa: E402
from woof.hex.ad.compiled.card_tape import CardTapeStepEngine   # noqa: E402


def test_the_step_tape_refuses_a_card_snapshot_it_cannot_hold_by_name():
    with pytest.raises(ValueError, match="strict_card needs offload_intermediates"):
        CardTapeStepEngine(strict_card=True)
    # The capture limit counts what the process's memory pool already holds, so the budget starts from what earlier
    # card tests in this process left there. THE BREAKAGE THIS PREVENTS: run after other card tests (the gpu_gates
    # order), 67,833,344 bytes were held and even a 64-byte snapshot was refused; alone the test passed.
    held = int(cp.get_default_memory_pool().used_bytes())
    eng = CardTapeStepEngine(offload_intermediates=True, strict_card=True, max_vram_bytes=held + (1 << 20),
                             card_cache_frac=(held + (1 << 19)) / (held + (1 << 20)))
    try:
        with pytest.raises(MemoryError, match="does not fit"):
            eng._copy_to_card(cp.zeros((1 << 20,), dtype=cp.float32))
        small = eng._copy_to_card(cp.ones((16,), dtype=cp.float32))
        assert small is not None and int(small.sum()) == 16 and eng.card_snap_hits == 1
    finally:
        eng.close()


def test_reset_step_keeps_the_engine_open_and_clears_the_step():
    a = cp.arange(12, dtype=cp.int32).reshape(6, 2)
    eng = CardTapeStepEngine(cells_on_edge=a, max_edges=6, offload_intermediates=True, strict_card=True,
                             precision="f32", grad_precision="f32")
    try:
        x = cp.ones((4, 3), dtype=cp.float32)
        h = eng.protect_state({"x": x})["x"]
        eng.add_grad(h, cp.full((4, 3), 2.0, dtype=cp.float32))
        assert float(eng.grad_view(h, create=False).sum()) == 24.0
        eng.reverse_all()
        eng.reset_step()
        assert not eng.closed and eng._next_bid == 1 and not eng._grad_by_root and E._OPEN_ENGINE() is eng
        eng.active = True
        with pytest.raises(RuntimeError, match="finished strict_card step"):
            eng.reset_step()
        eng.active = False
    finally:
        eng.close()
    assert E._OPEN_ENGINE is None


def test_interpolation_weights_and_masks():
    from woof.hex.ad.compiled import regional as R
    assert R.interpolation_weights([0.0, 900.0], -5.0) == [(0, 1.0)]
    assert R.interpolation_weights([0.0, 900.0], 1000.0) == [(1, 1.0)]
    (i0, w0), (i1, w1) = R.interpolation_weights([0.0, 900.0], 225.0)
    assert (i0, i1) == (0, 1) and abs(w0 - 0.75) < 1e-12 and abs(w1 - 0.25) < 1e-12
    assert R.interpolation_weights([0.0], 500.0) == [(0, 1.0)]
    cell, edge = R.interior_masks(np.array([0, 0, 1, 7]), np.array([0, 2, 0]))
    assert cell.tolist() == [1, 1, 0, 0, 0] and edge.tolist() == [1, 0, 1, 0]   # the padded slot is held too


_GRID = os.environ.get("WOOF_HEX_REGIONAL_GRID")
_INIT = os.environ.get("WOOF_HEX_REGIONAL_INIT")
_CASE = os.environ.get("WOOF_HEX_REGIONAL_CASE")
_START = os.environ.get("WOOF_HEX_REGIONAL_START")
real = pytest.mark.skipif(not (_GRID and _INIT and _CASE),
                          reason="needs WOOF_HEX_REGIONAL_GRID, WOOF_HEX_REGIONAL_INIT and WOOF_HEX_REGIONAL_CASE")


@real
def test_the_door_finite_difference_check_passes_on_the_real_case(tmp_path):
    # runs before the in-process real-case test: the door is a second process on the same card, and this process
    # holding a built model's memory beside it took the pair to 31,848 MiB on a 32 GB card (8 Dec, 30,120 cells)
    cp.get_default_memory_pool().free_all_blocks()
    words = [sys.executable, "-m", "woof.hex", "adjoint-test", "--reverse", "compiled", "--compiled-model",
             "regional-moist", "--grid", _GRID, "--init", _INIT, "--case", _CASE, "--steps", "5",
             "--levels", "1-20", "--out", str(tmp_path / "o")]
    if _START:
        words += ["--compiled-start", _START]
    r = subprocess.run(words, capture_output=True, text=True, timeout=3600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    rec = json.loads((tmp_path / "o" / "receipt.json").read_text())
    # the door's default accumulates the gradients in binary32: two reverses agree to rounding, not byte for byte
    assert rec["verdict"] == "PASS" and rec["grad_precision"] == "f32" and rec["zero_in_max_abs"] == 0.0
    assert rec["repeat_rel_l2"] <= rec["repeat_bar_f32"]
    assert rec["compiled_model"] == "regional-moist" and rec["experimental"] is True


@real
def test_forward_bytes_repeat_and_the_boundary_zone_on_the_real_case():
    from pathlib import Path
    from woof.hex.ad.compiled import regional_moist_door as rd
    from woof.hex.ad.compiled.regional import PROG_KEYS, RegionalMoistCompiledModel
    start = Path(_START or _INIT)
    dt = rd.default_dt(Path(_GRID), Path(_CASE))
    steps = 3
    series = rd.boundary_series(Path(_CASE), rd._file_time(start), steps * dt)
    # the byte-for-byte repeat holds with the gradients accumulated in binary64; the default binary32 accumulation
    # adds atomically in a different order each run and repeats only to rounding (the door's REPEAT_BAR_F32)
    model = RegionalMoistCompiledModel(Path(_GRID), Path(_INIT), start, dt=dt, boundary_series=series,
                                       max_vram_bytes=int(cp.cuda.runtime.memGetInfo()[0] * 0.92),
                                       grad_precision="f64")
    try:
        x0 = model.initial_state()
        a = model.forward_trajectory(x0, steps, store_for_adjoint=False)["endpoint"]
        traj = model.forward_trajectory(x0, steps)
        seed = {"rho_theta": cp.asarray(cp.random.default_rng(7).standard_normal(x0["rho_theta"].shape),
                                        dtype=cp.float32)}
        g1 = model.adjoint_trajectory(traj, {steps: seed})
        g2 = model.adjoint_trajectory(traj, {steps: seed})
        b = model.forward_trajectory(x0, steps, store_for_adjoint=False)["endpoint"]
        for k in PROG_KEYS:
            assert bool(cp.all(a[k].view(cp.uint32) == b[k].view(cp.uint32))), f"forward {k} moved after a reverse"
            assert bool(cp.all(g1[k].view(cp.uint32) == g2[k].view(cp.uint32))), f"reverse {k} does not repeat"
            assert not bool(cp.isnan(g1[k]).any()), k
        held, held_edges = model.bdy_cell_idx_d, model.bdy_edge_idx_d
        for k in ("rho", "rho_theta", "rho_w"):
            assert float(cp.max(cp.abs(g1[k][:, held]))) == 0.0, k
        assert float(cp.max(cp.abs(g1["rho_u"][:, held_edges]))) == 0.0
        assert float(cp.max(cp.abs(g1["scalars"][:, :, held]))) == 0.0
        assert float(cp.max(cp.abs(g1["rho_theta"]))) > 0.0
        assert model.metrics["kernels_without_rule"] == []
    finally:
        model.close()
