"""The two-pass velocity unfolding on a sweep whose true winds and folds are known."""
from __future__ import annotations

import numpy as np

from woof_rda.obs.radar_3d_obs_builder import _dealias_sweep_vr


def _fold(v: np.ndarray, vn: float) -> np.ndarray:
    return ((v + vn) % (2.0 * vn)) - vn


def _sweep(nrad=360, ngates=400, vn=12.0, peak=30.0):
    az = np.radians(np.arange(nrad, dtype=np.float32))[:, None]
    r = np.linspace(0.0, 1.0, ngates, dtype=np.float32)[None, :]
    truth = (peak * np.cos(az) * (0.3 + r)).astype(np.float32)   # a uniform wind seen by the radar, stronger aloft
    return truth, _fold(truth, vn).astype(np.float32), np.full(nrad, vn, dtype=np.float32)


def test_background_close_to_truth_unfolds_every_gate():
    truth, raw, nyq = _sweep()
    bg = truth + np.random.default_rng(1).normal(0.0, 2.0, truth.shape).astype(np.float32)
    ok = np.ones(truth.shape, dtype=bool)
    out, st = _dealias_sweep_vr(raw, ok, bg, nyq)
    assert np.abs(out - truth).max() < 1e-3
    assert st["n_unfolded_bg"] > 0 and st["jumps_after"] == 0 and st["jumps_before"] > 0
    assert st["bg_rmse_after"] < st["bg_rmse_before"]


def test_continuity_pass_repairs_gates_a_poor_background_folded_wrong():
    truth, raw, nyq = _sweep()
    bg = truth.copy()
    bad = np.zeros_like(truth, dtype=bool)
    bad[100:103, 200:203] = True                                  # a patch where the background is off by 1.3 Vn
    bg[bad] += 1.3 * 12.0
    ok = np.ones(truth.shape, dtype=bool)
    out, st = _dealias_sweep_vr(raw, ok, bg, nyq)
    assert st["n_unfolded_spatial"] > 0
    assert np.abs(out[bad] - truth[bad]).max() < 1e-3


def test_invalid_gates_stay_out():
    truth, raw, nyq = _sweep(nrad=40, ngates=50)
    ok = np.ones(truth.shape, dtype=bool)
    ok[:, :10] = False
    nyq[5] = np.nan                                               # a radial with no RAD block
    out, st = _dealias_sweep_vr(raw, ok, truth, nyq)
    assert np.all(np.isnan(out[:, :10])) and np.all(np.isnan(out[5]))
    assert st["n_valid_gates"] == int(ok[:, 10:].sum()) - 40
