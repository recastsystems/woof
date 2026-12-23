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


def test_a_patch_where_the_background_is_wrong_goes_to_its_neighbours_fold():
    """The background is off by 1.4 Nyquist velocities over 40 x 90 gates, as HRRR was off the Carolina coast on 19 Dec 2026."""
    truth, raw, nyq = _sweep()
    bg = truth.copy()
    bg[100:140, 200:290] += 1.4 * 12.0
    out, _ = _dealias_sweep_vr(raw, np.ones(truth.shape, dtype=bool), bg, nyq)
    assert np.abs(out - truth).max() < 1e-3


def test_an_echo_apart_from_the_others_takes_the_background_fold():
    truth, raw, nyq = _sweep()
    ok = np.zeros(truth.shape, dtype=bool)
    ok[10:60, 20:120] = ok[200:260, 250:380] = True
    noisy = _fold(truth + np.random.default_rng(3).normal(0.0, 1.5, truth.shape), 12.0).astype(np.float32)
    out, _ = _dealias_sweep_vr(noisy, ok, truth + 5.0, nyq)
    assert np.abs(out - truth)[ok].max() < 8.0


def test_one_noisy_gate_does_not_tie_two_echoes_together():
    """A 0 m/s and a 7 m/s echo with one gate of 13.6 m/s between them: through it the smaller one ended 24 m/s off."""
    vr, ok = np.full((100, 100), np.nan, dtype=np.float32), np.zeros((100, 100), dtype=bool)
    ok[0:50, :] = ok[51:69, :] = ok[50, 40] = True
    vr[0:50], vr[51:69], vr[50, 40] = 0.0, 7.0, _fold(np.float32(13.6), 12.0)
    truth = np.where(np.arange(100)[:, None] < 50, 0.0, 7.0) * np.ones((1, 100), dtype=np.float32)
    out, _ = _dealias_sweep_vr(vr, ok, truth.astype(np.float32), np.full(100, 12.0, dtype=np.float32))
    assert (np.abs(out - truth)[ok] > 1.0).sum() <= 1


def test_the_two_ends_of_a_sector_are_not_neighbours():
    """A live chunk covers 0 to 120 degrees; echoes at its two ends do not touch."""
    az = (np.arange(240) * 0.5 + 0.25).astype(np.float32)
    truth = np.broadcast_to((20.0 * np.cos(np.radians(az)))[:, None], (240, 200)).astype(np.float32)
    ok = np.zeros(truth.shape, dtype=bool)
    ok[:60] = ok[180:] = True
    raw, nyq = _fold(truth, 12.0).astype(np.float32), np.full(240, 12.0, dtype=np.float32)
    out, _ = _dealias_sweep_vr(raw, ok, truth, nyq, az)
    assert np.abs(out - truth)[ok].max() < 1e-3
