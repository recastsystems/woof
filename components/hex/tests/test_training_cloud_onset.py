import json
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.training_cloud_onset import apply


def test_frozen_radius_keeps_other_levels_and_live_cloud_water(tmp_path):
    selected = np.array([[0, 1], [0, 0]], dtype=np.uint8)
    center = np.array([[2.5, 6.6], [15., 20.]], dtype=np.float32)
    cap = SimpleNamespace(mode="record", directory=tmp_path, onsets=[])
    base = center.copy()
    apply(cap, 9, np, selected, base)
    assert np.array_equal(center, base)
    for step in (-1., 1.):
        live = center + np.float32(step)
        signed_onset = 1 - selected
        replay = SimpleNamespace(mode="replay", directory=tmp_path, onsets=[], expected_onsets=cap.onsets)
        apply(replay, 9, np, signed_onset, live)
        assert np.array_equal(live, center + step * (1 - selected))
        assert replay.onsets[0]["different_live_onsets"] == 4
    (tmp_path / "new-cloud-radius-0009.mask.u8").write_bytes(b"changed")
    with pytest.raises(ValueError, match="differs"):
        apply(SimpleNamespace(mode="replay", directory=tmp_path, onsets=[], expected_onsets=cap.onsets),
              9, np, selected, base)


def test_extinction_limits_and_native_table():
    from woof.hex.training_cloud_onset import extinction_mask, native_liquid_cutoff
    r1 = native_liquid_cutoff(np.array([8., 9., 1e-12]), (("other", (2,)), ("r1", (1,))))
    qc = np.array([0., r1, 8e-11, 1e-9, 2e-9, 4e-10, 4e-10, 4e-10], np.float32)
    pbl = np.array([[1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 9e-10, 2e-9, 1e-4],
                    [1., 1., .8, 1., 1., 1., 1., 0.]], np.float32)
    assert extinction_mask(qc, pbl, r1).tolist() == [False, False, True, True, False, False, False, False]


def test_extinction_union_masks_transpose_and_signed_reruns(tmp_path):
    onset = np.array([False, True, False])
    extinction = np.array([True, False, False])
    r = np.array([15.64723, 6.60, 9.30], np.float32)
    cap = SimpleNamespace(mode="record", directory=tmp_path, onsets=[], hold_extinction_radius=True)
    apply(cap, 9, np, onset, r.copy(), extinction=extinction)
    assert cap.onsets[0]["selected"] == 2 and cap.onsets[0]["extinction_selected"] == 1
    a = np.array([2., -1., 4.], np.float32)
    u = np.array([-2., 3., 2.], np.float32)
    def forced(offset):
        signed = r + offset*u
        rep = SimpleNamespace(mode="replay", directory=tmp_path, onsets=[], expected_onsets=cap.onsets)
        apply(rep, 9, np, ~onset, signed, extinction=~extinction)
        return signed
    transpose = np.where(onset | extinction, 0, a)
    fd = float(a @ (forced(.5)-forced(-.5)))
    assert float(transpose @ u) == fd
