"""CCPP TKE-EDMF at a positive bldt: the held TKE and extra-species rates survive a restart mid-interval.

THE BREAKAGE: before the held rates rode the restart manifest, a run restarted
between two boundary-layer calls would resume with no TKE or extra-species
rate for the remaining steps of the interval, and its words would part from
the straight run's.  bldt is one step (hex's column seam) and three steps
(a WOOF-ArWen run holding the rates across steps).
"""
from __future__ import annotations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")


@pytest.mark.parametrize("steps_per_call", [1, 3])
def test_restart_between_pbl_calls_matches_the_straight_run(tmp_path, steps_per_call):
    from test_restart import _assert_restart_equal, _physics_state
    from woof.core.dycore import run_steps
    from woof.core.physics import satmedmf_held_scalar_names
    from woof.io import restart

    def make():
        return _physics_state(cp, bl_pbl_physics=901, bldt=steps_per_call * 10.0 / 60.0)

    reference, cfg, driver = make()
    held = satmedmf_held_scalar_names(cfg, reference)
    assert held[0] == "tke_edmf"
    run_steps(reference, cfg, 1)        # the PBL ran at step 1; with three steps a call, steps 2-3 hold its rates
    tke_after_one = cp.asnumpy(reference.tke_edmf).copy()
    mid = restart.write_restart(tmp_path / "mid.npz", reference, cfg)
    with np.load(mid, allow_pickle=False) as data:
        keys = set(data.files)
    for name in held:
        assert any(key.endswith(f"pbl_tendencies/extra_scalars/{name}") for key in keys), name
    fresh, cfg2, _ = make()
    restart.restore_restart(mid, fresh, cfg2)
    run_steps(reference, cfg, 4)
    run_steps(fresh, cfg2, 4)
    a = restart.write_restart(tmp_path / "reference.npz", reference, cfg)
    b = restart.write_restart(tmp_path / "resumed.npz", fresh, cfg2)
    _assert_restart_equal(a, b)
    tke = cp.asnumpy(reference.tke_edmf)
    assert np.isfinite(tke).all() and not np.array_equal(tke, tke_after_one), "tke_edmf did not advance"
