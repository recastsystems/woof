"""Unit tests for opt-in Thompson WOOF-ArWen column inner-step sub-cycling (Item #14)."""
from dataclasses import dataclass
import numpy as np
import pytest

from woof.core import thompson_substep as ts


@dataclass
class _FakeDiag:
    rainnc: np.ndarray
    rainncv: np.ndarray
    snownc: np.ndarray
    snowncv: np.ndarray
    graupelnc: np.ndarray
    graupelncv: np.ndarray
    sr: np.ndarray


def test_substep_plan_defaults_and_splits():
    assert ts.substep_plan(360.0, 0.0) == (1, 360.0)
    assert ts.substep_plan(150.0, 150.0) == (1, 150.0)
    assert ts.substep_plan(360.0, 150.0) == (3, 120.0)
    assert ts.substep_plan(720.0, 150.0) == (5, 144.0)
    with pytest.raises(ValueError):
        ts.substep_plan(0.0, 150.0)
    with pytest.raises(ValueError):
        ts.substep_plan(360.0, -10.0)


def test_apply_substepped_sums_step_increments_and_defers_reflectivity():
    calls = []
    running = {"rainnc": np.zeros(4), "snownc": np.zeros(4), "graupelnc": np.zeros(4)}

    def fake_step(state, cfg, dt_sub, refl_10cm_due=False):
        calls.append((dt_sub, refl_10cm_due))
        idx = len(calls)
        inc_r = np.full(4, 0.5 * idx)
        inc_s = np.full(4, 0.25 * idx)
        inc_g = np.full(4, 0.1 * idx)
        running["rainnc"] = running["rainnc"] + inc_r
        running["snownc"] = running["snownc"] + inc_s
        running["graupelnc"] = running["graupelnc"] + inc_g
        return _FakeDiag(
            rainnc=running["rainnc"].copy(), rainncv=inc_r,
            snownc=running["snownc"].copy(), snowncv=inc_s,
            graupelnc=running["graupelnc"].copy(), graupelncv=inc_g,
            sr=np.full(4, 0.1 * idx),
        )

    out = ts.apply_substepped(fake_step, None, None, 360.0, inner_seconds=150.0, refl_10cm_due=True)
    assert calls == [(120.0, False), (120.0, False), (120.0, True)]
    np.testing.assert_allclose(out.rainncv, np.full(4, 0.5 * (1 + 2 + 3)))
    np.testing.assert_allclose(out.snowncv, np.full(4, 0.25 * (1 + 2 + 3)))
    np.testing.assert_allclose(out.graupelncv, np.full(4, 0.1 * (1 + 2 + 3)))
    # Running totals must NOT be double-counted
    np.testing.assert_allclose(out.rainnc, np.full(4, 0.5 * (1 + 2 + 3)))
    # sr taken from last call
    np.testing.assert_allclose(out.sr, np.full(4, 0.3))


def test_apply_substepped_single_call_passthrough():
    seen = []

    def fake_step(state, cfg, dt_sub, refl_10cm_due=False):
        seen.append((dt_sub, refl_10cm_due))
        return "sentinel"

    assert ts.apply_substepped(fake_step, None, None, 150.0, inner_seconds=0.0, refl_10cm_due=True) == "sentinel"
    assert seen == [(150.0, True)]
