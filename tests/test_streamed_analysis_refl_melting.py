"""A streamed domain's analysis REFL_10CM asks each scheme's melting rule as the resident road does.

THE BREAKAGE.  The bot's 256 x 256 x 50 3 km Morrison member (2026-12-12 04 UTC) run streamed through host memory in
16 tiles (``[tiles] mode = 'auto'``) wrote a t=0 wrfout whose REFL_10CM differed from the resident run's at 964,789 of
3,211,264 points, by up to 15.7 dBZ; every other variable and the +1 h file were byte-identical.  The streamed analysis
frame is diagnosed on host-staged slabs (``woof.core.refl.analysis_refl_10cm``), and each slab was stamped with
``refl10cm_from_melting = refl_melting_for(state)``: the WSM6/Thompson rule, which keeps WRF's melting term on every
ARW state.  That explicit True overrode Morrison's own rule (``morrison_refl_melting_for``: off unless exact mode)
and TEMPO's (off unless the state sets it), so the streamed t=0 frame took WRF's melting-particle kernel where the
resident road, diagnosing the state itself, took the dry Rayleigh sum.  A slab now carries only what the state
itself says (an explicit switch, or the MPAS seam's default off), so every scheme resolves the same answer on both
roads.
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from woof import correct_mode
from woof.config import RunConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("GPUWM_WRF_EXACT") == "1",
    reason="under GPUWM_WRF_EXACT=1 the analysis frame is WRF's own initial array, not diagnosed")

_TINY = dict(nx=8, ny=6, nz=4, dx=1000.0, dy=1000.0, ztop=10000.0,
             dt=1.0, run_seconds=10.0, moist=True, mp_physics=10)
_SHAPE = (3, 75, 8)


def _answers(state, cfg):
    """What each scheme's REFL_10CM would decide about the melting term for ``state``."""
    from woof.core.refl import morrison_refl_melting_for, refl_melting_for
    return {"morrison": morrison_refl_melting_for(state, cfg),
            "wsm6_thompson": refl_melting_for(state),
            # woof.core.tempo_runtime reflectivity(): getattr(state, "refl10cm_from_melting", False)
            "tempo": bool(getattr(state, "refl10cm_from_melting", False))}


def _streamed(state):
    qv = np.ones(_SHAPE, dtype=np.float32)
    state._streamed_domain = SimpleNamespace(
        store={"state/qv": qv},
        _geography={"setup/thb": np.full(_SHAPE[0], 300.0, np.float32)})
    state.qv = np.ones((_SHAPE[0], 1, _SHAPE[2]), np.float32)   # the slab-height template
    return state


def _slab_answers(monkeypatch, state, cfg):
    """Run the streamed analysis staging with NumPy standing in for the card; return each slab's answers."""
    from woof.core.refl import analysis_refl_10cm
    monkeypatch.setitem(sys.modules, "cupy", SimpleNamespace(
        ascontiguousarray=np.ascontiguousarray, asarray=np.asarray,
        empty=np.empty, float32=np.float32, asnumpy=np.asarray))
    seen = []

    def diagnose(slab, cfg, *, frame=None):
        assert frame == "start"      # the frame's own rule (woof.core.refl.refl_melting_for)
        seen.append(_answers(slab, cfg))
        return np.zeros_like(slab.qv)
    monkeypatch.setattr("woof.core.state_reflectivity.diagnose", diagnose)
    analysis_refl_10cm(state, cfg, shape=_SHAPE)
    assert len(seen) == 2                                   # 64 + 11 rows
    return seen


def test_the_arw_state_carries_no_melting_switch():
    """The resident road hands the DomainState itself to the scheme rules, and it sets no switch."""
    from woof.core.state import DomainState
    assert not hasattr(DomainState, "refl10cm_from_melting")


def test_default_morrison_streamed_analysis_drops_the_melting_term_as_resident_does(monkeypatch):
    if correct_mode.STRICT:
        pytest.skip("a strict process forces exact mode")
    cfg = RunConfig(**_TINY)
    state = _streamed(SimpleNamespace())
    resident = _answers(state, cfg)
    assert resident == {"morrison": False, "wsm6_thompson": True, "tempo": False}
    for slab in _slab_answers(monkeypatch, state, cfg):
        assert slab == resident


def test_exact_mode_streamed_analysis_keeps_wrfs_routine_as_resident_does(monkeypatch):
    cfg = RunConfig(**_TINY, **correct_mode.resolve("exact").settings)
    state = _streamed(SimpleNamespace())
    resident = _answers(state, cfg)
    assert resident["morrison"] is True
    for slab in _slab_answers(monkeypatch, state, cfg):
        assert slab == resident


@pytest.mark.parametrize("explicit", (True, False))
def test_an_explicit_switch_on_the_state_reaches_every_slab(monkeypatch, explicit):
    cfg = RunConfig(**_TINY)
    state = _streamed(SimpleNamespace(refl10cm_from_melting=explicit))
    resident = _answers(state, cfg)
    assert set(resident.values()) == {explicit}
    for slab in _slab_answers(monkeypatch, state, cfg):
        assert slab == resident


def test_an_mpas_seam_state_keeps_its_default_off_on_every_slab(monkeypatch):
    from woof.core.refl import MPAS_SEAM_STATE_MODULE
    cfg = RunConfig(**_TINY, **correct_mode.resolve("exact").settings)
    state = _streamed(type("_ColumnBatchState", (), {"__module__": MPAS_SEAM_STATE_MODULE})())
    resident = _answers(state, cfg)
    assert resident == {"morrison": False, "wsm6_thompson": False, "tempo": False}
    for slab in _slab_answers(monkeypatch, state, cfg):
        assert slab == resident
