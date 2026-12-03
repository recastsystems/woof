"""Word-for-word checks of the opt-in fused RK stage face mass (WOOF_STAGE_FACE_FLUX).

With the switch on, ``stage_fluxes`` gathers the face column mass inside the
couple-momentum kernel.  Its ru, rv and Omega must be the default path's words
on every boundary kind, mapped and unmapped, flat and terrain, and on singleton
axes; strided input, strict numerics and an attached launch observer keep the
default path.
"""
from dataclasses import replace

import numpy as np
import pytest

from conftest import requires_gpu

SWITCH = "WOOF_STAGE_FACE_FLUX"

BOUNDARIES = [{}, {"open_x": True}, {"open_y": True}, {"open_x": True, "open_y": True},
              {"specified": True}, {"nested": True}]


def _words(fields):
    import cupy as cp
    return [cp.asnumpy(field).view(np.uint32).copy() for field in fields]


def _eager(state, cfg):
    """The face mass and coupling as separate FP32 CuPy operations."""
    import cupy as cp

    from woof.core import dycore

    mu = state.total_mu()
    mux = 0.5 * (mu + cp.roll(mu, 1, axis=1))
    mux = cp.concatenate([mux, mux[:, :1]], axis=1)
    muy = 0.5 * (mu + cp.roll(mu, 1, axis=0))
    muy = cp.concatenate([muy, muy[:1, :]], axis=0)
    if cfg.open_x or cfg.specified or cfg.nested:
        mux[:, 0], mux[:, -1] = mu[:, 0], mu[:, -1]
    if cfg.open_y or cfg.specified or cfg.nested:
        muy[0, :], muy[-1, :] = mu[0, :], mu[-1, :]
    c1, c2 = state.c1h[:, None, None], state.c2h[:, None, None]
    ru = (c1 * mux[None] + c2) * state.u
    rv = (c1 * muy[None] + c2) * state.v
    if state.has_msf:
        ru /= state.msfu[None]
        rv /= state.msfv[None]
    return _words((ru, rv, dycore._omega_ref(state, cfg, ru, rv)))


def _count_fused(monkeypatch):
    from woof.core import dycore

    original = dycore._couple_momentum_faces_kernel
    calls = []

    def recorded(has_msf, stagger, boundary):
        calls.append((has_msf, stagger, boundary))
        return original(has_msf, stagger, boundary)

    monkeypatch.setattr(dycore, "_couple_momentum_faces_kernel", recorded)
    return calls


def _state(shape, mapped=True, terrain=True, boundary=None):
    from woof.verify.npref import random_acoustic_state

    nz, ny, nx = shape
    state, cfg = random_acoustic_state(seed=422, nz=nz, ny=ny, nx=nx,
                                       hill_height=80.0 if terrain else 0.0,
                                       msf_amp=0.08 if mapped else 0.0)
    return state, replace(cfg, **(boundary or {}))


@pytest.mark.gpu
@requires_gpu
@pytest.mark.parametrize("shape", [(8, 1, 11), (8, 9, 1), (8, 1, 1), (8, 5, 13)])
@pytest.mark.parametrize("mapped,terrain", [(False, False), (True, False),
                                           (False, True), (True, True)])
@pytest.mark.parametrize("boundary", BOUNDARIES)
def test_fused_face_flux_words(monkeypatch, shape, mapped, terrain, boundary):
    from woof.core.dycore import stage_fluxes

    state, cfg = _state(shape, mapped, terrain, boundary)
    monkeypatch.delenv(SWITCH, raising=False)
    calls = _count_fused(monkeypatch)
    default = _words(stage_fluxes(state, cfg))
    assert calls == []
    monkeypatch.setenv(SWITCH, "1")
    fused = _words(stage_fluxes(state, cfg))
    assert [c[1] for c in calls] == ["x", "y"]
    for name, got, want, eager in zip(("ru", "rv", "ww"), fused, default, _eager(state, cfg)):
        np.testing.assert_array_equal(want, eager, err_msg=f"default {name}")
        np.testing.assert_array_equal(got, want, err_msg=f"fused {name}")


@pytest.mark.gpu
@requires_gpu
def test_switch_off_words_mean_off(monkeypatch):
    from woof.core.dycore import stage_fluxes

    state, cfg = _state((6, 7, 9), boundary={"specified": True})
    calls = _count_fused(monkeypatch)
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv(SWITCH, value)
        stage_fluxes(state, cfg)
    assert calls == []


@pytest.mark.gpu
@requires_gpu
def test_strided_input_keeps_default_path(monkeypatch):
    from woof.core.dycore import stage_fluxes

    state, cfg = _state((6, 5, 13))
    state.u = state.u[:, :, ::-1]
    expected = _eager(state, cfg)
    calls = _count_fused(monkeypatch)
    monkeypatch.setenv(SWITCH, "1")
    for got, want in zip(_words(stage_fluxes(state, cfg)), expected):
        np.testing.assert_array_equal(got, want)
    assert calls == []


@pytest.mark.gpu
@requires_gpu
def test_launch_observer_keeps_recorded_kernel(monkeypatch):
    """The regional adjoint's recorder knows gpuwm_couple_momentum only."""
    from woof.core import dycore, launch_observer

    state, cfg = _state((6, 5, 13), boundary={"open_x": True})
    calls = _count_fused(monkeypatch)
    seen = []

    def observer(when, kernel, args, kwargs):
        if when == "before":
            seen.append(kernel.name)

    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(launch_observer, "OBSERVER", observer)
    dycore.stage_fluxes(state, cfg)
    assert calls == []
    assert seen.count("gpuwm_couple_momentum") == 2


@pytest.mark.gpu
@requires_gpu
def test_strict_numerics_keeps_default_path(monkeypatch):
    """Strict mode forms WRF's own face rule and stored inverse map factor."""
    from woof.core import dycore

    state, cfg = _state((6, 5, 13))
    ru = state.scratch(state.u.shape, "rk_ru")
    rv = state.scratch(state.v.shape, "rk_rv")
    mu = state.total_mu()
    monkeypatch.setenv(SWITCH, "1")
    assert dycore._stage_face_flux_direct(state, mu, ru, rv)
    monkeypatch.setattr(dycore, "WRF_EXACT", True)
    assert not dycore._stage_face_flux_direct(state, mu, ru, rv)


def test_unknown_stagger_refused():
    pytest.importorskip("cupy")
    from woof.core import dycore

    with pytest.raises(ValueError, match="stagger"):
        dycore._couple_momentum_faces_kernel(False, "z", False)
