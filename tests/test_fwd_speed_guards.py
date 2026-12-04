"""Unit tests for GPUWM_FWD_SPEED=1 and fast forward sub-switch guards."""
from __future__ import annotations

import pathlib
import pytest

from woof.core import gfs_radiation_fast as grf
from woof.core import gfs_v17_pool_f32 as pool

_ENV_VARS = (
    "GPUWM_FWD_SPEED",
    "WOOF_GFS_V17_FP32_POOL",
    "WOOF_GFS_V17_FAST_FORWARD",
    "GPUWM_RRTMGP_FAST_FLOAT",
)


def _clear_env(monkeypatch):
    for k in _ENV_VARS:
        monkeypatch.delenv(k, raising=False)


def test_switches_off_by_default_and_explicit_zero(monkeypatch):
    _clear_env(monkeypatch)
    assert pool.fp32_pool_enabled("fast") is False
    assert pool.fast_forward_enabled("fast") is False
    assert grf.fast_float_enabled("fast") is False
    assert pool.fp32_pool_enabled("strict") is False
    assert pool.fast_forward_enabled("strict") is False
    assert grf.fast_float_enabled("strict") is False

    for k in _ENV_VARS:
        monkeypatch.setenv(k, "0")
    assert pool.fp32_pool_enabled("fast") is False
    assert pool.fast_forward_enabled("fast") is False
    assert grf.fast_float_enabled("fast") is False
    assert pool.fp32_pool_enabled("strict") is False
    assert pool.fast_forward_enabled("strict") is False
    assert grf.fast_float_enabled("strict") is False


def test_master_switch_enables_fast_mode_subswitches(monkeypatch):
    _clear_env(monkeypatch)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    assert pool.fp32_pool_enabled("fast") is True
    assert pool.fast_forward_enabled("fast") is True
    assert grf.fast_float_enabled("fast") is True

    monkeypatch.setenv("GPUWM_RRTMGP_FAST_FLOAT", "0")
    assert grf.fast_float_enabled("fast") is False
    assert pool.fast_forward_enabled("fast") is True


@pytest.mark.parametrize("var", _ENV_VARS)
def test_strict_numerics_refuses_master_and_every_subswitch(monkeypatch, var):
    _clear_env(monkeypatch)
    monkeypatch.setenv(var, "1")
    if var in ("GPUWM_FWD_SPEED", "WOOF_GFS_V17_FP32_POOL"):
        with pytest.raises(ValueError, match="strict"):
            pool.fp32_pool_enabled("strict")
    if var in ("GPUWM_FWD_SPEED", "WOOF_GFS_V17_FAST_FORWARD"):
        with pytest.raises(ValueError, match="strict"):
            pool.fast_forward_enabled("strict")
    if var in ("GPUWM_FWD_SPEED", "GPUWM_RRTMGP_FAST_FLOAT"):
        with pytest.raises(ValueError, match="strict"):
            grf.fast_float_enabled("strict")


def test_every_shape_runs_in_fast_mode_and_strict_is_still_refused(monkeypatch):
    """3.0.9 refused fast mode on every GFS v17 shape it had not measured; since 3.0.10 any shape runs."""
    _clear_env(monkeypatch)
    shapes = (
        (163842, 55, None), (163842, 55, 163842), (327681, 55, 655362), (670000, 55, 2621442),
        (655362, 55, 655362),    # 30 km on one card
        (327681, 127, 655362),   # 30 km two cards, L127
        (2621442, 55, 2621442),  # 15 km on one card
        (436907, 55, 2621442),   # 15 km on six cards
        (40962, 55, None),       # 120 km
        (163842, 127, None),     # 60 km L127
        (59419, 59, None),       # a regional 3 km mesh
    )
    for ncol, nlev, nmesh in shapes:
        pool.require_proven_fwd_speed_shape(ncol, nlev, numerics_mode="fast", nmesh=nmesh)
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    for ncol, nlev, nmesh in shapes:
        pool.require_proven_fwd_speed_shape(ncol, nlev, numerics_mode="fast", nmesh=nmesh)
    # Strict numerics is still refused, on any shape
    with pytest.raises(ValueError, match="strict"):
        pool.require_proven_fwd_speed_shape(163842, 55, numerics_mode="strict")
    with pytest.raises(ValueError, match="strict"):
        pool.require_proven_fwd_speed_shape(655362, 55, numerics_mode="strict", nmesh=655362)


def test_shared_rrtmgp_mcica_does_not_branch_on_fwd_speed():
    rrtmgp_src = (pathlib.Path(grf.__file__).parent / "rrtmgp.py").read_text(encoding="utf-8")
    assert "gfs_radiation_fast" not in rrtmgp_src
    assert "rrtmgp_mcica_maxran_fast" not in rrtmgp_src


def test_fast_arena_release_guard():
    # OFF / FP32_POOL-only path (fast_fwd=False) never triggers the fast-arena release guard
    assert pool._should_release_fast_arena(False, 655361, 55) is False
    assert pool._should_release_fast_arena(False, 163842, 127) is False
    assert pool._should_release_fast_arena(False, 1000000, 55) is False

    # Fast-forward ON: 60 km 1-card and 30 km 2-card stay below threshold (zero overhead)
    assert pool._should_release_fast_arena(True, 163842, 55) is False
    assert pool._should_release_fast_arena(True, 327681, 55) is False
    assert pool._should_release_fast_arena(True, 334000, 55) is False
    assert pool._should_release_fast_arena(True, 400000, 50) is False  # exactly 20,000,000

    # Fast-forward ON: 15 km 4-card (> 20M cell-levels) and L127 (> 64 levels) trigger release
    assert pool._should_release_fast_arena(True, 400001, 50) is True
    assert pool._should_release_fast_arena(True, 655361, 55) is True
    assert pool._should_release_fast_arena(True, 163842, 127) is True
