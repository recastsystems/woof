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


def test_every_shape_starts_and_unmeasured_shapes_get_one_line(monkeypatch, capsys):
    _clear_env(monkeypatch)
    pool._UNMEASURED_SHAPES_NOTED.clear()
    # OFF: any shape passes without error or line
    pool.require_proven_fwd_speed_shape(40962, 55, numerics_mode="fast")
    pool.require_proven_fwd_speed_shape(163842, 127, numerics_mode="fast")
    assert "not among the measured" not in capsys.readouterr().err

    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    # Measured 60 km 1-rank, 30 km 2-rank, and 15 km 4-rank L55 global shapes: no line
    pool.require_proven_fwd_speed_shape(163842, 55, numerics_mode="fast")
    pool.require_proven_fwd_speed_shape(163842, 55, numerics_mode="fast", nmesh=163842)
    pool.require_proven_fwd_speed_shape(327681, 55, numerics_mode="fast", nmesh=655362)
    pool.require_proven_fwd_speed_shape(334000, 55, numerics_mode="fast", nmesh=655362)
    pool.require_proven_fwd_speed_shape(655361, 55, numerics_mode="fast", nmesh=2621442)
    pool.require_proven_fwd_speed_shape(670000, 55, numerics_mode="fast", nmesh=2621442)
    assert "not among the measured" not in capsys.readouterr().err
    # Other partition counts and vertical levels start, with one line each
    for ncol, nlev, nmesh in (
        (655362, 55, 655362),    # 30 km 1-card
        (327681, 127, 655362),   # 30 km 2-card L127
        (2621442, 55, 2621442),  # 15 km 1-card
        (1310721, 55, 2621442),  # 15 km 2-card
        (436907, 55, 2621442),   # 15 km 6-card
        (327681, 55, 2621442),   # 15 km 8-card
        (655361, 127, 2621442),  # 15 km 4-card L127
        (655361, 59, 2621442),   # 15 km 4-card L59
    ):
        pool.require_proven_fwd_speed_shape(ncol, nlev, numerics_mode="fast", nmesh=nmesh)
        assert "not among the measured ones" in capsys.readouterr().err

    # Other column/level shapes start, with one line each (once per shape)
    for ncol, nlev in (
        (40962, 55),     # 120 km
        (163842, 127),   # 60 km L127
        (327681, 55),    # 30 km two-card rank slice
        (655362, 55),    # 30 km
        (2621442, 55),   # 15 km
        (59419, 59),     # 3 km regional
    ):
        pool.require_proven_fwd_speed_shape(ncol, nlev, numerics_mode="fast")
        assert capsys.readouterr().err.count("not among the measured ones") == 1
        pool.require_proven_fwd_speed_shape(ncol, nlev, numerics_mode="fast")
        assert "not among the measured" not in capsys.readouterr().err

    # Strict numerics refused even on proven shape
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
