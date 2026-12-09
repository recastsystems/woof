"""GPUWM_RRTMG_FAST's 3.0.12 reach: RRTMGP's fast form (kernels/fast/rrtmgp_*.diff) is composed
by its define, never by fast libm.

THE BREAKAGE THIS PREVENTS
--------------------------
* A GPUWM_FWD_SPEED or WOOF_REGIONAL_FAST_LIBM run getting new RRTMGP fluxes (that group leaves
  RRTMGP alone, tests/test_regional_fwd_speed.py), or a GPUWM_RRTMG_FAST run compiling RRTMGP's
  ordinary words under the fast key.
"""
from __future__ import annotations

from test_regional_fast_physics import FAST_MARKERS, _clear

from woof.core import kernels, physics_fast
from woof.core import regional_speed as rs


def test_rrtmgp_fast_form_follows_its_define_not_fast_libm(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(rs.FAST_LIBM_ENV, "1")
    for unit in ("rrtmgp_rte", "rrtmgp_mcica"):
        assert unit not in rs.FAST_LIBM_MODULES
        assert physics_fast.FAST_UNITS[unit][1] == "rrtmg_fast"
        plain = kernels.module_source_int_defines(unit, (("RRTMGP_MAX_LAYERS", 50),))
        fast = physics_fast.unit_source(
            unit, (("RRTMGP_MAX_LAYERS", 50), ("RRTMGP_FAST_MATH", 1)))
        assert FAST_MARKERS[unit] not in plain and FAST_MARKERS[unit] in fast, unit


def test_rrtmgp_fused_table_cache_is_table_owned_and_counters_exist():
    from woof.core import rrtmgp
    assert not hasattr(rrtmgp, "_FUSED_TABLE_CACHE")
    assert rrtmgp.FUSED_FAST_COLUMN_CHUNK == 50000
    rrtmgp.reset_fused_path_counters()
    c = rrtmgp.fused_path_counters()
    assert c["fused_lw_launches"] == 0 and c["fused_sw_launches"] == 0
