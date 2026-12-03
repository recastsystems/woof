# SPDX-License-Identifier: Apache-2.0
"""A selection whose engine plan transports more than its microphysics' declared row runs on the plan's row.

THE BREAKAGE: tempo_edmf's scalar block was sized from TEMPO's declared row (13 scalars) while its column seam checks
against the row derived from the engine plan (14, with SA-TKE-EDMF's tke_edmf), so the first step stopped with "the
selection's species row 'mp_tempo@900' carries [...] not the scalar block [...]".
"""
import pytest

from woof.hex import init_physics
from woof.hex.physics_suites import resolve_physics


def _engine_admits_tempo_edmf():
    try:
        resolve_physics("tempo_edmf", mesh="x1.40962")
    except Exception:
        return False
    return True


def test_tke_starts_where_the_engine_starts_it_and_only_under_sa_tke_edmf():
    pytest.importorskip("woof.core.physics_inventory")
    names = ("qv", "qc", "qr", "qi", "qs", "qg", "tke_edmf")
    assert init_physics.source_absent_fill(names, 900, {"bl_pbl_physics": 901}).get("tke_edmf") == 0.2
    assert "tke_edmf" not in init_physics.source_absent_fill(names, 900, {"bl_pbl_physics": 1})
    assert "tke_edmf" not in init_physics.source_absent_fill(names[:-1], 900, {"bl_pbl_physics": 901})


def test_the_forecast_row_is_the_plans_row_when_it_differs_and_the_selectors_otherwise():
    if not _engine_admits_tempo_edmf():
        pytest.skip("the installed engine refuses SA-TKE-EDMF at the seam's cadence")
    resolved = resolve_physics("tempo_edmf", mesh="x1.40962")
    row = init_physics._forecast_row({"column_profile": resolved.column_profile}, resolved.selectors)
    assert row.scheme_name == resolved.column_profile["microphysics"] != resolved.selectors["config_microp_scheme"]
    assert "tke_edmf" in row.names()
    # a receipt names the profile by id; the registered profile is looked up
    by_id = init_physics._forecast_row({"column_profile": resolved.column_profile["id"]}, resolved.selectors)
    assert by_id.scheme_name == row.scheme_name
    default = resolve_physics(None)
    plain = init_physics._forecast_row({"column_profile": None}, default.selectors)
    assert plain.scheme_name == default.selectors["config_microp_scheme"]
