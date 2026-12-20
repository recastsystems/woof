"""The bind's convection line names the rule that decided (0.7.10 card proof).

THE BREAKAGE THIS PREVENTS: a P3 region at 3 km (SHIELD Oklahoma, 6 May 2024, woof hex 0.7.10 wheel) logged
"[mesh-binding] convection: finest spacing 3000.0 m vs 3000 m threshold -> off (resolution)".  3,000 m is not below
3,000 m; what switched convection off was the P3 and ISHMAEL limited-area rule at 4,000 m, which the line did not name.
"""
from __future__ import annotations

import pytest

from woof.hex import convection_admission as ca
from test_native_free_init_admission_305 import (  # noqa: F401  (module fixtures, reused)
    _frozen_native_proof,
    _unpinned_require_file,
    binding_mod,
    native_mesh_pair,
)


def _bind_lines(binding_mod, native_mesh_pair, monkeypatch, decision, **options):
    """The real bind on the native fixture, with the convection decision of another run handed to it."""
    monkeypatch.setattr(binding_mod, "_require_file", _unpinned_require_file(binding_mod))
    monkeypatch.setattr(binding_mod.convection_admission, "convection_decision", lambda **_: decision)
    lines: list[str] = []
    binding_mod.bind_mesh(
        _frozen_native_proof(binding_mod), binding_mod.NATIVE_MESH_NAME,
        grid=native_mesh_pair.grid, static=native_mesh_pair.static,
        dt_seconds=120.0, time_integration_order=3, acoustic_substeps=6, radiation_seconds=600.0,
        log=lambda *a, **_: lines.append(" ".join(str(x) for x in a)), **options,
    )
    return [line for line in lines if line.startswith("[mesh-binding] convection:")]


def test_the_bind_line_names_the_4_km_rule_that_switched_p3_off(binding_mod, native_mesh_pair, monkeypatch):
    decision = ca.convection_decision(nominal_dx_m=3_000.0, microphysics="mp_p3", limited_area=True)
    assert decision["scheme"] == ca.SCHEME_OFF and decision["explicit_ice_rule"]["applied"] is True
    lines = _bind_lines(binding_mod, native_mesh_pair, monkeypatch, decision,
                        microphysics="mp_p3", limited_area=True)
    assert lines == ["[mesh-binding] convection: finest spacing 3000.0 m vs 4000 m threshold of the P3 and "
                     "ISHMAEL limited-area rule -> off (resolution)"], lines


@pytest.mark.parametrize("mp, limited_area, dx", [
    (8, True, 3_000.0),       # Thompson: the 3 km ruling decides
    (50, False, 3_000.0),     # P3 on a global mesh: the rule does not apply
    (None, False, 2_500.0),   # below 3 km: off by the 3 km ruling
    (50, True, 12_000.0),     # P3 region at 12 km: Grell-Freitas
])
def test_every_other_decision_keeps_its_line(binding_mod, mp, limited_area, dx):
    decision = ca.convection_decision(nominal_dx_m=dx, microphysics=mp, limited_area=limited_area)
    assert decision["explicit_ice_rule"]["applied"] is False
    before = (f"[mesh-binding] convection: finest spacing {decision['finest_spacing_m']:.1f} m vs "
              f"{decision['threshold_m']:.0f} m threshold -> {decision['scheme']} ({decision['source']})")
    assert binding_mod.convection_bind_line(decision) == before


def test_a_p3_region_that_asks_for_grell_freitas_names_the_rule_it_overrode(binding_mod):
    decision = ca.convection_decision(nominal_dx_m=3_000.0, microphysics=50, limited_area=True, requested="gf")
    line = binding_mod.convection_bind_line(decision)
    assert "vs 4000 m threshold of the P3 and ISHMAEL limited-area rule" in line
    assert line.endswith(f"-> {ca.SCHEME_GRELL_FREITAS} (explicit)")
