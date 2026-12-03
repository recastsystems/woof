"""Settings the hex column route accepts and cannot honour are refused by name (refused_settings).

Mechanism from fork jacobbieker/woof PR 302 (Apache-2.0); the rows are the ones checked against this engine.
"""
from __future__ import annotations

import pytest

from woof.hex.physics_suites import PhysicsSelectionRefusal, load_table, resolve_physics


@pytest.mark.parametrize("overrides", [{"slope_rad": "1"}, {"topo_shading": "1"}, {"shadlen": "25000"}])
def test_a_setting_hex_cannot_honour_is_refused_by_name(overrides):
    with pytest.raises(PhysicsSelectionRefusal) as caught:
        resolve_physics("arwen_mpas_column", overrides)
    (key,) = overrides
    assert key in str(caught.value)
    assert "neighbour terrain" in str(caught.value) or "topo_shading" in str(caught.value)


@pytest.mark.parametrize("overrides", [{"slope_rad": "0"}, {"topo_shading": "0"}])
def test_the_off_value_passes(overrides):
    # (WOOF 1.1.7 round 4) an accepted selection is planned by the engine's column seam, which imports CuPy;
    # the sibling tests in test_physics_suites.py skip the same way on a CPU runner
    pytest.importorskip("woof.core.mpas_column_suite")
    (key,) = overrides
    row = load_table()["refused_settings"]["settings"][key]
    try:
        resolve_physics("arwen_mpas_column", overrides)
    except PhysicsSelectionRefusal as error:
        # An off value goes on as an engine setting, which the engine's generic column seam plans, and the plan
        # imports the seam's GPU array module.  A process without it (the public CPU battery has no CuPy) stops
        # there, after the setting's own row has passed the value.  THE BREAKAGE (public CI on 0.6.2, both
        # Pythons): this test asserted the plan too, and was red wherever the seam cannot be imported.
        if "could not be imported" not in str(error):
            raise
        assert row["reason"] not in str(error)
        assert key not in [item.knob for item in error.refusals]


def test_every_row_says_why_and_what_runs_instead():
    for key, row in load_table()["refused_settings"]["settings"].items():
        assert row["reason"].strip() and row["follow_up"].strip(), key
        assert ("refused_values" in row) != ("inactive_values" in row), key
