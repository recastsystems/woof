"""The door's TEMPO call count is the engine's, for every table inner step and step length.

THE BREAKAGE THIS PREVENTS (fold check of 36a60418a, 1 Dec 2026): with a table inner step above the engine's own
default, the door counted one call a step and passed nothing, and an engine that sub-cycled on its own default made
three. gpuwm 3.0.9 publishes no default inner step (woof.core.tempo_substep: with no word, one call a step), so the
door and the engine agree without 36a60418a; this test holds them together if either side changes. Host-only."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from woof.hex.global_door import engine_identities, load_table, microphysics_inner_step

TEMPO = {"config_microp_scheme": "mp_tempo"}


@pytest.mark.parametrize("table_inner", [150.0, 300.0, 360.0, 400.0])
@pytest.mark.parametrize("step", [90.0, 150.0, 180.0, 360.0, 720.0])
@pytest.mark.parametrize("words", [{}, {"tempo_sedi_semi": 0}], ids=["default", "explicit-sedimentation"])
def test_the_door_and_the_engine_count_the_same_tempo_calls(table_inner, step, words):
    tempo_substep = pytest.importorskip("woof.core.tempo_substep")
    base = load_table()
    row = {**base["microphysics_long_steps"]["mp_tempo"], "inner_step_seconds": table_inner}
    table = {**base, "microphysics_long_steps": {**base["microphysics_long_steps"], "mp_tempo": row}}
    inner = microphysics_inner_step(step, TEMPO, dict(words), table=table, engine=engine_identities())
    handed = {**inner["pass_words"], **words}
    assert tempo_substep.substep_count(step, cfg=SimpleNamespace(**handed)) == inner["calls_per_step"]
