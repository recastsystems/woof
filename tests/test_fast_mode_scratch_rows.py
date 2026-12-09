"""Fast mode's reused work planes have lifetime rows, so a nested tree can be priced.

Without them ``shared_scratch_arena_shapes`` raised ``KeyError: scratch slot
'physics_prep_layer' has no lifetime audit row`` for any tree with
``GPUWM_FWD_SPEED=1``, before the first step.
"""
from woof.core import preflight
from woof.core.physics import ysu_reused_output_plan


def test_fast_mode_planes_are_classified_and_kept_off_the_arena():
    names = ["physics_prep_layer"] + [
        f"ysu_out_{name}" for name, _shape, _ in ysu_reused_output_plan((4, 3, 2))]
    assert len(names) > 1
    for name in names:
        row = preflight.scratch_slot_lifetime(name)
        assert row is not None, name
        assert preflight.scratch_slot_uses_arena(name) is False
