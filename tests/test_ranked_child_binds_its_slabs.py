"""A split step-down child (`woof downscale --devices N`) is bound to the slabs that hold it, so the history
writer's resets of the running maxima reach them.

THE BREAKAGE THIS PREVENTS (11 Dec 2026, gpuwm 3.0.14): a 500 m child of a kept 3 km run (276 x 276 km, HRRR
suite with uh_layers = 1) on two slabs wrote UP_HELI_MAX01/02/03 at 14Z as the maxima since 12Z, not since 13Z, in
41 per cent of the cells; every other history variable equalled the one-slab run's to the bit. The child road never
set child._streamed_domain, so uh_diag._zero_domain_slot zeroed only the child's own copy (an instrumented run
printed streamed=None at every reset). The prepared ranked routes bind node.state the same way. Fails on 3.0.14; the
GPU proof is a one-slab and two-slab step-down pair of the same child, byte-identical.
"""
import inspect

from woof import offline_child_run


def test_the_ranked_child_road_binds_the_child_to_its_stepper():
    source = inspect.getsource(offline_child_run)
    road = source[source.index("THE RANKED ROAD"):source.index('_log("child_devices"')]
    assert "build=streaming.ranked_domain_builder(" in road
    assert road.index("child._streamed_domain = stepper") > road.index("build=streaming.ranked_domain_builder(")


def test_the_reset_reaches_a_bound_ranked_domain():
    from woof.core.uh_diag import _zero_domain_slot

    zeroed = []

    class Ranked:
        def zero_scratch(self, slot):
            zeroed.append(slot)
            return True

    class Child:
        def existing_scratch(self, slot):
            return None

    child = Child()
    child._streamed_domain = Ranked()
    _zero_domain_slot(child, "up_heli_max01")
    assert zeroed == ["up_heli_max01"]
