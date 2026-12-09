"""The end-of-run digest finds the stepper of a nest born split mid-run.

The birth registers its stream with the walk's legs, not with the run's own
``steppers`` dict; the digest used to hash the canonical view left on the
node as a resident driver and refuse a finished run.
"""
from types import SimpleNamespace

from woof import runtime


def test_born_split_nest_is_found_by_its_state_marker():
    stream = object()
    node = SimpleNamespace(state=SimpleNamespace(_streamed_domain=stream))
    assert runtime._digest_stepper({}, 4, node) is stream


def test_registered_stepper_wins():
    registered, stream = object(), object()
    node = SimpleNamespace(state=SimpleNamespace(_streamed_domain=stream))
    assert runtime._digest_stepper({4: registered}, 4, node) is registered


def test_resident_domain_has_no_stepper():
    node = SimpleNamespace(state=SimpleNamespace())
    assert runtime._digest_stepper({}, 1, node) is None
    assert runtime._digest_stepper(None, 1, node) is None
