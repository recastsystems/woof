"""The regional adjoint's named seams and watched launches are inert until attached.

Breakage this prevents: (1) a seam marker or a watched-module wrapper that
changes a number or an object when nothing is attached would change every
forecast; (2) a seam the engine declares with no adjoint handler, or a handler
for a seam the engine no longer declares, would leave an array move outside
the recorded derivative with nothing said; (3) a second handler or observer
attached on top of the first would record into the wrong session.
"""
import importlib

import pytest

from woof.core import ad_seams, launch_observer

SEAM_MODULES = ("woof.core.state", "woof.core.physics", "woof.core.surface_humidity", "woof.core.ysu",
                "woof.core.thompson", "woof.core.microphysics", "woof.core.rrtmgp", "woof.core.moist",
                "woof.core.dycore", "woof.core.tke_budget", "woof.ingest.lateral_bc")


def _all_seams():
    for m in SEAM_MODULES:
        importlib.import_module(m)
    return ad_seams.names()


def test_a_marked_function_is_the_function_while_the_slot_is_empty():
    calls = []

    @ad_seams.seam("test.inert_example")
    def f(a, *, b=2):
        calls.append((a, b))
        return a * b

    assert ad_seams.HANDLER is None
    assert f(3, b=4) == 12 and calls == [(3, 4)]
    assert f.__ad_seam__ == "test.inert_example"
    assert f.__wrapped__(5) == 10


def test_an_attached_handler_sees_the_seam_and_calls_through():
    seen = []

    @ad_seams.seam("test.attached_example")
    def g(x):
        return x + 1

    def handler(name, function, args, kwargs):
        seen.append(name)
        return function(*args, **kwargs)

    ad_seams.attach(handler)
    try:
        assert g(1) == 2
        assert ad_seams.call("rrtmgp.ozone_interp", lambda a: a * 3, 2) == 6
        with pytest.raises(RuntimeError):
            ad_seams.attach(lambda *a: None)
    finally:
        ad_seams.detach()
    assert seen == ["test.attached_example", "rrtmgp.ozone_interp"]
    assert g(1) == 2


def test_every_engine_seam_has_an_adjoint_handler_and_no_handler_is_orphaned():
    from woof.ad.regional.seams import SEAMS
    # Seams a test module registers (test., tests.) are not engine seams; a helper module under tests/ can
    # leave one registered for the rest of the process (tests.ensemble_batch_physics in stage 1's order).
    declared = {n for n in _all_seams() if not n.startswith(("test.", "tests."))}
    assert declared == set(SEAMS), {"no handler": sorted(declared - set(SEAMS)),
                                    "no seam": sorted(set(SEAMS) - declared)}


def test_the_seam_list_is_the_one_documented():
    names = {n for n in _all_seams() if not n.startswith(("test.", "tests."))}
    assert len(names) == 52, sorted(names)


def test_watched_modules_and_elementwise_kernels_are_inert_while_the_slot_is_empty():
    class Mod:
        def get_function(self, name):
            return lambda *a: ("ran", name, a)

    class EW:
        name, nin, nout = "k", 1, 1

        def __call__(self, *a, **k):
            return ("ew", a)

    mod = Mod()
    assert launch_observer.OBSERVER is None
    assert launch_observer.observed_module(mod, "x") is mod
    slot = launch_observer.observed_elementwise(EW())
    assert slot(1, 2) == ("ew", (1, 2))
    assert launch_observer.observed_elementwise(slot) is slot


def test_watched_launches_report_before_and_after_with_the_arguments():
    events = []

    class Mod:
        def get_function(self, name):
            return lambda *a: events.append(("ran", name))

    class EW:
        name, nin, nout = "ew_kernel", 2, 1

        def __call__(self, *a, **k):
            events.append(("ew ran",))

    def observer(phase, kernel, args, kwargs):
        events.append((phase, kernel.name, getattr(kernel, "nout", None)))

    launch_observer.OBSERVER = observer
    try:
        launch_observer.observed_module(Mod(), "key").get_function("kern")((1,), (1,), ())
        launch_observer.observed_elementwise(EW())(1, 2, 3)
    finally:
        launch_observer.OBSERVER = None
    assert events == [("before", "kern", None), ("ran", "kern"), ("after", "kern", None),
                      ("before", "ew_kernel", 1), ("ew ran",), ("after", "ew_kernel", 1)]


def test_the_module_loaders_hand_out_their_cached_module_while_the_slot_is_empty():
    from woof.core import kernels
    for loader in (kernels.load_module, kernels.load_module_int_defines, kernels.load_module_unflushed,
                   kernels.load_module_no_ftz):
        assert callable(loader.cache_clear)
        assert loader.__wrapped_loader__ is not loader
