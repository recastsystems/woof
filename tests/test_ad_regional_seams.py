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
                "woof.core.dycore", "woof.core.tke_budget", "woof.ingest.lateral_bc", "woof.ingest.lateral_outflow")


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
    assert len(names) == 55, sorted(names)


def test_the_radiation_bound_passes_its_gradient_inside_the_tables_and_none_at_an_edge(monkeypatch):
    """Breakage this prevents: the bound hands the radiation new arrays; unrecorded (3.0.8 to 3.0.15), the surface
    longwave had no derivative with respect to layer temperature, and the one-step gate still passed on 3.0.15."""
    import numpy as np
    from woof.ad.regional import seams

    class Tape:
        def __init__(self):
            self.grads, self.ops, self.written = {}, [], []

        def pin(self, arr):
            pass

        def mark_written(self, arr):
            self.written.append(id(arr))

        def record_custom_op(self, name, fn):
            self.ops.append((name, fn))

        def take_and_zero_grad(self, arr):
            return self.grads.pop(id(arr), None)

        def add_grad(self, arr, g):
            self.grads[id(arr)] = self.grads.get(id(arr), 0.0) + g

    tape = Tape()
    monkeypatch.setattr(seams, "cp", np)
    monkeypatch.setattr(seams, "_eng", lambda: tape)
    play = np.array([[0.5, 50.0, 900.0]], dtype=np.float32)
    tlay = np.array([[150.0, 250.0, 400.0]], dtype=np.float32)

    def bound(play, temperature, tables):
        return (None if play is None else np.maximum(play, np.float32(1.0)),
                np.minimum(np.maximum(temperature, np.float32(160.0)), np.float32(355.0)))

    out_p, out_t = seams.SEAMS["rrtmgp._bound_to_gas_tables"](bound, play, tlay, None)
    assert [n for n, _ in tape.ops] == ["seam::rrtmgp_bound_play", "seam::rrtmgp_bound_temperature"]
    assert tape.written == [id(out_p), id(out_t)]
    tape.grads = {id(out_p): np.array([[2.0, 3.0, 5.0]]), id(out_t): np.array([[7.0, 11.0, 13.0]])}
    for _, fn in reversed(tape.ops):
        fn()
    assert tape.grads[id(play)].tolist() == [[0.0, 3.0, 5.0]]     # 0.5 Pa was moved onto the lowest reference pressure
    assert tape.grads[id(tlay)].tolist() == [[0.0, 11.0, 0.0]]    # 150 K and 400 K were moved onto the range's edges
    assert id(out_p) not in tape.grads and id(out_t) not in tape.grads

    tape.ops.clear()                                              # the level temperatures' call has no pressures
    seams.SEAMS["rrtmgp._bound_to_gas_tables"](bound, None, tlay, None)
    assert [n for n, _ in tape.ops] == ["seam::rrtmgp_bound_temperature"]
    tape.ops.clear()                                              # no tables: the arrays themselves come back
    same = seams.SEAMS["rrtmgp._bound_to_gas_tables"](lambda p, t, tables: (p, t), play, tlay, None)
    assert same[0] is play and same[1] is tlay and tape.ops == []


def test_the_relaxed_mass_heat_passes_its_gradient_to_the_mass_and_the_top_theta(monkeypatch):
    """The transpose of ``rth -= rdnw * rmu / msft * (thb + thp)`` inside the specified ring, by its dot product."""
    import numpy as np
    from woof.ad.regional import seams

    class Tape:
        def __init__(self):
            self.grads, self.ops = {}, []

        def pin(self, arr):
            pass

        def mark_written(self, arr):
            self.written = id(arr)

        def record_custom_op(self, name, fn):
            self.ops.append((name, fn))

        def has_dirty_grad(self, arr):
            return id(arr) in self.grads

        def grad_view(self, arr):
            return self.grads[id(arr)]

        def add_grad(self, arr, g):
            self.grads[id(arr)] = self.grads.get(id(arr), 0.0) + g

    def carry(rth, rmu, thb, thp, rdnw, msft, spec):
        inner = (slice(spec, -spec),) * 2
        rth[inner] -= (rdnw * rmu / msft * (thb + thp))[inner]

    rng = np.random.default_rng(4)
    tape = Tape()
    monkeypatch.setattr(seams, "cp", np)
    monkeypatch.setattr(seams, "_eng", lambda: tape)
    shape = (7, 9)
    rmu, thp, msft = rng.normal(0, 0.3, shape), rng.normal(180, 9, shape), rng.uniform(0.9, 1.1, shape)
    thb, rdnw, rth = np.array([[300.0]]), np.array([-190.0]), rng.normal(0, 5, shape)
    base = rth.copy()
    seams.SEAMS["lateral_bc.carry_relaxed_mass_heat"](carry, rth, rmu, thb, thp, rdnw, msft, 1)
    assert tape.written == id(rth) and [n for n, _ in tape.ops] == ["seam::relaxed_mass_heat"]
    weight = rng.normal(0, 1, shape)
    tape.grads[id(rth)] = weight.copy()
    tape.ops[0][1]()
    d_mu, d_th = rng.normal(0, 1, shape), rng.normal(0, 1, shape)

    def forward(size):
        out = base.copy()
        carry(out, rmu + size * d_mu, thb, thp + size * d_th, rdnw, msft, 1)
        return out

    slope = ((forward(1e-3) - forward(-1e-3)) / 2e-3 * weight).sum()
    dot = (tape.grads[id(rmu)] * d_mu).sum() + (tape.grads[id(thp)] * d_th).sum()
    assert abs(dot - slope) < 1e-8 * abs(slope)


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
