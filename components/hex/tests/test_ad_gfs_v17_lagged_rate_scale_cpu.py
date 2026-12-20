# SPDX-License-Identifier: Apache-2.0
"""The gfs_v17 window under woof's long-window stabilisation (WOOF_AD_STABILIZE=1), without a card.

The lagged microphysics heating's derivative scale (WOOF_AD_STAB_LAGGED_RATE_SCALE) is applied on every path of the
window: the tangent, the one-seed reverse and the batched reverse adjoint-test uses for several seeds. The batched
reverse left it out, so the door's transpose pairs compared two different operators whenever the scale was not 1. And
the window's card price covers what the stabilisation adds.
"""
from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

S = pytest.importorskip("woof.ad.gfs_v17.stabilize")

from woof.hex.ad import gfs_v17_coupled as C  # noqa: E402
from woof.hex.ad import gfs_v17_door as g  # noqa: E402
from woof.hex.ad import gfs_v17_window as W  # noqa: E402

NZ, NC = 3, 4
KEYS = ("rho", "rho_u", "rho_w", "rho_theta", "scalars")


def _policy(scale=None, on=True):
    env = {"WOOF_AD_STABILIZE": "1"} if on else {}
    if scale is not None:
        env["WOOF_AD_STAB_LAGGED_RATE_SCALE"] = str(scale)
    return S.AdStabilizationPolicy.from_env(env)


def test_scale_lagged_rate_values():
    r = np.array([1.0, -2.0, np.inf])
    assert C.scale_lagged_rate(_policy(on=False), r) is r
    assert C.scale_lagged_rate(_policy(), r) is r
    assert C.scale_lagged_rate(None, r) is r
    assert C.scale_lagged_rate(_policy(0.25), None) is None
    np.testing.assert_array_equal(C.scale_lagged_rate(_policy(0.25), r), r * 0.25)
    z = C.scale_lagged_rate(_policy(0), r)
    assert z.shape == r.shape and np.all(z == 0.0)          # exact zero, also where the rate is not finite


class _CP:
    """NumPy under CuPy's name."""
    asnumpy = staticmethod(np.asarray)

    @staticmethod
    def get_default_memory_pool():
        return SimpleNamespace(free_all_blocks=lambda: None)

    def __getattr__(self, name):
        return getattr(np, name)


class _Tape:
    """One recorded preparation: rho_theta reaches phase two through theta (1 x) and theta_m before it (2 x)."""
    offload_intermediates = False

    def __init__(self, case):
        self.case, self.active, self.grads = case, False, {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    @staticmethod
    def key(a):
        return a.ctypes.data, a.shape

    def protect_state(self, arrays):
        return arrays

    def add_grad(self, a, value):
        self.grads[self.key(a)] = self.grads.get(self.key(a), 0.0) + np.array(value, np.float64)

    def reverse_all(self):
        c = self.case
        self.add_grad(c.x["rho_theta"], self.grads[self.key(c.prep.th_p)] + 2.0 * self.grads[self.key(c.tmb)])

    def grad_view(self, a, create=False):
        return self.grads.get(self.key(a))

    def reverse_many(self, seeds, read):
        out = []
        for lane, seed in enumerate(seeds):
            self.grads = {}
            seed()
            self.reverse_all()
            out.append({k: np.array(v) for k, v in read(lane).items()})
        return out


def _window(monkeypatch, policy):
    rng = np.random.default_rng(3)
    f = lambda: rng.uniform(0.5, 1.5, (NZ, NC))
    x = {k: f() for k in KEYS[:-1]}
    x["scalars"] = rng.uniform(0.001, 0.01, (2, NZ, NC))
    case = SimpleNamespace(x=x, tmb=f(), prep=SimpleNamespace(th_p=f(), pres_p=f(), z_p=f(), w_p=f()),
                           species={"qv": x["scalars"][0], "qc": x["scalars"][1]})
    rec = {"theta": f(), "species": dict(case.species)}
    zero = np.zeros((NZ, NC))
    phase2 = SimpleNamespace(tile=512, 
        forward=lambda *a: rec, release=lambda: None,
        ad=lambda rec_, a_th, a_q, sfc: {"theta": 3.0 * a_th, "pressure": zero, "z_interface": zero,
                                         "w_interface": zero, "species": {k: 1.0 * v for k, v in a_q.items()}})
    engine = SimpleNamespace(restore_dycore_state=lambda *a, **k: None,
                             dycore_state_arrays=lambda *a, **k: case.x,
                             observing=lambda *a: contextlib.nullcontext())
    cp = _CP()
    monkeypatch.setattr(C, "_cp", lambda: cp)
    monkeypatch.setattr(W, "_cp", lambda: cp)
    monkeypatch.setattr(C, "_engine", lambda: engine)
    monkeypatch.setattr(C, "PROG_KEYS", KEYS, raising=False)
    import woof.hex.ad.compiled as compiled
    for name, module in (("engine", engine), ("dycore", SimpleNamespace(PROG_KEYS=KEYS))):
        monkeypatch.setitem(sys.modules, f"woof.hex.ad.compiled.{name}", module)
        monkeypatch.setattr(compiled, name, module, raising=False)
    w = object.__new__(W.Window)
    w.stabilize_policy, w.dt, w.phase2, w.scalar_names = policy, 360.0, phase2, ("qv", "qc")
    w.dycore = SimpleNamespace(atmosphere=SimpleNamespace(state=SimpleNamespace(rho=x["rho"]), saved=None),
                               _rebuild_saved_diagnostics=lambda: None)
    w.mid_snaps, w.obs_cache = [None], None
    w._new_ad_engine = lambda: _Tape(case)
    w._mark_static = w._pin_saved = lambda *a: None
    w._refuse_unhandled = lambda *a: None
    w._phase2_inputs = lambda cache: (case.prep, case.species, case.tmb)
    return w, x, rng


@pytest.mark.parametrize("scale", (None, 0.25, 0.0))
def test_the_batched_reverse_scales_the_lagged_rate_as_the_one_seed_reverse_does(monkeypatch, scale):
    """THE BREAKAGE THIS PREVENTS: with the scale at 0.25 the tangent and the one-seed reverse scaled the lagged
    heating's derivative and the batched reverse did not."""
    w, x, rng = _window(monkeypatch, _policy(scale))
    seeds = [{k: rng.normal(size=v.shape) for k, v in x.items()} for _ in range(3)]
    rates = [1.0e4 * rng.normal(size=(NZ, NC)) for _ in seeds]      # a rate's gradient is dt times an increment's
    one = [w._phase2_ad(0, s, r, None) for s, r in zip(seeds, rates)]
    many = w._phase2_ad_many(0, seeds, rates, [None] * 3, tape_batch=2)
    for a, b in zip(one, many):
        for k in KEYS:
            np.testing.assert_allclose(b[k], a[k], rtol=1e-13, atol=0.0, err_msg=k)
    # the scale is read: the same seeds under no scale give another gradient
    if scale is not None:
        w.stabilize_policy = _policy()
        assert not np.allclose(w._phase2_ad(0, seeds[0], rates[0], None)["rho_theta"], one[0]["rho_theta"], rtol=1e-3)


def test_the_stabilisation_is_priced_and_sends_60_km_to_host_offload_on_a_96_gb_card():
    """60 km, 2 steps, the stabilisation on, 96 GB card (97,252 MiB free): priced 87,562 MiB with the tape on the
    card, it ran out of card memory in the first step's reverse holding 94.66 GB. With the stabilisation priced the
    tape goes to the host; without it the price and the plan are what they were."""
    km60 = (163_842, 491_520, 55)
    plain = g.plan_card(*km60, 97_252, 2048, None, tangent=True)
    assert plain["offload"] is False and plain["need_mib"] == g.need_card_mib(*km60, 2048, False, True)
    stab = g.plan_card(*km60, 97_252, 2048, None, tangent=True, stab=g.STAB_MEMORY_FACTOR)
    assert stab["need_tape_on_card_mib"] > 94_661_163_520 / 2**20 and stab["offload"] is True
    assert stab["need_mib"] < 97_252
    assert g.stab_memory_factor({}) == 1.0
    assert g.stab_memory_factor({"WOOF_AD_STABILIZE": "0"}) == 1.0
    assert g.stab_memory_factor({"WOOF_AD_STABILIZE": "1"}) == g.STAB_MEMORY_FACTOR
