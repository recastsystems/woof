"""The second pass goes on from the first one's change and counts it. Runs without a card.

Breakage prevented: the second pass took the first one's result for a new forecast and heard the same reports again, so
radial wind was fitted about twice as closely as its stated error allows and a lone aircraft report as three."""
import importlib
import inspect
import threading
import types

import numpy as np
import pytest

pytest.importorskip("cupy")
from test_fourdvar import _make_numpy_cupy_shim
from test_split_matches_one_card import Comm

PKG = "woof_rda.engines.fourdvar."
N = 40                                                    # controls in each of the 12 blocks; the ground is the thirteenth
NAMES = ("u", "v", "w", "th", "qv", "sr", "ss", "sg")


def _stage(scale):
    c = {k: scale * (1.0 + 0.1 * i) for i, k in enumerate(NAMES)}
    return dict(ctrl_sigma=c, w_syn_uv=0.5 * scale, w_syn_tq=0.4, sigma_syn_u=3.0, sigma_syn_th=2.0 * scale, sigma_syn_qv=1.5)


def _sigma(cfg):
    s = [cfg["ctrl_sigma"][k] for k in NAMES] + [cfg["w_syn_uv"] * cfg["sigma_syn_u"]] * 2 + [cfg["w_syn_tq"] * cfg["sigma_syn_th"], cfg["w_syn_tq"] * cfg["sigma_syn_qv"]]
    return np.repeat(np.array(s + [0.0]), N)


class Case:
    """x = forecast (0) + sigma v; one report of every x, off by ``miss``, with error 1."""

    inner_window_differentiated_physics = inner_window_omitted_physics = ["test"]
    metrics, prof = {}, {}
    halo_exchanger = types.SimpleNamespace(fwd_rounds=0, ad_rounds=0, fwd_halo_s=0.0, ad_halo_s=0.0)

    def __init__(self, wrap, cfg, start=0.0, rank=None, comm=None):
        split = 8 * N
        whole = np.arange(13 * N)
        self.mine = whole if rank is None else np.concatenate([whole[:split].reshape(8, 2, -1)[:, rank].ravel(), whole[split:]])
        m = N if rank is None else N // 2
        edges = np.concatenate([np.arange(9) * m, 8 * m + np.arange(1, 6) * N])
        self.sigma, self.start = _sigma(cfg)[self.mine], np.broadcast_to(start, 13 * N)[self.mine]
        self.miss = np.random.default_rng(2).uniform(0.5, 1.5, 13 * N)[self.mine] * (self.sigma > 0)
        self.block_slices = list(zip(edges[:-1], edges[1:]))
        self.total_size, self.n_base = int(edges[-1]), 8 * m
        self.block_is_replicated, self.block_scale_rel = (False,) * 8 + (True,) * 5, (1.0,) * 13
        self.global_block_sizes, self.global_total_size = (N,) * 13, 13 * N
        self.cfg, self.wrap, self.rank, self.comm = types.SimpleNamespace(jb_weight=1.0), wrap, rank, comm
        self.echo_kinds, self.base, self.ends = types.SimpleNamespace(at=lambda *a: {}), self, []

    def forward(self, v):
        return {"x": self.wrap(self.start + self.sigma * np.asarray(v, "f8"))}, {}

    def adjoint(self, xbar, cache):
        return self.wrap((self.sigma * np.asarray(xbar["x"])).astype("f4"))

    def forward_trajectory(self, x0, n_steps, on_step=None, store_for_adjoint=True):
        on_step(1, x0)
        self.ends.append(np.asarray(x0["x"]))
        return {"endpoint": {"x": x0["x"].copy()}, "pre_snaps": [1] if store_for_adjoint else []}

    def adjoint_trajectory(self, traj, cot):
        return cot[1]

    def cost(self, state):
        off = np.asarray(state["x"]) - self.miss
        own = off if self.rank in (None, 0) else off[: self.n_base]
        return {"Jo_nexrad_vr": 0.5 * float(own @ own)}, {"x": self.wrap(off)}


@pytest.fixture
def parts(monkeypatch):
    fake, wrap = _make_numpy_cupy_shim()
    one, split = (importlib.import_module(PKG + m) for m in ("lbfgs_solver", "distributed_4dvar"))
    for module in (one, split):
        monkeypatch.setattr(module, "cp", fake)
        monkeypatch.setattr(module, "eval_prog_state_obs_and_cotangent", lambda model, st, **kw: model.cost(st))
        monkeypatch.setattr(module, "eval_all7_inner_physics_extra_obs", lambda *a, **kw: {})
        monkeypatch.setitem(module.clip_gradient.__globals__, "cp", fake)
    return one, split, wrap


KW = dict(max_iters=40, lbfgs_m=10, max_step_rms=5.0, init_step_scale=0.3)


def test_two_passes_end_where_one_right_pass_ends(parts):
    one, _, wrap = parts
    s1, s2 = _stage(1.3), _stage(0.8)
    first = Case(wrap, s1)
    _, v1, _, _ = one.run_preconditioned_lbfgs_window(first, first, {1: {}}, 1, **KW)
    second = Case(wrap, s2)
    start = one.start_vector(one.first_pass_control(v1, first, s1, s2), second)
    np.testing.assert_allclose(second.sigma * start, first.sigma * np.asarray(v1), rtol=1e-5, atol=1e-6)      # the same change of the forecast
    _, v2, report, at_forecast = one.run_preconditioned_lbfgs_window(second, second, {1: {}}, 1, v_start=start, **KW)
    right = second.miss * second.sigma ** 2 / (1.0 + second.sigma ** 2)
    got = second.sigma * np.asarray(v2)
    np.testing.assert_allclose(got, right, atol=0.03)                     # the search's soft clip leaves the last percent
    assert abs((got[right > 0] / right[right > 0]).mean() - 1.0) < 0.01
    assert np.all(np.asarray(at_forecast["x"]) == 0.0)                    # the background's own end, for the written increment
    assert report["breakdown_0"]["Jb"] == pytest.approx(0.5 * float((start.astype("f8") ** 2).sum()), abs=0.006)

    again = Case(wrap, s2, start=first.sigma * np.asarray(v1))            # as it was: a new forecast with nothing changed yet
    _, v3, _, _ = one.run_preconditioned_lbfgs_window(again, again, {1: {}}, 1, **KW)
    seen = right > 0
    twice = np.asarray(again.start + again.sigma * np.asarray(v3))[seen] / right[seen]
    assert twice.min() > 1.05 and twice.mean() > 1.3


def test_ranks_go_on_as_one_card_does(parts):
    one, split, wrap = parts
    s1, s2 = _stage(1.3), _stage(0.8)
    whole = Case(wrap, s1)
    v1 = np.asarray(one.run_preconditioned_lbfgs_window(whole, whole, {1: {}}, 1, **KW)[1])
    second = Case(wrap, s2)
    alone = one.run_preconditioned_lbfgs_window(second, second, {1: {}}, 1, v_start=one.start_vector(one.first_pass_control(v1, whole, s1, s2), second), **KW)
    shared, out, errors = {"barrier": threading.Barrier(2)}, {}, []

    def work(rank):
        try:
            comm = Comm(rank, shared)
            a, b = Case(wrap, s1, rank=rank, comm=comm), Case(wrap, s2, rank=rank, comm=comm)
            start = split.start_vector(split.first_pass_control(wrap(v1[a.mine]), a, s1, s2), b)
            out[rank] = b, split.run_distributed_r2_lbfgs_window(b, b, {1: {}}, 1, comm=comm, v_start=start, **KW)
        except Exception as exc:
            errors.append(exc); shared["barrier"].abort()

    threads = [threading.Thread(target=work, args=(r,)) for r in (0, 1)]
    [t.start() for t in threads]; [t.join(60) for t in threads]
    assert not errors, errors
    for b, (_, v, _, at_forecast) in out.values():
        np.testing.assert_allclose(np.asarray(v), np.asarray(alone[1])[b.mine], atol=2e-3)
        assert np.all(np.asarray(at_forecast["x"]) == 0.0)


def test_passes_that_cannot_be_converted_start_anew():
    one = importlib.import_module(PKG + "lbfgs_solver")
    s1, s2 = _stage(1.0), _stage(1.0)
    assert one.first_pass_control(None, None, dict(s1, true_spread={"parts": []}), s2) is None and one.start_vector(None, None) is None
    s2["ctrl_sigma"]["w"] = 0.0
    assert one.first_pass_control(np.zeros(13 * N, "f4"), types.SimpleNamespace(block_slices=[(i * N, (i + 1) * N) for i in range(13)]), s1, s2) is None


@pytest.mark.parametrize("module, where", [("runner", "run_phase_da"), ("distributed_4dvar", "_phase_da_worker_main")])
def test_both_run_paths_hand_the_first_pass_on(module, where):
    src = inspect.getsource(getattr(importlib.import_module(PKG + module), where))
    kept = src.index("v_kept = first_pass_control(")
    assert kept < src.index("if v_kept is None:") < src.index('model.state0_host["rho"] =') and "v_start=start_vector(v_kept, xform2)" in src
