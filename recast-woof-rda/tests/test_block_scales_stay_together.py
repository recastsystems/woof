"""No block of the search steps more than a hundred times as far as the one most pulled by the reports. Runs without a card."""
import numpy as np
import pytest

pytest.importorskip("cupy")

from test_fourdvar import _make_numpy_cupy_shim  # noqa: E402
from woof_rda.engines.fourdvar import step_limits as L  # noqa: E402

N = 500


@pytest.fixture()
def wrap(monkeypatch):
    fake, wrap = _make_numpy_cupy_shim()
    fake.full = lambda shape, v, dtype=None: wrap(np.full(shape, v, dtype))
    monkeypatch.setattr(L, "cp", fake)
    return wrap


def scales(wrap, sizes, rel=None):
    layout = L.StepLayout([(i * N, (i + 1) * N) for i in range(len(sizes))], rel or (1.0,) * len(sizes))
    r = np.random.default_rng(3)
    g = np.concatenate([s * r.standard_normal(N) for s in sizes]).astype(np.float32)
    return np.asarray(L.block_preconditioner(wrap(g), layout)).reshape(len(sizes), N)


def test_a_block_the_reports_hardly_touch_does_not_run_away(wrap):
    p = scales(wrap, (30.0, 1e-3, 10.0))
    assert p.max() / p.min() == pytest.approx(L.SCALE_SPREAD, rel=1e-5)  # before: 30,000
    assert p[2, 0] / p[0, 0] == pytest.approx(3.0, rel=0.2)            # a smaller ratio stays what it was


def test_blocks_that_are_switched_off_stay_off(wrap):
    p = scales(wrap, (1.0, 1.0, 0.0), rel=(1.0, 0.0, 1.0))
    assert (p[0] > 0).all() and (p[1:] == 0).all()
    assert (scales(wrap, (0.0, 0.0)) == 0).all()


def test_one_report_alone_reaches_the_lowest_cost_in_ten_steps():
    """The package's own search on J = |v|^2 / 2 + one report heard by 13 blocks with very different strength."""
    import contextlib
    import importlib
    import io
    import sys
    import types
    from unittest import mock

    fake, wrap = _make_numpy_cupy_shim()
    fake.full = lambda shape, v, dtype=None: wrap(np.full(shape, v, dtype))
    blocks, n = 13, 30
    size = blocks * n
    r = np.random.default_rng(4)
    pull = np.repeat(np.exp(2.5 * r.normal(size=blocks)), n) * r.normal(size=size)
    pull *= 6.0 / np.linalg.norm(pull)
    report = 5.0
    lowest = 0.5 * report**2 / (1.0 + pull @ pull)
    cost = lambda v: 0.5 * v @ v + 0.5 * (pull @ v - report) ** 2

    def forward(self, x, n_steps, on_step=None, store_for_adjoint=True):
        if on_step is not None:
            on_step(1, x)
        return {"endpoint": {"v": x["v"].copy()}, "pre_snaps": [1] if store_for_adjoint else []}

    xform = types.SimpleNamespace(
        total_size=size, block_slices=[(i * n, (i + 1) * n) for i in range(blocks)], block_scale_rel=(1.0,) * blocks,
        cfg=types.SimpleNamespace(jb_weight=0.0),
        base=types.SimpleNamespace(echo_kinds=types.SimpleNamespace(at=lambda step, n: {})),
        forward=lambda v: ({"v": v.copy()}, {}), adjoint=lambda x, cache: x["v"])
    model = type("Model", (), dict(
        inner_window_differentiated_physics=["none"], inner_window_omitted_physics=[], prof={},
        metrics={"wengert_hits": 0, "host_snap_spills": 0, "peak_vram_gib": 0.0}, forward_trajectory=forward,
        adjoint_trajectory=lambda self, traj, cot: {"v": cot[1]["v"]}))()

    def reports(model, state, **kw):
        v = np.asarray(state["v"], "f8")
        return ({"Jo_nexrad_z": cost(v), "Jo_nexrad_clear": 0.0, "Jo_nexrad_vr": 0.0, "Jo_nexrad_rh": 0.0},
                {"v": wrap((v + pull * (pull @ v - report)).astype(np.float32))})

    none = lambda *a, **k: {"Jo_upper_uv": 0.0, "Jo_upper_tq": 0.0, "Jo_dense_sfc": 0.0, "Jo_abi_wv": 0.0, "Jo_glm": 0.0}
    P = "woof_rda.engines.fourdvar."
    stand_ins = {"cupy": fake, P + "obs_and_b_gpu": types.ModuleType("a"), P + "all7_obs_operators_gpu": types.ModuleType("b"),
                 P + "inner_physics_control_and_obs": types.ModuleType("c")}
    stand_ins[P + "obs_and_b_gpu"].eval_prog_state_obs_and_cotangent = reports
    stand_ins[P + "all7_obs_operators_gpu"].eval_all7_extra_obs_and_cotangent = none
    stand_ins[P + "inner_physics_control_and_obs"].eval_all7_inner_physics_extra_obs = none
    saved = {k: sys.modules.pop(P + k, None) for k in ("step_limits", "lbfgs_solver")}
    try:
        with mock.patch.dict(sys.modules, stand_ins), contextlib.redirect_stdout(io.StringIO()):
            solver = importlib.import_module(P + "lbfgs_solver")
            v = solver.run_preconditioned_lbfgs_window(model, xform, {1: {"z": "one"}}, n_steps=1, max_iters=10, w_z=1.0,
                                                       w_clear=1.0, w_vr=1.0, obs_norm=None, init_step_scale=0.07,
                                                       max_step_rms=0.45, tag="one report")[1]
    finally:
        for k, m in saved.items():
            sys.modules.pop(P + k, None)
            if m is not None:
                sys.modules[P + k] = m
    left = (cost(np.asarray(v, "f8")) - lowest) / (cost(np.zeros(size)) - lowest)
    assert left < 1e-3                                                  # before: 0.4 % to 7 % of the fall was missing
