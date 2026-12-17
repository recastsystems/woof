"""The global driver's line search and its centred gradient check (WOOF-RDA 1.2.6). Runs without a card.

On the 60 km globe the first trial step left the density non-positive at step 2 and the FloatingPointError ended the
run; a trial whose state goes non-finite is now a rejected step. The functions are read from the driver's source, as
the engine modules need a card stack to import.
"""
import ast
import math
import typing
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "woof_rda/engines/global_4dvar/native_15km_8gpu_4dvar.py"
TREE = ast.parse(SRC.read_text(encoding="utf-8"))


def _load(name):
    fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np, "math": math, **{k: getattr(typing, k) for k in ("Any", "Dict", "List", "Optional", "Sequence")}}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(SRC), "exec"), ns)
    return ns[name]


def test_a_non_finite_trial_is_a_rejected_step():
    f = _load("_forward_or_none")

    def blows_up(v, *, store_for_ad):
        raise FloatingPointError("Lockstep non-finite/non-positive state at step 2 (local_ok=False)")

    def fine(v, *, store_for_ad):
        return {"J": float(np.sum(v)), "store": store_for_ad}

    assert f(blows_up, np.ones(3), store_for_ad=True, rank=1, label="t") is None
    assert f(fine, np.ones(3), store_for_ad=False, rank=1, label="t") == {"J": 3.0, "store": False}


def test_both_line_search_sites_go_through_the_rejecting_call():
    main = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_worker_main")
    direct, wrapped = 0, 0
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "_forward_or_none":
                wrapped += 1
            elif node.func.id == "_eval_forward" and node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == "v_try":
                direct += 1
    assert (direct, wrapped) == (0, 2)


def test_centred_differences_are_exact_on_a_quadratic():
    f = _load("centred_fd_checks")
    rng = np.random.default_rng(7)
    n = 50
    m = rng.standard_normal((n, n))
    a = m @ m.T + n * np.eye(n)
    b = rng.standard_normal(n)

    def ev(v, *, store_for_ad):
        return {"J": float(0.5 * v @ a @ v + b @ v)}

    recs = f(ev, b.copy(), 0.0, [1e-1, 1e-2])
    assert [r["step_rms"] for r in recs] == [1e-1, 1e-2]
    for r in recs:
        assert abs(r["fd_over_ad"] - 1.0) < 1e-9
    one_sided = recs[0]["dJ_one_sided"] / recs[0]["pred_dJ_ad"]
    assert abs(one_sided - 1.0) > 1e-3


def test_a_check_that_blows_up_is_recorded_not_raised():
    f = _load("centred_fd_checks")

    def ev(v, *, store_for_ad):
        raise FloatingPointError("x")

    (r,) = f(ev, np.ones(4), 1.0, [1e-3])
    assert r["fd_over_ad"] is None and r["error"] == "x"
