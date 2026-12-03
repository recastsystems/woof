# SPDX-License-Identifier: Apache-2.0
"""--ad-backend: plan by default and unchanged; the experimental live tape answers adjoint-test only."""
from woof.hex.ad import backends


def test_default_backend_is_the_plan_route_and_never_refused():
    assert backends.DEFAULT_BACKEND == "plan"
    for door in ("tangent", "adjoint-test", "sensitivity", "param-grad"):
        assert backends.refusal("plan", door, None) is None


def test_unknown_backend_and_wrong_door_are_refused_by_name():
    assert "the back ends are plan, livetape" in backends.refusal("nope", "adjoint-test", None)
    assert "not on param-grad" in backends.refusal("livetape", "param-grad", None)


def test_livetape_refuses_a_whole_step_door_in_one_line():
    for door in ("tangent", "sensitivity"):
        line = backends.refusal("livetape", door, None)
        assert line.startswith("--ad-backend livetape (experimental) answers adjoint-test only: ")
        assert "whole-step" in line and "\n" not in line


def test_livetape_names_every_blocker_on_an_install_without_it(monkeypatch):
    monkeypatch.setattr(backends, "_has_module", lambda name: False)
    monkeypatch.setattr(backends, "_has_kernels", lambda: False)
    line = backends.refusal("livetape", "adjoint-test", None)
    assert line.startswith("--ad-backend livetape (experimental) cannot run here: ")
    for clause in ("launch observer", "live-tape kernels"):
        assert clause in line
    assert "\n" not in line


def test_livetape_runs_when_its_prerequisites_are_installed(monkeypatch):
    monkeypatch.setattr(backends, "_has_module", lambda name: True)
    monkeypatch.setattr(backends, "_has_kernels", lambda: True)
    assert backends.refusal("livetape", "adjoint-test", None) is None


def test_doors_take_the_backend_word_with_plan_as_default():
    import argparse
    from woof.hex import ad_doors
    parser = argparse.ArgumentParser()
    ad_doors.add_ad_parsers(parser.add_subparsers(dest="cmd"))
    for door in backends.BACKEND_DOORS:
        args = parser.parse_known_args([door, "--out", "o"])[0]
        assert args.ad_backend == "plan"
        assert args.livetape_capture is None and args.livetape_plan is None


def test_every_derivative_door_asks_the_back_end_before_anything_else():
    """THE BREAKAGE THIS PREVENTS (the 0.7.0 fold check): param-grad took --ad-backend livetape and ran the plan route
    without a word, because its door never asked. Each door's first statement is the back-end refusal."""
    import ast
    import inspect

    from woof.hex import ad_doors

    for name, door in (("run_tangent", "tangent"), ("run_adjoint_test", "adjoint-test"),
                       ("run_sensitivity", "sensitivity"), ("run_param_grad", "param-grad")):
        body = ast.parse(inspect.getsource(getattr(ad_doors, name))).body[0].body
        calls = [node.value for node in body[:3] if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)]
        assert any(getattr(call.func, "id", "") == "refuse_backend" and call.args[1].value == door for call in calls), name
