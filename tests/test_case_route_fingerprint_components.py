"""The case-data route names what moved when a checkpoint will not resume.

Breakage it prevents: ``woof run`` on a case file published its experiment
fingerprint as a bare digest, so the checkpoint header carried the hash and
nothing else.  A two-card ERA5 tree's own 16Z checkpoint (4 Dec 2026, MULTI-
GPU-2 arwen-2card item 9) was refused at its resume as "experiment fingerprint
mismatch" with no word of whether the experiment or an input file had moved,
after a shared static cache was rewritten between its write and its resume;
the hour was rerun cold.  The prepared routes already stored named components.
"""
from __future__ import annotations

import ast
import copy
from datetime import timedelta
import json
from pathlib import Path
from types import SimpleNamespace

from woof.core.model import (_jsonable, _payload_digest,
                              experiment_fingerprint,
                              experiment_fingerprint_and_components,
                              restart_identity_payload)
from woof.ingest.preflight import build_input_catalog
from woof.io.restart import tree_fingerprint_mismatch_reason
from test_checkpoint_install_identity import _catalogs_under_two_installs
from test_ingest_preflight import synthetic_case  # noqa: F401  (fixture)

ROOT = Path(__file__).resolve().parents[1]


def _model(fingerprint, components):
    return SimpleNamespace(experiment_fingerprint=fingerprint,
                           _experiment_fingerprint_components=components,
                           nodes_by_grid_id={})


def test_the_digest_is_unchanged_and_the_components_are_its_payload(
        synthetic_case):
    case = synthetic_case
    start = case.exp.start_time
    case.install((start, start + timedelta(minutes=90)))
    catalog = build_input_catalog(case.data)

    digest, components = experiment_fingerprint_and_components(case.exp, catalog)

    # Every checkpoint written before keeps resuming: the digest is the one
    # the payload always gave.
    payload = {"experiment": restart_identity_payload(case.exp),
               "input_catalog": _jsonable(catalog.run_provenance)}
    assert digest == _payload_digest(payload)
    assert digest == experiment_fingerprint(case.exp, catalog)
    # The components are that payload, under the prepared routes' names.
    assert set(components) == {"experiment_identity", "input_catalog"}
    assert _payload_digest({"experiment": components["experiment_identity"],
                            "input_catalog": components["input_catalog"]}) \
        == digest
    # Strict JSON, as the checkpoint header writes it.
    assert json.loads(json.dumps(components, allow_nan=False)) == components


def test_a_rewritten_input_file_is_named_in_the_resume_refusal(
        synthetic_case, tmp_path, monkeypatch):
    relatives, ((one_root, one), (two_root, _two)) = \
        _catalogs_under_two_installs(synthetic_case, tmp_path, monkeypatch)
    exp = synthetic_case.exp
    written, stored = experiment_fingerprint_and_components(exp, one)
    # The same run, one packaged table's bytes rewritten between the
    # checkpoint and the resume.
    edited = two_root / relatives[-1]
    edited.unlink()   # a link to the packaged file: never write through it
    edited.write_bytes((one_root / relatives[-1]).read_bytes() + b"\n")
    live_digest, live = experiment_fingerprint_and_components(
        exp, build_input_catalog(synthetic_case.data))
    assert live_digest != written

    reason = tree_fingerprint_mismatch_reason(
        1, {"experiment_fingerprint": written,
            "experiment_fingerprint_components": stored},
        _model(live_digest, live))

    head = reason[:240]   # the terminal shows a refusal's first 240 characters
    assert "input_catalog differ(s) from the checkpoint" in head
    assert "experiment_identity" not in head
    assert f"woof/data/{relatives[-1]} (bundled_table) sha256" in reason
    assert "fingerprint mismatch" not in reason


def test_a_changed_setting_is_named_by_domain_and_key(synthetic_case):
    case = synthetic_case
    start = case.exp.start_time
    case.install((start, start + timedelta(minutes=90)))
    written, stored = experiment_fingerprint_and_components(
        case.exp, build_input_catalog(case.data))
    live = copy.deepcopy(stored)
    domain = live["experiment_identity"]["domains"][0]
    before = domain["run"]["mp_physics"]
    domain["run"]["mp_physics"] = before + 1

    reason = tree_fingerprint_mismatch_reason(
        1, {"experiment_fingerprint": written,
            "experiment_fingerprint_components": stored},
        _model("0" * 64, live))

    grid = f"d{domain['grid_id']:02d}"
    assert "experiment_identity differ(s) from the checkpoint" in reason
    assert (f"Settings that differ: domains[{grid}].run.mp_physics "
            f"{before} -> {before + 1}") in reason
    assert "Inputs that differ" not in reason


def test_a_long_list_is_cut_and_counted():
    stored = {"input_catalog": {"files": [
        {"role": "forcing", "path": f"f{index:03d}.grb", "sha256": "a" * 64}
        for index in range(20)]}}
    live = {"input_catalog": {"files": [
        {"role": "forcing", "path": f"f{index:03d}.grb", "sha256": "b" * 64}
        for index in range(20)]}}
    reason = tree_fingerprint_mismatch_reason(
        1, {"experiment_fingerprint": "1" * 64,
            "experiment_fingerprint_components": stored},
        _model("2" * 64, live))
    assert "f005.grb (forcing) sha256 aaaaaaaaaaaa -> bbbbbbbbbbbb" in reason
    assert "f006.grb" not in reason
    assert "and 14 more." in reason


def test_a_malformed_record_still_refuses_with_the_component_names():
    """The detail runs inside a refusal: a bad header never raises there."""
    reason = tree_fingerprint_mismatch_reason(
        1, {"experiment_fingerprint": "1" * 64,
            "experiment_fingerprint_components": {
                "input_catalog": {"files": "not a list of records"}}},
        _model("2" * 64, {"input_catalog": {"files": [7, None]}}))
    assert "input_catalog differ(s) from the checkpoint" in reason


def _function(path: Path, name: str) -> ast.FunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return next(node for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == name)


def _publishes(function: ast.FunctionDef, owner: str) -> bool:
    return any(
        isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute)
                and target.attr == "_experiment_fingerprint_components"
                and isinstance(target.value, ast.Name)
                and target.value.id == owner
                for target in node.targets)
        for node in ast.walk(function))


def test_both_case_route_builders_publish_the_components():
    """The wiring, read from the source: the case route's tree builder and the
    single-domain adaptive arm each set the components on the model they build
    (a real build needs a decoded case and a card)."""
    builder = _function(ROOT / "woof" / "core" / "model.py", "build_experiment")
    assert _publishes(builder, "built")
    calls = {node.func.id for node in ast.walk(builder)
             if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert "experiment_fingerprint_and_components" in calls
    assert "experiment_fingerprint" not in calls

    single = _function(ROOT / "woof" / "runtime.py",
                       "_model_from_prepared_single")
    assert _publishes(single, "model")
    runner = _function(ROOT / "woof" / "runtime.py", "_run_experiment")
    assert any(isinstance(node, ast.Call)
               and isinstance(node.func, ast.Name)
               and node.func.id == "_model_from_prepared_single"
               and any(keyword.arg == "components" for keyword in node.keywords)
               for node in ast.walk(runner))


def test_an_output_only_switch_resumes_as_on_the_prepared_routes(synthetic_case):
    """The restart contract lets a resume change the output-only diagnostic
    switches; the prepared routes admit it through their named components, and
    with components the case route reads the same rule."""
    from woof.io.restart import _identity_matches_under_current_rules

    case = synthetic_case
    start = case.exp.start_time
    case.install((start, start + timedelta(minutes=90)))
    written, stored = experiment_fingerprint_and_components(
        case.exp, build_input_catalog(case.data))
    header = {"experiment_fingerprint": written,
              "experiment_fingerprint_components": stored}

    switched = copy.deepcopy(stored)
    switched["experiment_identity"]["domains"][0]["run"]["hailcast_opt"] = 1
    assert _identity_matches_under_current_rules(header, _model("0" * 64, switched))

    physics = copy.deepcopy(stored)
    physics["experiment_identity"]["domains"][0]["run"]["mp_physics"] += 1
    assert not _identity_matches_under_current_rules(header, _model("0" * 64, physics))
