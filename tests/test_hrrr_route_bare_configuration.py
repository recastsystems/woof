"""A native HRRR configuration with no namelists beside it.

The native HRRR route runs WRF namelists, not the TOML, and until 2.8.1
it found those files only when the chain started: a configuration no
door had saved -- written by a program, by hand, or by
``woof import-namelist`` -- passed ``woof go --dry-run`` and was
refused three seconds into the real run.  Now the run writes the set
from the configuration into its own folder, and a configuration the set
cannot carry is refused by the dry run and the real run alike, before
anything is fetched, with the source of the same model whose route
reads the configuration itself named as the way out.

CPU-only: the stages are captured at the ``run_stage`` seam.
"""

from __future__ import annotations

import contextlib
import io
import json
from functools import lru_cache
import shutil
import tomllib
from pathlib import Path

import pytest

import woof.capabilities as capabilities
import woof.go_cli as go_cli
import woof.prepared_domain_tree_forecast as tree
import woof.runplan as runplan_module
from woof.cli import main
from woof.hrrr_route_inputs import render_namelist_input, route_input_paths
from woof.runplan import PlanError, generate_intent_config
from woof.toml_document import emit_experiment_toml
from woof.provenance_gate import BANNER_ENV

from test_runplan_hrrr_tree import _Observer, _plan, _stage


#: A fetched-source receipt in the real fetch's shape.  Since abf04433ed8
#: (parallel cache reuse) the chain snapshots it (launch_supplements.
#: hrrr_source_manifest) right after the fetch, so a placeholder byte is a
#: malformed manifest that stops the chain before the preparation stage.
_FETCHED_SUMS = "0" * 64 + "  hrrr.t12z.wrfprsf00.grib2\n"


def _bare(config, *, keep_wps=False, edit=None):
    """The same configuration with its route namelists taken away."""

    companions = {role: path.read_bytes()
                  for role, path in route_input_paths(config).items()}
    for role, path in route_input_paths(config).items():
        if role == "wps_namelist" and keep_wps:
            continue
        path.unlink()
    if edit is not None:
        raw = tomllib.loads(config.read_text(encoding="utf-8"))
        edit(raw)
        config.write_text(emit_experiment_toml(raw), encoding="utf-8")
    return companions


def _experiment(config):
    from woof.domain_wizard import experiment_from_text

    return experiment_from_text(config.read_text(encoding="utf-8"),
                                source=str(config))


def _relax_w_the_namelists_cannot_state(raw):
    """The nest-style boundary relaxation of w has no WRF namelist spelling.

    (moist_cq = false was this example until the forecast read it from
    the TOML: it joined ROUTE_FORECAST_TOML_FIELDS, so it no longer
    refuses.)
    """

    raw["shared"]["relax_w"] = True


def _drive_chain(plan, config, exp, monkeypatch, observer=None):
    staged: list[tuple[str, list[str]]] = []
    tree_root = plan.run_dir / "chain" / "hrrr-hierarchy"

    def run_stage(label, command, **kwargs):
        staged.append((label, [str(part) for part in command]))
        if label == "hierarchy":
            tree_root.mkdir(parents=True, exist_ok=True)
            (tree_root / "receipt.json").write_text(json.dumps(
                {"schema": "gpuwm-native-hrrr-hierarchy-direct-v1",
                 "status": "PASS"}), encoding="utf-8")

    def fake_fetch(arguments, run_dir, **_kwargs):
        out = Path(arguments[arguments.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "SHA256SUMS").write_text(_FETCHED_SUMS, encoding="utf-8")
        return {}

    monkeypatch.setattr(go_cli, "run_stage", run_stage)
    monkeypatch.setattr(runplan_module, "_run_fetch", fake_fetch)
    monkeypatch.setattr(tree, "main", lambda argv, *, observer=None: 0)
    monkeypatch.setattr(runplan_module, "_chain_render",
                        lambda plan, **kwargs: {"ok": True})
    with contextlib.redirect_stdout(io.StringIO()):
        runplan_module._hrrr_chain(plan, config_path=config, exp=exp,
                                   observer=observer or _Observer(),
                                   run_dir=plan.run_dir)
    return staged


def test_a_bare_configuration_runs_from_namelists_written_into_its_run_folder(
        tmp_path, monkeypatch, authored):
    plan, config = authored
    written = _bare(config, keep_wps=True)
    exp = _experiment(config)

    staged = _drive_chain(plan, config, exp, monkeypatch)

    prepare = _stage(staged, "prepare")
    hierarchy = _stage(staged, "hierarchy")
    into = plan.run_dir / "chain" / "route-inputs"
    used = route_input_paths(into / config.name)
    assert prepare[prepare.index("--namelist-input") + 1] == str(used["namelist_input"])
    assert prepare[prepare.index("--domain-spec") + 1] == str(used["target_domain"])
    assert (hierarchy[hierarchy.index("--stock-wrf-namelist-input") + 1]
            == str(used["stock_namelist_input"]))
    # The files the run wrote are byte for byte the ones the door wrote,
    # because both come from one renderer over one configuration.
    for role in ("target_domain", "namelist_input", "stock_namelist_input"):
        assert used[role].read_bytes() == written[role], role
    # Nothing is written beside the user's configuration.
    assert not any(path.exists() for role, path in route_input_paths(config).items()
                   if role != "wps_namelist")


def test_a_bare_configuration_with_no_wps_namelist_gets_one_rendered(
        tmp_path, monkeypatch, authored):
    plan, config = authored
    _bare(config)
    staged = _drive_chain(plan, config, _experiment(config), monkeypatch)

    prepare = _stage(staged, "prepare")
    wps = Path(prepare[prepare.index("--wps-namelist") + 1])
    assert wps.parent == plan.run_dir / "chain" / "route-inputs"
    assert "interval_seconds = 3600" in wps.read_text(encoding="utf-8")


def _front_door_sees_the_gpu_runtime(monkeypatch):
    """The install preflight answers as on an install with CuPy.

    A real ``woof go`` passes the front door's install preflight
    (``woof.cli.main``) before it dispatches, and on an install without
    CuPy that refuses first, for a reason that is not this
    configuration's, so the comparison below would read the install
    refusal against the dry run's route refusal.  Only the preflight's
    question is answered; the runtime itself is not provided.  On an
    install without CuPy, then, any import of it on the way to the route
    check still fails and ``woof go`` reports the missing runtime, so
    this test also proves the real run refuses this configuration
    without loading CUDA.
    """

    installed = capabilities.is_installed
    monkeypatch.setattr(
        capabilities, "is_installed",
        lambda module: (str(module).split(".", 1)[0]
                        == capabilities.GPU_RUNTIME.module
                        or installed(module)))


def test_the_dry_run_and_the_real_run_refuse_what_the_namelists_cannot_carry(
        tmp_path, monkeypatch, capsys, authored):
    plan, config = authored
    _bare(config, keep_wps=True, edit=_relax_w_the_namelists_cannot_state)
    exp = _experiment(config)
    capsys.readouterr()

    def refusal(err):
        return [line for line in err.splitlines()
                if line.startswith("woof go:")]

    with monkeypatch.context() as doors:
        _front_door_sees_the_gpu_runtime(doors)
        # The startup banner is a "woof go:" line too, printed once per
        # process: the count below would depend on which test ran first.
        doors.setenv(BANNER_ENV, "0")
        assert main(["go", str(config), "--dry-run"]) == 2
        dry = refusal(capsys.readouterr().err)
        outdir = tmp_path / "real-run"
        assert main(["go", str(config), "--outdir", str(outdir)]) == 2
        real = refusal(capsys.readouterr().err)
    with pytest.raises(PlanError) as chain:
        _drive_chain(plan, config, exp, monkeypatch)

    assert len(dry) == 1
    for said in (dry[0], real[0], str(chain.value)):
        assert "relax_w" in said
        assert "namelist.input" in said or "namelist_input" in said
        assert '[fetch] source = "hrrr-prs"' in said
    # The same sentence at both doors, and the real run refused before it
    # claimed a run folder or fetched a byte.
    assert dry == real
    assert not outdir.exists()


def test_the_way_out_is_read_off_the_source_table():
    from woof.hrrr_route_inputs import configuration_reading_sources

    assert configuration_reading_sources("hrrr") == ("hrrr-prs", "hrrr-native")
    assert "hrrr" not in configuration_reading_sources("hrrr")
    assert configuration_reading_sources("not-a-source") == ()


def test_an_imported_configuration_gets_the_namelists_it_was_imported_from(
        tmp_path, authored):
    """`woof import-namelist` writes radiation in the aggregate spelling.

    The route's renderer wrote that as ``ra_lw_physics = -1``, which its
    own importer refuses, so an uploaded WRF namelist could never run
    on the native HRRR route.
    """

    from woof.namelist_import import import_namelists

    _plan_unused, config = authored
    paths = route_input_paths(config)
    text, _report = import_namelists(paths["wps_namelist"],
                                     paths["namelist_input"], name="uploaded")
    raw = tomllib.loads(text)
    assert raw["shared"].get("ra_physics") == 4
    assert "ra_lw_physics" not in raw["shared"]
    raw["fetch"] = tomllib.loads(config.read_text(encoding="utf-8"))["fetch"]
    uploaded = tmp_path / "upload" / "uploaded.toml"
    uploaded.parent.mkdir()
    uploaded.write_text(emit_experiment_toml(raw), encoding="utf-8")
    exp = _experiment(uploaded)

    from woof.namelist_import import parse_namelist_text

    rendered = render_namelist_input(exp)
    physics = parse_namelist_text(rendered)["physics"]
    assert physics["ra_lw_physics"] == [4] * len(exp.domains)
    assert physics["ra_sw_physics"] == [4] * len(exp.domains)

    from woof.hrrr_route_inputs import run_route_inputs

    assert run_route_inputs(uploaded, exp, raw=raw) is None
    written = run_route_inputs(uploaded, exp, raw=raw,
                               into=tmp_path / "run" / "route-inputs")
    assert written["namelist_input"].read_text(encoding="utf-8") == rendered


def test_a_parameter_set_rides_the_namelists_the_route_writes(tmp_path, authored):
    """A [physics_params] set on the HRRR route reaches the run.

    THE BREAKAGE: the route re-reads the namelists it writes, which have
    no spelling for a parameter set, so the re-read declared no set in the
    process the configuration had bound to one, and
    :func:`woof.physics_params.declare` refused every set ("declares
    physics parameter set none but this process already runs set ...")
    before the fetch.  Measured on a 3 km HRRR `woof go` with
    sas.tfac = 0.25, 17 Dec 2026.
    """

    from woof import physics_params as pp
    from woof.hrrr_hierarchy_direct import _native_experiment
    from woof.hrrr_route_inputs import run_route_inputs

    _plan_unused, config = authored
    values = {}

    def add_set(raw):
        # A constant of a scheme the authored suite runs.
        surface = raw["shared"].get("sf_sfclay_physics")
        values.update({"mynn.czil": 0.1} if surface == 5 else {"ruc.rs": 1.2})
        raw["physics_params"] = {"name": "route-member", "values": dict(values)}

    _bare(config, edit=add_set)
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    pp.reset_for_tests()
    try:
        exp = _experiment(config)
        assert exp.physics_params is not None and pp.active() == exp.physics_params
        assert run_route_inputs(config, exp, raw=raw) is None
        written = run_route_inputs(config, exp, raw=raw,
                                   into=tmp_path / "run" / "route-inputs")
        native, _, _ = _native_experiment(written["wps_namelist"],
                                          written["namelist_input"])
        assert native.physics_params.sha256() == exp.physics_params.sha256()
        assert pp.active().changed() == tuple(sorted(values))
    finally:
        pp.reset_for_tests()


# ---------------------------------------------------------------------------
# A child that never mentions radiation.  `radt = 0` means "not stated
# here", so the child runs radt_minutes (twelve minutes), and the route's
# namelist states that cadence as radt = 12.  The round trip compared the
# raw fields and refused the pair as a different forecast, which turned
# away every bare nested configuration whose child leaves radt unset.


def _child_states_no_radiation_cadence(raw):
    for row in raw["domain"][1:]:
        row.pop("radt", None)
        row.pop("radt_minutes", None)


def _config_plan(tmp_path, config):
    from woof.runplan import PLAN_SCHEMA, load_plan

    path = tmp_path / "bare-plan.json"
    path.write_text(json.dumps({
        "schema": PLAN_SCHEMA, "name": "bare-plan", "route": "prepared",
        "config": {"path": str(config)},
        "output_root": str(tmp_path / "bare-out")}), encoding="utf-8")
    return load_plan(path)


def test_a_child_with_no_radt_resolves_and_runs_on_its_effective_cadence(
        tmp_path, monkeypatch, authored):
    from woof.config import effective_radt_minutes
    from woof.hrrr_route_inputs import run_route_inputs
    from woof.namelist_import import parse_namelist_text
    from woof.runplan import resolve_plan

    plan, config = authored
    _bare(config, edit=_child_states_no_radiation_cadence)
    exp = _experiment(config)
    raw = tomllib.loads(config.read_text(encoding="utf-8"))
    child = exp.domains[1].run
    # The case under test: the child's row says nothing, and it runs the
    # twelve minutes radt_minutes carries.
    assert child.radt == 0.0
    assert effective_radt_minutes(child) == 12.0

    assert run_route_inputs(config, exp, raw=raw) is None
    resolve_plan(_config_plan(tmp_path, config), require_inputs=False)

    staged = _drive_chain(plan, config, exp, monkeypatch)
    prepare = _stage(staged, "prepare")
    namelist = Path(prepare[prepare.index("--namelist-input") + 1])
    radt = parse_namelist_text(
        namelist.read_text(encoding="utf-8"))["physics"]["radt"]
    assert [float(value) for value in radt] == [
        effective_radt_minutes(domain.run) for domain in exp.domains]


def test_the_identity_compares_the_radiation_cadence_a_domain_runs():
    from woof.ingest.prepared_cache import effective_prepared_domain_config

    def cadence(radt, radt_minutes):
        return effective_prepared_domain_config(
            {"run": {"radt": radt, "radt_minutes": radt_minutes}})["run"]

    # Unstated radt runs radt_minutes; a positive radt overrides it.
    assert cadence(0.0, 12.0) == cadence(12.0, 12.0) == cadence(12.0, 5.0)
    # A different cadence is still a different forecast.
    assert cadence(0.0, 12.0) != cadence(6.0, 12.0)
    assert cadence(0.0, 0.0) != cadence(0.0, 12.0)


class _Warnings(_Observer):
    """Records the chain's warnings and swallows the rest."""

    def __init__(self):
        self.said = []

    def warn(self, code, message, **fields):
        self.said.append((code, message, fields))


def test_a_partial_set_says_the_namelists_beside_it_are_not_what_runs(
        tmp_path, monkeypatch, authored):
    """A hand-edited namelist.input beside an incomplete set does not run.

    The run writes the whole set from the configuration, so an edit to
    the one file left beside it would look applied and not be.  The run
    says which files it did not read and where the set it ran is.
    """

    plan, config = authored
    beside = route_input_paths(config)
    beside["target_domain"].unlink()
    observer = _Warnings()
    _drive_chain(plan, config, _experiment(config), monkeypatch,
                 observer=observer)

    (code, message, fields), = [said for said in observer.said
                                if said[0] == "route_inputs_rendered"]
    assert fields["unread"] == [beside["namelist_input"].name,
                                beside["stock_namelist_input"].name]
    assert fields["missing"] == [beside["target_domain"].name]
    assert fields["written"] == str(plan.run_dir / "chain" / "route-inputs")
    assert beside["namelist_input"].name in message


def test_a_complete_set_is_read_where_it_sits_and_says_nothing(
        tmp_path, monkeypatch, authored):
    plan, config = authored
    observer = _Warnings()
    staged = _drive_chain(plan, config, _experiment(config), monkeypatch,
                          observer=observer)
    prepare = _stage(staged, "prepare")
    assert (prepare[prepare.index("--namelist-input") + 1]
            == str(route_input_paths(config)["namelist_input"]))
    assert not [said for said in observer.said
                if said[0] == "route_inputs_rendered"]


def test_a_set_written_before_the_configuration_changed_is_not_what_runs(
        tmp_path, monkeypatch, authored):
    """``[shared] gsd_diagnostics = 1`` added after the door wrote the set.

    WOOF a trial run (HRRR 2026-03-10 12Z, 3 km + 1 km):
    ``woof domain`` wrote the configuration and its complete set, the
    worker then turned on the hourly storm maxima in the TOML, and the run
    read the stale set.  The root preparation reads the TOML, the
    hierarchy read d01 from the set, and the binding refused the run after
    the fetch and the root preparation: "native namelist d01 trajectory
    controls differ from the sealed root preparation: run.gsd_diagnostics".
    """

    import re

    from woof.hrrr_configuration import resolve_root_experiment
    from woof.hrrr_hierarchy_direct import (
        _native_experiment, _sealed_root_rrtmg_compatibility,
        _sealed_root_rrtmg_variant, _validated_root_preparation_binding)
    from woof.ingest.hrrr_target import load_hrrr_target_domain
    from woof.ingest.prepared_cache import prepared_domain_config_identity
    from woof.vertical_contract import explicit_vertical_from_wrf_namelist

    plan, config = authored
    beside = route_input_paths(config)
    door_set = {role: path.read_bytes() for role, path in beside.items()}
    # The worker's own edit (severe_ml.with_storm_maxima), after the door.
    text = config.read_text(encoding="utf-8")
    text = re.sub(r"(?m)^\[shared\]\s*$", "[shared]\ngsd_diagnostics = 1",
                  text, count=1)
    config.write_text(text, encoding="utf-8")
    exp = _experiment(config)
    assert [domain.run.gsd_diagnostics for domain in exp.domains] == [1] * len(exp.domains)
    assert b"gsd_diagnostics" not in door_set["namelist_input"]

    observer = _Warnings()
    staged = _drive_chain(plan, config, exp, monkeypatch, observer=observer)

    prepare = _stage(staged, "prepare")
    hierarchy = _stage(staged, "hierarchy")
    used = route_input_paths(plan.run_dir / "chain" / "route-inputs" / config.name)
    assert prepare[prepare.index("--namelist-input") + 1] == str(used["namelist_input"])
    assert hierarchy[hierarchy.index("--namelist-input") + 1] == str(used["namelist_input"])
    assert "gsd_diagnostics" in used["namelist_input"].read_text(encoding="utf-8")
    # The door's set beside the configuration is left as it was.
    assert {role: path.read_bytes() for role, path in beside.items()} == door_set
    (code, message, fields), = [said for said in observer.said
                                if said[0] == "route_inputs_rendered"]
    assert fields["disagreeing"] == ["run.gsd_diagnostics"]
    assert "run.gsd_diagnostics" in message

    # The binding the hierarchy runs, on what the two stages now read: the
    # root preparation's d01 from the TOML, the hierarchy's from the set.
    target = load_hrrr_target_domain(used["target_domain"])
    root, _tables = resolve_root_experiment(
        target=target,
        vertical=explicit_vertical_from_wrf_namelist(
            used["namelist_input"], expected_nz=target.nz, context="test"),
        namelist_input=used["namelist_input"], start_time=exp.start_time,
        run_seconds=int(exp.run_seconds), experiment_config=config,
        wps_namelist=used["wps_namelist"],
        history_interval_seconds=int(exp.domains[0].history_interval_s))
    sealed = {"domain_config": prepared_domain_config_identity(root.root),
              "namelist_sha256": "a" * 64}
    native, _resolved, _report = _native_experiment(
        used["wps_namelist"], used["namelist_input"],
        rrtmg_variant=_sealed_root_rrtmg_variant(sealed),
        rrtmg_compatibility=_sealed_root_rrtmg_compatibility(sealed))
    assert [domain.run.gsd_diagnostics for domain in native.domains] == [1] * len(exp.domains)
    _validated_root_preparation_binding(sealed, native.domains[0])


@pytest.fixture(scope="module")
def authored_template(tmp_path_factory):
    @lru_cache(maxsize=1)
    def template():
        # Generate after function-scoped geography and device stubs are active.
        root = tmp_path_factory.mktemp("hrrr-authored")
        with contextlib.redirect_stdout(io.StringIO()):
            return generate_intent_config(_plan(root), destination=root / "authored")[0]
    return template


@pytest.fixture
def authored(tmp_path, authored_template):
    template = authored_template()
    destination = tmp_path / "authored"
    shutil.copytree(template.parent, destination)
    return _plan(tmp_path), destination / template.name
