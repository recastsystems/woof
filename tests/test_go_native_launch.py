"""Human launch uses the executable native routes declared by the registry."""

from __future__ import annotations

import dataclasses
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from woof import capabilities, fetch_routes, go_cli, runplan, source_adapters
from woof.cli import build_parser, main


# Seconds a command started here may take. It only ends a hang: alone the command takes about 10 s, and the 60 s that
# stood here ran out on a machine with a load of 549.
LIMIT = 300


def emit(tmp_path, source="icon-eu", ladder="12", *, subprocess_door=False):
    config = tmp_path / "weather area.toml"
    args = ["domain", "--point=50.1,8.7" if source != "hrrr" else
            "--point=39,-98", "--card", "16gb", "--ladder", ladder,
            "--source", source, "--cycle", "2026-08-18T06", "--hours", "3",
            "--out", str(config)]
    if subprocess_door:
        result = subprocess.run([sys.executable, "-m", "woof.cli", *args],
                                capture_output=True, text=True, timeout=LIMIT)
        assert result.returncode == 0, result.stdout + result.stderr
        return config, result.stdout
    assert main(args) == 0
    return config


@pytest.mark.parametrize("source,ladder", [("icon-eu", "12"),
                                            ("icon-eu", "12-3"),
                                            ("hrrr", "12")])
def test_native_config_has_a_runnable_human_next_command(
        tmp_path, source, ladder):
    """Real CLI processes, including paths with spaces; no bridges or GPU."""
    config, printed = emit(tmp_path, source, ladder, subprocess_door=True)
    line = next("woof go " + line.split("woof go ", 1)[1]
                for line in printed.splitlines() if "woof go " in line
                and not line.lstrip().startswith("#"))
    tokens = shlex.split(line, comments=True)
    parsed = build_parser().parse_args(tokens[1:])
    assert parsed.func is go_cli.go_main
    assert Path(parsed.config) == config
    from _staged_geog import staged_case_data_env

    # The dry run asks the default geography, as the launch does.
    env = staged_case_data_env(tmp_path / "case-data")
    result = subprocess.run(
        [sys.executable, "-m", "woof.cli", *tokens[1:], "--dry-run"],
        capture_output=True, text=True, timeout=LIMIT, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"go: {source}, {2 if '-' in ladder else 1} domain(s)" in result.stdout
    assert "sha256" not in result.stdout
    launch = next(line.removeprefix("Run: ") for line in result.stdout.splitlines()
                  if line.startswith("Run: "))
    rerun = shlex.split(launch)
    assert build_parser().parse_args(rerun[1:]).func is go_cli.go_main
    assert "--dry-run" not in rerun
    # A second real process consumes the EXACT printed argv, adding only dry-run.
    again = subprocess.run(
        [sys.executable, "-m", "woof.cli", *rerun[1:], "--dry-run"],
        capture_output=True, text=True, timeout=LIMIT, env=env)
    assert again.returncode == 0, again.stdout + again.stderr
    assert not (tmp_path / "weather area-go").exists()


def test_registry_extension_reaches_go_without_adding_a_source_name(
        tmp_path, monkeypatch, capsys):
    config = emit(tmp_path)
    donor = source_adapters.get_source_adapter("icon-eu")
    name = "future-native-model"
    graft = dataclasses.replace(donor, source_id=name, aliases=())
    monkeypatch.setattr(source_adapters, "_ADAPTERS",
                        (*source_adapters.source_adapters(), graft))
    monkeypatch.setattr(source_adapters, "_ALIASES",
                        {**source_adapters._ALIASES, name: graft})
    monkeypatch.setattr(fetch_routes, "_ROUTES",
                        {**fetch_routes._ROUTES,
                         name: fetch_routes._ROUTES[donor.source_id]})
    config.write_text(config.read_text().replace('source = "icon-eu"',
                                               f'source = "{name}"'))
    capsys.readouterr()
    assert main(["go", str(config), "--dry-run"]) == 0
    assert f"go: {name}" in capsys.readouterr().out
    assert runplan.prepared_chain_for_source(name) == "prepared:staged"


def _recentre(config: Path, lat: float, lon: float) -> None:
    """Move an emitted config's root to LAT, LON, leaving every other key."""

    text = config.read_text(encoding="utf-8")
    for key, value in (("ref_lat", lat), ("ref_lon", lon),
                       ("stand_lon", lon)):
        text, count = re.subn(rf"(?m)^{key} = .*$", f"{key} = {value}", text)
        assert count == 1, key
    config.write_text(text, encoding="utf-8")


def test_plan_review_refuses_a_root_the_source_grid_does_not_reach(
        tmp_path, capsys):
    """A root outside the [fetch] source's coverage is refused at review.

    Breakage it prevents: such a domain was refused only at the root
    forcing stage of the preparation, after the whole cycle had been
    downloaded and decoded.  The refusal names the coverage the source's
    row declares, read here from that row rather than written down.
    """
    config = emit(tmp_path)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(tmp_path / "inside"),
                 "--dry-run"]) == 0
    _recentre(config, 44.6, -67.9)
    out = tmp_path / "uncreated"
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--dry-run"]) == 2
    error = capsys.readouterr().err
    window = source_adapters.get_source_adapter("icon-eu").coverage_window
    assert "[fetch] source icon-eu does not cover this domain" in error
    assert f"(lon {window.west:g}..{window.east:g})" in error
    assert f"(lat {window.south:g}..{window.north:g})" in error
    assert "downloaded and decoded" in error
    assert not out.exists()


def test_any_row_that_declares_a_coverage_is_reviewed_on_the_go_chain(
        tmp_path, monkeypatch):
    """The review reads the row, not a source name.

    A row on the rw-wps ``woof go`` chain is given a regional window, and
    a root outside that window is refused before the chain names a fetch.
    ``[fetch] area`` is dropped so only the root is judged; the area has
    its own gate (:func:`woof.fetch.validate_fetch_area`).
    """
    config = emit(tmp_path, source="gfs")
    assert runplan.prepared_chain_for_source("gfs") == "prepared:go"
    donor = source_adapters.get_source_adapter("gfs")
    window = source_adapters.get_source_adapter("icon-eu").coverage_window
    graft = dataclasses.replace(donor, coverage_window=window)
    monkeypatch.setattr(source_adapters, "_ADAPTERS", tuple(
        graft if row is donor else row
        for row in source_adapters.source_adapters()))
    monkeypatch.setattr(source_adapters, "_ALIASES", {
        name: graft if row is donor else row
        for name, row in source_adapters._ALIASES.items()})
    text, count = re.subn(r"(?m)^area = .*\n", "",
                          config.read_text(encoding="utf-8"))
    assert count == 1
    config.write_text(text, encoding="utf-8")
    _recentre(config, 44.6, -67.9)
    with pytest.raises(go_cli.GoRefusal) as refused:
        go_cli.plan_from_config(config, outdir=tmp_path / "uncreated")
    message = str(refused.value)
    assert "[fetch] source gfs does not cover this domain" in message
    assert f"(lon {window.west:g}..{window.east:g})" in message
    assert not (tmp_path / "uncreated").exists()


def test_registered_plan_review_reads_products_with_the_engine_tokenizer(
        tmp_path, monkeypatch, capsys):
    """The registered route admits a section term whole and names a typo.

    ``0.1/wa`` closes the level list of ``xsec:QCLOUD=0.01,0.1/wa``; it is
    not a product, and a misspelled product is refused by name before the
    run folder exists.
    """
    config = emit(tmp_path)
    monkeypatch.setattr(runplan, "render_catalog", lambda: {
        "engine": "rust",
        "products": [{"name": "composite_reflectivity"}],
        "group_keywords": ["direct", "derived", "windowed"]})
    for spec in ("composite_reflectivity,xsec:QCLOUD=0.01,0.1/wa",
                 "xsec:wa=1,2,5@5"):
        capsys.readouterr()
        assert main(["go", str(config), "--dry-run", "--products", spec,
                     "--section=50.0,8.5,50.2,8.9"]) == 0, spec
        assert "-> render" in capsys.readouterr().out, spec
    out = tmp_path / "uncreated"
    assert main(["go", str(config), "--outdir", str(out), "--dry-run",
                 "--products", "xsec:QCLOUD=0.01,0.1/wa,compsite_reflectivity",
                 "--section=50.0,8.5,50.2,8.9"]) == 2
    error = capsys.readouterr().err
    assert "'compsite_reflectivity'" in error and "'0.1/wa'" not in error
    assert "catalog does not carry" in error
    assert not out.exists()


def test_registered_go_records_its_section_line_and_refuses_one_missing(
        tmp_path, monkeypatch, capsys):
    """The registered route takes ``--section`` and the plan carries it.

    The line is a run option of the plan this route builds and runs, so
    every render the run draws reads it from there; the printed re-run
    command keeps it.  An ``xsec:`` term with no line is refused by name
    before the run folder exists.
    """
    config = emit(tmp_path)
    monkeypatch.setattr(runplan, "render_catalog", lambda: {
        "engine": "rust",
        "products": [{"name": "composite_reflectivity"}],
        "group_keywords": ["direct", "derived", "windowed"]})
    spec = "composite_reflectivity,xsec:QCLOUD=0.01,0.1/wa"
    line = "50.0,8.5,50.2,8.9"
    built = []
    real_build = runplan.build_plan

    def record(raw, **kwargs):
        plan = real_build(raw, **kwargs)
        built.append(plan)
        return plan

    monkeypatch.setattr(runplan, "build_plan", record)
    assert main(["go", str(config), "--dry-run", "--products", spec,
                 f"--section={line}"]) == 0
    printed = capsys.readouterr().out
    rerun = next(row.removeprefix("Run: ") for row in printed.splitlines()
                 if row.startswith("Run: "))
    assert f"--section={line}" in shlex.split(rerun)
    assert built and all(plan.run_options["render_section"] == line
                         for plan in built)
    monkeypatch.setattr(runplan, "build_plan", real_build)
    out = tmp_path / "uncreated"
    for refused in ("xsec:QCLOUD=0.01,0.1/wa", spec):
        assert main(["go", str(config), "--outdir", str(out), "--dry-run",
                     "--products", refused]) == 2
        error = capsys.readouterr().err
        assert "'xsec:QCLOUD=0.01,0.1/wa'" in error
        assert "--section" in error
        assert not out.exists()
    # The plan document itself refuses the same request.
    def plan_of(options):
        return runplan.build_plan({
            "schema": runplan.PLAN_SCHEMA, "name": "p", "route": "prepared",
            "config": {"path": str(config)}, "run_options": options,
            "output_root": str(tmp_path / "plan-run")},
            source="test", base_dir=tmp_path, sha256="0" * 64)

    with pytest.raises(runplan.PlanError, match="render_section"):
        plan_of({"render_products": spec})
    with pytest.raises(runplan.PlanError, match="less than 1 km apart"):
        plan_of({"render_products": spec,
                 "render_section": "50.0,8.5,50.0,8.5"})
    plan = plan_of({"render_products": spec, "render_section": line})
    assert plan.run_options["render_section"] == line
    assert runplan._chain_render_plan(
        plan, forecast_dir=tmp_path / "f",
        run_dir=tmp_path)["render_section"] == line


def test_unsupported_source_refuses_before_creating_output(
        tmp_path, capsys):
    config = emit(tmp_path)
    config.write_text(config.read_text().replace('source = "icon-eu"',
                                               'source = "missing-model"'))
    capsys.readouterr()
    out = tmp_path / "uncreated"
    assert main(["go", str(config), "--outdir", str(out), "--dry-run"]) == 2
    error = capsys.readouterr().err
    assert "missing-model has no automatic native launch route" in error
    assert "Next: woof sources" in error
    assert not out.exists()
    build_parser().parse_args(["sources"])


@pytest.mark.parametrize("with_supplement", [False, True])
@pytest.mark.parametrize("with_initial", [False, True, "recipe"])
def test_go_executes_the_existing_staged_chain_and_carries_the_manifest(
        tmp_path, monkeypatch, capsys, with_supplement, with_initial):
    """Stub only expensive stages: real plan, route selection and handoff binding."""
    from woof import stage_cli

    allow_launch_resources(monkeypatch)
    config = emit(tmp_path)
    data = tmp_path / "shared data"
    geog = tmp_path / "GEOG"
    geog.mkdir()
    out = tmp_path / "forecast"
    observed = []
    handoff = ["--source", "icon-eu", "--input-list", str(data / "inputs.txt")]
    donor = tmp_path / "declared donor.grib"
    donor.write_bytes(b"explicit donor bytes")
    extra = ["--supplement", f"surface={donor}"] if with_supplement else []
    initial = tmp_path / "analysis.json"
    initial.write_text("{}")
    initial_flag = ["--initial-inputs", str(initial)] if with_initial is True else []
    if with_initial == "recipe":
        config.write_text(config.read_text().replace('[fetch]',
            '[fetch]\ninitial_source = "hrrr-native"'))

    def fetch(argv, run_dir, **kwargs):
        if argv[argv.index("--source") + 1] == "hrrr-native":
            observed.append(("initial-fetch", list(argv)))
            folder = Path(argv[argv.index("--out") + 1])
            folder.mkdir(parents=True)
            native = folder / "native.grib2"
            native.write_bytes(b"analysis")
            (folder / fetch_routes.PREP_ARGUMENTS_NAME).write_text(json.dumps({
                "schema": fetch_routes.PREP_ARGUMENTS_SCHEMA,
                "source": "hrrr-native", "prep_source": "hrrr-native",
                "argv": ["--source", "hrrr-native", "--input", str(native)],
                "unbound_supplement_roles": [], "member": None, "member_set": None}))
            return {}
        observed.append(("fetch", list(argv)))
        data.mkdir()
        (data / fetch_routes.PREP_ARGUMENTS_NAME).write_text(json.dumps({
            "schema": fetch_routes.PREP_ARGUMENTS_SCHEMA,
            "source": "icon-eu", "prep_source": "icon-eu", "argv": handoff,
            "unbound_supplement_roles": ["surface"] if with_supplement else [],
            "member": None, "member_set": None}))
        return {}

    def prep(argv):
        observed.append(("prepare", list(argv)))
        root = Path(argv[argv.index("--output-root") + 1])
        root.mkdir(parents=True)
        (root / "proof.json").write_text("{}")

    def bundle(root):
        return {"document": Path(root) / "proof.json", "schema": "probe",
                "source": "icon-eu", "layout": "single", "domains": 1,
                "payload": {}}

    def command(receipt, **options):
        observed.append(("binding", receipt, options))
        return [sys.executable, "-m", "runner", "--source", receipt["source"]]

    def forecast(argv, *, layout, observer):
        observed.append(("forecast", list(argv), layout))
        print("internal digest binding details")
        observer.warn("test_warning", "A source field uses its declared fallback.")

    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(capabilities, "require", lambda *a, **k: None)
    # The stub config is an icon-eu (European) domain, which hrrr-native does not cover, so the before-download check
    # of a separate start (woof.initial_blend.check_initial_source_domain, its own tests in test_initial_blend.py)
    # refuses it by name.  This test is about the chain's wiring around the separate analysis fetch: the check is
    # answered as for a covered domain.
    import woof.initial_blend as initial_blend
    monkeypatch.setattr(initial_blend, "check_initial_source_domain", lambda *a, **k: None)
    monkeypatch.setattr(runplan, "_run_fetch", fetch)
    monkeypatch.setattr(runplan, "_run_prep", prep)
    monkeypatch.setattr(runplan, "_staged_forecast", forecast)
    monkeypatch.setattr(stage_cli, "resolve_bundle", bundle)
    monkeypatch.setattr(stage_cli, "sim_command", command)
    monkeypatch.setattr(go_cli, "_render_stage",
                        lambda plan, **kw: observed.append(("render", plan)))
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off",
                 "--data-dir", str(data), "--geog-root", str(geog),
                 "--products", "none", *extra, *initial_flag]) == 0
    terminal = capsys.readouterr()
    assert "go: complete" in terminal.out
    assert "internal digest" not in terminal.out
    assert "declared fallback" in terminal.err
    assert "internal digest" in (out / "launch.log").read_text()
    if with_initial == "recipe":
        # The separate analysis is fetched beside the forcing, so either fetch can be seen first; preparation waits for both.
        names = [item[0] for item in observed]
        assert names.count("initial-fetch") == 1 and names.index("initial-fetch") < names.index("prepare")
        observed.pop(names.index("initial-fetch"))
        initial = out / "chain" / "initial-inputs.json"
        assert json.loads(initial.read_text())["source"] == "hrrr-native"
    assert [item[0] for item in observed] == ["fetch", "prepare", "binding",
                                            "forecast", "render"]
    fetch_argv = observed[0][1]
    assert fetch_argv[fetch_argv.index("--source") + 1] == "icon-eu"
    assert Path(fetch_argv[fetch_argv.index("--out") + 1]) == data
    prep_argv = observed[1][1]
    if with_initial:
        assert prep_argv[prep_argv.index("--initial-inputs") + 1] == str(initial)
    else:
        assert "--initial-inputs" not in prep_argv
    assert prep_argv[:len(handoff)] == handoff
    assert prep_argv[len(handoff):len(handoff) + len(extra)] == extra
    assert Path(prep_argv[prep_argv.index("--geog-root") + 1]) == geog
    receipt, binding = observed[2][1:]
    assert receipt["source"] == "icon-eu"
    assert Path(binding["experiment_config"]) == config
    assert binding["wps_namelist"].is_file()
    events = runplan.read_events(out / runplan.EVENTS_FILENAME)
    assert events[-1]["event"] == "completed"
    assert observed[-1][1]["render_products"] == "none"


def test_failed_native_stage_reports_action_and_keeps_details(
        tmp_path, monkeypatch, capsys):
    from woof.explain import layered

    allow_launch_resources(monkeypatch)
    config = emit(tmp_path)
    out = tmp_path / "failed"
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(capabilities, "require", lambda *a, **k: None)

    def fetch(*a, **k):
        print("internal failure diagnostics")
        raise runplan.PlanError(layered("The source is unavailable. Try a previous cycle.",
                                        "Long decoder explanation."))

    monkeypatch.setattr(runplan, "_run_fetch", fetch)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off"]) == 1
    output = capsys.readouterr()
    assert "Try a previous cycle" in output.err
    assert "Details:" in output.err
    assert "Long decoder explanation" not in output.err
    assert "internal failure diagnostics" in (out / "launch.log").read_text()
    assert runplan.read_events(out / runplan.EVENTS_FILENAME)[-1]["event"] == "failed"


def allow_launch_resources(monkeypatch):
    from types import SimpleNamespace
    from woof import doctor
    monkeypatch.setattr(doctor, "_cuda_headers_check", lambda **kwargs: SimpleNamespace(status="verified", brief=None, detail=""))
    monkeypatch.setattr(go_cli, "memory_gate", lambda *a, **k: {
        "verdict": "fits", "refuse": False, "warn": False})
    monkeypatch.setattr(go_cli, "geography_refusal", lambda *a, **_: None)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    monkeypatch.setattr(capabilities, "require_for_command", lambda *a, **k: None)
    monkeypatch.setattr(capabilities, "require", lambda *a, **k: None)


@pytest.mark.parametrize("missing", ["memory", "geography", "renderer"])
def test_native_launch_checks_resources_before_fetch(tmp_path, monkeypatch, capsys, missing):
    config = emit(tmp_path)
    allow_launch_resources(monkeypatch)
    if missing == "memory":
        monkeypatch.setattr(go_cli, "memory_gate", lambda *a, **k: {
            "verdict": "forecast needs 40 GiB", "refuse": True, "warn": False})
    elif missing == "geography":
        # A run whose tree lacks tiles fetches them itself
        # (go_cli.geography_or_refuse) and is refused when that fails.  The
        # fetch is made to fail here, so what this machine's tree or network
        # holds decides nothing.
        from woof import geog_area
        from woof.geog_assets import GeogFetchError

        def unreachable(*a, **k):
            raise GeogFetchError("the tile server did not answer")

        monkeypatch.setattr(go_cli, "geography_refusal", lambda *a, **_: "Missing geography. Next: woof fetch-geog")
        monkeypatch.setattr(geog_area, "stage_for_run", unreachable)
    else:
        monkeypatch.setattr(go_cli, "render_extra_missing", lambda: "ABI mismatch")
    monkeypatch.setattr(runplan, "execute_plan", lambda *a, **k: pytest.fail("must refuse before executing"))
    out = tmp_path / "not-created"
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off"]) == 2
    assert not out.exists()
    message = capsys.readouterr().err
    assert {"memory": "40 GiB", "geography": "fetch-geog", "renderer": "woof setup"}[missing] in message


def test_native_no_memory_gate_and_no_products_are_honored(tmp_path, monkeypatch):
    config = emit(tmp_path)
    allow_launch_resources(monkeypatch)
    monkeypatch.setattr(go_cli, "memory_gate", lambda *a, **k: pytest.fail("memory check was disabled"))
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: pytest.fail("no products were requested"))
    monkeypatch.setattr(runplan, "execute_plan", lambda *a, **k: 0)
    assert main(["go", str(config), "--outdir", str(tmp_path / "run"),
                 "--products", "none", "--no-memory-gate"]) == 0


@pytest.mark.parametrize("explain", [False, True])
def test_real_adapter_output_is_logged_and_failure_remedy_is_visible(
        tmp_path, monkeypatch, capsys, explain):
    from woof import source_cli
    config = emit(tmp_path)
    allow_launch_resources(monkeypatch)
    out = tmp_path / "real-child"
    def fetch(*a, **k):
        script = (
            "import sys; print('INTERNAL PREP RECEIPT'); "
            "print('warning: source field fallback', file=sys.stderr); "
            "print('Input manifest names a different directory.', file=sys.stderr); "
            "print('Next: use a new manifest path.', file=sys.stderr); sys.exit(78)"
        )
        code = source_cli._run_native_adapter([sys.executable, "-c", script])
        raise runplan.StageExitError("prepare", code)
    monkeypatch.setattr(runplan, "_run_fetch", fetch)
    capsys.readouterr()
    args = ["go", str(config), "--outdir", str(out), "--run-stamp", "off"]
    assert main(args + (["--explain"] if explain else [])) == 1
    terminal = capsys.readouterr()
    assert "Next: use a new manifest path" in terminal.err
    assert "prepare failed (exit 78)" in terminal.err
    assert "source field fallback" in terminal.err
    assert ("INTERNAL PREP RECEIPT" in terminal.out) == explain
    assert "INTERNAL PREP RECEIPT" in (out / "launch.log").read_text()
    assert "Input manifest" in (out / "launch.log").read_text()
    assert source_cli._ADAPTER_OUTPUT.get() is None
    events = runplan.read_events(out / runplan.EVENTS_FILENAME)
    assert events[-1]["exit_code"] == 78


def test_a_chain_whose_pictures_were_not_drawn_completes_and_names_them(tmp_path, monkeypatch):
    class Observer:
        products_missing = []

        def enter_stage(self, *a, **k):
            pass
    observer = Observer()
    monkeypatch.setattr(go_cli, "_render_stage", lambda *a, **k: False)
    monkeypatch.setattr(go_cli, "render_extra_missing", lambda: None)
    monkeypatch.setattr(runplan, "_chain_render_plan", lambda *a, **k: {
        "render_products": "t2", "run": tmp_path, "png": tmp_path / "png", "render": tmp_path / "png",
        "wrfout_dir": tmp_path})
    monkeypatch.setattr(runplan, "_chain_summary", lambda *a, **k: {"status": "PASS"})
    assert runplan._chain_render(None, forecast_dir=tmp_path, run_dir=tmp_path,
                                 observer=observer) == {"status": "PASS"}
    row, = observer.products_missing
    assert row["products"] == "maps (t2)" and row["draw"].startswith("woof render ")


@pytest.mark.parametrize("source", ["gfs", "icon-eu"])
def test_kernel_failure_stops_every_launch_before_fetch(tmp_path, monkeypatch, capsys, source):
    from types import SimpleNamespace
    from woof import doctor
    config = emit(tmp_path, source=source)
    allow_launch_resources(monkeypatch)
    monkeypatch.setattr(go_cli, "resolve_bridge", lambda: tmp_path / "bridge")
    monkeypatch.setattr(doctor, "_cuda_headers_check", lambda **kwargs: SimpleNamespace(
        status="missing", brief="CUDA headers are missing", detail="NVRTC could not find cuda_fp16.h",
        action="install the matching CUDA runtime headers", remedy="header installation detail"))
    monkeypatch.setattr(runplan, "execute_plan", lambda *a, **k: pytest.fail("must not execute"))
    monkeypatch.setattr(go_cli, "_run_stage", lambda *a, **k: pytest.fail("must not fetch"))
    out = tmp_path / "no-output"
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off"]) == 2
    assert "install the matching CUDA runtime headers" in capsys.readouterr().err
    assert not out.exists()


def test_unpriced_source_still_checks_forecast_memory(tmp_path, monkeypatch):
    from woof.core import preflight
    config = emit(tmp_path)
    monkeypatch.setattr(preflight, "device_memory_probe_subprocess", lambda: {
        "free_bytes": 128 * 1024 ** 2, "total_bytes": 128 * 1024 ** 2, "profile": None})
    gate = go_cli.memory_gate({"config": config, "source": "icon-eu"})
    assert gate["refuse"]
    assert gate["phases"].forecast_envelope_bytes > gate["free_bytes"]
    assert not gate["phases"].ingest_priced
    assert "NOT PRICED" in gate["verdict"]


_ADVISORY = ("warning: clos_choice=1 runs Grell-Freitas on closure member 1 "
             "alone; implemented, not yet verified against WRF.")


def _advising_stage(label):
    """A real stage process that says the configuration's warning."""
    script = f"import sys; print({_ADVISORY!r}, file=sys.stderr)"
    go_cli.run_stage(label, [sys.executable, "-c", script], explain=False,
                     heartbeat_seconds=60.0)


def test_each_stage_says_the_configuration_warning_and_the_terminal_shows_it_once(
        capsys):
    """Every stage is its own process and loads the configuration again.

    So a configuration warning printed once per stage showed five or more
    identical copies on one `woof go`.  Inside a launch the terminal
    shows it once; a warning the launch printed itself counts as shown.
    Outside a launch nothing is held back.
    """
    from woof.explain import warn

    with go_cli._each_advisory_once():
        _advising_stage("fetch")
        _advising_stage("prepare")
    assert capsys.readouterr().out.count(_ADVISORY) == 1

    with go_cli._each_advisory_once():
        warn(_ADVISORY.removeprefix("warning: "))
        _advising_stage("prepare")
    printed = capsys.readouterr()
    assert (printed.out + printed.err).count(_ADVISORY) == 1

    _advising_stage("fetch")
    _advising_stage("prepare")
    assert capsys.readouterr().out.count(_ADVISORY) == 2


def test_a_launch_relays_a_warning_every_stage_repeats_once(
        tmp_path, monkeypatch, capsys):
    """The whole door: two stages say one warning, the terminal shows it
    once, and the launch log keeps both copies."""
    from woof import stage_cli

    allow_launch_resources(monkeypatch)
    config = emit(tmp_path)
    data = tmp_path / "data"
    geog = tmp_path / "GEOG"
    geog.mkdir()
    out = tmp_path / "forecast"
    handoff = ["--source", "icon-eu", "--input-list", str(data / "inputs.txt")]

    def fetch(argv, run_dir, **kwargs):
        _advising_stage("fetch")
        data.mkdir()
        (data / fetch_routes.PREP_ARGUMENTS_NAME).write_text(json.dumps({
            "schema": fetch_routes.PREP_ARGUMENTS_SCHEMA,
            "source": "icon-eu", "prep_source": "icon-eu", "argv": handoff,
            "unbound_supplement_roles": [], "member": None,
            "member_set": None}))
        return {}

    def prep(argv):
        _advising_stage("prepare")
        root = Path(argv[argv.index("--output-root") + 1])
        root.mkdir(parents=True)
        (root / "proof.json").write_text("{}")

    monkeypatch.setattr(runplan, "_run_fetch", fetch)
    monkeypatch.setattr(runplan, "_run_prep", prep)
    monkeypatch.setattr(runplan, "_staged_forecast",
                        lambda argv, *, layout, observer: None)
    monkeypatch.setattr(stage_cli, "resolve_bundle", lambda root: {
        "document": Path(root) / "proof.json", "schema": "probe",
        "source": "icon-eu", "layout": "single", "domains": 1,
        "payload": {}})
    monkeypatch.setattr(stage_cli, "sim_command", lambda receipt, **o: [
        sys.executable, "-m", "runner"])
    monkeypatch.setattr(go_cli, "_render_stage", lambda plan, **kw: None)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off",
                 "--data-dir", str(data), "--geog-root", str(geog),
                 "--products", "none"]) == 0
    terminal = capsys.readouterr()
    assert (terminal.out + terminal.err).count(_ADVISORY) == 1
    assert (out / "launch.log").read_text().count(_ADVISORY) >= 2


_UNDRAWN = {"undrawn_family_count": 2, "undrawn_families": [
    {"name": "snow_nbm_window", "count": 2, "reasons": [
        "the frames span 1 h and this window needs 6 h"]},
    {"name": "cross_section", "count": 2, "reasons": [
        "no section line is set"]}]}
_UNDRAWN_REASONS = ("snow_nbm_window: the frames span 1 h and this window needs 6 h",
                    "cross_section: no section line is set")


def _reasons_follow_the_note(text):
    """The note, then one line per product with its reason, as printed."""
    lines = text.splitlines()
    (at,) = [i for i, line in enumerate(lines)
             if line.strip().startswith("note: 2 requested product(s) drew no picture")]
    assert lines[at].endswith("Why:")
    for line, reason in zip(lines[at + 1:at + 3], _UNDRAWN_REASONS, strict=True):
        assert line.strip().startswith(reason), lines[at:at + 4]
        assert len(line) - len(line.lstrip()) > len(lines[at]) - len(lines[at].lstrip())


def test_the_terminal_shows_why_a_product_drew_no_picture(
        tmp_path, monkeypatch, capsys):
    """The whole door: the closing note's reasons reach the terminal.

    The launch shows only the advisory lines of what its stages print, and
    the note's reasons are the lines under it: the terminal ended at "Why:".
    """
    allow_launch_resources(monkeypatch)
    config = emit(tmp_path)
    out = tmp_path / "forecast"

    def execute(plan, events):
        go_cli._print_undrawn_note(_UNDRAWN, explain=False)
        print("render: done\n  an indented line that belongs to no note")
        return 0

    monkeypatch.setattr(runplan, "execute_plan", execute)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off"]) == 0
    terminal = capsys.readouterr()
    _reasons_follow_the_note(terminal.err)
    assert "belongs to no note" not in terminal.out + terminal.err
    assert "belongs to no note" in (out / "launch.log").read_text()


def test_a_passing_stage_keeps_the_lines_under_its_note(capsys):
    """The stage relay shows the same reasons, once per launch."""
    script = ("from woof import go_cli\n"
              f"go_cli._print_undrawn_note({_UNDRAWN!r}, explain=False)\n"
              "print('render: /png/t2.png')\n"
              "print('  its size')\n")
    with go_cli._each_advisory_once():
        for label in ("render", "render again"):
            go_cli.run_stage(label, [sys.executable, "-c", script], explain=False,
                             heartbeat_seconds=60.0)
    printed = capsys.readouterr().out
    _reasons_follow_the_note(printed)
    assert all(printed.count(reason) == 1 for reason in _UNDRAWN_REASONS)
    assert "t2.png" not in printed and "its size" not in printed


def test_go_log_failure_keeps_the_adapter_single_execution(tmp_path, monkeypatch, capsys):
    import errno
    from woof import source_cli
    from woof.command_output import DiagnosticLog
    config = emit(tmp_path)
    allow_launch_resources(monkeypatch)
    out = tmp_path / "log-failure"
    counter = tmp_path / "attempts"
    actual_write = DiagnosticLog.write
    def disk_full(self, text):
        if self.failure is None:
            self._failed(OSError(errno.ENOSPC, "diagnostic log is full"))
        return actual_write(self, text)
    monkeypatch.setattr(DiagnosticLog, "write", disk_full)
    def fetch(*a, **k):
        script = "import pathlib,sys; pathlib.Path(sys.argv[1]).open('a').write('ran\\n'); print('receipt')"
        code = source_cli._run_native_adapter([sys.executable, "-c", script, str(counter)])
        raise runplan.StageExitError("prepare", code)
    monkeypatch.setattr(runplan, "_run_fetch", fetch)
    capsys.readouterr()
    assert main(["go", str(config), "--outdir", str(out), "--run-stamp", "off"]) == 74
    output = capsys.readouterr()
    assert counter.read_text().splitlines() == ["ran"]
    assert "diagnostic log is full" in output.err
    assert "Traceback" not in output.err
    assert "go: complete" not in output.out
    assert source_cli._ADAPTER_OUTPUT.get() is None
