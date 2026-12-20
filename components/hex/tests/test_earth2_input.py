"""A generated start reads one sealed forecast (``--earth2-input``), and a region's hours read one forecast.

THE BREAKAGES THESE GUARD (WN2 on hex, 18 Dec 2026): every start from a generated row (earth2-*) ran an inference of
its own: a region one per boundary hour (``hours = spin-up + lead``, several at once on one card), an ensemble one per
member, and a forecast already made on a card (``woof fetch --source earth2-weathernext2``) could not start hex at
all. A region from a generated row with no ``--member`` passed ``--member None`` to every boundary hour.
"""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from woof.hex import init_sources as src
from woof.hex import regional_door as door
from woof.hex.cli import build_parser


def _row(name="earth2-fcn3"):
    return src.resolve_source(src.load_table(), name)


def _engine(monkeypatch, reuse, run_model=None):
    calls = {"reuse": [], "run": []}

    def reuse_completed(**kwargs):
        calls["reuse"].append(kwargs)
        return reuse(**kwargs)

    def run(**kwargs):
        calls["run"].append(kwargs)
        return (run_model or (lambda **_: pytest.fail("a sealed forecast ran an inference")))(**kwargs)

    module = SimpleNamespace(RECEIPT="earth2-run.json", TABLE=Path(__file__), reuse_completed=reuse_completed,
                             run_model=run, resolve_model=lambda name: (name, {"model": name}))
    monkeypatch.setitem(sys.modules, "woof.earth2_run", module)
    monkeypatch.setitem(sys.modules, "woof.earth2_licensing", SimpleNamespace(licence_scope=lambda _: nullcontext()))
    return calls


def _sealed(root: Path, **over):
    root.mkdir(parents=True, exist_ok=True)
    saved = {"schema": "gpuwm-earth2-fetch-v2", "source": "earth2-fcn3", "model": "fcn3", "model_row": {"model": "fcn3"},
             "cycle": "2024-10-08T00:00:00", "initial_condition_source": "era5", "members": [0, 1, 2],
             "forecast_start_hour": 0, "hours": 48, "area": None, "donor": {"sha256": "ab"}, **over}
    (root / "earth2-run.json").write_text(json.dumps(saved))
    return saved


def test_a_sealed_forecast_starts_member_k_with_no_inference(monkeypatch, tmp_path):
    root = tmp_path / "fetch"
    _sealed(root)

    def reuse(**kwargs):
        lead = kwargs["hours"]
        files = [{"path": f"/f/m{m}-f{h}.nc", "member": m, "lead_hours": h, "seed": 333 + m, "sha256": f"s{m}{h}"}
                 for m in kwargs["members"] for h in range(0, lead + 1, 6)]
        return {"forecast": [f["path"] for f in files], "runner": {"files": files, "seed": 333}}

    calls = _engine(monkeypatch, reuse)
    got = src.generate(_row(), src.Cycle.parse("2024-10-08T06"), 12, 2, tmp_path / "generation", earth2_input=root)
    asked = calls["reuse"][-1]
    assert asked["root"] == root.resolve() and asked["members"] == [2] and asked["hours"] == 18
    assert asked["cycle"] == datetime(2024, 10, 8, 0, tzinfo=timezone.utc) and asked["forecast_start_hour"] == 0
    assert asked["crop"] is None and asked["ic_source"] == "era5"
    assert not calls["run"]
    binding = got["hex_binding"]
    assert binding["reused_verified_forecast"] and binding["earth2_input"] == str(root.resolve())
    member = src.generated_member(got)
    assert member["member"] == 2 and member["seed"] == 335 and member["forecast_lead_hours"] == 18
    assert member["frame"] == "/f/m2-f18.nc" and member["earth2_input"] == str(root.resolve())


def test_a_sealed_forecast_that_does_not_hold_the_start_is_refused_with_what_it_holds(monkeypatch, tmp_path):
    root = tmp_path / "fetch"
    _sealed(root, members=[0], hours=12)
    _engine(monkeypatch, lambda **_: None)
    with pytest.raises(src.InitSourceRefusal, match=r"members \[0\].*member 3.*not this member; too short"):
        src.generate(_row(), src.Cycle.parse("2024-10-08T06"), 12, 3, tmp_path / "generation", earth2_input=root)
    with pytest.raises(src.InitSourceRefusal, match="no earth2-run.json there"):
        src.generate(_row(), src.Cycle.parse("2024-10-08T06"), 0, 0, tmp_path / "g2", earth2_input=tmp_path / "none")


def test_without_a_root_the_start_still_runs_its_own_inference(monkeypatch, tmp_path):
    calls = _engine(monkeypatch, lambda **_: pytest.fail("no root was named"),
                    run_model=lambda **_: {"forecast": ["real.nc"], "runner": {"files": []}})
    got = src.generate(_row(), src.Cycle.parse("2024-10-08T06"), 0, None, tmp_path / "generation")
    assert calls["run"][-1]["hours"] == 6 and not calls["reuse"]
    assert got["hex_binding"]["earth2_input"] is None and not got["hex_binding"]["reused_verified_forecast"]


def test_init_source_takes_the_root_and_writes_the_member_into_its_receipt(monkeypatch, tmp_path):
    args = build_parser().parse_args(["init-source", "--source", "earth2-fcn3", "--cycle", "2024-10-08T06",
                                      "--member", "1", "--earth2-input", str(tmp_path / "fetch"),
                                      "--out-dir", str(tmp_path / "init"), "--stop-after", "acquire"])
    monkeypatch.setattr(src, "generation_preflight", lambda *a: None)
    seen = {}

    def generate(row, cycle, lead, member, out, accepted, jobs, earth2_input=None):
        seen.update(member=member, root=earth2_input)
        files = [{"path": "/f/m1-f6.nc", "member": 1, "lead_hours": 6, "seed": 334, "sha256": "x"}]
        return {"runner": {"files": files, "seed": 334}, "hex_binding": {"forecast_lead_hours": 6,
                                                                         "earth2_input": str(earth2_input)}}

    monkeypatch.setattr(src, "generate", generate)
    assert src.run_init_source_command(args) == 0
    assert seen == {"member": 1, "root": tmp_path / "fetch"}
    receipt = json.loads((tmp_path / "init" / "init-source-receipt.json").read_text())
    assert receipt["source_member"]["member"] == 1 and receipt["source_member"]["seed"] == 334


def test_a_published_row_refuses_a_earth2_input(tmp_path):
    args = build_parser().parse_args(["init-source", "--source", "gfs", "--cycle", "2026-11-11T12",
                                      "--earth2-input", str(tmp_path), "--out-dir", str(tmp_path / "i"),
                                      "--stop-after", "acquire"])
    with pytest.raises(src.InitSourceRefusal, match="names a generated forecast"):
        src.run_init_source_command(args)


def _regional(tmp_path, source, *extra):
    return door.plan(build_parser().parse_args([
        "regional", "--point", "40.0,-100.0", "--cycle", "2024-10-08T06", "--source", source, "--hours", "12",
        "--fine-dx-m", "30000", "--radius-km", "600", "--background-km", "120",
        "--work-dir", str(tmp_path / "run"), *extra]))


def _stage(value, monkeypatch):
    seen: list[list[str]] = []

    class Done:
        returncode = 0

    def run(argv, **_kw):
        seen.append(list(argv))
        out = Path(argv[argv.index("--out-dir") + 1])
        if "--stop-after" in argv and argv[argv.index("--stop-after") + 1] == "decode":
            (out / f"MET:{len(seen)}").write_bytes(b"")
        return Done()

    monkeypatch.setattr(door.subprocess, "run", run)
    door._stage_intermediate_from_table(type("A", (), {"workers": 2})(), value, type("S", (), {"note": print}))
    return seen


def test_a_generated_region_makes_one_forecast_that_every_boundary_hour_reads(tmp_path, monkeypatch):
    value = _regional(tmp_path, "earth2-fcn3")
    seen = _stage(value, monkeypatch)
    first, hours = seen[0], seen[1:]
    assert first[first.index("--stop-after") + 1] == "acquire"
    assert first[first.index("--lead-hours") + 1] == "12" and "--member" not in first
    shared = str(Path(value["paths"]["met"]) / "forecast" / "generation")
    assert len(hours) == 3 and all(argv[argv.index("--earth2-input") + 1] == shared for argv in hours)
    assert sorted(int(argv[argv.index("--lead-hours") + 1]) for argv in hours) == [0, 6, 12]
    assert not any("--member" in argv for argv in hours)


def test_a_generated_region_with_a_root_makes_no_forecast_and_names_the_member(tmp_path, monkeypatch):
    value = _regional(tmp_path, "earth2-fcn3", "--member", "4", "--earth2-input", str(tmp_path / "fetch"))
    assert value["earth2_input"] == str((tmp_path / "fetch").absolute())
    seen = _stage(value, monkeypatch)
    assert len(seen) == 3 and all(argv[argv.index("--stop-after") + 1] == "decode" for argv in seen)
    assert all(argv[argv.index("--earth2-input") + 1] == str((tmp_path / "fetch").absolute()) for argv in seen)
    assert all(argv[argv.index("--member") + 1] == "4" for argv in seen)


def test_a_published_region_is_unchanged(tmp_path, monkeypatch):
    value = _regional(tmp_path, "gfs")
    assert "earth2_input" not in value
    seen = _stage(value, monkeypatch)
    assert seen and not any("--earth2-input" in argv for argv in seen)
    assert all(argv[argv.index("--stop-after") + 1] == "decode" for argv in seen)


def test_the_global_and_zoom_doors_pass_the_root_to_every_start(tmp_path):
    from woof.hex import global_door
    root = tmp_path / "fetch"
    plan = global_door.plan(build_parser().parse_args(
        ["global", "--row", "global-120km", "--source", "earth2-fcn3", "--cycle", "2024-10-08T06",
         "--work-dir", str(tmp_path / "g"), "--earth2-input", str(root)]))
    init = plan["commands"]["init"]
    assert init[init.index("--earth2-input") + 1] == str(root.absolute())
    parsed = build_parser().parse_args(["mesh-plan", "--global-mesh", "--point", "40,-100", "--fine-dx-m", "3000",
                                        "--background-km", "96", "--radius-km", "300", "--source",
                                        "earth2-fcn3", "--cycle", "2024-10-08T06", "--earth2-input", str(root)])
    assert parsed.earth2_input == root


def _generated_init(monkeypatch, tmp_path, donor):
    """init-source on a generated row (the decode and the init stubbed), with or without a declared upper-air donor."""
    real = src.resolve_source

    def resolve(table, name, *a, **k):
        row = real(table, name, *a, **k)
        return {**row, "upper_air_donor": donor} if donor else row

    monkeypatch.setattr(src, "resolve_source", resolve)
    monkeypatch.setattr(src, "generation_preflight", lambda *a: None)
    monkeypatch.setattr(src, "generate", lambda *a, **k: {
        "runner": {"files": []}, "hex_binding": {"inference_cycle": "2024-10-08T00:00:00+00:00",
                                                 "forecast_lead_hours": 6}})
    met = tmp_path / "met"
    met.write_bytes(b"wps")
    monkeypatch.setattr(src, "decode_generated", lambda *a: {"met": str(met),
                                                             "export": {"nfglevels": 14, "nfgsoillevels": 4}})
    calls, seen = [], []
    monkeypatch.setattr(src, "upper_air", lambda row, path, cycle, issued, out: calls.append((cycle, issued)) or
                        {"appended_levels": 10})
    monkeypatch.setattr(src, "run_init", lambda argv: seen.extend(argv) or 0)
    for name in "gs":
        (tmp_path / name).write_bytes(b"mesh")
    args = build_parser().parse_args(["init-source", "--source", "earth2-fcn3", "--cycle", "2024-10-08T06",
                                      "--out-dir", str(tmp_path / "init"), "--grid", str(tmp_path / "g"), "--static", str(tmp_path / "s"),
                                      "--vertical-spec", "tc55-v1.json"])
    assert src.run_init_source_command(args) == 0
    return calls, seen, json.loads((tmp_path / "init" / "init-source-receipt.json").read_text())


def test_a_generated_row_with_an_upper_air_donor_appends_it_at_the_models_issue_time(monkeypatch, tmp_path):
    """THE BREAKAGE: a generated ladder that stops at 50 hPa (WeatherNext 2) could not start hrrrv5 (case 7)."""
    calls, seen, receipt = _generated_init(monkeypatch, tmp_path, {"source_id": "gfs"})
    utc = timezone.utc
    assert [(c.when, i.when) for c, i in calls] == [(datetime(2024, 10, 8, 6, tzinfo=utc),
                                                    datetime(2024, 10, 8, 0, tzinfo=utc))]
    assert seen[seen.index("--nfglevels") + 1] == "24" and receipt["decode"]["upper_air"]["appended_levels"] == 10


def test_a_generated_row_without_a_donor_is_unchanged(monkeypatch, tmp_path):
    calls, seen, receipt = _generated_init(monkeypatch, tmp_path, None)
    assert calls == [] and seen[seen.index("--nfglevels") + 1] == "14" and "upper_air" not in receipt["decode"]


def test_country_endpoints_of_a_generated_row_read_one_forecast(tmp_path):
    from woof.hex.lbc_producer import source_endpoint_commands

    made = source_endpoint_commands(source="earth2-fcn3", cycle="2024-10-08T06", hours=12, out_dir=tmp_path)
    shared = str(tmp_path / "forecast" / "generation")
    assert [c["argv"][c["argv"].index("--lead-hours") + 1] for c in made] == ["0", "6", "12"]
    assert all(c["argv"][c["argv"].index("--earth2-input") + 1] == shared for c in made)
    forecast = {tuple(c["forecast"]["argv"]) for c in made}
    assert len(forecast) == 1
    argv = list(forecast.pop())
    assert argv[argv.index("--lead-hours") + 1] == "12" and argv[argv.index("--stop-after") + 1] == "acquire"
    sealed = source_endpoint_commands(source="earth2-fcn3", cycle="2024-10-08T06", hours=12, out_dir=tmp_path,
                                      member=3, earth2_input=tmp_path / "fetch")
    assert all("forecast" not in c and c["argv"][c["argv"].index("--earth2-input") + 1] == str(tmp_path / "fetch")
               and c["argv"][c["argv"].index("--member") + 1] == "3" for c in sealed)
    published = source_endpoint_commands(source="gfs", cycle="2026-11-11T12", hours=2, out_dir=tmp_path)
    assert all("forecast" not in c and "--earth2-input" not in c["argv"] for c in published)


def test_the_country_forecast_runs_once_before_any_endpoint(tmp_path):
    import hashlib
    from woof.hex.lbc_producer import produce_source_endpoints, source_endpoint_commands

    made = source_endpoint_commands(source="earth2-fcn3", cycle="2024-10-08T06", hours=12, out_dir=tmp_path / "src")
    clocks = {c["argv"][c["argv"].index("--out-dir") + 1]: c["valid_time"] for c in made}
    order = []

    def runner(argv):
        out = Path(argv[argv.index("--out-dir") + 1])
        if argv[argv.index("--stop-after") + 1] == "acquire":
            order.append("forecast")
            return 0
        order.append("endpoint")
        out.mkdir(parents=True, exist_ok=True)
        met = out / "MET"
        met.write_bytes(out.name.encode())
        (out / "init-source-receipt.json").write_text(json.dumps({
            "valid_time": clocks[str(out)], "decode": {"met": str(met),
                                                       "met_sha256": hashlib.sha256(met.read_bytes()).hexdigest()}}))
        return 0

    produce_source_endpoints(made, tmp_path / "met", workers=3, runner=runner)
    assert order == ["forecast", "endpoint", "endpoint", "endpoint"]


def test_the_weathernext2_rows_start_from_ifs_with_gfs_above_50_hpa():
    """WN2 member k of any checkpoint is an ordinary start: IFS open-data analysis (no ERA5 donor), no opt-in, the
    column above its 50 hPa top from GFS (the hrrrv5 producer will not extrapolate above the first guess)."""
    table = src.load_table()
    for name in ("earth2-weathernext2", "earth2-weathernext2-model2", "earth2-weathernext2-model3",
                 "earth2-weathernext2-model4", "earth2-weathernext2-mini"):
        row = src.resolve_source(table, name)
        assert row["generation"]["ic_source"] == "ifs" and "global_donor" not in row["generation"], name
        assert row["upper_air_donor"]["source_id"] == "gfs" and min(row["upper_air_donor"]["levels_pa"]) == 100
        assert row["members"]["perturbed"]["last"] == 999 and row["status"] == "runnable"
        top = min(b["pressure_pa"] for b in row["generation"]["bindings"] if b.get("field") == "TT" and "pressure_pa" in b)
        assert top == 5000 and max(row["upper_air_donor"]["levels_pa"]) < top, name


def _decode_argv(monkeypatch, tmp_path, generated):
    seen = {}

    def run(argv, **_):
        seen["argv"] = argv
        met = Path(argv[argv.index("--out") + 1])
        met.write_bytes(b"met")
        met.with_name(met.name + ".receipt.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(src.subprocess, "run", run)
    src.decode_generated(_row("earth2-weathernext2"), generated, src.Cycle(datetime(2026, 12, 8, 6, tzinfo=timezone.utc)),
                         tmp_path, 4)
    argv = seen["argv"]
    return {argv[i + 1].split("=", 1)[0]: argv[i + 1].split("=", 1)[1] for i, t in enumerate(argv) if t == "--supplement"}


def test_a_generated_start_binds_every_donor_role_its_profile_names(monkeypatch, tmp_path):
    """The IFS donor's sea ice is the GFS ICEC record its fetch took beside the analysis (role seaice_data), which the
    receipt does not list: hex asks the engine's one rule (woof.earth2_run.donor_supplements), as WOOF-ArWen's prep does."""
    analysis = tmp_path / "analysis" / "ifs.grib2"
    asked = []

    def donor_supplements(analysis_path, profile, base=None):
        asked.append((analysis_path, profile, dict(base)))
        return {**base, "seaice_data": str(tmp_path / "analysis" / "donor-gfs" / "icec.grib2")}

    monkeypatch.setitem(sys.modules, "woof.earth2_run", SimpleNamespace(donor_supplements=donor_supplements))
    generated = {"profile": "earth2-pl13-q-ifs-netcdf-v1", "forecast": [str(tmp_path / "f006.nc")],
                 "donor": {"analysis": str(analysis), "supplements": {"physical_analysis_surface_data": str(analysis)}}}
    roles = _decode_argv(monkeypatch, tmp_path, generated)
    assert roles == {"physical_analysis_surface_data": str(analysis),
                     "seaice_data": str(tmp_path / "analysis" / "donor-gfs" / "icec.grib2")}
    assert asked == [(str(analysis), "earth2-pl13-q-ifs-netcdf-v1", {"physical_analysis_surface_data": str(analysis)})]


def test_an_engine_without_the_rule_binds_what_the_receipt_lists(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "woof.earth2_run", SimpleNamespace())
    analysis = tmp_path / "ifs.grib2"
    generated = {"profile": "earth2-pl13-q-ifs-netcdf-v1", "forecast": [str(tmp_path / "f006.nc")],
                 "donor": {"analysis": str(analysis), "supplements": {"physical_analysis_surface_data": str(analysis)}}}
    assert _decode_argv(monkeypatch, tmp_path, generated) == {"physical_analysis_surface_data": str(analysis)}


def test_a_donor_that_lacks_a_bound_role_is_refused_by_name(monkeypatch, tmp_path):
    def donor_supplements(analysis_path, profile, base=None):
        raise ValueError(f"{profile} binds seaice_data; the donor fetch at x supplies none")

    monkeypatch.setitem(sys.modules, "woof.earth2_run", SimpleNamespace(donor_supplements=donor_supplements))
    generated = {"profile": "earth2-pl13-q-ifs-netcdf-v1", "forecast": [], "donor": {"analysis": "a", "supplements": {}}}
    with pytest.raises(src.InitSourceRefusal, match="supplies none"):
        _decode_argv(monkeypatch, tmp_path, generated)


def test_every_weathernext_row_names_its_map_credit():
    """CC BY 4.0 weights and ECMWF open data each ask for a credit on every map (the site's own map line)."""
    rows = {row["id"]: row for row in src.load_table()["sources"]}
    for name in ("earth2-weathernext2", "earth2-weathernext2-model2", "earth2-weathernext2-model3",
                 "earth2-weathernext2-model4", "earth2-weathernext2-mini"):
        assert rows[name]["map_credit"] == "\u00a9 Google LLC, \u00a9 {year} ECMWF, CC BY 4.0, modified"
    for name in ("earth2-weathernext-cyclones", "earth2-weathernext-cyclones-mini"):
        assert rows[name]["map_credit"] == "\u00a9 Google LLC, CC BY 4.0; Copernicus C3S {year}; modified"   # ERA5 start


def test_a_door_started_from_a_credited_row_credits_every_map(monkeypatch):
    from woof.hex import cli
    from woof.hex.render_door import SOURCE_CREDIT_ENV
    assert cli.SOURCE_CREDIT_ENV == SOURCE_CREDIT_ENV
    monkeypatch.delenv(SOURCE_CREDIT_ENV, raising=False)
    cli._credit_start_source(SimpleNamespace(source="earth2-weathernext2", cycle="2026-12-08T06"))
    assert __import__("os").environ[SOURCE_CREDIT_ENV] == "\u00a9 Google LLC, \u00a9 2026 ECMWF, CC BY 4.0, modified"
    monkeypatch.delenv(SOURCE_CREDIT_ENV)
    cli._credit_start_source(SimpleNamespace(source="earth2-weathernext-cyclones", cycle="2024-10-08T00"))
    assert __import__("os").environ[SOURCE_CREDIT_ENV] == "\u00a9 Google LLC, CC BY 4.0; Copernicus C3S 2024; modified"


def test_a_hosts_credit_wins_and_an_uncredited_row_sets_none(monkeypatch):
    import os
    from woof.hex import cli
    monkeypatch.setenv(cli.SOURCE_CREDIT_ENV, "host words")
    cli._credit_start_source(SimpleNamespace(source="earth2-weathernext2", cycle="2026-12-08T06"))
    assert os.environ[cli.SOURCE_CREDIT_ENV] == "host words"
    monkeypatch.delenv(cli.SOURCE_CREDIT_ENV)
    for source in ("gfs", "no-such-row", None):
        cli._credit_start_source(SimpleNamespace(source=source, cycle="2026-12-08T06"))
        assert cli.SOURCE_CREDIT_ENV not in os.environ


def test_a_repeating_global_cycle_refuses_one_cycles_forecast_by_name(tmp_path):
    """It took the folder and dropped it, so every cycle ran an inference of its own without a word."""
    from woof.hex import global_cycle
    args = build_parser().parse_args(["global-cycle", "--row", "global-120km", "--store", str(tmp_path / "store"),
                                      "--source", "earth2-weathernext2", "--earth2-input", str(tmp_path)])
    with pytest.raises(global_cycle.CycleDriverError, match="--earth2-input: it holds one cycle's forecast"):
        global_cycle.run_global_cycle(args)


def _wn2_engine(monkeypatch, version, models):
    import woof
    from woof import earth2_run

    def declaration(name):
        if name not in models:
            raise ValueError("choose a model row: " + ", ".join(sorted(models)))
        return name, models[name]
    monkeypatch.setattr(woof, "__version__", version, raising=False)
    monkeypatch.setattr(earth2_run, "model_declaration", declaration)


def _wn2_row(source="earth2-weathernext2"):
    from woof.hex.init_sources import load_table, resolve_source
    row = resolve_source(load_table(), source)
    declared = row["generation"]
    return row, {"channels": declared["channels"], "profile": declared["profile"],
                 "weights": {"revision": declared["weights_revision"], "licence": row["license"]["weights"]["name"]}}


def test_an_engine_before_the_rows_minimum_is_named_with_the_version_to_install(monkeypatch):
    """THE BREAKAGE (19 Dec 2026): gpuwm 3.0.17 has another model under the name weathernext2; the refusal spoke of
    metadata, and for the other three models it was a list of model names."""
    from woof.hex.init_sources import generated_engine_refusal
    row, model = _wn2_row()
    for models in ({"weathernext2": {**model, "channels": ["t2m"]}}, {"fcn3": model}):
        _wn2_engine(monkeypatch, "3.0.17", models)
        said = generated_engine_refusal(row)
        assert "earth2-weathernext2 needs woof 3.0.18 or later; this install has woof 3.0.17" in said
    _wn2_engine(monkeypatch, "3.0.17", {"weathernext2": model})
    assert generated_engine_refusal(row) is None      # an engine branch that has the model already
    _wn2_engine(monkeypatch, "3.0.18", {"weathernext2": {**model, "channels": ["t2m"]}})
    assert generated_engine_refusal(row) is None      # a later engine's own difference is generation_preflight's to name


@pytest.mark.parametrize("door", ["init-source", "global", "regional", "country", "mesh-plan"])
def test_every_door_names_the_engine_before_a_mesh_or_a_download(monkeypatch, tmp_path, capsys, door):
    import subprocess
    import urllib.request
    from woof.hex.cli import main

    _, model = _wn2_row()
    _wn2_engine(monkeypatch, "3.0.17", {"fcn3": model})

    def never(*args, **kwargs):
        raise AssertionError(f"{door} went on past the plan: {args[:1]}")
    monkeypatch.setattr(urllib.request, "urlopen", never)
    monkeypatch.setattr(subprocess, "Popen", never)
    for name in ("g.nc", "s.nc"):
        (tmp_path / name).write_bytes(b"mesh")
    common = ["--source", "earth2-weathernext2", "--cycle", "2026-12-16T12"]
    words = {"init-source": ["init-source", *common, "--out-dir", str(tmp_path / "o"), "--grid", str(tmp_path / "g.nc"),
                             "--static", str(tmp_path / "s.nc"), "--vertical-spec", "tc55-v1.json"],
             "global": ["global", "--row", "global-60km", *common, "--hours", "6", "--work-dir", str(tmp_path / "o")],
             "regional": ["regional", *common, "--point", "37,-97", "--fine-dx-m", "12000", "--hours", "6",
                          "--work-dir", str(tmp_path / "o")],
             "country": ["country", "--point", "37,-97", "--radius-km", "300", "--fine-dx-m", "12000", *common, "--hours", "6",
                         "--work-dir", str(tmp_path / "o")],
             "mesh-plan": ["mesh-plan", "--global-mesh", "--generate", "--run", "--point", "37,-97", "--radius-km", "150",
                           "--fine-dx-m", "12000", "--card", "32gb", *common, "--hours", "6",
                           "--out-dir", str(tmp_path / "o")]}[door]
    try:
        code = main(words)
    except SystemExit as stopped:
        code = stopped.code
    said = capsys.readouterr()
    assert code not in (0, None), said.out[-400:]
    assert "needs woof 3.0.18 or later; this install has woof 3.0.17" in (said.out + said.err + str(code)), \
        (said.out + said.err)[-900:]


def test_every_generated_row_offered_matches_the_installed_engine_or_names_the_one_it_needs():
    """THE BREAKAGE (19 Dec 2026): the two GraphCast rows were listed as starts and refused on every engine, because
    they still named the licence the weights had before their publisher changed it to CC BY 4.0."""
    from woof.earth2_run import model_declaration
    from woof.hex.init_sources import _generation_differs, generated_engine_refusal, load_table

    offered = [row for row in load_table()["sources"] if row.get("generation") and row["status"] != "refused"]
    assert len(offered) > 20
    wrong = []
    for row in offered:
        if generated_engine_refusal(row):
            continue   # its own sentence names the engine to install
        installed = model_declaration(row["generation"]["model"])[1]
        if _generation_differs(row["generation"], installed) or \
                installed["weights"]["licence"] != row["license"]["weights"]["name"]:
            wrong.append(row["id"])
    assert not wrong
