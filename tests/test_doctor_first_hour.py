"""The health check a new user meets: what it opens with, what fails it and what does not.

Each test names the 3.0.19 breakage it holds shut.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof import cards, doctor


@pytest.fixture(autouse=True)
def _own_card_allowed(monkeypatch):
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)


def _row(name, status="verified", **kwargs):
    return doctor.Check(name, status, "detail", **kwargs)


# --- the first lines -----------------------------------------------------------------------------

def test_a_good_install_opens_with_ready_and_folds_what_nobody_needs():
    # 3.0.19: 65 MISSING lines and exit 1 on a good fresh install.
    checks = [_row("python", brief="3.12"), _row("CUDA kernel headers", brief="kernels compile and run")]
    checks += [_row(f"tool {n}", "info", group=doctor._GROUP_ON_DEMAND, action=f"fetch {n}") for n in range(40)]
    checks += [_row(f"route {n}", brief="x") for n in range(75)]
    checks += [_row("pip extra [render]", "missing", blocking=False, severity=doctor.SEVERITY_DEGRADED,
                    action="pip install 'recast-woof[render]'"),
               _row("ocean climatology", "missing", blocking=False, severity=doctor.SEVERITY_OPT_IN, action="a")]
    brief = doctor.format_brief(checks)
    assert brief.startswith("woof doctor: READY: ") and brief.splitlines()[1].startswith("  next: woof ")
    assert "MISSING" not in brief and len(brief.splitlines()) < 12
    assert "40 programs that download themselves" in brief
    assert "optional, not installed" in brief and "[render]" in brief and "ocean climatology" in brief
    assert doctor.blocking_gaps(checks) == []


def test_not_ready_opens_with_the_first_repair_and_prints_the_problem_first():
    checks = [_row("python", brief="3.12"),
              _row("cupy (GPU runtime)", "missing", brief="not installed", action="pip install 'recast-woof[gpu-cu13]'",
                   severity=doctor.SEVERITY_UNREACHABLE)]
    lines = doctor.format_brief(checks, "woof 3.0.20 (installed wheel)").splitlines()
    assert lines[0] == "woof doctor: NOT READY: 1 problem stops a forecast on this machine"
    assert lines[1] == "  next: pip install 'recast-woof[gpu-cu13]'"
    assert "woof 3.0.20" in lines[2] and lines[3].startswith("  MISSING cupy (GPU runtime)")


# --- the card ------------------------------------------------------------------------------------

def _cupy_answers(monkeypatch, **probe):
    monkeypatch.setattr(doctor, "_import_probe", lambda module, distribution=None: (True, "14.3.0"))
    monkeypatch.setattr(doctor, "_installed_cupy_wheels", lambda: [("cupy-cuda13x", 13)])
    monkeypatch.setattr(doctor, "_cublas_pairing_probe", lambda: probe)


def test_no_usable_card_fails_unless_the_machine_is_declared_without_one(monkeypatch):
    # 3.0.19: a machine whose driver was missing passed.
    _cupy_answers(monkeypatch, devices=0, device_error="cudaErrorNoDevice: no CUDA-capable device is detected")
    check = doctor._cupy_check()
    assert check.status == "missing" and doctor.blocking_gaps([check]) == [check]
    assert check.action.startswith("nvidia-smi")
    monkeypatch.setenv("GPUWM_NO_LOCAL_GPU", "1")
    assert doctor.blocking_gaps([doctor._cupy_check()]) == []
    assert doctor.verdict([doctor._cupy_check()])[0].startswith("woof doctor: READY to prepare")


def test_a_card_check_that_did_not_finish_is_not_a_missing_card(monkeypatch):
    _cupy_answers(monkeypatch, probe="did not run: timed out")
    check = doctor._cupy_check()
    assert check.status == "untested" and doctor.blocking_gaps([check]) == []


def test_each_card_is_named_with_its_memory_family_and_driver(monkeypatch):
    gib = 2 ** 30
    monkeypatch.setattr(cards, "installed_cards", lambda: (
        cards.Card("Card A", "sm_86", 10 * gib, 9 * gib), cards.Card("Card B", "sm_89", 4 * gib, 4 * gib),
        cards.Card("Card C", "sm_120", 32 * gib, 3 * gib)))
    monkeypatch.setattr(cards, "driver_version", lambda: "580.95")
    first, small, busy = doctor._card_checks()
    assert first.name == "card 0" and first.status == "verified"
    assert first.brief == "Card A, 10 GiB (9.0 free), sm_86, driver 580.95"
    assert small.status == "info" and "only small domains" in small.brief
    assert busy.status == "info" and "in use by other programs" in busy.brief


def test_a_card_without_ready_made_kernels_is_told_the_wait(monkeypatch):
    # 3.0.19: cards of compute capability 7.5, 8.0 and 8.6 compiled every kernel in the first forecast and nothing said so.
    images = [{"card": "sm_75", "state": "none", "bytes": 0}, {"card": "sm_120", "state": "fetch", "bytes": 82_000_000}]
    row = doctor._ready_made_kernels_check({"identity": {"nvrtc_package": "n"}, "images": images})
    assert row.status == "info" and "none for sm_75" in row.brief and doctor.COLD_KERNEL_WAIT in row.brief
    assert "fetches 82 MB once" in row.brief
    row = doctor._ready_made_kernels_check({"images": [{"card": "sm_120", "state": "here", "bytes": 1}]})
    assert row.status == "verified" and row.brief == "on this machine"
    assert doctor._ready_made_kernels_check({"cupy": "not installed"}) is None


def test_no_probe_downloads_kernels(monkeypatch):
    # 3.0.19: the report says it uses no network and fetched an 85 MB kernel file in its probes.
    seen = []

    def run(command, **options):
        seen.append(options["env"])
        raise OSError("not run")
    monkeypatch.setattr(doctor.subprocess, "run", run)
    monkeypatch.setattr(doctor, "find_spec", lambda name: object())
    doctor._json_probe("pass")
    doctor._nvrtc_header_probe()
    doctor._nvrtc_header_probe(reuse_bound=True)
    assert len(seen) == 3 and all(env["WOOF_KERNEL_IMAGES_FETCH"] == "0" for env in seen)


# --- the packages --------------------------------------------------------------------------------

def _versions(monkeypatch, installed):
    def version(name):
        if name not in installed:
            raise doctor.importlib.metadata.PackageNotFoundError(name)
        return installed[name]
    monkeypatch.setattr(doctor.importlib.metadata, "version", version)


def _need(*texts):
    return tuple(doctor._parse_requirement(text) for text in texts)


def test_a_package_outside_its_declared_range_fails_with_one_command(monkeypatch):
    # 3.0.19: numpy 1.26, a companion of another release and CuPy 13 all read ok.
    base = _need("numpy>=2.0", "gpuwm-kernels==3.0.20", "psutil>=5.9")
    extras = {"gpu-cu13": _need("cupy-cuda13x[ctk]>=14.0; extra == 'gpu-cu13'"),
              "gpu-cu12": _need("cupy-cuda12x[ctk]>=14.0; extra == 'gpu-cu12'"),
              "torch": _need("torch>=2.11; extra == 'torch'", "nvidia-nvjitlink<13.3; extra == 'torch'")}
    _versions(monkeypatch, {"numpy": "1.26.4", "gpuwm-kernels": "3.0.19", "psutil": "7.0", "cupy-cuda13x": "13.6.0",
                            "nvidia-nvjitlink": "13.4.92"})
    check = doctor._package_versions_check(base, extras)
    assert check.status == "missing" and doctor.blocking_gaps([check]) == [check]
    assert check.action == "pip install 'cupy-cuda13x[ctk]>=14.0' 'gpuwm-kernels==3.0.20' 'numpy>=2.0'"
    # The torch extra is not installed here, so its narrower nvJitLink range does not count against the machine.
    assert "nvjitlink" not in check.detail
    _versions(monkeypatch, {"numpy": "2.3.1", "gpuwm-kernels": "3.0.20", "psutil": "7.0", "cupy-cuda13x": "14.3.0"})
    assert doctor._package_versions_check(base, extras).status == "verified"


def test_an_optional_package_never_fails_the_check(monkeypatch):
    # 3.0.19: the smaller GPU extra ended in a failed health check for want of the drawing package.
    monkeypatch.setattr(doctor, "_package_evidence", lambda requirement, probe: ("absent", requirement.specifier, "no"))
    check = doctor._extra_check("render", _need("wrf-rust<0.3,>=0.2.39; extra == 'render'"), {})
    assert check.status == "missing" and not check.blocking and doctor.blocking_gaps([check]) == []
    assert "gates on the wrf package" not in check.detail


def test_the_repair_command_fits_the_install(monkeypatch, tmp_path):
    # 3.0.19: every repair said `pip install -e .`, which fails outside a checkout.
    monkeypatch.setattr(doctor.importlib.metadata, "version", lambda name: "3.0.20")
    monkeypatch.setattr(doctor, "__file__", str(tmp_path / "site-packages" / "woof" / "doctor.py"))
    assert doctor._reinstall_hint().splitlines()[0] == "pip install --force-reinstall --no-deps 'recast-woof==3.0.20'"
    (tmp_path / "site-packages" / "pyproject.toml").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "site-packages" / "pyproject.toml").write_text("")
    assert doctor._reinstall_hint().splitlines()[0] == "pip install -e ."


# --- the data ------------------------------------------------------------------------------------

def test_both_data_settings_judge_the_folder_a_forecast_reads(monkeypatch, tmp_path):
    # 3.0.19: with both set, the report judged $GPUWM_CASE_DATA_ROOT/WPS_GEOG and the forecast read the other.
    (tmp_path / "case").mkdir()
    monkeypatch.setenv("GPUWM_CASE_DATA_ROOT", str(tmp_path / "case"))
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path / "geog"))
    row = next(check for check in doctor._case_data_root_check() if check.name == "WPS_GEOG")
    assert str(tmp_path / "geog") in row.detail and str(tmp_path / "case") not in row.detail


def test_a_tree_of_index_files_without_tiles_is_named(monkeypatch, tmp_path):
    # 3.0.19: every index file in place and no tiles read `ok`, and the forecast stopped in its static fields.
    from woof import geog_assets
    for name in geog_assets.WRF_DEFAULT_GEOG_DIRS:
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "index").write_text("type=continuous\n")
    row = next(check for check in doctor._geog_tree_checks(tmp_path) if check.name == "WPS_GEOG")
    assert row.status == "missing" and doctor.blocking_gaps([row]) == [row]
    assert "topo_gmted2010_30s (0 of 1,885 MB)" in row.brief and row.action == "woof fetch-geog"
    monkeypatch.setattr(geog_assets, "dataset_corpus", lambda root, name: (9, geog_assets.archive_for(name).extracted_bytes))
    row = next(check for check in doctor._geog_tree_checks(tmp_path) if check.name == "WPS_GEOG")
    assert row.status == "verified"


def test_the_downloads_ahead_are_one_total_and_the_disk_is_judged_by_it(monkeypatch, tmp_path):
    # 3.0.19: the 225 MB aerosol file of runs finer than 4 km was not mentioned, nor any total, nor the disk.
    import shutil
    import types
    from woof.ingest import wif_dataset
    monkeypatch.delenv("GPUWM_CASE_DATA_ROOT", raising=False)
    monkeypatch.setenv("GPUWM_WPS_GEOG", str(tmp_path / "geog"))
    monkeypatch.setattr(wif_dataset, "wif_dataset_is_staged", lambda *a, **k: False)
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    aerosol = rows["aerosol climatology (grids finer than 4 km)"]
    assert aerosol.action == "woof fetch-tables --wif" and f"{wif_dataset.WIF_DATASET_BYTES / 1e6:.0f} MB" in aerosol.brief
    assert "GB in all" in rows["still to download"].brief and "land and terrain data" in rows["still to download"].detail
    monkeypatch.setattr(shutil, "disk_usage", lambda path: types.SimpleNamespace(free=1e8))
    rows = {check.name: check for check in doctor._first_run_downloads_checks()}
    assert rows["free disk"].status == "missing" and "0 GB free" in rows["free disk"].brief
    assert doctor.blocking_gaps([rows["free disk"]])


def test_programs_that_download_themselves_are_not_gaps(monkeypatch):
    monkeypatch.setattr(doctor.bridges, "on_demand_fetch_offered", lambda *a, **k: True)
    row = doctor._on_demand_row("sounding window renderer (rw_soundings)", "rw_soundings", "woof soundings")
    assert row.status == "info" and row.group == doctor._GROUP_ON_DEMAND and row.severity is None


def test_run_plan_is_not_ready_before_the_next_step(monkeypatch):
    # The report exits 0 with a step left; a program that asks whether a forecast can start still hears no.
    from woof import capabilities, runplan
    step = _row("WPS_GEOG", "missing", blocking=False, severity=doctor.SEVERITY_NEXT_STEP, action="woof fetch-geog")
    monkeypatch.setattr(doctor, "collect_checks", lambda: [step])
    monkeypatch.setattr(capabilities, "unmet_run_requirements", lambda: [])
    source = Path(runplan.__file__).read_text(encoding="utf-8")
    assert "not next_steps(checks)" in source
    assert json.dumps([step.__dict__])


def test_the_short_report_names_the_data_sources_that_cannot_start_a_forecast():
    # Breakage: "info route (28)" and "ok route (75)" were the only words; only --explain said that RTMA, URMA,
    # NBM, REFS and the rest of the 28 have no route to a forecast.
    route = doctor._GROUP_ROUTE
    checks = [_row("python", brief="3.12"),
              _row("gfs route decoder", group=route), _row("gfs route fetch transport", group=route),
              _row("rap route", group=route), _row("rrfs route", group=route),
              _row("geos-fp route", "info", group=route, brief="mapped engine unresolved; see the engine line")]
    checks += [_row(f"{name} route", "info", group=route, brief=doctor._NO_ROUTE_BRIEF, blocking=False)
               for name in ("rtma", "urma", "nbm", "refs", "era5-land")]
    brief = doctor.format_brief(checks)
    line = next(text for text in brief.splitlines() if "data sources:" in text)
    assert "3 start a forecast here (gfs, rap, rrfs)" in line, line
    assert "5 cannot start one in this release: rtma, urma, nbm, refs, era5-land" in line, line
    assert "1 wait on the mapped engine" in line and "geos-fp" not in line, line
    assert "route (" not in brief, brief


def test_an_extra_nobody_installed_does_not_count_against_a_plain_gpu_install(monkeypatch):
    """(WOOF 1.2.12) A plain [gpu-cu13] holds every package [ad-example] names and was told to go back to CuPy 14.2.0."""
    extras = {"gpu-cu13": _need("cupy-cuda13x[ctk]>=14.0; extra == 'gpu-cu13'", "cuda-toolkit>=12; extra == 'gpu-cu13'"),
              "ad-example": _need("cupy-cuda13x==14.2.0; extra == 'ad-example'"),
              "training": _need("cuda-toolkit[crt,cupti]>=13.0,<14; extra == 'training'"),
              "torch": _need("torch>=2.9,<2.16; extra == 'torch'")}
    _versions(monkeypatch, {"cupy-cuda13x": "14.3.0", "cuda-toolkit": "12.9.0"})
    assert doctor._package_versions_check((), extras).status == "verified"
    _versions(monkeypatch, {"cupy-cuda13x": "14.3.0", "cuda-toolkit": "13.2.2", "torch": "2.16.0"})
    assert "torch 2.16.0" in doctor._package_versions_check((), extras).detail
