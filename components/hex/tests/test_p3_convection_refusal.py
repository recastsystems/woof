# SPDX-License-Identifier: Apache-2.0
"""P3 or ISHMAEL with a convection scheme, on a woof that cannot number convective ice, is refused by name at the first
door that knows the microphysics and the convection, before any download or mesh (woof.hex.convective_ice).

THE BREAKAGE THIS PREVENTS (6 May 2024 storms, 3 km, gpuwm 3.0.15): convection handed P3 ice mass with no number, P3
held it at its largest particle, 48.8 mg, and the map drew 25 to 30 dBZ of false echo everywhere.  Until 0.7.8 the run
only printed a line at the physics constructor, after every download and the mesh, and then drew that map.
"""
from __future__ import annotations

import inspect

import pytest

from woof.hex import convective_ice, engine_pin
from woof.hex.convective_ice import ConvectiveIceRefusal, forecast_args_selection, refusal

P3 = "--physics=config_microp_scheme=mp_p3"


@pytest.fixture
def old_engine(monkeypatch):
    """An older woof as a source tree in front of the installed one: the commands start beside it (0.7.15 stops beside an
    older installed one, tests/test_engine_support.py), and this refusal is what such a run meets."""
    monkeypatch.setattr(convective_ice, "engine_numbers_fed_ice", lambda: False)
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "3.0.14")
    monkeypatch.setattr(engine_pin, "older_than_minimum", lambda: None)


@pytest.fixture
def numbering_engine(monkeypatch):
    """An engine that carries woof.core.fed_numbers, by its module spec (the check the doors make)."""
    import importlib.util

    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a: object() if name == convective_ice.FED_NUMBERS_MODULE else real(name, *a))
    monkeypatch.setattr(engine_pin, "installed_version", lambda: "3.0.16")


@pytest.mark.parametrize("words, wanted", [
    ([P3], (50, "auto")),
    (["--physics", "config_microp_scheme=mp_p3", "--convection=off"], (50, "off")),
    (["--physics=config_microp_scheme=mp_p3", "--physics=config_convection_scheme=cu_grell_freitas"], (50, "on")),
    (["--physics", "mp_physics=55", "--physics", "cu_physics=3"], (55, "on")),
    (["--physics-suite=rrfs_v2_dev", P3], (50, "off")),      # the suite's own convection is off
    (["--physics-suite=rrfs_v2_dev"], (28, "off")),
    ([], (None, "auto")),
])
def test_the_selection_is_read_from_the_door_words(words, wanted):
    assert forecast_args_selection(words) == wanted


def test_a_namelist_names_the_scheme_too(tmp_path):
    path = tmp_path / "namelist.atmosphere"
    path.write_text("&physics\n    config_microp_scheme = 'mp_p3'\n    config_convection_scheme = 'cu_grell_freitas'\n/\n")
    assert forecast_args_selection([f"--physics-namelist={path}"]) == (50, "on")


def test_the_sentence_on_an_older_gpuwm(old_engine):
    text = refusal(50, "auto")
    assert text.startswith("P3 with a convection scheme needs woof 3.0.16 or later, and this install has woof 3.0.14")
    assert "25 to 30 dBZ" in text and text.endswith("or run with --convection off.") and "\n" not in text
    assert refusal(55, "on").startswith("ISHMAEL with a convection scheme needs woof 3.0.16")


@pytest.mark.parametrize("mp, convection, spacing", [
    (50, "off", {}), (8, "on", {}), (28, "auto", {}), (None, "auto", {}),
    (50, "auto", {"nominal_dx_m": 1000.0, "coarsest_dx_m": 1000.0}),   # a uniform 1 km mesh: the door turns it off
])
def test_everything_else_is_admitted_on_an_older_gpuwm(old_engine, mp, convection, spacing):
    assert refusal(mp, convection, **spacing) is None


def test_a_variable_mesh_with_coarse_cells_is_refused(old_engine):
    assert refusal(50, "auto", nominal_dx_m=1000.0, coarsest_dx_m=12000.0) is not None


def test_an_engine_that_numbers_fed_ice_admits_the_run(numbering_engine):
    assert convective_ice.engine_numbers_fed_ice()
    assert refusal(50, "on") is None and refusal(55, "auto") is None
    convective_ice.require_forecast_args([P3])


def _refused(capsys, argv):
    from woof.hex.cli import main

    with pytest.raises((ConvectiveIceRefusal, SystemExit)) as raised:
        raise SystemExit(main(argv))
    text = str(raised.value) + capsys.readouterr().err
    assert raised.type is ConvectiveIceRefusal or raised.value.code == 2, text
    return text


@pytest.mark.parametrize("extra", [[], ["--source", "gefs", "--members", "2"]], ids=["globe", "global ensemble"])
def test_the_global_door_refuses_before_its_plan_is_written(old_engine, tmp_path, capsys, extra):
    work = tmp_path / "run"
    text = _refused(capsys, ["global", "--row", "global-120km", "--cycle", "2024-05-21T00", "--work-dir", str(work),
                             "--hours", "1", f"--forecast-arg={P3}", *extra])
    assert "P3 with a convection scheme needs woof 3.0.16" in text
    assert not work.exists() or not any(work.iterdir()), "the global door wrote before it refused"


@pytest.mark.parametrize("extra", [[], ["--members", "2"]], ids=["region", "regional ensemble"])
def test_the_regional_door_refuses_before_any_download(old_engine, tmp_path, capsys, extra):
    work = tmp_path / "region"
    text = _refused(capsys, ["regional", "--point", "39.5,-98", "--fine-dx-m", "3000", "--radius-km", "150",
                             "--source", "hrrr", "--cycle", "2026-12-09T00", "--hours", "1", "--work-dir", str(work),
                             "--forecast-arg=--physics-suite=arwen_mpas_column",
                             "--forecast-arg=--physics", "--forecast-arg=config_microp_scheme=mp_p3",
                             "--forecast-arg=--convection=gf", *extra])
    assert "P3 with a convection scheme needs woof 3.0.16" in text
    assert not work.exists() or not any(work.rglob("*.nc"))


def test_the_country_door_refuses_before_any_download(old_engine, tmp_path, capsys):
    work = tmp_path / "country"
    text = _refused(capsys, ["country", "--point", "36.0,-96.0", "--radius-km", "300", "--fine-dx-m", "3000",
                             "--source", "hrrr", "--cycle", "2026-11-15T12", "--hours", "1", "--work-dir", str(work),
                             f"--forecast-arg={P3}", "--forecast-arg=--convection=gf"])
    assert "P3 with a convection scheme needs woof 3.0.16" in text
    assert not work.exists() or not any(work.rglob("*.nc"))


def test_the_zoom_globe_door_refuses_before_the_mesh(old_engine, tmp_path, capsys):
    out = tmp_path / "mesh"
    text = _refused(capsys, ["mesh-plan", "--point", "37.0,-97.0", "--fine-dx-m", "3000", "--radius-km", "200",
                             "--global-mesh", "--card", "rtx-5090", "--generate", "--out-dir", str(out), "--run",
                             "--source", "gfs", "--cycle", "2026-12-12T12", "--hours", "1", f"--forecast-arg={P3}"])
    assert "P3 with a convection scheme needs woof 3.0.16" in text
    assert not any(out.rglob("*.nc")), "a mesh was made before the refusal"


def test_the_constructor_refuses_as_a_backstop(old_engine):
    from woof.hex import cuda_suite_physics_v841 as suite

    assert suite.unnumbered_convective_ice({"mp_physics": 50, "cu_physics": 3}).startswith("P3 with a convection")
    assert suite.unnumbered_convective_ice({"mp_physics": 50, "cu_physics": 0}) is None
    source = inspect.getsource(suite)
    assert "raise ConvectiveIceRefusal(notice)" in source and "print(notice" not in source


def test_the_forecast_door_refuses_before_it_reads_a_file(old_engine, tmp_path, capsys):
    """The files are empty: a door that got as far as reading them would stop on them, not on P3."""
    from woof.hex.cli import main

    files = {name: tmp_path / f"{name}.nc" for name in ("grid", "static", "init")}
    for path in files.values():
        path.write_bytes(b"")
    argv = ["forecast", "--mesh", "x1.40962", "--grid", str(files["grid"]), "--static", str(files["static"]),
            "--init", str(files["init"]), "--hours", "1", "--physics", "config_microp_scheme=mp_p3"]
    assert main(argv) == 2
    assert "P3 with a convection scheme needs woof 3.0.16 or later" in capsys.readouterr().err
    assert main([*argv, "--convection", "off"]) == 2
    assert "P3 with a convection scheme" not in capsys.readouterr().err


def test_a_3_km_region_with_p3_left_to_the_door_is_not_refused(old_engine):
    """Since 0.7.10 P3 on a limited-area mesh under 4 km runs no convection scheme by default
    (woof.hex.convection_admission), so an engine that cannot number fed ice is no reason to refuse it; asked for, a
    convection scheme still needs that engine."""
    assert refusal(50, "auto", nominal_dx_m=3000.0, limited_area=True) is None
    assert refusal(50, "auto", nominal_dx_m=3000.0, coarsest_dx_m=7726.0, limited_area=True) is None
    assert refusal(50, "on", nominal_dx_m=3000.0, limited_area=True) is not None
    assert refusal(50, "auto", nominal_dx_m=3000.0) is not None  # a zoom globe keeps its convection
