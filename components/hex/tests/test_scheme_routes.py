"""A scheme the run's MPAS physics suite does not have is refused by name at the door, with the suite that runs it.

THE BREAKAGE THIS PREVENTS (16 Dec 2026): a region with ``--physics=config_microp_scheme=mp_p3`` and no suite takes the
regional default suite, whose MPAS physics has no P3.  It downloaded its analysis, built its mesh, start and boundaries,
and stopped at the forecast with "illegal MPAS v8.4.2 config_microp_scheme='mp_p3'"; the advice on an older woof, "run
with --convection off", led straight there.
"""
import pytest

from woof.hex import convective_ice
from woof.hex.scheme_routes import SchemeRouteRefusal, door_flags, refusal

P3 = "--physics=config_microp_scheme=mp_p3"


@pytest.mark.parametrize("flags", [
    ["--physics-suite=convection_permitting", "--physics-profile=hrrr-like-aerosol", P3, "--convection=off"],
    ["--physics-suite", "hrrrv5", "--physics", "config_microp_scheme='mp_p3'"],
    ["--forecast-arg=--physics-suite=convection_permitting", f"--forecast-arg={P3}"],
])
def test_p3_over_an_mpas_suite_names_the_suite_that_runs_it(flags):
    text = refusal(flags)
    assert text.startswith("mp_p3 is not a microphysics scheme of the ") and "\n" not in text
    assert "--physics-suite=arwen_mpas_column" in text and "mp_thompson" in text


@pytest.mark.parametrize("flags", [
    [], [P3],                                                       # no suite named: the door's own suite runs P3
    ["--physics-suite=arwen_mpas_column", P3],
    ["--physics-suite=convection_permitting", "--physics=config_microp_scheme=mp_wsm6"],
    ["--physics-suite=convection_permitting", "--physics=config_microp_scheme=suite"],
    ["--physics-suite=hrrrv5", "--physics=config_microp_scheme=mp_nssl2m"],
    ["--physics-suite=no_such_suite", P3],                          # the forecast door refuses that name itself
    ["--physics-suite=convection_permitting", "--physics=config_oml1d=true"],
])
def test_what_the_door_runs_is_admitted(flags):
    assert refusal(flags) is None


def test_every_scheme_the_mpas_tables_carry_is_admitted():
    """The refusal reads the tables the forecast door resolves with: it never refuses a scheme a suite has."""
    from woof.hex.mpasphys.forecast_v842 import suite_route_providers

    for _, row in suite_route_providers():
        pins = [f"--physics-pin-set={row['pin_set']}"] if row.get("pin_set") else []
        for suite in row["suite_routes"]:
            for slot in row["slots"].values():
                if slot.get("selector") and slot["selector"].endswith("_scheme"):
                    for scheme in slot["schemes"]:
                        flags = [f"--physics-suite={suite}", *pins, f"--physics={slot['selector']}={scheme}"]
                        assert refusal(flags) is None, flags


@pytest.mark.parametrize("engine", [True, False], ids=["woof 3.0.16", "older woof"])
@pytest.mark.parametrize("extra", [[], ["--forecast-arg=--convection=off"], ["--members", "2"], ["--stage", "plan"]],
                         ids=["plain", "convection off", "ensemble", "plan"])
def test_the_regional_door_refuses_p3_on_its_default_suite_before_any_download(monkeypatch, tmp_path, capsys, extra, engine):
    from woof.hex.cli import main

    monkeypatch.setattr(convective_ice, "engine_numbers_fed_ice", lambda: engine)
    work = tmp_path / "region"
    with pytest.raises((SchemeRouteRefusal, SystemExit)) as raised:
        raise SystemExit(main(["regional", "--point", "39.5,-98", "--fine-dx-m", "3000", "--radius-km", "150",
                               "--source", "hrrr", "--cycle", "2026-12-09T00", "--hours", "1", "--work-dir", str(work),
                               f"--forecast-arg={P3}", *extra]))
    text = str(raised.value) + capsys.readouterr().err
    assert "mp_p3 is not a microphysics scheme of the convection_permitting suite" in text
    assert "--forecast-arg=--physics-suite=arwen_mpas_column" in text
    assert not work.exists() or not any(p.is_file() for p in work.rglob("*")), "the door wrote before it refused"


def test_the_forecast_door_says_the_same_sentence():
    from types import SimpleNamespace

    arguments = SimpleNamespace(physics_suite="convection_permitting", physics=["config_microp_scheme=mp_p3"])
    assert refusal(door_flags(arguments)) == refusal(["--physics-suite=convection_permitting", P3])
    assert refusal(door_flags(SimpleNamespace(physics_suite=None, physics=None))) is None


def test_the_advice_for_p3_without_convection_is_one_the_region_runs():
    """docs/known-issues.md tells a user how to run P3 on an older woof: the words it gives pass both checks."""
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / "docs" / "known-issues.md").read_text(encoding="utf-8")
    item = " ".join(text.split("**P3 with a convection scheme needs gpuwm 3.0.16.**")[1].split("\n- **")[0].split())
    assert "--forecast-arg=--physics-suite=arwen_mpas_column" in item and "--forecast-arg=--convection=off" in item
    flags = ["--physics-suite=arwen_mpas_column", P3, "--convection=off"]
    assert refusal(flags) is None
    assert convective_ice.refusal(*convective_ice.forecast_args_selection(flags)) is None
