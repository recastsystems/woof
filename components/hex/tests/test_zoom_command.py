"""``woof hex zoom``, the plan it prints, the card it reads and the drawn mesh ``mesh-plan --generate`` builds."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from woof.hex import card_choice, card_fit, mesh_plan_door, mesh_point, places
from woof.hex.cli import build_parser, main

MIB = 1024**2


@pytest.fixture
def door(monkeypatch):
    """The globe's plan with no generator and no network: cells by the radius asked, a start from GFS."""
    from woof.hex.swath import sizing
    from woof.hex import engines
    monkeypatch.setattr(engines, "resolve", lambda *a, **k: Path("/engine"))
    monkeypatch.setattr(card_fit, "run_stage", lambda *a, **k: pytest.fail("must not start"))
    monkeypatch.setattr(sizing, "dry_run", lambda spec, **k: {
        "predicted_cells": 44_000 + 165 * min([float((r.get("shape") or {}).get("radius_km", 200))
                                               for r in spec.get("regions") or [{}]])})
    chosen = {"source": "gfs", "why": "test", "blend": False, "core": None}
    monkeypatch.setattr(mesh_plan_door, "automatic_source", lambda *a, **k: dict(chosen))
    monkeypatch.setattr(card_choice, "visible_memory", lambda: {})
    return chosen


def test_a_point_and_a_folder_are_a_whole_forecast(monkeypatch):
    """0.7.13 had no zoom command: the run was `mesh-plan` with --global-mesh, --generate, --run and --card."""
    seen = []
    monkeypatch.setattr(mesh_plan_door, "run_global_mesh", lambda args: seen.append(args) or 0)
    assert main(["zoom", "--point", "35.5,-97.5", "--work-dir", "my-zoom"]) == 0
    args = seen[0]
    assert args.global_mesh and args.generate and args.run and args.out_dir == Path("my-zoom")
    assert (args.fine_dx_m, args.radius_km, args.background_km, args.hours) == (3000.0, 200.0, 96.0, 24.0)
    assert args.cycle == "latest" and args.source is None and args.history_every_minutes is None
    assert main(["zoom", "--point", "35.5,-97.5", "--stage", "plan"]) == 0
    assert not seen[1].run and not seen[1].generate and seen[1].global_mesh


def test_zoom_without_a_place_or_a_folder_says_what_to_add(capsys):
    assert main(["zoom", "--work-dir", "x"]) != 0
    assert "--point LAT,LON" in capsys.readouterr().err
    assert main(["zoom", "--point", "35.5,-97.5"]) != 0
    assert "--work-dir DIR" in capsys.readouterr().err


def test_zoom_help_is_its_own_page(capsys):
    with pytest.raises(SystemExit):
        main(["zoom", "--help"])
    text = capsys.readouterr().out
    assert "Everyday options:" in text and "--radius-km" in text and "--global-mesh" not in text
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "  zoom " in capsys.readouterr().out


def test_the_plan_is_in_plain_words(door, capsys):
    """0.7.13 printed "arwen route", "--geometry 2 --rings keep" and environment names to every user who planned."""
    assert main(["zoom", "--point", "35.5,-97.5", "--stage", "plan", "--card", "96gb", "--radius-km", "200"]) == 0
    text = capsys.readouterr().out
    assert "3 km cells within 200 km of 35.5N 97.5W (Oklahoma City, Oklahoma), growing to 96 km" in text
    for word in ("cells", "levels", "time step", "memory", "fits", "time ", "convection_permitting"):
        assert word in text
    for word in ("route", "geometry", "GPUWM", "binary32", "receipt", "predicted_peak"):
        assert word not in text


def test_a_core_over_the_card_shrinks_only_when_no_radius_was_asked(door, capsys):
    plan = ["zoom", "--point", "48,8", "--stage", "plan", "--card", "12gb", "--physics-suite", "convection_permitting"]
    assert main(plan) == 0
    text = capsys.readouterr().out
    assert "this run's reaches" in text and ": fits" in text and "does NOT fit" not in text
    assert main([*plan, "--radius-km", "200"]) == 0
    text = capsys.readouterr().out
    assert "does NOT fit" in text and "the largest fine area it holds: --radius-km " in text


def test_a_card_the_default_physics_does_not_fit_is_told_which_does(door, capsys):
    # A 15 km core from GFS runs gfs_v17 by default; a 16 GB card holds the earlier default and not gfs_v17.
    assert main(["zoom", "--point", "48,8", "--stage", "plan", "--card", "rtx-4080", "--fine-dx-m", "15000",
                 "--radius-km", "100"]) == 0
    text = capsys.readouterr().out
    assert "does NOT fit" in text and "with --physics-suite convection_permitting" in text


def test_a_plan_with_no_source_is_priced_as_its_run(door, tmp_path, capsys):
    """0.7.13 priced it on convection_permitting, 10,062 MiB, where the GFS run of the same mesh asks 14,972."""
    words = ["mesh-plan", "--global-mesh", "--point", "41.28,-95.02", "--background-km", "120", "--fine-dx-m", "15000",
             "--radius-km", "800", "--card", "rtx-4090", "--hours", "18"]
    needs = {}
    for name, extra in (("none", []), ("gfs", ["--source", "gfs"])):
        out = tmp_path / f"{name}.json"
        assert main([*words, *extra, "--out", str(out)]) == 0
        fit = json.loads(out.read_text())["prediction_before_generation"]
        needs[name] = (fit["physics"]["suite"], fit["required_free_mib"])
    assert needs["none"] == needs["gfs"] and needs["gfs"][0] == "gfs_v17"
    assert "as a run from gfs takes" in capsys.readouterr().out


def test_a_drawn_mesh_is_built_by_the_command_its_page_prints(tmp_path, monkeypatch):
    """0.7.13: `mesh-plan --spec custom.json --generate` printed a cell count, returned 0 and built nothing."""
    page = (Path(__file__).resolve().parents[1] / "docs/mesh-studio/index.html").read_text(encoding="utf-8")
    assert "'woof hex mesh-plan --spec custom.json --generate --out-dir my-mesh'" in page
    spec = tmp_path / "custom.json"
    spec.write_text(json.dumps({"name": "drawn", "background_km": 60.0, "regions": [
        {"name": "core", "spacing_km": 15.0, "transition_km": 270.0,
         "shape": {"kind": "cap", "center_deg": [40.0, -95.0], "radius_km": 800.0}}]}), encoding="utf-8")
    seen = []
    monkeypatch.setattr(mesh_plan_door, "run_global_mesh", lambda args: seen.append(args) or 0)
    assert main(["mesh-plan", "--spec", str(spec), "--generate", "--out-dir", str(tmp_path / "m")]) == 0
    assert seen and seen[0].global_mesh and seen[0].generate and not seen[0].run


@pytest.mark.parametrize("name,memory", [("rtx-3090", 24576), ("RTX 4080", 16376), ("NVIDIA GeForce RTX 4080 SUPER", 16376),
                                         ("20gb", 20480), ("rtx_a6000", 49140)])
def test_a_card_is_known_by_its_name_or_its_memory(name, memory):
    """0.7.13 refused --card rtx-3090 and rtx-4080, and priced 24gb and 16gb."""
    card = mesh_point.resolve_card(name)
    assert card["nameplate_mib"] == memory and 0 < card["usable_mib"] <= memory
    fit = card_fit.predict(60_000, card=card, levels=55, dt_seconds=18, hours=1, suite="convection_permitting")
    assert fit["required_free_mib"] > 0


def test_an_unknown_card_name_says_to_give_its_memory():
    with pytest.raises(mesh_point.PointPlanRefusal, match="--card 24gb"):
        mesh_point.resolve_card("rtx-9999x")


def test_no_card_named_takes_the_one_in_the_computer(door, monkeypatch, tmp_path):
    """0.7.13: "--global-mesh requires --card", on a computer whose card the driver names."""
    from woof.hex import cards
    monkeypatch.setattr(card_choice, "visible_memory", lambda: {0: (2 * 1024 * MIB, 24576 * MIB), 1: (24000 * MIB, 24576 * MIB)})
    monkeypatch.setattr(cards, "installed_cards", lambda: [])
    out = tmp_path / "plan.json"
    assert main(["mesh-plan", "--global-mesh", "--point", "48,8", "--fine-dx-m", "15000", "--radius-km", "300",
                 "--out", str(out)]) == 0
    fit = json.loads(out.read_text())["prediction_before_generation"]
    assert fit["budget_mib"] == pytest.approx(24000, abs=1)      # the card nobody uses, by what is free on it


@pytest.mark.parametrize("words,said", [
    (["--ring-factor", "5"], "--ring-factor has no effect here"), (["--hold-fine"], "--hold-fine has no effect here"),
    (["--background-fit", "nearest"], "--background-fit has no effect here")])
def test_an_option_of_the_older_geometry_says_it_does_nothing(door, capsys, words, said):
    """0.7.13 took them under the default geometry, changed nothing and said nothing."""
    plan = ["mesh-plan", "--global-mesh", "--point", "48,8", "--fine-dx-m", "15000", "--card", "32gb", *words]
    assert main(plan) == 0
    assert said in capsys.readouterr().err
    assert main([*plan, "--geometry", "1", "--background-km", "60"]) == 0
    assert "no effect" not in capsys.readouterr().err


def test_the_spacing_help_takes_any_size():
    text = " ".join(
        next(a.help for a in build_parser()._subparsers._group_actions[0].choices["mesh-plan"]._actions
             if "--fine-dx-m" in a.option_strings).split())
    assert "any size" in text and "ladder" not in text


def test_the_memory_line_is_what_the_check_compares():
    """0.7.13 printed a peak of 13,725 MiB beside a 15,610 MiB card and said no; the 15,896 it compared was in --json."""
    from woof.hex.mesh_ask import price_lines
    memory = {"16gb/hrrrv5": {"levels": 59, "fewest_cards_that_fit": 2, "budget_mib": 15610.5, "budget_basis": "free",
                              "cards": {"1": {"peak_mib_per_card": 13725, "required_free_mib": 15896, "fits": False}}}}
    text = "\n".join(price_lines({"dt_seconds": 18, "courant_limit_seconds": 22, "basis": "b"}, {}, memory))
    assert "15,896" in text and "13,725" not in text


@pytest.mark.parametrize("lat,lon,name", [(35.5, -97.5, "Oklahoma City, Oklahoma"), (48.0, 8.0, "Freiburg, Germany"),
                                          (-33.9, 151.2, "Sydney, New South Wales")])
def test_a_place_is_named_by_the_town_people_know(lat, lon, name):
    assert places.name_of(lat, lon) == name


def test_a_place_with_no_town_is_a_distance_from_one():
    assert places.name_of(38.0, -98.5) == "50 km west of Hutchinson, Kansas"
    assert "of" in places.name_of(-55.0, -140.0) and places.coordinates(-33.5, 511.0) == "33.5S 151E"
