"""render-anywhere items 5 and 12 (hex 0.6.2, 22 Nov 2026): `mesh-plan` had no physics-suite word, so a plan for an
hrrrv5 run priced the default suite at 15.3 GB a card while the forecast's admission asked 26.0 GB. The plan now takes
--physics-suite and prices (and --run forecasts) that suite."""

from __future__ import annotations

import argparse

import pytest

from woof.hex.errors import MpasPortError
from woof.hex.mesh_plan_door import add_mesh_plan_parser, suite_forecast_args


def parse(*words):
    parser = argparse.ArgumentParser()
    add_mesh_plan_parser(parser.add_subparsers())
    return parser.parse_args(["mesh-plan", "--spec", "spec.json", "--global-mesh", *words])


def test_the_plan_takes_the_suite_the_forecast_will_run():
    assert suite_forecast_args(parse("--physics-suite", "hrrrv5")) == ["--physics-suite=hrrrv5"]
    assert suite_forecast_args(parse("--physics-suite", "hrrrv5", "--forecast-arg=--hours=3")) == [
        "--hours=3", "--physics-suite=hrrrv5"]
    assert suite_forecast_args(parse("--forecast-arg=--physics-suite=hrrrv5", "--physics-suite", "hrrrv5")) == [
        "--physics-suite=hrrrv5"]
    assert suite_forecast_args(parse()) == []
    with pytest.raises(MpasPortError, match="name the suite once"):
        suite_forecast_args(parse("--forecast-arg=--physics-suite=convection_permitting", "--physics-suite", "hrrrv5"))


def test_the_hrrrv5_plan_asks_what_the_forecast_admission_will_ask():
    """render-anywhere items 5 and 12 (five hrrrv5 globes on the RTX 5090, 22 Nov 2026): with the suite named the plan
    said 29,699 MiB for a Singapore-Sabah run whose admission asked 24,773 MiB (18 to 21 per cent high at all five
    places), because it added the footprint model's margin on top of a whole-run curve that carries its own 10 per
    cent. It now asks the admission's own price, never below the measured runs' curve and its 10 per cent."""
    from woof.hex import card_fit, mesh_point

    card = mesh_point.resolve_card("rtx-5090")
    for cells in (101_890, 118_533, 125_882):
        fit = card_fit.predict(cells, card=card, levels=59, dt_seconds=20.0, hours=3.0, suite="hrrrv5",
                               route="mpas")
        # what the forecast door's admission asks of this card for this mesh (the door's own function)
        from woof.hex import device_admission
        from woof.hex.mpasphys.memory_admission import rank_requirements
        need = rank_requirements([cells], [0], {0: device_admission.KNOWN_CARDS[card["admission_card"]]}, 59,
                                 single_context=True, configuration="global", suite="hrrrv5")
        admitted = need[0] / device_admission.MIB
        assert admitted - 0.01 <= fit["required_free_mib"] <= 1.03 * admitted, (cells, fit["required_free_mib"], admitted)
        assert fit["required_free_mib"] >= fit["whole_run_floor"]["floor_mib"]
