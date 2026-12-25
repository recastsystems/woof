"""The fixed step's one-card price on graded globes, and the WOOF-ArWen door's ask, from the fixed step's own measured runs.

Breakages they prevent (woof hex 0.7.0 candidate, 29 Nov 2026):
- under-price (a run admitted that can run out of card memory): on the WOOF-ArWen route (``arwen_mpas_column``) the
  forecast door asked 5,183 MiB on a 32 GB card and 2,380 MiB on a 16 GB card for the 14,090-cell 240 -> 60 km globe,
  and the plan 8,353 and 2,380, where its runs held 10,656 (shadow) and 5,394 (fixed step, 16 GB) MiB;
- over-price (small cards refused or queued for no measured reason): the GFS cold-start recipe
  (``convection_permitting`` + ``hrrr-like-aerosol``) carried one 96 GB run's ratio to the plain suite down to every
  smaller size on 32 GB cards (23,720 MiB asked at 14,090 cells) and to 13,154 MiB at 56,610 cells on 16 GB cards.
"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from woof.hex import card_fit, device_admission, forecast_door, mesh_point  # noqa: E402
from woof.hex.compact_memory import compact_model  # noqa: E402

MIB = 2**20
AEROSOL = dict(route="mpas", suite="convection_permitting", profile="hrrr-like-aerosol")
ARWEN = dict(route="arwen", suite="arwen_mpas_column", profile=None)
#: The card totals the measured runs' ADMISSION lines printed (what the door reads from the driver).
TOTAL_MIB = {"32gib-170sm": 32149.8, "16gib-70sm": 15841.8}
ALIAS = {"32gib-170sm": "rtx-5090", "16gib-70sm": "rtx-5070-ti"}


@pytest.fixture(autouse=True)
def fast_numerics(monkeypatch):
    # The runs were measured with the default numerics; the test tier runs strict (tests/conftest.py).
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "fast")
    monkeypatch.setenv(numerics.ENV, "fast")
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    # ... of 0.7.13 and before, which 0.7.15 keeps under this word; what fast mode adds has its own rows and tests.
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "0")


def price(cells, card="rtx-5090", lts=None, **physics):
    return card_fit.predict(cells, card=mesh_point.resolve_card(card), levels=55, dt_seconds=225.0, hours=1,
                            fullstep_lts=lts, **(physics or AEROSOL))


def arwen_door_mib(cells, card_key, run_mode):
    """The WOOF-ArWen door's ask at its start, with the row the door resolves for this mode (forecast_door
    resolve_admission_model: the compact row where one covers a fixed-step shape, else the card's row)."""
    profile = device_admission.KNOWN_CARDS[card_key]
    model = (compact_model(profile, "global", 55, route="arwen", suite="arwen_mpas_column", cells=cells)
             if run_mode == "fixed" else None) or device_admission.model_for_card(profile, "global")
    total = int(TOTAL_MIB[card_key] * MIB)
    verdict = forecast_door.admission_verdict(mesh="m", cells=cells, free_bytes=total, total_bytes=total,
                                              headroom_bytes=None, registry={}, model=model,
                                              suite="arwen_mpas_column", run_mode=run_mode)
    return verdict.required_bytes / MIB


COMPLETE = [row for row in card_fit.FIXED_STEP_RUNS if row["status"] == "complete"]


@pytest.mark.parametrize("row", COMPLETE, ids=lambda row: row["id"])
def test_the_plan_is_never_under_a_measured_fixed_step_run(row):
    # On its own card class always; on a smaller card wherever the run prices it (its own card's runs that reach the
    # size come first: fixed_step_floor).
    physics = dict(route=row["route"], suite=row["suite"], profile=row.get("profile"))
    capacity = card_fit.row_capacity_mib(row)
    own = 0
    for card, (key, _generator, nameplate) in mesh_point.CARD_ALIASES.items():
        if nameplate > capacity:
            continue
        fit = price(row["cells"], card=card, **physics)
        assert "fixed_step_runs" in fit, card
        if key != row["card"] and row["id"] not in fit["fixed_step_runs"]["floor"]["observations"]:
            continue
        own += key == row["card"]
        floor = row["peak_process_vram_mib"] * (1 + card_fit.WHOLE_RUN_MARGIN)
        assert fit["required_free_mib"] >= floor - 1e-6, card
        assert fit["predicted_peak_mib"] >= floor - 1e-6, card
    assert own


@pytest.mark.parametrize("row", [row for row in COMPLETE if row["route"] == "arwen"]
                         + [row for row in card_fit.FULLSTEP_LTS_RUNS
                            if row["route"] == "arwen" and row["status"] == "complete"], ids=lambda row: row["id"])
def test_the_arwen_door_never_asks_under_a_measured_run(row):
    mode = "fixed" if row in card_fit.FIXED_STEP_RUNS else "shadow"
    ask = arwen_door_mib(row["cells"], row["card"], mode)
    assert ask >= row["peak_process_vram_mib"] * (1 + device_admission.ROUTE_RUN_MARGIN) - 1e-3
    # The shadow adds an observer to the fixed step: its ask is never under the fixed step's runs either.
    if mode == "fixed":
        assert arwen_door_mib(row["cells"], row["card"], "shadow") >= ask - 1e-3


def test_the_arwen_door_asked_under_what_its_14090_cell_runs_held_before():
    # The door's row alone (what it asked before this change) against the runs at 14,090 cells.
    profile = device_admission.KNOWN_CARDS["32gib-170sm"]
    model = device_admission.model_for_card(profile, "global")
    total = int(TOTAL_MIB["32gib-170sm"] * MIB)
    before = forecast_door.admission_verdict(mesh="m", cells=14090, free_bytes=total, total_bytes=total,
                                             headroom_bytes=None, registry={}, model=model,
                                             suite="arwen_mpas_column").required_bytes / MIB
    assert before == pytest.approx(5182.7, abs=0.2)
    shadow = [row for row in card_fit.FULLSTEP_LTS_RUNS if row["route"] == "arwen" and row["cells"] == 14090
              and row["card"] == "32gib-170sm"][0]
    assert before < shadow["peak_process_vram_mib"] < arwen_door_mib(14090, "32gib-170sm", "shadow")
    assert arwen_door_mib(14090, "32gib-170sm", "fixed") > before


@pytest.mark.parametrize("card_key", sorted(TOTAL_MIB))
@pytest.mark.parametrize("physics", [AEROSOL, ARWEN], ids=["mpas-aerosol", "arwen"])
def test_the_plan_never_asks_less_than_the_door_at_the_measured_sizes(card_key, physics):
    profile = device_admission.KNOWN_CARDS[card_key]
    for row in COMPLETE:
        if row["card"] != card_key or row["route"] != physics["route"]:
            continue
        fit = price(row["cells"], card=ALIAS[card_key], **physics)
        # The MPAS door prices the GFS recipe (an experiment profile) with the card's legacy row, not a compact row.
        door = (card_fit.admission_required_mib(profile, row["cells"], 55, physics["suite"], qualified=False)
                if physics["route"] == "mpas" else arwen_door_mib(row["cells"], card_key, "fixed"))
        assert fit["required_free_mib"] >= door - 1.0, row["id"]
        assert fit["forecast_admission_mib"] == pytest.approx(door, abs=1.0), row["id"]


@pytest.mark.parametrize("card", ["rtx-5090", "rtx-5070-ti", "rtx-4090"])
@pytest.mark.parametrize("physics", [AEROSOL, ARWEN], ids=["mpas-aerosol", "arwen"])
def test_more_cells_never_cost_less(card, physics):
    # The measured floor (the door's own ask can step where its compact row's measured range starts).
    last = 0.0
    for cells in range(10000, 300001, 5000):
        fit = price(cells, card=card, **physics)
        if "fixed_step_runs" not in fit:
            continue
        now = fit["fixed_step_runs"]["floor"]["floor_mib"]
        assert now >= last - 1e-6, cells
        assert fit["required_free_mib"] >= now - 1e-6, cells
        last = now


def test_the_gfs_recipe_on_small_cards_is_priced_from_its_runs():
    # The old curve asked 23,720 MiB of a 32 GB card at 14,088 cells and 13,154 MiB of a 16 GB card at 56,610.
    # The 16 GB card's price at 56,610 cells is the door's own ask there (11,335 MiB, the legacy row it prices the
    # recipe with), over 1.1 x its run (6,894 MiB).
    for card, cells, old, under in (("rtx-5090", 14088, 23719.7, 0.4), ("rtx-5070-ti", 56610, 13154.0, 0.9)):
        fit = price(cells, card=card)
        assert fit["required_free_mib"] < old * under
        assert fit["required_free_mib"] == pytest.approx(fit["forecast_admission_mib"], abs=0.5)
        # The curve price the fixed-step runs replace, kept in the receipt: 23,720 MiB on 0.7.0's rows; the plain
        # suite's measured AR + core runs on a 96 GB card (ask E8, 301,378 cells) move the profile's measured excess
        # over it by about 1 %.
        assert fit["fixed_step_runs"]["curve_price"]["required_free_mib"] == pytest.approx(old, rel=0.02)
        assert fit["fits"]


@pytest.mark.parametrize("cells", [14088, 56610, 180986, 227090])
def test_elsewhere_the_curve_price_stands(cells):
    # A card larger than every run's, the plain suite, another suite, another level count, strict numerics, active
    # LTS and several cards keep the price they had (no measured fixed-step run of their own here).
    for card, physics in (("rtx-pro-6000", AEROSOL), ("rtx-pro-6000", ARWEN),
                          ("rtx-5090", dict(AEROSOL, profile=None)), ("rtx-5090", dict(ARWEN, suite="tempo_edmf"))):
        assert "fixed_step_runs" not in price(cells, card=card, **physics)
    deep = dict(card=mesh_point.resolve_card("rtx-5090"), levels=127, dt_seconds=225.0, hours=1, **AEROSOL)
    assert "fixed_step_runs" not in card_fit.predict(cells, **deep)
    assert "fixed_step_runs" not in price(cells, lts="active")
    assert "fixed_step_runs" not in card_fit.predict(cells, card=mesh_point.resolve_card("rtx-5090"), levels=55,
                                                     dt_seconds=225.0, hours=1, cards=2, **ARWEN)


def test_strict_numerics_keeps_the_curve_price(monkeypatch):
    from woof.hex import numerics
    monkeypatch.setattr(numerics, "_mode", "strict")
    assert "fixed_step_runs" not in price(14088)
    assert card_fit.door_run_floor_mib(14090, route="arwen", suite="arwen_mpas_column", levels=55,
                                       capacity_mib=32149.8, fullstep_lts="fixed") is None


def test_the_door_mode_and_an_unmoded_verdict():
    from types import SimpleNamespace
    mode = forecast_door.door_run_mode
    assert mode(SimpleNamespace(local_timestep=False, fullstep_local_timestep=False)) == "fixed"
    assert mode(SimpleNamespace(local_timestep=False, fullstep_local_timestep=True, fullstep_lts_mode="shadow")) == "shadow"
    assert mode(SimpleNamespace(local_timestep=False, fullstep_local_timestep=True, fullstep_lts_mode=None)) == "shadow"
    assert mode(SimpleNamespace(local_timestep=False, fullstep_local_timestep=True, fullstep_lts_mode="active")) == "active"
    assert mode(SimpleNamespace(local_timestep=True, fullstep_local_timestep=False)) is None
    # Callers that name no mode (same-host ranks, co-tenancy) are priced as before.
    profile = device_admission.KNOWN_CARDS["32gib-170sm"]
    total = int(TOTAL_MIB["32gib-170sm"] * MIB)
    kw = dict(mesh="m", cells=14090, free_bytes=total, total_bytes=total, headroom_bytes=None, registry={},
              model=device_admission.model_for_card(profile, "global"), suite="tempo_edmf")
    assert forecast_door.admission_verdict(**kw) == forecast_door.admission_verdict(**kw, run_mode=None)
    # tempo_edmf has no graded-globe run: its own runs price it, unchanged.
    assert forecast_door.admission_verdict(**kw, run_mode="fixed").required_bytes == \
        forecast_door.admission_verdict(**kw).required_bytes


def test_a_refused_door_names_the_runs():
    profile = device_admission.KNOWN_CARDS["16gib-70sm"]
    total = int(TOTAL_MIB["16gib-70sm"] * MIB)
    verdict = forecast_door.admission_verdict(
        mesh="m", cells=14090, free_bytes=4000 * MIB, total_bytes=total, headroom_bytes=None, registry={},
        model=device_admission.model_for_card(profile, "global"), suite="arwen_mpas_column", run_mode="fixed")
    assert not verdict.admitted
    with pytest.raises(forecast_door.ForecastDoorRefusal, match=r"14,090 cells"):
        forecast_door.require_admitted(verdict)
