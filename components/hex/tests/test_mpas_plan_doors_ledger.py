# SPDX-License-Identifier: Apache-2.0
"""Every front door that states how many cards an MPAS-route globe needs, or its memory per card, reads the rank
ledger (woof.hex.mpasphys.rank_ledger).

THE BREAKAGE THIS PREVENTS (8 x RTX PRO 6000, woof hex 0.6.2, 2026-11-25): the forecast door priced a rank from the
ledger, while the plan door (``card_fit.predict`` with ``cards`` > 1 on the MPAS route) priced it from its own
whole-run rows and said the 24, 15 and 13 km globes need 3, 6 and 7 cards; they ran on 2, 4 and 6.  The global plan's
card count came from a route-blind scheduling row, its lease said "a named MPAS suite route prices its own device
memory", and the ensemble door's ``--cards-per-member auto`` priced a rank at a tenth more than its share (15 km: 5
cards).  CPU only: no card, no network, no partition built.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from woof.hex import card_fit, global_door
from woof.hex.mpasphys import rank_ledger as ledger

MIB = 1024**2
PARTITIONS = json.loads((Path(__file__).with_name("data") / "mpas-real-partitions.v1.json").read_text())["meshes"]
#: What an empty RTX PRO 6000 reported free (cupy, 2026-11-25), and its nameplate.
EMPTY_FREE_MIB, NAMEPLATE_MIB = 96_693, 97_887
PRO_6000 = {"admission_card": "96gib-188sm", "nameplate_mib": NAMEPLATE_MIB}
#: The globes the record measured (cells) and the fewest 96 GB cards they run on, as the forecast door admits them.
GLOBES = {"x1.1024002": (1_024_002, 2), "x1.2621442": (2_621_442, 4), "x1.13km_uniform": (3_485_322, 5)}
#: What the doors that price against a card's nameplate less its reserve (card_fit, the ensemble door) say, by suite.
#: 15 km on 3 cards sits at the edge since the halo-release refit: its rank needs 96,693 MiB on the real partition and
#: 96,951 on the plan's estimate, so a door reading a card as 96,693 MiB free says 4 and one reading more says 3.
#: Unnamed suites take the larger of every general row (convection_permitting's line is the larger there).
#: Every door keeps the one-card door's 10 % over a rank's price (rank_ledger.margin_fraction): 15 km on 3 and 13 km
#: on 4 fill their cards to the top and are admitted only with the explicit --memory-margin.
NAMEPLATE_DOORS = {"mesoscale_reference": {"x1.1024002": 2, "x1.2621442": 4, "x1.13km_uniform": 5},
                   None: {"x1.1024002": 2, "x1.2621442": 4, "x1.13km_uniform": 6}}


def test_the_partition_shape_is_the_fit_of_the_real_partitions():
    assert ledger.fit_partition_shape(PARTITIONS) == ledger.PARTITION_SHAPE


@pytest.mark.parametrize("mesh", sorted(PARTITIONS))
def test_the_estimated_largest_rank_holds_every_real_rank_and_prices_within_a_percent(mesh):
    """No rank of a real partition holds more than the estimate, and the estimate's price is within 1 % of the real
    largest rank's (measured: +0.04 to +0.58 %)."""
    cells = PARTITIONS[mesh]["cells"]
    for count, split in PARTITIONS[mesh]["ranks"].items():
        shape = ledger.largest_rank(cells, int(count))
        ranks = split["partitions"]
        assert shape["local_cells"] >= max(rank["n_local_cells"] for rank in ranks), (mesh, count)
        assert shape["owned_cells"] >= max(rank["n_owned_cells"] for rank in ranks), (mesh, count)
        real = max(ledger.rank_ledger(rank["n_local_cells"], 55, suite="mesoscale_reference",
                                      owned_cells=rank["n_owned_cells"])["required_bytes"] for rank in ranks)
        estimate = ledger.rank_ledger(shape["local_cells"], 55, suite="mesoscale_reference",
                                      owned_cells=shape["owned_cells"])["required_bytes"]
        assert real <= estimate <= real * 1.01, (mesh, count, real, estimate)


@pytest.mark.parametrize("mesh", sorted(GLOBES))
def test_cards_needed_on_empty_96gb_cards_is_where_the_globes_ran(mesh):
    """The record's table (96,693 MiB free): 24 km refused on one card at the default margin and admitted on 2;
    15 km on 4 (the plan's estimated rank is 0.4 % above the real 3-card partition the forecast door admits);
    13 km on 4 since the halo-release refit (6 before).  One card is the one-card curve, not the ledger."""
    from woof.hex import device_admission

    cells, expected = GLOBES[mesh]
    answer = ledger.cards_needed(cells, 55, "mesoscale_reference", EMPTY_FREE_MIB * MIB)
    assert answer["cards"] == expected
    one = answer["by_cards"][0]
    assert one["priced_by"].startswith("one-card curve") and not one["fits"]
    assert one["required_bytes"] == device_admission.route_required_free_bytes(
        cells, device_admission.model_for_card(None, "global", levels=55), route="mpas", suite="mesoscale_reference")
    assert [row["fits"] for row in answer["by_cards"]][: expected] == [False] * (expected - 1) + [True]
    for row in answer["by_cards"][1:]:
        assert row["priced_by"] == "rank ledger"
        assert row["required_bytes"] == ledger.rank_ledger(row["local_cells"], 55, suite="mesoscale_reference",
                                                           owned_cells=row["owned_cells"])["required_bytes"]


def test_cards_needed_takes_the_freest_cards_of_a_host():
    # Two busy cards and four empty ones: 15 km fits the four empty ones.
    free = [20_000 * MIB, 30_000 * MIB] + [EMPTY_FREE_MIB * MIB] * 4
    assert ledger.cards_needed(2_621_442, 55, "mesoscale_reference", free)["cards"] == 4
    assert ledger.cards_needed(2_621_442, 55, "mesoscale_reference", free[:5])["cards"] is None


@pytest.mark.parametrize("suite", [None, "mesoscale_reference"])
@pytest.mark.parametrize("mesh", sorted(GLOBES))
def test_the_plan_door_card_fit_reads_the_ledger(mesh, suite):
    """card_fit.by_card_count on RTX PRO 6000 cards: 2, 4 and 6 (it said 3, 6 and 7), each count's required free
    memory the ledger's required bytes at the estimated largest rank: exactly, where the suite has no several-card
    whole run of its own (mesoscale_reference); never under it where it has (convection_permitting's zoom globes
    hold the price up to what they were measured holding, at and past their rank sizes)."""
    cells, _ = GLOBES[mesh]
    expected = NAMEPLATE_DOORS[suite][mesh]
    fit = card_fit.by_card_count(cells, card=PRO_6000, levels=55, dt_seconds=120.0, hours=6.0, suite=suite)
    assert fit["fewest_cards_that_fit"] == expected
    named = suite or card_fit.run_physics(None, None)[1]
    for row in fit["by_cards"][1:]:
        shape = ledger.largest_rank(cells, row["cards"])
        priced = ledger.rank_ledger(shape["local_cells"], 55, suite=named, owned_cells=shape["owned_cells"])
        door = round(ledger.with_margin(priced["required_bytes"]) / MIB, 3)
        comfortable = round(priced["comfortable_bytes"] / MIB, 3)
        if suite == "mesoscale_reference":
            assert (row["required_free_mib"], row["predicted_peak_mib"]) == (door, comfortable)
        else:
            assert row["required_free_mib"] >= door and row["predicted_peak_mib"] >= comfortable
        assert row["fits"] == (row["cards"] >= expected)


def test_the_plan_door_moves_with_the_ledger(monkeypatch):
    """Refit the ledger and the plan door's price moves with it: it reads the rows, it holds no copy."""
    original = ledger.table()
    doubled = json.loads(json.dumps(original))
    for row in doubled["rows"]:
        for term in row["terms"]:
            term["bytes"] = 2 * float(term["bytes"])
    before = card_fit.predict(2_621_442, card=PRO_6000, levels=55, dt_seconds=90.0, hours=6.0,
                              suite="mesoscale_reference", cards=4)["required_free_mib"]
    monkeypatch.setattr(ledger, "table", lambda: doubled)
    after = card_fit.predict(2_621_442, card=PRO_6000, levels=55, dt_seconds=90.0, hours=6.0,
                             suite="mesoscale_reference", cards=4)
    assert after["required_free_mib"] == pytest.approx(2 * before, rel=1e-6) and not after["fits"]
    # 24 km at twice every term: 3 cards, not 2 (one card stays the one-card curve, which refuses it either way).
    assert ledger.cards_needed(1_024_002, 55, "mesoscale_reference", EMPTY_FREE_MIB * MIB)["cards"] == 3


def _host(monkeypatch, cards=8, free_mib=EMPTY_FREE_MIB):
    monkeypatch.setattr(global_door, "_visible_cards", lambda: [NAMEPLATE_MIB * MIB] * cards)
    monkeypatch.setattr(global_door, "_visible_card_free", lambda: [free_mib * MIB] * cards)


@pytest.mark.parametrize("mesh", sorted(GLOBES))
def test_the_global_plan_card_estimate_on_the_mpas_suite_route_is_the_ledger(monkeypatch, mesh):
    cells, expected = GLOBES[mesh]
    _host(monkeypatch)
    estimate = global_door.card_estimate(cells, None, suite="mesoscale_reference", levels=55)
    # The fewest cards that hold it are what the ledger says; the run takes the eight that pay for themselves
    # (at least 65,536 columns each, woof.hex.card_choice), and the plan names them for the forecast door.
    assert estimate["mpas"]["cards_needed"] == expected
    assert estimate["selected_cards"] == 8 and estimate["devices"] == "0,1,2,3,4,5,6,7"
    assert estimate["card_free_mib"] == [EMPTY_FREE_MIB] * 8
    rows = {row["cards"]: row for row in estimate["mpas"]["by_cards"]}
    assert not rows[expected - 1]["fits"] and rows[expected]["fits"]
    # The ArWen route keeps the forecast door's scheduling row.
    assert global_door.card_estimate(cells, None)["row"] == "large-capacity-memory"


def test_the_global_plan_of_the_15km_row_takes_the_cards_and_leases_the_ledger(tmp_path, monkeypatch):
    """``woof hex global --row global-15km --stage plan`` on a host of eight empty 96 GB cards: four hold the hex
    default suite on the MPAS route, eight step it faster, and the lease is the largest rank's comfortable size."""
    from woof.hex.cli import build_parser

    _host(monkeypatch)

    def parse():
        return build_parser().parse_args(["global", "--row", "global-15km", "--cycle", "2026-10-11T12",
                                          "--work-dir", str(tmp_path / "run"), "--cache-dir", str(tmp_path / "cache"),
                                          "--stage", "plan"])
    # 0.7.5: a plain global run from a GFS start runs gfs_v17, whose default state needs eight 96 GB cards at 15 km
    # (docs/gfs-v17.md, "Choose a mesh and cards")
    assert global_door.plan(parse())["cards"]["selected_cards"] == 8
    # the mesh's own default suite, which a source with no gfs_v17 start keeps
    monkeypatch.setattr(global_door, "global_default_suite", lambda *a, **k: None)
    value = global_door.plan(parse())
    suite = value["physics"]["suite"]
    assert value["cards"]["mpas"]["cards_needed"] == 4 and value["cards"]["selected_cards"] == 8
    argv = value["commands"]["forecast"]
    assert argv[argv.index("--samehost-devices") + 1] == "0,1,2,3,4,5,6,7"
    lease = value["cards"]["lease"]
    shape = ledger.largest_rank(2_621_442, 8)
    priced = ledger.rank_ledger(shape["local_cells"], 55, suite=suite, owned_cells=shape["owned_cells"])
    assert lease["vram_mib_per_card"] == math.ceil(priced["comfortable_bytes"] / MIB)
    assert lease["required_mib_per_card"] == math.ceil(priced["required_bytes"] / MIB)


@pytest.mark.parametrize("mesh", sorted(GLOBES))
def test_the_lease_of_a_named_mpas_suite_is_the_ledgers_comfortable_size(tmp_path, mesh):
    cells, cards = GLOBES[mesh]
    lease = global_door.lease_estimate(tmp_path / "not-built.grid.nc", cells, cards, 55, "mesoscale_reference")
    shape = ledger.largest_rank(cells, cards)
    priced = ledger.rank_ledger(shape["local_cells"], 55, suite="mesoscale_reference",
                                owned_cells=shape["owned_cells"])
    assert lease["vram_mib_per_card"] == math.ceil(priced["comfortable_bytes"] / MIB)
    assert "comfortable" in lease["basis"]


@pytest.mark.parametrize("mesh", sorted(GLOBES))
def test_the_ensemble_doors_cards_per_member_reads_the_ledger(mesh):
    from types import SimpleNamespace
    from woof.hex import global_ensemble

    cells, expected = GLOBES[mesh]
    card = {"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "total": NAMEPLATE_MIB * MIB,
            "free": EMPTY_FREE_MIB * MIB, "sms": 188, "threads": 1536}
    value = {"mesh": {"cells": cells},
             "commands": {"forecast": ["forecast", "--mesh", mesh, "--physics-suite=mesoscale_reference"]}}
    args = SimpleNamespace(cards_per_member="auto", members_per_card="auto", devices=None)
    assert global_ensemble.cards_per_member(value, args, [dict(card) for _ in range(8)]) ==         NAMEPLATE_DOORS["mesoscale_reference"][mesh]
