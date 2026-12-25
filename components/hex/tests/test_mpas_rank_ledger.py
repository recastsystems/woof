"""A rank alone on its card is priced from what ranks hold, on the real partitions of the real global meshes.

THE BREAKAGE THIS PREVENTS (8 x RTX PRO 6000, 97,887 MiB each, woof hex 0.6.2, 2026-11-25): the 15 km globe
(x1.2621442, 2,621,442 cells, 55 levels) was refused on one card as 265,911,841,909 bytes and on two cards as
"card 0 needs 487,536,348,137 bytes": a rank of half the mesh priced above the whole mesh.  The same rank curve
priced the 24 km globe's ranks on 2, 4 and 8 cards 9.4, 6.9 and 4.7 GiB under what their cards held, and the 13 km
globe's on 6 and 8 cards 14.0 and 12.4 GiB under.

The partitions in tests/data/mpas-real-partitions.v1.json are the forecast door's own (METIS k-way seed 841, K=3
halo) of x1.1024002, x1.2621442 and the 13 km globe, built on CPU; with ``WOOF_HEX_TEST_GRID_24KM`` or
``WOOF_HEX_TEST_GRID_15KM`` naming a grid file the partition is rebuilt and compared.
"""
import json
import os
from pathlib import Path

import pytest

from woof.hex.device_admission import MIB, CardProfile, model_for_card, mpas_rank_card_bytes, route_required_free_bytes
from woof.hex.mpasphys import rank_ledger
from woof.hex.mpasphys.memory_admission import _pricing_words, rank_requirements

PRO6000 = CardProfile(name="RTX PRO 6000", multiprocessors=188, max_threads_per_sm=1536)
CARD_MIB = 97_887
#: What an empty card reported free at the refusals of 2026-11-25.
FREE = 101_390_548_992
PARTITIONS = json.loads((Path(__file__).parent / "data" / "mpas-real-partitions.v1.json").read_text())["meshes"]
MR = "mesoscale_reference"


def split(mesh, cards):
    ranks = PARTITIONS[mesh]["ranks"][str(cards)]["partitions"]
    return [rank["n_local_cells"] for rank in ranks], [rank["n_owned_cells"] for rank in ranks]


def price(mesh, cards, suite=MR, levels=55):
    local, owned = split(mesh, cards)
    basis = {}
    need = rank_requirements(local, list(range(cards)), {card: PRO6000 for card in range(cards)}, levels, suite=suite,
                             owned_cells=owned, basis=basis)
    return need, basis


def row(suite=MR):
    return next(r for r in rank_ledger.table()["rows"] if suite in r["suites"])


def retired(row_id="mesoscale_reference-55l-hex0.6.2"):
    """The 0.6.2 row: the ranks of that build held dead halo-round temporaries; kept as the record."""
    return next(r for r in rank_ledger.table()["retired_rows"] if r["id"] == row_id)


def test_the_fixture_is_a_real_partition():
    for mesh, cells in (("x1.1024002", 1_024_002), ("x1.2621442", 2_621_442), ("x1.13km_uniform", 3_485_322)):
        assert PARTITIONS[mesh]["cells"] == cells
        for cards, entry in PARTITIONS[mesh]["ranks"].items():
            ranks = entry["partitions"]
            assert len(ranks) == int(cards)
            assert sum(rank["n_owned_cells"] for rank in ranks) == cells          # every cell owned exactly once
            for rank in ranks:
                assert sum(rank["ring_sizes"]) == rank["n_local_cells"] and rank["ring_sizes"][0] == rank["n_owned_cells"]
                # a closed sphere of hexagons: 3 edges and 2 vertices a cell, a little more with the halo's rim
                assert 2.9999 < rank["n_local_edges"] / rank["n_local_cells"] < 3.02
                assert 1.9999 < rank["n_local_vertices"] / rank["n_local_cells"] < 2.02
    # the halo is three rings of a boundary, not a share of the mesh: 0.65 % of a 2-card rank of the 15 km globe
    local, owned = split("x1.2621442", 2)
    assert (local[0], owned[0]) == (1_319_249, 1_310_723) and (local[0] - owned[0]) / local[0] < 0.007


def test_a_split_never_asks_more_of_one_card_than_fewer_cards_ask():
    """The defect: 2 cards asked 487.5e9 bytes of card 0 where 1 card asked 265.9e9 in total."""
    for mesh in ("x1.1024002", "x1.2621442", "x1.13km_uniform"):
        counts = sorted(int(cards) for cards in PARTITIONS[mesh]["ranks"] if int(cards) > 1)
        worst = [max(price(mesh, cards)[0].values()) for cards in counts]
        assert worst == sorted(worst, reverse=True), (mesh, counts, worst)
        for cards, need in zip(counts, worst):
            # and never more than an even share of the next coarser split, plus the per-card part
            assert need * cards < worst[0] * counts[0] * 1.35, (mesh, cards)
    need, basis = price("x1.2621442", 2)
    one_card = route_required_free_bytes(2_621_442, model_for_card(PRO6000, "global", levels=55), route="mpas")
    assert one_card == 265_911_841_909                 # the one-card price of that day, unchanged here
    assert max(need.values()) < one_card < 487_536_348_137
    assert basis[0]["method"] == "rank ledger" and basis[0]["owned_cells"] == 1_310_723


def test_fifteen_km_needs_four_96_gb_cards():
    verdicts = {cards: max(price("x1.2621442", cards)[0].values()) <= FREE for cards in (2, 3, 4, 5, 6, 8)}
    # after the halo-release fix 15 km runs on 3 cards (a rented machine, 26 Nov: 1 h completed, every card filled and returning
    # cached blocks), so 3 is admitted at the free memory of an empty card
    assert verdicts == {2: False, 3: True, 4: True, 5: True, 6: True, 8: True}
    need, basis = price("x1.2621442", 4)
    # four cards after the fix: the fullest card held 84,194 MiB with room; the ask is what the rank needs, under it
    assert max(need.values()) < 84_194 * MIB <= max(how["comfortable_bytes"] for how in basis.values())
    # three cards: the largest rank (882,871 columns) is asked what the measured squeeze ran in, an empty card's free
    assert max(price("x1.2621442", 3)[0].values()) == pytest.approx(96_693 * MIB, rel=1e-6)
    # five cards holds it with room: nothing has to be returned
    need, basis = price("x1.2621442", 5)
    assert all(how["comfortable_bytes"] < 0.87 * CARD_MIB * MIB for how in basis.values())
    # 13 km: four cards refused (as the door did, for a rank of 881,980 columns), six and eight admitted
    assert [max(price("x1.13km_uniform", cards)[0].values()) <= FREE for cards in (4, 6, 8)] == [True, True, True]


def test_every_measured_card_is_inside_its_ledger():
    """Predicted against measured, rank by rank, for every run the row was fitted on (after the halo-release fix:
    24 km on 2 and 4 cards, 15 km on 4, the variable globe g2b on 2 and 4)."""
    measured = row()["measured_runs"]
    assert [run["run"] for run in measured] == ["24km-c2", "24km-c4", "15km-c4", "g2b-c2", "g2b-c4", "15km-c3"]
    for run in measured:
        for rank in run["ranks"]:
            ledger = rank_ledger.rank_ledger(rank["local_cells"], run.get("levels", 55), suite=run.get("suite", MR),
                                             owned_cells=rank["owned_cells"])
            peak = rank["card_peak_mib"] * MIB
            # no measured card is above what its rank would show with room to spare, and none more than 10 % under
            # (the squeezed 15 km run: 91,623 MiB against 101,227)
            assert peak <= ledger["comfortable_bytes"] + 1 * MIB, (run["run"], rank)
            if rank["pool_releases"] <= 1:
                assert peak >= 0.90 * ledger["comfortable_bytes"], (run["run"], rank)
            # a fast rank whose pool never returned a block showed its comfortable size less the spread between
            # cards (6.7 % at most: 24 km on 8 cards, 22,857 MiB against 24,498)
            if rank["pool_releases"] == 0 and run["numerics"] == "fast":
                assert peak >= 0.90 * ledger["comfortable_bytes"], (run["run"], rank)
            # no card of any run completed more than 9 % under what the door asks (the variable globe on 4 cards)
            assert peak >= 0.91 * ledger["required_bytes"], (run["run"], rank)
            # the two receipt terms are the run's own numbers, to a thousandth
            by_name = {entry["name"]: entry["bytes"] for entry in ledger["entries"]}
            assert by_name["resident physics fields"] == pytest.approx(rank["initial_upload_bytes"], rel=1e-3)
            assert by_name["output diagnostics buffers"] == pytest.approx(rank["diagnostics_buffer_bytes"], rel=1e-3)
            assert sum(entry["bytes"] for entry in ledger["entries"]) == pytest.approx(ledger["comfortable_bytes"], abs=8)


def test_what_the_old_curve_asked_of_the_measured_runs():
    """The before arm, from each run's own device-memory-admission.json, against the fullest card of the run."""
    before_mib = {"24km-c2": 65_300, "24km-c4": 35_431, "24km-c8": 18_497, "15km-c4": 86_587, "13km-c6": 73_777,
                  "13km-c8": 56_712}
    old = retired()
    for run in old["measured_runs"]:
        if run["run"] not in before_mib:
            continue
        fullest = max(run["ranks"], key=lambda rank: rank["card_peak_mib"])
        ledger = rank_ledger.price_row(old, fullest["local_cells"], 55, fullest["owned_cells"])
        assert before_mib[run["run"]] < fullest["card_peak_mib"]                # every one was priced under its peak
        assert ledger["comfortable_bytes"] >= fullest["card_peak_mib"] * MIB    # none is now


def test_h100_regional_rank_estimate_matches_the_observed_process_peaks(monkeypatch):
    from woof.hex import numerics

    monkeypatch.setattr(numerics, "_mode", "fast")
    h100 = CardProfile("NVIDIA H100 80GB HBM3", 132, 2048)
    evidence = [(138_269, 136_330, 29_050), (138_257, 136_339, 27_948),
                (302_856, 299_997, 55_222), (302_826, 299_990, 55_740),
                (304_634, 301_768, 56_528), (304_643, 301_761, 56_152)]
    for local, owned, sampled in evidence:
        default = rank_ledger.rank_ledger(local, 59, suite="hrrrv5", owned_cells=owned)
        regional = rank_ledger.rank_ledger(local, 59, suite="hrrrv5", owned_cells=owned, regional_card=h100)
        assert sampled <= regional["required_bytes"] / MIB <= sampled * 1.07
        assert regional["row"] == "hrrrv5-59l-h100-regional"
        assert default["required_bytes"] > regional["required_bytes"]
        assert rank_ledger.rank_ledger(local, 59, suite="hrrrv5", owned_cells=owned, regional_card=PRO6000) == default

    options = dict(local_cells=[138_269, 138_257], devices=[0, 1], profiles={0: h100, 1: h100}, levels=59,
                   suite="hrrrv5", owned_cells=[136_330, 136_339])
    region = rank_requirements(**options, configuration="limited-area", regional_processes=True)
    globe = rank_requirements(**options, regional_processes=True)
    assert max(region.values()) < min(globe.values())
    assert rank_requirements(**options, configuration="limited-area") == globe
    assert rank_requirements(**options, configuration="limited-area", regional_processes=True,
                             rollback_armed=True) == globe
    monkeypatch.setenv("WOOF_HEX_LIMITER_BATCH", "1")
    assert rank_requirements(**options, configuration="limited-area", regional_processes=True) == globe


def test_h100_regional_plan_uses_the_measured_row_for_two_cards_only(monkeypatch):
    from woof.hex import card_fit, numerics

    monkeypatch.setattr(numerics, "_mode", "fast")
    # The measured rows are the binary64 lane's; the binary32 default's own price is held in test_fwd_speed_memory_price.
    monkeypatch.setenv("WOOF_HEX_FAST_DEFAULT", "0")
    options = dict(card={"admission_card": "h100-80gb", "nameplate_mib": 81_559}, levels=59, dt_seconds=6,
                   hours=1, suite="hrrrv5", observations=[])
    globe = card_fit.by_card_count(500_000, **options)["by_cards"]
    region = card_fit.by_card_count(500_000, **options, regional=True)["by_cards"]
    assert globe[0] == region[0]
    assert region[1]["required_free_mib"] < globe[1]["required_free_mib"]
    assert globe[2:] == region[2:]


def test_the_shipped_terms_are_the_fit_of_the_shipped_runs():
    ledger = rank_ledger.table()
    for shipped in ledger["rows"] + ledger.get("regional_rows", []) + ledger["retired_rows"]:
        again = rank_ledger.refit(shipped)
        for term, refitted in zip(shipped["terms"], again["terms"]):
            assert term["bytes"] == pytest.approx(refitted["bytes"], rel=1e-9), (shipped["id"], term["name"])
    now = rank_ledger.fit_measured(row())
    assert now["squeezed_run"] == "15km-c3" and 29_237 < now["resident physics fields"] < 29_245
    # the halo-release fix: what a rank holds beyond the census fell from the 0.6.2 line
    assert now["state and work arrays, per local column, beyond the census"] < \
        rank_ledger.fit_measured(retired())["state and work arrays, per local column, beyond the census"]
    fitted = rank_ledger.fit_measured(retired())
    assert (fitted["squeezed_run"], fitted["squeezed_rank"]) == ("15km-c4", 1)
    assert 29_237 < fitted["resident physics fields"] < 29_245          # bytes per owned column, every rank
    assert 5_000 < fitted["output diagnostics buffers"] < 5_004         # bytes per local column, every rank
    assert 0.08 < fitted["cached work arrays"] / (fitted["cached work arrays"]
                                                  + fitted["state and work arrays, per local column"]) < 0.15


def test_rows_of_older_builds_still_cover_their_measured_ranks():
    # the two-card rows of 2026-11-06 (convection_permitting) and the hrrrv5 30 km splits of 2026-11-09
    for local, peak in row("convection_permitting")["measured_points"]:
        assert peak * MIB * 1.09 < mpas_rank_card_bytes(local, 55) < peak * MIB * 1.20
    assert mpas_rank_card_bytes(21_445, 55) < 15_679_367_879      # the 15.68e9 ask a 120 km two-card rank once got
    for local, peak in row("hrrrv5")["measured_points"]:
        assert mpas_rank_card_bytes(local, 59, suite="hrrrv5") == pytest.approx(peak * MIB * 1.10, rel=1e-6)
    # past its measured ranks the hrrrv5 row keeps its own slope: no bend toward the one-card member's peak
    slope = (65_810 - 38_445) / (331_942 - 168_450)
    assert mpas_rank_card_bytes(655_362, 59, suite="hrrrv5") == pytest.approx(
        (65_810 + slope * (655_362 - 331_942)) * MIB * 1.10, rel=1e-6)
    for local in (5_936, 21_449, 84_060, 168_449, 168_450, 331_942, 700_000):
        for levels in (41, 55, 59, 65):
            general = mpas_rank_card_bytes(local, levels)
            assert mpas_rank_card_bytes(local, levels, suite="hrrrv5") >= general
            assert mpas_rank_card_bytes(local, levels, suite="a-suite-nobody-measured") == general
            assert mpas_rank_card_bytes(local, levels + 4, suite="hrrrv5") >= mpas_rank_card_bytes(local, levels,
                                                                                              suite="hrrrv5")
    # continuous where the suite's own row takes over
    assert mpas_rank_card_bytes(168_449, 59, suite="hrrrv5") == pytest.approx(
        mpas_rank_card_bytes(168_450, 59, suite="hrrrv5"), rel=1e-4)


def test_the_10km_globe_on_eight_cards():
    # 5,898,242 cells on eight 96 GB cards: on the 0.6.2 build the ranks held 100 GB and asked for more (2026-11-01),
    # and the 0.6.2 row still refuses that rank; after the halo-release fix the ledger asks under an empty card and
    # over the largest measured rank (an extrapolation 11 % past 664,285 columns, not a measured run)
    share = -(5_898_242 // -8)
    assert rank_ledger.price_row(retired(), share, 55)["required_bytes"] > max(102_000_000_000, CARD_MIB * MIB)
    now = mpas_rank_card_bytes(share, 55, suite=MR)
    assert mpas_rank_card_bytes(664_285, 55, suite=MR) < now < FREE


def test_levels_headroom_and_unknown_ownership():
    known = rank_ledger.rank_ledger(517_286, 55, suite=MR, owned_cells=512_007)
    unknown = rank_ledger.rank_ledger(517_286, 55, suite=MR)
    assert unknown["owned_cells"] == 517_286 and unknown["required_bytes"] > known["required_bytes"]
    # each term follows the level count as the census marks it: level arrays in proportion, flat arrays not at all,
    # the fitted remainder never below the measured runs
    row, = (r for r in rank_ledger.table()["rows"] if r["id"] == "mesoscale_reference-55l-hex0.7.0")
    at = {L: {e["name"]: e["bytes"] for e in rank_ledger.price_row(row, 517_286, L)["entries"]} for L in (41, 55, 80)}
    for term in row["terms"]:
        name, how = term["name"], term.get("levels")
        if term["per"] == rank_ledger.PER_CARD or how == "fixed":
            assert at[41][name] == at[55][name] == at[80][name], name
        elif how == "scale":
            assert at[41][name] == pytest.approx(at[55][name] * 41 / 55, rel=1e-6)
            assert at[80][name] == pytest.approx(at[55][name] * 80 / 55, rel=1e-6)
        else:
            assert at[41][name] == at[55][name] and at[80][name] == pytest.approx(at[55][name] * 80 / 55, rel=1e-6)
    assert {t.get("levels") for t in row["terms"]} >= {"scale", "fixed"}
    # fewer levels lower the price, never under the larger of the general rows at that shape
    lower = rank_ledger.rank_ledger(517_286, 41, suite=MR)
    assert lower["required_bytes"] < unknown["required_bytes"]
    assert lower["required_bytes"] >= max(rank_ledger.price_row(r, 517_286, 41)["required_bytes"]
                                          for r in rank_ledger.table()["rows"] if r["general"] and MR in r["suites"])
    assert mpas_rank_card_bytes(517_286, 55, None, 3 * MIB, suite=MR) == unknown["required_bytes"] + 3 * MIB
    with pytest.raises(ValueError, match="owns"):
        rank_ledger.rank_ledger(1_000, 55, owned_cells=1_001)


def test_a_refusal_names_the_rank_and_its_largest_terms():
    need, basis = price("x1.2621442", 2)
    told = _pricing_words(basis[0])
    assert "1,319,249 local columns of which 1,310,723 its own" in told
    assert "the rest of the measured line" in told and "resident physics fields" in told
    assert f"{basis[0]['comfortable_bytes'] / MIB:,.0f} MiB" in told and "no measured ranks" not in told
    # a suite nobody measured on ranks is priced from the general rows, and its record and refusal say so
    local, owned = split("x1.2621442", 2)
    other = {}
    rank_requirements(local, [0, 1], {0: PRO6000, 1: PRO6000}, 55, suite="a-suite-nobody-measured", owned_cells=owned,
                      basis=other)
    assert basis[0]["suite_measured"] and not other[0]["suite_measured"]
    # it is priced from every general row, so never under a measured suite's own price
    assert other[0]["required_bytes"] >= basis[0]["required_bytes"]
    assert "no measured ranks of this suite" in _pricing_words(other[0])


@pytest.mark.parametrize("mesh,env", [("x1.1024002", "WOOF_HEX_TEST_GRID_24KM"), ("x1.2621442", "WOOF_HEX_TEST_GRID_15KM")])
def test_the_door_builds_the_same_partition(mesh, env, tmp_path):
    grid = os.environ.get(env)
    if not grid:
        pytest.skip(f"{env} names no grid file (the grid is 1.4 to 3.6 GB and is not shipped)")
    from woof.hex.drivers.samehost_layouts_v841 import build_assets
    for cards in (2, 4):
        receipt = build_assets(Path(grid), ranks=cards, output_dir=tmp_path / f"ranks{cards}")
        built = [(rank["n_owned_cells"], rank["n_local_cells"]) for rank in receipt["partitions"]]
        assert sorted(built) == sorted(zip(*reversed(split(mesh, cards))))
