"""ArWen-route process ranks are priced by the rank ledger, following the init's levels and the suite's species.

THE BREAKAGE THIS PREVENTS (a rented 8-card machine, 26 Nov 2026): tempo_edmf at 15 km and 127 levels on 8 process ranks was admitted
from the one-card whole-mesh row at 55 levels (29,767 MiB) and ran out of memory at step 2 with 7 species a limiter
pass; with one a pass its ranks filled their 96 GB cards (96,676 to 97,186 MiB) and completed.
"""
from types import SimpleNamespace

import pytest

from woof.hex.mpasphys import rank_ledger as rl

EMPTY_CARD = 96_693 * rl.MIB          # what an empty 96 GB RTX PRO 6000 reports free
RANK_15KM_8 = (334_953, 1_007_286)    # largest rank of the seed-841 8-way partition of x1.2621442


def price(local, edges, levels, species=14, width=1, suite="tempo_edmf"):
    return rl.arwen_rank_ledger(local, edges, levels, suite=suite, species=species, species_per_pass=width)


def test_the_measured_ranks_are_on_their_prices():
    row, = rl.arwen_rows()
    for run in row["measured_runs"]:
        got = price(run["local_cells"], run["local_edges"], run["levels"], run["species"], run["species_per_pass"])
        assert got["required_bytes"] == pytest.approx(run["held_mib"] * rl.MIB, rel=1e-6), run["run"]
    again = rl.refit(row)
    assert again["bytes_per_local_column_level"] == pytest.approx(row["bytes_per_local_column_level"], rel=1e-9)
    assert again["per_card_bytes"] == pytest.approx(row["per_card_bytes"], rel=1e-9)


def test_15km_at_127_levels_fits_one_species_a_pass_and_not_seven():
    assert price(*RANK_15KM_8, 127, width=1)["required_bytes"] <= EMPTY_CARD
    assert price(*RANK_15KM_8, 127, width=7)["required_bytes"] > EMPTY_CARD        # it ran out of memory there
    # the same rank at 55 levels is priced far lower: the price follows the init's level count
    assert price(*RANK_15KM_8, 55, width=7)["required_bytes"] < 0.6 * price(*RANK_15KM_8, 127, width=7)["required_bytes"]


def test_the_price_follows_species_and_the_limiter_width():
    six, fourteen = price(*RANK_15KM_8, 127, species=6), price(*RANK_15KM_8, 127, species=14)
    assert fourteen["required_bytes"] - six["required_bytes"] == pytest.approx(
        4 * rl.SPECIES_BLOCK_COPIES * 8 * 127 * RANK_15KM_8[0], rel=1e-9)
    one, three = price(*RANK_15KM_8, 127, width=1), price(*RANK_15KM_8, 127, width=3)
    assert three["required_bytes"] - one["required_bytes"] == 2 * rl.limiter_scratch_bytes(127, *RANK_15KM_8, 1)
    assert {entry["name"].split(":")[0] for entry in one["entries"]} >= {"monotonic limiter scratch", "scalar blocks"}


def test_a_suite_with_no_arwen_row_is_not_priced_here_and_mpas_rows_ignore_it():
    assert price(*RANK_15KM_8, 127, suite="mesoscale_reference") is None
    assert rl.rank_ledger(334_953, 55, suite="tempo_edmf")["row"] != "tempo_edmf-arwen-hex0.7.0"


def test_the_rank_gate_reads_levels_from_the_init_and_prices_each_rank(tmp_path, monkeypatch):
    from woof.hex.drivers import samehost_forecast_v841 as samehost
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nVertLevels": 127, "nCells": 2_621_442})
    request = SimpleNamespace(init=tmp_path / "init.nc", physics_backend="no-such-row", physics_suite="tempo_edmf")
    levels, species, floor = samehost.rank_shape(request, {})
    assert levels == 127 and species is None
    layout = SimpleNamespace(n_local_cells=RANK_15KM_8[0], n_local_edges=RANK_15KM_8[1])
    priced = floor(layout, None)
    assert priced["levels"] == 127 and priced["species"] == 14
    other = SimpleNamespace(init=tmp_path / "init.nc", physics_backend="no-such-row", physics_suite="mesoscale_reference")
    assert samehost.rank_shape(other, {})[2](layout, None) is None
