"""The several-card limiter width is chosen before the run from the largest rank and its card's free memory.

THE BREAKAGE THIS PREVENTS (a rented 8-card machine, 26 Nov 2026): tempo_edmf at 15 km (x1.2621442) and 127 levels on eight 96 GB
cards ran out of memory at step 2 with the fixed 7 species a limiter pass, and completed 3 h with 1 a pass set by
hand.  The width now follows the cards (speed_words.choose_limiter_width): today's 7 wherever 7 fits, narrower only
where it does not, one width for every rank, and the door prices each card at that width.
"""
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from woof.hex import speed_words as W
from woof.hex.mpasphys import rank_ledger as rl

MIB = rl.MIB
EMPTY = 96_693 * MIB                    # what an empty 96 GB RTX PRO 6000 reports free
RANK_15KM_8 = (334_953, 1_007_286)      # largest rank of the seed-841 8-way partition of x1.2621442


@pytest.fixture(autouse=True)
def no_words(monkeypatch):
    monkeypatch.delenv(W.LIMITER_BATCH, raising=False)
    monkeypatch.delenv("WOOF_HEX_LIMITER_SPECIES_PER_PASS", raising=False)


def arwen_card(levels, free=EMPTY, margin=None, device=0, species=14):
    def price(width):
        need = rl.arwen_rank_ledger(*RANK_15KM_8, levels, suite="tempo_edmf", species=species,
                                    species_per_pass=width)["required_bytes"]
        return rl.with_margin(need, margin)
    return dict(device=device, free_bytes=free, price=price)


def test_55_levels_keep_todays_seven():
    chosen = W.choose_limiter_width([arwen_card(55, device=d) for d in range(8)], species=14)
    assert chosen["species_per_pass"] == chosen["handed"] == W.LIMITER_BATCH_DEFAULT == 7
    assert chosen["chosen_by"] == "default"
    # the same schedule as before: 14 species in 2 round-E exchanges
    assert -(-14 // W.schedule_species_per_pass(14, chosen["handed"])) == -(-14 // W.schedule_species_per_pass(14))


def test_127_levels_no_width_fits_with_the_margin_so_the_door_refuses_at_one():
    chosen = W.choose_limiter_width([arwen_card(127, device=d) for d in range(8)], species=14)
    assert chosen["species_per_pass"] == 1 and chosen["chosen_by"] == "no width fits"
    assert "even at 1 species a pass" in chosen["why"]


def test_127_levels_with_the_explicit_margin_take_the_widest_width_that_fits():
    need_one = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14,
                                    species_per_pass=1)["required_bytes"]
    margin = rl.override_fraction(need_one, EMPTY)
    assert margin is not None
    chosen = W.choose_limiter_width([arwen_card(127, margin=margin, device=d) for d in range(8)], species=14,
                                    run_margin=margin)
    width = chosen["species_per_pass"]
    assert chosen["chosen_by"] == "memory" and 1 <= width < 7
    card = arwen_card(127, margin=margin)
    assert card["price"](width) <= EMPTY
    wider = [W.pass_width(14, w) for w in range(width + 1, 8) if W.pass_width(14, w) > width]
    assert wider and all(card["price"](w) > EMPTY for w in wider)
    # the width is the one the transport's split really carries
    assert W.pass_width(14, width) == width


def test_a_card_with_room_widens_back_to_seven_and_the_tightest_card_decides():
    roomy = 200 * 1024**3
    assert W.choose_limiter_width([arwen_card(127, free=roomy)], species=14)["species_per_pass"] == 7
    one = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14, species_per_pass=1)
    three = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14, species_per_pass=3)
    tight = rl.with_margin(three["required_bytes"])          # exactly 3 a pass fits this card
    assert rl.with_margin(one["required_bytes"]) < tight
    chosen = W.choose_limiter_width([arwen_card(127, free=roomy, device=0), arwen_card(127, free=tight, device=5)],
                                    species=14)
    assert chosen["species_per_pass"] == 3 and chosen["chosen_by"] == "memory" and "card 5" in chosen["why"]


def test_the_words_still_decide(monkeypatch):
    cards = [arwen_card(127)]
    monkeypatch.setenv("WOOF_HEX_LIMITER_SPECIES_PER_PASS", "3")
    chosen = W.choose_limiter_width(cards, species=14)
    assert (chosen["species_per_pass"], chosen["handed"], chosen["chosen_by"]) == (3, None, "word")
    monkeypatch.delenv("WOOF_HEX_LIMITER_SPECIES_PER_PASS")
    monkeypatch.setenv(W.LIMITER_BATCH, "5")
    assert W.choose_limiter_width([arwen_card(55)], species=14)["species_per_pass"] == 5
    assert W.choose_limiter_width([arwen_card(55)])["species_per_pass"] == 5        # species unknown (MPAS door)
    monkeypatch.setenv(W.LIMITER_BATCH, "0")
    assert W.choose_limiter_width([arwen_card(55)], species=14)["species_per_pass"] == 1


def test_unpriced_cards_and_several_hosts_keep_todays_width():
    unpriced = [dict(device=d, free_bytes=1, price=lambda width: None) for d in range(2)]
    chosen = W.choose_limiter_width(unpriced)
    assert (chosen["species_per_pass"], chosen["handed"], chosen["chosen_by"]) == (7, 7, "default")
    hosts = W.choose_limiter_width([arwen_card(127)], species=14, several_hosts=True)
    assert hosts["handed"] is None and hosts["species_per_pass"] == 7


def test_pass_width_and_the_handed_schedule():
    assert [W.pass_width(14, w) for w in range(1, 8)] == [1, 2, 3, 4, 5, 5, 7]
    assert W.pass_width(6, 7) == 6 and W.pass_width(0, 3) == 1
    assert W.schedule_species_per_pass(14, 3) == 3
    assert W.schedule_species_per_pass(5, 7) == 5
    assert W.schedule_species_per_pass(14, None) == 7
    assert W.handed_width({"limiter": {"handed": 3}}) == 3
    assert W.handed_width({"limiter": {"handed": None}}) is None
    assert W.handed_width(None) is None and W.handed_width({}) is None


def test_the_default_hand_off_is_todays_schedule_for_every_species_count():
    from woof.hex.mpasphys.mpi_v842 import round_sequence
    config = SimpleNamespace(config_dt=60, config_time_integration_order=3, config_number_of_sub_steps=4,
                             config_dynamics_split_steps=3, config_monotonic=True, config_positive_definite=False)
    for species in range(0, 41):
        assert W.schedule_species_per_pass(species, W.LIMITER_BATCH_DEFAULT) == W.schedule_species_per_pass(species)
        if species:
            assert round_sequence(config, species, width=W.LIMITER_BATCH_DEFAULT) == round_sequence(config, species)


def test_every_rank_builds_the_same_round_e_schedule_from_the_handed_width():
    from woof.hex.mpasphys.mpi_v842 import round_sequence
    config = SimpleNamespace(config_dt=60, config_time_integration_order=3, config_number_of_sub_steps=4,
                             config_dynamics_split_steps=3, config_monotonic=True, config_positive_definite=False)
    assert round_sequence(config, 14).count("E") == 2                   # today's 7: two round-E exchanges
    assert round_sequence(config, 14, width=7) == round_sequence(config, 14)
    narrowed = [round_sequence(config, 14, width=3) for _ in range(8)]  # eight ranks, one handed width
    assert all(sequence == narrowed[0] for sequence in narrowed) and narrowed[0].count("E") == 5


def fake_cards(monkeypatch, devices, free):
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda device: nullcontext(),
        runtime=SimpleNamespace(getDeviceCount=lambda: devices,
            memGetInfo=lambda: (free, 97_887 * MIB),
            cudaDevAttrMaxThreadsPerMultiProcessor=39,
            deviceGetAttribute=lambda attribute, device: 1536,
            getDeviceProperties=lambda device: {"major": 12, "minor": 0, "name": b"capacity fixture",
                                                "multiProcessorCount": 188, "totalGlobalMem": 97_887 * MIB})))
    monkeypatch.setitem(sys.modules, "cupy", cp)
    # Named cards are read through NVML before any CUDA context (samehost_admission); fake that reading too.
    monkeypatch.setattr("woof.hex.samehost_admission.cuda_card_memory",
                        lambda cp, devices: {device: (free, 97_887 * MIB) for device in devices})
    monkeypatch.delenv("GPUWM_NO_LOCAL_GPU", raising=False)
    monkeypatch.delenv("WOOF_HEX_NO_LOCAL_GPU", raising=False)


def admit_15km(monkeypatch, tmp_path, levels, margin=None):
    from woof.hex import forecast_door as door
    from woof.hex.drivers import samehost_forecast_v841 as samehost
    from woof.hex.drivers import samehost_rank_group_v841 as group
    monkeypatch.setattr(group, "executor_choice", lambda requested, devices: ("processes", "requested"))
    monkeypatch.setattr(door, "request_configuration", lambda request: "global")
    monkeypatch.setattr("woof.hex.mesh_rows._dimensions", lambda path: {"nVertLevels": levels, "nCells": 2_621_442})
    fake_cards(monkeypatch, 8, EMPTY)
    request = SimpleNamespace(cells=2_621_442, mesh="x1.2621442", model=None, headroom_bytes=None, regional=False,
                              init=tmp_path / "init.nc", physics_backend="no-such-row", physics_suite="tempo_edmf",
                              memory_margin=margin, stochastic=None)
    layout = SimpleNamespace(n_local_cells=RANK_15KM_8[0], n_local_edges=RANK_15KM_8[1])
    options = {"devices": tuple(range(8)), "layouts": [layout] * 8}
    return samehost, request, options, door


def test_the_arwen_door_at_55_levels_admits_at_seven_and_hands_it_to_the_ranks(monkeypatch, tmp_path):
    samehost, request, options, door = admit_15km(monkeypatch, tmp_path, 55)
    verdict = samehost.admit_request(request, {}, options, door)
    assert verdict.admitted
    limiter = options["admission_records"][0]["limiter"]
    assert limiter["species_per_pass"] == 7 and limiter["chosen_by"] == "default"
    assert set(options) == {"devices", "layouts", "memory_floor_by_device", "admission_records"}   # installed()'s keys
    for record in options["admission_records"]:
        assert record["rank_ledger"]["species_per_pass"] == 7 and record["limiter"] is limiter
    assert samehost.limiter_width_of(options["admission_records"]) == 7


def test_the_arwen_door_refuses_15km_l127_on_eight_at_once_and_names_the_width(monkeypatch, tmp_path):
    samehost, request, options, door = admit_15km(monkeypatch, tmp_path, 127)
    with pytest.raises(ValueError, match=r"priced at 1 species a limiter pass.*--memory-margin"):
        samehost.admit_request(request, {}, options, door)


def test_the_arwen_door_admits_15km_l127_on_eight_at_the_width_that_fits(monkeypatch, tmp_path):
    need_one = rl.arwen_rank_ledger(*RANK_15KM_8, 127, suite="tempo_edmf", species=14,
                                    species_per_pass=1)["required_bytes"]
    margin = rl.override_fraction(need_one, EMPTY)
    samehost, request, options, door = admit_15km(monkeypatch, tmp_path, 127, margin=margin)
    verdict = samehost.admit_request(request, {}, options, door)
    width = options["admission_records"][0]["limiter"]["species_per_pass"]
    assert verdict.admitted and 1 <= width < 7
    for record in options["admission_records"]:
        assert record["rank_ledger"]["species_per_pass"] == width
        assert record["required_free_bytes"] <= EMPTY
    assert samehost.limiter_width_of(options["admission_records"]) == width
