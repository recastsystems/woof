"""An ArWen-route plan never asks less card memory than the forecast door asks for its suite (0.7.4 fix)."""
from woof.hex import card_fit, device_admission, mesh_point
from woof.hex.mpasphys.rank_ledger import largest_rank


def test_a_one_card_gfs_v17_plan_asks_at_least_what_the_door_asks():
    # Failing on 0.7.3: a 60 km gfs_v17 plan on one 96 GB card was priced from the route's other suites alone.
    card = mesh_point.resolve_card("rtx-pro-6000")
    for cells in (163842, 194711, 40962):
        fit = card_fit.predict(cells, card=card, levels=55, dt_seconds=360, hours=1, cards=1, suite="gfs_v17")
        # the door prices on the card it runs on (forecast_door passes its model's card)
        door = device_admission.arwen_suite_floor_bytes(cells, 55, "gfs_v17",
                                                        card=mesh_point.admission_profile(card["admission_card"])
                                                        ) / device_admission.MIB
        assert fit["required_free_mib"] >= door - 1e-3, (cells, fit["required_free_mib"], door)


def test_a_several_card_gfs_v17_plan_asks_the_largest_ranks_door_price():
    card = mesh_point.resolve_card("rtx-pro-6000")
    for cells, cards in ((655362, 2), (2621442, 4), (163842, 2)):
        fit = card_fit.predict(cells, card=card, levels=55, dt_seconds=180, hours=1, cards=cards, suite="gfs_v17")
        local = largest_rank(cells, cards)["local_cells"]
        door = device_admission.arwen_shared_card_floor_bytes(
            [local], 55, "gfs_v17", card=mesh_point.admission_profile(card["admission_card"])) / device_admission.MIB
        assert fit["required_free_mib"] >= door - 1e-3, (cells, cards, fit["required_free_mib"], door)
