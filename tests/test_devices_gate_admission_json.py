"""`woof check CONFIG --devices N --json` carries each card's admission in machine-readable form.

THE BREAKAGE THIS PREVENTS (WOOF, 11 Dec 2026): the site's area-run planner places a WOOF-ArWen domain or a nested tree on
1, 2, 4 or 8 cards from the engine's own per-card memory prices. gpuwm 3.0.14's JSON report gave each card's required
bytes (and per grid on a tree), but the budget the card was admitted against and the verdict lived only in the verdict
sentence ("card 0: ADMITTED: ... ; budget 94.00 GiB"), so a reader had to parse prose. Each card row now carries
budget_bytes and admission (ADMITTED, REFUSED or UNMEASURED). Fails on gpuwm 3.0.14 (KeyError: 'budget_bytes').
"""
import json

from woof.core.devices_memory import devices_gate

GIB = 1 << 30


def _estimate(tree: bool):
    row = {"card": 0, "ranks": [0], "resident_bytes": 10 * GIB, "seam_bytes": GIB // 4,
           "template_bytes": GIB // 2, "frame_snapshot_bytes": GIB, "total_bytes": 12 * GIB}
    other = dict(row, card=1, ranks=[1], total_bytes=40 * GIB)
    if tree:
        row["grids"] = {1: 4 * GIB, 2: 8 * GIB}
        other["grids"] = {1: 4 * GIB, 2: 36 * GIB}
    return {"cards": [row, other], "host_store_bytes": GIB, "host_staging_bytes": 0, "host_boundary_bytes": 0,
            "host_physics_bytes": 0, "host_bytes": GIB}


def test_each_card_names_its_budget_and_verdict_single_domain_and_tree():
    for tree in (False, True):
        gate = devices_gate(_estimate(tree), budgets={0: 30 * GIB, 1: 30 * GIB})
        cards = json.loads(json.dumps(gate["devices"]))["cards"]
        assert [c["budget_bytes"] for c in cards] == [30 * GIB, 30 * GIB]
        assert [c["admission"] for c in cards] == ["ADMITTED", "REFUSED"]
        assert gate["refuse"] is True
        if tree:
            assert cards[1]["grids"] == {"1": 4 * GIB, "2": 36 * GIB}


def test_a_card_with_no_measured_budget_says_so():
    gate = devices_gate(_estimate(False), budgets=None)
    assert [c["admission"] for c in gate["devices"]["cards"]] == ["UNMEASURED", "UNMEASURED"]
    assert [c["budget_bytes"] for c in gate["devices"]["cards"]] == [None, None]
