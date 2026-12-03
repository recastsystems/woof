"""The history replay bench's time budget (hex history speed T9): it fails on a deflate miss or orphan (the deflate
store collapse of the 16-card 15 km L127 run, 26 Nov 2026) and on a writer span over its budget.

The verdict rules are checked everywhere; the cases themselves run only on the host that holds their data (the RTX 5070 Ti host:
the 60 km stand-in; the RTX 5090 host: the real 15 km frame, with WOOF_HEX_BENCH_15KM=1) and are skipped elsewhere with the
plain reason."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "tools" / "bench" / "history_replay"
# Loaded by path, never through sys.path. THE BREAKAGE THIS PREVENTS (hex 0.7.0 rehearsal hand-070j, HX4): the bench
# folder on sys.path put its replay.py ahead of the tests' replay package, so test_native_physics_oracle and
# test_rrfs_native_oracle stopped the whole G0 collection with "'replay' is not a package".
_SPEC = importlib.util.spec_from_file_location("hex_history_replay_budget", BENCH / "budget.py")
budget = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(budget)


def _row(**overrides):
    row = {"deflate": {"engaged": True, "chunks": 136, "hits": 136, "misses": 1, "unused": 0},
           "check": {"values_identical": True}, "writer_span_seconds": 3.0, "handover_to_durable_seconds": 40.0}
    for key, value in overrides.items():
        if key == "deflate":
            row["deflate"] = {**row["deflate"], **value}
        else:
            row[key] = value
    return row


TABLE = {"standin60": {"metric": "writer_span_seconds", "measured": 2.0, "cap": None},
         "real15-deflate": {"metric": "handover_to_durable_seconds", "measured": 50.0, "cap": 60},
         "real15-deflate-fast": {"metric": "handover_to_durable_seconds", "provisional": None,
                                       "measured": None, "cap": 30}}


def test_budgets_are_the_folds_numbers_times_one_and_a_half_under_the_targets():
    assert budget.budget_seconds("standin60", TABLE) == 3.0
    assert budget.budget_seconds("real15-deflate", TABLE) == 60.0      # 75 capped at T1
    assert budget.budget_seconds("real15-deflate-fast", TABLE) == 30.0  # nothing measured: the cap
    shipped = budget.budgets()
    assert budget.budget_seconds("real15-deflate", shipped) <= 60
    assert budget.budget_seconds("real15-deflate-fast", shipped) <= 30


def test_a_row_inside_its_budget_passes():
    assert budget.verdict("standin60", _row(), TABLE) == []
    # refl10cm_max is computed in the writer and is never precomputed: a miss outside the chunks is not a collapse.
    assert budget.verdict("standin60", _row(deflate={"misses": 1}), TABLE) == []


def test_the_store_collapse_fails_by_name():
    failures = budget.verdict("real15-deflate", _row(deflate={"chunks": 707, "hits": 188, "unused": 14}), TABLE)
    assert any("519 of 707 chunks missed" in line for line in failures)
    assert any("14 precomputed chunks were never claimed" in line for line in failures)


def test_a_span_over_budget_fails_and_names_both_numbers():
    failures = budget.verdict("standin60", _row(writer_span_seconds=4.2), TABLE)
    assert failures == ["standin60: writer_span_seconds 4.20 s is over its budget 3.00 s"]
    assert budget.verdict("real15-deflate", _row(handover_to_durable_seconds=551.4), TABLE)


def test_a_deflate_that_did_not_engage_or_wrote_other_values_fails():
    assert budget.verdict("standin60", _row(deflate={"engaged": False, "why_not": "not built"}), TABLE)
    assert budget.verdict("standin60", _row(check={"values_identical": False}), TABLE)


@pytest.mark.parametrize("case", sorted(budget.CASES))
def test_the_bench_case_is_inside_its_budget(case):
    why = budget.skip_reason(case)
    if why is not None:
        pytest.skip(why)
    row = budget.run_case(case)
    failures = budget.verdict(case, row)
    assert not failures, failures
