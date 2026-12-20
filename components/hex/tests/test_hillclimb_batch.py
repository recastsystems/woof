# SPDX-License-Identifier: Apache-2.0
"""Exercise budget, pairing, concurrency, deduplication and failures without launching a forecast."""

import threading

import pytest

from woof.hex.hillclimb import batch as b, bench, tools, trials

CASES = ["c-2025010600", "c-2025062412", "c-2025011912"]
BASE = bench.load_recipe("default")
STEP = BASE.with_options({"mult.qv": 1.05})
OTHER = BASE.with_options({"mult.qc": 1.05})
PLATFORM = {"card": "one"}


@pytest.fixture()
def pool(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_POOL", "fake {name}")
    monkeypatch.delenv("WOOF_HEX_HILLCLIMB_IN_LEASE", raising=False)
    library = {}
    monkeypatch.setattr(b, "_platform", lambda *a: PLATFORM)
    monkeypatch.setattr(trials, "inventory", lambda store: library)
    return library


def test_plan_never_launches_and_skips_duplicates(pool, monkeypatch):
    monkeypatch.setattr(b, "_dispatch", lambda *a: pytest.fail("unapproved forecast"))
    r = tools.call("batch", {"base": "default", "candidates": [STEP.to_json(), STEP.to_json()],
                              "cases": ",".join(CASES), "max_new": 3})
    result = r["structuredContent"]
    assert result["duplicates"] == 1
    assert result["counts"]["planned"] == 3 and result["counts"]["deferred"] == 3
    with pytest.raises(ValueError, match="boolean"):
        b.batch("default", [STEP.to_json()], CASES[0], execute="false")
    with pytest.raises(ValueError, match="duplicate"):
        b.batch("default", [STEP.to_json()], ",".join([CASES[0]] * 2))
    with pytest.raises(ValueError, match="baseline"):
        b.batch("default", ["default"], CASES[0])


def test_two_workers_stop_between_waves_and_resume(pool, monkeypatch):
    gate = threading.Barrier(2, timeout=5)
    calls = []

    def forecast(store, work, root, recipe, tid, cid, slot):
        gate.wait()
        calls.append((tid, cid))
        pool.setdefault(tid, {})[cid] = {"case": cid}
        return {"state": "ran"}

    monkeypatch.setattr(b, "_forecast", forecast)
    monkeypatch.setattr(trials, "pair", lambda *args: {"pooled_ci90": [-.02, -.01]})
    kwargs = dict(cases=",".join(CASES), workers=2, execute=True, min_pairs=2, stop_below=0)
    result = b.batch("default", [STEP.to_json()], **kwargs)
    assert len(calls) == 4 and result["counts"]["ran"] == 4
    assert result["stopped"][STEP.recipe_id]["skipped"] == CASES[2:]
    repeat = b.batch("default", [STEP.to_json()], **kwargs)
    assert len(calls) == 4 and repeat["counts"]["reused"] == 4
    kwargs.pop("stop_below")
    assert b.batch("default", [STEP.to_json()], **kwargs)["counts"]["ran"] == 2
    assert len(set(calls)) == 6


def test_cap_limits_new_jobs_and_failures_halt_later_waves(pool, monkeypatch):
    def fail(*args):
        raise ValueError("failed export")

    monkeypatch.setattr(b, "_forecast", fail)
    result = b.batch("default", [STEP.to_json(), OTHER.to_json()], ",".join(CASES), execute=True, max_new=1)
    assert result["status"] == "failed" and len(result["waves"]) == 1
    assert result["counts"]["failed"] == 1 and result["counts"]["deferred"] == 2
    assert result["waves"][0][0]["reason"] == "failed export"
    result = b.batch("default", [STEP.to_json()], ",".join(CASES), execute=True, max_new=0)
    assert result["status"] == "limit" and result["counts"]["failed"] == 0


def test_devices_and_replay_are_explicit(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_HILLCLIMB_IN_LEASE", raising=False)
    monkeypatch.setenv("WOOF_HEX_HILLCLIMB_POOL", "pool")
    with pytest.raises(ValueError, match="pool assigns"):
        b._slots(1, "0")
    monkeypatch.delenv("WOOF_HEX_HILLCLIMB_POOL")
    with pytest.raises(ValueError, match="distinct"):
        b._slots(2, "0,0")
    assert b._slots(2, "0,1") == ["0", "1"]
    with pytest.raises(ValueError, match="configure"):
        b._slots(1, None)
    with pytest.raises(ValueError, match="replay"):
        b._platform({}, "r-id", True)


def test_render_help_for_every_hillclimb_command():
    import argparse

    from woof.hex.hillclimb.door import add_hillclimb_parser

    root = argparse.ArgumentParser(prog="woof hex")
    add_hillclimb_parser(root.add_subparsers())
    rendered = {}

    def visit(parser):
        rendered[parser.prog] = " ".join(parser.format_help().split())
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction):
                for child in action.choices.values():
                    visit(child)

    visit(root)
    assert "90% upper" in rendered["woof hex hillclimb batch"]
    assert "90% upper" in b.PROPERTIES["stop_below"]["description"]
