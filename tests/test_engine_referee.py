"""The engine referee table stays in step with the tests it feeds.

Breakage this prevents: a parity test renamed or moved, or the variable it reads renamed, leaves the referee leg
setting inputs nobody reads, so the test skips in the gate again while the leg reports it wired; a wired row whose
build script moved fails only on the gate host, hours in.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("engine_referee", ROOT / "tools" / "engine_referee" / "referee.py")
referee = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(referee)
TABLE = referee.table()
ROWS = TABLE["rows"]


def test_row_ids_are_unique_and_every_source_is_pinned():
    ids = [r["id"] for r in ROWS]
    assert len(ids) == len(set(ids))
    for name, spec in TABLE["sources"].items():
        assert re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]), name
        assert spec["url"].startswith("https://"), name


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_each_test_file_exists_and_reads_the_variables_the_row_sets(row):
    for test in row["tests"]:
        assert (ROOT / test).is_file(), f"{row['id']}: {test} is not in the tree"
    text = "\n".join((ROOT / t).read_text(encoding="utf-8") for t in row["tests"])
    support = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("*support*.py"))
    for name in row["env"]:
        assert any(n in text + support for n in (name, name.replace("GPUWM_", "WOOF_"), name.replace("WOOF_", "GPUWM_"))), f"{row['id']}: no test of the row reads {name}"


@pytest.mark.parametrize("row", [r for r in ROWS if r["status"] == "wired"],
                         ids=[r["id"] for r in ROWS if r["status"] == "wired"])
def test_a_wired_row_names_scripts_in_the_tree_and_pinned_sources(row):
    assert row["build"] and row["env"]
    for step in row["build"]:
        for path in re.findall(r"\{tools\}/([\w./-]+)", step):
            assert (ROOT / "tools" / path).exists(), f"{row['id']}: tools/{path} is not in the tree"
        for name in re.findall(r"\{src:([\w.-]+)\}", step):
            assert name in TABLE["sources"], f"{row['id']}: source {name} has no pin"


def test_a_row_that_is_not_wired_says_what_it_needs():
    for row in ROWS:
        if row["status"] != "wired":
            assert row.get("needs"), row["id"]
            assert "build" not in row, row["id"]


def test_summary_is_red_when_a_wired_test_skips(tmp_path):
    row = next(r for r in ROWS if r["status"] == "wired")
    junit = tmp_path / "junit"
    junit.mkdir()
    (junit / f"{row['id']}--t.xml").write_text(
        '<testsuites><testsuite><testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><skipped message="UWSHCU_ORACLE_DIR not set"/></testcase>'
        "</testsuite></testsuites>")
    assert referee.summary(tmp_path, [row]) == 1
    (junit / f"{row['id']}--t.xml").write_text(
        '<testsuites><testsuite><testcase classname="t" name="a"/></testsuite></testsuites>')
    assert referee.summary(tmp_path, [row]) == 0
