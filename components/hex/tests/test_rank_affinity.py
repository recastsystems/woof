"""A rank runs on the CPUs local to its card, by default and on both executors; its receipt says which CUDA graphs ran.

THE BREAKAGE THIS PREVENTS (audit of woof hex 0.7.13): only the thread executor bound a rank to its card's CPUs, so a
rank process, the default on Linux, ran wherever the scheduler put it, and ``WOOF_HEX_RANK_AFFINITY=numa`` did
nothing there. The rank receipt said ``graphs: False`` as a literal, whatever ran."""
import ast
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

import woof.hex
from woof.hex import partition_samehost_v841 as samehost

ROOT = Path(woof.hex.__file__).parent


@pytest.fixture
def card(tmp_path, monkeypatch):
    (tmp_path / "0000:41:00.0").mkdir()
    (tmp_path / "0000:41:00.0" / "local_cpulist").write_text("4-7,12\n")
    monkeypatch.setattr(samehost, "_PCI_DEVICES", str(tmp_path))
    held = {"cpus": set(range(16))}
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(held["cpus"]), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: held.update(cpus=set(cpus)), raising=False)
    monkeypatch.delenv("WOOF_HEX_RANK_AFFINITY", raising=False)
    cp = SimpleNamespace(cuda=SimpleNamespace(Device=lambda ordinal: SimpleNamespace(pci_bus_id="0000:41:00.0")))
    return cp, held


def test_a_rank_is_bound_to_its_card_s_cpus_by_default(card, capsys):
    cp, held = card
    assert samehost._bind_rank_thread(cp, 0, 1) == "4-7,12" and held["cpus"] == {4, 5, 6, 7, 12}
    assert "woof hex: rank 1 runs on CPUs 4-7,12, those local to its card (0000:41:00.0)" in capsys.readouterr().err


def test_a_rank_left_unbound_says_why(card, capsys, monkeypatch):
    cp, held = card
    held["cpus"] = {0, 1}
    assert samehost._bind_rank_thread(cp, 0, 2) is None and held["cpus"] == {0, 1}
    assert "rank 2 is not bound to its card's CPUs: none of 4-7,12" in capsys.readouterr().err
    monkeypatch.setenv("WOOF_HEX_RANK_AFFINITY", "off")
    assert samehost._bind_rank_thread(cp, 0, 2) is None and capsys.readouterr().err == ""


def _calls(path, function):
    tree = ast.parse((ROOT / path).read_text())
    body = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == function)
    return {getattr(node.func, "id", getattr(node.func, "attr", "")) for node in ast.walk(body) if isinstance(node, ast.Call)}


def test_both_executors_bind_their_ranks():
    assert "_bind_rank_thread" in _calls("mpasphys/process_ranks_v842.py", "_run_rank")       # one process per card
    assert "_bind_rank_thread" in _calls("partition_samehost_v841.py", "_initialize_worker")  # one thread per card


def test_the_rank_receipt_counts_the_graphs_that_ran():
    from woof.hex import graph_launches
    before = graph_launches.launches().get("acoustic", 0)
    graph_launches.launched("acoustic")
    assert graph_launches.launches()["acoustic"] == before + 1
    assert "graphs=_graph_launches()" in (ROOT / "mpasphys/mpi_v842.py").read_text()
    for path in ("mpasphys/mpi_v842.py", "mpasphys/launch_v842.py"):
        assert "graphs=False" not in (ROOT / path).read_text()
    for path in ("cuda_acoustic_fast_v841.py", "cuda_subcycle_graphs.py", "mpasphys/rrfs/driver_rrfs.py"):
        lines = (ROOT / path).read_text().split("\n")
        sites = [i for i, line in enumerate(lines) if re.search(r"\b\w+\.launch\(stream=", line)]
        assert sites and all("_graph_launched(" in lines[i + 1] for i in sites), path
