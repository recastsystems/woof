"""A member with SPPT or SKEB goes on after its region moves, on rate classes and on ranks.

THE BREAKAGE THIS PREVENTS (0.7.15): the state sealed at a move held no stochastic process, and the state each class and rank
restored had it left out, so every member of a storm-following ensemble stopped at its first move ("stochastic restart is
absent from this native carrier")."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from woof.hex.mpasphys import lts_v842, moving_mpi_v842, moving_v842

PROCESS = dict(base=dict(time=1800.0, draw=5), scales=[])


class _Comm:
    def Get_rank(self):
        return 0

    def gather(self, value, root=0):
        return [value]


def _dycore(process):
    values = {} if process is None else dict(stochastic=NS(process=NS(snapshot=lambda: process)))
    return NS(cp=NS(asnumpy=np.copy), atmosphere=NS(state=NS(), saved=NS()), **values)


@pytest.fixture
def no_fields(monkeypatch):
    monkeypatch.setattr(moving_v842, "STATE_FIELDS", ())
    monkeypatch.setattr(moving_v842, "SAVED_FIELDS", ())


def _session():
    return NS(native=None, config=None, precipitation_window=None, surface_service=None)


@pytest.mark.parametrize("process", [PROCESS, None])
def test_the_classes_seal_the_members_process(monkeypatch, no_fields, process):
    monkeypatch.setattr(moving_mpi_v842, "gather_pool_words", lambda *a, **k: None)
    monkeypatch.setattr(moving_mpi_v842, "snapshot_wanted", lambda *a: ())
    member = lts_v842.ClassMoving.__new__(lts_v842.ClassMoving)
    member.comm, member.prepared, member.partitions = _Comm(), dict(layout=None), [NS()]
    member.route, member._maps = NS(), {}
    _, dycore, _ = member._snapshot(_session(), _dycore(process))
    assert (dycore.stochastic is None) if process is None else dycore.stochastic.process.snapshot() == PROCESS


@pytest.mark.parametrize("process", [PROCESS, None])
def test_the_ranks_seal_the_members_process(monkeypatch, process):
    monkeypatch.setattr(moving_mpi_v842, "rank_words", lambda *a, **k: {})
    monkeypatch.setattr(moving_mpi_v842, "assemble_snapshot", lambda *a, **k: (NS(), NS(), None))
    ranks = moving_mpi_v842.DistributedMoving.__new__(moving_mpi_v842.DistributedMoving)
    ranks.comm, ranks.prepared, ranks.partitions, ranks.route = _Comm(), dict(layout=None), [NS()], NS()
    _, dycore, _ = ranks._snapshot(_session(), _dycore(process))
    assert (dycore.stochastic is None) if process is None else dycore.stochastic.process.snapshot() == PROCESS


def test_every_class_and_rank_restores_it():
    physics = dict(fields={}, manager=None, manager_elapsed="1800")
    assert moving_mpi_v842.rank_carrier(dict(physics=physics, stochastic=PROCESS))["stochastic"] is PROCESS
    assert "stochastic" not in moving_mpi_v842.rank_carrier(dict(physics=physics, stochastic=None))
