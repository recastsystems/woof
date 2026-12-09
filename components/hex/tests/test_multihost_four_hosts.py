"""Four hosts (four 8-card machines, 32 ranks): the host list, the rank-to-host plan, the external launch's
rendezvous for three joined hosts, the checkpoint mirror targets and the memory admission's slice.

Only two hosts had ever run (29 Oct, 26 Nov 2026); these pin what a fourfold run needs from the same code."""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

from woof.hex import multihost
from woof.hex.mpasphys.memory_admission import _slice_multihost_admission
from woof.hex.mpasphys.process_ranks_v842 import _mirror_ranks

FOUR = "h0:0-7,h1:0-7,h2:0-7,h3:0-7"


def _ring_tables(n, stride=5):
    """Halo tables of a partition whose neighbours are not in rank order (rank r touches r +/- stride mod n and
    r +/- 1), so the least-cut plan is not a block of consecutive ranks."""
    def peer(other, amount):
        return SimpleNamespace(peer=other, cell_send=[0] * amount, edge_send=[0] * (3 * amount))
    tables = []
    for rank in range(n):
        near = {(rank + stride) % n: 50, (rank - stride) % n: 50, (rank + 1) % n: 5, (rank - 1) % n: 5}
        tables.append(SimpleNamespace(peers=[peer(other, amount) for other, amount in sorted(near.items())]))
    return tables


def test_four_hosts_parse_and_plan_every_rank_once():
    hosts = multihost.parse_hosts(FOUR)
    assert [h.launch for h in hosts] == ["self", "ssh", "ssh", "ssh"]
    assert [len(h.cards) for h in hosts] == [8, 8, 8, 8]
    tables = _ring_tables(32)
    plan = multihost.plan_ranks(hosts, tables)
    assert plan.ranks == 32
    assert plan.host_of_rank[0] == 0
    assert sorted(r for h in range(4) for r in plan.local_ranks(h)) == list(range(32))
    for h in range(4):
        mine = plan.local_ranks(h)
        assert len(mine) == 8
        # each host's eight ranks on its eight cards, one rank a card
        assert sorted(plan.card_of_rank[r] for r in mine) == list(range(8))
    assert plan.assignment["cross_host"] <= plan.assignment["cross_host_before_swaps"]
    # deterministic: a joined host that recomputed it (the admission) gets rank 0's plan
    again = multihost.plan_ranks(hosts, tables)
    assert again.host_of_rank == plan.host_of_rank and again.card_of_rank == plan.card_of_rank


def test_four_hosts_mirror_goes_to_each_joined_host_first_rank():
    hosts = multihost.parse_hosts(FOUR)
    plan = multihost.plan_ranks(hosts, _ring_tables(32))
    session = SimpleNamespace(hosts=hosts, plan=plan)
    firsts = _mirror_ranks(session)
    assert firsts == [plan.local_ranks(h)[0] for h in (1, 2, 3)]
    assert 0 not in firsts and len(set(firsts)) == 3


def test_external_rendezvous_takes_three_joined_hosts(monkeypatch, tmp_path):
    monkeypatch.setenv(multihost.ENV_EXTERNAL, "1")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "0")
    monkeypatch.setenv(multihost.ENV_TOKEN, "fourtok")
    hosts = multihost.parse_hosts("h0:0,h1:0,h2:0,h3:0")
    session = multihost.LaunchSession(hosts, SimpleNamespace(out=tmp_path))
    session.start()
    joined = []
    try:
        for index in (1, 2, 3):
            monkeypatch.delenv(multihost.ENV_JOIN, raising=False)
            monkeypatch.setenv(multihost.ENV_HOST_INDEX, str(index))
            monkeypatch.setenv("MASTER_PORT", str(session.rendezvous.port))
            spec = multihost._join_from_env()
            assert spec["host"] == index
            joined.append(multihost.JoinedHost(spec, hosts))
        for _ in range(200):
            if all(h in session._lifelines for h in (1, 2, 3)):
                break
            time.sleep(0.02)
        assert sorted(session._lifelines) == [1, 2, 3]
        # each joined host's control link arrives under its own index
        for host in joined:
            host.host_link().send(dict(host=host.host_index))
        for index in (1, 2, 3):
            assert session.host_link(index).recv() == dict(host=index)
        session.finish()
    finally:
        for host in joined:
            host.finish()
        session.close()


def test_admission_prices_the_ranks_each_of_four_hosts_runs(monkeypatch):
    hosts = multihost.parse_hosts(FOUR)
    tables = _ring_tables(32)
    plan = multihost.plan_ranks(hosts, tables)
    cells = [400_000 + 1_000 * rank for rank in range(32)]
    devices = tuple(card for h in hosts for card in h.cards)
    arguments = SimpleNamespace(hosts=FOUR)
    monkeypatch.delenv(multihost.ENV_JOIN, raising=False)
    for index in range(4):
        monkeypatch.setenv(multihost.ENV_HOST_INDEX, str(index))
        got, cards = _slice_multihost_admission(arguments, cells, devices, tables=tables)
        mine = plan.local_ranks(index)
        assert got == [cells[r] for r in mine]
        assert cards == tuple(plan.card_of_rank[r] for r in mine)
    # the plan is not rank order here, so the old rank-order slice priced other ranks
    assert plan.local_ranks(1) != list(range(8, 16))


def test_admission_reads_the_ssh_join_host_key(monkeypatch):
    hosts = multihost.parse_hosts(FOUR)
    tables = _ring_tables(32)
    plan = multihost.plan_ranks(hosts, tables)
    cells = list(range(32))
    devices = tuple(card for h in hosts for card in h.cards)
    monkeypatch.delenv(multihost.ENV_HOST_INDEX, raising=False)
    monkeypatch.setenv(multihost.ENV_JOIN, json.dumps(dict(address="10.0.0.1", port=1, token="t", host=3,
                                                           timeout=10.0)))
    got, _ = _slice_multihost_admission(SimpleNamespace(hosts=FOUR), cells, devices, tables=tables)
    assert got == [cells[r] for r in plan.local_ranks(3)]
