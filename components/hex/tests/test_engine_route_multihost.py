"""The engine-column (ArWen-physics) route's process ranks across hosts (``--hosts``).

The breakage this prevents: ``--hosts`` refused the route by name ("the ArWen-physics route's ranks share one host's
memory"), so ``tempo_edmf`` could not run on two machines (the 16-card 15 km L127 pair, 26 Nov 2026). Shared host
memory on this route was: the halo socketpairs and their memfd flag pages, the NCCL id's bootstrap over those
socketpairs, the shared-object memfd (partition source meshes), and the step links (socketpairs). Across hosts the
halos go over NCCL with rank 0's id in each request, the shared objects travel in the request, and each remote
rank's step link is TCP to rank 0; a joined host only starts its own ranks.
"""

import os
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex.drivers import samehost_rank_group_v841 as rank_group


def _tables(peers):
    one = np.ones(1, dtype=np.int32)
    return [SimpleNamespace(peers=[SimpleNamespace(peer=p, cell_send=one, cell_recv=one, edge_send=one, edge_recv=one)
                                   for p in peers[rank]]) for rank in range(len(peers))]


class _Plan:
    def __init__(self, host_of_rank, card_of_rank, hosts):
        self.host_of_rank, self.card_of_rank, self.hosts = tuple(host_of_rank), tuple(card_of_rank), hosts

    def local_ranks(self, host):
        return [rank for rank, owner in enumerate(self.host_of_rank) if owner == host]


def test_rank_zero_starts_only_its_own_hosts_ranks():
    peers = {0: [1, 2], 1: [0, 3], 2: [0, 3], 3: [1, 2]}
    plan = _Plan((0, 0, 1, 1), (0, 1, 0, 1), hosts=("a", "b"))
    group = rank_group.ProcessRankGroup(SimpleNamespace(transport=None), plan.card_of_rank, _tables(peers),
                                        job="/tmp", timeout=5.0, session=object(), plan=plan)
    assert group.local == {0, 1} and group.remote == [2, 3]
    assert group.group.ranks == (1,)
    # Halo socketpairs only between ranks of one host: none to a rank on the other host.
    assert group.neighbours == {0: [1], 1: [0]}


def test_one_host_is_unchanged():
    peers = {0: [1], 1: [0]}
    group = rank_group.ProcessRankGroup(SimpleNamespace(transport=None), (0, 1), _tables(peers), job="/tmp",
                                        timeout=5.0)
    assert group.local == {0, 1} and group.remote == []
    assert group.group.ranks == (1,) and group.neighbours == {0: [1], 1: [0]}


def test_a_given_nccl_id_needs_no_halo_socket(monkeypatch):
    from woof.hex import process_transport, nccl_runtime
    from woof.hex import partition_nccl_transport_v841 as nccl_transport
    seen = {}

    class Communicator:
        def __init__(self, size, uid, rank, timeout):
            seen.update(size=size, uid=uid, rank=rank)

    monkeypatch.setattr(nccl_runtime, "NcclCommunicator", Communicator)
    monkeypatch.setattr(nccl_transport, "NcclHaloTransport", lambda *a, **k: ("nccl", a[2]))
    monkeypatch.setenv("WOOF_HEX_PROCESS_TRANSPORT", "auto")
    xp = SimpleNamespace(cuda=SimpleNamespace(runtime=SimpleNamespace(is_hip=False),
                                              Device=lambda device: SimpleNamespace(__enter__=lambda s: s)))

    class Device:
        def __init__(self, device):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    xp.cuda.Device = Device
    a, b = socket.socketpair()
    flag = os.open(os.devnull, os.O_RDONLY)
    uid = bytes(range(nccl_runtime.UNIQUE_ID_BYTES % 256)) * (nccl_runtime.UNIQUE_ID_BYTES // 256 + 1)
    uid = uid[:nccl_runtime.UNIQUE_ID_BYTES]
    tables = _tables({0: [1], 1: [0]})
    result = process_transport.process_halo_transport(tables, [0, 0], 1, {0: (a, flag)}, xp=xp, timeout=1.0,
                                                      nccl_uid=uid)
    assert result == ("nccl", 1)
    assert seen == dict(size=2, uid=uid, rank=1)
    b.close()


def test_a_joined_host_starts_its_own_ranks_and_reports(monkeypatch, tmp_path):
    from woof.hex import multihost, rank_processes
    plan = dict(host_of_rank=[0, 1, 0, 1], card_of_rank=[0, 0, 1, 1], timeout=30.0)
    started = {}

    class Link:
        def recv(self):
            return plan

        def close(self):
            started["request_closed"] = True

    session = SimpleNamespace(host_index=1, host_link=lambda: Link(),
                              connect_spec=lambda: dict(address="10.0.0.1", port=4242, token="t", timeout=30.0),
                              finish=lambda: started.setdefault("finished", True))

    class Group:
        def __init__(self, devices, neighbours, *, module, timeout, job, ranks, connect, owner_paths=()):
            started.update(devices=devices, neighbours=neighbours, ranks=ranks, connect=connect, module=module)
            self.request_links = {rank: Link() for rank in ranks}

        def start(self):
            started["started"] = True

        def join(self, timeout):
            return {rank: 0 for rank in started["ranks"]}

    monkeypatch.setattr(multihost, "current", lambda: session)
    monkeypatch.setattr(rank_processes, "RankProcesses", Group)
    monkeypatch.delenv("WOOF_HEX_PROCESS_TRANSPORT", raising=False)
    code = rank_group.serve_joined_host(SimpleNamespace(out=str(tmp_path / "host1")))
    assert code == 0
    assert started["ranks"] == [1, 3] and started["devices"] == (0, 0, 1, 1)
    assert started["neighbours"] == {1: [], 3: []}
    assert started["connect"]["address"] == "10.0.0.1" and started["finished"] is True
    assert os.environ["WOOF_HEX_PROCESS_TRANSPORT"] == "nccl"


def test_a_run_between_real_hosts_says_when_halos_fall_back_to_tcp(monkeypatch, tmp_path):
    from woof.hex import multihost
    real = SimpleNamespace(joined=False, hosts=(SimpleNamespace(name="hostA", launch="self"),
                                                SimpleNamespace(name="hostB", launch="ssh")))
    virtual = SimpleNamespace(joined=False, hosts=(SimpleNamespace(name="local0", launch="self"),
                                                   SimpleNamespace(name="local1", launch="local")))
    monkeypatch.setattr(multihost, "current", lambda: real)
    warning = multihost.interconnect_warning({"LD_LIBRARY_PATH": str(tmp_path)})
    assert warning and "NET/Socket" in warning and "TCP" in warning
    (tmp_path / "libnccl-net.so").write_bytes(b"")
    assert multihost.interconnect_warning({"LD_LIBRARY_PATH": str(tmp_path)}) is None
    monkeypatch.setattr(multihost, "current", lambda: virtual)
    assert multihost.interconnect_warning({}) is None


def test_the_receipts_carry_a_dry_air_mass_total():
    # The 16-card run (26 Nov 2026) kept none, so its conservation could not be read.
    import numpy as np
    from woof.hex.drivers.run_cuda_v841_forecast import _owned_dry_mass, dry_mass_summary

    class FakeCp:
        """numpy standing in for CuPy: the reduction is the same arithmetic."""
        cuda = SimpleNamespace(Device=lambda: SimpleNamespace(id=0))
        asarray = staticmethod(np.asarray)

        @staticmethod
        def ReductionKernel(*args):
            return lambda rho, area, rdzw: np.sum(rho.astype(np.float64) * area / rdzw)

    rho = np.full((2, 4), 1.2, dtype=np.float32)
    atmosphere = SimpleNamespace(mesh=SimpleNamespace(area_cell=np.array([1.0, 2.0, 3.0, 99.0])),
                                 vertical=SimpleNamespace(rdzw=np.array([0.5, 0.25])))
    mass, note = _owned_dry_mass(atmosphere, SimpleNamespace(rho=rho), lambda array: 3, FakeCp)
    assert note is None and abs(mass - 1.2 * 6.0 * (2.0 + 4.0)) < 1e-4    # owned cells only: the 4th is a halo
    rows = [[{"step": 0, "dry_mass_kg": 10.0}, {"step": 0, "dry_mass_kg": 30.0}],
            [{"step": 120, "dry_mass_kg": 10.0}, {"step": 120, "dry_mass_kg": 30.004}]]
    summary = dry_mass_summary(rows)
    assert summary["first"]["dry_mass_kg"] == 40.0 and abs(summary["relative_drift"] - 1e-4) < 1e-9
    assert dry_mass_summary([[{"step": 0}]]) is None
