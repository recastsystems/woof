"""Auto transport over NVLink when the cards span NUMA nodes (tilestream.ranks).

THE BREAKAGE THIS GUARDS: ``choose_transports`` with ``auto`` stages every
cross-card pair as soon as the run's cards sit on more than one NUMA node.
That guard was measured on PCIe cards only (two-socket 4 x RTX PRO 6000,
cards 0-2 on node 0 and card 3 on node 2: eight concurrent 140 MiB peer
copies that mixed in-socket and cross-socket PCIe pairs took 245 ms against
14.8 ms staged).  A pair joined by NVLink, directly or through NVSwitch,
never crosses PCIe or the socket link, yet on an 8-card NVSwitch machine
whose cards sit on two NUMA nodes ``auto`` turns every one of its peer
copies into a copy staged through host memory.

The topologies are recorded fixtures, so this runs without a card:

(a) the two-socket 4-card PCIe machine of the 2026-10-03 measurement: no
    NVLink, every cross-card pair stays staged with the NUMA reason;
(b) 8 cards on two NUMA nodes, every pair joined through NVSwitch: every
    cross-card pair is peer, and the receipt says NVLink;
(c) one card: local only;
(d) two cards on one NUMA node: peer, no staging reason;
(e) 8 cards on two NUMA nodes in a hybrid cube mesh (each card has NVLink
    to four others; the other three pairs have none): the NVLink pairs are
    peer, the pairs with no NVLink stay staged with the NUMA reason, and
    the CUDA route never takes the HIP pinned-host route.

Link facts are carried per ordered pair in ``links`` as the HIP route already
carries its xgmi fact; ``nvml_p2p_nvlink`` is the answer of
``nvmlDeviceGetP2PStatus(a, b, NVML_P2P_CAPS_INDEX_NVLINK=2)``
(``NVML_P2P_STATUS_OK=0``, ``NVML_P2P_STATUS_NOT_SUPPORTED=5``).  A pair
NVML could not read is type ``"unknown"``: it is staged, and its receipt says
the NVLink state is unreadable.  When no NVLink fact is read at all ``links``
is None, today's behaviour, covered by (a), (c) and (d).
"""
import ctypes
from types import SimpleNamespace

import pytest

from tilestream import node_probe, ranks


def _all_pairs(cards):
    return {(a, b): True for a in cards for b in cards if a != b}


def _nvlink(**extra):
    return dict(type="nvlink", nvml_p2p_nvlink=0, **extra)


_NO_NVLINK = dict(type="pcie", nvml_p2p_nvlink=5)

# DGX-1 style hybrid cube mesh: each card's NVLink neighbours.
_CUBE = {0: (1, 2, 3, 4), 1: (0, 2, 3, 5), 2: (0, 1, 3, 6), 3: (0, 1, 2, 7),
         4: (0, 5, 6, 7), 5: (1, 4, 6, 7), 6: (2, 4, 5, 7), 7: (3, 4, 5, 6)}


def _topology(name):
    if name == "a_pcie_two_socket_4card":
        cards = [0, 1, 2, 3]
        nodes = {0: 0, 1: 0, 2: 0, 3: 2}
        return cards, _all_pairs(cards), nodes, None, \
            {pair: "staged" for pair in _all_pairs(cards)}
    if name == "b_nvswitch_8card_two_numa":
        cards = list(range(8))
        nodes = {c: c // 4 for c in cards}
        links = {pair: _nvlink(remote="switch") for pair in _all_pairs(cards)}
        return cards, _all_pairs(cards), nodes, links, \
            {pair: "peer" for pair in _all_pairs(cards)}
    if name == "c_one_card":
        return [0], {}, {0: 0}, None, {}
    if name == "d_two_cards_one_node":
        cards = [0, 1]
        return cards, _all_pairs(cards), {0: 0, 1: 0}, None, \
            {pair: "peer" for pair in _all_pairs(cards)}
    if name == "e_hybrid_cube_mesh_8card_two_numa":
        cards = list(range(8))
        nodes = {c: c // 4 for c in cards}
        links, expected = {}, {}
        for a, b in _all_pairs(cards):
            joined = b in _CUBE[a]
            links[a, b] = _nvlink(remote="gpu") if joined else dict(_NO_NVLINK)
            expected[a, b] = "peer" if joined else "staged"
        return cards, _all_pairs(cards), nodes, links, expected
    raise AssertionError(name)


def _reason(row):
    return row.get("auto_reason") or row.get("auto_staged_reason") or ""


def _cuda_auto_paths(cards, peers, nodes, links):
    """``auto`` paths as a CUDA RankedRun of the tree under test resolves them.

    3.0.11 (no ``ranks.link_facts``) never handed link facts to
    choose_transports on CUDA: it filled ``links`` only on HIP, and a
    non-None ``links`` meant the HIP host route.  Calling the 3.0.11 function
    the way 3.0.11 CUDA runs did keeps this test's before-value the real one,
    "staged", rather than the "host" a HIP-shaped call gives.
    """
    if not hasattr(ranks, "link_facts"):
        return ranks.choose_transports(cards, "auto", peers, nodes=nodes)
    return ranks.choose_transports(cards, "auto", peers, nodes=nodes, links=links, hip=False)


@pytest.mark.parametrize("name", [
    "a_pcie_two_socket_4card",
    "b_nvswitch_8card_two_numa",
    "c_one_card",
    "d_two_cards_one_node",
    "e_hybrid_cube_mesh_8card_two_numa"])
def test_auto_keeps_nvlink_pairs_peer_when_cards_span_numa_nodes(name):
    cards, peers, nodes, links, expected = _topology(name)
    paths = _cuda_auto_paths(cards, peers, nodes, links)

    assert all(paths[(c, c)] == "local" for c in cards)
    chosen = {pair: path for pair, path in paths.items() if pair[0] != pair[1]}
    wrong = {pair: (chosen.get(pair), want) for pair, want in expected.items()
             if chosen.get(pair) != want}
    assert not wrong, f"{name}: (actual, expected) per pair: {wrong}"

    run = SimpleNamespace(transport="auto", _card_nodes=nodes, _peers=peers,
                          _paths=paths, _links=links, _hip=False)
    rows = {(r["src_dev"], r["dst_dev"]): r for r in ranks.RankedRun.transport_report(run)}
    assert set(rows) == set(paths)
    for pair, want in expected.items():
        reason = _reason(rows[pair])
        if want == "staged":
            assert "NUMA" in reason, f"{name} {pair}: staged without its reason: {rows[pair]}"
        elif links is not None and links[pair]["type"] == "nvlink":
            assert "NVLink" in reason, f"{name} {pair}: NVLink peer without its reason: {rows[pair]}"
        else:
            assert "NUMA" not in reason, f"{name} {pair}: peer pair carries a staging reason"


# ---------------------------------------------------------------- NVML probe

class _FakeNVML:
    """Answers the four NVML calls nvlink_links makes, from a recorded topology.

    ``bus`` maps PCI bus id to NVML handle (NVML order); ``nvlink(ha, hb)``
    says whether NVLink joins two handles.  Return codes follow nvml.h:
    NVML_SUCCESS = 0, NVML_ERROR_NOT_SUPPORTED = 3, NVML_ERROR_UNKNOWN = 999.
    """

    def __init__(self, bus, nvlink, init_rc=0, pair_rc=None):
        self.bus, self.nvlink, self.init_rc = bus, nvlink, init_rc
        self.pair_rc = pair_rc or {}
        self.calls = []

    def nvmlInit_v2(self):
        self.calls.append("init")
        return self.init_rc

    def nvmlShutdown(self):
        self.calls.append("shutdown")
        return 0

    def nvmlDeviceGetHandleByPciBusId_v2(self, bus_id, handle_ref):
        handle = self.bus.get(bus_id.decode())
        if handle is None:
            return 999
        handle_ref._obj.value = handle
        return 0

    def nvmlDeviceGetP2PStatus(self, a, b, index, status_ref):
        assert index == node_probe.NVML_P2P_CAPS_INDEX_NVLINK
        rc = self.pair_rc.get((a.value, b.value), 0)
        if rc:
            return rc
        status_ref._obj.value = 0 if self.nvlink(a.value, b.value) else 5
        return 0


# 8 x A100-SXM4 behind NVSwitch: NVML handles in PCI order; CUDA ordinals
# permuted against PCI order to prove the match is by bus id, not by index.
_BUS = [f"0000:{b:02x}:00.0" for b in (0x07, 0x0f, 0x47, 0x4e, 0x87, 0x90, 0xb7, 0xbd)]
_HANDLE = {bus: 101 + i for i, bus in enumerate(_BUS)}
_CUDA_TO_BUS = {cuda: _BUS[nvml] for cuda, nvml in enumerate((3, 1, 0, 2, 7, 6, 5, 4))}


def test_nvml_probe_reads_nvswitch_pairs_by_pci_bus_id():
    lib = _FakeNVML(_HANDLE, lambda a, b: True)
    rows = node_probe.nvlink_links(range(8), pci=_CUDA_TO_BUS, lib=lib)
    assert set(rows) == set(_all_pairs(range(8)))
    assert {row["type"] for row in rows.values()} == {"nvlink"}
    assert lib.calls == ["init", "shutdown"]
    paths = ranks.choose_transports(list(range(8)), "auto", _all_pairs(range(8)),
                                    nodes={c: c // 4 for c in range(8)}, links=rows)
    assert {p for pair, p in paths.items() if pair[0] != pair[1]} == {"peer"}


def test_nvml_probe_maps_mixed_links_through_the_cuda_ordinal():
    # NVLink only between NVML handles 101 and 102 (CUDA cards 2 and 1).
    lib = _FakeNVML(_HANDLE, lambda a, b: {a, b} == {101, 102})
    rows = node_probe.nvlink_links(range(8), pci=_CUDA_TO_BUS, lib=lib)
    joined = {pair for pair, row in rows.items() if row["type"] == "nvlink"}
    assert joined == {(1, 2), (2, 1)}
    assert all(rows[pair] == dict(type="none", nvml_p2p_nvlink=5)
               for pair in rows if pair not in joined)


@pytest.mark.parametrize("case", ["pcie_only", "init_fails", "no_pci_address",
                                  "no_handle", "one_card", "no_library"])
def test_nvml_probe_without_an_nvlink_fact_keeps_the_3011_paths(case, monkeypatch):
    pci = dict(_CUDA_TO_BUS)
    lib = _FakeNVML(_HANDLE, lambda a, b: True)
    cards = list(range(8))
    if case == "pcie_only":
        lib = _FakeNVML(_HANDLE, lambda a, b: False)
    elif case == "init_fails":
        lib.init_rc = 9   # NVML_ERROR_DRIVER_NOT_LOADED
    elif case == "no_pci_address":
        pci.pop(5)
    elif case == "no_handle":
        lib.bus = {k: v for k, v in _HANDLE.items() if k != _CUDA_TO_BUS[6]}
    elif case == "one_card":
        cards = [0, 0]
    elif case == "no_library":
        monkeypatch.setattr(node_probe, "_nvml_library", lambda: None)
        lib = None
    assert node_probe.nvlink_links(cards, pci=pci, lib=lib) is None
    if case == "init_fails":
        assert lib.calls == ["init"]          # no shutdown for an NVML that never started
    elif lib is not None and "init" in lib.calls:
        assert lib.calls[-1] == "shutdown"
    if case in ("one_card", "no_pci_address"):
        assert lib.calls == []


def test_unreadable_pair_counts_as_no_nvlink_and_stays_staged():
    # Pair (CUDA 0 -> 1) = handles (104 -> 102) returns NVML_ERROR_UNKNOWN.
    lib = _FakeNVML(_HANDLE, lambda a, b: True, pair_rc={(104, 102): 999})
    rows = node_probe.nvlink_links(range(8), pci=_CUDA_TO_BUS, lib=lib)
    assert rows[0, 1] == dict(type="unknown", nvml_return=999)
    assert rows[1, 0]["type"] == "nvlink"
    nodes = {c: c // 4 for c in range(8)}
    peers = _all_pairs(range(8))
    paths = ranks.choose_transports(list(range(8)), "auto", peers, nodes=nodes, links=rows)
    # Both directions of the pair are staged, though NVML read (1, 0) as NVLink.
    assert paths[0, 1] == "staged" and paths[1, 0] == "staged"
    assert all(path == "peer" for pair, path in paths.items()
               if pair[0] != pair[1] and set(pair) != {0, 1})
    for pair in ((0, 1), (1, 0)):
        reason = ranks.auto_reason(pair, "staged", peers, nodes, rows, False)
        assert reason == "cards span NUMA nodes [0, 1]; NVLink state unreadable for this pair"
    reason = ranks.auto_reason((0, 2), "peer", peers, nodes, rows, False)
    assert reason.startswith("NVLink (direct or through NVSwitch) joins this pair")


@pytest.mark.parametrize("hip,links,want", [
    (False, {(0, 1): dict(type="none", nvml_p2p_nvlink=5),
             (1, 0): dict(type="none", nvml_p2p_nvlink=5)},
     "; no NVLink (direct or through NVSwitch) joins this pair"),
    (False, {(0, 1): dict(type="unknown", nvml_return=999),
             (1, 0): dict(type="none", nvml_p2p_nvlink=5)},
     "; NVLink state unreadable for this pair"),
    (False, {(0, 1): dict(type="none", nvml_p2p_nvlink=5),
             (1, 0): dict(type="nvlink", nvml_p2p_nvlink=0)},
     "; NVLink is read in one direction only"),
    (False, None, ""),
    (True, {(0, 1): dict(type="other"), (1, 0): dict(type="other")},
     "; no xgmi link joins this pair"),
    (True, {(0, 1): dict(type="unknown", reason="x"), (1, 0): dict(type="xgmi")},
     "; xgmi link state unreadable for this pair"),
])
def test_staged_reason_says_whether_the_link_is_absent_or_unreadable(hip, links, want):
    """A staged cross-node pair's reason never calls an unread link absent."""
    peers = _all_pairs([0, 1])
    nodes = {0: 0, 1: 1}
    path = "host" if hip else "staged"
    tail = "; HIP takes the pinned host route" if hip else ""
    assert ranks.auto_reason((0, 1), path, peers, nodes, links, hip) == \
        f"cards span NUMA nodes [0, 1]{want}{tail}"


@pytest.mark.parametrize("unreadable", [(0, 1), (1, 0)])
def test_cuda_needs_nvlink_in_both_directions_to_stay_peer(unreadable):
    """An NVML error in one direction alone stages both directions.

    THE BREAKAGE THIS PREVENTS: NVML answers each ordered pair on its own.
    With the direct-link test reading one direction, an error on (0, 1)
    gave (0, 1) staged and (1, 0) peer, which no 3.0.11 CUDA run did.
    """
    cards = [0, 1]
    peers = _all_pairs(cards)
    nodes = {0: 0, 1: 1}
    links = {pair: _nvlink() for pair in peers}
    links[unreadable] = dict(type="unknown", nvml_return=999)
    paths = ranks.choose_transports(cards, "auto", peers, nodes=nodes, links=links)
    assert paths[0, 1] == paths[1, 0] == "staged"
    run = SimpleNamespace(transport="auto", _card_nodes=nodes, _peers=peers,
                          _paths=paths, _links=links, _hip=False)
    rows = ranks.RankedRun.transport_report(run)
    assert {r["actual"] for r in rows if r["src_dev"] != r["dst_dev"]} == {"staged"}
    # With NVLink read in both directions the same pair is peer both ways.
    links[unreadable] = _nvlink()
    paths = ranks.choose_transports(cards, "auto", peers, nodes=nodes, links=links)
    assert paths[0, 1] == paths[1, 0] == "peer"


# ------------------------------------------------------------- the wiring

@pytest.mark.parametrize("devices,requested,nodes,probed", [
    ([0], "auto", {0: 1}, False),                      # one card
    ([0, 0], "auto", {0: 0}, False),                   # two slabs, one card
    ([0, 1], "auto", {0: 0, 1: 0}, False),             # one NUMA node
    ([0, 1], "auto", {0: -1, 1: None}, False),         # locality unknown
    ([0, 1], "staged", {0: 0, 1: 1}, False),           # not auto
    ([0, 1], "peer", {0: 0, 1: 1}, False),
    ([0, 1], "auto", {0: 0, 1: 1}, True),              # the only case it can change
])
def test_cuda_probes_nvlink_only_where_it_can_change_auto(devices, requested, nodes,
                                                          probed, monkeypatch):
    calls = []
    monkeypatch.setattr(node_probe, "nvlink_links",
                        lambda d: calls.append(list(d)) or {"probed": True})
    links = ranks.link_facts(devices, requested, nodes, hip=False)
    assert (links is not None) is probed and bool(calls) is probed


def test_hip_reads_its_own_links_whatever_the_request(monkeypatch):
    import woof.hip_runtime as hip_runtime
    monkeypatch.setattr(hip_runtime, "peer_links", lambda d: {"hip": list(d)})
    monkeypatch.setattr(node_probe, "nvlink_links",
                        lambda d: pytest.fail("CUDA probe reached on HIP"))
    assert ranks.link_facts([0, 1], "staged", {0: 0, 1: 0}, hip=True) == {"hip": [0, 1]}


def test_a_link_type_counts_only_on_its_own_backend():
    cards = [0, 1]
    peers = _all_pairs(cards)
    nodes = {0: 0, 1: 1}
    xgmi = {pair: {"type": "xgmi"} for pair in peers}
    nvlink = {pair: _nvlink() for pair in peers}
    assert ranks.choose_transports(cards, "auto", peers, nodes, xgmi)[0, 1] == "staged"
    assert ranks.choose_transports(cards, "auto", peers, nodes, nvlink, hip=True)[0, 1] == "host"
    assert ranks.choose_transports(cards, "auto", peers, nodes, xgmi, hip=True)[0, 1] == "peer"
    assert ranks.choose_transports(cards, "auto", peers, nodes, nvlink)[0, 1] == "peer"


@pytest.mark.parametrize("requested", ["peer", "staged", "host"])
def test_an_explicit_request_ignores_link_facts(requested):
    cards = list(range(8))
    nodes = {c: c // 4 for c in cards}
    links = {pair: _nvlink() for pair in _all_pairs(cards)}
    peers = _all_pairs(cards)
    with_links = ranks.choose_transports(cards, requested, peers, nodes, links)
    without = ranks.choose_transports(cards, requested, peers, nodes)
    assert with_links == without
    assert {p for pair, p in with_links.items() if pair[0] != pair[1]} == {requested}


def test_one_card_receipt_is_the_3011_receipt():
    """The one-card row, as 3.0.11 wrote it, field for field."""
    paths = ranks.choose_transports([0], "auto", {}, nodes={0: 1})
    assert paths == {(0, 0): "local"}
    run = SimpleNamespace(transport="auto", _card_nodes={0: 1}, _peers={},
                          _paths=paths, _links=ranks.link_facts([0], "auto", {0: 1}, False),
                          _hip=False)
    assert ranks.RankedRun.transport_report(run) == [dict(
        src_dev=0, dst_dev=0, requested="auto", can_access_peer=False,
        actual="local", transfer_legs=1, host_legs=0)]


def test_two_socket_pcie_receipt_keeps_its_3011_reason():
    cards, peers, nodes, links, _ = _topology("a_pcie_two_socket_4card")
    paths = ranks.choose_transports(cards, "auto", peers, nodes=nodes, links=links)
    run = SimpleNamespace(transport="auto", _card_nodes=nodes, _peers=peers,
                          _paths=paths, _links=links, _hip=False)
    for row in ranks.RankedRun.transport_report(run):
        if row["src_dev"] != row["dst_dev"]:
            assert row["auto_staged_reason"] == "cards span NUMA nodes [0, 2]"
            assert row["auto_reason"] == "cards span NUMA nodes [0, 2]"
            assert "nvml_link" not in row
