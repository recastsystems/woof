"""--samehost-transport auto uses the card-to-card path where the cards have one, on both physics routes.

THE BREAKAGE THIS PREVENTS (hex 0.7.0 fix list, 27 Nov 2026): on Linux the ranks are processes by default and auto gave
every process rank the shared host buffer without looking at the links, so an NVLink box host-staged every halo; on
thread ranks auto admitted peer copies only for xgmi or same-socket pairs."""
import inspect

import pytest

from woof.hex import process_transport, samehost_auto
from woof.hex.partition_samehost_transport_v841 import choose_copy_paths


def installed():
    return True, "NCCL 2.27.3"


def missing():
    return False, "NCCL/RCCL is not installed: the halo transport needs libnccl.so.2 on NVIDIA"


def peers(*denied):
    def probe(cards):
        return {"access": {(a, b): (a, b) not in denied for a in cards for b in cards if a != b}}
    return probe


def resolve(cards, nccl=installed, probe=peers()):
    lines = []
    choice, why = samehost_auto.resolve_process_transport(cards, nccl=nccl, probe=probe, log=lines.append)
    return choice, why, lines


def test_nvlink_or_peer_connected_cards_with_nccl_take_nccl():
    choice, why, lines = resolve([0, 1, 2, 3])
    assert choice == "nccl" and "cards 0,1,2,3: every pair has bidirectional peer access; NCCL 2.27.3" in why
    assert lines == ["woof hex: --samehost-transport auto: NCCL halos between rank processes: " + why]


def test_a_pair_without_peer_access_keeps_host_staging_and_names_it():
    choice, why, lines = resolve([0, 1, 2], probe=peers((2, 1)))
    assert choice == "shared" and why == "cards 1 and 2 lack bidirectional peer access"
    assert len(lines) == 1 and lines[0].endswith("host-staged halos (shared host buffer): " + why)


def test_missing_nccl_keeps_host_staging_and_names_it():
    choice, why, lines = resolve([0, 1], nccl=missing)
    assert choice == "shared" and why.startswith("NCCL is not installed (") and len(lines) == 1


def test_two_ranks_on_one_card_keep_host_staging():
    def never(cards):
        raise AssertionError("no probe for a shared card")
    choice, why, lines = resolve([0, 0], probe=never)
    assert choice == "shared" and why == "ranks 0 and 1 share card 0" and len(lines) == 1


def test_a_probe_that_did_not_run_keeps_host_staging():
    choice, why, _ = resolve([0, 1], probe=lambda cards: {"error": "the peer-access probe stopped: no CUDA"})
    assert choice == "shared" and why == "the peer-access probe stopped: no CUDA"


def test_explicit_words_and_the_environment_are_unchanged(monkeypatch):
    def never(*a, **k):
        raise AssertionError("explicit words are not resolved")
    monkeypatch.setattr(samehost_auto, "resolve_process_transport", never)
    monkeypatch.delenv("WOOF_HEX_PROCESS_TRANSPORT", raising=False)
    assert samehost_auto.process_transport_word("nccl", [0, 1], hip=False) == "nccl"
    assert samehost_auto.process_transport_word("staged", [0, 1], hip=False) == "shared"
    assert samehost_auto.process_transport_word("auto", [0, 1], hip=True) == "auto"
    monkeypatch.setenv("WOOF_HEX_PROCESS_TRANSPORT", "shared")
    assert samehost_auto.process_transport_word("auto", [0, 1], hip=False) == "shared"


def test_auto_on_cuda_is_resolved(monkeypatch):
    monkeypatch.delenv("WOOF_HEX_PROCESS_TRANSPORT", raising=False)
    monkeypatch.setattr(samehost_auto, "resolve_process_transport", lambda cards, **k: ("nccl", "peers"))
    assert samehost_auto.process_transport_word("auto", [0, 1], hip=False) == "nccl"


def test_the_process_transport_takes_the_word_it_is_given(monkeypatch):
    monkeypatch.setenv("WOOF_HEX_PROCESS_TRANSPORT", "auto")

    class Xp:
        class cuda:
            class runtime:
                is_hip = False

    with pytest.raises(ValueError, match="unknown WOOF_HEX_PROCESS_TRANSPORT 'bogus'"):
        process_transport.process_halo_transport([], [], 0, {}, xp=Xp, requested="bogus")


def test_the_mpas_route_resolves_auto_with_the_same_rule(monkeypatch):
    from woof.hex.mpasphys import samehost_v842 as mpas

    class Args:
        samehost_transport = "auto"

    monkeypatch.delenv("WOOF_HEX_SAMEHOST_TRANSPORT", raising=False)
    monkeypatch.setattr(mpas, "_hip", lambda: False)
    seen = []
    monkeypatch.setattr(samehost_auto, "resolve_process_transport",
                        lambda cards, **k: seen.append(list(cards)) or ("nccl", "peers"))
    assert mpas.halo_choice(Args, None, "processes", devices=(0, 1)) == "nccl"
    monkeypatch.setattr(samehost_auto, "resolve_process_transport", lambda cards, **k: ("shared", "no peers"))
    assert mpas.halo_choice(Args, None, "processes", devices=(0, 1)) == "process"
    assert mpas.halo_choice(Args, None, "threads", devices=(0, 1)) == "process"
    assert seen == [[0, 1]]


def test_the_arwen_route_resolves_auto_with_the_same_rule_and_hands_it_to_every_rank():
    from woof.hex.drivers import samehost_forecast_v841 as arwen
    from woof.hex.drivers import samehost_rank_group_v841 as group
    source = inspect.getsource(arwen._execute_samehost)
    assert "process_transport_word(transport_policy, devices" in source
    assert 'request["process_transport"] = process_word' in source and "requested=process_word" in source
    assert source.index("start_peer_gate") < source.index("group.start(requests)")
    assert 'requested=request.get("process_transport")' in inspect.getsource(group._child_context)


def test_thread_ranks_copy_card_to_card_over_nvlink_on_two_sockets():
    access = {(0, 1): True, (1, 0): True}
    numa = {0: 0, 1: 1}
    assert choose_copy_paths([0, 1], access, numa_nodes=numa)[0, 1] == "staged"
    nv = {(0, 1): {"type": "nvlink"}, (1, 0): {"type": "nvlink"}}
    assert choose_copy_paths([0, 1], access, numa_nodes=numa, links=nv)[0, 1] == "peer"
    lines = []
    samehost_auto.describe_thread_paths(choose_copy_paths([0, 1], access, numa_nodes=numa, links=nv), nv, lines.append)
    assert lines == ["woof hex: --samehost-transport auto: card-to-card peer copies for 0-1 (NVLink)"]


def test_nvlink_pairs_join_nvidia_smi_numbering_through_bus_ids():
    listing = "0, 00000000:1B:00.0\n1, 00000000:43:00.0\n2, 00000000:52:00.0\n"
    matrix = ("\tGPU0\tGPU1\tGPU2\tCPU Affinity\n"
              "GPU0\t X \tNV18\tSYS\t0-55\n"
              "GPU1\tNV18\t X \tSYS\t0-55\n"
              "GPU2\tSYS\tSYS\t X \t56-111\n")
    runs = iter([listing, matrix])
    # CUDA ordinals 0 and 1 are nvidia-smi's 1 and 0; ordinal 2 is its 2.
    buses = {0: "0000:43:00.0", 1: "0000:1b:00.0", 2: "0000:52:00.0"}
    assert samehost_auto.nvlink_pairs(buses, run=lambda argv: next(runs)) == {(0, 1), (1, 0)}
    assert samehost_auto.nvlink_pairs(buses, run=lambda argv: (_ for _ in ()).throw(OSError("no nvidia-smi"))) == set()
