"""Which card a number names on a machine with two kinds of cards, for both doors (woof.hex.card_order)."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from woof.hex import card_choice, forecast_batch, global_door

MIB = 1024**2
SMALL, LARGE = "GPU-0a000000-0000-0000-0000-000000000000", "GPU-1b000000-0000-0000-0000-000000000000"
#: nvidia-smi's list: the small card sits in the first slot. CUDA starts with the fast one.
CARDS = {"0": {"uuid": SMALL, "name": "NVIDIA GeForce RTX 4060", "memory.total": "8188", "memory.free": "7900"},
         "1": {"uuid": LARGE, "name": "NVIDIA GeForce RTX 5090", "memory.total": "32607", "memory.free": "32100"}}


@pytest.fixture
def two_kinds(monkeypatch):
    """nvidia-smi and CUDA of a machine with an RTX 4060 in slot 0 and an RTX 5090 in slot 1."""
    asked = []

    def run(argv, **kwargs):
        argv = [str(item) for item in argv]
        query = next((item for item in argv if item.startswith("--query-gpu=")), None)
        asked.append(argv)
        if query is None:       # CUDA's own order, asked in a process of its own
            order = kwargs["env"].get("CUDA_DEVICE_ORDER")
            assert "CUDA_VISIBLE_DEVICES" not in kwargs["env"]
            found = [SMALL, LARGE] if order == "PCI_BUS_ID" else [LARGE, SMALL]
            return SimpleNamespace(returncode=0, stdout="\n".join(found) + "\n", stderr="")
        only = argv[argv.index("-i") + 1] if "-i" in argv else None
        rows = [", ".join({**card, "index": index}[field] for field in query.split("=", 1)[1].split(","))
                for index, card in CARDS.items() if only in (None, index, card["uuid"])]
        return SimpleNamespace(returncode=0, stdout="\n".join(rows) + "\n", stderr="")

    try:
        from woof.hex import card_order
        card_order._cuda_uuids.cache_clear()
    except ImportError:
        pass
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CARD_QUEUE_CARDS", "WOOF_HEX_NO_LOCAL_GPU",
                 "GPUWM_NO_LOCAL_GPU"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WOOF_CARD_QUEUE_PREFIX", "")
    monkeypatch.setattr(subprocess, "run", run)
    return asked


def test_a_card_of_a_queue_that_names_cards_by_uuid_is_that_card(two_kinds, monkeypatch):
    """THE BREAKAGE (0.7.13 to 0.7.15): the queue's nvidia-smi index went to CUDA as its own number. --devices 1, the
    RTX 5090 here, became "1", which is the RTX 4060 for CUDA."""
    monkeypatch.setenv("CARD_QUEUE_CARDS", "0,1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{SMALL},{LARGE}")
    assert [global_door.one_card_visible(str(card)) for card in (0, 1)] == [SMALL, LARGE]
    with pytest.raises(global_door.GlobalDoorError, match="may use 2 card"):
        global_door.one_card_visible("2")
    assert global_door._visible_cards() == [8188 * MIB, 32607 * MIB]


def test_a_queue_that_names_cards_by_number_only(two_kinds, monkeypatch):
    monkeypatch.setenv("CARD_QUEUE_CARDS", "1")
    assert global_door.one_card_visible("0") == LARGE           # nvidia-smi's card 1 is CUDA's card 0
    assert forecast_batch.granted_cards() == [("1", LARGE)]


def test_the_lists_of_both_doors_count_cards_as_cuda_does(two_kinds, monkeypatch):
    """``--devices 0`` runs on the RTX 5090, so the plan's card 0 is the RTX 5090 too, by number and by UUID."""
    both = {0: (32100 * MIB, 32607 * MIB), 1: (7900 * MIB, 8188 * MIB)}
    assert card_choice.visible_memory() == both                 # the regional door's list
    assert global_door._visible_cards() == [32607 * MIB, 8188 * MIB]
    assert global_door.one_card_visible("0") == "0"             # nothing names a card: CUDA's number stands
    for mask, card in (("0", 0), ("1", 1), (LARGE, 0), (SMALL[:12], 1)):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert card_choice.visible_memory() == {0: both[card]}, mask
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert global_door._visible_cards() == [8188 * MIB, 32607 * MIB]


def test_a_measured_rate_is_of_a_card_the_run_may_use(two_kinds, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", SMALL)
    assert global_door._visible_card_names() == ["NVIDIA GeForce RTX 4060"]


def test_the_free_memory_of_a_member_card_is_read_from_that_card(two_kinds):
    assert forecast_batch._card_free_bytes("0") == 32100 * MIB
    assert forecast_batch._card_free_bytes(SMALL) == 7900 * MIB


def test_cards_of_one_kind_ask_cuda_nothing(two_kinds, monkeypatch):
    monkeypatch.setitem(CARDS, "0", {**CARDS["0"], "name": CARDS["1"]["name"]})
    monkeypatch.setenv("CARD_QUEUE_CARDS", "1,0")
    assert global_door.one_card_visible("0") == "1"
    assert global_door._visible_cards() == [8188 * MIB, 32607 * MIB]
    assert all(any(item.startswith("--query-gpu=") for item in argv) for argv in two_kinds)


def test_where_cuda_does_not_answer_the_order_of_nvidia_smi_stands(two_kinds, monkeypatch):
    from woof.hex import card_order
    monkeypatch.setattr(card_order, "_cuda_uuids", lambda order: ())
    assert global_door._visible_cards() == [8188 * MIB, 32607 * MIB]
