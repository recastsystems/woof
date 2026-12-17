"""Card numbers count the cards CUDA_VISIBLE_DEVICES leaves visible (woof_rda/devices.py). CPU only.

Before 1.2.7 each engine set CUDA_VISIBLE_DEVICES to the card number itself: a run given CUDA_VISIBLE_DEVICES=3 and
--gpu 0 ran on the box's card 0.
"""
import pytest

from woof_rda import devices
from woof_rda.errors import RefusedInputError


@pytest.fixture
def env(monkeypatch):
    monkeypatch.delenv(devices.CARDS_ENV, raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    return monkeypatch


def test_nothing_set_card_n_is_the_box_card_n(env):
    assert devices.card_id(0) == "0" and devices.card_id(5) == "5"


def test_card_numbers_count_the_visible_cards(env):
    env.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    assert devices.card_id(0) == "4" and devices.card_id(1) == "5"
    with pytest.raises(RefusedInputError):
        devices.card_id(2)


def test_a_started_process_still_counts_from_the_caller_list(env):
    env.setenv("CUDA_VISIBLE_DEVICES", "4,5")
    child = devices.card_env(1)                       # what a process started for card 1 is given
    assert child == {"CUDA_VISIBLE_DEVICES": "5", devices.CARDS_ENV: "4,5"}
    env.setenv("CUDA_VISIBLE_DEVICES", child["CUDA_VISIBLE_DEVICES"])
    assert devices.card_id(1) == "5"                  # the child, shown card 5 alone, names the same card


def test_a_listed_card_given_by_its_own_number(env):
    env.setenv("CUDA_VISIBLE_DEVICES", "3")
    assert devices.card_id(0) == "3" and devices.card_id(3) == "3"


def test_nvidia_smi_entries_and_output(env):
    env.setenv("CUDA_VISIBLE_DEVICES", "6,7")
    smi = [{"index": i, "uuid": f"GPU-{i}"} for i in range(8)]
    assert devices.find_card(smi, 1)["index"] == 7
    assert devices.card_numbers_by_smi_index([0, 1]) == {"6": 0, "7": 1}
