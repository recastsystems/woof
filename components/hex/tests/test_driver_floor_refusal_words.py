"""The door's sentence for a run its admission passed and the driver's device-memory floor refused compares the floor
the driver applied. THE BREAKAGE IT PREVENTS: on 17 Dec 2026 a 610,089-cell mesh on two 32 GB cards was refused on
32,832,115,635 B, the door's own per-card sum, after another process took about 360 MiB of card 0; the sentence read
the whole-run single-card price from --required-free-bytes (36,749.5 MiB) and called the two gates a defect."""
from types import SimpleNamespace

from woof.hex.forecast_door import driver_floor_refusal

MIB = 2 ** 20
PER_CARD = 32_832_115_635            # 31,311.1 MiB: predicted 28,107.9 + margin 3,203.2
WHOLE_RUN = int(36_749.5 * MIB)      # the single-card price in --required-free-bytes
ERROR = MemoryError("full-physics x4 requires at least 32832115635 free device bytes; got 32452509696 free on the "
                    "card plus 0 already held by this process's pool, 32452509696 available")


def _admission():
    return SimpleNamespace(required_bytes=PER_CARD, free_bytes=int(31_458.4 * MIB))


def test_a_multi_card_refusal_names_the_card_that_lost_memory():
    words = driver_floor_refusal(ERROR, _admission(), ["--devices", "0,7", "--required-free-bytes", str(WHOLE_RUN)])
    assert words.startswith("the card's free device memory fell between the door's admission and the driver's floor")
    assert "31,311.1" in words and "disagree" not in words and "36,749.5" not in words


def test_a_one_card_refusal_reads_the_same():
    words = driver_floor_refusal(ERROR, _admission(), ["--required-free-bytes", str(PER_CARD)])
    assert words.startswith("the card's free device memory fell between")


def test_a_real_disagreement_is_still_reported():
    other = MemoryError("full-physics x4 requires at least 38534000000 free device bytes; got 1 free")
    words = driver_floor_refusal(other, _admission(), ["--required-free-bytes", str(PER_CARD)])
    assert "the two gates disagree" in words


def test_an_error_without_the_number_falls_back_to_the_argument():
    words = driver_floor_refusal(MemoryError("out of memory"), _admission(), ["--required-free-bytes", str(PER_CARD)])
    assert words.startswith("the card's free device memory fell between")
