# SPDX-License-Identifier: Apache-2.0
"""A dynamics step reversed in parts (woof.hex.ad.compiled.step_parts): how the step is cut, and what a forward that is
not the measured step is caught by. The gradients of a step in parts against the step whole are in
tests/test_ad_offload_frees_card.py, on a card.

THE COST THIS REMOVES (hex 0.7.12, 120 km, a 32 GB card): a step's dynamics went to the host and to files for its
reverse, 186 s of the step's 255 s."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "step_parts", Path(__file__).resolve().parents[1] / ".." / ".." / "woof" / "hex" / "ad" / "compiled" / "step_parts.py")
SP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SP)


def forward(parts, part=None, measured=None, launches=(("a", 1, 10), ("b", 10, 11), ("c", 11, 10), ("d", 10, 12))):
    """A step of launches (name, buffer read, buffer written); returns the names whose reverse it keeps."""
    parts.start(part, measured)
    kept = []
    for name, reads, writes in launches:
        parts.touched(reads)
        parts.keeps(reads, 0, (100,), (4,), 400)
        parts.touched(writes)
        parts.wrote(writes)
        if parts.takes(name):
            kept.append(name)
    return kept


def test_every_operation_is_kept_once_last_part_first():
    parts = SP.StepParts(base=10)
    assert forward(parts) == [] and parts.finish()      # measured: nothing is kept
    cut = SP.split(parts.measured, 2 * 512)
    assert cut == [(2, 4, 1024), (0, 2, 1024)]          # 400 bytes is 512 in the arena
    names = [forward(parts, (lo, hi), parts.measured) for lo, hi, _ in cut]
    assert names == [["c", "d"], ["a", "b"]] and parts.finish()


def test_an_array_read_twice_before_it_is_written_counts_once():
    parts = SP.StepParts(base=10)
    forward(parts, launches=(("a", 10, 11), ("b", 10, 12), ("c", 10, 10), ("d", 10, 13)))
    parts.finish()
    assert SP.split(parts.measured, 10**9) == [(0, 4, 2 * 512)]   # before and after the write in c


def test_an_operation_larger_than_the_room_is_a_part_of_its_own():
    parts = SP.StepParts(base=10)
    forward(parts)
    parts.finish()
    assert [p[:2] for p in SP.split(parts.measured, 100)] == [(3, 4), (2, 3), (1, 2), (0, 1)]


@pytest.mark.parametrize("launches, where", [
    ((("a", 1, 10), ("b", 10, 11), ("c", 11, 12), ("d", 10, 12)), (2, "c")),       # another buffer
    ((("a", 1, 10), ("x", 10, 11), ("c", 11, 10), ("d", 10, 12)), (1, "x")),       # another launch
    ((("a", 1, 10), ("b", 10, 11), ("c", 11, 10)), (3, "the end of the step")),    # a shorter step
])
def test_a_forward_that_is_not_the_measured_step_is_caught(launches, where):
    """Its gradients would be added to whatever array took the number, with nothing said."""
    parts = SP.StepParts(base=10)
    forward(parts)
    parts.finish()
    forward(parts, (0, 4), parts.measured, launches)
    assert not parts.finish() and parts.differs == where
    forward(parts, (0, 4), parts.measured)
    assert parts.finish()


def test_an_array_that_never_changes_is_the_same_whatever_its_number():
    """The next step's engine may have marked more of them; the step is still the measured one."""
    parts = SP.StepParts(base=10)
    forward(parts)
    parts.finish()
    later = SP.StepParts(base=20)
    forward(later, (0, 4), parts.measured, (("a", 7, 20), ("b", 20, 21), ("c", 21, 20), ("d", 20, 22)))
    assert later.finish()
