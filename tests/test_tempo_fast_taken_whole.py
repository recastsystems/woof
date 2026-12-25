"""A species that a TEMPO step takes whole is gone in binary32, as in binary64.  No card: the test each species goes through
is read out of the text each column compiles."""
import re
from pathlib import Path

import numpy as np
import pytest

from woof.core import tempo_fast

KERNELS = Path(tempo_fast.__file__).parent / "kernels"
HEADER = KERNELS / "tempo325" / "tempo_column.cuh"
FLOOR = 1e-12                                                                  # TEMPO's r1


def _kept(text, species, real, start, tendency, dt):
    """Which levels ``text`` says still hold the species after the step, its line evaluated in ``real``."""
    line = re.search(rf"if \(q{species}1d\[k\] \+ q{species}ten\[k\] \* (?:dt_|C\.global_dt) > (.+)\) \{{", text).group(1)
    share = re.fullmatch(rf"tmax\(PS\(r1\), ([-.0-9e]+)f? \* q{species}1d\[k\]\)", line)
    assert share or line == "PS(r1)", line
    return start + tendency * real(dt) > np.maximum(real(FLOOR), real(share.group(1) if share else 0) * start)


def _used_up(real, dt, seed=3, n=200_000, share=1.0):
    """A mass and the tendency of two processes that the over-depletion check holds to ``share`` of it."""
    rng = np.random.default_rng(seed)
    start, rho = (10 ** rng.uniform(-8, -2.3, n)).astype(real), rng.uniform(0.2, 1.3, n).astype(real)
    wanted = rng.uniform(0.1, 3.0, (2, n)).astype(real) * start * rho * (real(1) / real(dt))
    ratio = -(start * rho) * (real(1) / real(dt)) / (-wanted[0] - wanted[1])
    left = sum(-(w * ratio) for w in wanted) * real(share)
    return start, left * (real(1) / rho)


@pytest.mark.parametrize("dt", [12.0, 18.0, 20.0, 60.0])
@pytest.mark.parametrize("species", list("cirsgh"))
def test_nothing_is_left_of_what_is_taken_whole(species, dt):
    ordinary = HEADER.read_text(encoding="utf-8")
    fast = tempo_fast._float_header(ordinary, "tempo_column.cuh")
    assert not _kept(ordinary, species, np.float64, *_used_up(np.float64, dt), dt).any(), "binary64 keeps a trace"
    left = _kept(fast, species, np.float32, *_used_up(np.float32, dt), dt)
    assert not left.any(), f"q{species}: {100 * left.mean():.1f} percent of the levels taken whole keep a trace in binary32"


@pytest.mark.parametrize("species", list("cirsgh"))
def test_a_millionth_that_is_really_left_stays(species):
    fast = tempo_fast._float_header(HEADER.read_text(encoding="utf-8"), "tempo_column.cuh")
    start, tendency = _used_up(np.float32, 18.0, share=1.0 - 2e-6)
    much = start > 1e-5
    assert _kept(fast, species, np.float32, start, tendency, 18.0)[much].mean() > 0.99


def test_the_older_generation_without_hail_gets_the_rule_too():
    text = tempo_fast.taken_whole((KERNELS / "tempo" / "tempo_column.cuh").read_text(encoding="utf-8"), "tempo_column.cuh")
    for species in "cirsg":
        assert not _kept(text.replace("5.0e-7", "5.0e-7f"), species, np.float32, *_used_up(np.float32, 18.0), 18.0).any()


def test_a_header_worded_otherwise_is_refused():
    text = HEADER.read_text(encoding="utf-8").replace("if (qr1d[k] + qrten[k]", "if (qrten[k] + qr1d[k]")
    with pytest.raises(ValueError, match="qr1d"):
        tempo_fast.taken_whole(text, "tempo_column.cuh")
