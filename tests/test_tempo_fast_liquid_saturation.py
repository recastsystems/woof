"""TEMPO's saturation over liquid water and over ice in binary32 is its binary64 one, in the cold too, in the forward and in its
fast reverse.  No card: the polynomial is read out of the text each compiles."""
import re
from pathlib import Path

import numpy as np
import pytest

from woof.core import tempo_fast

HEADER = Path(tempo_fast.__file__).parent / "kernels" / "tempo325" / "tempo_common.cuh"


def _saturation(text, real, t, curve="calc_rslf"):
    """The vapour pressure (Pa) of ``curve`` as ``text`` writes it, summed in ``real``."""
    body = text[text.index(curve + "("):]
    body = body[:body.index("= tmin(")]
    c = [real(re.search(rf"\bc{n} = ([-+.0-9eE]+)", body).group(1)) for n in range(9)]
    low, offset = (real(v) for v in re.search(r"tmax\((-[.0-9]+)f?, t - ([.0-9]+)f?\)", body).groups())
    x, total = np.maximum(low, t.astype(real) - offset), c[8]
    for value in reversed(c[:8]):
        total = value + x * total
    return total.astype(np.float64)


@pytest.mark.parametrize("low, high", [(193, 200), (200, 210), (210, 235), (235, 273), (273, 320)])
def test_the_binary32_sum_is_the_binary64_one(low, high):
    ordinary = HEADER.read_text(encoding="utf-8")
    fast = tempo_fast._float_header(ordinary, "tempo_common.cuh")
    t = np.random.default_rng(1).uniform(low, high, 100_000).astype(np.float32)
    right = _saturation(ordinary, np.float64, t)
    apart = _saturation(fast, np.float32, t) / right - 1.0
    assert abs(apart.mean()) < 3e-6 and np.abs(apart).max() < 1e-5, (
        f"{low}-{high} K: saturation over water {100 * apart.mean():+.5f} percent off on average, {100 * np.abs(apart).max():.5f} at most")


@pytest.mark.parametrize("curve", ["calc_rslf", "calc_rsif"])
def test_every_copy_in_the_fast_reverse_is_the_binary64_curve(curve):
    # the reverse was made from the text about 0 C: at 193 to 200 K vapour over ice 1 percent too high on average, 5 at
    # most, and over water 0.045 percent too low, so a derivative in the coldest cloud was that of another forecast
    pytest.importorskip("cupy")
    from woof.ad.gfs_v17.analytical import tempo325_ad_fast
    source, _ = tempo325_ad_fast.generate_fast_f32_source()
    ordinary, t = HEADER.read_text(encoding="utf-8"), np.random.default_rng(1).uniform(193, 273, 100_000).astype(np.float32)
    right = _saturation(ordinary, np.float64, t, curve)
    copies = [m.start() for m in re.finditer(rf"\b{curve}\((?=[^;{{]*\)\s*\{{)", source)]
    assert copies
    for at in copies:
        apart = _saturation(source[at:], np.float32, t, curve) / right - 1.0
        assert abs(apart.mean()) < 3e-6 and np.abs(apart).max() < 1e-5, (at, 100 * apart.mean(), 100 * np.abs(apart).max())


def test_another_wording_of_the_header_is_refused():
    with pytest.raises(ValueError, match="calc_rslf"):
        tempo_fast.liquid_saturation("double calc_rslf() {}")
