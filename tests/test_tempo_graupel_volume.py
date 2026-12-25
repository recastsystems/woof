"""Graupel that evaporates keeps its density, and drops that freeze onto it bring their volume (processor only).

Breakage this prevents: TEMPO v3.2.5 takes the volume of graupel that sublimes at 50 kg/m3 whatever graupel it is, so
what is left grows denser every step: in cold dry air graupel of 400 kg/m3 stood at the limit of 800 after 90 s and was
drawn and dropped as hail (43.9 dBZ where 30.3 is right).  And where drops that freeze lead the growth, it weighs kg per
litre against kg/m3, which leaves a thousandth of the volume.  The closed form (the default outside strict numerics)
books both right; strict numerics keeps upstream's words.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from woof.core import tempo_runtime as trt

CHECK = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "graupel_volume_check.cpp"
CXX = shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler (g++ or clang++)")


@pytest.fixture(scope="module")
def check(tmp_path_factory):
    out = tmp_path_factory.mktemp("volume") / "check"
    kernels = trt.kernel_dir("v3.2.5").resolve()
    subprocess.run([CXX, "-std=c++17", "-O1", "-w", f'-DHDR_COMMON="{kernels / "tempo_common.cuh"}"',
                    f'-DHDR_COLUMN="{kernels / "tempo_column.cuh"}"', str(CHECK), "-o", str(out)],
                   check=True, capture_output=True, text=True, timeout=300)

    def run(flag, case):
        text = subprocess.run([str(out), str(flag)], check=True, capture_output=True, text=True, timeout=60).stdout
        return [tuple(map(float, line.split()[1:])) for line in text.splitlines() if line.startswith(case)]

    return run


@pytest.mark.parametrize("flag", (1, 2))
def test_graupel_that_sublimes_or_splinters_keeps_its_density(check, flag):
    rows = check(flag, "loses")
    assert len(rows) == 36
    for want, got in rows:
        assert got == pytest.approx(want, rel=1e-12)


def test_upstreams_words_make_it_denser(check):
    """The check tells the two apart: a twentieth of the mass gone takes graupel of 400 to 633 kg/m3."""
    rows = [got for want, got in check(0, "loses") if want == 400.0]
    assert all(got == pytest.approx(400.0 * 0.95 / 0.6, rel=1e-9) for got in rows)


def test_drops_that_freeze_onto_graupel_bring_their_volume(check):
    for want, got in check(1, "grows"):
        assert got == pytest.approx(want, rel=1e-9)
    assert min(got for want, got in check(0, "grows")) > 1e5        # upstream: a thousandth of the volume


def test_strict_numerics_keeps_upstreams_words(monkeypatch):
    from woof import numerics
    monkeypatch.setattr(numerics, "mode", lambda: "strict")
    assert trt.closed_flag(trt.rain_snow_limiter(None)) == 0
    monkeypatch.setattr(numerics, "mode", lambda: "fast")
    assert trt.closed_flag(trt.rain_snow_limiter(None)) == 1
