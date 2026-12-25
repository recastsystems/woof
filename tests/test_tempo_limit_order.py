"""TEMPO's closed limiter leaves no species below zero, whatever the mix and the step (processor only).

Breakage this prevents: the closed limiter (``tempo_rain_snow_limiter``, the default outside strict numerics) cut whole
processes, but rain, snow and graupel one after another in upstream's order, and a limit counted a gain that a later
limit then took back.  Just above 0 C in dry air one 300 s call made 0.8 g/kg of water in a level, a 60 s call 0.07 g/kg
(steps a coarse grid runs by default); below 0 C graupel ended below zero the same way.  The limiter now cuts the giver
before the taker.  The kernel's own text is compiled for the processor and run on built mixes of vapour, cloud, ice,
rain, snow, graupel and hail at steps of 20 to 600 s.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from woof.core import tempo_runtime as trt

SEARCH = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "limit_order_search.cpp"
CXX = shutil.which("g++") or shutil.which("clang++")
VERSIONS = ("v3.2.5", "v3.0.3")

pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler (g++ or clang++)")


@pytest.fixture(scope="module")
def search(tmp_path_factory):
    built = {}

    def run(version, *args):
        if version not in built:
            out = tmp_path_factory.mktemp("limit") / "search"
            kernels = trt.kernel_dir(version).resolve()
            subprocess.run([CXX, "-std=c++17", "-O1", "-w", f"-DHAIL={int(version == 'v3.2.5')}",
                            f'-DHDR_COMMON="{kernels / "tempo_common.cuh"}"',
                            f'-DHDR_COLUMN="{kernels / "tempo_column.cuh"}"', str(SEARCH), "-o", str(out)],
                           check=True, capture_output=True, text=True, timeout=300)
            built[version] = out
        text = subprocess.run([str(built[version]), *map(str, args)], check=True, capture_output=True, text=True,
                              timeout=300).stdout
        return {k: float(v) for k, v in (line.split() for line in text.splitlines())}

    return run


def _closes(r):
    assert r["below_zero"] == 0, r
    assert r["worst"] < 1e-15 and r["water"] < 1e-15, r     # kg/kg a call: rounding of the sums
    assert r["heat"] < 1e-12, r                             # K a call
    assert r["numbers_off"] == 0, r                         # particles and volume go with the mass of their process


@pytest.mark.parametrize("regime", ("warm", "cold"))
@pytest.mark.parametrize("version", VERSIONS)
def test_no_mix_leaves_a_species_below_zero(search, version, regime):
    r = search(version, 300_000, 11, regime, 1)
    assert r["levels"] == 300_000
    _closes(r)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_two_smallest_mixes(search, version):
    """Rain above 0 C and graupel below it: upstream's order leaves both below zero, one repeat of the rain limit only
    the second."""
    _closes(search(version, "cases", 0, "both", 1))
    up = search(version, "cases", 0, "both", 0)
    assert up["rain"] == 50 and up["graupel"] == 50 and up["worst"] > 4e-5, up


@pytest.mark.parametrize("version", VERSIONS)
def test_the_mixes_reach_the_fault_in_upstreams_limiter(search, version):
    """The search tells a limiter that makes water from one that does not."""
    up = search(version, 300_000, 11, "both", 0)
    assert up["below_zero"] > 5 and up["water"] > 1e-3, up
