"""Ice melts when its wet bulb is above 0 C, at every height (processor only).

Breakage this prevents: TEMPO weighs the heat a melting particle takes from the air against the vapour it gives off, and
took the vapour as a mixing ratio where the balance needs a density.  The vapour term was a fifth too small at 1000 hPa,
13 percent too large at 700 and 98 percent at 400, so snow, graupel and hail in dry air aloft melted too slowly, or not
at all.  NCAR repaired it in TEMPO on 24 November 2026.  The closed form (the default outside strict numerics) has the
density in both versions of TEMPO; strict numerics keeps the words of the release.
"""
import shutil
import subprocess
from pathlib import Path

import pytest

from woof.core import tempo_runtime as trt

CHECK = Path(__file__).resolve().parents[1] / "tools" / "tempo_ref" / "melting_balance_check.cpp"
CXX = shutil.which("g++") or shutil.which("clang++")

pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler (g++ or clang++)")


@pytest.fixture(scope="module", params=("v3.2.5", "v3.0.3"))
def check(request, tmp_path_factory):
    out = tmp_path_factory.mktemp("melting") / "check"
    kernels = trt.kernel_dir(request.param).resolve()
    subprocess.run([CXX, "-std=c++17", "-O1", "-w", f'-DHDR_COMMON="{kernels / "tempo_common.cuh"}"',
                    f'-DHDR_COLUMN="{kernels / "tempo_column.cuh"}"', str(CHECK), "-o", str(out)],
                   check=True, capture_output=True, text=True, timeout=300)

    def run(flag):
        text = subprocess.run([str(out), str(flag)], check=True, capture_output=True, text=True, timeout=60).stdout
        return {int(line.split()[0]): float(line.split()[1]) for line in text.splitlines()}

    return run


@pytest.mark.parametrize("flag", (1, 2))
def test_melting_starts_at_the_same_wet_bulb_at_every_height(check, flag):
    start = check(flag)
    assert sorted(start) == [400, 550, 700, 850, 1000]
    assert all(0.85 < value < 0.90 for value in start.values())
    assert max(start.values()) - min(start.values()) < 0.002


def test_upstreams_words_let_dry_air_aloft_stop_it(check):
    """The check tells the two apart: at 400 hPa half the deficit was enough to stop the melting."""
    start = check(0)
    assert start[1000] > 1.0 and start[700] < 0.80 and start[400] < 0.46


def test_the_fast_gfs_form_has_the_same_density():
    from woof.core import tempo_gfs_fast
    text = Path(tempo_gfs_fast.__file__).read_text(encoding="utf-8")
    assert "calc_rslf(pres_k, t0) - qv_k) * (closed ? rho_k : 1.0f)" in text
