"""Every kernel of the package compiles in binary32 and holds no binary64 instruction there.

THE BREAKAGE THIS PREVENTS: where a unit's binary32 form does not compile, a default run takes the binary64 one and
says so in one line.  The GFS TKE boundary layer ran that way, and the wizard matrix that recorded it was read past.
Strict numerics' own kernels are the only exceptions (tools.binary32_check.STRICT_ONLY).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tools import binary32_check

ROOT = Path(__file__).resolve().parents[1]


def _workers() -> str:
    asked = os.environ.get("WOOF_CUDA_ROUNDING_WORKERS", "").strip()
    return asked or str(min(16, max(4, (os.cpu_count() or 8) // 2)))


def _run(*arguments, how="-m", **keywords):
    # no card is opened, and each compiling process keeps to one thread
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", GPUWM_NO_LOCAL_GPU="1", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="1")
    for name in ("GPUWM_NUMERICS", "GPUWM_WRF_EXACT"):
        environment.pop(name, None)
    return subprocess.run([sys.executable, how, *arguments], cwd=ROOT, env=environment, capture_output=True, text=True,
                          **keywords)


@pytest.fixture(scope="module")
def rows(tmp_path_factory):
    probe = _run("tools.cuda_rounding_check", "--compiler-info", timeout=120)
    assert probe.returncode == 0, probe.stderr[-4000:]
    told = json.loads(probe.stdout)
    if "unavailable" in told:
        pytest.skip(f"NVRTC is unavailable: {told['unavailable']}")
    if 120 not in told["supported_architectures"]:
        pytest.skip("this NVRTC does not know sm_120")
    out = tmp_path_factory.mktemp("binary32") / "units.json"
    done = _run("tools.binary32_check", "--workers", _workers(), "--json", str(out), timeout=3600)
    assert out.is_file(), done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(out.read_text(encoding="utf-8"))


def test_every_kernel_compiles_in_binary32_and_keeps_no_binary64_instruction(rows):
    bad = [f"{row['unit']}: {row['result']}: {row['why']}" for row in rows
           if row["result"] != "ok" and not binary32_check.strict_only(row["unit"])]
    assert not bad, "a default run would take these in binary64:\n" + "\n".join(bad)


def test_the_check_reads_every_unit_the_package_can_compile(rows):
    """A sweep that lost its sources would pass on nothing."""
    names = {binary32_check.name_of(row["unit"]) for row in rows}
    held = {p.stem for p in (ROOT / "woof" / "core" / "kernels").glob("*.cu") if "__global__" in p.read_text(encoding="utf-8")}
    # a file only its launcher completes is under the launcher's name
    assert len(rows) >= len(held) and {"acoustic", "satmedmf", "mskf", "eeps[EEPS_NZ=50]", "rrtmg_lw", "rrtmg_sw_fast"} <= names


def test_an_exception_names_a_unit_that_still_needs_it(rows):
    """An exception outlives its reason unseen; one whose unit is binary32 now is taken out."""
    result = {binary32_check.name_of(row["unit"]): row["result"] for row in rows}
    assert not [name for name in binary32_check.STRICT_ONLY if result.get(name, "ok") == "ok"]


_BROKEN = """
import json
from woof import fp32_source
from tools import binary32_check
kernel = 'extern "C" __global__ void k(float* a) { a[0] = %s; }'
declared = "extern __device__ float away(float);\\n" + kernel
def result(text):
    return binary32_check.check(("literal:x", text, (), 120))["result"]
found = [result(kernel % "a[1] * 2.0"), result(kernel % "no_such_function(a[1])"), result(declared % "away(a[1])")]
fp32_source.rewrite = lambda source, options=(): source
found.append(result(kernel % "sqrt((double)a[1])"))
print(json.dumps(found))
"""


def test_a_unit_that_does_not_compile_or_keeps_a_binary64_word_is_reported(rows):
    done = _run(_BROKEN, how="-c", timeout=300)
    assert done.returncode == 0, done.stderr[-4000:]
    assert json.loads(done.stdout) == ["ok", "does not compile", "does not load", "binary64 left"]
