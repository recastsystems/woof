# SPDX-License-Identifier: Apache-2.0
"""The PyTorch front on the card: its checks on storm32, one step (needs PyTorch, CuPy and a card).

Runs ``python -m woof.ad.torch.check`` in its own process, because the regional
recorder must attach before the first kernel of a process loads.  Set
``WOOF_AD_REFERENCE_PYTHON`` to an interpreter with the released wheel to
compare against it as well.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")
cp = pytest.importorskip("cupy")


def _card():
    try:
        return torch.cuda.is_available() and cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not _card(), reason="needs a CUDA card")]


def test_torch_front_checks_one_step(tmp_path):
    out = tmp_path / "r.json"
    cmd = [sys.executable, "-m", "woof.ad.torch.check", "--case", "storm32", "--steps", "1", "--json", str(out),
           "--workdir", str(tmp_path / "work")]
    ref = os.environ.get("WOOF_AD_REFERENCE_PYTHON")
    if ref:
        cmd += ["--reference-python", ref]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    assert out.exists(), proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads(out.read_text())
    win = r["windows"]["1"]
    assert all(v["bytes_differing"] == 0 for v in win["g1"].values())
    assert win["parity"]["whole"]["bytes_differing"] == 0
    assert win["g4"]["repeat"]["holds"] and win["g4"]["zero_seed"]["holds"]
    assert win["linear"]["holds"]
    assert proc.returncode == 0, proc.stdout[-4000:]


_PROBE = """
import json, torch, cupy as cp
from woof import nvrtc_pairing as p
from woof.kernel_aot import compiler_identity
ident = compiler_identity()
k = cp.RawKernel(r'extern "C" __global__ void f(float* x){x[threadIdx.x] += 1.0f;}', 'f')
x = cp.zeros(32, cp.float32)
k((1,), (32,), (x,))
cp.cuda.Device().synchronize()
print(json.dumps({"nvrtc": ident["nvrtc"], "record": p.compiler_record(), "sum": float(x.sum()),
                  "major": p._cupy_runtime_major()[0]}))
"""


def test_kernels_compile_with_torch_loaded_and_the_compiler_is_recorded():
    """With PyTorch imported first, the kernel compiler's NVRTC is CuPy's CUDA major, and the record names it."""
    proc = subprocess.run([sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads(proc.stdout.strip().splitlines()[-1])
    assert r["sum"] == 32.0
    assert r["nvrtc"][0] == r["major"]
    assert r["record"]["nvrtc"].split(".")[0] == str(r["major"]) and r["record"]["torch_cuda"]
