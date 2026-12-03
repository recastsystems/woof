"""Tests 1 to 4 of the map-factor acoustic handlers, per kernel, on a card.

Breakage this prevents: a tangent-linear of advance_mu_th_msf or
advance_w_phi_msf that is not the derivative of the released kernel (a map
factor dropped or misplaced), an adjoint that is not its transpose, an adjoint
that does not repeat byte for byte or does not give zero for zero, or a
single-precision build that drifts from the double one.  The kernels run only
on projected domains; storm32-msf is the built-in projected box
(woof.ad.regional.cases).  The check runs in its own process
(tools/ad/regional/msf_kernel_check.py): its launch observer must attach
before the process loads a kernel.

  test 1  the engine's own compiled kernel rerun on the captured inputs: 0 bytes differ
  test 2  Taylor test per input against a double build of the same acoustic.cu
          (slope 2 over two decades, or exactly linear in that input)
  test 3  dot test: 1e-12 in double, both sides non-zero (1e-5 in single, tied to
          double by direct comparison, when the handler has a single-precision build)
  test 4  adjoint repeat 0 bytes; zero in gives zero out (both directions)
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "ad" / "regional" / "msf_kernel_check.py"


@requires_gpu
def test_map_factor_acoustic_handlers_tests_1_to_4(tmp_path):
    import cupy  # noqa: F401  (device-bound: conftest's detector reads this import)
    out = tmp_path / "msf.json"
    proc = subprocess.run([sys.executable, str(TOOL), "storm32-msf", str(out)], capture_output=True, text=True,
                          timeout=3600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    r = json.loads(out.read_text(encoding="utf-8"))
    for name in ("advance_mu_th_msf", "advance_w_phi_msf"):
        k = r["kernels"][name]
        assert k["map_factors"]["msft"]["fraction_not_1"] == 1.0, k["map_factors"]
        assert k["T1k_bytes_differing"] == 0
        assert k["outputs_match_signature"], k["outputs_registered"]
        assert k["double"]["T3"]["holds"], k["double"]["T3"]
        assert k["double"]["T4"]["holds"], k["double"]["T4"]
        if k["single_precision_build"]:
            assert k["single"]["T3"]["holds"] and k["single"]["T4"]["holds"], k["single"]
            assert k["single"]["vs_double"]["tangent_relative_l2"] < 1e-4, k["single"]["vs_double"]
            assert k["single"]["vs_double"]["adjoint_relative_l2"] < 1e-4, k["single"]["vs_double"]
        assert k["T2_holds"], {n: v["verdict"] for n, v in k["T2"].items()}


@requires_gpu
def test_the_tape_pool_still_describes_its_buffers_after_a_failed_allocation(monkeypatch):
    # Breakage this prevents: on the real storm200 case a generated adjoint asked the pool for a tape the
    # card could not hold; the pool recorded the new size before both buffers existed, and the next
    # launch was handed buffers smaller than it was told (cudaErrorIllegalAddress in the next launch).
    import cupy as cp
    from woof.ad.regional.families.pbl_sfclay_noah import handlers as H
    real_empty, real_zeros = cp.empty, cp.zeros
    for fails in ("uint8", "float64"):          # the first buffer, then the second
        pool = H._TapePool()
        pool.ensure(8, 16)

        def failing(n, dtype=None, *a, **k):
            if int(n) * cp.dtype(dtype).itemsize > 10 ** 8 and cp.dtype(dtype) == cp.dtype(fails):
                raise MemoryError("simulated out of memory")
            return real_empty(n, dtype=dtype, *a, **k)

        monkeypatch.setattr(H.cp, "empty", failing)
        with pytest.raises(MemoryError):
            pool.ensure(1000, 32768)     # 0.8 GB of nodes, 0.26 GB of adjoint
        monkeypatch.setattr(H.cp, "empty", real_empty)
        pool.ensure(1000, 16)
        assert pool.nodes is not None and pool.nodes.nbytes >= 1000 * 16 * 24
        assert pool.adj is not None and pool.adj.size >= 1000 * 16
        assert pool.thread_n_nodes.size >= 1000
