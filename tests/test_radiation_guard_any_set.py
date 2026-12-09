"""The radiation guards (day/night, McICA seed) read a fixed kernel's flag, not a CUB reduction.

The breakage this prevents: ``cupy.any`` and ``ndarray.any`` reduce through
CUB, whose kernel CuPy compiles once per array-length class (measured with an
empty CuPy cache on an RTX 5070 Ti, CuPy 14.2.0: 2.64 s at the first call and
2.23 s more at the first 1,500-element one).  The guards' arrays take the
sunlit (or chunk) column count of each radiation call, so a fresh machine compiled inside
the forecast whenever that count moved into a new class.
"""
import ast
from pathlib import Path

import numpy as np
import pytest

from conftest import requires_gpu

ROOT = Path(__file__).resolve().parents[1]
GUARDS = {"woof/core/rrtmg_sw.py": "_day_verdict",
          "woof/core/rrtmg_legacy_device.py": "_night_verdict",
          "woof/core/rrtmg_mcica.py": "_seed_verdict"}


@pytest.mark.parametrize("path,verdict", sorted(GUARDS.items()))
def test_guard_flag_comes_from_any_set(path, verdict):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "check"
             and len(node.args) == 2 and getattr(node.args[1], "id", None) == verdict]
    assert calls, f"{path}: no check(..., {verdict})"
    for call in calls:
        flag = call.args[0]
        assert isinstance(flag, ast.Call) and getattr(flag.func, "id", None) == "any_set", (
            f"{path}: {verdict}'s flag is {ast.unparse(flag)}")


@requires_gpu
@pytest.mark.gpu
@pytest.mark.parametrize("n", [0, 1, 999, 1000, 1500, 4097, 70001])
@pytest.mark.parametrize("dtype", ["bool", "uint8"])
def test_any_set_agrees_with_any(n, dtype):
    import cupy as cp
    from woof.core.deferred_device_checks import any_set
    rng = np.random.default_rng(n)
    for density in (0.0, 1.0 / max(n, 1), 0.5):
        host = (rng.random(n) < density).astype(dtype)
        if density and n:
            host[rng.integers(n)] = 1
        flag = any_set(cp.asarray(host))
        assert flag.dtype == cp.uint32 and flag.shape == ()
        assert int(flag) == int(bool(host.any()))
