"""hex's own code runs without cuRAND, cuSOLVER and cuSPARSE, and does its sparse product itself.

THE BREAKAGE THIS PREVENTS: on a CuPy installed without its toolkit a call of ``cupy.random``, ``cupy.linalg.solve`` or a
CuPy sparse matrix stops a run in the middle, on a missing library.  The GPU extras bring all of them through CuPy's ``[ctk]``
(tests/test_gpu_libraries.py).
"""
import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
#: What of CuPy loads which library.  cupy.linalg.norm is a plain reduction and loads none.
CALLS = {"cusparse": r"cupyx\.scipy\.sparse",
         "cusolver": r"\b(?:cp|cupy|xp)\.linalg\.(?!norm\b)\w+",
         "curand": r"\b(?:cp|cupy|xp)\.random\b"}


def _code(path):
    """The file without its comments and docstring prose (double backticks)."""
    return re.sub(r"``[^`]*``|#.*", "", path.read_text(encoding="utf-8"))


def test_no_module_of_hex_needs_curand_cusolver_or_cusparse():
    found = {(library, path.relative_to(ROOT).as_posix()) for path in sorted((ROOT / "../../woof/hex").rglob("*.py"))
             for library, call in CALLS.items() if "cupy" in (text := _code(path)) and re.search(call, text)}
    assert found == set(), "compute it without the library: an install with a plain CuPy wheel lacks it"


@pytest.mark.parametrize("major", [12, 13])
def test_the_gpu_extras_bring_the_toolkit_through_cupy(major):
    lines = tomllib.loads((ROOT.parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"][
        f"gpu-cu{major}"]
    cupy = Requirement(next(line for line in lines if line.startswith("cupy")))
    assert cupy.name == f"cupy-cuda{major}x" and cupy.extras == {"ctk"} and not any(line.startswith("cuda-toolkit") for line in lines)


def test_the_host_keeps_scipys_own_product():
    from scipy.sparse import csr_matrix

    from woof.hex.csr_product import csr_product
    matrix = csr_matrix([[0.75, 0.25], [0.0, 0.0]])
    assert csr_product(np, matrix) is matrix


@pytest.mark.gpu
def test_the_sparse_product_on_a_card_equals_scipys():
    cp = pytest.importorskip("cupy")
    from scipy.sparse import random as sparse_random

    from woof.hex.csr_product import csr_product
    rng = np.random.default_rng(11)
    matrix = sparse_random(700, 500, density=0.02, format="csr", random_state=11)
    matrix.indptr, matrix.indices = matrix.indptr.astype(np.int64), matrix.indices.astype(np.int64)
    operator = csr_product(cp, matrix)
    for right in (rng.standard_normal(500), rng.standard_normal((500, 7)).astype(np.float32),
                  np.asfortranarray(rng.standard_normal((500, 3)))):
        out = operator @ cp.asarray(right)
        assert out.dtype == cp.float64 and out.shape == (700, *right.shape[1:])
        np.testing.assert_allclose(cp.asnumpy(out), matrix @ right, rtol=1e-12, atol=1e-13)
    with pytest.raises(ValueError, match="cannot multiply"):
        operator @ cp.zeros(700)
