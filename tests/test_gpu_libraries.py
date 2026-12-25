# SPDX-License-Identifier: Apache-2.0
"""The GPU extras bring every NVIDIA library CuPy opens, and woof's own code runs without three of them.

THE BREAKAGE THIS PREVENTS: a user's own code in the same environment calls ``cupy.random``, ``cupy.linalg.eigh`` or a
sparse product and stops at an import error.  A CuPy installed without its toolkit (docs/install.md) still runs every
forecast, so woof itself calls none of the three."""
from __future__ import annotations

import re
import tomllib
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
#: What of CuPy loads which library.  cupy.linalg.norm is a plain reduction and loads none.
CALLS = {
    "cusparse": r"cupyx\.scipy(?:\.| import (?:\w+, )*)sparse",
    "cusolver": r"\b(?:cp|cupy|xp)\.linalg\.(?!norm\b)\w+",
    "curand": r"\b(?:cp|cupy|xp)\.random\b",
}
#: Places that name one and need no library from the extras.
ALLOWED = {
    # The doctor asks whether cuSOLVER is here, in a process of its own; the check of an AMD card uses ROCm's libraries.
    ("cusolver", "woof/doctor.py"), ("curand", "woof/hip_doctor.py"),
}


def _code(path):
    """The file without its comments and docstring prose (double backticks)."""
    return re.sub(r"``[^`]*``|#.*", "", path.read_text(encoding="utf-8"))


def test_no_module_of_woof_needs_curand_cusolver_or_cusparse():
    found = {(library, path.relative_to(ROOT).as_posix()) for path in sorted((ROOT / "woof").rglob("*.py"))
             for library, call in CALLS.items() if "cupy" in (text := _code(path)) and re.search(call, text)}
    assert found - ALLOWED == set(), "compute it without the library: an install with a plain CuPy wheel lacks it"


@pytest.mark.parametrize("major", [12, 13])
def test_the_gpu_extras_bring_every_library_cupy_opens(major):
    """CuPy's own ``[ctk]`` names them, for the CuPy that is installed: cuBLAS, cudart, cuFFT, cuRAND, cuSOLVER, cuSPARSE,
    nvJitLink and NVRTC (CuPy 14.0 to 14.3).  Every extra of WOOF that names this CUDA major goes through this one."""
    extras = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    cupy = [Requirement(line) for line in extras[f"gpu-cu{major}"] if line.startswith("cupy")]
    assert [(r.name, r.extras, str(r.specifier)) for r in cupy] == [(f"cupy-cuda{major}x", {"ctk"}, ">=14.0")]
    assert any(f"[gpu-cu{major}" in line for line in extras[f"all-cu{major}"])


@pytest.mark.parametrize("major", [12, 13])
def test_the_installed_cupy_names_every_part(major):
    """Read from the metadata of the CuPy in this environment, when it is the one of this CUDA major."""
    from importlib import metadata
    try:
        needs = metadata.requires(f"cupy-cuda{major}x") or []
    except metadata.PackageNotFoundError:
        pytest.skip(f"cupy-cuda{major}x is not installed here")
    toolkit = [r for r in map(Requirement, needs) if r.name == "cuda-toolkit" and r.marker.evaluate({"extra": "ctk"})]
    assert set().union(*(r.extras for r in toolkit)) >= {
        "cublas", "cudart", "cufft", "curand", "cusolver", "cusparse", "nvrtc"}      # nvJitLink comes with cuSPARSE


def test_the_calibration_step_solves_the_same_system_without_cusolver():
    from types import SimpleNamespace
    from woof.hydro.calibrate import _regularized_solve
    host = SimpleNamespace(asnumpy=np.asarray, asarray=np.asarray)
    rng = np.random.default_rng(3)
    a, right, noise = rng.standard_normal((24, 400)), rng.standard_normal((400, 24)), 0.35
    direct = np.linalg.solve(a.T @ a + noise * np.eye(400), right)
    np.testing.assert_allclose(_regularized_solve(host, a, noise, right), direct, rtol=1e-9, atol=1e-11)


def test_the_check_directions_are_the_same_on_every_card():
    from types import SimpleNamespace
    from woof.ad.gfs_v17.pool import HostDraws
    host = SimpleNamespace(asarray=np.asarray)
    first, second = HostDraws(host, 5), HostDraws(host, 5)
    np.testing.assert_array_equal(first.standard_normal((3, 4)), second.standard_normal((3, 4)))
    assert first.uniform(0.0, 3000.0, 6).shape == (6,)
