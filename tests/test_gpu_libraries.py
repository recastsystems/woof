# SPDX-License-Identifier: Apache-2.0
"""The NVIDIA libraries the GPU extras bring are the ones woof's own code calls.

THE BREAKAGE THIS PREVENTS: 3.0.19's extras brought cuSPARSE, cuSOLVER and cuRAND through CuPy's ``[ctk]``, 773 MB of a
2.4 GB install, for a random start, a calibration step and an adjoint check.  Those three compute without them now, and
a new call of ``cupy.random``, ``cupy.linalg.solve`` or a sparse product would stop every such install at an import
error in the middle of a run."""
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


def test_no_module_calls_a_library_the_gpu_extras_leave_out():
    found = {(library, path.relative_to(ROOT).as_posix()) for path in sorted((ROOT / "woof").rglob("*.py"))
             for library, call in CALLS.items() if "cupy" in (text := _code(path)) and re.search(call, text)}
    assert found - ALLOWED == set(), "compute it without the library, or put the library into both GPU extras"


@pytest.mark.parametrize("major", [12, 13])
def test_the_gpu_extras_bring_what_gpuwm_loads_and_no_more(major):
    lines = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"][f"gpu-cu{major}"]
    toolkit = next(Requirement(line) for line in lines if line.startswith("cuda-toolkit"))
    assert toolkit.extras == {"cublas", "cudart", "cufft", "nvjitlink", "nvrtc"}
    assert not any("[ctk]" in line for line in lines)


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
