"""One `cases` module per oracle folder, whatever ran before in the same pytest process.

tools/wrf_diffusion_oracle and tools/nssl2_wrf461_variant_oracle each hold a cases.py, and their
modules import it by the bare name ``cases``, some of them lazily inside functions.  In one pytest
process the first folder's module stays in sys.modules["cases"] and the other folder's imports read
it: on the 3.0.15 E3 GPU leg, lane 37 collected tests/test_nssl2_cd_carry_parity.py before
tests/test_km1_wrf461_oracle.py, and km1_oracle.py's ``from cases import core, pad2, pad3`` got
the NSSL module and raised ImportError.

pin() loads a folder's cases.py once, under its own module name, and makes it sys.modules["cases"];
the diffusion-oracle test files pin before every test (an autouse fixture).  The NSSL test files
borrow their folder for their collection-time imports and for each test (isolated()), then give
``cases`` and their folder on sys.path back, so a file that never pins (the sealed
tests/test_diffusion_drivers_wrf471_parity.py) still resolves the bare name to the diffusion oracle.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType


def pin(tool_dir) -> ModuleType:
    tool_dir = Path(tool_dir).resolve()
    name = f"_oracle_cases__{tool_dir.name}"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, tool_dir / "cases.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    sys.modules["cases"] = module
    return module


def borrow(tool_dir):
    """Pin tool_dir's cases and put tool_dir first on sys.path; give_back() undoes both."""
    before = sys.modules.get("cases")
    sys.path.insert(0, str(Path(tool_dir).resolve()))
    pin(tool_dir)
    return (os.path.realpath(tool_dir), before)


def give_back(token) -> None:
    real, before = token
    sys.path[:] = [p for p in sys.path if not p or os.path.realpath(p) != real]
    if before is None:
        sys.modules.pop("cases", None)
    else:
        sys.modules["cases"] = before


@contextmanager
def isolated(tool_dir):
    token = borrow(tool_dir)
    try:
        yield sys.modules["cases"]
    finally:
        give_back(token)
