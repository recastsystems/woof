"""An install whose compiler refuses a repeated flag runs the same forecast.

THE BREAKAGE (21 Dec 2026): a 3 km hrrrv5 forecast in an install with PyTorch 2.10.0, whose NVRTC is 12.8.93, stopped
before its first step: "--fmad (-fmad) defined more than once".  The binary32 columns name their own flags after the
cache's, and only NVRTC 12.9 and later take the last of two.
"""

from __future__ import annotations

from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from woof.hex import numerics                                     # noqa: E402
from woof.hex.cuda_backend import compile_contract as contract    # noqa: E402

#: What the binary32 columns of the RRFS suites ask for (mpasphys/rrfs/driver_rrfs.py, raw_kernel).
COLUMN = (*numerics.FAST_KERNEL_BASE, "--fmad=true", "--ftz=true", "--prec-div=false", "--prec-sqrt=false")


def _compiler():
    """CuPy's compiler module over an NVRTC 12.8: a flag given twice is refused."""
    class Program:
        def compile(self, options=(), log_stream=None):
            names = [option.lstrip("-").split("=")[0] for option in options if not option.startswith(("-D", "-I"))]
            for name in names:
                if names.count(name) > 1:
                    raise RuntimeError(f"nvrtc: error: --{name} (-{name}) defined more than once")
            return tuple(options)
    return types.SimpleNamespace(_NVRTCProgram=Program,
                                 _compile_using_nvrtc_no_warning=lambda source, options=(), *a, **k:
                                 Program().compile(options))


def test_the_columns_compile_on_a_compiler_that_refuses_repeats():
    compiler = _compiler()
    with pytest.raises(RuntimeError, match="fmad"):
        compiler._NVRTCProgram().compile(COLUMN)
    contract._install_capture_hook(compiler)
    contract._install_capture_hook(compiler)         # a second capture adds no second wrapper
    seen = compiler._compile_using_nvrtc_no_warning("source", COLUMN)
    assert sorted(seen) == sorted(set(COLUMN))
    assert not hasattr(compiler._NVRTCProgram.compile.__wrapped__, "__wrapped__")


def test_the_last_value_stands_and_definitions_stay():
    given = ("--std=c++17", "--fmad=false", "-DA=1", "-I/x", "-DA=1", "-ftz=true", "--fmad=true", "--ftz=false", "-I/x")
    assert contract.one_value_each(given) == ("--std=c++17", "-DA=1", "-I/x", "-DA=1", "--fmad=true", "--ftz=false", "-I/x")
