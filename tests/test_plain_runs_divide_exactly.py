"""Every run divides with correct rounding: no quick division, no compiler option that brings it.  No card.

THE BREAKAGE THIS PREVENTS (21 Dec 2026): CUDA's quick division, and the division ``--use_fast_math`` and
``--prec-div=false`` select, lean one way.  On built columns, against exact division, BouLac and k-epsilon heated the air
0.007 K a day too little on average, EEPS 0.003 too much, and the legacy RRTMG's reflected sun stood 0.0016 W/m2 too
high.  woof/numerics.py has always said that IEEE division stays; this holds the source to it, in strict numerics too."""
import re
from pathlib import Path

import pytest

from woof import numerics
from woof.core import kernels, rrtmg_fast

QUICK = re.compile(r"__fdividef\s*\(")
UNITS = sorted(path.stem for path in kernels._KDIR.glob("*.cu"))


@pytest.fixture(params=("fast", "strict"))
def mode(request, monkeypatch):
    monkeypatch.setenv("GPUWM_NUMERICS", request.param)
    monkeypatch.setattr(numerics, "_mode", request.param)


def test_no_unit_divides_quickly(mode):
    asks = [name for name in UNITS if QUICK.search(kernels.module_source(name))]
    asks += [f"{name} {option}" for name in UNITS for option in kernels.module_options(name)
             if option.lstrip("-") in ("use_fast_math", "prec-div=false", "prec-sqrt=false")]
    assert not asks, asks


def test_no_scheme_file_divides_quickly():
    """The headers and the units composed outside the loader too (woof/core/nssl1.py)."""
    core = Path(kernels.__file__).resolve().parents[1]
    holds = {path.relative_to(core).as_posix() for path in core.rglob("*") if path.suffix in (".cu", ".cuh", ".diff", ".py")
             and QUICK.search(path.read_text(encoding="utf-8"))}
    assert not holds, holds


def test_the_fast_shortwave_divides_exactly():
    assert not QUICK.search(rrtmg_fast._SW_FAST_WORDS)


def test_tke_edmf_in_binary32_divides_exactly():
    """With ``--use_fast_math`` the binary32 SA-TKE-EDMF column heated the air 0.0085 K a day too little on average, and a
    wind tendency was off by up to 11 percent of the tendency's root mean square."""
    from woof.core import satmedmf_fast
    assert "--use_fast_math" not in satmedmf_fast.compile_options()
