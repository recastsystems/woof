"""WOOF_THOMPSON_F32 (experimental) runs the limiter the same run runs without it.

THE BREAKAGE THIS PREVENTS
--------------------------
* The aerosol-aware binary32 units (``mp_physics`` 28 and 38) were rewritten from the ordinary kernel
  files as written, so a fast run with the switch kept WRF's limiter, which creates water, while the same
  run without it ran the closed limiter (woof.core.thompson_closed): on one aerosol column test rain
  number was 6.2 percent off the default route.  Each unit and the shared header now carry the closed
  form before the binary32 rewrite, and WRF's with ``WOOF_THOMPSON_CLOSED=0``.
* The closed limiter's bound picks on compute capability 12.0 are inline PTX on binary64 bit patterns,
  which does not compile once the classic unit's ``double`` words are ``float``: the binary32 unit takes
  their portable branch.

Host only: the sources are composed, not compiled (tests/test_regional_fast_physics_gpu.py compiles
and runs them).
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from woof.core import kernels

KDIR = Path(kernels.__file__).resolve().parent
CLOSED = KDIR / "closed"
_IDENT = re.compile(r"\b[A-Za-z_]\w*\b")


def _door(monkeypatch, closed=None):
    """A fast-numerics process inside a WOOF-ArWen door (where the closed limiter holds by default)."""
    from woof import numerics
    import woof.wrf_exact as exact
    monkeypatch.setattr(numerics, "_mode", None)
    monkeypatch.setenv("GPUWM_NUMERICS", "fast")
    monkeypatch.setattr(exact, "ENABLED", False)
    monkeypatch.setenv("WOOF_FAST_DEFAULTS", "1")
    for var in ("GPUWM_WRF_EXACT", "WOOF_MICRO_W30", "WOOF_THOMPSON_CLOSED"):
        monkeypatch.delenv(var, raising=False)
    if closed is not None:
        monkeypatch.setenv("WOOF_THOMPSON_CLOSED", closed)


def _closed_only_names(file_name):
    """Identifiers the closed diff of ``file_name`` adds that the ordinary file does not hold."""
    ordinary = set(_IDENT.findall((KDIR / file_name).read_text(encoding="utf-8")))
    added = set()
    for line in (CLOSED / f"{file_name}.diff").read_text(encoding="utf-8").splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            code = line[1:].split("//", 1)[0]
            added |= set(_IDENT.findall(code))
    names = {n for n in added - ordinary if len(n) > 3 and not n.isupper()}
    assert names, file_name
    return names


def _rewrite_input(monkeypatch, unit):
    """The text the binary32 rewrite of aerosol unit ``unit`` is handed (the shared header, then the unit)."""
    from woof.core import thompson_f32
    seen = []
    real = thompson_f32._strip_comments_and_rewrite_f32
    monkeypatch.setattr(thompson_f32, "_strip_comments_and_rewrite_f32", lambda text: seen.append(text) or real(text))
    thompson_f32.rewrite_aerosol_source(unit, KDIR)
    assert len(seen) == 1
    return seen[0]


@pytest.mark.parametrize("unit,files", [
    ("thompson_aerosol_warm", ("thompson_aerosol_warm.cu", "thompson_aerosol_common.cuh")),
    ("thompson_aerosol_cold", ("thompson_aerosol_cold.cu", "thompson_aerosol_common.cuh")),
    ("thompson_aerosol_sat", ("thompson_aerosol_common.cuh",)),
    ("thompson_aerosol_sed", ("thompson_aerosol_common.cuh",)),
    ("thompson_aerosol_state", ("thompson_aerosol_common.cuh",)),
])
def test_binary32_aerosol_units_carry_the_limiter_the_run_runs(monkeypatch, unit, files):
    from woof.core import thompson_closed
    _door(monkeypatch)
    closed_input = _rewrite_input(monkeypatch, unit)
    _door(monkeypatch, closed="0")
    wrf_input = _rewrite_input(monkeypatch, unit)
    from woof.core.pass_bound import bounded
    for file_name in files:
        # The run compiles each file with its pass counts bounded (woof.core.pass_bound) on top of its form.
        ordinary = bounded((KDIR / file_name).read_text(encoding="utf-8"))
        closed = bounded(thompson_closed.patched(file_name, (KDIR / file_name).read_text(encoding="utf-8")))
        assert closed != ordinary, file_name
        assert closed in closed_input and ordinary not in closed_input, (unit, file_name)
        assert ordinary in wrf_input and closed not in wrf_input, (unit, file_name)


def test_binary32_classic_unit_carries_the_limiter_the_run_runs(monkeypatch):
    from woof.core import thompson_f32
    names = _closed_only_names("thompson.cu")
    _door(monkeypatch)
    closed = thompson_f32.rewrite_source(kernels.module_source("thompson"))
    assert names <= set(_IDENT.findall(closed))
    _door(monkeypatch, closed="0")
    wrf = thompson_f32.rewrite_source(kernels.module_source("thompson"))
    assert not names & set(_IDENT.findall(wrf))


_SM120_PICK = '''
__device__ __forceinline__ bool thc_isone(double x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200)
    unsigned int r;
    asm("{\\n\\t.reg .pred p;\\n\\t.reg .s64 b;\\n\\tmov.b64 b, %1;\\n\\t"
        "setp.eq.s64 p, b, 0x3FF0000000000000;\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}" : "=r"(r) : "d"(x));
    return r != 0u;
#else
    return x == 1.0;
#endif
}
extern "C" __global__ void k(double* a, float dt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    if (thc_isone(a[0])) return;
#endif
    a[0] = fmax(0.0, a[0]);
}
'''


def test_binary32_classic_unit_takes_the_portable_branch_of_the_compute_12_picks():
    from woof.core import thompson_f32
    out = thompson_f32.rewrite_source(_SM120_PICK)
    assert "1200" not in out
    assert out.count("defined(__CUDA_ARCH__) && (0)") == 1 and out.count("defined(__CUDA_ARCH__) && 0") == 1
    assert "return x == 1.0f;" in out and "bool thc_isone(float x)" in out
