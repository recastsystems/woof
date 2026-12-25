# SPDX-License-Identifier: Apache-2.0
"""The binary32 pass on two shapes TEMPO's plain column has: a routine of a struct named like a libm routine, and a local
pointer that starts out null.

THE BREAKAGE THESE PREVENT: TEMPO's ``tcplx tc_sqrt(tcplx a)`` became ``return sqrtf((float)(a));`` and its
``const double* ncsave = nullptr;`` became ``const auto* ncsave = nullptr;``.  Neither compiles, so every default run
that compiled the plain column (v3.0.3, and a binary32 v3.2.5 run's effective radii) took the whole module in binary64
and printed a note saying so.
"""
import re

import pytest

from woof import fp32_source

SOURCE = r"""
struct cplx { double re, im; };
__device__ cplx c_make(double re, double im) { cplx z; z.re = re; z.im = im; return z; }
__device__ cplx tc_sqrt(cplx a) {
  double r = hypot(a.re, a.im);
  if (r == 0.0) return c_make(0.0, 0.0);
  double t = sqrt(0.5 * (r + a.re));
  return c_make(t, a.im / (2.0 * t));
}
__device__ double tc_cbrt(double x) { double y = cbrt(x); return y; }
extern "C" __global__ void k(const double* x, double* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double w[4];
  const double* keep = nullptr;
  if (x[i] > 0.0) { w[0] = x[i]; keep = w; }
  cplx z = tc_sqrt(c_make(x[i], 1.0));
  y[i] = z.re + (keep != nullptr ? keep[0] : 0.0) + tc_cbrt(x[i]);
}
"""


def _binary32():
    text, report = fp32_source.rewrite_report(SOURCE, ("-std=c++17",))
    assert fp32_source.MARKER in text
    return text, report


def test_a_struct_routine_named_like_a_libm_routine_keeps_its_body():
    text, report = _binary32()
    assert "sqrtf((float)(a))" not in text
    body = text[text.index("tc_sqrt("):]
    body = body[:body.index("\n}") + 2]
    assert "sqrtf(" in body and "hypotf(" in body, body
    # a scalar routine of the same family is still the libm call
    assert "tc_cbrt" in report.get("shims", []), report.get("shims")


def test_a_local_pointer_that_starts_null_takes_the_binary32_word():
    text, _ = _binary32()
    assert not re.search(r"\bauto\s*\*\s*keep\b", text), text
    assert re.search(r"\bconst\s+float\s*\*\s*keep\s*=\s*nullptr\s*;", text), text


def test_the_binary32_form_compiles():
    compiler = pytest.importorskip("cupy.cuda.compiler")
    text, _ = _binary32()
    try:
        compiler.compile_using_nvrtc(text, ("-std=c++17",), "120")
    except Exception as error:  # noqa: BLE001
        if type(error).__name__ == "CompileException":
            raise
        pytest.skip(f"no NVRTC here: {error}")
