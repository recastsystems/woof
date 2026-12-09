"""The primitives the vectorised Noah-MP composition stands on.

Every claim in :mod:`woof.core.noahmp_slab_libm`'s docstring is a claim about
*bit patterns*, and each one is either measured here against
:mod:`woof.core.noahmp_libm` -- the scalar CPython transcription the
unmodified-WRF fixtures pin -- or it is not made.

Several of these tests carry a negative control, because the whole file is
one long assertion that array arithmetic can stand in for scalar arithmetic,
and a gate that has never been observed to fail is not evidence:

* ``cupy.minimum`` is shown FAILING the signed-zero comparison that
  :func:`~woof.core.noahmp_slab_libm.fmn` passes;
* rounding the FP64 ``pow`` once -- the obvious shim, and the exact wrong
  function the module docstring of :mod:`woof.core.noahmp_libm` quantifies
  -- is shown FAILING the same sweep the glibc ``powf`` wrapper passes, on
  every stack (the boundary-distance derivation is in that test);
* numpy's own float32 ``power`` is measured against the same sweep with a
  per-stack pinned verdict: it FAILS the sweep on every stack measured
  except numpy >= 2.5 on glibc >= 2.39, where it IS glibc ``powf`` and the
  measured verdict is exact agreement at all 24,582 points;
* CuPy's ``cupy.exp`` is shown FAILING the ``expf`` sweep.

Without those, "the wrapper matches" would be consistent with the gate
comparing nothing.
"""

from __future__ import annotations

import functools
import math
import platform

import numpy as np
import pytest

from conftest import requires_gpu

from woof.core import noahmp_libm as scalar
from woof.core.fp32_ulp import fp32_ulp_distance
from woof.core.noahmp_energy import _mn, _mx


def _differing_bits(a, b):
    """Boolean mask of lanes whose 32-bit patterns differ.

    The pass gates in this file mean *bit-for-bit* -- ``-0.0`` against
    ``+0.0`` must fail them -- so they compare patterns directly rather than
    through a ULP distance, which folds the two zeros onto one key.  The
    distance itself comes from :mod:`woof.core.fp32_ulp`, the one module
    allowed to derive the float32 total ordering; this file used to carry its
    own copy, with the exact sign error that module's docstring documents.
    """
    return a.view(np.int32) != b.view(np.int32)


# ---------------------------------------------------------------------------
# the arguments the composition actually evaluates
# ---------------------------------------------------------------------------

def _powf_arguments():
    """(base, exponent) pairs spanning ENERGY's and SFLX's live powf calls.

    :2057 ``UU**2.0`` and ``VV**2.0``; :2071 ``(BDSNO/100)**MFSNO``; :2186
    ``(1-SAT)**RSURF_EXP``; :2189 ``(1-SMCWLT/SMCMAX)**(2+3/BEXP)``; :2201
    ``(MAX(0.01,SH2O)/SMCMAX)**(-BEXP)``; :2338 ``(...)**0.25``.
    """
    rng = np.random.default_rng(20260727)
    bases = np.concatenate([
        rng.uniform(-30.0, 30.0, 4096),          # UU, VV
        rng.uniform(0.0, 6.0, 4096),             # BDSNO/100
        rng.uniform(0.0, 1.0, 4096),             # 1 - SAT
        rng.uniform(0.0, 1.0, 4096),             # 1 - SMCWLT/SMCMAX
        rng.uniform(0.01, 1.0, 4096),            # MAX(0.01,SH2O)/SMCMAX
        rng.uniform(1.0e4, 1.0e6, 4096),         # the TRAD quotient
        np.array([0.0, 1.0, 2.0, 0.5, 1.0e-6, 1.0e6]),
    ]).astype(np.float32)
    exponents = np.concatenate([
        np.full(4096, 2.0),
        rng.uniform(1.0, 5.0, 4096),             # MFSNO
        rng.uniform(1.0, 8.0, 4096),             # RSURF_EXP
        rng.uniform(2.1, 3.5, 4096),             # 2 + 3/BEXP
        rng.uniform(-12.0, -2.0, 4096),          # -BEXP
        np.full(4096, 0.25),
        np.array([2.0, 2.0, 0.25, 3.0, 0.25, 0.25]),
    ]).astype(np.float32)
    assert bases.shape == exponents.shape
    return bases, exponents


def _expf_arguments():
    """:2140 ``-(ELAI+ESAI)``, :2186's exponent, :2203's ``PSI*GRAV/(RW*TG)``."""
    rng = np.random.default_rng(20260728)
    return np.concatenate([
        rng.uniform(-8.0, 0.0, 8192),
        rng.uniform(-40.0, 4.0, 8192),
        np.array([0.0, -0.0, 1.0, -1.0, 88.0, -88.0]),
    ]).astype(np.float32)


def _tanhf_arguments():
    """:2072's ``SNOWH / (SCFFAC*FMELT)``, which is non-negative and unbounded."""
    rng = np.random.default_rng(20260729)
    return np.concatenate([
        rng.uniform(0.0, 25.0, 8192),
        rng.uniform(0.0, 1.0, 8192),
        np.array([0.0, 1.75, 1.7499999, 1.7500001, 22.0]),
    ]).astype(np.float32)


# ---------------------------------------------------------------------------
# the transcendentals
# ---------------------------------------------------------------------------

@requires_gpu
def test_powf_reproduces_the_scalar_glibc_transcription():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    bases, exponents = _powf_arguments()
    want = np.array([scalar.powf(b, e) for b, e in zip(bases, exponents)],
                    dtype=np.float32)
    got = cp.asnumpy(slab.slab_powf(cp.asarray(bases), cp.asarray(exponents)))
    bad = np.argwhere(_differing_bits(got, want)).ravel()
    assert bad.size == 0, (
        f"{bad.size}/{bases.size} powf arguments differ; first is "
        f"powf({bases[bad[0]]!r}, {exponents[bad[0]]!r})")


@functools.lru_cache(maxsize=1)
def _powf_sweep_reference():
    """The sweep and its transcription answers, computed once per session."""
    bases, exponents = _powf_arguments()
    want = np.array([scalar.powf(b, e) for b, e in zip(bases, exponents)],
                    dtype=np.float32)
    return bases, exponents, want


def _numpy_power_is_glibc_powf_here() -> bool:
    """Whether this stack is in the measured numpy-IS-powf class.

    Measured 2026-08-03 on the first user-zero stress run (RTX 4090 host,
    numpy 2.5.1, glibc 2.39, arwen-stress-4090): ``numpy.power`` on float32
    agreed with the glibc 2.39 ``powf`` transcription at ALL 24,582 sweep
    points -- numpy dispatches to the very powf this module transcribes, so
    on that class of stack the two are the same function and "fails the
    sweep" is not a fact about numpy that can be asserted.  Every stack
    measured before it (Windows UCRT numpy 2.2.6: 20 differing points,
    re-measured 2026-08-03) disagrees somewhere.

    The class also needs a CPU without numpy's AVX512_SKX dispatch: there
    numpy's float32 ``power`` is its own SIMD routine, not glibc's ``powf``.
    Measured 2026-12-08 on the release box (8 x RTX PRO 6000, Intel Xeon
    Platinum 8559C, AVX512_SKX, numpy 2.5.5, glibc 2.39): 4,539 sweep points
    differ; on the
    a development machine 5090 host (Intel Core Ultra 7 270K Plus, AVX2 only, the same
    numpy and glibc) none differ.
    """
    libc, version = platform.libc_ver()
    if libc != "glibc":
        return False
    try:
        from numpy._core._multiarray_umath import __cpu_features__ as features
    except ImportError:
        features = {}
    if features.get("AVX512_SKX"):
        return False
    try:
        glibc = tuple(int(part) for part in version.split(".")[:2])
        numpy_version = tuple(int(part)
                              for part in np.__version__.split(".")[:2])
    except ValueError:
        return False
    return glibc >= (2, 39) and numpy_version >= (2, 5)


@requires_gpu
def test_numpys_own_float32_power_fails_the_powf_sweep():
    """A per-stack pinned verdict on numpy's float32 ``power``.

    On every stack measured except one class, numpy's float32 ``power`` is
    not glibc's ``powf`` and must FAIL the sweep -- the original negative
    control, unchanged where it fires.  On numpy >= 2.5 over glibc >= 2.39
    the measured verdict is the opposite and is asserted exactly: numpy IS
    glibc powf there, agreement must be total, and this leg carries no
    discriminating power; the FP64-shim control below is the one that
    does, on every stack.  Either way the stack gets exactly one asserted
    expectation, so a stack behaving like neither measurement fails loudly
    and gets re-measured instead of being absorbed.
    """
    bases, exponents, want = _powf_sweep_reference()
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        naive = np.power(bases, exponents, dtype=np.float32)
    finite = np.isfinite(want) & np.isfinite(naive)
    differing = int((fp32_ulp_distance(naive[finite], want[finite]) != 0)
                    .sum())
    if _numpy_power_is_glibc_powf_here():
        assert differing == 0, (
            f"numpy {np.__version__} on {'.'.join(platform.libc_ver())} "
            f"disagreed with the glibc 2.39 powf transcription at "
            f"{differing} sweep points; the measured verdict for this "
            f"stack class (2026-08-03) is total agreement -- re-measure "
            f"and re-pin this stack rather than widening either branch")
        print("numpy.power IS glibc powf on this stack (0/%d differ); "
              "this leg has no discriminating power here and the FP64-shim "
              "control is the one guarding the sweep" % int(finite.sum()))
    else:
        assert differing > 0, (
            "numpy.power agreed with glibc powf everywhere in this sweep "
            "on a stack class where it was measured to differ, so the "
            "sweep cannot tell the two apart here; re-measure this stack "
            "and record its class in _numpy_power_is_glibc_powf_here")


@requires_gpu
def test_rounding_the_fp64_pow_once_fails_the_powf_sweep():
    """The stack-independent negative control for the powf sweep.

    The FP64-then-round shim -- ``f32(pow(x, y))`` computed in double --
    is the canonical wrong implementation here: it is what the MYNN lane
    uses, it is the obvious thing to write, and the module docstring of
    :mod:`woof.core.noahmp_libm` quantifies it at 0.065% disagreement
    over Noah-MP shapes because glibc's ``powf`` is NOT correctly rounded.
    If the sweep could not tell the shim from the transcription, agreement
    over the sweep would be consistent with the GPU gate comparing
    nothing.

    Unlike the numpy leg this control cannot stop firing when an
    environment upgrades, and that is checked by construction, not hoped:
    on the Windows reference box it fires at 18 of the 24,582 points, and
    at every one of those points the TRUE value of ``pow`` lies 2.7e4 to
    4.9e5 double-ULPs away from the FP32 rounding boundary that separates
    the shim's answer from the transcription's (measured with 60-digit
    decimal arithmetic, 2026-08-03).  Any platform ``pow`` within a few
    thousand double-ULPs of correct -- every libm in existence -- lands on
    the same side at all 18, so the control fires on every stack this
    suite can reach, glibc 2.39 included.
    """
    bases, exponents, want = _powf_sweep_reference()
    finite = np.isfinite(want)
    shim = want.copy()
    for i in np.argwhere(finite).ravel():
        shim[i] = np.float32(
            scalar.f32(math.pow(float(bases[i]), float(exponents[i]))))
    differing = int((shim[finite].view(np.int32)
                     != want[finite].view(np.int32)).sum())
    assert differing >= 1, (
        "rounding the FP64 pow once agreed with the glibc powf "
        "transcription at every sweep point, which contradicts the "
        "boundary-distance derivation in this docstring; something moved "
        "under the sweep -- re-measure before trusting it")
    print("FP64-shim control: %d/%d sweep points distinguish the shim "
          "from glibc powf" % (differing, int(finite.sum())))


@requires_gpu
def test_expf_reproduces_the_scalar_glibc_transcription():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    x = _expf_arguments()
    want = np.array([scalar.expf(v) for v in x], dtype=np.float32)
    got = cp.asnumpy(slab.slab_expf(cp.asarray(x)))
    bad = np.argwhere(_differing_bits(got, want)).ravel()
    assert bad.size == 0, (
        f"{bad.size}/{x.size} expf arguments differ; first is {x[bad[0]]!r}")


@requires_gpu
def test_cupys_own_exp_fails_the_expf_sweep():
    """The negative control for the test above."""
    import cupy as cp
    x = _expf_arguments()
    want = np.array([scalar.expf(v) for v in x], dtype=np.float32)
    naive = cp.asnumpy(cp.exp(cp.asarray(x)))
    assert (fp32_ulp_distance(naive, want) != 0).any(), (
        "cupy.exp agreed with glibc expf everywhere in this sweep, so the "
        "sweep cannot tell the two apart and proves nothing")


@requires_gpu
def test_tanhf_reproduces_the_scalar_glibc_transcription():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    x = _tanhf_arguments()
    want = np.array([scalar.tanhf(v) for v in x], dtype=np.float32)
    got = cp.asnumpy(slab.slab_tanhf(cp.asarray(x)))
    bad = np.argwhere(_differing_bits(got, want)).ravel()
    assert bad.size == 0, (
        f"{bad.size}/{x.size} tanhf arguments differ; first is {x[bad[0]]!r}")


@requires_gpu
def test_logf_reproduces_the_scalar_glibc_transcription():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    rng = np.random.default_rng(20260730)
    x = np.concatenate([rng.uniform(1e-6, 1e4, 8192),
                        np.array([1.0, 2.0, 0.5, 1e-6])]).astype(np.float32)
    want = np.array([scalar.logf(v) for v in x], dtype=np.float32)
    got = cp.asnumpy(slab.slab_logf(cp.asarray(x)))
    assert _differing_bits(got, want).sum() == 0


# ---------------------------------------------------------------------------
# the four operations that need no wrapper, and the two that do
# ---------------------------------------------------------------------------

@requires_gpu
@pytest.mark.parametrize("op", ["add", "sub", "mul", "div"])
def test_ieee_agreement(op):
    """``+ - * /`` in CuPy float32 ARE ``f32(a op b)`` in CPython.

    This is the claim the whole vectorised composition rests on: if it fails,
    no amount of care in the transcription can hold, and if it holds then the
    only operations needing a wrapper are the ones this module wraps.
    """
    import cupy as cp

    rng = np.random.default_rng(20260731)
    a = np.concatenate([
        rng.uniform(-1e4, 1e4, 20000),
        rng.uniform(-1e-4, 1e-4, 20000),
        np.array([0.0, -0.0, 1.0, -1.0, 3.0, 1e-30]),
    ]).astype(np.float32)
    b = np.concatenate([
        rng.uniform(-1e4, 1e4, 20000),
        rng.uniform(-1e-4, 1e-4, 20000),
        np.array([-0.0, 0.0, 3.0, 7.0, 7.0, 3.0]),
    ]).astype(np.float32)
    f = scalar.f32
    if op == "add":
        want = np.array([f(float(x) + float(y)) for x, y in zip(a, b)], np.float32)
        got = cp.asnumpy(cp.asarray(a) + cp.asarray(b))
    elif op == "sub":
        want = np.array([f(float(x) - float(y)) for x, y in zip(a, b)], np.float32)
        got = cp.asnumpy(cp.asarray(a) - cp.asarray(b))
    elif op == "mul":
        want = np.array([f(float(x) * float(y)) for x, y in zip(a, b)], np.float32)
        got = cp.asnumpy(cp.asarray(a) * cp.asarray(b))
    else:
        keep = b != 0.0
        a, b = a[keep], b[keep]
        want = np.array([f(float(x) / float(y)) for x, y in zip(a, b)], np.float32)
        got = cp.asnumpy(cp.asarray(a) / cp.asarray(b))
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))


@requires_gpu
def test_sqrt_agreement():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    rng = np.random.default_rng(20260801)
    x = np.concatenate([rng.uniform(0.0, 1e6, 20000),
                        np.array([0.0, 1.0, 2.0, 1e-30])]).astype(np.float32)
    want = np.array([scalar.sqrtf(v) for v in x], dtype=np.float32)
    got = cp.asnumpy(slab.slab_sqrtf(cp.asarray(x)))
    np.testing.assert_array_equal(got.view(np.int32), want.view(np.int32))


#: The tie inputs that separate ``a if a < b else b`` from ``cupy.minimum``.
_SIGNED_ZERO_PAIRS = ((0.0, -0.0), (-0.0, 0.0), (0.0, 0.0), (-0.0, -0.0))


@requires_gpu
def test_fmn_and_fmx_reproduce_the_scalar_tie_behaviour():
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    rng = np.random.default_rng(20260802)
    pairs = [(float(x), float(y)) for x, y in
             zip(rng.uniform(-5, 5, 4000).astype(np.float32),
                 rng.uniform(-5, 5, 4000).astype(np.float32))]
    pairs += list(_SIGNED_ZERO_PAIRS)
    a = np.array([p[0] for p in pairs], np.float32)
    b = np.array([p[1] for p in pairs], np.float32)
    want_mn = np.array([_mn(x, y) for x, y in pairs], np.float32)
    want_mx = np.array([_mx(x, y) for x, y in pairs], np.float32)
    got_mn = cp.asnumpy(slab.fmn(cp.asarray(a), cp.asarray(b)))
    got_mx = cp.asnumpy(slab.fmx(cp.asarray(a), cp.asarray(b)))
    np.testing.assert_array_equal(got_mn.view(np.int32), want_mn.view(np.int32))
    np.testing.assert_array_equal(got_mx.view(np.int32), want_mx.view(np.int32))


# ---------------------------------------------------------------------------
# the subnormal band, which is where the device libm was wrong
# ---------------------------------------------------------------------------

#: glibc's ``expf`` returns a binary32 **subnormal** for arguments in
#: ``[-103.616, -87.337)`` and zero below that.  ``__double2float_rn`` flushes
#: the whole band to zero on this toolchain, so ``r_exp`` and ``r_pow`` used to
#: disagree with the CPython authority there; ``nmp_d2f_rn`` in
#: ``noahmp_leaves.cu`` is the fix.  ENERGY's RHSUR (:2203) reaches this band
#: on very dry soil.
_SUBNORMAL_EXPF_BAND = (-103.61632918473205, -87.33654475125263)


@requires_gpu
def test_expf_is_bitwise_across_the_whole_subnormal_band():
    """Every FP32 argument whose ``expf`` is subnormal, not a sample of them."""
    import cupy as cp
    from woof.core import noahmp_slab_libm as slab

    lo, hi = _SUBNORMAL_EXPF_BAND
    lo_bits = np.float32(lo).view(np.int32)
    hi_bits = np.float32(hi).view(np.int32)
    # Negative floats: a larger magnitude is a larger unsigned bit pattern, so
    # walk the exponent/mantissa ladder between the two ends inclusive.
    bits = np.arange(min(lo_bits, hi_bits), max(lo_bits, hi_bits) + 1,
                     dtype=np.int32)
    x = bits.view(np.float32)
    assert x.size > 100000, f"the band collapsed to {x.size} arguments"
    want = np.array([scalar.expf(v) for v in x], dtype=np.float32)
    assert (want != 0.0).any() and (want < np.float32(1.1754944e-38)).all(), (
        "this band is supposed to be the subnormal results; it is not")
    got = cp.asnumpy(slab.slab_expf(cp.asarray(x)))
    bad = np.argwhere(got.view(np.int32) != want.view(np.int32)).ravel()
    assert bad.size == 0, (
        f"{bad.size}/{x.size} subnormal expf results differ; first is "
        f"expf({x[bad[0]]!r}): device {got[bad[0]]!r} vs glibc "
        f"{want[bad[0]]!r}")


@requires_gpu
def test_the_hardware_conversion_still_flushes_which_is_why_the_fix_exists():
    """The negative control for the fix, kept as a live measurement.

    The name says "hardware"; the flush is cupy's appended ``-ftz=true``.
    ``nmp_d2f_rn`` is worth its lines only while this route flushes; if a
    future toolchain stops, this test fails and the helper can be retired
    -- the outcome to want, and not something a comment could tell anyone.
    """
    import cupy as cp

    source = """
    extern "C" __global__
    void probe(const double *d, float *hardware, float *fixed, int n)
    {
        int t = blockIdx.x * blockDim.x + threadIdx.x;
        if (t >= n) return;
        double a = fabs(d[t]);
        hardware[t] = __double2float_rn(d[t]);
        if (a > 0.0 && a < 1.1754943508222875e-38) {
            double scaled = rint(a * 7.1362384635297994e+44);
            unsigned int m = (unsigned int)scaled;
            unsigned int s = (__double_as_longlong(d[t]) < 0LL)
                             ? 0x80000000u : 0u;
            fixed[t] = __uint_as_float(s | m);
        } else {
            fixed[t] = __double2float_rn(d[t]);
        }
    }
    """
    module = cp.RawModule(code=source, options=("-std=c++17",))
    module.compile()
    kernel = module.get_function("probe")
    values = np.array([6.0546e-39, 1.0e-45, -6.0546e-39, 1.6458e-38],
                      dtype=np.float64)
    want = values.astype(np.float32)
    device = cp.asarray(values)
    hardware = cp.empty(values.size, cp.float32)
    fixed = cp.empty(values.size, cp.float32)
    kernel((1,), (32,), (device, hardware, fixed, np.int32(values.size)))
    hardware = cp.asnumpy(hardware)
    fixed = cp.asnumpy(fixed)
    from woof import wrf_exact
    if wrf_exact.ENABLED:
        # GPUWM_WRF_EXACT=1 replaces cupy's -ftz=true with --ftz=false at
        # the NVRTC boundary (woof/wrf_exact.py), so the strict build has
        # no flush to observe: the measurement there is that it keeps the
        # subnormals.  Asserting the default route's flush under the strict
        # build failed this control on every strict run (W1, 2026-10-07).
        np.testing.assert_array_equal(hardware.view(np.int32),
                                      want.view(np.int32))
    else:
        assert (hardware.view(np.int32) != want.view(np.int32)).any(), (
            "__double2float_rn no longer flushes subnormals on this "
            "toolchain; nmp_d2f_rn in noahmp_leaves.cu can be retired")
    np.testing.assert_array_equal(fixed.view(np.int32), want.view(np.int32))


@requires_gpu
def test_cupy_minimum_fails_the_signed_zero_comparison():
    """The negative control that makes :func:`fmn` a decision, not a spelling.

    ``cupy.minimum`` is the obvious thing to write and it is wrong on exactly
    one of the four tie inputs.  Observed here so the ``where`` form is not
    mistaken for a stylistic preference.
    """
    import cupy as cp

    a = np.array([p[0] for p in _SIGNED_ZERO_PAIRS], np.float32)
    b = np.array([p[1] for p in _SIGNED_ZERO_PAIRS], np.float32)
    want = np.array([_mn(x, y) for x, y in _SIGNED_ZERO_PAIRS], np.float32)
    naive = cp.asnumpy(cp.minimum(cp.asarray(a), cp.asarray(b)))
    differing = naive.view(np.int32) != want.view(np.int32)
    assert differing.any(), (
        "cupy.minimum matched the scalar _mn on every tie, so this control "
        "proves nothing")
    # And name it: (-0.0, +0.0) is the pair that separates them.
    assert bool(differing[1]), (
        f"expected _mn(-0.0, +0.0) = {want[1]!r} to differ from "
        f"cupy.minimum's {naive[1]!r}")


@requires_gpu
@pytest.mark.parametrize("n", [0, 1, 17, 257])
def test_slot_copies_preserve_all_bits_and_strides(n):
    import cupy as cp
    from woof.core.noahmp_slab_libm import copy_slab_slots, split_slab_slots

    bits = np.array([0, 0x80000000, 1, 0x007fffff, 0x7fc12345,
                     0xff800000, 0x3f800000], dtype=np.uint32)
    source = cp.asarray(np.resize(bits, (max(n, 1), 7))).view(cp.float32)
    source = source[:n]
    scalar = cp.broadcast_to(cp.asarray(np.uint32(0x80000000)).view(cp.float32),
                             (n,))
    out = cp.zeros((n, 8), dtype=cp.float32)
    expected = cp.zeros_like(out)
    blocks = [(0, source[:, ::-2]), (4, scalar), (5, source[:, 1:4])]
    for start, value in blocks:
        width = 1 if value.ndim == 1 else value.shape[1]
        if width == 1:
            expected[:, start] = value
        else:
            expected[:, start:start+width] = value
    copy_slab_slots(out, blocks)
    np.testing.assert_array_equal(cp.asnumpy(out).view(np.uint32),
                                  cp.asnumpy(expected).view(np.uint32))
    specs = {"vector": (0, 4), "scalar": (4, 1), "tail": (5, 3)}
    result = split_slab_slots(out, specs)
    for name, (start, width) in specs.items():
        wanted = out[:, start] if width == 1 else out[:, start:start+width]
        assert result[name].flags.c_contiguous
        np.testing.assert_array_equal(cp.asnumpy(result[name]).view(np.uint32),
                                      cp.asnumpy(wanted).view(np.uint32))


@requires_gpu
def test_scattered_bit_copies_handle_strided_indices_and_layers():
    import cupy as cp
    from woof.core.noahmp_slab_libm import scatter_slab_fields

    indices = cp.asarray([[0, 1], [2, 4], [3, 0]], dtype=cp.int64)
    j, i = indices[:, 0], indices[:, 1]
    bits = cp.asarray([[1, 0x80000000, 0x7fc12345],
                       [0xff800000, 2, 0x007fffff],
                       [0x3f800000, 0, 0x80000001]], dtype=cp.uint32).view(cp.float32)
    targets = [cp.zeros((4, 5), cp.float32), cp.zeros((2, 4, 5), cp.float32)]
    expected = [array.copy() for array in targets]
    scalar, layers = bits[:, 0], bits[:, 1:]
    expected[0][j, i] = scalar
    expected[1][:, j, i] = layers.T
    scatter_slab_fields(j, i, [(targets[0], scalar), (targets[1], layers)])
    for actual, wanted in zip(targets, expected):
        np.testing.assert_array_equal(cp.asnumpy(actual).view(np.uint32),
                                      cp.asnumpy(wanted).view(np.uint32))
