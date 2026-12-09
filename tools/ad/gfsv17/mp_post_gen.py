#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of the gfs_v17 step after the microphysics (experimental).

    python tools/ad/gfsv17/mp_post_gen.py --generator PATH            write woof/ad/gfs_v17/mp_post/
    python tools/ad/gfsv17/mp_post_gen.py --generator PATH --check    fail on any byte that differs

THE INPUT.  ``woof/core/kernels/gfs_mp_post.cu`` as the engine compiles it, its two entries the forecast's host
launches after TEMPO (:meth:`woof.core.gfs_v17_host.GfsV17Host.after_microphysics`):
``gfs_mp_generic_post_tempo`` (GFS_MP_generic_post) and ``gfs_maximum_hourly`` (maximum_hourly_diagnostics).  The C
preprocessor resolves the file's round-to-nearest macros (``cpp -P``), so the generator sees the operations NVRTC
compiles; then ``tools/ad/cuda-ad-gen`` writes ``gfs_mp_post_tl.cu``, ``gfs_mp_post_ad.cu`` and
``gfs_mp_post_ad_meta.json``.  The forward file is never changed.

THREE MECHANICAL REWRITES of the derivative copy, each counted (a forward text that no longer has exactly these
words stops the generation):

* the tracer argument ``q`` is an array of pointers in the forward (qv, then the condensates).  The generator
  differentiates array parameters, not arrays behind a pointer table, so the derivative copy takes one array
  ``(1 + nncl, level, column)`` holding the same fields in the same order: the parameter's declaration and its two
  reads are rewritten (:data:`REWRITES`).  The arithmetic is the forward's.
* the snow-fraction quotient (``GFS_MP_generic_post.F90:497-517``) reads ``snow0[i] + ice0[i] + graupel0[i]`` and
  (when ``tsfc[i] < 273.15``) ``rainc[i]`` in both numerator and denominator.  Differentiating ``num / total`` naively
  splits each shared input across ``+1/total`` and ``-sr_out/total``: on pure-frozen columns (``sr_out == 1``) the
  two huge opposite reverse leaves perturb downstream accumulation/bucket cotangents (182.54x independent-pair floor
  at 120 km), and on near-one columns (``0 < rain0 << rainc``) or mixed directions (``d_rain0 << d_rainc``) separate
  rounding of the two large terms still breaks TL/AD transpose.  The counted rewrite routes this block through
  ``gfs_snow_ratio`` (:data:`REWRITES`, :data:`DERIVATIVE_RULES`), which evaluates the exact forward binary64 primal
  ``total`` and ``sr_out`` in the original addition order and applies the shared-input coefficient
  ``(liquid / total) / total`` (``liquid`` = the inputs only in the denominator: ``rain0``, and ``rainc`` when warm;
  ``1 - s`` would round to 0 on near-one columns and lose that direction) and the denominator-only coefficient
  ``-s / total`` identically in both TL and AD, so no input ever enters both terms.  A total so small that a
  coefficient overflows (only possible with ``rainmin <= 0``, e.g. a subnormal total) has no representable
  derivative: both coefficients are 0 there in both modes, never inf or NaN.
* ``glibc_exp`` and ``glibc_pow`` (the engine's glibc-equal routines of ``glibc_flt64.cuh``, which the forward
  module includes) are named to the generator by one-line stand-ins so it attaches their analytic derivative; in
  the generated files each stand-in's body is then replaced by a call of the real routine, and the files are
  compiled with the real header in front (``--pre-include``).  The generator's wrapper of such a routine takes the
  VALUE from the routine in binary32 and from the plain library function in binary64 (the form its float32 families
  need); these kernels are binary64, so the wrapper's binary64 value is named to the routine too
  (:data:`WRAPPERS`).  Every value is then the forward's (the plain ``exp`` differs from the glibc-equal one in the
  last place in about 6 % of real columns' relative humidities: found on 8,192 real 120 km columns).

ROLES.  Active inputs: the step's precipitation amounts, the 2 m and 10 m fields, pressure, layer thickness, the
tracers, geopotential and temperature.  ``lsmask`` and ``htop`` (a mask and a level index) are passive.  The
running accumulations, the buckets, the hourly maxima and the reflectivity are in-out.

PIN.  ``MANIFEST.json`` holds the forward file's sha256; tests/test_ad_gfs_v17_after_microphysics.py fails when the
forward changes under its twin (regenerate and re-prove).  A developer tool; nothing is generated at run time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FWD = ROOT / "woof" / "core" / "kernels" / "gfs_mp_post.cu"
OUT = ROOT / "woof" / "ad" / "gfs_v17" / "mp_post"
STEM = "gfs_mp_post"
LABEL = "woof/core/kernels/gfs_mp_post.cu"
KERNELS = ("gfs_mp_generic_post_tempo", "gfs_maximum_hourly")
NOTICE = ("generated from woof's port of ccpp-physics 8b1a0085 GFS_MP_generic_post.F90 and "
          "maximum_hourly_diagnostics.F90 (Apache-2.0, NOAA, UCAR/NCAR, CU/CIRES)")

#: (forward words, derivative-copy words, how many times the forward has them)
REWRITES = (
    ("const double* const* __restrict__ q,", "const double* __restrict__ q,", 1),
    ("w = __dadd_rn((w),(q[c][ik]));", "w = __dadd_rn((w),(q[(long long)c * levs * ncol + ik]));", 1),
    ("__dadd_rn((q[0][ik]),(w))", "__dadd_rn((q[ik]),(w))", 1),
    (
        "        double sr_out = zero, csnow;\n"
        "        if (tsfc[i] >= 273.15) csnow = zero; else csnow = rainc[i];\n"
        "        double total = __dadd_rn((__dadd_rn((__dadd_rn((__dadd_rn((snow0[i]),(ice0[i]))),(graupel0[i]))),(rain0[i]))),(rainc[i]));\n"
        "        if (total > rainmin) sr_out = __ddiv_rn((__dadd_rn((__dadd_rn((__dadd_rn((snow0[i]),(ice0[i]))),(graupel0[i]))),(csnow))),(total));",
        "        double _ad_frozen = __dadd_rn((__dadd_rn((snow0[i]),(ice0[i]))),(graupel0[i]));\n"
        "        double sr_out = gfs_snow_ratio(_ad_frozen, rain0[i], rainc[i], tsfc[i], rainmin);",
        1,
    ),
)

#: stand-in helper for the snow-fraction quotient; replaced after cuda-ad-gen with a branch-aware derivative rule
#: that evaluates the exact forward binary64 primal and uses identical liquid / total**2 and -s / total weights in TL/AD
SR_STANDIN = "__device__ __forceinline__ double gfs_snow_ratio(double frozen, double r0, double rc, double tsfc, double rainmin) { return 0.0; }"
SR_GENERATED_STUB = "__device__ inline ad_t gfs_snow_ratio(ad_t frozen, ad_t r0, ad_t rc, ad_t tsfc, ad_t rainmin) { return 0.0; }"
SR_GENERATED_RULE = (
    "template <typename T>\n"
    "__device__ __forceinline__ ad::Dual<T> _ad_sr_combine("
    "double s, const ad::Dual<T>& a, double wa, const ad::Dual<T>& b, double wb) {\n"
    "    const T ta = static_cast<T>(wa), tb = static_cast<T>(wb);\n"
    "    const T ds = ((ta != T(0) && a.d != T(0)) ? (ta * a.d) : T(0))\n"
    "               + ((tb != T(0) && b.d != T(0)) ? (tb * b.d) : T(0));\n"
    "    return ad::Dual<T>(static_cast<T>(s), ds);\n"
    "}\n"
    "template <typename T>\n"
    "__device__ __forceinline__ ad::RevVar<T> _ad_sr_combine("
    "double s, const ad::RevVar<T>& a, double wa, const ad::RevVar<T>& b, double wb) {\n"
    "    return ad::rev_binary(a, b, static_cast<T>(s), static_cast<T>(wa), static_cast<T>(wb));\n"
    "}\n"
    "__device__ inline ad_t gfs_snow_ratio(ad_t frozen, ad_t r0, ad_t rc, ad_t tsfc, ad_t rainmin) {\n"
    "    const bool warm = (ad::ad_val(tsfc) >= 273.15);\n"
    "    const double fv = ad::ad_val(frozen), r0v = ad::ad_val(r0), rcv = ad::ad_val(rc);\n"
    "    const double total = ::__dadd_rn(::__dadd_rn(fv, r0v), rcv);\n"
    "    if (!(total > ad::ad_val(rainmin))) return ad_t(0.0);\n"
    "    const double num = ::__dadd_rn(fv, warm ? 0.0 : rcv);\n"
    "    const double s = ::__ddiv_rn(num, total);\n"
    "    const double liq = warm ? ::__dadd_rn(r0v, rcv) : r0v;\n"
    "    double w_shared = ::__ddiv_rn(::__ddiv_rn(liq, total), total);\n"
    "    double w_denom = -::__ddiv_rn(s, total);\n"
    "    if (!(isfinite(w_shared) && isfinite(w_denom))) { w_shared = 0.0; w_denom = 0.0; }\n"
    "    const ad_t shared = warm ? frozen : __dadd_rn(frozen, rc);\n"
    "    const ad_t denom_only = warm ? __dadd_rn(r0, rc) : r0;\n"
    "    return _ad_sr_combine(s, shared, w_shared, denom_only, w_denom);\n"
    "}"
)
DERIVATIVE_RULES = ((SR_GENERATED_STUB, SR_GENERATED_RULE),)
#: the stand-ins that name the engine's glibc-equal routines to the generator, and what replaces each in its
#: output: the call of the real routine (glibc_flt64.cuh, in front of the generated file when it is compiled)
STANDINS = (
    ("__device__ __forceinline__ double glibc_exp(double x) { return exp(x); }",
     "__device__ __forceinline__ double glibc_exp(double x) { return ::glibc_exp(x); }"),
    ("__device__ __forceinline__ double glibc_pow(double x, double y) { return pow(x, y); }",
     "__device__ __forceinline__ double glibc_pow(double x, double y) { return ::glibc_pow(x, y); }"),
)

#: the generator's math wrappers: (as generated, with the binary64 value from the forward's routine), per mode
WRAPPERS = (
    ("AD_WRAP_UNARY_MATH_{m}(glibc_exp, glibc_exp, ad::p_exp, v)",
     "AD_WRAP_UNARY_MATH_{m}(glibc_exp, glibc_exp, glibc_exp, v)"),
    ("AD_WRAP_POW_MATH_{m}(glibc_pow, glibc_pow, ad::p_pow)",
     "AD_WRAP_POW_MATH_{m}(glibc_pow, glibc_pow, glibc_pow)"),
)

SPEC = {
    "gfs_mp_generic_post_tempo": {"args": {
        **{n: "in" for n in ("rainc", "rain1", "rain0", "snow0", "ice0", "graupel0", "tsfc", "t2m", "dpt2m",
                             "u10m", "v10m", "prsl", "del", "q", "phil", "gt0")},
        **{n: "passive" for n in ("lsmask", "htop")},
        **{n: "inout" for n in ("refl_10cm", "acc", "buckets")},
        **{n: "out" for n in ("rain", "tprcp", "ice", "snow", "graupel", "srflag", "prv", "pwat")}}},
    "gfs_maximum_hourly": {"args": {
        **{n: "in" for n in ("u10m", "v10m", "pgr", "gt0", "t2m", "q2m", "rain")},
        "mx": "inout"}},
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ForwardMoved(RuntimeError):
    """The forward text no longer has the words a counted rewrite expects."""


def derivative_copy() -> str:
    text = subprocess.run(["cpp", "-P", "-x", "c++", str(FWD)], check=True, capture_output=True, text=True).stdout
    out = []
    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith('extern "C" __global__') and not any(f" {k}(" in s for k in KERNELS):
            break            # the entries are in file order; what follows the two kept ones is another scheme's
        out.append(line)
    text = "\n".join(out) + "\n"
    for old, new, count in REWRITES:
        found = text.count(old)
        if found != count:
            raise ForwardMoved(f"{LABEL}: expected {count} of {old!r} in the preprocessed forward, found {found}")
        text = text.replace(old, new)
    return "\n".join([*(s for s, _ in STANDINS), SR_STANDIN]) + "\n" + text


def generate(generator: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pp = Path(tmp) / f"{STEM}_pp.cu"
        pp.write_text(derivative_copy(), encoding="utf-8")
        sp = Path(tmp) / f"{STEM}_spec.json"
        sp.write_text(json.dumps({"kernels": SPEC}), encoding="utf-8")
        cmd = [str(generator), "--input", str(pp), "--all", "--spec", str(sp), "--out-dir", str(out),
               "--scalar-type", "double", "--stem", STEM, "--source-label", LABEL, "--source-sha256", sha256(FWD),
               "--notice", NOTICE, "--strip-comments"]
        done = subprocess.run(cmd, capture_output=True, text=True)
        if done.returncode != 0:
            raise RuntimeError(f"cuda-ad-gen rc {done.returncode}: {done.stderr.strip() or done.stdout.strip()}")
    for mode in ("tl", "ad"):
        path = out / f"{STEM}_{mode}.cu"
        text = path.read_text(encoding="utf-8")
        for line, real in STANDINS:
            if text.count(line) != 1:
                raise RuntimeError(f"{path.name}: expected the stand-in once: {line}")
            text = text.replace(line, real)
        for made, wanted in WRAPPERS:
            made, wanted = made.format(m=mode.upper()), wanted.format(m=mode.upper())
            if text.count(made) != 1:
                raise RuntimeError(f"{path.name}: expected the math wrapper once: {made}")
            text = text.replace(made, wanted)
        for stub, rule in DERIVATIVE_RULES:
            if text.count(stub) != 1:
                raise RuntimeError(f"{path.name}: expected the derivative rule stub once: {stub}")
            text = text.replace(stub, rule)
        path.write_text(text, encoding="utf-8")
    manifest = {
        "what": ("Tangent-linear and adjoint kernels of the gfs_v17 step after the microphysics (GFS_MP_generic_post "
                 "and maximum_hourly_diagnostics), generated by tools/ad/gfsv17/mp_post_gen.py with "
                 "tools/ad/cuda-ad-gen from the engine's forward kernel; compiled with glibc_flt64.cuh in front."),
        "stem": STEM, "forward": LABEL, "forward_sha256": sha256(FWD), "kernels": list(KERNELS),
        "rewrites": [{"forward": o, "derivative_copy": n, "count": c} for o, n, c in REWRITES],
        "standins": [{"generator_input": s, "generated_file": r} for s, r in STANDINS],
        "math_wrappers": [{"as_generated": a, "generated_file": b} for a, b in WRAPPERS],
        "derivative_rules": [{"as_generated": a, "generated_file": b} for a, b in DERIVATIVE_RULES],
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--generator", required=True, type=Path, help="a built tools/ad/cuda-ad-gen")
    ap.add_argument("--check", action="store_true",
                    help="regenerate into a temporary folder; fail on any byte that differs")
    a = ap.parse_args(argv)
    if not a.check:
        generate(a.generator, OUT)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        generate(a.generator, Path(tmp))
        bad = [p.name for p in sorted(Path(tmp).iterdir())
               if not (OUT / p.name).is_file() or (OUT / p.name).read_bytes() != p.read_bytes()]
    if bad:
        print("the after-microphysics derivative kernels differ from a fresh generation:", ", ".join(bad))
        return 1
    print("the after-microphysics derivative kernels match a fresh generation")
    return 0


if __name__ == "__main__":
    sys.exit(main())
