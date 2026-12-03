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

TWO MECHANICAL REWRITES of the derivative copy, each counted (a forward text that no longer has exactly these
words stops the generation):

* the tracer argument ``q`` is an array of pointers in the forward (qv, then the condensates).  The generator
  differentiates array parameters, not arrays behind a pointer table, so the derivative copy takes one array
  ``(1 + nncl, level, column)`` holding the same fields in the same order: the parameter's declaration and its two
  reads are rewritten (:data:`REWRITES`).  The arithmetic is the forward's.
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
)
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
    return "\n".join(s for s, _ in STANDINS) + "\n" + text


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
        path.write_text(text, encoding="utf-8")
    manifest = {
        "what": ("Tangent-linear and adjoint kernels of the gfs_v17 step after the microphysics (GFS_MP_generic_post "
                 "and maximum_hourly_diagnostics), generated by tools/ad/gfsv17/mp_post_gen.py with "
                 "tools/ad/cuda-ad-gen from the engine's forward kernel; compiled with glibc_flt64.cuh in front."),
        "stem": STEM, "forward": LABEL, "forward_sha256": sha256(FWD), "kernels": list(KERNELS),
        "rewrites": [{"forward": o, "derivative_copy": n, "count": c} for o, n, c in REWRITES],
        "standins": [{"generator_input": s, "generated_file": r} for s, r in STANDINS],
        "math_wrappers": [{"as_generated": a, "generated_file": b} for a, b in WRAPPERS],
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
