# SPDX-License-Identifier: Apache-2.0
"""Generate the executed-branch tangent-linear / adjoint source of the engine's TEMPO v3.2.5 column
(the column tempo_profile "gfs_v17" runs) from the forward's own headers.

House method (hex tree/ad/phys/tempo/gen, the hrrrv5 TEMPO image): the forward text is kept as it is;
a second copy of the column code, from TEMPO's ``ty_tend`` block to the end of the composed headers, is
placed in ``namespace adt`` with every ``double`` / ``float`` token replaced by ``AR<double>`` /
``AR<float>``.  The active copy uses ``adreal_compact.cuh`` (bit-for-bit identical primals and exact
binary64 derivatives, with algebraic zero/identity pruning, 7 compact opcodes, jagged per-column
storage, optional branch/int logging, and ``AdHoldScope`` for regularized mode), while the hex house
tape ``adreal.cuh`` stays pinned byte-for-byte alongside it.

Named rules on top of the token rewrite (each counted in the manifest):
* ``device_only``: TEMPO_HD / TEMPO_HDN are ``__device__`` in the active copy;
* ``noinline_helpers``: ``TEMPO_HDN inline`` helpers are ``__device__ __noinline__`` (cuts compile
  time ~20x and lowers register pressure with bit-identical IEEE 754 binary64 primals);
* ``undef_before_define``: a macro the copy redefines is undefined first;
* ``drop_pragma_once``: ``#pragma once`` lines of the composed headers are not repeated;
* ``held_precip_scopes`` (opt-in ``regularized=True`` / ``held_precip=True``, default OFF): inserts
  ``AdHoldScope _ad_hold;`` at the entry of the nonlinear precipitation/collection/sedimentation
  microphysics helpers so their rates stay bit-exact on the base trajectory while their noisy
  switch-laden derivatives are detached, leaving T, qv, and smooth cloud saturation adjustment active.

The forward headers are pinned by sha256 (FORWARD_PINS); a later edit of the forward makes
:func:`generate` refuse until the pins are re-derived with the twin's gates re-run.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "v3.2.5"
#: Forward sources of the column tempo_profile "gfs_v17" runs (tempo_runtime.kernel_dir("v3.2.5")).
FORWARD_FILES = ("tempo_common.cuh", "tempo_processes.cuh", "tempo_column.cuh", "tempo_diags.cuh",
                 "../glibc_flt64.cuh")
#: sha256 of each forward file at the twin's derivation.  Filled by --pin.
FORWARD_PINS: dict[str, str] = json.loads((HERE / "PINS.json").read_text())["forward"] \
    if (HERE / "PINS.json").exists() else {}
ADREAL_HEX_SHA256 = "PINNED_IN_PINS_JSON"
START_MARKER = "// ty_tend: process rates, real(dp)."

#: Precipitation/collection/sedimentation helpers held (tangent/adjoint detached, exact primal kept)
#: under the opt-in ``regularized=True`` (``held_precip=True``) mode.  Thermodynamics and smooth
#: ``cloud_condensation`` saturation adjustment remain active.
HELD_PRECIP_FUNCTIONS = (
    "warm_rain",
    "rain_snow_rain_graupel",
    "ice_nucleation",
    "ice_processes",
    "riming",
    "melting",
    "aerosol_scavenging",
    "check_over_depletion",
    "sum_tendencies",
    "rain_evaporation",
    "rain_fallspeed",
    "hail_fallspeed",
    "graupel_fallspeed",
    "snow_fallspeed",
    "ice_fallspeed",
    "cloud_fallspeed",
    "semilagrangian_sedimentation",
    "rain_check_and_update",
    "ice_check_and_update",
    "snow_check_and_update",
    "graupel_check_and_update",
    "hail_check_and_update",
    "snow_moments",
    "init_water_friendly_aerosols",
    "init_ice_friendly_aerosols",
)
_HELD_RE = re.compile(
    r"^\s*(?:TEMPO_HDN\s+inline|TEMPO_HD|__device__\s+__noinline__)\s+(?:void|double|int|AR<double>)\s+("
    + "|".join(HELD_PRECIP_FUNCTIONS)
    + r")\s*\("
)


def engine_spelling(text: str) -> str:
    """Recast WOOF: generated text as the engine spells it, its package name in the header line (woof -> gpuwm).

    The output pins are the engine's, taken where the twin was proven; only that line differs here.  THE BREAKAGE:
    without it both twins read as changed since their proof in an installation whose forward and generator are the
    proven ones.
    """
    return re.sub(r"(?<![\w-])woof\b", "gpuwm", text)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def kernel_dir() -> Path:
    from woof.core.tempo_runtime import kernel_dir as kd
    return kd(VERSION)


def forward_digests(directory: Path | None = None) -> dict[str, str]:
    d = directory or kernel_dir()
    return {name: _sha((d / name).read_bytes()) for name in FORWARD_FILES}


#: The forward of driver.cuh's tempo_gfs_ad_radii_record: tempo_runtime's kernel tempo_gfs_radii (GFS v17's TEMPO
#: radii for radiation), pinned by the sha256 of its text so a change to it refuses generate().
RADII_KERNEL = "tempo_gfs_radii"


def radii_kernel_text() -> str:
    from woof.core import tempo_runtime as tr
    src = tr._KERNEL
    head = f'extern "C" __global__ void {RADII_KERNEL}('
    i = src.index(head)
    j = src.index(chr(10) + "}" + chr(10), i) + 3
    return src[i:j]


def check_pins(directory: Path | None = None) -> None:
    got = forward_digests(directory)
    want = FORWARD_PINS
    bad = {k: (want.get(k), v) for k, v in got.items() if want.get(k) != v}
    pins = json.loads((HERE / "PINS.json").read_text()) if (HERE / "PINS.json").exists() else {}
    pinned_radii = pins.get("radii_kernel_sha256")
    if pinned_radii != _sha(radii_kernel_text().encode()):
        bad[f"tempo_runtime.{RADII_KERNEL}"] = (pinned_radii, _sha(radii_kernel_text().encode()))
    if bad:
        from woof import __version__
        raise RuntimeError("the TEMPO twin (woof.ad.tempo_gfs) was derived from other forward bytes: "
                           + "; ".join(f"{k}: pinned {a} found {b}" for k, (a, b) in bad.items())
                           + f". Regenerate the twin and re-run its gates in a source checkout of woof {__version__} "
                             "(the gate scripts are not in the wheel or sdist: tools/ad_tempo_gfs/prove.py) "
                             "before re-pinning.")


def rewrite_line(line: str, in_block: list) -> tuple[str, int]:
    """Token rewrite of one line: identifiers float/double outside comments, strings and character
    literals (a port of hex tempo-ad-gen's rewrite_line).  in_block[0] carries a /* */ comment."""
    b = line
    out = []
    i = 0
    n = 0
    L = len(b)
    while i < L:
        if in_block[0]:
            if b[i] == "*" and i + 1 < L and b[i + 1] == "/":
                out.append("*/"); i += 2; in_block[0] = False
            else:
                out.append(b[i]); i += 1
            continue
        c = b[i]
        if c == "/" and i + 1 < L and b[i + 1] == "/":
            out.append(b[i:]); break
        if c == "/" and i + 1 < L and b[i + 1] == "*":
            out.append("/*"); i += 2; in_block[0] = True; continue
        if c in "\"'":
            out.append(c); i += 1
            while i < L:
                out.append(b[i])
                if b[i] == "\\" and i + 1 < L:
                    out.append(b[i + 1]); i += 2; continue
                if b[i] == c:
                    i += 1; break
                i += 1
            continue
        if c.isdigit() or (c == "." and i + 1 < L and b[i + 1].isdigit()):
            s = i
            hexn = c == "0" and i + 1 < L and b[i + 1] in "xX"
            while i < L:
                d = b[i]
                exp_sign = d in "+-" and i > s and (b[i - 1] in "pP" if hexn else b[i - 1] in "eE")
                if d.isalnum() or d in "._" or exp_sign:
                    out.append(d); i += 1
                else:
                    break
            continue
        if c.isalpha() or c == "_":
            s = i
            while i < L and (b[i].isalnum() or b[i] == "_"):
                i += 1
            ident = b[s:i]
            if ident == "float":
                out.append("AR<float>"); n += 1
            elif ident == "double":
                out.append("AR<double>"); n += 1
            else:
                out.append(ident)
            continue
        out.append(c); i += 1
    return "".join(out), n


def generate(check: bool = True, *, regularized: bool = False, held_precip: bool = False) -> tuple[str, dict]:
    """(source, manifest) of the twin module: forward text, compact tape, active copy, driver.

    ``regularized`` / ``held_precip`` (default False): opt-in named switch that holds precipitation
    microphysics derivatives (exact primal preserved) while keeping T, qv, and cloud condensation active.
    """
    from woof.core.tempo_runtime import composed_source
    reg = bool(regularized or held_precip)
    d = kernel_dir()
    if check:
        check_pins(d)
    forward = composed_source('#include "tempo_column.cuh"\n', d)
    lines = forward.split("\n")
    try:
        start = next(i for i, l in enumerate(lines) if l.startswith(START_MARKER))
    except StopIteration:
        raise RuntimeError(f"marker not found in the forward: {START_MARKER!r}")
    adreal_compact = (HERE / "adreal_compact.cuh").read_text()
    extra = (HERE / "adreal_tempo325.cuh").read_text()
    shims = (HERE / "adreal_shims.cuh").read_text()
    driver = (HERE / "driver.cuh").read_text()
    rules: dict[str, int] = {}
    out = [
        f"// GENERATED by gpuwm.ad.tempo_gfs.generate (regularized={reg}) from the engine TEMPO v3.2.5 forward; do not edit.",
        f"// forward composed sha256 {_sha(forward.encode())}",
        forward,
        "// ===================== adreal_shims.cuh =====================",
        shims,
        "// ===================== adreal_compact.cuh =====================",
        adreal_compact,
        "// ===================== adreal_tempo325.cuh =====================",
        extra,
        "// ===================== active column code =====================",
        "namespace adt {",
        "#undef TEMPO_HD", "#define TEMPO_HD __device__",
        "#undef TEMPO_HDN", "#define TEMPO_HDN __device__",
    ]
    rules["device_only"] = 1
    in_block = [False]
    rewrites = 0
    pending_hold: str | None = None
    held_applied: list[str] = []
    for l in lines[start:]:
        t = l.strip()
        if t == "#pragma once":
            rules["drop_pragma_once"] = rules.get("drop_pragma_once", 0) + 1
            continue
        if t.startswith("#define "):
            name = ""
            for ch in t[len("#define "):]:
                if ch.isalnum() or ch == "_":
                    name += ch
                else:
                    break
            out.append(f"#undef {name}")
            rules["undef_before_define"] = rules.get("undef_before_define", 0) + 1
        l_mod = l
        if l_mod.startswith("TEMPO_HDN inline "):
            l_mod = "__device__ __noinline__ " + l_mod[len("TEMPO_HDN inline "):]
            rules["noinline_helpers"] = rules.get("noinline_helpers", 0) + 1
        if reg and pending_hold is None:
            m = _HELD_RE.match(l_mod)
            if m:
                pending_hold = m.group(1)
        nl, k = rewrite_line(l_mod, in_block)
        rewrites += k
        if reg and pending_hold is not None and "{" in nl:
            idx = nl.index("{") + 1
            nl = nl[:idx] + " AdHoldScope _ad_hold;" + nl[idx:]
            rules["held_precip_scopes"] = rules.get("held_precip_scopes", 0) + 1
            held_applied.append(pending_hold)
            pending_hold = None
        out.append(nl)
    if reg and pending_hold is not None:
        raise RuntimeError(f"unterminated held function signature for {pending_hold}")
    out += ["} // namespace adt", "// ===================== driver.cuh =====================", driver]
    src = "\n".join(out) + "\n"
    manifest = {
        "schema": "ad.tempo_gfs-gen/v2",
        "version": VERSION,
        "regularized": reg,
        "held_precip": reg,
        "held_functions_applied": held_applied,
        "forward_files": forward_digests(d),
        "forward_composed_sha256": _sha(forward.encode()),
        "transformed_lines": [start + 1, len(lines)],
        "type_rewrites": rewrites,
        "rules": rules,
        "adreal_sha256": _sha((HERE / "adreal.cuh").read_bytes()),
        "adreal_compact_sha256": _sha(adreal_compact.encode()),
        "adreal_tempo325_sha256": _sha(extra.encode()),
        "adreal_shims_sha256": _sha(shims.encode()),
        "driver_sha256": _sha(driver.encode()),
        "radii_kernel_sha256": _sha(radii_kernel_text().encode()),
        "output_sha256": _sha(engine_spelling(src).encode()),
        "output_bytes": len(src),
    }
    return src, manifest


if __name__ == "__main__":
    import sys
    reg = ("--regularized" in sys.argv) or ("--held-precip" in sys.argv)
    if "--pin" in sys.argv:
        pins = {
            "forward": forward_digests(),
            "adreal_hex_sha256": _sha((HERE / "adreal.cuh").read_bytes()),
            "adreal_hex_source": "hex tree/ad/phys/tempo/gen/adreal.cuh at int/070-gfsv17 96a26df9",
            "adreal_compact_sha256": _sha((HERE / "adreal_compact.cuh").read_bytes()),
            "radii_kernel_sha256": _sha(radii_kernel_text().encode()),
            "output_sha256": generate(check=False, regularized=False)[1]["output_sha256"],
            "output_regularized_sha256": generate(check=False, regularized=True)[1]["output_sha256"],
        }
        (HERE / "PINS.json").write_text(json.dumps(pins, indent=1) + "\n")
        print(json.dumps(pins, indent=1))
    else:
        src, man = generate(regularized=reg)
        out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
        if out:
            out.write_text(src)
        print(json.dumps(man, indent=1))
