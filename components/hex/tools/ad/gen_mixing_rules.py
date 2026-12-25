#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the tangent-linear and adjoint rules of the horizontal-mixing kernels for the compiled derivative engine.

    python tools/ad/gen_mixing_rules.py --generator PATH            write the rules' files and manifest rows
    python tools/ad/gen_mixing_rules.py --generator PATH --check    regenerate into a temporary folder and fail on
                                                                     any byte that differs

The forecast's dynamics with ``config_horiz_mixing = "2d_smagorinsky"`` (woof.hex.cuda_horizontal_v841) launches, each
Runge-Kutta stage that forms the mixing: the Smagorinsky eddy viscosity from the velocity-gradient tensor, the
second-order filters of momentum, potential temperature and vertical velocity, the Laplacians of the divergence and
the vorticity of the filtered momentum, and the fourth-order filters.  THE BREAKAGE THIS PREVENTS: the compiled
derivative engine had no rule for any of them, so a window of the forecast's own step (the gfs_v17 derivative doors'
window) would carry no derivative of the horizontal mixing: every door would name the nine kernels and its gradient
would be of a step without it.

The rules are generated, never written by hand: the generator is woof's ``tools/ad/cuda-ad-gen`` (Rust, no external
crates).  ``--generator`` names a built binary; ``--engine-source`` names a woof checkout to build it from with
cargo.  The generator's input is the module source the forecast compiles (``woof.hex.cuda_horizontal_v841.
_CUDA_SOURCE``): its helper preamble (the element loop, the level-major index, the two orientation signs and the kite
slot) as it stands, then each kernel's own text from its ``extern "C"`` line to its closing brace.  Two edits are made
and no other: the launch-bounds word of ``w_filter_lap2_v841_f32`` (a compiler hint between ``__global__`` and
``void``, which is not arithmetic) is left out of the input, and the generated files include ``mpas_ad_helpers.cuh``
(the derivative forms of the rounding helpers the kernels call) in place of the generator's own header, as every
other generated rule of this folder does.

A developer tool: nothing is generated at run time, and users never need cargo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT.parents[1] / "woof" / "hex" / "ad" / "compiled" / "kernels" / "generated"
FORWARD = ROOT.parents[1] / "woof" / "hex" / "cuda_horizontal_v841.py"
STEM = "mpas_mixing_v841"
KERNELS = (
    "smagorinsky_v841_f32",
    "momentum_filter_seed_v841_f32",
    "laplacian_divergence_v841_f32",
    "laplacian_vorticity_v841_f32",
    "momentum_filter_lap4_v841_f32",
    "theta_filter_lap2_v841_f32",
    "theta_filter_lap4_v841_f32",
    "w_filter_lap2_v841_f32",
    "w_filter_lap4_v841_f32",
)
FILES = (f"{STEM}_tl.cu", f"{STEM}_ad.cu", f"{STEM}_ad_meta.json")
LABEL = "woof/hex/cuda_horizontal_v841.py"
NOTICE = ("derived from woof hex's port of MPAS-A; carries the upstream MPAS BSD-3-Clause notice "
          "(woof hex NOTICE)")
SOURCE_OPENS = '_CUDA_SOURCE = CUDA_FTZ_HELPERS + r"""\n'
KERNEL_OPENS = 'extern "C" __global__ '
HINTS = ("W_FILTER_BOUNDS ",)   # compiler hints between __global__ and void: not arithmetic, left out of the input
GENERATOR_HEADER = '#include "ad_dual_rev.cuh"'
HEX_HEADER = '#include "mpas_ad_helpers.cuh"'


def module_text() -> str:
    return FORWARD.read_text(encoding="utf-8")


def preamble(text: str | None = None) -> str:
    """The module source's helper preamble: from its first line to the line before its first kernel."""
    text = module_text() if text is None else text
    if text.count(SOURCE_OPENS) != 1:
        raise SystemExit(f"gen_mixing_rules: {FORWARD.name} does not open its source once as expected")
    start = text.index(SOURCE_OPENS) + len(SOURCE_OPENS)
    end = text.index(KERNEL_OPENS, start)
    return text[start:end]


def kernel_text(name: str, text: str | None = None) -> str:
    """One forward kernel's own text, from its ``extern "C"`` line to its closing brace, compiler hints left out."""
    text = module_text() if text is None else text
    heads = [KERNEL_OPENS + hint + f"void {name}(" for hint in ("",) + HINTS]
    found = [h for h in heads if h in text]
    if len(found) != 1 or text.count(found[0]) != 1:
        raise SystemExit(f"gen_mixing_rules: {FORWARD.name} does not hold exactly one kernel named {name}")
    start = text.index(found[0])
    end = text.index("\n}\n", start) + len("\n}\n")
    body = text[start:end]
    for hint in HINTS:
        body = body.replace(KERNEL_OPENS + hint, KERNEL_OPENS, 1)
    return body


def generator_input() -> str:
    text = module_text()
    return preamble(text) + "\n".join(kernel_text(name, text) for name in KERNELS)


def build_generator(engine_source: Path, target: Path) -> Path:
    crate = engine_source / "tools" / "ad" / "cuda-ad-gen"
    if not (crate / "Cargo.toml").exists():
        raise SystemExit(f"gen_mixing_rules: no generator crate at {crate}")
    cargo = os.environ.get("CARGO") or "cargo"
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(crate / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    exe = target / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"gen_mixing_rules: cargo built no {exe}")
    return exe


def generate(generator: Path, out: Path) -> dict:
    """Run the generator into ``out``; returns the manifest rows {kernel: row}."""
    out.mkdir(parents=True, exist_ok=True)
    text = generator_input()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{STEM}_src.cu"
        src.write_text(text, encoding="utf-8", newline="\n")
        words = [str(generator), "--input", str(src)]
        for name in KERNELS:
            words += ["--kernel", name]
        words += ["--out-dir", str(out), "--stem", STEM, "--scalar-type", "float", "--source-label", LABEL,
                  "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(), "--notice", NOTICE]
        done = subprocess.run(words, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"gen_mixing_rules: the generator refused (exit {done.returncode}):\n"
                         f"{done.stdout}{done.stderr}")
    for name in FILES[:2]:
        path = out / name
        body = path.read_text(encoding="utf-8")
        if body.count(GENERATOR_HEADER) != 1:
            raise SystemExit(f"gen_mixing_rules: {name} does not include the generator's header once")
        path.write_text(body.replace(GENERATOR_HEADER, HEX_HEADER), encoding="utf-8", newline="\n")
    meta = json.loads((out / FILES[2]).read_text(encoding="utf-8"))
    rows = {k["name"]: {"stem": STEM, "meta": k} for k in meta["kernels"]}
    if sorted(rows) != sorted(KERNELS):
        raise SystemExit(f"gen_mixing_rules: the generator's meta holds {sorted(rows)}, not the nine kernels")
    return {name: rows[name] for name in KERNELS}


def manifest_with(rows: dict) -> str:
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    for name in KERNELS:
        manifest[name] = rows[name]
    return json.dumps(manifest, indent=2)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen")
    ap.add_argument("--engine-source", type=Path, help="a woof checkout to build cuda-ad-gen from (cargo)")
    ap.add_argument("--check", action="store_true", help="regenerate elsewhere and compare byte for byte")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        gen = args.generator
        if gen is None:
            if args.engine_source is None:
                raise SystemExit("gen_mixing_rules: --generator PATH or --engine-source PATH is needed")
            gen = build_generator(args.engine_source, Path(tmp) / "target")
        if not args.check:
            rows = generate(gen, GENERATED)
            (GENERATED / "manifest.json").write_text(manifest_with(rows), encoding="utf-8", newline="\n")
            print(f"gen_mixing_rules: wrote {', '.join(FILES)} and the manifest rows of {len(KERNELS)} kernels")
            return 0
        rows = generate(gen, Path(tmp) / "out")
        differ = [name for name in FILES
                  if not (GENERATED / name).exists()
                  or (GENERATED / name).read_bytes() != (Path(tmp) / "out" / name).read_bytes()]
        if (GENERATED / "manifest.json").read_text(encoding="utf-8") != manifest_with(rows):
            differ.append("manifest.json")
        if differ:
            print(f"gen_mixing_rules: --check FAILED, these differ from a fresh generation: {', '.join(differ)}")
            return 1
        print(f"gen_mixing_rules: --check OK ({', '.join(FILES)}, manifest rows of {len(KERNELS)} kernels)")
        return 0


if __name__ == "__main__":
    sys.exit(main())
