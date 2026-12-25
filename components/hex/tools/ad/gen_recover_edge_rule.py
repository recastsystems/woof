#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the tangent-linear and adjoint rules of ``recover_edge_f32`` for the compiled derivative engine.

    python tools/ad/gen_recover_edge_rule.py --generator PATH            write the rule's files and manifest row
    python tools/ad/gen_recover_edge_rule.py --generator PATH --check    regenerate into a temporary folder and
                                                                          fail on any byte that differs

``recover_edge_f32`` (woof.hex.cuda_horizontal) makes the density at edges, the edge-normal velocity and the edge
kinetic energy from the cell density and the edge momentum.  The coupled gfs_v17 step launches it once a step, for
the density the physics' momentum tendency is multiplied by on its way to the dynamics.  THE BREAKAGE THIS PREVENTS:
the engine had no rule for it, so that density carried no tangent and took no gradient, and every derivative door of
the gfs_v17 window named the kernel as a part of the step its result did not hold.

The rule is generated, never written by hand: the generator is woof's ``tools/ad/cuda-ad-gen`` (Rust, no external
crates).  ``--generator`` names a built binary; ``--engine-source`` names a woof checkout to build it from with
cargo.  The generator's input is the kernel's own text, cut from the module source the forecast compiles
(``woof.hex.cuda_horizontal._CUDA_SOURCE``, from the kernel's ``extern "C"`` line to its closing brace), after the
level-major index helper it calls.  The rounding helpers it calls (``mpas_add``, ``mpas_mul``, ``mpas_div``) are the
derivative forms of ``mpas_ad_helpers.cuh``, as for every other generated rule of this folder, so the one edit made
to the generator's output is the name of the header it includes.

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
FORWARD = ROOT.parents[1] / "woof" / "hex" / "cuda_horizontal.py"
KERNEL = "recover_edge_f32"
STEM = "mpas_recover_edge"
FILES = (f"{STEM}_tl.cu", f"{STEM}_ad.cu", f"{STEM}_ad_meta.json")
LABEL = "woof/hex/cuda_horizontal.py"
NOTICE = ("derived from woof hex's port of MPAS-A; carries the upstream MPAS BSD-3-Clause notice "
          "(woof hex NOTICE)")
INDEX_HELPER = ("__device__ inline int lidx(const int k, const int i, const int n) {\n"
                "    return k * n + i;\n"
                "}\n\n")
GENERATOR_HEADER = '#include "ad_dual_rev.cuh"'
HEX_HEADER = '#include "mpas_ad_helpers.cuh"'


def kernel_text(module_text: str | None = None) -> str:
    """The forward kernel's own text, from its ``extern "C"`` line to its closing brace."""
    text = FORWARD.read_text(encoding="utf-8") if module_text is None else module_text
    head = f'extern "C" __global__ void {KERNEL}('
    if text.count(head) != 1:
        raise SystemExit(f"gen_recover_edge_rule: {FORWARD.name} holds {text.count(head)} kernels named {KERNEL}")
    start = text.index(head)
    end = text.index("\n}\n", start) + len("\n}\n")
    return text[start:end]


def generator_input() -> str:
    return INDEX_HELPER + kernel_text()


def build_generator(engine_source: Path, target: Path) -> Path:
    crate = engine_source / "tools" / "ad" / "cuda-ad-gen"
    if not (crate / "Cargo.toml").exists():
        raise SystemExit(f"gen_recover_edge_rule: no generator crate at {crate}")
    cargo = os.environ.get("CARGO") or "cargo"
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(crate / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    exe = target / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"gen_recover_edge_rule: cargo built no {exe}")
    return exe


def generate(generator: Path, out: Path) -> dict:
    """Run the generator into ``out``; returns the rule's manifest row."""
    out.mkdir(parents=True, exist_ok=True)
    text = generator_input()
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / f"{STEM}_src.cu"
        src.write_text(text, encoding="utf-8", newline="\n")
        done = subprocess.run([str(generator), "--input", str(src), "--kernel", KERNEL, "--out-dir", str(out),
                               "--stem", STEM, "--scalar-type", "float", "--source-label", LABEL,
                               "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(),
                               "--notice", NOTICE], capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"gen_recover_edge_rule: the generator refused {KERNEL} (exit {done.returncode}):\n"
                         f"{done.stdout}{done.stderr}")
    for name in FILES[:2]:
        path = out / name
        body = path.read_text(encoding="utf-8")
        if body.count(GENERATOR_HEADER) != 1:
            raise SystemExit(f"gen_recover_edge_rule: {name} does not include the generator's header once")
        path.write_text(body.replace(GENERATOR_HEADER, HEX_HEADER), encoding="utf-8", newline="\n")
    meta = json.loads((out / FILES[2]).read_text(encoding="utf-8"))
    rows = [k for k in meta["kernels"] if k["name"] == KERNEL]
    if len(rows) != 1:
        raise SystemExit(f"gen_recover_edge_rule: the generator's meta holds {len(rows)} rows for {KERNEL}")
    return {"stem": STEM, "meta": rows[0]}


def manifest_with(row: dict) -> str:
    manifest = json.loads((GENERATED / "manifest.json").read_text(encoding="utf-8"))
    manifest[KERNEL] = row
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
                raise SystemExit("gen_recover_edge_rule: --generator PATH or --engine-source PATH is needed")
            gen = build_generator(args.engine_source, Path(tmp) / "target")
        if not args.check:
            row = generate(gen, GENERATED)
            (GENERATED / "manifest.json").write_text(manifest_with(row), encoding="utf-8", newline="\n")
            print(f"gen_recover_edge_rule: wrote {', '.join(FILES)} and the manifest row of {KERNEL}")
            return 0
        row = generate(gen, Path(tmp) / "out")
        differ = [name for name in FILES
                  if not (GENERATED / name).exists()
                  or (GENERATED / name).read_bytes() != (Path(tmp) / "out" / name).read_bytes()]
        if (GENERATED / "manifest.json").read_text(encoding="utf-8") != manifest_with(row):
            differ.append("manifest.json")
        if differ:
            print(f"gen_recover_edge_rule: --check FAILED, these differ from a fresh generation: {', '.join(differ)}")
            return 1
        print(f"gen_recover_edge_rule: --check OK ({', '.join(FILES)}, manifest row of {KERNEL})")
        return 0


if __name__ == "__main__":
    sys.exit(main())
