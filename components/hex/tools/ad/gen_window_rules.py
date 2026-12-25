#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the tangent-linear and adjoint rules of two operations of the coupled gfs_v17 window.

    python tools/ad/gen_window_rules.py --generator PATH            write the rules' files
    python tools/ad/gen_window_rules.py --generator PATH --check    regenerate into a temporary folder and fail on
                                                                     any byte that differs

* ``gfs_interface_tke`` (woof's ``gfs_mp_post.cu``, read from the installed engine): the interface TKE the boundary
  layer's twin hands the convection (woof.hex.ad.livetape.gfs_v17_pbl).
* ``gfs_v17_host_temperature`` (``woof.hex.ad.window_rules.HOST_TEMPERATURE_SOURCE``): the temperature the GFS host
  forms, binary64 theta times binary64 exner, which the coupled step's forward launches
  (woof.hex.ad.gfs_v17_coupled).

THE BREAKAGE THIS PREVENTS: both derivatives were written by hand; a hand rule is the derivative of the function its
author had in mind, not of the forward as it stands.  The rules are generated, never written by hand: the generator
is woof's ``tools/ad/cuda-ad-gen`` (Rust, no external crates).  ``--generator`` names a built binary;
``--engine-source`` names a woof checkout to build it from with cargo.  Its input is
``woof.hex.ad.window_rules.interface_tke_input()`` (the two rounding macros the kernel calls and the kernel's own text,
its two ``__restrict__`` qualifiers left out) and ``HOST_TEMPERATURE_SOURCE`` as it stands; each generated meta file
records that input's sha256, and the rules refuse at run time when today's input gives another.  The generated files
include woof's derivative header (``ad_dual_rev.cuh``) as the generator writes them, and are compiled by woof's
loader of generated kernels with that header.

A developer tool: nothing is generated at run time, and users never need cargo.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT.parents[1] / "woof" / "hex" / "ad" / "window_rules.py"


def _module():
    spec = importlib.util.spec_from_file_location("hexcore_ad_window_rules", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def files(stem: str) -> tuple[str, str, str]:
    return (f"{stem}_tl.cu", f"{stem}_ad.cu", f"{stem}_ad_meta.json")


def build_generator(engine_source: Path, target: Path) -> Path:
    crate = engine_source / "tools" / "ad" / "cuda-ad-gen"
    if not (crate / "Cargo.toml").exists():
        raise SystemExit(f"gen_window_rules: no generator crate at {crate}")
    cargo = os.environ.get("CARGO") or "cargo"
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(crate / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target)})
    exe = target / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"gen_window_rules: cargo built no {exe}")
    return exe


def generate(generator: Path, out: Path, wr=None) -> list[str]:
    """Run the generator for every window rule into ``out``; returns the files written."""
    wr = wr or _module()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for stem, (kernel, make, label, notice) in wr.RULES.items():
        text = make()
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / f"{stem}_src.cu"
            src.write_text(text, encoding="utf-8", newline="\n")
            done = subprocess.run([str(generator), "--input", str(src), "--kernel", kernel, "--out-dir", str(out),
                                   "--stem", stem, "--scalar-type", "double", "--source-label", label,
                                   "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                   "--notice", notice], capture_output=True, text=True)
        if done.returncode != 0:
            raise SystemExit(f"gen_window_rules: the generator refused {kernel} (exit {done.returncode}):\n"
                             f"{done.stdout}{done.stderr}")
        meta = json.loads((out / files(stem)[2]).read_text(encoding="utf-8"))
        if [k["name"] for k in meta["kernels"]] != [kernel]:
            raise SystemExit(f"gen_window_rules: the generator's meta for {stem} is not one row for {kernel}")
        written += files(stem)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen")
    ap.add_argument("--engine-source", type=Path, help="a woof checkout to build cuda-ad-gen from (cargo)")
    ap.add_argument("--check", action="store_true", help="regenerate elsewhere and compare byte for byte")
    args = ap.parse_args(argv)
    wr = _module()
    with tempfile.TemporaryDirectory() as tmp:
        gen = args.generator
        if gen is None:
            if args.engine_source is None:
                raise SystemExit("gen_window_rules: --generator PATH or --engine-source PATH is needed")
            gen = build_generator(args.engine_source, Path(tmp) / "target")
        if not args.check:
            names = generate(gen, wr.GENERATED_DIR, wr)
            print(f"gen_window_rules: wrote {', '.join(names)}")
            return 0
        names = generate(gen, Path(tmp) / "out", wr)
        differ = [name for name in names
                  if not (wr.GENERATED_DIR / name).exists()
                  or (wr.GENERATED_DIR / name).read_bytes() != (Path(tmp) / "out" / name).read_bytes()]
        if differ:
            print(f"gen_window_rules: --check FAILED, these differ from a fresh generation: {', '.join(differ)}")
            return 1
        print(f"gen_window_rules: --check OK ({', '.join(names)})")
        return 0


if __name__ == "__main__":
    sys.exit(main())
