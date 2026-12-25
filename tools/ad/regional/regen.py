#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the committed derivative kernels of the regional adjoint.

    python tools/ad/regional/regen.py            write them into the package
    python tools/ad/regional/regen.py --check    regenerate into a temporary folder and
                                                 fail on any byte that differs

Writes woof/ad/regional/families/pbl_sfclay_noah/generated/ (gen_pbl.py, with
tools/ad/cuda-ad-gen built by cargo, no external crates) and
woof/ad/regional/families/thompson_mp/generated/ (gen_thompson.py) and
woof/ad/regional/families/les/generated/ (gen_les.py, the same cuda-ad-gen) and
woof/ad/regional/families/lbc_outflow/generated/ (gen_lbc_outflow.py, the same).  A
developer and CI tool: users never need cargo, and nothing is generated at
run time.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CRATE = ROOT / "tools" / "ad" / "cuda-ad-gen"
FAMILIES = ROOT / "woof" / "ad" / "regional" / "families"
TARGETS = {
    "pbl": FAMILIES / "pbl_sfclay_noah" / "generated",
    "thompson": FAMILIES / "thompson_mp" / "generated",
    "les": FAMILIES / "les" / "generated",
    "lbc_outflow": FAMILIES / "lbc_outflow" / "generated",
}


def find_cargo() -> str | None:
    """woof's own cargo ladder (``CARGO``, PATH, then ``$CARGO_HOME/bin`` or ``~/.cargo/bin``), as
    tools/ad/regen.py finds it: a release gate's stage 1 exports CARGO_HOME without its ``bin`` on PATH."""
    sys.path.insert(0, str(ROOT))
    from woof.bridges import cargo_executable
    return cargo_executable()


def build_generator(target_dir: Path) -> Path:
    cargo = find_cargo()
    if cargo is None:
        raise SystemExit("regen: no cargo (CARGO, PATH, $CARGO_HOME/bin, ~/.cargo/bin); "
                         "pass --generator PATH to a built cuda-ad-gen")
    subprocess.run([cargo, "build", "--release", "--locked", "--offline", "--quiet",
                    "--manifest-path", str(CRATE / "Cargo.toml")],
                   check=True, env={**os.environ, "CARGO_TARGET_DIR": str(target_dir)})
    exe = target_dir / "release" / ("cuda-ad-gen.exe" if os.name == "nt" else "cuda-ad-gen")
    if not exe.exists():
        raise SystemExit(f"regen: cargo built no {exe}")
    return exe


def generate(generator: Path, out: dict[str, Path]) -> None:
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(HERE / "gen_pbl.py"), "--generator", str(generator),
                    "--out", str(out["pbl"])], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(HERE / "gen_thompson.py"), "--out", str(out["thompson"])],
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(HERE / "gen_les.py"), "--generator", str(generator),
                    "--out", str(out["les"])], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, str(HERE / "gen_lbc_outflow.py"), "--generator", str(generator),
                    "--out", str(out["lbc_outflow"])], check=True, stdout=subprocess.DEVNULL)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if regenerating changes any committed byte")
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen (default: build it with cargo)")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-regional-") as tmp:
        generator = args.generator or build_generator(Path(tmp) / "target")
        if not args.check:
            generate(generator, TARGETS)
            print("regen: wrote " + ", ".join(str(p.relative_to(ROOT)) for p in TARGETS.values()))
            return 0
        out = {k: Path(tmp) / "out" / k for k in TARGETS}
        generate(generator, out)
        bad, stale, count = [], [], 0
        for k, committed_dir in TARGETS.items():
            made = {p.name for p in out[k].iterdir()}
            count += len(made)
            for name in sorted(made):
                c = committed_dir / name
                if not c.exists() or c.read_bytes() != (out[k] / name).read_bytes():
                    bad.append(f"{k}/{name}")
            stale += [f"{k}/{p.name}" for p in committed_dir.iterdir() if p.name not in made]
        if bad or stale:
            for name in bad:
                print(f"regen --check: {name} differs from what the generators write now")
            for name in stale:
                print(f"regen --check: {name} is committed but no generator writes it")
            print("regen --check: run python tools/ad/regional/regen.py and commit the result")
            return 1
        print(f"regen --check: {count} generated files match the committed bytes")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
