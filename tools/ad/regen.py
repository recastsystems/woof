"""Regenerate the committed tangent-linear and adjoint kernels of woof.ad.

    python tools/ad/regen.py            write woof/ad/kernels/generated/ and
                                        woof/ad/kernels/reach/
    python tools/ad/regen.py --check    regenerate into a temporary folder and
                                        fail on any byte that differs

woof/ad/kernels/reach/ holds the derivative kernels woof.ad.reach offers: one
pair of files per module named in its REACH.json "modules", each with only the
kernels of that module whose checks passed (tools/ad/reach_table.py writes the
table from a sweep and its check results).

Builds tools/ad/cuda-ad-gen with cargo (no external crates, about 2 s) unless
--generator names a built binary.  The input of each entry is the exact text
the engine compiles (woof.core.kernels.module_source), written to a temporary
file; each generated header names that module, the text's sha256 and its
notice.  The entries are woof/ad/kernels/generated/MANIFEST.json.

A developer and CI tool: users never need cargo, and nothing is generated at
run time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
CRATE = ROOT / "tools" / "ad" / "cuda-ad-gen"
GENERATED = ROOT / "woof" / "ad" / "kernels" / "generated"
MANIFEST = GENERATED / "MANIFEST.json"
REACH = ROOT / "woof" / "ad" / "kernels" / "reach"
RAD_SOLVERS_FWD = ROOT / "woof" / "core" / "kernels" / "gfs_rrtmgp.cu"
RAD_SOLVERS_GEN = ROOT / "woof" / "ad" / "gfs_v17" / "radiation" / "gfs_rad_rev_solvers_gen.cuh"
REACH_TABLE = REACH / "REACH.json"
REACH_NOTICE = ("carries the notice of its forward source, the gpuwm module named above "
                "(that file's own header; gpuwm's NOTICE and licenses/)")


def find_cargo() -> str | None:
    """The cargo to run: woof's own ladder (``CARGO``, PATH, then rustup's ``$CARGO_HOME/bin`` or
    ``~/.cargo/bin``). THE BREAKAGE: a release gate's stage 1 exports CARGO_HOME without putting its ``bin`` on
    PATH (a non-login shell), and this check failed there with cargo installed (rel/3.0.7 R5, 25 Nov 2026)."""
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


def entries() -> list[dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["entries"]


def reach_entries() -> list[dict]:
    if not REACH_TABLE.exists():
        return []
    return [{"stem": m["module"], "module": m["module"], "kernels": m["kernels"],
             "notice": REACH_NOTICE, "strip_comments": True}
            for m in json.loads(REACH_TABLE.read_text(encoding="utf-8"))["modules"]]


def forward_text(module: str) -> str:
    sys.path.insert(0, str(ROOT))
    from woof.core.kernels import module_source
    return module_source(module)


def generate_rad_solvers(generator: Path, out_path: Path) -> None:
    text = RAD_SOLVERS_FWD.read_bytes()
    cmd = [
        str(generator), "--compiled-rev-rrtmgp",
        "--input", str(RAD_SOLVERS_FWD),
        # (Recast WOOF) the committed header names the engine's own source path, as generate() below does
        "--source-label", "gpuwm/core/kernels/gfs_rrtmgp.cu",
        "--source-sha256", hashlib.sha256(text).hexdigest(),
        "--out", str(out_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)


def generate(generator: Path, out_dir: Path, which=None) -> list[str]:
    written = []
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-regen-") as tmp:
        for e in (which if which is not None else entries()):
            text = forward_text(e["module"])
            src = Path(tmp) / f"{e['stem']}.cu"
            src.write_bytes(text.encode("utf-8"))
            cmd = [str(generator), "--input", str(src), "--out-dir", str(out_dir), "--stem", e["stem"],
                   "--source-label", f"gpuwm/core/kernels/{e['module']}.cu",
                   "--source-sha256", hashlib.sha256(text.encode("utf-8")).hexdigest(),
                   "--notice", e["notice"]]
            for k in e["kernels"]:
                cmd += ["--kernel", k]
            if e.get("strip_comments"):
                cmd.append("--strip-comments")
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            written += [f"{e['stem']}_tl.cu", f"{e['stem']}_ad.cu", f"{e['stem']}_ad_meta.json"]
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="fail if regenerating changes any committed byte")
    ap.add_argument("--generator", type=Path, help="a built cuda-ad-gen (default: build it with cargo)")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(prefix="gpuwm-ad-gen-") as tmp:
        generator = args.generator or build_generator(Path(tmp) / "target")
        bad, stale, total = [], [], 0
        for folder, which, keep in ((GENERATED, entries(), "MANIFEST.json"),
                                    (REACH, reach_entries(), "REACH.json")):
            out = Path(tmp) / "out" / folder.name if args.check else folder
            out.mkdir(parents=True, exist_ok=True)
            names = generate(generator, out, which)
            total += len(names)
            if not args.check:
                print(f"regen: wrote {len(names)} files to {folder.relative_to(ROOT)}")
                continue
            for name in names:
                committed = folder / name
                if not committed.exists() or committed.read_bytes() != (out / name).read_bytes():
                    bad.append(f"{folder.name}/{name}")
            stale += sorted(f"{folder.name}/{p.name}" for p in folder.glob("*") if p.name != keep
                            and p.name not in names)
        rad_out = Path(tmp) / "out" / RAD_SOLVERS_GEN.name if args.check else RAD_SOLVERS_GEN
        rad_out.parent.mkdir(parents=True, exist_ok=True)
        generate_rad_solvers(generator, rad_out)
        total += 1
        if not args.check:
            print(f"regen: wrote {RAD_SOLVERS_GEN.relative_to(ROOT)}")
            return 0
        if not RAD_SOLVERS_GEN.exists() or RAD_SOLVERS_GEN.read_bytes() != rad_out.read_bytes():
            bad.append(str(RAD_SOLVERS_GEN.relative_to(ROOT)))
        names = [None] * total
        if bad or stale:
            for name in bad:
                print(f"regen --check: {name} differs from what the generator writes now")
            for name in stale:
                print(f"regen --check: {name} is committed but no manifest entry writes it")
            print("regen --check: run python tools/ad/regen.py and commit the result")
            return 1
        print(f"regen --check: {len(names)} generated files match the committed bytes")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
