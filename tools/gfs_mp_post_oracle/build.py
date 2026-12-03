"""Build the GFS_MP_generic_post / maximum_hourly_diagnostics reference (ccpp-physics 8b1a0085).

Unmodified, byte-verified upstream files compiled at -O0 without contraction with
-fdefault-real-8 -fdefault-double-8, as ufsatm builds CCPP physics.

  python -m tools.gfs_mp_post_oracle.build CCPP_PHYSICS_CHECKOUT OUT
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
KINDS = HERE.parent / "satmedmf_ccpp_oracle" / "ccpp_kinds.F90"
UNITS = ("physics/hooks/physcons.F90", "physics/tools/funcphys.f90", "physics/MP/calpreciptype.f90",
         "physics/Interstitials/UFS_SCM_NEPTUNE/GFS_MP_generic_post.F90",
         "physics/Interstitials/UFS_SCM_NEPTUNE/maximum_hourly_diagnostics.F90")


def build(source: Path, out: Path) -> Path:
    pin = json.loads((HERE / "source.json").read_text())
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if head != pin["commit"]:
        raise ValueError(f"ccpp-physics commit mismatch: {head}, expected {pin['commit']}")
    for rel, digest in pin["source_sha256"].items():
        if hashlib.sha256((source / rel).read_bytes()).hexdigest() != digest:
            raise ValueError(f"ccpp-physics source changed: {rel}")
    out.mkdir(parents=True, exist_ok=True)
    flags = ["-O0", "-ffp-contract=off", "-fno-tree-vectorize", "-fno-fast-math", "-fPIC", "-fno-range-check",
             "-fdefault-real-8", "-fdefault-double-8", "-cpp", "-ffree-form", "-ffree-line-length-none"]
    objs = []
    for path in (KINDS, *[source / u for u in UNITS], HERE / "mp_post_oracle.F90"):
        obj = out / (path.stem + ".o")
        subprocess.run(["gfortran", *flags, "-c", str(path), "-o", str(obj)], cwd=out, check=True)
        objs.append(obj)
    lib = out / "libgfs_mp_post_oracle.so"
    subprocess.run(["gfortran", "-shared", "-o", str(lib), *map(str, objs)], cwd=out, check=True)
    (out / "build-receipt.json").write_text(json.dumps({"source": pin, "flags": flags,
        "compiler": subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
        "library_sha256": hashlib.sha256(lib.read_bytes()).hexdigest()}, indent=2) + "\n")
    return lib


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("source", type=Path); p.add_argument("out", type=Path)
    a = p.parse_args(); print(build(a.source.resolve(), a.out.resolve()))
