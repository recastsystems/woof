"""Lay out the MM5 surface-layer reference: MPAS-A v8.4.2's own files, checked, beside the wrappers of this folder.

    python prepare.py --source MPAS_TREE --output DIR && make -C DIR

liboracle.so is the native Fortran, libhost.so the card's own source compiled for the processor (host_prefix.h and
host_suffix.h around it). It writes inputs and starts no compiler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
NATIVE = ("physics_mmm/sf_sfclayrev.F90", "physics_wrf/module_sf_sfclay.F", "physics_wrf/module_sf_sfclayrev.F",
          "physics_wrf/sf_sfclayrev_pre.F", "physics_wrf/module_sf_sfcdiags.F")
OWN = ("Makefile", "mpas_kind_types.F90", "ccpp_kind_types.F90", "oracle_wrapper.F90", "driver_oracle.F90")


def prepare(source: Path, output: Path) -> None:
    from woof.hex.mpasphys.sfclay_mm5_v842 import CUDA_SOURCE

    pins = json.loads((HERE / "source_sha256.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for relative in NATIVE:
        path = source / "src/core_atmosphere/physics" / relative
        if hashlib.sha256(path.read_bytes()).hexdigest() != pins[relative]:
            raise ValueError(f"surface-layer source differs from pinned MPAS-A v8.4.2: {relative}")
        shutil.copyfile(path, output / path.name)
    for name in OWN:
        shutil.copyfile(HERE / name, output / name)
    (output / "host_bridge.cpp").write_text((HERE / "host_prefix.h").read_text() + CUDA_SOURCE
                                            + (HERE / "host_suffix.h").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)
