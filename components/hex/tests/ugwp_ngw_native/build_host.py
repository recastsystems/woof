"""Compile this tree's non-orographic wave column (the CUDA source) for the processor, on glibc's binary32 functions.

The comparison with MPAS's own Fortran then needs no card. It is built from the source under test at each run, so a
kept library cannot stand in for a later source.
"""
from __future__ import annotations

from pathlib import Path
import subprocess

FLAGS = ["-O3", "-fPIC", "-shared", "-ffp-contract=off", "-fno-tree-vectorize", "-fno-unsafe-math-optimizations"]


def build(folder: Path, levels: int = 55) -> Path:
    from woof.hex.mpasphys.ugwp_ngw_v842 import CUDA_SOURCE

    name = "NGW_DEVICE void ngw_column("
    start = CUDA_SOURCE.index(name) + len(name)
    # The optional resident views keep their C++ defaults: a ctypes caller has none.
    parts = [part for part in CUDA_SOURCE[start:CUDA_SOURCE.index(") {", start)].split(",") if "=" not in part]
    names = [part.strip().split()[-1].lstrip("*") for part in parts]
    head = f"#include <cmath>\n#define NGW_HOST\n#define NL {levels}\n#define NW 25\n#define NA 4\n"
    head += "".join(f"inline float ngw_{f}(float x){{return {f}f(x);}}\n" for f in ("exp", "log", "sin", "cos"))
    head += "inline float ngw_pow(float x,float y){return powf(x,y);}\n"
    call = ('\nextern "C" void host_run(' + ",".join(parts).replace("int col,", "")
            + ") {for(int col=0;col<nc;++col) ngw_column(" + ",".join(names) + ");}\n")
    source, library = folder / "host.cpp", folder / "libhost.so"
    source.write_text(head + CUDA_SOURCE + call, encoding="utf-8")
    subprocess.run(["g++", *FLAGS, str(source), "-o", str(library), "-lm"], check=True)
    return library
