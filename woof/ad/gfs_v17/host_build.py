# SPDX-License-Identifier: Apache-2.0
"""Build a forward kernel's own source for the processor, in binary128 or binary64: the probes of the derivative gates.

A forward that forms a tendency as (new state - old state) / dt keeps ulp(state) / dt of that word in binary64,
whatever the word's own size.  Where a perturbation moves the new state by under one such step, no finite difference
of the binary64 forward can judge a tangent.  A probe includes the kernel's source UNCHANGED and compiles it for the
processor with the real type widened to binary128 (GCC ``__float128``, libquadmath): the same operations in the same
order on the same binary64 constants and tables, with a step 2^60 times smaller.

This module only compiles and caches such a build.  It needs a C++ compiler with libquadmath on the machine
(``WOOF_HOST_CXX``, else ``g++``); without one it stops and says so (HostProbeUnavailable).  Nothing here runs in a
forecast and nothing is fetched.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from woof.ad.gfsv17_drag_photochem.host_probe import HostProbeUnavailable

FLAGS = ("-O2", "-fopenmp", "-ffp-contract=off", "-shared", "-fPIC", "-std=c++17")
PRECISIONS = ("binary128", "binary64")
_LIBS: dict = {}


def cache_dir(tag: str) -> Path:
    base = os.environ.get("WOOF_KERNEL_CACHE") or os.path.join(tempfile.gettempdir(), "gpuwm-host-probe")
    p = Path(base) / f"{tag}-host-probe"
    p.mkdir(parents=True, exist_ok=True)
    return p


def library(tag: str, entry_source: str, includes: dict, precision: str, quad_define: str, sources=()):
    """The host library of ``entry_source`` at ``precision``, compiled once and cached by the digest of the entry
    point, the included kernel files and the flags.

    ``includes`` maps a macro name to the file the entry point includes under it (``#include NAME``); ``sources``
    are further (file name, text) pairs written beside the entry point (a kernel unit with the launcher's own
    registered edit) and reachable as ``#include "file name"``.  ``quad_define`` is the macro that selects
    binary128 in the entry point."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    cxx = os.environ.get("WOOF_HOST_CXX") or shutil.which("g++")
    if not cxx:
        raise HostProbeUnavailable(f"the {tag} binary128 probe needs a C++ compiler with libquadmath on this machine "
                                   "(set WOOF_HOST_CXX, or install g++)")
    h = hashlib.sha256()
    h.update(entry_source.encode())
    for name in sorted(includes):
        h.update(name.encode())
        h.update(Path(includes[name]).read_bytes())
    for name, text in sources:
        h.update(name.encode())
        h.update(text.encode())
    h.update((" ".join(FLAGS) + precision + cxx).encode())
    so = cache_dir(tag) / f"{tag}_host_{precision}_{h.hexdigest()[:20]}.so"
    key = str(so)
    if key in _LIBS:
        return _LIBS[key]
    if not so.exists():
        with tempfile.TemporaryDirectory(dir=so.parent) as td:
            src = Path(td) / f"{tag}_host.cpp"
            src.write_text(entry_source, encoding="utf-8")
            for name, text in sources:
                (Path(td) / name).write_text(text, encoding="utf-8")
            tmp = Path(td) / so.name
            cmd = [cxx, *FLAGS, f"-I{td}"] + [f'-D{name}="{path}"' for name, path in sorted(includes.items())]
            if precision == "binary128":
                cmd.append(f"-D{quad_define}")
            cmd += [str(src), "-o", str(tmp)]
            if precision == "binary128":
                cmd.append("-lquadmath")
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0:
                raise HostProbeUnavailable(f"the {tag} {precision} host build failed with {cxx} (exit "
                                           f"{run.returncode}): {run.stderr.strip()[-600:]}")
            os.replace(tmp, so)
    lib = ctypes.CDLL(str(so))
    _LIBS[key] = lib
    return lib
