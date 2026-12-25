"""Compile the binary32 form of every kernel in the package and report the ones that keep a binary64 instruction.

A default run compiles :func:`woof.fp32_source.rewrite` of the units :mod:`woof.fp32_named` lists, and
``WOOF_BINARY32=all`` of every unit.  Where that text does not compile, the run
takes the unit as it is written and says so in one line, and a line is easy to read past: the GFS TKE boundary layer
ran in binary64 that way until 3.0.20's wizard matrix.  This check needs NVRTC and no card::

    python -m tools.binary32_check [--unit NAME] [--workers N] [--json FILE]

The units are the ones :mod:`tools.cuda_rounding_check` compiles: every ``.cu`` file, every source a factory composes
and every source spelled in Python, each with the options its compile site gives it.
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

#: Units whose binary64 words belong to strict numerics.  A default run does not launch them.
STRICT_ONLY = {
    "gfs_radiation_inputs[strict]": "the form strict numerics compiles; [fast] is the default's",
}

_WIDE = re.compile(r"\.f64\b|%fd\d")
_TARGET = re.compile(r"-+(?:arch|gpu-architecture)|-+dlcm|-+opt-out")
#: CuPy's own headers, which this check cannot give a unit: an include, not a comment that names one (MYNN's was left out so).
_CUPY_OWN = re.compile(r"#\s*include\s*[<\"]cupy/|\bCArray\s*<")


def name_of(key: str) -> str:
    """``composed:eeps[EEPS_NZ=50]`` -> ``eeps[EEPS_NZ=50]``."""
    return key.split(":", 1)[1] if ":" in key else key


def strict_only(key: str) -> bool:
    return name_of(key) in STRICT_ONLY


def binary64_instructions(ptx: str) -> list[str]:
    return [line for line in map(str.strip, ptx.splitlines()) if _WIDE.search(line) and not line.startswith(".reg")]


#: Functions the driver provides.
_BUILT_IN = {"vprintf", "__assertfail", "malloc", "free"}
_EXTERN = re.compile(r"\.extern\s+\.func\s+(?:\([^)]*\)\s*)?([A-Za-z_$][\w$]*)")


def undefined_functions(ptx: str) -> list[str]:
    """Functions the unit calls and does not hold: it compiles, and the module does not load."""
    return sorted(set(_EXTERN.findall(ptx)) - _BUILT_IN)


def check(job: tuple[str, str, tuple[str, ...], int]) -> dict:
    """One unit: ``ok``, or why its default form is not binary32."""
    key, source, options, arch = job
    from woof import fp32_source
    from woof.nvrtc_cache_key import compile_program

    def ptx_of(text):
        given = tuple(o for o in options if not _TARGET.match(o))
        if not any("std" in o for o in given):
            given = ("-std=c++17", *given)
        # through the keyed helper: a fixed program name compiled under another -ftz can be answered from NVRTC's
        # cache (A160)
        made = compile_program(text, (*given, f"--gpu-architecture=compute_{arch}"), name="unit.cu")
        return made if isinstance(made, str) else made.decode("utf-8", "replace")

    def first(error):
        told = "\n".join([str(getattr(error, "_msg", error)), *getattr(error, "__notes__", ())])
        said = re.findall(r"error[^\n]*", told)
        return " | ".join(said[:3])[:600] or repr(error)[:600]

    from woof.fp32 import chooses_widths
    if chooses_widths(source):
        return {"unit": key, "result": "ok", "why": "its few binary64 places are chosen, with their reason, in woof.fp32"}
    try:
        text = fp32_source.rewrite(source, options)
    except fp32_source.BitCodeLeft as error:
        return {"unit": key, "result": "ok", "why": f"compiled as written: it reads a binary64 word's bits ({error})"}
    except Exception as error:                                          # noqa: BLE001
        return {"unit": key, "result": "not converted", "why": repr(error)[:600]}
    try:
        ptx = ptx_of(text)
    except Exception as error:                                          # noqa: BLE001
        return {"unit": key, "result": "does not compile", "why": first(error)}
    missing = undefined_functions(ptx)
    if missing:
        return {"unit": key, "result": "does not load", "why": "undefined: " + ", ".join(missing[:8])}
    kept = binary64_instructions(ptx)
    return {"unit": key, "result": "binary64 left" if kept else "ok", "why": " | ".join(kept[:4])[:600]}


def units(root: Path = ROOT) -> list[tuple[str, str, tuple[str, ...]]]:
    """Every source with a kernel of its own, once, with its options."""
    from tools.cuda_rounding_check import composed_units, source_units

    from woof.ensemble import gust

    # a template spelled in Python is not a source until its module has filled it in
    filled = {"woof/ensemble/gust.py": gust}
    listed = [u for u in source_units(root)[0] if u.key.split(":")[1:2] not in [[path] for path in filled]] + composed_units(root)
    listed += [type(listed[0])(f"filled:{path}", module.SOURCE, tuple(module.KERNEL_OPTIONS))
               for path, module in filled.items()]
    found, seen = [], set()
    for unit in listed:
        made = (unit.source, tuple(unit.options))
        if "__global__" in unit.source and not _CUPY_OWN.search(unit.source) and made not in seen:
            seen.add(made)
            found.append((unit.key, *made))
    return found


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unit", action="append", default=[], help="unit name substring, repeatable")
    parser.add_argument("--arch", type=int, default=120, help="NVRTC target (default: 120)")
    parser.add_argument("--workers", type=int, default=min(16, max(4, (os.cpu_count() or 8) // 2)))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    jobs = [(*u, args.arch) for u in units() if not args.unit or any(n in u[0] for n in args.unit)]
    # the longest first, so that no worker starts one at the end
    jobs.sort(key=lambda job: -len(job[1]))
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sorted(pool.map(check, jobs), key=lambda row: row["unit"])
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    bad = [row for row in rows if row["result"] != "ok" and not strict_only(row["unit"])]
    print(f"{len(rows)} units compiled in binary32 for sm_{args.arch}; {len(bad)} are not binary32")
    for row in bad:
        print(f"  {row['unit']}: {row['result']}: {row['why']}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
