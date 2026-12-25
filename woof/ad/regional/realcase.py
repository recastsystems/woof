# SPDX-License-Identifier: Apache-2.0
"""The real cases' WRF-input folders, made through the engine's own front door on first use.

``storm48-real``, ``storm48calm-real`` and ``storm48calm-real-diff6off`` (and the folder
``--wrfinput`` takes for ``storm192``) start from the HRRR analysis and forecasts of 18Z 21 May 2024.
:func:`make` runs ``woof go real_cases/NAME.toml --prepare-only`` (the TOML ships with the package; it
fetches the HRRR files from NOAA's public archive and runs the engine's own WPS / real path), then writes
``OUT_ROOT/NAME/`` with ``wrfinput_d01``, ``wrfbdy_d01`` and ``namelist.input``.  The namelist's
``interval_seconds`` is the cadence of the ``wrfbdy_d01`` beside it.

``woof.ad.regional.cases.real_case_folder`` calls it the first time a case is asked for and no folder is
found, into :func:`cache_root`, so ``woof sensitivity storm48-real`` runs from a pip install.

The sha256 of the files the door made (storm48 and storm48calm on 26 Nov 2026, gpuwm 3.0.6; storm192 on
15 Dec 2026, 3.0.16) are in :data:`EXPECTED`; a different engine version may write different bytes, which
is reported and not refused.
"""
from __future__ import annotations

import hashlib
import pathlib
import re
import shutil
import subprocess
import sys

__all__ = ["TOMLS", "EXPECTED", "NAMES", "cache_root", "make"]

#: The case TOMLs (package data).
TOMLS = pathlib.Path(__file__).resolve().parent / "real_cases"
EXPECTED = {
    "storm48": {
        "wrfinput_d01": "463c028115ecd72e9a60fb643f0740043fddc430997e442cda7cc9a1cc5a072c",
        "wrfbdy_d01": "a1b16c57276fbd2bb89489b84d1240a73aa1c61dc687f4ee3353ecddc67b0ec4",
    },
    # the storm48 storm's whole neighbourhood, 576 km square at 3 km and 50 levels: the size the single-precision
    # derivative is checked at (docs/adjoint.md, "Single-precision derivative").  No built-in case reads it: give the
    # folder to --wrfinput
    "storm192": {
        "wrfinput_d01": "1141a4dfa339e105931802d72e889dc394af0e0ee3bf902a340caa456de35021",
        "wrfbdy_d01": "6d5139ddd8443603be4adf3790b7d069e10c936edce4b3f46b90b5a1e6eaa960",
    },
    "storm48calm": {
        "wrfinput_d01": "c0399d23687e10ec9235f06852cd4b5a6adfb028793098ad1fa65426fc973051",
        "wrfbdy_d01": "508e2709065a5cdb830403e0e1392ef9a5f9a7ea02f4bd292a61000345d94cf6",
    },
}
NAMES = tuple(sorted(EXPECTED))


def cache_root() -> pathlib.Path:
    """Where a folder made on first use goes (``woof.ad.regional.cases.real_case_cache``)."""
    from woof.ad.regional.cases import real_case_cache
    return real_case_cache()


def make(name: str, out_root, geog_root=None, python=sys.executable) -> pathlib.Path:
    """Make ``OUT_ROOT/NAME/`` through ``woof go NAME.toml --prepare-only``; its path.

    ``geog_root`` is the WPS geography (``--geog-root``; None: the engine's own default and its remedy line).
    A failed preparation raises ``subprocess.CalledProcessError`` with the engine's own message printed above it.
    """
    if name not in EXPECTED:
        raise ValueError(f"no real case {name!r}: the cases are {', '.join(NAMES)}")
    out_root = pathlib.Path(out_root).resolve()
    work = out_root / f"{name}-work"
    work.mkdir(parents=True, exist_ok=True)
    toml = (TOMLS / f"{name}.toml").read_text(encoding="utf-8")
    toml = re.sub(r'(?m)^out = .*$', f'out = "{(work / ("data-" + name)).as_posix()}"', toml)
    (work / f"{name}.toml").write_text(toml, encoding="utf-8")
    cmd = [python, "-m", "woof", "go", f"{name}.toml", "--prepare-only", "--outdir", str(work / f"{name}-run"),
           "--run-stamp", "off"]
    if geog_root:
        cmd += ["--geog-root", str(geog_root)]
    subprocess.run(cmd, cwd=work, check=True)
    src = work / f"{name}-run" / "chain" / "prep" / "wrf-native-input"
    dst = out_root / name
    dst.mkdir(parents=True, exist_ok=True)
    for f in ("wrfinput_d01", "wrfbdy_d01"):
        shutil.copyfile(src / f, dst / f)
    code = ("import sys; from woof.experiment import load_experiment; "
            "from woof.hrrr_route_inputs import render_namelist_input; "
            "sys.stdout.write(render_namelist_input(load_experiment(sys.argv[1]), boundary=sys.argv[2]))")
    nl = subprocess.run([python, "-c", code, str(work / f"{name}.toml"), str(dst / "wrfbdy_d01")], check=True,
                        capture_output=True, text=True)
    (dst / "namelist.input").write_text(nl.stdout, encoding="utf-8")
    for f, want in EXPECTED.get(name, {}).items():
        got = hashlib.sha256((dst / f).read_bytes()).hexdigest()
        print(f"{f}: sha256 {got} ({'as recorded' if got == want else 'differs from ' + want})")
    shutil.rmtree(work, ignore_errors=True)       # the fetched files and the preparation: the folder is what is kept
    return dst


def main(argv=None) -> int:
    """``python -m woof.ad.regional.realcase NAME OUT_ROOT [--geog-root GEOG]``."""
    import argparse
    ap = argparse.ArgumentParser(prog="python -m woof.ad.regional.realcase",
                                 description="make a real case's WRF-input folder for the regional adjoint")
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("out_root", nargs="?", default=None, help=f"default: {cache_root()}")
    ap.add_argument("--geog-root", default=None, help="the WPS geography (default: the engine's own)")
    a = ap.parse_args(argv)
    print(make(a.name, a.out_root or cache_root(), a.geog_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
