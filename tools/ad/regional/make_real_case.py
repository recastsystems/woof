# SPDX-License-Identifier: Apache-2.0
"""Make a real case's WRF-input folder for the regional adjoint's gates, through the engine's own front door.

    python tools/ad/regional/make_real_case.py storm48 OUT_ROOT --geog-root GEOG

runs ``woof go real_cases/storm48.toml --prepare-only`` (it fetches the HRRR
analysis and forecasts of 18Z 21 May 2024 from NOAA's public archive and runs
the engine's own WPS / real path), then writes ``OUT_ROOT/storm48/`` with
``wrfinput_d01``, ``wrfbdy_d01`` and ``namelist.input``.  The namelist's
``interval_seconds`` is the cadence of the ``wrfbdy_d01`` beside it.  Point
``WOOF_AD_REAL_CASES`` at OUT_ROOT and ``woof adjoint-test storm48-real``
builds the case from it (``woof.ad.regional.cases.real_case_folder``).

The sha256 of the files the door made (storm48 and storm48calm on 26 Nov 2026,
gpuwm 3.0.6; storm192 on 15 Dec 2026, 3.0.16) are in ``EXPECTED``; a different engine version may write different bytes, which the
tool reports and does not refuse.
"""
from __future__ import annotations

import argparse
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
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


def make(name: str, out_root, geog_root=None, python=sys.executable) -> pathlib.Path:
    out_root = pathlib.Path(out_root).resolve()
    work = out_root / f"{name}-work"
    work.mkdir(parents=True, exist_ok=True)
    toml = (HERE / "real_cases" / f"{name}.toml").read_text(encoding="utf-8")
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
    return dst


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", choices=sorted(EXPECTED))
    ap.add_argument("out_root")
    ap.add_argument("--geog-root", default=None)
    a = ap.parse_args(argv)
    print(make(a.name, a.out_root, a.geog_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
