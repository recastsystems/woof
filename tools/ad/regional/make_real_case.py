# SPDX-License-Identifier: Apache-2.0
"""Make a real case's WRF-input folder for the regional adjoint's gates, through the engine's own front door.

    python tools/ad/regional/make_real_case.py storm48 OUT_ROOT --geog-root GEOG

The work is ``woof.ad.regional.realcase.make`` (shipped with the package, which also calls it on a case's
first use): ``woof go real_cases/storm48.toml --prepare-only``, then ``OUT_ROOT/storm48/`` with
``wrfinput_d01``, ``wrfbdy_d01`` and ``namelist.input``.  Point ``WOOF_AD_REAL_CASES`` at OUT_ROOT and
``woof adjoint-test storm48-real`` builds the case from it (``woof.ad.regional.cases.real_case_folder``).
"""
from __future__ import annotations

import argparse
import subprocess  # noqa: F401  (tests patch subprocess.run through this module)
import sys

from woof.ad.regional.realcase import EXPECTED, NAMES, TOMLS, make

__all__ = ["EXPECTED", "TOMLS", "make", "main"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("name", choices=NAMES)
    ap.add_argument("out_root")
    ap.add_argument("--geog-root", default=None)
    a = ap.parse_args(argv)
    print(make(a.name, a.out_root, a.geog_root, python=sys.executable))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
