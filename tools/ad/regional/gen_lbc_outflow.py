#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the tangent-linear and adjoint kernels of the outflow edge (woof/core/kernels/lbc_outflow.cu).

    python tools/ad/regional/gen_lbc_outflow.py --generator PATH [--out DIR]

Writes lbc_outflow_{tl,ad}.cu and lbc_outflow_ad_meta.json with tools/ad/cuda-ad-gen from the text the engine
compiles.  tools/ad/regional/regen.py builds the generator, calls this script and checks the committed bytes.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gen_les

KERNELS = ("edge_outflow_weight", "edge_outflow_columns", "edge_wind_shape", "edge_outflow_wind", "edge_outflow_scalar")
ENTRIES = ({"stem": "lbc_outflow", "module": "lbc_outflow", "kernels": list(KERNELS),
            "notice": "generated from gpuwm's own outflow edge (Apache-2.0)"},)
OUT_DIR = gen_les.ROOT / "woof" / "ad" / "regional" / "families" / "lbc_outflow" / "generated"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--generator", type=Path, required=True, help="a built cuda-ad-gen")
    ap.add_argument("--out", type=Path, default=OUT_DIR, help="output folder (default: the family's generated/)")
    args = ap.parse_args(argv)
    names = gen_les.generate(args.generator, args.out, ENTRIES)
    print(f"gen_lbc_outflow: wrote {len(names)} files to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
