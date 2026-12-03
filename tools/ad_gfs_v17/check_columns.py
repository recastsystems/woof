# SPDX-License-Identifier: Apache-2.0
"""Gates of every gfs_v17 twin on the reference harness's real columns (binary64), and the step's coverage.

usage:
  python tools/ad_gfs_v17/check_columns.py --dumps DIR --out OUT.json [--only SLOT,...] [--sizes 1e-4,1e-5,1e-6,1e-7]

The same as ``woof adjoint-test --suite gfs_v17 --columns DIR/00_pool_before_get_prs_fv3.nc --json OUT.json``
(woof.ad.gfs_v17.columns).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--sizes", default="1e-2,1e-3,1e-4,1e-5,1e-6,1e-7")
    ap.add_argument("--radiation-data", default=os.environ.get("WOOF_GFS_RADIATION_DATA"))
    ap.add_argument("--drag-overrides", default='{"knob_ugwp_tauamp": 7.75e-3}')
    a = ap.parse_args()
    from woof.ad.gfs_v17.columns import dump, run_columns, verdict
    rep = run_columns(os.path.join(a.dumps, "00_pool_before_get_prs_fv3.nc"),
                      only=tuple(x for x in a.only.split(",") if x),
                      sizes=tuple(float(x) for x in a.sizes.split(",")), radiation_data=a.radiation_data,
                      drag_overrides=json.loads(a.drag_overrides) if a.drag_overrides else {}, log=print)
    rep["fails"] = verdict(rep)
    dump(rep, a.out)
    print("whole step:", rep["whole_step"])
    print("FAILS:", rep["fails"] or "none")


if __name__ == "__main__":
    main()
