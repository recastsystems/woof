#!/usr/bin/env python3
"""Make src/hexcore/data/published-static-repairs.v1.json: what a published global static has wrong beside 180 degrees.

make_published_static_repairs.py FOLDER OUT.json, where FOLDER holds for each mesh x1.N three statics of rw_mpas_static
--native-init --native-gwd-static on the published grid and WPS_GEOG:
  x1.N.A.nc  the published file (gpuwm 5bf7ed8, --native-subpixels; its sha256 is global-runs.v1.json's)
  x1.N.B.nc  the same form with gpuwm 3.0.20's repair of the false water (gpuwm 32d32eb0, --native-subpixels)
  x1.N.C.nc  gpuwm 3.0.20's default form
The cells are those where A and B differ. Their values are B's, and C's for the two albedo fields: MPAS-A's form counts the
water samples of a shore cell as nearly black, which the run mends for every other cell (woof.hex.albedo_place)."""
import hashlib
import json
from pathlib import Path
import sys

import netCDF4
import numpy as np

FROM_DEFAULT = ("albedo12m", "snoalb")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def main(folder, out):
    folder, meshes = Path(folder), {}
    for a_path in sorted(folder.glob("x1.*.A.nc"), key=lambda p: int(p.name.split(".")[1])):
        mesh = a_path.name.removesuffix(".A.nc")
        a, b, c = (netCDF4.Dataset(folder / f"{mesh}.{k}.nc") for k in "ABC")
        for data in (a, b, c):
            data.set_auto_maskandscale(False)
        cells = {}
        for name in a.variables:
            before, after = a[name][:], b[name][:]
            if before.tobytes() == after.tobytes():
                continue
            assert a[name].dimensions[0] == "nCells", name
            for cell in np.where((before != after).reshape(len(before), -1).any(axis=1))[0].tolist():
                value = (c if name in FROM_DEFAULT else b)[name][cell]
                cells.setdefault(cell, {})[name] = np.asarray(value).tolist()
        lat, lon = np.degrees(a["latCell"][:]), np.degrees(a["lonCell"][:])
        meshes[mesh] = {"static_sha256": digest(a_path), "static_bytes": a_path.stat().st_size,
                        "sea_to_land": sum("landmask" in row for row in cells.values()),
                        "cells": [{"cell": cell, "lat": round(float(lat[cell]), 2), "lon": round(float(lon[cell]), 2),
                                   "fields": cells[cell]} for cell in sorted(cells)]}
    head = {"schema": "gpuwm-hex.published-static-repairs/v1",
            "about": "Cells of the published global statics that hold the false water of the land-use and soil data beside "
                     "180 degrees, with their right values (cell counted from 0). woof.hex.published_static applies them. "
                     "Made by tools/make_published_static_repairs.py."}
    text = json.dumps(head, indent=1)[:-2] + ',\n "meshes": {\n'
    text += ",\n".join(f'  "{mesh}": ' + json.dumps({k: v for k, v in row.items() if k != "cells"})[:-1] + ', "cells": [\n'
                       + ",\n".join("   " + json.dumps(cell) for cell in row["cells"]) + "\n  ]}" for mesh, row in meshes.items())
    Path(out).write_text(text + "\n }\n}\n", encoding="utf-8", newline="\n")
    print({mesh: (len(row["cells"]), row["sea_to_land"]) for mesh, row in meshes.items()}, json.loads(Path(out).read_text())["schema"])


if __name__ == "__main__":
    main(*sys.argv[1:])
