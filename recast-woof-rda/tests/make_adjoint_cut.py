"""Cut the closest 94,592 cells of the 15 km mesh. Only geometry consumed by fast."""

import numpy as np, netCDF4 as nc, sys
from pathlib import Path

f = Path(sys.argv[1])
if Path("cut.nc").exists():
    raise FileExistsError("cut.nc")
with nc.Dataset(f) as g, nc.Dataset("cut.nc", "w", clobber=False) as out:
    g.set_auto_mask(False)
    assert len(g.dimensions["nCells"]) == 2621442
    lat, lon = g["latCell"][:], g["lonCell"][:]
    a, b = np.deg2rad([35.8, -88.5])
    n = 94592
    cos = np.sin(lat) * np.sin(a) + np.cos(lat) * np.cos(a) * np.cos(lon - b)
    cells = np.sort(np.argpartition(-cos, n)[:n])
    eoc = g["edgesOnCell"][:][cells]
    edges = np.unique(eoc[eoc > 0]) - 1

    def lookup(key, ix):
        v = np.zeros(len(g.dimensions[key]) + 1, "i")
        v[ix + 1] = np.arange(1, len(ix) + 1)
        return v

    c = lookup("nCells", cells)
    e = lookup("nEdges", edges)
    for k, v in [
        ("nCells", n),
        ("nEdges", len(edges)),
        ("TWO", 2),
        ("maxEdges", eoc.shape[1]),
        ("nVertLevels", 59),
        ("nVertLevelsP1", 60),
    ]:
        out.createDimension(k, v)
    for k in "cellsOnCell edgesOnCell nEdgesOnCell cellsOnEdge dvEdge angleEdge areaCell latCell lonCell".split():
        v = g[k]
        field = v[:][cells if v.dimensions[0] == "nCells" else edges]
        if k.startswith("cellsOn"):
            field = c[field]
        if k == "edgesOnCell":
            field = e[field]
        if k == "areaCell":
            field *= 6371000.0**2
        if k == "dvEdge":
            field *= 6371000.0
        out.createVariable(k, field.dtype, v.dimensions)[:] = field
    out.createVariable("zgrid", "f", ("nCells", "nVertLevelsP1"))[:] = np.linspace(
        0, 17700, 60
    )
    print(
        "cells",
        n,
        "edges",
        len(edges),
        "levels",
        59,
        "centre_deg",
        35.80,
        -88.50,
        "radius_km",
        np.arccos(cos[cells].min()) * 6371,
        "mean_m2",
        out["areaCell"][:].mean(),
    )
