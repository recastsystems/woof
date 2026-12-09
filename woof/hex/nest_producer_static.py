"""The fork static a producer suite reads, added to a nest's start file.

THE BREAKAGE THIS PREVENTS (2 March 2012 Kentucky, 3 km -> 1 km chain, 3 Dec 2026): a hrrrv5 nest cut from a hex
parent (`woof hex regional --parent-*`) is started from the parent's state remapped to the nest, so its init.nc
carries no landusef / soilf / lai12m (the RUC land-use and soil fractions and the monthly leaf area the fork's
init_atmosphere builds from the geography). The forecast then refused it ("start files must carry the Registry
dimensions nlcat ... nscat"). A start made from an analysis (HRRR, ERA5) goes through the producer and has them.

The producer's own static job is run on the nest's grid and every field the suite reads that the start file lacks is
copied in, with its dimensions. The atmosphere, soil state and every field already present are left untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def complete_nest_init(init: Path, grid: Path, suite: str, valid_time: str, geog: Path | None = None) -> dict:
    from netCDF4 import Dataset

    from woof.hex.mpasphys.rrfs import cold_start_rrfs as rrfs

    producer = rrfs.producer_for_suite(suite)
    if producer is None:
        return {"added": [], "reason": f"suite {suite} has no init producer"}
    _key, row = producer
    missing = rrfs.static_missing_fields(init, row)
    if not missing:
        return {"added": [], "reason": "the start file already carries every field the suite reads"}
    geog = geog or rrfs.default_static_geog()
    if geog is None:
        raise RuntimeError(f"{init} lacks {', '.join(missing)} and no geography root is known to build them "
                           "(GPUWM_WPS_GEOG or `woof fetch-geog`)")
    from woof.hex.mesh_point import thirty_second_supersample

    out = init.with_name(init.name + ".rrfs-static.nc")
    choice, _chosen = rrfs.deep_soil_choice(row, None)
    job = rrfs.static_job(row, grid=grid, geog=Path(geog), out=out, valid_time=valid_time, deep_soil=choice,
                          supersample_30s=thirty_second_supersample(grid))
    logs = init.with_name(init.name + ".rrfs-static-logs")
    logs.mkdir(exist_ok=True)
    rrfs.run_jobs(rrfs.resolve_worker(row, None), [job], logs)
    added = []
    with Dataset(out) as source, Dataset(init, "a") as target:
        for axis in ("latCell", "lonCell"):
            # The fork static keeps its coordinates in single precision.
            if not np.allclose(np.asarray(source[axis][:], dtype=np.float64),
                               np.asarray(target[axis][:], dtype=np.float64), rtol=0, atol=1e-6):
                raise RuntimeError(f"{out} and {init} differ in {axis}: not the same grid")
        for name in row["static"]["fields_read_by_the_suite"]:
            if name in target.variables or name not in source.variables:
                continue
            variable = source[name]
            for dimension in variable.dimensions:
                if dimension not in target.dimensions:
                    size = source.dimensions[dimension]
                    target.createDimension(dimension, None if size.isunlimited() else len(size))
            copy = target.createVariable(name, variable.dtype, variable.dimensions)
            copy.setncatts({k: variable.getncattr(k) for k in variable.ncattrs() if k != "_FillValue"})
            copy[:] = variable[:]
            added.append(name)
    still = rrfs.static_missing_fields(init, row)
    if still:
        raise RuntimeError(f"{init} still lacks {', '.join(still)} after the fork static was added")
    return {"added": added, "static": str(out)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m woof.hex.nest_producer_static", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--physics-suite", required=True)
    parser.add_argument("--start-time", required=True)
    parser.add_argument("--geog", type=Path)
    a = parser.parse_args(argv)
    print(json.dumps(complete_nest_init(a.init, a.grid, a.physics_suite, a.start_time, a.geog)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
