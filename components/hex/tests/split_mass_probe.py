"""Exercise the production diagnostic reductions on initialized columns with NumPy.

Use GRID INIT. Supply the mesh with the forecast door's gpmetis available.
The array operations and device context use host stand-ins. This isolates
rounding across rank cuts from differences in the atmospheric integration.
"""
import argparse
from contextlib import nullcontext
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np


class HostArrays:
    """Enough of the device API for the diagnostic, including the column formula."""
    cuda = NS(Device=lambda device=None: nullcontext() if device is not None else NS(id=-1))
    float64, int32, int64 = np.float64, np.int32, np.int64
    empty, asarray, asnumpy = staticmethod(np.empty), staticmethod(np.asarray), staticmethod(np.asarray)
    min, max, sum = staticmethod(np.min), staticmethod(np.max), staticmethod(np.sum)

    @staticmethod
    def ReductionKernel(*args):
        return lambda rho, area, rdzw: np.sum(rho.astype(np.float64) * area / rdzw)

    @staticmethod
    def ElementwiseKernel(*args):
        def columns(rho, area, rdzw, levels, stride, col):
            col.fill(0.)
            for level in range(levels):
                col += rho[level, :len(col)].astype(np.float64) * area[:len(col)] / rdzw[level]
        return columns


def run(rho, area, rdzw, theta, tracer, partitions):
    from woof.hex.cuda_fullstep_lts_active import FullStepLtsActive
    from woof.hex.cuda_fullstep_lts_multi import FullStepLtsMulti
    from woof.hex.drivers import run_cuda_v841_forecast as forecast

    accepts_receipt = "receipt" in inspect.signature(forecast._owned_dry_mass).parameters

    def calculate(parts, split):
        units = []
        health = []
        for rank, ids in enumerate(parts):
            state = NS(rho=np.ascontiguousarray(rho[:, ids]), rho_theta=theta[:, ids],
                       scalars=tracer[:, ids][None, :, :])
            atmosphere = NS(state=state, mesh=NS(area_cell=area[ids]), vertical=NS(rdzw=rdzw))
            weight = area[ids].astype(np.float64)[None, :] / rdzw.astype(np.float64)[:, None]
            units.append(NS(driver=NS(atmosphere=atmosphere), device=rank, n_owned_cells=len(ids),
                            mass_weight=weight, interior_weight=None))
            row = dict(step=1)
            value, note = forecast._owned_dry_mass(atmosphere, state, lambda _: len(ids), HostArrays,
                                                   **({"receipt": row} if accepts_receipt else {}))
            if note is not None:
                raise AssertionError(note)
            row["dry_mass_kg"] = value
            health.append(row)
        result = forecast.dry_mass_summary([health])["first"]
        if split:
            totals = FullStepLtsMulti.totals(NS(cp=HostArrays, blocks=units, ntr=1))
        else:
            from woof.hex.cuda_fullstep_lts_scalars import ScalarInterfaces
            scalars = NS(ntr=1, cp=HostArrays, classes=[NS(klass=u) for u in units])
            scalars.totals = lambda: ScalarInterfaces.totals(scalars)
            totals = FullStepLtsActive.totals(NS(cp=HostArrays, classes=units, scalars=scalars))
        return dict(health_mass=result["dry_mass_kg"], dry_mass=totals["dry_mass"],
                    rho_theta=totals["rho_theta"], tracer_mass=totals["tracer_mass"][0])

    whole = calculate([np.arange(len(area))], False)
    runs = []
    for parts in partitions:
        if not np.array_equal(np.sort(np.concatenate(parts)), np.arange(len(area))):
            raise ValueError("incomplete owner set")
        split = calculate(parts, True)
        runs.append(dict(ranks=len(parts), owned=list(map(len, parts)), values=split,
                         different={key: int(val.hex() != whole[key].hex()) for key, val in split.items()},
                         delta={key: val-whole[key] for key, val in split.items()}))
    return dict(cells=len(area), levels=len(rdzw), whole=whole, splits=runs)


def main():
    from woof.netcdf_bridge import open_dataset
    from woof.hex.drivers.samehost_forecast_v841 import built_layout_arguments, _layouts_and_tables
    from woof.hex.file_digest import sha256_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", type=Path)
    parser.add_argument("init", type=Path)
    args = parser.parse_args()
    mesh_hash = sha256_file(args.grid)
    parts = []
    hashes = []
    for count in (2, 3, 4):
        options = built_layout_arguments(NS(), NS(grid=args.grid), count)
        hashes.append(sha256_file(options.samehost_part))
        layouts, _ = _layouts_and_tables(options.samehost_layouts, mesh_sha256=mesh_hash, part_sha256=hashes[-1])
        parts.append([p.cell_l2g[:p.n_owned_cells].copy() for p in layouts])
        del layouts
    with open_dataset(args.init) as ds:
        def read(key):
            return np.asarray(ds.variables[key][...], dtype=np.float32).squeeze().T
        rho, area, rdzw = read("rho"), read("areaCell"), read("rdzw")
        result = run(rho, area, rdzw, rho * read("theta"), read("qv"), parts)
    print(json.dumps(dict(grid=mesh_hash, init=sha256_file(args.init), partitions=hashes, **result), indent=2))
    return int(any(any(s["different"].values()) for s in result["splits"]))


if __name__ == "__main__":
    raise SystemExit(main())
