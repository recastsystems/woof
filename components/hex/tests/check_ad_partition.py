"""Check MPAS one-based NetCDF and zero-based in-memory adjoint partitions.

Run with a grid or static file. Supplying an open regional grid exercises
the mixed use of zero as a missing cell in NetCDF and as cell 0 in memory.
"""

import sys
from types import SimpleNamespace

import netCDF4 as nc
import numpy as np
from woof.hex.ad.compiled.halo_ad import build_all, partition_mesh_gpmetis


def compare(path):
    incidence = ("cellsOnCell", "cellsOnEdge", "cellsOnVertex", "edgesOnEdge")
    with nc.Dataset(path) as d:
        d.set_auto_mask(False)
        arrays = {
            key: d[key][:]
            for key in (
                *incidence,
                "xCell",
                "yCell",
                "zCell",
                "nEdgesOnCell",
                "nEdgesOnEdge",
            )
        }
        print(
            "cells edges open_sides dcEdge_percentiles",
            len(arrays["xCell"]),
            len(arrays["cellsOnEdge"]),
            int((arrays["cellsOnEdge"] == 0).sum()),
            np.percentile(d["dcEdge"][:], [5, 50, 95]),
            flush=True,
        )
    assert arrays["cellsOnEdge"].max() == len(arrays["xCell"])
    converted = {
        k: v.astype(np.int32) - 1 if k in incidence else v for k, v in arrays.items()
    }

    def plan(data):
        return build_all(partition_mesh_gpmetis(SimpleNamespace(arrays=data), 2))

    expected = plan(converted)
    actual = plan(arrays)
    for a, b in zip(actual, expected, strict=True):
        assert a.receipt() == b.receipt()
        for src, dst in zip(a.peers, b.peers, strict=True):
            for name in ("cell_send", "cell_recv", "edge_send", "edge_recv"):
                assert len(getattr(src, name)) > 0
                np.testing.assert_array_equal(getattr(src, name), getattr(dst, name))
        print(a.receipt(), flush=True)
    return actual


if __name__ == "__main__":
    compare(sys.argv[1])
