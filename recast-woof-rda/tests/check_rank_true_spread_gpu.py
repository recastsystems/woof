"""The true spread on one card against two ranks (both on one card): the same N, the same increments, the same adjoint.

    python tests/check_rank_true_spread_gpu.py MESH_RECEIPT.json

Uses the engine's own partition, halo exchange and shared-memory sums on a real limited-area mesh.
"""
import json
import multiprocessing as mp
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

SCALES = ((0.35, 3, 1), (0.35, 10, 2), (0.30, 36, 3))
PARTS = [
    {"distance_km": 20, "depth_m": 1000, "u": 0.9, "v": 0.9, "th": [[0, 0.7], [500, 0.3]], "qv": 0.0008},
    {"distance_km": 200, "depth_m": {"u": 500, "v": 500, "th": [[0, 200], [500, 500]], "qv": [[0, 300], [500, 1100]]}, "u": 0.9, "v": 0.9, "th": [[0, 0.8], [500, 0.4]], "qv": 0.0006},
]


def work(B, large, cells, coarse):
    """N, S v and S^T x for fields made from the global cell numbers."""
    import cupy as cp
    from woof_rda.engines.fourdvar.true_spread import _signs

    nz = B.N.shape[1]
    x = _signs(cp, cp.asarray(cells), nz, 1001)
    v = cp.asarray(np.random.default_rng(3).standard_normal(coarse, dtype=np.float32))
    return {"N": B.N, "fwd": B.apply_sqrt(x), "adj": B.apply_sqrt_t(x), "large": large.fwd(v, 2), "large_adj": large.adj(x, 2), "cells": np.asarray(cells)}


def rank_main(rank, spec, pkl, init_nc, out):
    import cupy as cp
    from woof_rda.engines.fourdvar import distributed_4dvar as D
    from woof_rda.engines.fourdvar.true_spread import LargeParts, ScaledAverages, column_of_all_ranks

    part = pickle.loads(Path(pkl).read_bytes())
    comm = D.ShmComm(spec, rank, register_cuda_pinned=True)
    try:
        layout = part["layouts"][rank]
        halo = D.ShmHaloExchanger(rank, part["layouts"], part["tables"], part["field_indices"], comm, fct_scale_parts=1)
        geom = D.build_local_mpas_gpu_geometry(init_nc, layout, mesh_topology="regional")
        own = np.asarray(geom.cell_l2g)[: geom.nOwnedCells]
        B = ScaledAverages(D.DistributedMultiScaleMpasB(geom, halo, SCALES), own)
        large = LargeParts(lambda dx, corr: D.DistributedRegionalSynopticCoarseB(geom, comm, dx_km=dx, corr_km=corr), PARTS,
                           column_of_all_ranks(comm, geom.z_agl_np, own), geom.z_agl_np[: len(own)])
        got = work(B, large, own, large.coarse_size)
        np.savez(f"{out}-{rank}.npz", **{k: (v if isinstance(v, np.ndarray) else cp.asnumpy(v)) for k, v in got.items()})
        comm.barrier()
    finally:
        comm.close()


def main():
    import cupy as cp
    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import MpasGpuGeometry, MultiScaleMpasB
    from woof_rda.engines.fourdvar import distributed_4dvar as D
    from woof_rda.engines.fourdvar.all7_obs_operators_gpu import SynopticCoarseB
    from woof_rda.engines.fourdvar.true_spread import LargeParts, ScaledAverages, _signs, column_heights

    r = json.loads(Path(sys.argv[1]).read_text())
    part = D.partition_mpas_mesh_for_da(r["grid_nc"], r["init_nc"], 2, ring_depth=3)
    shm = Path("/dev/shm/woof_check_true_spread")
    shutil.rmtree(shm, ignore_errors=True)
    spec = D.init_shm_comm_dir(shm, 2, part["peers_by_rank"], max_peer_bytes=64 * 1024 * 1024)
    (shm / "part.pkl").write_bytes(pickle.dumps(part))
    try:
        ctx = mp.get_context("spawn")
        procs = [ctx.Process(target=rank_main, args=(k, spec, str(shm / "part.pkl"), r["init_nc"], str(shm / "got"))) for k in range(2)]
        [p.start() for p in procs]
        [p.join(300) for p in procs]
        assert [p.exitcode for p in procs] == [0, 0], [p.exitcode for p in procs]
        got = [dict(np.load(shm / f"got-{k}.npz")) for k in range(2)]
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    make = getattr(MpasGpuGeometry, "from_init", None) or next(getattr(MpasGpuGeometry, n) for n in dir(MpasGpuGeometry) if n.startswith(("from_", "build", "load")))
    geom = make(r["init_nc"])
    B = ScaledAverages(MultiScaleMpasB(geom, SCALES))
    large = LargeParts(lambda dx, corr: SynopticCoarseB(geom, dx_km=dx, corr_km=corr), PARTS, column_heights(geom.z_agl_np), geom.z_agl_np)
    one = {k: (v if isinstance(v, np.ndarray) else cp.asnumpy(v)) for k, v in work(B, large, np.arange(geom.nCells), large.coarse_size).items()}
    ok = True
    for k in ("N", "fwd", "adj", "large"):
        two = np.empty_like(one[k])
        for g in got:
            two[g["cells"]] = g[k]
        far = float(np.abs(two - one[k]).max() / np.abs(one[k]).max())
        print(f"{k:10s} equal bit for bit {bool(np.array_equal(two, one[k]))}, largest difference {far:.1e} of the largest value")
        ok &= far < 2e-6
    for g in got:
        far = float(np.abs(g["large_adj"] - one["large_adj"]).max() / np.abs(one["large_adj"]).max())
        print(f"large_adj  largest difference {far:.1e}")
        ok &= far < 2e-6
    # <fwd(a), b> = <a, adj(b)> with two different vectors, on the card's own kernels
    a, b = (_signs(cp, cp.arange(geom.nCells), one["N"].shape[1], d) for d in (2001, 2002))
    dot = lambda x, y: float(cp.sum(x.astype(cp.float64) * y))
    size = lambda x, y: dot(x, x) ** 0.5 * dot(y, y) ** 0.5
    y = B.apply_sqrt(a)
    far = [abs(dot(y, b) - dot(a, B.apply_sqrt_t(b))) / size(y, b)]
    v = cp.asarray(np.random.default_rng(4).standard_normal(large.coarse_size, dtype=np.float32))
    for j in range(4):
        y = large.fwd(v, j)
        far.append(abs(dot(y, b) - dot(v, large.adj(b, j))) / size(y, b))
    print("map against adjoint, two vectors: storm part, larger parts u v theta vapour:", " ".join(f"{x:.1e}" for x in far))
    ok &= max(far) < 1e-5
    N = one["N"]
    print("N at the ground, 5th, 20th level: median", np.median(N[:, [0, 5, 20]], axis=0).round(2), "1st to 99th percentile over cells", np.percentile(N[:, 0], [1, 99]).round(2))
    print("RANKS-OK" if ok else "RANKS-DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
