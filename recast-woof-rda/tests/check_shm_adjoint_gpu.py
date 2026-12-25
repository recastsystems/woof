"""Run from the folder containing the 15 km cut.nc with 1 or 2 visible cards.

Use check_shm_adjoint_gpu.py 2 mixed to force rank-local transport disagreement.
Use check_shm_adjoint_gpu.py 2 state to omit entire fields on alternate ranks.
Use check_shm_adjoint_gpu.py 2 filters to check the covariance operators.
"""

import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

import netCDF4 as nc
import numpy as np
from woof_rda.engines.fourdvar.distributed_4dvar import (
    ShmComm,
    ShmHaloExchanger,
    init_shm_comm_dir,
)


def tables():
    from types import SimpleNamespace as T

    with nc.Dataset("cut.nc") as g:
        g.set_auto_mask(False)
        lon, coc, eoc, coe = [
            g[k][:] for k in ("lonCell", "cellsOnCell", "edgesOnCell", "cellsOnEdge")
        ]
    owner = (lon >= np.median(lon)).astype(int)
    assert len(lon) == 94592 and len(coe) == 284904
    assert np.all(coe.max(axis=1) > 0)
    edgeowner = owner[np.where(coe[:, 0] > 0, coe[:, 0], coe[:, 1]) - 1]
    layout = []
    local = {}
    for r in (0, 1):
        own = np.flatnonzero(owner == r)
        ring = np.full(len(lon), -1)
        ring[own] = 0
        for i in range(3):
            n = coc[ring == i]
            ix = n[n > 0] - 1
            ring[ix[ring[ix] < 0]] = i + 1
        ids = np.concatenate([np.flatnonzero(ring == i) for i in range(4)])
        ed = eoc[ids]
        edges = np.unique(ed[ed > 0]) - 1
        eown = np.flatnonzero(edgeowner == r)
        gids = np.r_[eown, edges[edgeowner[edges] != r]]
        local[r, "cell"] = ids, len(own)
        local[r, "edge"] = gids, len(eown)
        layout.append(
            T(
                cell_l2g=ids,
                cell_ring=ring[ids],
                n_owned_cells=len(own),
                n_local_cells=len(ids),
                n_owned_edges=len(eown),
                n_local_edges=len(gids),
            )
        )
    out = []
    for r, L in enumerate(layout):
        peer = T(peer=1 - r)
        for kind in ("cell", "edge"):
            ids, n = local[r, kind]
            remote, m = local[1 - r, kind]
            send = np.searchsorted(ids[:n], remote[m:])
            assert np.array_equal(ids[send], remote[m:])
            setattr(peer, kind + "_send", send)
            setattr(peer, kind + "_recv", np.arange(n, len(ids)))
        out.append(T(peers=(peer,)))
    return layout, out


def check_filters(rank, layout, comm, halo):
    """Use two independent probes. Count a shared control only once after reduction."""
    import cupy as cp
    from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import (
        MpasGpuGeometry,
        MultiScaleMpasB,
    )
    from woof_rda.engines.fourdvar.distributed_4dvar import (
        DistributedMultiScaleMpasB,
        DistributedRegionalSynopticCoarseB,
        DistributedSphericalSynopticCoarseB,
        DistributedSurface2DCoarseB,
        build_local_mpas_gpu_geometry,
    )

    g = build_local_mpas_gpu_geometry("cut.nc", layout)
    wc = MpasGpuGeometry.from_mpas_nc("cut.nc")
    assert g.nVert == wc.nVert == 59
    ids = cp.asarray(layout.cell_l2g[: g.nOwnedCells])
    part = DistributedMultiScaleMpasB(g, halo)
    whole = MultiScaleMpasB(wc, scales=part.scales, passes_as_given=True)
    assert 0 < int(cp.count_nonzero(g.bdyWeight[: g.nOwnedCells])) < g.nOwnedCells

    def probe(size, seed):
        return cp.asarray(
            np.random.default_rng(seed).standard_normal(size, dtype=np.float32)
        ) + cp.float32(0.04)

    def dot(x, y):
        assert x.shape == y.shape
        return float(cp.sum(cp.multiply(x, y, dtype="d"), dtype="d"))

    def close(name, lhs, rhs, shared):
        a = comm.allreduce_sum_f64(lhs)
        b = rhs if shared else comm.allreduce_sum_f64(rhs)
        err = abs(a - b) / max(abs(a), abs(b))
        print(rank, name, a, b, err, flush=True)
        return a != 0 and err < 5e-6

    ok = True
    terms = []
    for seed in (17, 39):
        v = probe((wc.nCells, wc.nVert), seed)
        result = part.apply_sqrt(v[ids])
        ref = whole.apply_sqrt(v)[ids]
        count = int(cp.count_nonzero(result.view("I") != ref.view("I")))
        print(
            rank,
            "whole vs split",
            seed,
            g.nOwnedCells,
            count,
            float(cp.max(cp.abs(result - ref))),
            flush=True,
        )
        ok &= count == 0
        terms.append((v[ids], result))
    (v, bv), (w, bw) = terms
    ok &= close("multiscale", dot(bv, w), dot(v, bw), False)
    for cls in (
        DistributedRegionalSynopticCoarseB,
        DistributedSurface2DCoarseB,
        DistributedSphericalSynopticCoarseB,
    ):
        op = cls(g, comm)
        p = probe(op.coarse_size, 31)
        y = w[:, 0].copy() if cls is DistributedSurface2DCoarseB else w
        ok &= close(cls.__name__, dot(op.fwd(p), y), dot(p, op.adj(y)), True)
    assert ok


def worker(rank, spec, ncards, queue):
    import cupy as cp

    dev = cp.cuda.Device(rank % ncards)
    dev.use()
    abi = dev.pci_bus_id
    print(
        rank,
        abi,
        cp.cuda.runtime.getDeviceProperties(dev.id)["name"],
        cp.__version__,
        flush=True,
    )
    layout, plans = tables()
    comm = ShmComm(spec, rank, timeout_s=35)
    mixed = len(sys.argv) > 2 and sys.argv[2] == "mixed"
    if mixed:
        os.environ["WOOF_HALO_BATCH"] = str(rank)
    h = ShmHaloExchanger(rank, layout, plans, {}, comm)
    print(rank, "flags", h.gpu_flags_enabled, "batch", h.batch_enabled, flush=True)
    if "stream" in sys.argv[2:]:
        assert h.gpu_flags_enabled, "GPU stream flags unavailable"
    if mixed:
        assert comm.allreduce_sum_f64(int(h.batch_enabled)) == 0.0, (
            "transport modes disagree"
        )

    def dot(x, y):
        return float(cp.sum(cp.multiply(x, y, dtype="d"), dtype="d"))

    rows = []
    if "state" in sys.argv:
        for full in (False, True):
            c, e = layout[rank].n_local_cells + 1, layout[rank].n_local_edges + 1
            shapes = dict(
                rho=(59, c),
                rho_theta=(59, c),
                rho_u=(59, e),
                rho_w=(60, c),
                scalars=(8, 59, c),
            )
            if full:
                shapes.update(tskin=(c,), tsoil=(c,))
            state, original, seeds = {}, {}, {}
            for index, (name, shape) in enumerate(shapes.items()):
                original[name] = cp.full(shape, 5 * index + rank + 1, "f")
                state[name] = original[name].copy()
                if index % 2 == rank:
                    index_recv = (
                        plans[rank].peers[0].edge_recv
                        if name == "rho_u"
                        else plans[rank].peers[0].cell_recv
                    )
                    seeds[name] = cp.zeros(shape, "f")
                    seeds[name][..., cp.asarray(index_recv)] = index + 1
            if full:
                h.exchange_full_state_fwd(state, tag="H_end_10")
            else:
                h.exchange_atm_state_fwd(state, tag="H_A_10")
            left = {k: dot(state[k], seeds[k]) if k in seeds else 0 for k in shapes}
            adj = (
                h.exchange_full_state_ad(seeds, tag="H_end_T_10")
                if full
                else h.exchange_atm_state_ad(seeds, tag="H_A_T_10")
            )
            for name in shapes:
                a = comm.allreduce_sum_f64(left[name])
                b = comm.allreduce_sum_f64(
                    dot(original[name], adj[name]) if name in adj else 0
                )
                if rank == 0:
                    print("full" if full else "atm", name, a, b, flush=True)
                assert a == b and a > 0
            del state, original, seeds, adj
        modes = ()
    elif "filters" in sys.argv:
        check_filters(rank, layout[rank], comm, h)
        modes = ()
    else:
        modes = ("both", "owner0", "cross", "none")
    for mode in modes:
        fields = []
        original = []
        seeds = []
        for i, kind in enumerate(("cell", "edge")):
            n = getattr(layout[rank], "n_local_" + kind + "s")
            # Integers make every multiply and addition exact for the packet invariant.
            x = (
                ((cp.arange(59 * (n + 1), dtype="i") % 11) + rank + 1)
                .astype("f")
                .reshape(59, n + 1)
            )
            name = ("rho", "rho_u")[i]
            fields.append((name, x.copy(), kind))
            original.append(x)
            g = None
            if (
                mode == "both"
                or mode == "owner0"
                and rank == 1
                or mode == "cross"
                and i == rank
            ):
                g = cp.zeros_like(x)
                ix = cp.asarray(getattr(plans[rank].peers[0], kind + "_recv"))
                g[:, ix] = rank + i + 1
            seeds.append((name, g, kind, x.shape))
        h.exchange_fwd(fields)
        lhs = [
            dot(v[1], s[1]) if s[1] is not None else 0 for v, s in zip(fields, seeds)
        ]
        adj = h.exchange_ad(seeds, uniform_active=mode != "cross")
        rhs = [dot(x, g) if g is not None else 0 for x, g in zip(original, adj)]
        stale = [
            int(cp.count_nonzero(g[:, getattr(plans[rank].peers[0], kind + "_recv")]))
            if g is not None
            else 0
            for (_, _, kind), g in zip(fields, adj)
        ]
        rows.append((mode, lhs, rhs, stale))
        print(rank, rows[-1], flush=True)
    cp.cuda.Device().synchronize()
    comm.barrier()
    print(
        rank,
        "rounds",
        h.ad_rounds,
        h.gpu_flag_rounds,
        "pool",
        cp.get_default_memory_pool().total_bytes(),
        flush=True,
    )
    comm.close()
    queue.put((rank, abi, rows))


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    devices = int(sys.argv[1])
    with tempfile.TemporaryDirectory(dir=".") as d:
        spec = init_shm_comm_dir(Path(d), 2, [[1], [0]])
        procs = [
            ctx.Process(target=worker, args=(r, spec, devices, queue)) for r in range(2)
        ]
        for p in procs:
            p.start()
        try:
            for p in procs:
                p.join(75)
            assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
            res = sorted(queue.get(timeout=3) for _ in procs)
            assert len({x[1] for x in res}) == devices
            for pair in zip(*(x[2] for x in res)):
                for k in (0, 1):
                    a, b, c = [sum(x[j][k] for x in pair) for j in [1, 2, 3]]
                    print(pair[0][0], k, a, b, c, abs(a - b) / max(abs(a), abs(b), 1))
                    assert a == b and c == 0 and (pair[0][0] == "none" or a > 0)
        finally:
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(5)
