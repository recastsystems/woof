"""Experimental two-rank fast trajectory test through one hour, using cut.nc.

Run with one visible device and argument 1 or two visible devices and argument 2.
Append "double" for a source promotion with FP64 ShmComm packets.
The native FP32 halo is the public 4dvar one-ring exchange. The fast solver itself is single-card.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import multiprocessing as mp
import sys
import re
import json
import time
from types import SimpleNamespace

import numpy as np
from check_shm_adjoint_gpu import init_shm_comm_dir, ShmComm, ShmHaloExchanger, tables
from woof_rda.engines.fast.mpas_4dvar_dyn_gpu import (
    _MPAS_DYN_CUDA,
    MpasGpuGeometry,
    Mpas4DVarTrajectory,
)


class Promoted:
    """Lift the CUDA expressions on the same stored mesh, preserving FP32 constants."""

    def __init__(self, geom):
        import cupy as cp

        self.geom = geom
        for key in (
            "edgeCosArea",
            "edgeSinArea",
            "invDz",
            "bdyWeight",
            "fCoriolis",
            "areaCell",
        ):
            setattr(geom, key, getattr(geom, key).astype("d"))
        src = re.sub(r"\bfloat\b", "double", _MPAS_DYN_CUDA).replace("fmaxf(", "fmax(")
        self.mod = cp.RawModule(code=src, options=("--std=c++17",))

    def _call(self, op, st, others, bg):
        import cupy as cp

        g = self.geom
        n = g.nCells * g.nVert
        area = (g.areaCell,) if op == "adj" else ()
        const = tuple(
            np.float64(np.float32(v)) for v in (12.0, 4.5, 1.0, 5.5, 1.0 / 90.0)
        )
        out = tuple(cp.empty_like(a) for a in st)
        self.mod.get_function(f"mpas_4d_step_{op}_f32")(
            ((n + 255) // 256,),
            (256,),
            (
                g.nCells,
                g.nVert,
                g.maxEdges,
                g.cellsOnCell,
                g.nEdgesOnCell,
                g.edgeCosArea,
                g.edgeSinArea,
                *area,
                g.invDz,
                g.bdyWeight,
                g.fCoriolis,
                *bg,
                *const,
                *st,
                *others,
                *out,
            ),
        )
        return out

    def step_fwd(self, st, *bg):
        return self._call("fwd", st, (), bg)

    def step_tl(self, st, dx, *bg):
        return self._call("tl", st, dx, bg)

    def step_adj(self, st, adj, *bg):
        return self._call("adj", st, adj, bg)


def worker(rank, cards, spec, result):
    import cupy as cp

    start = time.monotonic()
    dev = cp.cuda.Device(rank % cards)
    dev.use()
    g = MpasGpuGeometry.from_mpas_nc("cut.nc")
    layouts, plans = tables()
    part = layouts[rank]
    comm = ShmComm(spec, rank, timeout_s=50)
    halo = ShmHaloExchanger(rank, layouts, plans, {}, comm)
    ids = cp.asarray(part.cell_l2g)
    n = part.n_owned_cells
    k = g.nVert
    fields = 8
    print(
        rank,
        dev.pci_bus_id,
        cp.cuda.runtime.getDeviceProperties(dev.id)["name"],
        cp.__version__,
        n,
        len(ids),
        k,
        flush=True,
    )
    loc = SimpleNamespace(nCells=len(ids), nVert=k, maxEdges=g.maxEdges)
    for key in (
        "nEdgesOnCell",
        "edgeCosArea",
        "edgeSinArea",
        "invDz",
        "bdyWeight",
        "fCoriolis",
        "areaCell",
    ):
        setattr(loc, key, getattr(g, key)[ids])
    to_local = cp.full(g.nCells + 1, -1, "i")
    to_local[ids] = cp.arange(len(ids), dtype="i")
    loc.cellsOnCell = to_local[g.cellsOnCell[ids]]
    assert bool(cp.all((loc.cellsOnCell[:n] >= 0) == (g.cellsOnCell[ids[:n]] >= 0)))
    promoted = "double" in sys.argv
    dtype, word = (np.float64, "Q") if promoted else (np.float32, "I")
    m, whole = (
        (Promoted(loc), Promoted(g))
        if promoted
        else (Mpas4DVarTrajectory(loc, dt=12.0), Mpas4DVarTrajectory(g, dt=12.0))
    )
    z = g.z_agl.astype(dtype)
    one = cp.ones_like(z)
    bg_all = (290.0 + 0.003 * z, 0.003 * one, -1.0e-7 * one)

    def cut(vec):
        return tuple(v[ids].copy() for v in vec)

    bg = cut(bg_all)

    def exchange(vec, ad=False):
        # Discard values outside owned output rows, then transfer all eight fields.
        merged = cp.stack(vec, axis=1).reshape(len(ids), fields * k)
        if promoted:
            # The fused exchange packs 32-bit words. Use the same rank
            # indices and byte transport with explicit FP64 rows instead.
            peer = 1 - rank
            send, recv = halo._ring1_send[peer], halo._ring1_recv[peer]
            if ad:
                send, recv = recv, send
            slot = comm.next_peer_slot()
            packet = merged[send]
            reply = cp.empty((recv.size, fields * k), dtype=dtype)
            comm.send_peer_gpu_to_shm(peer, slot, packet)
            comm.barrier()
            ok, count = comm.recv_peer_shm_to_gpu(peer, slot, reply)
            assert ok and count == reply.nbytes
            comm.barrier()
            merged[n:] = 0
            if ad:
                merged[recv] += reply
            else:
                merged[recv] = reply
        elif ad:
            halo.exchange_cell_1ring_cnz_ad(merged)
        else:
            merged[n:] = 0
            halo.exchange_cell_1ring_cnz_fwd(merged)
        return tuple(merged[:, i * k : (i + 1) * k].copy() for i in range(fields))

    def dot(a, b):
        local = sum(
            float(cp.sum(cp.multiply(v[:n], w[:n], dtype="d"), dtype="d"))
            for v, w in zip(a, b, strict=True)
        )
        return comm.allreduce_sum_f64(local)

    mask = cp.zeros((len(ids), k), dtype)
    seam = halo._ring1_send[1 - rank]
    assert seam.size > 0
    mask[seam] = 1
    shape = cp.sin(cp.arange(g.nCells, dtype="f")[:, None] * 0.07 + z * 0.0001)
    state = tuple(
        scale * (one + 0.01 * shape)
        for scale in (4.0, 2.0, 0.05, 0.05, 0.00002, 1.2e-4, 2.0e-4, 6.0e-5)
    )
    direction = tuple(
        scale * (one + 0.07 * shape)
        for scale in (0.05, 0.03, 0.002, 0.01, 0.00001, 2.0e-6, 2.0e-6, 2.0e-6)
    )
    x = cut(state)
    dx = cut(direction)
    seed = tuple(mask * v for v in (1.0, 0.8, 0.3, 0.2, 2.0, 0.5, 0.5, 0.5))
    steps, stride = 300, 15
    checkpoints = {}
    errors = cp.zeros(2, dtype="int64")
    for j in range(steps):
        if j % stride == 0:
            checkpoints[j] = x
        old = exchange(x)
        dx = m.step_tl(old, exchange(dx), *bg)
        x = m.step_fwd(old, *bg)
        state_old = state
        state = whole.step_fwd(state_old, *bg_all)
        direction = whole.step_tl(state_old, direction, *bg_all)
        for t, (a, b) in enumerate(((state, x), (direction, dx))):
            for v, y in zip(a, b, strict=True):
                errors[t] += cp.count_nonzero(v[ids[:n]].view(word) != y[:n].view(word))
        if j in (0, 74, 149, 224, 299):
            print(
                rank,
                "step",
                j + 1,
                "unequal words",
                errors.tolist(),
                "seconds",
                time.monotonic() - start,
                flush=True,
            )
    lhs = dot(dx, seed)
    adj = seed
    for j in reversed(range(0, steps, stride)):
        saved = []
        s = checkpoints.pop(j)
        for q in range(stride):
            saved.append(exchange(s))
            if q + 1 < stride:
                s = m.step_fwd(saved[-1], *bg)
        for old in reversed(saved):
            trimmed = tuple(a.copy() for a in adj)
            for a in trimmed:
                a[n:] = 0
            adj = exchange(m.step_adj(old, trimmed, *bg), True)
    direction = tuple(
        scale * (one + 0.07 * shape)
        for scale in (0.05, 0.03, 0.002, 0.01, 0.00001, 2.0e-6, 2.0e-6, 2.0e-6)
    )
    rhs = dot(cut(direction), adj)
    dot_err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    # Seed only the two lines touching the cut. An omitted transfer cannot
    # hide behind millions of unchanged interior cells.
    print(rank, "seam dot", lhs, rhs, dot_err, flush=True)
    initial = tuple(
        scale * (one + 0.01 * shape)
        for scale in (4.0, 2.0, 0.05, 0.05, 0.00002, 1.2e-4, 2.0e-4, 6.0e-5)
    )
    dx0 = cut(direction)
    residual = []
    norm = dot(x, x) ** 0.5
    for step in (1.0, 0.1, 0.01, 0.001, 0.0001):
        s = tuple(a + dtype(step) * d for a, d in zip(cut(initial), dx0, strict=True))
        for j in range(steps):
            s = m.step_fwd(exchange(s), *bg)
        r = tuple(
            a.astype("d") - b - step * p.astype("d")
            for a, b, p in zip(s, x, dx, strict=True)
        )
        residual.append(dot(r, r) ** 0.5)
    cp.cuda.Device().synchronize()
    info = dict(
        rank=rank,
        pci=dev.pci_bus_id,
        flags=halo.gpu_flags_enabled,
        owned=n,
        seam=int(seam.size),
        steps=steps,
        dt=12,
        precision=dtype.__name__,
        slope=float(np.polyfit(np.arange(0, -5, -1), np.log10(residual), 1)[0]),
        forward_and_tangent_unequal=errors.tolist(),
        lhs=lhs,
        rhs=rhs,
        dot=dot_err,
        eps=[1.0, 0.1, 0.01, 0.001, 0.0001],
        residual=residual,
        relative_min=min(residual) / norm,
        peak_pool=cp.get_default_memory_pool().total_bytes(),
        seconds=time.monotonic() - start,
    )
    comm.barrier()
    comm.close()
    result.put(info)


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    cards = int(sys.argv[1])
    with TemporaryDirectory(dir=".") as wd:
        spec = init_shm_comm_dir(Path(wd), 2, [[1], [0]])
        q = ctx.Queue()
        ps = [ctx.Process(target=worker, args=(r, cards, spec, q)) for r in range(2)]
        for p in ps:
            p.start()
        try:
            for p in ps:
                p.join(840 if "double" in sys.argv else 230)
            assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
            rows = [q.get(timeout=3) for _ in ps]
            for row in rows:
                print(json.dumps(row))
            assert len(set(v["pci"] for v in rows)) == cards
            for v in rows:
                assert v["forward_and_tangent_unequal"] == [0, 0]
                assert v["dot"] < (1.0e-13 if "double" in sys.argv else 1.0e-5)
                assert np.isfinite(v["residual"]).all()
                if "double" in sys.argv:
                    assert 1.97 < v["slope"] < 2.03
        finally:
            for p in ps:
                if p.is_alive():
                    p.terminate()
                p.join(5)
