"""CPU check of the three-cell, two-level observation and Huber cost.

Run in the directory with the 15 km cut.nc. Compile the package CUDA
expressions with serial accumulation. Supply two real rank layouts to
the production index selector. A deliberately incomplete map must fail
before the CUDA kernel can observe the wrong cell.
"""

from pathlib import Path
import ctypes, types, hashlib, json, subprocess, tempfile, re

import netCDF4
import numpy as np
from check_shm_adjoint_gpu import tables
from woof_rda.engines.fast.multi_radar_obs_gpu import GpuObsInterp3D, _OBS_CUDA
from woof_rda.engines.fourdvar.distributed_4dvar import (
    _build_g2l_cell_map,
    _slice_interp3d_for_rank,
)


class Arrays:
    """Only the storage conversions are needed to exercise rank indexing."""

    asnumpy = staticmethod(np.asarray)
    asarray = staticmethod(np.asarray)
    empty = staticmethod(np.empty)
    int32, float32 = np.int32, np.float32


# Isolate the selector's array conversions, leaving the module unchanged.
select = types.FunctionType(
    _slice_interp3d_for_rank.__code__,
    dict(_slice_interp3d_for_rank.__globals__, cp=Arrays),
)
n, k = 94592, 59


def kernels(folder, dtype):
    body = _OBS_CUDA
    if dtype == "d":
        body = re.sub(r"\bfloat\b", "double", body).replace("fabsf(", "fabs(")
    text = (
        """
    #include <cmath>
    struct Index { int x; };
    Index blockIdx{0}, blockDim{1}, threadIdx{0};
    #define __global__
    template<typename T> void atomicAdd(T* dst, T x){ *dst += x; }
    """
        + body
    )
    for name, args in re.findall(r"__global__ void (\w+)\(([^)]+)\)", body):
        names = ",".join(a.split()[-1] for a in args.split(","))
        text += f'\nextern "C" void run_{name}({args}){{for(threadIdx.x=0;threadIdx.x<nObs;++threadIdx.x){name}({names});}}\n'
    so = folder / (dtype + ".so")
    subprocess.run(
        [
            "c++",
            "-O2",
            "-fPIC",
            "-shared",
            "-ffp-contract=off",
            "-x",
            "c++",
            "-",
            "-o",
            str(so),
        ],
        input=text,
        text=True,
        check=True,
    )
    lib = ctypes.CDLL(str(so))

    def launch(name, *args):
        def arg(a):
            if isinstance(a, np.ndarray):
                assert a.flags.c_contiguous and a.dtype in (
                    np.dtype("i"),
                    np.dtype(dtype),
                )
                return ctypes.c_void_p(a.ctypes.data)
            if isinstance(a, float):
                return (ctypes.c_double if dtype == "d" else ctypes.c_float)(a)
            return ctypes.c_int(a)

        fn = getattr(lib, "run_" + name)
        fn.restype = None
        fn(*map(arg, args))

    return launch


def geometry():
    with netCDF4.Dataset("cut.nc") as f:
        f.set_auto_mask(False)
        c = f["cellsOnCell"][:].astype("i") - 1
    assert len(c) == n
    # Choose two distinct adjacent donors. Missing sides sort last.
    c = np.sort(np.where(c < 0, n, c), axis=1)
    assert (c[:, 1] < n).all()
    idx = np.arange(n, dtype="i")
    a = np.ones(n, "f")
    return GpuObsInterp3D(
        n,
        k,
        idx,
        c[:, 0].copy(),
        c[:, 1].copy(),
        a * 0.5,
        a * 0.3,
        a * 0.2,
        idx % (k - 1),
        1 + idx % (k - 1),
        a * 0.6,
        a * 0.4,
    )


def directions(layouts, interp):
    bad = []
    splits = []
    for layout in layouts:
        ids = layout.cell_l2g
        n_own = layout.n_owned_cells
        mapping = _build_g2l_cell_map(layout, n)
        part, keep = select(interp, mapping, n_own)
        assert part.nObs == n_own
        for column in ("c0", "c1", "c2"):
            assert np.array_equal(
                ids[getattr(part, column)], getattr(interp, column)[keep]
            )
        splits.append((ids, part, keep))
        # Disconnected placeholders with both secondary weights zero
        # are legal. The device still needs a safe address for each.
        import dataclasses

        primary = dataclasses.replace(
            interp, w0=np.ones(n, "f"), w1=np.zeros(n, "f"), w2=np.zeros(n, "f")
        )
        no_halo = mapping.copy()
        no_halo[no_halo >= n_own] = -1
        only, _ = select(primary, no_halo, n_own)
        for cells in (only.c0, only.c1, only.c2):
            assert np.all((cells >= 0) & (cells < n_own))
        for alternate in (1, 2):
            donors = getattr(interp, "c" + str(alternate))
            weight = getattr(interp, "w" + str(alternate))
            cross = np.flatnonzero(keep & (mapping[donors] >= n_own))
            assert len(cross) > 0
            j = cross[0]
            miss = mapping.copy()
            miss[donors[j]] = -1
            print(
                "seam",
                alternate,
                "rows",
                len(cross),
                "primary",
                j,
                "donor",
                donors[j],
                "weight",
                weight[j],
            )
            try:
                wrong, _ = select(interp, miss, n_own)
            except ValueError as exc:
                assert "halo" in str(exc)
                print("rejected", str(exc))
            else:
                got = ids[
                    getattr(wrong, "c" + str(alternate))[
                        np.searchsorted(interp.c0[keep], j)
                    ]
                ]
                print(
                    "substituted", got, "lost unit donor projection", float(weight[j])
                )
                bad.append(alternate)
    assert sum(keep.astype(int) for _, _, keep in splits).min() == 1
    assert sum(keep.astype(int) for _, _, keep in splits).max() == 1
    return splits, bad


def check(folder, dtype, splits, interp):
    launch = kernels(folder, dtype)
    rng = np.random.default_rng(28)
    x = rng.uniform(0.25, 1.0, (n, k)).astype(dtype)
    dx = rng.uniform(0.05, 0.3, (n, k)).astype(dtype)
    sy = rng.uniform(0.25, 1.0, n).astype(dtype)
    weight = rng.uniform(0.2, 1.0, n).astype(dtype)
    isig = rng.uniform(0.75, 1.25, n).astype(dtype)
    weight[::17] = 0

    def args(ip):
        return [ip.nObs, ip.nVert] + [
            getattr(ip, name).astype("i" if name[0] in "ck" else dtype)
            for name in "c0 c1 c2 w0 w1 w2 k0 k1 wz0 wz1".split()
        ]

    def pred(ip, field):
        y = np.empty(ip.nObs, dtype)
        launch("obs_interp3d_fwd_f32", *args(ip), field, y)
        return y

    def back(ip, dy, shape):
        g = np.zeros(shape, dtype)
        launch("obs_interp3d_adj_f32", *args(ip), dy, g)
        return g

    base = pred(interp, x)
    obs = base - np.resize(np.array([0.6, 5.0, -5.0, -0.2], dtype), n) / isig

    def loss(model):
        cost, grad = np.empty(n, dtype), np.empty(n, dtype)
        launch("huber_loss_grad_f32", n, model, obs, isig, weight, 3.0, cost, grad)
        return cost, grad

    cost, g = loss(base)
    tl = pred(interp, dx)
    ref = weight * isig * np.clip((base - obs) * isig, -3.0, 3.0)
    gradient = back(interp, sy * g, x.shape)
    y = np.empty(n, dtype)
    folded = np.zeros_like(x)
    for ids, part, keep in splits:
        y[keep] = pred(part, x[ids])
        folded[ids] += back(part, (sy * g)[keep], (len(ids), k))
    assert np.array_equal(y, base)

    def dot(a, b):
        return float(np.sum(np.multiply(a, b, dtype="d")))

    lhs = dot(tl, sy * ref)
    rhs = dot(dx, folded)
    err = abs(lhs - rhs) / max(abs(lhs), abs(rhs))
    eps = np.logspace(0, -4, 9)
    res = []
    for h in eps:
        field = x + np.asarray(h, dtype) * dx
        a = loss(pred(interp, field))[0]
        res.append(
            float(np.linalg.norm(a.astype("d") - cost - h * tl.astype("d") * ref))
        )
    slope = float(np.polyfit(np.log(eps), np.log(res), 1)[0])
    print(
        json.dumps(
            dict(
                name="interp_huber",
                shape=x.shape,
                precision=dtype,
                lhs=lhs,
                rhs=rhs,
                dot=err,
                slope=slope,
                residual=res,
                eps=eps.tolist(),
                relative_min=min(res) / float(np.linalg.norm(cost.astype("d"))),
                serial_scatter_difference=float(np.max(np.abs(folded - gradient))),
                forward_sha=hashlib.sha256(y.tobytes()).hexdigest(),
            )
        )
    )
    assert err < (1e-13 if dtype == "d" else 1e-6)
    if dtype == "d":
        assert 1.99 < slope < 2.01


if __name__ == "__main__":
    layouts, _ = tables()
    interp = geometry()
    splits, bad = directions(layouts, interp)
    with tempfile.TemporaryDirectory() as dest:
        for dtype in ("d", "f"):
            check(Path(dest), dtype, splits, interp)
    assert not bad, ("missing interpolation cells silently replaced", bad)
