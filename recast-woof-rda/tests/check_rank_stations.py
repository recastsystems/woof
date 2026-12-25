"""Check rank ownership and station cost routing on the 15 km cut.

Use the real selectors and solver through the first call to allreduce.
Tag the observation term by its report count here. The single-rank
window check exercises the numerical station operator on device.
"""

import json
import types
from types import SimpleNamespace as NS

import numpy as np

from check_shm_adjoint_gpu import tables
from woof_rda.engines.fast.multi_radar_obs_gpu import AsosSlotObs
from woof_rda.engines.fourdvar.distributed_4dvar import (
    _build_g2l_cell_map,
    partition_obs_slot_for_rank,
    run_distributed_r2_lbfgs_window,
)


class Arrays:
    asnumpy = staticmethod(np.asarray)
    asarray = staticmethod(np.asarray)
    zeros = staticmethod(np.zeros)
    int32, float32, float64 = np.int32, np.float32, np.float64
    cuda = NS(Stream=NS(null=NS(synchronize=lambda: None)))

    @staticmethod
    def sum(a):
        return NS(get=lambda: a.sum())


def host(fn, **args):
    # Isolated namespace, with the original defaults and closures.
    f = types.FunctionType(
        fn.__code__,
        dict(fn.__globals__, cp=Arrays, **args),
        fn.__name__,
        fn.__defaults__,
        fn.__closure__,
    )
    f.__kwdefaults__ = fn.__kwdefaults__
    return f


class Reduction(Exception):
    pass


def reduce_cost(rank, n, ob, **kwargs):
    weight = kwargs.get("w_asos", 0.0)

    def observations(*args, asos_slot, w_asos, **kwargs):
        assert w_asos == weight
        assert asos_slot is (ob["asos"] if weight else None)
        return {"Jo_asos": weight * asos_slot.n_obs if asos_slot else 0.0}, {}

    def reduce(v):
        raise Reduction(v)

    solve = host(
        run_distributed_r2_lbfgs_window,
        eval_prog_state_obs_and_cotangent=observations,
        eval_all7_inner_physics_extra_obs=lambda *a, **kw: {},
    )
    comm = NS(rank=rank, allreduce_sum_f64=reduce)
    model = NS(forward_trajectory=lambda *a, on_step, **kw: on_step(0, {}))
    xf = NS(
        n_base=n,
        total_size=n,
        cfg=NS(jb_weight=1.0),
        forward=lambda v: ({}, None),
        echo_kinds=NS(at=lambda step, n_steps: dict.fromkeys(("n0r_cnz", "n0g_cnz", "rhog_cnz", "hail_cnz"))),
    )
    try:
        solve(model, xf, {0: ob}, 1, comm=comm, **kwargs)
    except Reduction as done:
        return done.args[0]
    raise AssertionError("reduction not reached")


if __name__ == "__main__":
    layouts, _ = tables()
    n = 94592
    ids = np.arange(n, dtype="i")[::-1].copy()
    ids = np.concatenate((ids, ids[::11]))
    t = np.arange(len(ids), dtype="f")
    slot = AsosSlotObs(
        ids,
        t,
        t * 2,
        -t,
        1 - t,
        t % 2,
        (t % 3 == 0).astype("f"),
        (t % 5 == 0).astype("f"),
        len(ids),
    )
    partition = host(partition_obs_slot_for_rank)
    count = np.zeros(slot.n_obs, "i")
    total = 0
    for rank, layout in enumerate(layouts):
        mapping = _build_g2l_cell_map(layout, n)
        no = layout.n_owned_cells
        empty = partition({}, mapping, no)
        ob = partition({"asos": slot}, mapping, no)
        part = ob.get("asos")
        assert part is not None, ("station reports lost", rank, slot.n_obs)
        assert np.all((0 <= part.cell_idx) & (part.cell_idx < no))
        idx = part.t_obs.astype("i")
        np.add.at(count, idx, 1)
        np.testing.assert_array_equal(layout.cell_l2g[part.cell_idx], ids[idx])
        for field in ("qv_obs", "u_obs", "v_obs", "valid_t", "valid_qv", "valid_uv"):
            np.testing.assert_array_equal(
                getattr(part, field), getattr(slot, field)[idx]
            )
        off = reduce_cost(rank, no, ob)
        assert off.size == 11 and not np.any(off)
        assert off.tobytes() == reduce_cost(rank, no, empty).tobytes()
        on = reduce_cost(rank, no, ob, w_asos=2.5)
        assert on.size == 12 and on[-2] == 2.5 * len(idx)
        total += on[-2]
        print(
            json.dumps(
                dict(
                    rank=rank,
                    n_owned=no,
                    reports=part.n_obs,
                    tag=on[-2],
                    default_vector_identical=True,
                )
            )
        )
    np.testing.assert_array_equal(count, 1)
    assert total == slot.n_obs * 2.5
    for wt in (-1, float("inf"), float("nan")):
        try:
            reduce_cost(rank, no, ob, w_asos=wt)
        except ValueError:
            continue
        raise AssertionError(wt)
    print(
        json.dumps(
            dict(
                reports=len(ids),
                count_range=[int(count.min()), int(count.max())],
                tag_sum=total,
            )
        )
    )
