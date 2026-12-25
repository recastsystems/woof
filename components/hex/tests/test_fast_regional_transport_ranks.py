"""The fast scalar transport of a region on a rank: the rounds of the reference path, one card's values.

THE BREAKAGE THIS PREVENTS (0.7.1 to 0.7.14): a region split over several ranks left the fast transport out, and its
scalars went by the slow path of the reference."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.gpu

ROWS, COLUMNS, NLEV, NT = 36, 60, 13, 13
CELLS = ROWS * COLUMNS


@pytest.fixture()
def cp(monkeypatch):
    cupy = pytest.importorskip("cupy")
    try:
        if cupy.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("no card")
    except Exception as error:
        pytest.skip(f"no card: {error}")
    monkeypatch.setenv("GPUWM_FWD_SPEED", "1")
    monkeypatch.delenv("WOOF_HEX_FAST_TRANSPORT_BUDGET_MB", raising=False)
    return cupy


def _case(cp):
    """A doubly periodic sheet of hexagons whose outer rows are a boundary zone, one garbage column at its end."""
    rng = np.random.default_rng(715)
    cell = np.arange(CELLS).reshape(ROWS, COLUMNS)
    around = [np.roll(cell, shift, axis=(0, 1)).ravel()
              for shift in ((0, -1), (-1, 0), (-1, 1), (0, 1), (1, 0), (1, -1))]
    edges = 3 * CELLS
    on_edge = np.empty((edges, 2), np.int32)
    on_cell = np.zeros((CELLS + 1, 6), np.int32)
    sign = np.zeros((CELLS + 1, 6), np.float32)
    for way in range(3):
        mine = 3 * np.arange(CELLS) + way
        on_edge[mine] = np.stack([np.arange(CELLS), around[way]], axis=1)
        on_cell[:CELLS, way], sign[:CELLS, way] = mine, -1.0
        on_cell[:CELLS, way + 3], sign[:CELLS, way + 3] = 3 * around[way + 3] + way, 1.0
    counts = np.append(np.full(CELLS, 6, np.int32), np.int32(0))
    neighbours = np.zeros((CELLS + 1, 6), np.int32)
    neighbours[:CELLS] = np.stack(around, axis=1)
    distance = np.minimum(np.arange(ROWS), ROWS - 1 - np.arange(ROWS))
    zone = np.repeat(np.clip(7 - distance, 0, 7), COLUMNS).astype(np.int32)
    reach = np.concatenate([on_edge, neighbours[on_edge[:, 0]][:, :4], neighbours[on_edge[:, 1]][:, :4]], axis=1)
    f32 = lambda values: cp.asarray(np.ascontiguousarray(values, np.float32))
    i32 = lambda values: cp.asarray(np.ascontiguousarray(values, np.int32))
    mesh = SimpleNamespace(n_edges_on_cell=i32(counts), edges_on_cell=i32(on_cell), cells_on_cell=i32(neighbours),
                           cells_on_edge=i32(on_edge), edge_sign_on_cell=f32(sign), dv_edge=f32(np.full(edges, 1700.0)))
    weights = np.zeros((edges, 10))
    weights[:, :2] = 0.5
    third = rng.normal(0.0, 0.02, (edges, 10))
    coefficients = SimpleNamespace(adv_coefs=f32(weights * 1700.0), adv_coefs_3rd=f32(third * 1700.0),
                                   adv_cells_for_edge=i32(reach), n_adv_cells_for_edge=i32(np.full(edges, 10)))
    rho = 1.1 - 0.05 * np.arange(NLEV)[:, None] + rng.normal(0, 1e-3, (NLEV, CELLS + 1))
    scalars = np.where(rng.random((NT, NLEV, CELLS + 1)) < 0.4, 0.0, rng.random((NT, NLEV, CELLS + 1)) * 1e-2)
    vertical = np.zeros((NLEV + 1, CELLS + 1))
    vertical[1:-1] = rng.normal(0, 0.05, (NLEV - 1, CELLS + 1))
    arrays = dict(scalar_old=f32(scalars), rho0=f32(rho), rho1=f32(rho * (1 + rng.normal(0, 1e-4, rho.shape))),
                  uh_avg=f32(rng.normal(0, 8.0, (NLEV, edges))), ww_avg=f32(vertical))
    tendency = f32(rng.normal(0, 1e-8, scalars.shape))
    column = dict(fzm=f32(np.full(NLEV, 0.5)), fzp=f32(np.full(NLEV, 0.5)), rdzw=f32(np.full(NLEV, 1 / 400.0)))
    driven = f32(rng.random((NT, NLEV, CELLS + 1)) * 1e-2)
    mask = i32(zone)

    class Region:
        n_cells_solve = CELLS
        bdy_mask_cell = mask
        bdy_mask_edge = i32(np.maximum(zone[on_edge[:, 0]], zone[on_edge[:, 1]]))
        padded = SimpleNamespace(garbage_cell=CELLS)
        bind_state_rho = staticmethod(lambda density: None)
        validate_density = staticmethod(lambda density, flag: None)
        exchanger = None

        def shared_transport_v841_launch(self, name, count, args):
            assert name == "transport_interpolate_target_v841"
            _, weight, before, after, target = args
            target[...] = before + weight * (after - before)

        def bdy_adjust_scalars(self, values, rk_step):
            if self.exchanger is not None:
                self.exchanger.round_transport(values)
            values[:, :, :CELLS] = cp.where(mask > 5, driven[:, :, :CELLS], values[:, :, :CELLS])

    stages = [SimpleNamespace(stage=index + 1, large_timestep=step) for index, step in enumerate((20 / 3, 10.0, 20.0))]
    context = SimpleNamespace(inv_area_cell=f32(np.full(CELLS + 1, 1 / 7.8e6)))
    return Region(), mesh, context, arrays, stages, dict(coefficients=coefficients, scalar_tendency=tendency, **column)


class _Rounds:
    fct_scale_parts = 3

    def __init__(self):
        self.made = []

    def round_transport(self, scalars):
        self.made.append(("D", scalars.shape))

    def round_fct_scale(self, scale_in, scale_out, *, part=0, parts=1):
        assert scale_in.flags.c_contiguous and scale_out.flags.c_contiguous
        self.made.append(("E", scale_in.shape, part, parts))


def test_a_rank_of_a_region_moves_its_scalars_as_one_card_does(cp):
    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_transport_fast_v841 import advance_scalars_rk3_regional_fast_v841 as advance
    region, mesh, context, arrays, stages, options = _case(cp)
    cache = KernelCache()
    before = {name: array.copy() for name, array in arrays.items()}
    flags = [cp.zeros(1, cp.int32) for _ in range(3)]
    one = advance(region, mesh, context, *arrays.values(), stages, validation_flag=flags[0], kernel_cache=cache, **options)
    region.exchanger = rounds = _Rounds()
    rank = advance(region, mesh, context, *arrays.values(), stages, validation_flag=flags[1], owned_flag=flags[2],
                   owned_cells=CELLS - 200, halo_exchange=rounds, kernel_cache=cache, **options)
    # D before a stage reads its neighbours and before its boundary adjust, E once a pass of the declared three.
    assert [row[0] for row in rounds.made] == list("DDDDDEEED")
    assert [row[1:] for row in rounds.made if row[0] == "E"] == [
        ((5, NLEV, CELLS + 1), 0, 3), ((5, NLEV, CELLS + 1), 1, 3), ((3, NLEV, CELLS + 1), 2, 3)]
    assert [int(flag[0]) for flag in flags] == [0, 0, 0]
    for name, array in arrays.items():
        assert bool((array == before[name]).all()), f"the transport wrote over {name}"
    one, rank = one[:, :, :CELLS], rank[:, :, :CELLS]
    assert float(cp.abs(one - before["scalar_old"][:, :, :CELLS]).max()) > 1e-4      # the case moves something
    assert bool((one.view(cp.uint32) == rank.view(cp.uint32)).all())      # every word


def test_a_ranks_finite_test_reads_its_own_columns(cp):
    from woof.hex.cuda_backend.runtime import KernelCache
    from woof.hex.cuda_transport_fast_v841 import advance_scalars_rk3_regional_fast_v841 as advance
    region, mesh, context, arrays, stages, options = _case(cp)
    region.exchanger = rounds = _Rounds()
    middle = CELLS // 2                               # far from both ends, so three stages of stencils stay around it
    arrays["scalar_old"][0, 3, middle] = np.nan
    for owned, expected in ((CELLS, True), (middle - 8 * COLUMNS, False)):
        flag, own = cp.zeros(1, cp.int32), cp.zeros(1, cp.int32)
        advance(region, mesh, context, *arrays.values(), stages, validation_flag=flag, owned_flag=own, owned_cells=owned,
                halo_exchange=rounds, kernel_cache=KernelCache(), **options)
        assert (int(own[0]) != 0) is expected
