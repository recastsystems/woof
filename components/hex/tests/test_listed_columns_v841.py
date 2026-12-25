"""Work inside the state exchange (GPUWM_HEX_FAST_B_OVERLAP): every column once, no read or write of a travelling word."""

from types import SimpleNamespace

import numpy as np
import pytest

from woof.hex import cuda_listed_columns_v841 as columns


def _strip(n_cells=24, own=16):
    """A ring-less strip: cell i has edges i and i + 1, edge i the cells i - 1 and i; cells from ``own`` on are halo."""
    sides = np.stack([np.arange(n_cells), np.arange(n_cells) + 1], 1)
    ends = np.stack([np.arange(n_cells + 1) - 1, np.arange(n_cells + 1)], 1)
    ends[0, 0], ends[-1, 1] = n_cells - 1, n_cells - 1      # the ends of the strip read the last (garbage) cell
    peer = SimpleNamespace(cell_send=np.arange(own - 2, own), cell_recv=np.arange(own, own + 2),
                           edge_send=np.arange(own - 2, own), edge_recv=np.arange(own, own + 2))
    return SimpleNamespace(n_owned_cells=own, n_owned_edges=own, peers=(peer,), rank=0), ends, sides, np.full(n_cells, 2)


def test_every_column_is_in_one_list_and_the_rest_touches_no_travelling_word():
    tables, ends, sides, count = _strip()
    cells_first, cells_rest, edges_first, edges_rest = columns.split_columns(
        tables, ends, sides, count, spec_cells=[1], spec_edges=[3])
    assert sorted([*cells_first, *cells_rest]) == list(range(24)) and sorted([*edges_first, *edges_rest]) == list(range(25))
    assert len(cells_rest) and len(edges_rest)
    sent = tables.peers[0]
    assert not set(cells_rest) & {1, *sent.cell_send, *sent.cell_recv} and max(cells_rest) < 16
    assert not set(edges_rest) & {3, *sent.edge_send, *sent.edge_recv} and max(edges_rest) < 16
    assert sides[cells_rest].max() < tables.n_owned_edges and 0 <= ends[edges_rest].min() and ends[edges_rest].max() < 16
    # A first cell reads the winds on its sides, so those are formed before it.
    assert set(sides[cells_first].ravel()) <= set(edges_first)


def test_tables_of_another_mesh_are_refused():
    tables, ends, sides, count = _strip()
    with pytest.raises(ValueError, match="do not fit"):
        columns.split_columns(tables, ends, sides[:-1], count)


def _units():
    from woof.hex import cuda_dycore_fast_v841 as dycore, cuda_transport_fast_v841 as transport
    recover = (columns.EDGES, columns.INTERFACES)
    return ((dycore._FAST_DYCORE_SOURCE, recover), (dycore._FAST_DYCORE_SOURCE_W5, recover),
            (transport._FAST_TRANSPORT_RK12_SOURCE, (columns.STANDARD_FINISH,)),
            (transport._FAST_TRANSPORT_FCT_SPLIT_SOURCE, (columns.LIMITER_SCALE, columns.LIMITER_FINISH)))


@pytest.mark.parametrize("unit", range(4))
def test_the_listed_kernels_differ_only_in_how_they_number_the_column(unit):
    source, names = _units()[unit]
    listed = columns.listed_source(source, names)
    kernels = {m.group(1): m.group(0) for m in columns._KERNEL.finditer(source)}
    assert {m.group(1) for m in columns._KERNEL.finditer(listed)} == {name + "_listed" for name in names}
    for name in names:
        old, new = kernels[name].splitlines(), columns.listed_kernel(kernels[name]).splitlines()
        assert new[-1] == old[-1] and len(new) == len(old) + 1       # the line of the two new arguments
        changed = [line for line in new if line not in old]
        assert len(changed) == 6 and sum("listed" in line for line in changed) == 5, changed


def test_the_switch_is_off_by_default_and_other_transports_keep_their_round(monkeypatch):
    monkeypatch.delenv(columns.SWITCH, raising=False)
    assert not columns.switched_on()
    monkeypatch.setenv(columns.SWITCH, "1")
    assert columns.switched_on() and columns.listed_columns(object(), None, None) is None


@pytest.mark.gpu
@pytest.mark.parametrize("damp", [False, True])
@pytest.mark.parametrize("stage", [1, 3])
def test_first_and_rest_together_give_the_words_of_one_launch(stage, damp):
    cp = pytest.importorskip("cupy")
    from woof.hex import cuda_dycore_fast_v841 as fast
    from woof.hex.cuda_backend.runtime import KernelCache
    cache, nlev, lpt = KernelCache(), 59, 7
    tables, ends, sides, count = _strip(4000, 3000)
    lists = [cp.asarray(x) for x in columns.split_columns(tables, ends, sides, count)]
    nc, ne = len(count), len(ends)
    seed = np.random.default_rng(7)
    f = lambda *shape, low=-2.0, high=2.0: cp.asarray(seed.uniform(low, high, shape), cp.float32)
    ids = lambda a: cp.asarray(np.ascontiguousarray(a), cp.int32)
    rho, ru_old, ru_p, ru_avg = f(nlev, nc, low=.2, high=1.2), f(nlev, ne), f(nlev, ne), f(nlev, ne)
    inv, now, before = f(nlev, ne), f(nlev, nc), f(nlev, nc)
    slots = 6
    edges_sm = np.zeros((slots, nc), np.int32); edges_sm[:2] = sides.T
    signs, zb = f(slots, nc), cp.asarray(seed.uniform(-1, 1, (nlev + 1, slots, nc, 2)), cp.float32)
    rw_old, rw_p, ww = f(nlev + 1, nc), f(nlev + 1, nc), f(nlev + 1, nc)
    zz, fzm, fzp = f(nlev, nc, low=.9, high=1.1), f(nlev, low=.4, high=.6), f(nlev, low=.4, high=.6)

    def run(split):
        out = {k: cp.full((nlev + (k in ("rw", "flux_w", "w")), ne if k in ("ru", "flux_u", "u") else nc), 9, cp.float32)
               for k in ("ru", "flux_u", "u", "rw", "flux_w", "w")}
        flag = cp.zeros(1, cp.int32)
        edge = (np.int32(nlev), np.int32(nc), np.int32(ne), np.int32(3000), np.int32(1), np.float32(.25), np.int32(stage == 3),
                np.int32(damp), np.int32(0), np.int32(0), np.float32(.1), ids(ends), rho, ru_old, ru_p, ru_avg, inv, now, before,
                out["ru"], out["flux_u"], out["u"], flag, np.int32(lpt))
        cell = (np.int32(nlev), np.int32(nc), np.int32(ne), np.int32(slots), np.int32(3000), np.int32(1), np.float32(.25),
                np.int32(stage == 3), np.float32(1.5), np.float32(-.7), np.float32(.2), ids(count), ids(edges_sm), signs, rho,
                out["ru"], rw_old, rw_p, ww, zz, fzm, fzp, zb, out["rw"], out["flux_w"], out["w"], flag, np.int32(lpt))
        chunks_e, chunks_c = -(-nlev // lpt), -(-(nlev + 1) // lpt)
        if not split:
            fast._launch_1d(fast._get_kernel(columns.EDGES, cache), ne * chunks_e, edge)
            fast._launch_1d(fast._get_kernel(columns.INTERFACES, cache), nc * chunks_c, cell)
        else:
            for e, c in ((lists[2], lists[0]), (lists[3], lists[1])):
                columns.launch(columns.kernel(columns.EDGES, cache), chunks_e, e, edge)
                columns.launch(columns.kernel(columns.INTERFACES, cache), chunks_c, c, cell)
        return {k: v.get().tobytes() for k, v in out.items()}, int(flag[0])

    assert run(False) == run(True)
